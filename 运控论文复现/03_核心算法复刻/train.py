"""
train.py —— 核心复刻的训练入口

跑法（在 03_核心算法复刻 目录下）：
    py train.py --num_envs 24 --iters 1500
参数含义：
    --num_envs   并行环境数（论文是 4096，本机建议 16~32）
    --iters      训练迭代数，每个迭代 = num_steps * num_envs 个环境步
产出：
    runs/reward_curve.png   训练曲线
    runs/log.csv            每次迭代的指标
    runs/policy.pt          策略权重
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

from env_a1 import A1Env, build_torque_model, NUM_OBS, NUM_ACT, CTRL_DT
from ppo import PPO, RunningMeanStd, RolloutStorage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_envs", type=int, default=24)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--num_steps", type=int, default=24, help="每个迭代每环境的步数")
    ap.add_argument("--episode_s", type=float, default=15.0)
    ap.add_argument("--stand_iters", type=int, default=200, help="前 N 个迭代只学站立（指令置零）")
    ap.add_argument("--out", type=str, default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4, help="初始学习率（小并行规模下比官方 1e-3 更稳）")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--adaptive_lr", type=int, default=0,
                    help="1=按 KL 自适应调整学习率（官方做法，但小规模下噪声大）；0=固定学习率")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device={device}, num_envs={args.num_envs}, iters={args.iters}")

    here = os.path.dirname(os.path.abspath(__file__))
    xml = build_torque_model(os.path.join(here, "assets", "unitree_a1", "a1.xml"))
    envs = [A1Env(xml, seed=args.seed * 100 + i, episode_s=args.episode_s) for i in range(args.num_envs)]
    obs = np.stack([e.reset() for e in envs])

    ppo = PPO(NUM_OBS, NUM_ACT, device, lr=args.lr,
              num_learning_epochs=args.epochs, num_mini_batches=args.minibatches,
              adaptive_lr=args.adaptive_lr)
    ppo.lr = args.lr
    norm = RunningMeanStd(NUM_OBS)
    storage = RolloutStorage(args.num_steps, args.num_envs, NUM_OBS, NUM_ACT, device)

    os.makedirs(os.path.join(here, args.out), exist_ok=True)
    log_path = os.path.join(here, args.out, "log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["iter", "mean_reward", "mean_ep_len", "mean_vx_err",
                                "mean_height", "mean_step_reward", "kl", "lr", "steps_per_s"])

    total_steps = 0
    t0 = time.time()
    best = -1e9
    ep_rewards, ep_lengths, ep_vx_err, ep_heights = [], [], [], []

    for it in range(args.iters):
        # ---- 指令课程：先学会站住，再学走 ----
        cmd_on = it >= args.stand_iters
        cmd_scale = min(1.0, 0.3 + 0.7 * (it - args.stand_iters) / 200.0) if cmd_on else 0.0
        for e in envs:
            e.cmd_enabled = cmd_on
            e.cmd_scale = cmd_scale

        # ---- 观测归一化 ----
        norm.update(obs)
        obs_norm = np.clip((obs - norm.mean) / norm.std, -5.0, 5.0).astype(np.float32)

        storage.clear()
        cur_rewards = np.zeros(args.num_envs)
        cur_lengths = np.zeros(args.num_envs)
        iter_reward_sum = 0.0

        for t in range(args.num_steps):
            actions, log_probs, values = ppo.act(obs_norm)
            next_obs = np.zeros_like(obs)
            dones = np.zeros(args.num_envs)
            rewards_t = np.zeros(args.num_envs)
            for i, e in enumerate(envs):
                o, r, term, trunc = e.step(actions[i])
                rewards_t[i] = r
                iter_reward_sum += r
                cur_rewards[i] += r
                cur_lengths[i] += 1
                if term or trunc:
                    # 记录整回合的统计
                    ep_rewards.append(cur_rewards[i])
                    ep_lengths.append(cur_lengths[i])
                    ep_vx_err.append(abs(e.commands[0] - e.v_body_x()))
                    ep_heights.append(e.data.qpos[2])
                    cur_rewards[i], cur_lengths[i] = 0.0, 0.0
                    o = e.reset()
                    dones[i] = 1.0 if term else 0.0   # 截断不用 done，交给下一迭代 bootstrap
                next_obs[i] = o
            obs = next_obs
            total_steps += args.num_envs
            # 一个时间步：一次性写入所有环境的数据（形状 [num_envs, ...]）
            storage.add(torch.as_tensor(obs_norm, dtype=torch.float32, device=device),
                        torch.as_tensor(actions, dtype=torch.float32, device=device),
                        torch.as_tensor(rewards_t, dtype=torch.float32, device=device),
                        torch.as_tensor(dones, dtype=torch.float32, device=device),
                        torch.as_tensor(values, dtype=torch.float32, device=device),
                        torch.as_tensor(log_probs, dtype=torch.float32, device=device))
            obs_norm = ((obs - norm.mean) / norm.std).astype(np.float32)

        # 最后一个观测的价值用于 GAE bootstrap
        last_obs_norm = (obs - norm.mean) / norm.std
        with torch.no_grad():
            last_values = ppo.ac(torch.as_tensor(last_obs_norm, dtype=torch.float32, device=device))[2]

        stats = ppo.update(storage, last_values)

        mean_r = float(np.mean(ep_rewards[-50:])) if ep_rewards else float("nan")
        mean_len = float(np.mean(ep_lengths[-50:])) if ep_lengths else float("nan")
        mean_vx = float(np.mean(ep_vx_err[-50:])) if ep_vx_err else float("nan")
        mean_h = float(np.mean(ep_heights[-50:])) if ep_heights else float("nan")
        step_reward = iter_reward_sum / (args.num_envs * args.num_steps)
        sps = total_steps / (time.time() - t0)

        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([it, f"{mean_r:.3f}", f"{mean_len:.1f}", f"{mean_vx:.3f}",
                                    f"{mean_h:.3f}", f"{step_reward:.4f}",
                                    f"{stats['kl']:.5f}", f"{ppo.lr:.2e}", f"{sps:.0f}"])

        if it % 20 == 0 or it == args.iters - 1:
            print(f"[{it:5d}/{args.iters}] r={mean_r:7.3f} len={mean_len:6.1f} "
                  f"step_r={step_reward:6.4f} vx_err={mean_vx:5.3f} h={mean_h:5.3f} "
                  f"kl={stats['kl']:.4f} lr={ppo.lr:.1e} sps={sps:.0f}", flush=True)

        # ---- 保存 ----
        if mean_r > best and not np.isnan(mean_r):
            best = mean_r
            torch.save(ppo.ac.state_dict(), os.path.join(here, args.out, "policy.pt"))
            np.savez(os.path.join(here, args.out, "obs_norm.npz"),
                     mean=norm.mean, var=norm.var, count=norm.count)

    torch.save(ppo.ac.state_dict(), os.path.join(here, args.out, "policy_final.pt"))
    print(f"[done] total env steps = {total_steps}, elapsed = {time.time() - t0:.0f}s")

    # ---- 画训练曲线 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        rows = list(csv.DictReader(open(log_path, encoding="utf-8")))
        iters = [int(r["iter"]) for r in rows]
        step_r = [float(r["mean_step_reward"]) for r in rows]
        ep_len = [float(r["mean_ep_len"]) for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(iters, step_r)
        axes[0].set_title("平均每步奖励")
        axes[0].set_xlabel("迭代")
        axes[0].axvline(args.stand_iters, ls="--", c="gray")
        axes[1].plot(iters, ep_len)
        axes[1].set_title("平均回合长度（控制步）")
        axes[1].set_xlabel("迭代")
        axes[1].axvline(args.stand_iters, ls="--", c="gray")
        fig.tight_layout()
        fig.savefig(os.path.join(here, args.out, "reward_curve.png"), dpi=140)
        print(f"[plot] {args.out}/reward_curve.png")
    except Exception as ex:
        print("[warn] 画图失败:", ex)


if __name__ == "__main__":
    main()
