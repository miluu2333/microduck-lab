"""
record.py —— 用训练好的策略渲染一段视频（GIF + 可选 mp4）

用法：
    py record.py --policy runs/policy.pt --seconds 8 --out ../05_数据与图表/runs_a1.gif

注意：MuJoCo 的离屏渲染在 Windows 上需要可用的 OpenGL 上下文；
如果在无桌面的环境里跑，会报 GL 相关错误，此时改用截图帧（--no-render 只打印状态）也可以。
"""
import argparse
import os
import sys

import numpy as np
import torch

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

import mujoco  # noqa: E402

from env_a1 import A1Env, build_torque_model, NUM_OBS, NUM_ACT, CTRL_DT  # noqa: E402
from ppo import ActorCritic  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="runs_a1/policy.pt")
    ap.add_argument("--norm", default="runs_a1/obs_norm.npz")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--cmd", type=float, nargs=3, default=[0.6, 0.0, 0.0], help="vx vy wz")
    ap.add_argument("--out", default="../05_数据与图表/runs_a1.gif")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()

    xml = build_torque_model(os.path.join(here, "assets", "unitree_a1", "a1.xml"))
    env = A1Env(xml, seed=7, episode_s=args.seconds + 2)
    env.cmd_enabled = True
    env.cmd_scale = 1.0

    ac = ActorCritic(NUM_OBS, NUM_ACT)
    state = torch.load(os.path.join(here, args.policy), map_location="cpu")
    ac.load_state_dict(state)
    ac.eval()

    norm_path = os.path.join(here, args.norm)
    if os.path.exists(norm_path):
        d = np.load(norm_path)
        mean, std = d["mean"], np.sqrt(d["var"] + 1e-8)
    else:
        mean, std = np.zeros(NUM_OBS), np.ones(NUM_OBS)

    obs = env.reset()
    env.commands = np.array(args.cmd, dtype=np.float64)

    renderer = None
    frames = []
    try:
        renderer = mujoco.Renderer(env.model, height=args.height, width=args.width)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(env.model, cam)
        cam.distance, cam.elevation, cam.azimuth = 1.6, -18, 135
        cam.lookat[:] = [0.0, 0.0, 0.25]
    except Exception as ex:
        print("[warn] 渲染器初始化失败，改为只打印状态：", ex)

    n_steps = int(args.seconds / CTRL_DT)
    total_vx = 0.0
    for t in range(n_steps):
        obs_n = ((obs - mean) / std).astype(np.float32)
        with torch.no_grad():
            mean_a, _, _ = ac(torch.as_tensor(obs_n).unsqueeze(0))
        action = mean_a.squeeze(0).numpy()      # 确定性动作（取均值）
        obs, r, term, trunc = env.step(action)
        env.commands = np.array(args.cmd, dtype=np.float64)   # 固定指令，便于观察跟踪
        total_vx += env.v_body_x()
        if renderer is not None and t % max(1, int(1 / (CTRL_DT * args.fps))) == 0:
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render().copy())
        if term or trunc:
            print(f"[info] 回合在 {t} 步结束（原因={'摔倒' if term else '超时'}）")
            break

    print(f"[metric] 平均前向速度 = {total_vx / max(1, t + 1):.3f} m/s, 指令 vx = {args.cmd[0]} m/s")

    if frames:
        from PIL import Image
        out = args.out if os.path.isabs(args.out) else os.path.join(here, args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(out, save_all=True, append_images=imgs[1:],
                     duration=int(1000 / args.fps), loop=0)
        print(f"[out] 视频已保存：{out} （{len(frames)} 帧）")


if __name__ == "__main__":
    main()
