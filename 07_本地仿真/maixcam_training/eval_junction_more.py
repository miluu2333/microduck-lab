"""Junction (90 degree) evaluation with more samples than the 24-trial gate.

The shipped eval_junction.py runs 24 environments once (12 left, 12 right) at
seed 9503, so a 23/24 result is one trial away from "complete" while the
baseline itself varies between 22 and 24 across runs. This variant enlarges the
sample and repeats over several seeds so the gate can be judged on a rate
instead of a single draw.
"""
import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from evaluate import (ManagerBasedRlEnv, RslRlVecEnvWrapper, WarmStartRunner,
                      configure_torch_backends, make_cfg, runner_cfg)


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def trial(env, wrapper, actor, seed):
    env.seed(seed)
    wrapper.reset()
    n = env.num_envs
    device = env.device
    robot = env.scene['robot']
    cs = env.command_manager
    tw = cs.get_term('twist')
    hd = cs.get_term('head_pose')
    bd = cs.get_term('body_pose')
    for t in (tw, hd, bd):
        t.time_left.fill_(10000)
    sign = torch.ones(n, device=device)
    sign[n // 2:] = -1
    done = torch.zeros_like(sign, dtype=torch.bool)
    peak = torch.zeros_like(sign)
    tilt = torch.zeros_like(sign)
    stop = torch.zeros_like(done)
    arrival = torch.full_like(sign, -1)
    goal = None
    for tick in range(400):
        tw.vel_command_b.zero_()
        tw.height_target.zero_()
        tw.is_world_env.fill_(False)
        tw.is_standing_env.fill_(False)
        hd.command.zero_()
        if tick == 50:
            goal = wrap(robot.data.heading_w.clone() + sign * math.pi / 2)
            origin = robot.data.root_link_pos_w[:, :2].clone()
        if 50 <= tick < 330 and goal is not None:
            err = wrap(goal - robot.data.heading_w)
            newly = (sign * err <= math.radians(4)) & ~stop
            arrival[newly] = (tick - 50) * .02
            stop |= newly
            tw.vel_command_b[:, 2] = torch.where(stop, 0., sign * (1.4 * err.abs()).clamp(.35, .6))
        obs = env.observation_manager.compute_group('actor')
        _, _, ended, _ = wrapper.step(actor.mlp(actor.obs_normalizer(obs)))
        done |= ended.bool()
        if tick >= 50:
            peak = torch.maximum(peak, torch.linalg.norm(robot.data.root_link_pos_w[:, :2] - origin, dim=1))
            tilt += (robot.data.projected_gravity_b[:, 2] > -.9063).float()
    err = wrap(goal - robot.data.heading_w) * 180 / math.pi
    return [dict(direction='left' if i < n // 2 else 'right', seed=seed, trial=i % (n // 2),
                 end_error_deg=float(err[i]), max_drift_m=float(peak[i]), arrival_s=float(arrival[i]),
                 terminated=bool(done[i]),
                 passed=bool(stop[i] and not done[i] and tilt[i] <= 17 and peak[i] < .15 and err[i].abs() <= 12))
            for i in range(n)]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('checkpoints', type=Path, nargs='+')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--envs', type=int, default=96, help='total envs per seed (split half left/right)')
    p.add_argument('--seeds', type=int, nargs='+', default=[9503, 9513, 9523])
    a = p.parse_args()
    torch.set_num_threads(2)
    configure_torch_backends()
    c = make_cfg(play=True)
    c.scene.num_envs = a.envs
    env = ManagerBasedRlEnv(c, device='cuda:0')
    ag = runner_cfg()
    w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
    runner = WarmStartRunner(w, asdict(ag), device=env.device)
    report = {}
    with torch.inference_mode():
        for path in a.checkpoints:
            actor = runner.alg.actor
            actor.load_state_dict(torch.load(path, map_location=env.device, weights_only=False)['actor_state_dict'])
            actor.eval()
            rows = []
            for seed in a.seeds:
                rows += trial(env, w, actor, seed)
            left = [r for r in rows if r['direction'] == 'left']
            right = [r for r in rows if r['direction'] == 'right']
            summary = dict(trials=len(rows), passed=sum(r['passed'] for r in rows),
                           left_passed=sum(r['passed'] for r in left), left_trials=len(left),
                           right_passed=sum(r['passed'] for r in right), right_trials=len(right),
                           rows=rows)
            report[str(path)] = summary
            print(f"{path} {summary['passed']}/{summary['trials']} "
                  f"(L {summary['left_passed']}/{summary['left_trials']}, R {summary['right_passed']}/{summary['right_trials']})",
                  flush=True)
    a.out.write_text(json.dumps(report, indent=2))
    env.close()
