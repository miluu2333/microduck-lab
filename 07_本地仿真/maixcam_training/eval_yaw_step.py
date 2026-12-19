"""Yaw-rate step response of a policy: can an outer heading loop actually steer it?

For each command wz (rad/s) hold vx/wz constant, let the policy settle, then
compare commanded vs achieved root yaw rate: transfer gain, sign agreement and
saturation. This decides whether a classical PID on heading error has any
authority at all.
"""
import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch

from evaluate import (ManagerBasedRlEnv, RslRlVecEnvWrapper, WarmStartRunner,
                      configure_torch_backends, make_cfg, runner_cfg)

COMMANDS = [-0.6, -0.45, -0.3, -0.15, 0.15, 0.3, 0.45, 0.6]
SPEEDS = [0.0, 0.12]
SETTLE, HOLD = 40, 120


def run(env, wrapper, actor, vx, wz):
    wrapper.reset()
    n = env.num_envs
    dev = env.device
    robot = env.scene['robot']
    cs = env.command_manager
    tw = cs.get_term('twist')
    hd = cs.get_term('head_pose')
    bd = cs.get_term('body_pose')
    for t in (tw, hd, bd):
        t.time_left.fill_(10000)
    rates = []
    for tick in range(SETTLE + HOLD):
        tw.vel_command_b.zero_()
        tw.vel_command_b[:, 0] = vx
        tw.vel_command_b[:, 2] = wz
        tw.height_target.zero_()
        tw.is_world_env.fill_(False)
        tw.is_standing_env.fill_(False)
        hd.command.zero_()
        obs = env.observation_manager.compute_group('actor')
        _, _, ended, _ = wrapper.step(actor.mlp(actor.obs_normalizer(obs)))
        if tick >= SETTLE:
            rates.append(robot.data.root_link_ang_vel_w[:, 2].clone())
    stacked = torch.stack(rates)
    return float(stacked.mean()), float(stacked.std())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('checkpoints', type=Path, nargs='+')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--envs', type=int, default=32)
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
            for vx in SPEEDS:
                for cmd in COMMANDS:
                    mean, std = run(env, w, actor, vx, cmd)
                    rows.append(dict(vx=vx, command=cmd, achieved=round(mean, 4), std=round(std, 4),
                                     gain=round(mean / cmd, 3), same_sign=bool(mean * cmd > 0)))
            good = [r for r in rows if r['same_sign']]
            report[str(path)] = dict(rows=rows, same_sign_rate=round(len(good) / len(rows), 3))
            print(path.name, 'same_sign', f"{len(good)}/{len(rows)}", flush=True)
            for r in rows:
                print(f"  vx={r['vx']:.2f} cmd={r['command']:+.2f} -> {r['achieved']:+.3f} "
                      f"gain={r['gain']:+.2f} {'OK' if r['same_sign'] else 'REVERSED'}", flush=True)
    a.out.write_text(json.dumps(report, indent=2))
    env.close()
