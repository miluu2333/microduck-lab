"""Measure the real drive -> steady-speed mapping in the simulator.

course.json ships four (drive, speed) pairs that it explicitly calls a starting
assumption. This script replaces them with a measurement: hold each drive level
on a straight line, let the robot reach its steady glide, and average the planar
speed over the last two seconds. The output is only written when every level
produced a finite, non-falling measurement.

    bash run_roller.sh eval --help                     # cell list (see below)
    python calibrate_drive.py --settle 6 --window 2

Writes drive_speed_map.json (read by roller_course.speed_map). NOT RUN YET.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

import roller_course as rc
import roller_env

HERE = Path(__file__).resolve().parent
OUT = rc.SPEED_MAP_PATH


def measure(level: float, device: str, settle: float, window: float, trials: int) -> dict:
    cfg = roller_env.make_cfg(play=True, stage="angle")
    cfg.scene.num_envs = trials
    cfg.seed = 4242
    cfg.episode_length_s = settle + window + 1.0
    for key, value in (("x", 0.0), ("y", 0.0), ("yaw", 0.0)):
        cfg.events["reset_base"].params["pose_range"][key] = (value, value)
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        plan = rc.forced_plan(trials, env.device, mode="straight", level=level)
        term = env.command_manager.get_term("roller")
        term.force_plan(plan)
        env.reset()
        dt = float(env.step_dt)
        zeros = torch.zeros((trials, 14), device=env.device)
        settle_n = int(round(settle / dt))
        window_n = int(round(window / dt))
        speeds, falls = [], False
        for k in range(settle_n + window_n):
            env.step(zeros)
            speed = torch.sqrt(env.scene["robot"].data.root_link_lin_vel_b[:, 0] ** 2
                               + env.scene["robot"].data.root_link_lin_vel_b[:, 1] ** 2)
            falls |= bool(roller_env.fallen_mask(env).any())
            if k >= settle_n:
                speeds.append(speed.cpu().numpy())
        data = np.concatenate(speeds)
        return dict(level=float(level), speed_mps=float(np.mean(data)),
                    std=float(np.std(data)), falls=falls, samples=int(data.size))
    finally:
        env.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--settle", type=float, default=6.0)
    p.add_argument("--window", type=float, default=2.0)
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    levels = rc.course()["drive_levels"]
    rows = []
    for level in levels:
        row = measure(level, args.device, args.settle, args.window, args.trials)
        rows.append(row)
        print(row, flush=True)
    if any(r["falls"] for r in rows):
        raise SystemExit("a calibration trial fell over; the map is not trustworthy")
    speeds = [r["speed_mps"] for r in rows]
    if any(b <= a for a, b in zip(speeds, speeds[1:])):
        raise SystemExit(f"drive -> speed is not monotonic: {speeds}")
    payload = dict(
        verified=True,
        source=(f"measured in sim: straight glide, settle {args.settle}s, "
                f"mean planar speed over the last {args.window}s, "
                f"{args.trials} trials per level, {time.strftime('%Y-%m-%d %H:%M')}"),
        points=[[r["level"], round(r["speed_mps"], 5)] for r in rows],
        std=[round(r["std"], 5) for r in rows],
        note=("This is a simulation measurement of the MaixCAM roller assembly, "
              "not a real-robot calibration."),
    )
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
