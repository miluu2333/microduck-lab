"""R1-SPEED-01: measure model_4563 steady-state speed at fixed drive levels.

This is a *diagnostic* measurement script. It answers whether the speed03 gate
target (0.28 m/s) is reachable by the policy at the allowed drive levels
0.45 / 0.50 / 0.55 / 0.60, and how the speed responds to drive.

Method (kept identical to evaluate_roller.run_cell / metrics for the speed
family so the 0.55 point is directly comparable with the existing
reports/eval/gate_low_4563_speed.json):
  - play=True, ROLLER_DOMAIN=low, stage="angle", vision off
  - num_envs = trials, seed fixed, x=y=yaw=0, episode 11 s, horizon 10 s
  - forced_plan(mode="straight", level=drive)
  - steady speed = mean(|vx|) over the last 3.0 s (7-10 s), per trial
  - pass vs 0.28 = target 0.30 - 0.02, exactly evaluate_roller's speed pass
  - falls = roller_env.fallen_mask anywhere in the horizon (any_fall)

It NEVER writes drive_speed_map.json (the speed map stays verified=false).
Output: JSON at --out (default reports/team/speed/speed_curve_4563.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

import roller_course as rc
import roller_env

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGET_MPS = 0.30
PASS_MPS = 0.28  # target - 0.02, evaluate_roller.py speed gate


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_actor(runner, path: Path):
    actor = runner.alg.actor
    try:
        device = next(actor.parameters()).device
    except (AttributeError, StopIteration):
        device = actor.obs_normalizer._mean.device
    saved = torch.load(path, map_location=device, weights_only=False)
    actor.load_state_dict(saved["actor_state_dict"])
    actor.eval()
    return actor


def measure(actor, drive: float, trials: int, seed: int, device: str,
            horizon: float, tail: float) -> dict:
    """Roll one straight cell at a fixed drive and return per-trial metrics."""
    cfg = roller_env.make_cfg(play=True, stage="angle", vision=False)
    cfg.scene.num_envs = trials
    cfg.seed = seed
    cfg.episode_length_s = horizon + 1.0
    cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)
    cfg.events["reset_base"].params["pose_range"]["x"] = (0.0, 0.0)
    cfg.events["reset_base"].params["pose_range"]["y"] = (0.0, 0.0)

    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        wrapper = RslRlVecEnvWrapper(env, clip_actions=roller_env.runner_cfg().clip_actions)
        plan = rc.forced_plan(trials, env.device, mode="straight", level=float(drive))
        term = env.command_manager.get_term("roller")
        term.force_plan(plan)
        wrapper.reset()
        dt = float(env.step_dt)
        steps = int(round(horizon / dt))
        asset = env.scene["robot"]
        origins = env.scene.terrain.env_origins
        rows = []
        with torch.inference_mode():
            for _ in range(steps):
                obs = env.observation_manager.compute_group("actor")
                actions = actor.mlp(actor.obs_normalizer(obs))
                wrapper.step(actions)
                pos = asset.data.root_link_pos_w - origins
                rows.append(torch.stack((
                    pos[:, 0], pos[:, 1],
                    asset.data.root_link_lin_vel_b[:, 0],
                    asset.data.root_link_lin_vel_b[:, 1],
                    roller_env.fallen_mask(env).float(),
                ), dim=-1))
        trace = torch.stack(rows).cpu().numpy()  # [T, N, 5]
        return summarise(drive, trace, dt, horizon, tail)
    finally:
        env.close()


def summarise(drive: float, trace: np.ndarray, dt: float, horizon: float,
              tail: float) -> dict:
    x, y, vx, vy, fallen = (trace[:, :, i] for i in range(5))
    n = x.shape[1]
    n_tail = max(int(round(tail / dt)), 1)
    n_tail2 = max(int(round(2.0 / dt)), 1)
    sl = slice(max(len(vx) - n_tail, 0), None)
    sl2 = slice(max(len(vx) - n_tail2, 0), None)
    abs_vx = np.abs(vx)
    any_fall = fallen.max(axis=0) > 0
    mean_abs = abs_vx[sl].mean(axis=0)          # evaluate_roller speed definition
    mean_abs_2s = abs_vx[sl2].mean(axis=0)
    mean_signed = vx[sl].mean(axis=0)
    planar = np.sqrt(vx ** 2 + vy ** 2)
    mean_planar = planar[sl].mean(axis=0)
    tail_abs = abs_vx[sl].reshape(-1)
    tail_signed = vx[sl].reshape(-1)
    forward = x[-1] - x[0]
    drift = np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2)
    passed = (~any_fall) & (mean_abs >= PASS_MPS)

    def pct(a, q):
        return float(np.percentile(a, q))

    return dict(
        drive=float(drive),
        trials=n,
        horizon_s=float(horizon),
        steady_window_s=float(tail),
        falls=int(any_fall.sum()),
        pass_count=int(passed.sum()),
        pass_rate=float(np.mean(passed)),
        # gate-comparable summary: mean over the 20 trial-level tail means
        mean_speed=float(np.mean(mean_abs)),
        p50_speed=float(np.median(mean_abs)),
        p95_speed=pct(mean_abs, 95),
        std_speed=float(np.std(mean_abs)),
        min_speed=float(np.min(mean_abs)),
        max_speed=float(np.max(mean_abs)),
        mean_signed_vx=float(np.mean(mean_signed)),
        mean_planar_speed=float(np.mean(mean_planar)),
        mean_speed_tail2s=float(np.mean(mean_abs_2s)),
        # pooled across all 20 trials x 150 tail samples (sensitivity view)
        pooled_abs_p50=float(np.median(tail_abs)),
        pooled_abs_p95=pct(tail_abs, 95),
        pooled_signed_p50=float(np.median(tail_signed)),
        mean_forward_m=float(np.mean(forward)),
        mean_drift_m=float(np.mean(drift)),
        per_trial=dict(
            mean_abs_vx=[float(v) for v in mean_abs],
            mean_signed_vx=[float(v) for v in mean_signed],
            mean_abs_vx_tail2s=[float(v) for v in mean_abs_2s],
            forward_m=[float(v) for v in forward],
            drift_m=[float(v) for v in drift],
            fallen=[bool(v) for v in any_fall],
        ),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--drives", default="0.45,0.50,0.55,0.60")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=1216)
    p.add_argument("--horizon", type=float, default=10.0)
    p.add_argument("--tail", type=float, default=3.0)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    torch.set_num_threads(2)
    configure_torch_backends()
    drives = [float(v) for v in args.drives.split(",") if v.strip()]

    cfg = roller_env.make_cfg(play=True)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg, device=args.device)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=roller_env.runner_cfg().clip_actions)
    runner = MjlabOnPolicyRunner(wrapper, asdict(roller_env.runner_cfg()), device=args.device)
    actor = load_actor(runner, args.checkpoint)
    env.close()

    report = dict(
        scope="flat steady-speed diagnostic; NOT a gate run; drive_speed_map.json NOT written",
        task="R1-SPEED-01",
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=sha256(args.checkpoint),
        course_json_sha256=sha256(ROOT / "course.json"),
        evaluate_roller_sha256=sha256(ROOT / "evaluate_roller.py"),
        seed=args.seed,
        trials=args.trials,
        horizon_s=args.horizon,
        steady_window_s=args.tail,
        target_mps=TARGET_MPS,
        pass_mps=PASS_MPS,
        speed03_gate_level=float(rc.level_for_speed(TARGET_MPS)[0]),
        speed03_gate_reachable_assumption=bool(rc.level_for_speed(TARGET_MPS)[1]),
        speed_map=rc.speed_map().describe(),
        domain=dict(ROLLER_DOMAIN="low", stage="angle", play=True, vision=False,
                    note="play=True pins low-domain friction/bearing at midpoint; "
                         "this is the same mode as evaluate_roller.py"),
        drive_speed_map_written=False,
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        levels=[],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # Reference speeds from the unverified course.json assumption. The cached
    # DriveSpeedMap is CPU-side, so interpolate with numpy to avoid mixing
    # devices (torch.searchsorted inside DriveSpeedMap.speed requires same device).
    smap = rc.speed_map()
    levels_np = smap.levels.detach().cpu().numpy()
    speeds_np = smap.speeds.detach().cpu().numpy()

    def assumed_speed(d: float) -> float:
        return float(np.interp(d, levels_np, speeds_np))

    for i, d in enumerate(drives):
        row = measure(actor, d, args.trials, args.seed, args.device, args.horizon, args.tail)
        assumed = assumed_speed(d)
        row["assumed_ref_mps"] = assumed  # from the UNVERIFIED course.json assumption
        row["measured_minus_assumed_mps"] = row["mean_speed"] - assumed
        row["measured_over_assumed"] = (row["mean_speed"] / assumed) if assumed > 0 else None
        row["reached_pass_0_28"] = bool(row["mean_speed"] >= PASS_MPS)
        row["reached_target_0_30"] = bool(row["mean_speed"] >= TARGET_MPS)
        row["wall_s"] = round(time.time() - t0, 1)
        print(f"drive={d:.2f} assumed_ref={assumed:.3f} measured={row['mean_speed']:.4f} "
              f"ratio={row['measured_over_assumed']:.2f}", flush=True)
        report["levels"].append(row)
        # incremental write so partial evidence survives a failure
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"drive={d:.2f} mean={row['mean_speed']:.4f} p50={row['p50_speed']:.4f} "
              f"p95={row['p95_speed']:.4f} falls={row['falls']} pass_rate={row['pass_rate']:.2f}",
              flush=True)

    # validity checks
    speeds = [r["mean_speed"] for r in report["levels"]]
    report["monotonic_increasing_mean_speed"] = bool(
        all(b > a for a, b in zip(speeds, speeds[1:])))
    report["any_fall"] = bool(any(r["falls"] > 0 for r in report["levels"]))
    report["max_mean_speed"] = float(max(speeds))
    report["target_0_28_reachable_within_tested_drives"] = bool(
        report["max_mean_speed"] >= PASS_MPS)
    report["target_0_28_reachable_under_unverified_map"] = bool(
        assumed_speed(rc.level_for_speed(TARGET_MPS)[0]) >= TARGET_MPS)
    # Linear crossing estimate only if the measured curve actually reaches 0.28.
    crossing = None
    for a, b in zip(report["levels"], report["levels"][1:]):
        if a["mean_speed"] < PASS_MPS <= b["mean_speed"]:
            frac = (PASS_MPS - a["mean_speed"]) / (b["mean_speed"] - a["mean_speed"])
            crossing = a["drive"] + frac * (b["drive"] - a["drive"])
    report["estimated_drive_for_0_28_linear_interp"] = crossing
    report["wall_s"] = round(time.time() - t0, 1)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
