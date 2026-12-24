"""Evaluate the headless get-up policy on fixed spawn modes (no hardware I/O).

Run with GPU env:
    python3070.cmd eval_policy.py --checkpoint <model.pt> --num-envs 64 --out eval.json

Metrics are computed in simulation on native model dynamics driven by MuJoCo
Warp.  An episode succeeds when, during the final 2 seconds, the trunk stays
above 85 mm, tilt <= 20 deg, linear speed <= 0.15 m/s and angular speed <= 1.5
rad/s.  The official ONNX is separately consistency-checked against this model.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "12_复刻参考/microduck-replica/software/training/src"
sys.path.insert(0, str(SRC))

import torch  # noqa: E402

import mjlab.tasks  # noqa: E402,F401  (populates task registry)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

TASK = "Mjlab-HeadlessGetUp-Flat-MicroDuck-HD1910"
MODE_PROBS = {
    "standing": {"standing_prob": 1.0},
    "sitting": {"sitting_prob": 1.0},
    "face_down": {"face_down_prob": 1.0},
    "face_up": {"face_up_prob": 1.0},
    "side": {"side_prob": 1.0},
    "random": {"random_prob": 1.0},
    "crouch": {"crouch_prob": 1.0},
    "mixed": {
        "standing_prob": 0.12, "sitting_prob": 0.08, "face_down_prob": 0.14,
        "face_up_prob": 0.16, "side_prob": 0.16, "random_prob": 0.29, "crouch_prob": 0.05,
    },
}


def _set_probs(env: ManagerBasedRlEnv, probs: dict[str, float]) -> None:
    term = env.event_manager.get_term_cfg("set_ground_state")
    for key in ("standing_prob", "sitting_prob", "face_down_prob", "face_up_prob",
                "side_prob", "random_prob", "crouch_prob"):
        term.params[key] = float(probs.get(key, 0.0))


def _state(env: ManagerBasedRlEnv):
    data = env.scene["robot"].data
    origin_z = env.scene.terrain.env_origins[:, 2]
    z = data.root_link_pos_w[:, 2] - origin_z
    quat = data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
    tilt = torch.acos(cos_tilt.clamp(-1.0, 1.0))
    lin = torch.linalg.vector_norm(data.root_link_lin_vel_w[:, :2], dim=1)
    ang = torch.linalg.vector_norm(data.root_link_ang_vel_w, dim=1)
    return z.detach(), tilt.detach(), lin.detach(), ang.detach()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--hold-steps", type=int, default=100)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--modes", default="standing,sitting,crouch,face_down,face_up,side,random,mixed")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    env_cfg = load_env_cfg(TASK, play=True)
    env_cfg.scene.num_envs = a.num_envs
    env_cfg.episode_length_s = max(12.0, a.steps * 0.02 + 2.0)
    # Freeze curricula so eval uses exactly the probability bucket we choose.
    env_cfg.curriculum = {}
    env_cfg.events["push_robot"].params["velocity_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0)}
    # Eval always uses the full tilt envelope and fully uniform joint posture,
    # independent of the last training curriculum stage.
    gp = env_cfg.events["set_ground_state"].params
    gp["random_tilt_min_deg"] = 0.0
    gp["random_tilt_max_deg"] = 180.0
    gp["random_uniform_joint_prob"] = 1.0
    agent_cfg = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(env_cfg, device=a.device)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(TASK)
    from dataclasses import asdict
    runner = runner_cls(vec_env, asdict(agent_cfg), None, a.device)
    runner.load(str(a.checkpoint))
    policy = runner.alg.actor
    policy.eval()

    results = {}
    for mode in a.modes.split(","):
        _set_probs(env, MODE_PROBS[mode])
        obs, _ = vec_env.reset()
        zs, ts, ls, angs = [], [], [], []
        with torch.no_grad():
            for step in range(a.steps):
                z, tilt, lin, ang = _state(env)
                zs.append(z); ts.append(tilt); ls.append(lin); angs.append(ang)
                actions = policy(obs)
                obs, rew, dones, extras = vec_env.step(actions)
        z = torch.stack(zs, dim=1)  # [N, T]
        tilt = torch.stack(ts, dim=1)
        lin = torch.stack(ls, dim=1)
        ang = torch.stack(angs, dim=1)
        good = (z >= 0.085) & (tilt <= math.radians(20.0)) & (lin <= 0.15) & (ang <= 1.5)
        hold = good[:, -a.hold_steps:].all(dim=1)
        z_init, tilt_init = z[:, 0], tilt[:, 0]
        fallen = (tilt_init > math.radians(25.0)) | (z_init < 0.085)
        denom = max(1, int(fallen.sum().item()))
        res = {
            "envs": a.num_envs,
            "success_all": float(hold.float().mean().item()),
            "success_count": int(hold.sum().item()),
            "fallen_count": int(fallen.sum().item()),
            "success_fallen": float(hold[fallen].float().mean().item()) if fallen.any() else None,
            "success_standing": float(hold[~fallen].float().mean().item()) if (~fallen).any() else None,
            "initial_tilt_deg_mean": float(torch.rad2deg(tilt_init).mean().item()),
            "initial_z_m_mean": float(z_init.mean().item()),
            "final_z_m_mean": float(z[:, -a.hold_steps:].mean().item()),
            "final_tilt_deg_mean": float(torch.rad2deg(tilt[:, -a.hold_steps:].mean()).item()),
            "final_lin_speed_mean": float(lin[:, -a.hold_steps:].mean().item()),
            "final_ang_speed_mean": float(ang[:, -a.hold_steps:].mean().item()),
            "hold_steps_mean": float(good.sum(dim=1).float().mean().item()),
        }
        results[mode] = res
        print(mode.replace("_", "-"), json.dumps(res, ensure_ascii=False), flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"checkpoint": str(a.checkpoint.resolve()), "steps": a.steps,
                                 "hold_steps": a.hold_steps, "results": results}, ensure_ascii=False, indent=2),
                     encoding="utf-8")
    env.close()


if __name__ == "__main__":
    main()
