"""Create a 61-in / 10-leg actor warm start from the verified guided_239 stand policy.

Only the three hidden MLP layers, the observation normalizer and the ten leg rows
of the output layer are transferred.  The head output rows [5:9] are dropped and
the action noise std is reset to 0.65 rad for get-up exploration.  Critic and
optimizer moments remain fresh (from the supplied skeleton checkpoint).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "07_本地仿真/maixcam_training/logs/rsl_rl/microduck_maixcam_posture/2026-12-06_01-37-05_guided_resume/model_239.pt"
LEG_ROWS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
DELTA_HOME = [0.0, 0.0, 0.4, 0.0, -0.4, 0.0, 0.0, -0.4, 0.0, 0.4]


def _source_actor_output(src: dict, obs: torch.Tensor) -> torch.Tensor:
    x = (obs - src["obs_normalizer._mean"]) / src["obs_normalizer._std"]
    for i in (0, 2, 4):
        x = torch.nn.functional.elu(
            torch.nn.functional.linear(x, src[f"mlp.{i}.weight"], src[f"mlp.{i}.bias"])
        )
    return torch.nn.functional.linear(x, src["mlp.6.weight"], src["mlp.6.bias"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skeleton", type=Path, required=True, help="a model_*.pt from the new 10-axis task")
    ap.add_argument("--out", type=Path, default=HERE / "runs/main_v1/logs/rsl_rl/microduck_headless_getup/parent_warm/model_0.pt")
    ap.add_argument("--std", type=float, default=0.65)
    ap.add_argument("--no-align", action="store_true", help="do not shift output bias to the balanced reference")
    a = ap.parse_args()
    skel = torch.load(a.skeleton, map_location="cpu", weights_only=False)
    src = torch.load(SOURCE, map_location="cpu", weights_only=False)["actor_state_dict"]
    sd = skel["actor_state_dict"]
    for key in ("mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias"):
        if sd[key].shape != src[key].shape:
            raise ValueError(f"shape mismatch {key}: {sd[key].shape} vs {src[key].shape}")
        sd[key] = src[key].clone()
    for key in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
        sd[key] = src[key].clone()
    sd["mlp.6.weight"] = src["mlp.6.weight"][LEG_ROWS].clone()
    sd["mlp.6.bias"] = src["mlp.6.bias"][LEG_ROWS].clone()
    if not a.no_align:
        # Make the old stand feedback policy start on our measured R6 stance
        # instead of its old 14-axis HOME equilibrium.  Canonical obs:
        # zero gyro, upright projected gravity, joint_pos_rel = +0.4/-0.4 delta,
        # zero velocities/actions/commands.
        obs_bal = torch.zeros(61)
        obs_bal[3:6] = torch.tensor([0.0, 0.0, -1.0])
        obs_bal[6:20] = torch.tensor([0.0, 0.0, 0.4, 0.0, -0.4, 0, 0, 0, 0, 0.0, 0.0, -0.4, 0.0, 0.4])
        cur = _source_actor_output(src, obs_bal.unsqueeze(0))[0, LEG_ROWS]
        desired = torch.tensor(DELTA_HOME)
        sd["mlp.6.bias"] = sd["mlp.6.bias"] + (desired - cur)
    sd["distribution.std_param"] = torch.full_like(sd["distribution.std_param"], a.std)
    # Keep the fresh critic random initialisation; old critic uses 76-D privileged obs.
    # Start with clean optimizer moments (scheduler config is task-provided).
    skel["optimizer_state_dict"]["state"] = {}
    skel["iter"] = 0
    if "env_state" in skel.get("infos", {}):
        skel["infos"]["env_state"]["common_step_counter"] = 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(skel, a.out)
    info = {
        "source_actor": str(SOURCE),
        "skeleton": str(a.skeleton),
        "output": str(a.out),
        "transferred": ["mlp.0", "mlp.2", "mlp.4", "actor.obs_normalizer", "mlp.6 leg rows"],
        "dropped_head_rows": [5, 6, 7, 8],
        "initial_action_std_rad": a.std,
        "output_bias_aligned_to_balanced_stance": not a.no_align,
        "critic": "fresh 62-D critic from skeleton; old critic is 76-D and incompatible",
    }
    (a.out.parent / "warmstart.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
