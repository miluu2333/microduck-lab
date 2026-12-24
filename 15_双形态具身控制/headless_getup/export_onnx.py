"""Export a trained headless checkpoint to the drop-in 61->14 deployment ONNX.

The actor is genuinely 61->10.  This wrapper pads the four removed neck/head
action slots with exact zeros, restoring the 14-target format used by the
existing MaixCAM runtime and ``guided_239_sim.onnx`` metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "12_复刻参考/microduck-replica/software/training/src"
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

import mjlab.tasks  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

TASK = "Mjlab-HeadlessGetUp-Flat-MicroDuck-HD1910"
ASSET_NAMES = (
    "left_hip_yaw,left_hip_roll,left_hip_pitch,left_knee,left_ankle,"
    "neck_pitch,head_pitch,head_yaw,head_roll,"
    "right_hip_yaw,right_hip_roll,right_hip_pitch,right_knee,right_ankle"
)
DEFAULT_POS = "0.000,-0.0873,-0.4579,-0.0049,0.4530,0.3491,0.3491,0.000,0.000,0.000,0.0873,0.4579,0.0049,-0.4530"


class DeployAdapter(torch.nn.Module):
    def __init__(self, actor_onnx: torch.nn.Module):
        super().__init__()
        self.actor_onnx = actor_onnx

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        legs = self.actor_onnx(obs)
        zeros = legs.new_zeros((legs.shape[0], 4))
        # 0..4 left leg, 5..8 removed neck/head (exact zeros), 9..13 right leg
        return torch.cat([legs[:, :5], zeros, legs[:, 5:]], dim=1)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    a.out = a.out.resolve()
    a.out.parent.mkdir(parents=True, exist_ok=True)

    env_cfg = load_env_cfg(TASK, play=True)
    env_cfg.scene.num_envs = 8
    env_cfg.curriculum = {}
    env_cfg.events["push_robot"].params["velocity_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0)}
    agent_cfg = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(env_cfg, device=a.device)
    vec = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(TASK)(vec, asdict(agent_cfg), None, a.device)
    runner.load(str(a.checkpoint))
    actor = runner.alg.actor
    actor.eval()
    obs, _ = vec.reset()
    sample_obs = obs["actor"].detach().clone()
    second_obs, _ = vec.reset()
    sample_obs = torch.cat([sample_obs, second_obs["actor"].detach()], dim=0)
    # Add canonical upright/zero-command vectors and some noise probes.
    probes = torch.zeros((8, 61), device=sample_obs.device)
    probes[:, 3:6] = torch.tensor([0.0, 0.0, -1.0], device=sample_obs.device)
    probes[1, 6:20] = torch.tensor([0.0, 0.0, 0.4, 0.0, -0.4, 0, 0, 0, 0, 0.0, 0.0, -0.4, 0.0, 0.4], device=sample_obs.device)
    probes[2:] = sample_obs[:6]
    raw = torch.cat([sample_obs, probes], dim=0)
    raw = torch.clamp(raw + 0.15 * torch.randn_like(raw), -20.0, 20.0)

    actor_onnx = actor.as_onnx(verbose=False).eval()
    adapter = DeployAdapter(actor_onnx).eval()
    with torch.no_grad():
        reference = adapter(raw).cpu().numpy()

    dummy = torch.zeros((1, 61), device=a.device)
    torch.onnx.export(
        adapter,
        (dummy,),
        str(a.out),
        opset_version=18,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        do_constant_folding=True,
        dynamo=False,
    )

    model = onnx.load(str(a.out))
    metadata = {
        "joint_names": ASSET_NAMES,
        "joint_stiffness": ",".join(["1.0"] * 14),
        "joint_damping": ",".join(["0.0"] * 14),
        "default_joint_pos": DEFAULT_POS,
        "command_names": "twist,head_pose,body_pose",
        "observation_names": "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command,head_command,body_command",
        "action_scale": "1.0",
        "microduck_control_hz": "50",
        "headless_legs_only": "1",
        "removed_head_slots": "5,6,7,8",
        "source_checkpoint": str(a.checkpoint.resolve()),
        "source_checkpoint_sha256": sha256(a.checkpoint),
        "training_task": TASK,
        "note": "61->10 trained actor; head outputs 5..8 are forced exact zero; pose target deltas vs default: left hip_pitch +0.4, ankle -0.4; right hip_pitch -0.4, ankle +0.4",
    }
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.checker.check_model(model)
    onnx.save(model, str(a.out))

    sess = ort.InferenceSession(str(a.out), providers=["CPUExecutionProvider"])
    actual = sess.run(None, {sess.get_inputs()[0].name: raw.cpu().numpy()})[0]
    max_err = float(np.max(np.abs(actual - reference)))
    head_max = float(np.max(np.abs(actual[:, 5:9]))) if len(actual) else 0.0
    assert actual.shape == (len(raw), 14), actual.shape
    assert max_err < 3e-4, max_err
    assert head_max == 0.0, head_max
    # single-env request as used by the MaixCAM runtime
    one = sess.run(None, {sess.get_inputs()[0].name: raw[:1].cpu().numpy()})[0]
    assert one.shape == (1, 14), one.shape
    result = {
        "onnx": str(a.out), "bytes": a.out.stat().st_size, "sha256": sha256(a.out),
        "checkpoint": str(a.checkpoint.resolve()), "checkpoint_sha256": sha256(a.checkpoint),
        "input": "obs [batch,61] float32", "output": "actions [batch,14] float32",
        "leg_outputs": "indices 0-4, 9-13; head indices 5-8 exact zero",
        "single_sample_output_shape": list(one.shape),
        "onnxruntime_vs_torch_max_abs": max_err, "head_outputs_max_abs": head_max,
        "metadata": metadata,
    }
    (a.out.with_suffix(".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    env.close()


if __name__ == "__main__":
    main()
