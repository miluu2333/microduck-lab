"""Record a scheduled basic posture from the stock policy and stock dynamics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
PROJECT = SIM.parent
sys.path.insert(0, str(SIM))
from run_policy import PolicyInference, load_bam_model, load_mujoco_with_bam


def record(name: str):
    sitting = name == 'sit_rise'
    policy_file = PROJECT / '04_预训练策略' / ('alpha_sitstand.onnx' if sitting else 'velstand.onnx')
    stock = PROJECT / '01_官方仓库/microduck_rl'
    scene = stock / 'src/mjlab_microduck/robot/microduck/scene.xml'
    model, data, bam, _ = load_mujoco_with_bam(str(scene), load_bam_model(200, 7.4, None), 0.005, 0.1, 6.0)
    controller = PolicyInference(model, data, bam_ctrl=bam, new_cmd_obs=True,
                                 use_projected_gravity=True,
                                 **{('sitstand_onnx_path' if sitting else 'walking_onnx_path'): str(policy_file)})
    mujoco.mj_resetDataKeyframe(model, data, model.key('STAND').id)
    controller.set_position_targets(controller.default_pose)
    mujoco.mj_forward(model, data)
    states, velocities, observations, actions = [], [], [], []
    for tick in range(485):
        if sitting and tick in (85, 285):
            controller.toggle_sit()
        if not sitting:
            elapsed = (tick - 85) * 0.02
            level = np.clip(min(elapsed / 1.25, (4.0 - elapsed) / 1.25), 0, 1)
            controller.body_cmd[2] = -0.025 * level
            controller._update_command()
        observation = controller.get_observations()
        action = controller.infer()
        controller.apply_action(action)
        for _ in range(4):
            bam.update()
            mujoco.mj_step(model, data)
        if tick >= 35:
            states.append(data.qpos.copy())
            velocities.append(data.qvel.copy())
            observations.append(observation)
            actions.append(action)
    qpos = np.asarray(states)
    z = qpos[:, 2]
    start, low, end = (float(np.median(z[a:b])) for a, b in ((10, 45), (165, 230), (380, 445)))
    meta = dict(policy=policy_file.name, policy_sha256=hashlib.sha256(policy_file.read_bytes()).hexdigest(),
                control_hz=50, frames=len(qpos), bam=True, start_z_m=start, hold_z_m=low,
                end_z_m=end, stable_height_profile=start - low >= 0.012 and abs(end - start) <= 0.01,
                schedule=dict(down_requested_s=1.0, up_requested_s=5.0))
    print(name, meta)
    out = HERE / 'posture_recordings'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f'{name}.npz', qpos=qpos, qvel=np.asarray(velocities),
                        obs=np.asarray(observations), action=np.asarray(actions), time=np.arange(len(qpos)) * 0.02)
    (out / f'{name}.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')


if __name__ == '__main__':
    for name in ('sit_rise', 'squat_rise'):
        record(name)