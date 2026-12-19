"""Calculate a bilateral bent-knee posture with both feet fixed in world space."""
import json
from pathlib import Path
import re

import mujoco
import numpy as np
from scipy.optimize import least_squares
from assembly_model import build_robot_spec
from mjlab_microduck.robot.microduck_constants import HOME_FRAME

model = build_robot_spec().compile()
data = mujoco.MjData(model)
actuator_ids = model.actuator_trnid[:, 0]
q_indices = model.jnt_qposadr[actuator_ids]
for joint_id in actuator_ids:
    joint = data.joint(int(joint_id))
    for pattern, position in HOME_FRAME.joint_pos.items():
        if re.fullmatch(pattern, joint.name):
            joint.qpos[0] = position
            break
mujoco.mj_forward(model, data)
initial = data.qpos.copy()
foot_sites = [model.site(name).id for name in ('left_foot', 'right_foot')]
foot_position = data.site_xpos[foot_sites].copy()
foot_rotation = data.site_xmat[foot_sites].copy()
leg_indices = np.array([0, 1, 2, 3, 4, 9, 10, 11, 12, 13])
leg_q_indices = q_indices[leg_indices]
leg_home = initial[leg_q_indices]
bounds = model.jnt_range[actuator_ids[leg_indices]].T.copy()
bounds[0] += 0.015
bounds[1] -= 0.015


def solve(depth, guess):
    data.qpos[:] = initial
    data.qpos[2] += depth

    def error(x):
        data.qpos[0] = x[-1]
        data.qpos[leg_q_indices] = x[:-1]
        mujoco.mj_forward(model, data)
        return np.r_[((data.site_xpos[foot_sites]-foot_position)*180).ravel(),
                     ((data.site_xmat[foot_sites]-foot_rotation)*0.65).ravel(),
                     0.06*(x[:-1]-leg_home), 9*x[-1]]
    limits = np.column_stack((bounds, [-0.018, 0.018]))
    solution = least_squares(error, np.clip(guess, limits[0]+1e-5, limits[1]-1e-5),
                             bounds=limits, max_nfev=800)
    error(solution.x)
    delta = data.qpos[q_indices] - initial[q_indices]
    foot_error = np.max(np.linalg.norm(data.site_xpos[foot_sites]-foot_position, axis=1))
    return dict(depth_m=depth, joint_delta_rad=delta.tolist(), foot_error_mm=1000*foot_error,
                trunk_fore_aft_mm=1000*solution.x[-1], cost=solution.cost)


if __name__ == '__main__':
    guess = np.r_[leg_home + [0,0,0.12,-0.28,0.12,0,0,-0.12,0.28,-0.12], 0.0]
    results = [solve(depth, guess) for depth in (-0.01,-0.015,-0.020,-0.025)]
    best = results[-1]
    print(json.dumps(results, indent=2))
    assert best['foot_error_mm'] < 3.0
    Path('squat_reference.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
