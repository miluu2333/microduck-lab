# -*- coding: utf-8 -*-
"""Replay a stored task trajectory through the contact (leg) odometry and score
it against the MuJoCo trunk truth.

Read-only: no controller change, no motor interface. Answers one question:
would leg odometry have measured the distance the step counter is guessing?

The estimator is `07_本地仿真/maixcam_training/contact_odom/contact_odom.py`
(the anchor-lowest-sole-point algorithm, same rules as upstream
`microduck/odometry`), fed the recorded joint angles and trunk quaternion.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "07_本地仿真" / "maixcam_training" / "contact_odom"))
from contact_odom import Odometry  # noqa: E402

from mount_bench import Bench  # noqa: E402

JOINT_NAMES = ('left_hip_yaw', 'left_hip_roll', 'left_hip_pitch', 'left_knee', 'left_ankle',
               'right_hip_yaw', 'right_hip_roll', 'right_hip_pitch', 'right_knee', 'right_ankle')


def run(folder, model, dt=0.02):
    with np.load(Path(folder) / 'trajectory.npz') as z:
        qpos = z['qpos']
    adr = {}
    for name in JOINT_NAMES:
        jid = model.joint(name).id
        adr[name] = int(model.jnt_qposadr[jid])
    odom = Odometry()
    rows, switches, invalid = [], 0, 0
    est0 = truth0 = None
    for i, q in enumerate(qpos):
        angles = {n: float(q[a]) for n, a in adr.items()}
        try:
            out = odom.update(i * dt, angles, q[3:7])
        except ValueError:
            invalid += 1
            continue
        if out['status'] == 'switch':
            switches += 1
        est = np.array([out['x_m'], out['y_m']])
        truth = q[:2]
        if est0 is None:
            est0, truth0 = est.copy(), truth.copy()
        rows.append((i, est - est0, truth - truth0))
    idx = np.array([r[0] for r in rows])
    est = np.array([r[1] for r in rows])
    truth = np.array([r[2] for r in rows])
    err = np.linalg.norm(est - truth, axis=1) * 1000.0

    # split by motion: walking ticks are those where truth moves > 0.5 mm/tick
    step = np.linalg.norm(np.diff(truth, axis=0), axis=1) * 1000.0
    moving = np.concatenate([[False], step > 0.5])

    # every 20 ticks of walking = one pulse; the controller counts pulses, so
    # the step counter's distance is (pulses x nominal step). Nominal step is
    # 2 cm by contract.
    walk_ticks = int(moving.sum())
    counted_cm = walk_ticks / 20.0 * 2.0
    truth_cm = float(np.linalg.norm(truth[-1])) * 100.0
    truth_path_cm = float(np.linalg.norm(np.diff(truth, axis=0), axis=1).sum() * 100.0)
    est_path_cm = float(np.linalg.norm(np.diff(est, axis=0), axis=1).sum() * 100.0)
    return dict(
        frames=len(rows), invalid=invalid, anchor_switches=switches,
        truth_path_cm=round(truth_path_cm, 2),
        truth_end_cm=round(truth_cm, 2),
        est_end_cm=round(float(np.linalg.norm(est[-1])) * 100.0, 2),
        end_error_cm=round(float(err[-1]) / 10.0, 2),
        max_error_cm=round(float(err.max()) / 10.0, 2),
        error_moving_cm=round(float(err[moving].max()) / 10.0, 2) if moving.any() else 0.0,
        path_ratio=round(est_path_cm / truth_path_cm, 3) if truth_path_cm > 1 else None,
        step_counter_cm=round(counted_cm, 2),
        step_counter_end_error_cm=round(abs(counted_cm - truth_cm), 2),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folders', nargs='+')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    b = Bench(None)
    out = {}
    try:
        for folder in args.folders:
            out[folder] = run(folder, b.m)
    finally:
        b.close()
    text = json.dumps(out, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
