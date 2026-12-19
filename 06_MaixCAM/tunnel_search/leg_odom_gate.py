# -*- coding: utf-8 -*-
"""Leg odometry variants on recorded trajectories: does gating the anchor
switch during in-place turns remove the drift?

The base estimator is `contact_odom.Odometry` (anchor = lowest sole corner,
switch confirmed for 19 ms). This script replays a stored task trajectory
through it with one change at a time and scores against the MuJoCo trunk:

  base        switch whenever the lowest corner drops 1 cm and holds
  freeze      never switch while |yaw rate| > YAW_GATE (standing turns)
  longer      switch confirmation 50 ms instead of 19 ms
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "07_本地仿真" / "maixcam_training" / "contact_odom"))
import contact_odom as C  # noqa: E402

from mount_bench import Bench  # noqa: E402

JOINTS = ('left_hip_yaw', 'left_hip_roll', 'left_hip_pitch', 'left_knee', 'left_ankle',
          'right_hip_yaw', 'right_hip_roll', 'right_hip_pitch', 'right_knee', 'right_ankle')
YAW_GATE = 0.15          # rad/s, above this the robot is turning in place
CONFIRM_TICKS = {'base': 1, 'freeze': 1, 'longer': 3}


def quat_rot(quat):
    w, x, y, z = quat
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class GateOdometry:
    """Same rules as contact_odom.Odometry, with an optional switch gate."""

    def __init__(self, gate=None, confirm=1):
        geom = json.loads((Path(C.__file__).parent / 'geometry.json').read_text())
        self.legs = []
        for leg in geom.values():
            chain = []
            for name, p, r, (x, y, z) in leg['chain']:
                k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                chain.append((name, np.array(p), np.array(r), k, k @ k))
            self.legs.append((chain, np.array(leg['points'])))
        self.xy = np.zeros(2)
        self.anchor = None
        self.pending = None
        self.pending_n = 0
        self.gate = gate
        self.confirm = confirm
        self.switches = 0

    def update(self, q, quat):
        R = quat_rot(quat)
        feet = []
        for chain, pts in self.legs:
            r, p = R, np.zeros(3)
            for name, v, r0, k, kk in chain:
                a = q[name]
                p = p + r @ v
                r = r @ r0 @ (np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * kk)
            feet.append(pts @ r.T + p)
        f = np.vstack(feet)
        low = int(f[:, 2].argmin())
        if self.anchor is None:
            self.anchor = low
            self.anchor_xy = f[low, :2].copy()
        xy = self.anchor_xy - f[self.anchor, :2]
        allow = True
        if self.gate is not None:
            allow = abs(self.gate) < YAW_GATE
        if allow and f[low, 2] < f[self.anchor, 2] - .01:
            foot = low // 16
            if self.pending == foot:
                self.pending_n += 1
            else:
                self.pending = foot
                self.pending_n = 1
            if self.pending_n >= self.confirm:
                self.anchor = low
                self.anchor_xy = xy + f[low, :2]
                self.pending = None
                self.pending_n = 0
                self.switches += 1
        else:
            self.pending = None
            self.pending_n = 0
        self.xy = xy
        return xy, self.switches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folders', nargs='+')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    b = Bench(None)
    out = {}
    try:
        for folder in args.folders:
            with np.load(Path(folder) / 'trajectory.npz') as z:
                qpos = z['qpos']
            adr = {n: int(b.m.jnt_qposadr[b.m.joint(n).id]) for n in JOINTS}
            quats = qpos[:, 3:7] / np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
            yaws = np.unwrap(np.array([math.atan2(quat_rot(q)[1, 0], quat_rot(q)[0, 0]) for q in quats]))
            rates = np.gradient(yaws, 0.02)
            for variant in ('base', 'freeze', 'longer'):
                o = GateOdometry(gate=None, confirm=CONFIRM_TICKS[variant])
                est, truth = [], []
                for i, row in enumerate(qpos):
                    o.gate = rates[i] if variant == 'freeze' else None
                    q = {n: float(row[a]) for n, a in adr.items()}
                    xy, _ = o.update(q, quats[i])
                    est.append(xy)
                    truth.append(row[:2])
                est, truth = np.array(est), np.array(truth)
                est = est - est[0]
                truth = truth - truth[0]
                err = np.linalg.norm(est - truth, axis=1) * 100.0
                out[f'{folder}|{variant}'] = dict(
                    frames=len(est), switches=o.switches,
                    truth_path_cm=round(float(np.linalg.norm(np.diff(truth, axis=0), axis=1).sum() * 100), 2),
                    end_error_cm=round(float(err[-1]), 2),
                    max_error_cm=round(float(err.max()), 2),
                )
    finally:
        b.close()
    text = json.dumps(out, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
