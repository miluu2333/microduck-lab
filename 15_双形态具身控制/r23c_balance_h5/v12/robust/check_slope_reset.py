"""Regression: shuffled predecessors must not change a single step on the tilted floor."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .hip_fit import cases
from .hip_head import HipHead, setting
from .quiet import Budget, restrict
from .quiet_fit import Session, code_chain


class History:
    def begin(self, sim, p, normal):
        self.rows = []
        self.normal = normal
        self.bounds = sim.m.bvh_aabb.copy()

    def frame(self, sim, k, foot, raw, goal, head, load):
        self.rows.append(np.concatenate((sim.d.qpos, sim.d.qvel, goal, [load])))

    def finish(self, row, tr):
        self.rows = np.array(self.rows)


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def check(fast):
    s = Session(Budget(0.25), fast)
    batch = cases(95600, 8)
    result = {
        "code": code_chain(),
        "backend": "native-search" if fast else "native-BAM",
        "target": 95607,
        "history": [],
    }
    w = np.zeros((4, 5))
    ref = before = None
    for prev in (None, 5, 6, 7):
        if prev is not None:
            s.roll(batch[prev], w, raw_base=True)
        now = History()
        ctl = HipHead(w, setting(), s)
        row = ctl.label(s.roll(batch[7], w, control=ctl, observe=now))
        if ref is None:
            ref, before = now, row
        if before != row or not np.array_equal(ref.rows, now.rows):
            delta = np.max(abs(ref.rows - now.rows), axis=1)
            k = np.flatnonzero(delta > 0)
            raise ValueError((prev, k[:1], ctl.tucks, before["tucks"], delta.max()))
        np.testing.assert_array_equal(ref.bounds, now.bounds)
        np.testing.assert_array_equal(ref.normal, now.normal)
        recap = {
            "previous": None if prev is None else 95600 + prev,
            "previous_slope_deg": None if prev is None else batch[prev][1]["slope_deg"],
            "target_slope_deg": batch[7][1]["slope_deg"],
            "pair": row["pair"],
            "frames": len(now.rows),
            "tucks": ctl.tucks,
            "bounds": fingerprint(now.bounds),
            "qpos_qvel_goal_head_force": fingerprint(now.rows),
        }
        result["history"].append(recap)
        print("MATCH", prev, len(now.rows), ctl.tucks, recap["qpos_qvel_goal_head_force"], flush=True)
    result["runtime"] = s.pace.stats()
    return result


def main():
    restrict()
    from common import save

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = check(a.fast)
    save(a.out, result)
    print("PASS", result["backend"], result["runtime"], flush=True)


if __name__ == "__main__":
    main()
