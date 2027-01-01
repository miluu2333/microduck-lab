"""Sanity-check robot invariance and replay on a changed height field, one world at a time."""

from __future__ import annotations

import argparse
import gc
from hashlib import sha256
from pathlib import Path

import numpy as np

from .active_policy import SHAPE
from .quiet import Budget, restrict
from .relief import FootTape, ReliefSession, case


def robot(m):
    result = sha256()
    for k in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "body_parentid",
        "body_pos",
        "body_quat",
        "jnt_axis",
        "jnt_bodyid",
        "jnt_pos",
        "jnt_range",
        "dof_damping",
        "dof_armature",
        "geom_type",
        "geom_bodyid",
        "geom_conaffinity",
        "geom_contype",
        "geom_friction",
        "geom_pos",
        "geom_quat",
        "geom_size",
        "geom_dataid",
        "mesh_vert",
        "mesh_face",
        "actuator_trnid",
        "actuator_ctrlrange",
        "actuator_forcerange",
        "actuator_gainprm",
    ):
        a = getattr(m, k)
        result.update((a[1:] if k.startswith("geom_") else a).tobytes())
    return result.hexdigest()


def run(dest, share):
    from common import save

    from .quiet_fit import Session
    from .r23c import replay_model
    from .relief import model

    if dest.exists():
        raise FileExistsError(dest)
    budget = Budget(share)
    compiled = robot(replay_model())
    if compiled != robot(model()):
        raise ValueError("unexpected robot changes at compilation")
    gc.collect()
    # Sim installs the BAM armature in both runs. Compare like with like.
    reference = robot(Session(budget, False).sim.m)
    gc.collect()
    session = ReliefSession(budget)
    if reference != robot(session.sim.m):
        raise ValueError("unexpected robot changes")
    target = case("reset", 83)
    b = case("reset", 2)
    runs = []
    for probe in (target, b, target):
        row = session.roll(probe, np.zeros(SHAPE), observe=FootTape(), raw_base=True)
        runs.append(row)
        print(
            "RESET",
            row["case"],
            row["motion_sha"],
            row["max_contact_offset_mm"],
            flush=True,
        )
    if (
        runs[0] != runs[2]
        or runs[0]["draw"]["relief"]["sha"] == runs[1]["draw"]["relief"]["sha"]
        or not runs[0]["max_contact_offset_mm"]
        or runs[0]["draw"]["slope_deg"] == runs[1]["draw"]["slope_deg"]
    ):
        raise ValueError("contact, changed-slope or repeated trace check failed")
    save(
        dest,
        dict(
            robot=reference, compiled=compiled, hashes=session.hashes, trials=runs, runtime=budget.stats()
        ),
    )
    print("COMPLETE identical robot and replay")


if __name__ == "__main__":
    restrict()
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--share", type=float, default=0.25)
    args = p.parse_args()
    run(args.out, args.share)
