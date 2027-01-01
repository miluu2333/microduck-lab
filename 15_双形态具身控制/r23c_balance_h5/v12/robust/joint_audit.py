"""Locate the actuator limits in a deterministic replay of the 16 paired gait trials."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import Pace, save, sha
from world import Sim

from .base import AXES, Frozen, check_stop
from .native import place, trial
from .protocol import BASE_SHA, HORIZON, plan
from .verify import DIR, read, require

SOURCE = DIR / "r23c_crossed16" / "metrics.json"
KEY = "mud_calibrated_gait"


def check(data):
    original = read(SOURCE)
    require(
        data["status"] == "complete" and len(data["rows"]) == 16 and data["teacher"] == BASE_SHA,
        "incomplete actuator audit",
    )
    require(data["source_sha"] == sha(SOURCE), "changed original report")
    require(tuple(data["axes"]) == AXES, "different actuator order")
    for a, b in zip(data["rows"], original["episodes"][KEY], strict=True):
        require(a["case"] == b["case"] and a["start"] == b["initial_sha256"], "unmatched start")
        require(a["pass"] == b["passed"], "different score")
        require(
            a["count"] == round(HORIZON["gait"] * b["command_clip_fraction"]), "wrong clipping count"
        )
        counts = np.asarray(a["per_axis"])
        peaks = np.asarray(a["peak_rad"])
        require(
            counts.shape == peaks.shape == (14,)
            and np.all((counts >= 0) & (counts <= a["count"]))
            and np.sum(counts) >= a["count"],
            "axis counts",
        )
        require(np.all((peaks > 1e-5) == (counts > 0)), "axis maxima")


def run(file):
    check_stop()
    if file.exists():
        raise FileExistsError(file)
    original = read(SOURCE)
    sim = Sim(fast=False, source="scene")
    net = Frozen("mud")
    p = plan("gait", "dev", 2, 2, 16)
    pace = Pace(0.25)
    data = {
        "source_sha": sha(SOURCE),
        "teacher": net.digest,
        "axes": AXES,
        "rows": [],
        "status": "incomplete",
        "worlds": 1,
    }
    for i, b in enumerate(original["episodes"][KEY]):
        sim.vary(**{k: b[k] for k in ("pack_g", "head", "mu", "volt", "kp", "delay")})
        normal = place(sim, p, i, np.random.default_rng([p.seed, i, 14578, 17]), b["slope_deg"])
        clip = []
        initial, result = trial(
            sim, p, i, net, True, normal, pace, head_mode="roll", calibrated=True, clipping=clip
        )
        require(initial == b["initial_sha256"], "replay start changed")
        for key in (
            "vx",
            "yaw_rate",
            "load_switches",
            "straight_heading_drift_deg",
            "stop_s",
            "command_clip_fraction",
            "passed",
            "max_measured_limit_overrun_rad",
        ):
            require(result[key] == b[key], f"replay changed {i} {key}")
        x = np.abs(clip)
        flags = x > 1e-5
        data["rows"].append(
            {
                "case": b["case"],
                "start": initial,
                "pass": result["passed"],
                "count": int(flags.any(1).sum()),
                "per_axis": flags.sum(0).tolist(),
                "peak_rad": x.max(0).tolist(),
            }
        )
        print("replay", i + 1, "of 16", "clip frames", int(flags.any(1).sum()), flush=True)
    data["status"] = "complete"
    check(data)
    save(file, data)
    print("PASS actuator audit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
