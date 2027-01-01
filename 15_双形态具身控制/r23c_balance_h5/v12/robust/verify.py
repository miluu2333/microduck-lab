"""Read back recorded evidence. No simulator steps, model updates or device access."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from .base import AXES, MODELS, ROOT, V11_SHA, model_path
from .protocol import DT, FRICTION, IMPULSE, POSES, TASKS, episode_seed, plan
from .scoring import summarize

DIR = Path(__file__).resolve().parent / "evidence"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(f):
    value = json.loads(f.read_text(encoding="utf-8-sig"))
    json.dumps(value, allow_nan=False)
    require(value.get("status") == "complete", f"incomplete {f}")
    return value


def kind(row):
    if "hold_start_s" in row:
        return "rise"
    if "max_drift_m" in row:
        return "balance"
    require("vx_cmd" in row, "unknown trial type")
    return "gait"


def check_trial(row, p, i, native):
    require(
        row["initial_tilt_deg"] >= 49.9 if p.task == "rise" else row["initial_tilt_deg"] < 10,
        "initial pose",
    )
    if not native:
        require(row["terrain_id"] == p.cols[i] and row["row"] == p.rows[i], "wrong tile")
        a, b = FRICTION[p.level]
        require(a - 1.0e-5 <= row["foot_mu"] <= b + 1.0e-5, "friction")
        require((row["ground_priority"] == 2) == (row["terrain"] == "mud"), "ground priority")
    if p.task == "rise":
        require(
            row["pose"] == POSES[p.pose[i]] and row["random_joints"] == p.random_joints[i], "wrong pose"
        )
        if row["passed"]:
            require(
                row["final_hold"] and not row["lost_after_hold"] and row["hold_start_s"] is not None,
                "false rise",
            )
        return
    pushes = row["pushes"]
    require(len(pushes) == (2 if p.level else 0), "missing pulse")
    for (a, b), event in zip(p.pulses[i], pushes):
        np.testing.assert_allclose(
            [event["at_s"], event["duration_s"]], [DT * a, DT * (b - a)], atol=1.0e-5
        )
        mag = np.linalg.norm(event["impulse_xy_Ns"])
        # MJLab rotates horizontal impulses by initial yaw. Magnitudes must match.
        np.testing.assert_allclose(mag, np.linalg.norm(p.force[a:b, i].sum(0)) * DT, atol=1.5e-5)
        lo, hi = IMPULSE[p.level]
        require(lo - 0.00002 <= mag <= hi + 0.00002, "wrong impulse")
        if p.task == "balance" and event["passed"]:
            require(event["ready"] and 0.02 <= event["recover_s"] <= 1.25, "false recovery")
    if p.task == "gait":
        np.testing.assert_allclose(
            [row["vx_cmd"], row["yaw_cmd"]], [p.twist[100, i, 0], p.twist[250, i, 2]]
        )
    if row["passed"]:
        require(
            not row["fell"] and not row["body_ground"] and row["final_hold"] and row["head_verified"],
            "false pass",
        )
        if p.task == "balance":
            require(all(q["passed"] for q in pushes) and row["max_drift_m"] <= 0.12001, "false balance")
        else:
            require(
                row["load_switches"] >= 2
                and row["stop_s"] <= 1.2
                and row["yaw_rate"] * row["yaw_cmd"] > 0,
                "false walk",
            )


def assembly(info):
    require(
        info["axes"] == 14 and info["contacts"] == 40 and info["bodies"] == 15, "R23C assembly fields"
    )
    for f in ("robot.xml", "1910_m6.json"):
        require(info["hashes"][f] == digest(ROOT / "model" / f), "assembly file changed")


def reports(paths):
    pairs = {}
    count = Counter()
    for f in paths:
        obj = read(f)
        native = obj["mode"] == "dev_native"
        require(
            obj["mode"] in ("dev", "dev_native", "holdout") and 1 <= obj["worlds"] <= 16,
            "not evaluation",
        )
        n = obj["n"] if native else obj["worlds"]
        if native:
            if obj.get("hd1910_only"):
                require(
                    set(obj["models"]) == {"hd1910"}
                    and all(label.startswith("hd1910_") for label in obj["episodes"]),
                    "mixed HD1910 comparison",
                )
            for key, h in obj["models"].items():
                tag = "mud" if key == "mud_memory" else key
                require(h == (V11_SHA if tag == "v11r" else MODELS[tag][1]), "native model SHA")
            require(
                obj["physics_hashes"]
                == {
                    "scene": digest(ROOT / "model/scene.xml"),
                    "motor": digest(ROOT / "model/1910_m6.json"),
                },
                "native physics",
            )
        else:
            require(
                not obj["training"] and obj["base_sha256"] == MODELS[obj["policy"]][1],
                "teacher or updates",
            )
            if obj.get("robot") == "r23c":
                assembly(obj["assembly"])
            if obj["compare"]:
                require(obj["comparison_v11r_sha256"] == V11_SHA, "wrong rise reference")
        require(bool(obj["episodes"]) and set(obj["summary"]) == set(obj["episodes"]), str(f))
        plans = {}
        for label, rows in obj["episodes"].items():
            require(len(rows) == n * obj.get("blocks", 1), f"wrong record count for {label}")
            require(summarize(rows) == obj["summary"][label], f"inconsistent stats {label}")
            task = kind(rows[0])
            for j, row in enumerate(rows):
                block = obj["block"] if native else obj["offset"] + j // n
                stream = "holdout" if obj["mode"] == "holdout" else "dev"
                if (task, block) not in plans:
                    # The first native pilot predates the level field. Its recorded
                    # seeds and every impulse must still match stage 2 exactly.
                    level = (
                        2 if native and f.parent.name == "r23c8" and "level" not in obj else obj["level"]
                    )
                    plans[(task, block)] = plan(task, stream, block, level, n)
                p = plans[(task, block)]
                i = j % n
                require(
                    kind(row) == task and row["case"] == block * n + i and row["seed"] == p.seed,
                    "mixed or repeated case",
                )
                check_trial(row, p, i, native)
                key = (
                    obj["mode"],
                    obj.get("robot", "v12"),
                    obj.get("crossed", False),
                    obj.get("nominal", False),
                    n,
                    p.seed,
                    i,
                )
                identity = (
                    row["initial_sha256"],
                    row.get("slope_deg"),
                    row.get("delay"),
                    row.get("kp"),
                    row.get("volt"),
                    row.get("terrain"),
                )
                require(
                    pairs.setdefault(key, identity) == identity,
                    f"{f} unmatched initial conditions {label} {i}",
                )
                count[task] += 1
            if obj.get("crossed") and task == "gait":
                strata = Counter((r["slope_deg"] > 0, r["yaw_cmd"] > 0) for r in rows)
                require(
                    len(strata) == 4 and set(strata.values()) == {n // 4}, "confounded turn direction"
                )
        print(f.parent.name, {k: r["passed"] for k, r in obj["summary"].items()})
    print("paired rollouts incl. repeats", dict(count), "unique conditions", len(pairs))
    return count


def contacts(paths):
    for f in paths:
        obj = json.loads(f.read_text(encoding="utf8"))
        require(len(obj["families"]) == 16 and len(obj["contacts"]) == 4, "surface probes")
        if obj.get("robot") == "r23c":
            assembly(obj["assembly"])
        for x in obj["contacts"]:
            expected = x["foot_mu"] if x["terrain"] == "flat" else obj["families"]["mud"]["ground_mu"]
            require(x["n"] > 0 and abs(x["contact_mu"] - expected) < 1.0e-6, "lost contact")


def clips(paths, replay):
    if replay:
        from world import Sim

        from .base import Frozen, RiseReference
        from .demonstrations import check_clip

        ref = RiseReference(1)
        base = Frozen("mud")
        sim = Sim(fast=False, source="scene")
    counts = Counter()
    total = outside = 0
    seen = set()
    for f in paths:
        obj = read(f)
        require(
            obj["split"] == "train"
            and obj["block"] >= 10_000_000
            and obj["seed"] == episode_seed("train", "rise", obj["block"], 2),
            "bad demo seed",
        )
        require(
            tuple(obj["joints"]) == AXES
            and obj["teacher_sha256"] == V11_SHA
            and obj["comparison_sha256"] == MODELS["mud"][1]
            and obj["dt"] == DT,
            "demonstration model",
        )
        require(
            obj["scene_sha256"] == digest(ROOT / "model/scene.xml")
            and obj["hd1910_sha256"] == digest(ROOT / "model/1910_m6.json"),
            "demo physics",
        )
        accepted = [r for r in obj["trials"] if r["accepted"]]
        require(
            len(accepted) == obj["accepted"] and len(accepted) == len(list(f.parent.glob("*.npz"))),
            "bad file count",
        )
        require(
            sum(x["frames"] for x in accepted) == obj["frames"]
            and sum(x["frames_outside_0p10_rad"] for x in accepted) == obj["outside_frames"],
            "clip totals",
        )
        for r in accepted:
            require(
                r["stable"]
                and not r["clipped"]
                and not r["neck_outside"]
                and r["peak_overrun_rad"] == 0,
                "bad demonstration",
            )
            data = f.parent / r["file"]
            require(
                data.parent == f.parent and digest(data) == r["sha256"] and r["sha256"] not in seen,
                "duplicate or changed clip",
            )
            seen.add(r["sha256"])
            with np.load(data, allow_pickle=False) as z:
                x, y, phase = z["obs"], z["target_delta_rad"], z["phase_id"]
            require(
                x.shape == (r["frames"], 61) and y.shape == (len(x), 14) and phase.shape == (len(x),),
                "clip shape",
            )
            require(
                np.isfinite(x).all()
                and np.isfinite(y).all()
                and 0 <= phase.min() <= phase.max() < len(obj["phase_names"]),
                "bad clip",
            )
            np.testing.assert_allclose(x[1:, 34:48], y[:-1], atol=1.0e-6)
            if replay:
                st = check_clip(x, y, phase, ref, base, sim)
                require(st["frames_outside_0p10_rad"] == r["frames_outside_0p10_rad"], "replay mismatch")
            counts[r["pose"]] += 1
        total += obj["frames"]
        outside += obj["outside_frames"]
    print("training-only clips", dict(counts), "frames", total, "outside", outside)
    return counts


def startup(path):
    obj = read(path)
    require(
        obj["task"] == "gait" and obj["pushes"] == 0 and obj["worlds"] == 1, "unknown startup protocol"
    )
    # This protocol predates the optional HD1910 reference. Match start_probe exactly.
    startup_models = ("velstand", "official", "mud")
    require(obj["models"] == {k: MODELS[k][1] for k in startup_models}, "startup models")
    require(
        obj["scene_sha256"] == digest(ROOT / "model/scene.xml")
        and obj["motor_sha256"] == digest(ROOT / "model/1910_m6.json"),
        "startup physics",
    )
    require(len({r["initial_sha256"] for r in obj["trials"]}) == 1, "startup states differ")
    cases = {
        (k, first, last)
        for k in startup_models
        for first, last in (
            (0.15, 0.15),
            (0.20, 0.15),
            (0.30, 0.15),
            (0.20, 0.20),
            (0.30, 0.30),
            (0.39, 0.39),
        )
    }
    actual = [(r["model"], r["first"], r["requested"]) for r in obj["trials"]]
    require(len(actual) == len(cases) and set(actual) == cases, "incomplete startup")
    for r in obj["trials"]:
        expect = r["net_m"] >= 0.04 and r["alternations"] >= 2 and not (r["fell"] or r["touch"])
        require(expect == r["progress"], "bad startup summary")
    print("unforced starts", len(actual))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", action="store_true", help="also run both frozen actors through each accepted clip"
    )
    args = parser.parse_args()
    require(digest(ROOT / "checkpoints/r23c_v11.onnx") == V11_SHA, "rise model")
    for tag in MODELS:
        # Optional upstream reference is not vendored. Its report digest is always checked.
        if tag != "hd1910" or (ROOT / MODELS[tag][0]).exists():
            model_path(tag)
    probes = sorted(DIR.glob("contacts*.json"))
    require(len(probes) >= 2, "contact tests missing")
    contacts(probes)
    startup(DIR / "startup.json")
    from .joint_audit import check as check_axes
    from .surface_probe import verify as verify_surface

    check_axes(read(DIR / "joint_audit.json"))
    surface = read(DIR / "surface_probe.json")
    isolated = read(DIR / "surface_isolate.json")
    verify_surface(isolated, surface)
    print("isolated drag", {k: r["passed"] for k, r in isolated["summary"].items()})
    print("native surface probe", {k: r["passed"] for k, r in surface["summary"].items()})
    from .head_probe import verify_report

    for report in sorted(DIR.glob("head_*.json")):
        verify_report(report)
    count = reports(sorted(DIR.glob("*/metrics.json")))
    n = clips(sorted(DIR.glob("*/manifest.json")), args.replay)
    require(set(n) == set(POSES) and set(count) == set(TASKS), "missing task or pose")
    print("PASS evidence and model checks")


if __name__ == "__main__":
    main()
