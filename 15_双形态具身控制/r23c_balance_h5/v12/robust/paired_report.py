"""Summarize frozen one-world A/B replays. Resample whole starts, never individual frames."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from .base import check_stop
from .protocol import DT
from .quiet import restrict
from .quiet_eval import compare, stats
from .support import stance, summary


def nominal_shift():
    """Static forward kinematics for the R23C only, expressed in the torso frame."""
    from common import MODEL
    from world import HOME

    from .protocol import HEAD
    from .r23c import BODY_HEAD

    xml = MODEL / "robot.xml"
    doc = ElementTree.parse(xml)
    info = json.loads((MODEL / "build.json").read_text("utf-8-sig"))
    chain = [doc.find(f".//body[@name='{name}']") for name in BODY_HEAD]
    if any(a.find("body") is not b for a, b in pairwise(chain)):
        raise ValueError("unexpected head kinematic chain")
    mass = sum(float(e.attrib["mass"]) for e in doc.findall(".//worldbody//body/inertial"))
    np.testing.assert_allclose(1000 * mass, info["total_g"], rtol=0, atol=1e-5)
    moving = sum(float(e.find("inertial").attrib["mass"]) for e in chain)

    def xyz(e, name="pos"):
        return np.fromstring(e.attrib[name], sep=" ")

    def position(q):
        pos, rot, weighted = np.zeros(3), np.eye(3), np.zeros(3)
        for elem, angle in zip(chain, q, strict=True):
            joint, part = elem.find("joint"), elem.find("inertial")
            if set(elem.attrib) - {"name", "pos"} or joint.get("pos"):
                raise ValueError("non-identity body frame or displaced hinge")
            pos += rot @ xyz(elem)
            u, v, w = xyz(joint, "axis")
            skew = np.array([[0, -w, v], [w, 0, -u], [-v, u, 0]])
            rot = rot @ (np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew))
            weighted += float(part.attrib["mass"]) * (pos + rot @ xyz(part))
        return weighted * 1000 / moving

    q = HOME[list(HEAD)]
    x0 = position(q)
    grid = []
    for magnitude in (0.10, 0.20):
        offset = [-magnitude, magnitude, 0, 0]
        d = position(q + offset) - x0
        grid.append(
            {
                "offset_rad": offset,
                "head_delta_mm": d.tolist(),
                "whole_delta_mm": (d * moving / mass).tolist(),
            }
        )
    return {
        "frame": "trunk XYZ; all non-head joints fixed; static illustration only",
        "robot_sha256": sha256(xml.read_bytes()).hexdigest(),
        "pack_g": info["pack_g"],
        "total_g": 1000 * mass,
        "head_g": 1000 * moving,
        "fraction": moving / mass,
        "home_rad": q.tolist(),
        "head_home_mm": x0.tolist(),
        "examples": grid,
    }


def avg(v):
    return round(float(np.mean(v)), 6) if len(v) else None


def effect(a, b, ix):
    """A descriptive, paired percentile interval for B - A on these draws."""
    a, b = np.array(a, float), np.array(b, float)
    if a.shape != b.shape or a.ndim != 1 or ix.shape[1] != len(a):
        raise ValueError("outcome pairing mismatch")
    delta = b - a
    low, high = np.percentile(delta[ix].mean(axis=1), [2.5, 97.5])
    return {
        "base": avg(a),
        "learned": avg(b),
        "delta": avg(delta),
        "p025": round(float(low), 6),
        "p975": round(float(high), 6),
        "less": int((delta < -1e-6).sum()),
        "more": int((delta > 1e-6).sum()),
    }


def back_axis(poses):
    """Signed body +X projection onto world +Z, using root quaternions (wxyz)."""
    q = poses[:-1, 0, 3:]
    if not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-7, rtol=0):
        raise ValueError("unexpected body pose")
    w, x, y, z = q.T
    return 2 * (x * z - y * w)


def check_tape(path, row):
    with np.load(path, allow_pickle=False) as f:
        poses = f["bodies"]
        a = back_axis(poses)
        loads = f["head_load"]
        com = f["head_com"]
        if (
            abs(float(max(loads)) - row["head_peak_N"]) > 1e-5
            or abs(1000 * np.ptp(com) - row["head_com_span_mm"][0]) > 1e-4
        ):
            raise ValueError("wrong trajectory")
        if (
            abs(
                np.rad2deg(np.arccos(np.clip(-poses[0, 0, 4:6] @ poses[0, 0, 4:6] * 2 + 1, -1, 1)))
                - row["initial_tilt_deg"]
            )
            > 1e-3
        ):
            raise ValueError("unexpected starting pitch")
        seen = np.flatnonzero(np.convolve((a > 0.86).astype(int), np.ones(5), "valid") == 5)
        co, sig = f["coordination"], f["signals"]
        if (
            co.shape != (len(com), 6)
            or sig.shape != (len(com), 10)
            or not np.isfinite(co).all()
            or not np.isfinite(sig).all()
            or not np.allclose(co[:, 1], a, rtol=0, atol=1e-7)
            or not np.allclose(sig[:, 3], -a, rtol=0, atol=1e-7)
        ):
            raise ValueError("pose/IMU alignment failed")
        return {
            "q0": f["q0"],
            "commands": f["goal"],
            "joints": f["joint"],
            "co": co,
            "sig": sig,
            "tilt": f["tilt"],
            "loads": loads,
            "com": com,
            "initial": float(a[0]),
            "first": int(seen[0]) if len(seen) else None,
        }


def motions(trace):
    """Align pre-command gyro/hip rates to the first tuck and extension of each rock."""
    co, sig = trace["co"], trace["sig"]
    launch, current = [], None
    for i, (hip_rate, back, neck, pitch, phase, _) in enumerate(co):
        hip, ref = sig[i, 8:]
        if phase != 7 or back <= 0.18:
            current = None
            continue
        if current is None and hip > 1.21 and ref > 0.10 and back > 0.60:
            current = {"attempt": int(sig[i, 7]), "tuck": i, "extension": None, "bow": None}
            launch.append(current)
        if current is None:
            continue
        if current["extension"] is None and hip_rate < -1.5 and hip < 1.18:
            current["extension"] = i
        if current["bow"] is None and max(abs(neck), abs(pitch)) > 1e-5:
            current["bow"] = i
            current["direction"] = "forward" if pitch - neck > 0 else "reverse"
    turn = np.flatnonzero(abs(co[:, 5]) > 1e-5)
    return launch, int(turn[0]) if len(turn) else None


def intervention(a, b, k):
    starts, sweep = motions(b)
    first = next((r for r in starts if r["bow"] is not None), None)
    bow = first["bow"] if first else None
    if k is None:
        kind = "none"
    elif sweep is not None and (bow is None or sweep < bow):
        kind = "turn"
    elif first:
        kind = first["direction"]
    else:
        kind = "small residual"
    out = {
        "launches": starts,
        "turn": sweep,
        "bow": bow,
        "first_kind": kind,
        "bow_minus_extension_ms": (
            round(1000 * DT * (bow - first["extension"]))
            if first and first["extension"] is not None
            else None
        ),
    }
    if k is not None and k + 15 <= len(b["tilt"]):
        end = k + 15
        if kind == "forward":
            # The simulated servo, not the target, must have moved the head.
            # Samples end after the command interval, so the first sample is +20 ms.
            dx_mm = (b["com"][k:end] - a["com"][k:end]) * 1000
            onset = np.flatnonzero(dx_mm >= 2.0)
            out["head_response_2mm_ms"] = int(20 * (onset[0] + 1)) if len(onset) else None
            ext = first["extension"]
            if ext is not None and k < ext <= end:
                out["forward_mm_before_extension"] = round(float(dx_mm[ext - k - 1]), 5)
                dq = np.rad2deg(b["joints"][ext-1, 5:7] - a["joints"][ext-1, 5:7])
                out["delta_neck_pitch_deg_before_extension"] = dq.round(4).tolist()
        if kind == "turn":
            moving = np.abs(b["co"][k:end, 5]) > 1e-5
            out["turn_active_frames"] = int(moving.sum())
            out["turn_contact_frames"] = int((moving & (b["loads"][k:end] >= 1.0)).sum())
        # Compare the first 300 ms after the commands diverge. A bow after a
        # different sweep is not an isolated estimate of the effect of bowing.
        out["tilt_at_300ms_deg"] = [round(float(t["tilt"][end - 1]), 3) for t in (a, b)]
        out["head_peak_300ms_N"] = [round(float(t["loads"][k:end].max()), 3) for t in (a, b)]
        out["avg_pitch_speed_300ms_rad_s"] = [avg(t["sig"][k:end, 1]) for t in (a, b)]
    return out


def staging(folder, index, x, y):
    a, b = [
        check_tape(folder / f"rise_{index:02}_{key}.npz", r) for key, r in (("base", x), ("learned", y))
    ]
    return matched_motion(index, x, y, a, b)


def matched_motion(index, x, y, a, b):
    """Use the same causal-prefix checks for training probes and disjoint evaluations."""
    if x["pair"] != y["pair"]:
        raise ValueError("mismatched scenario")
    if not np.array_equal(a["q0"], b["q0"]):
        raise ValueError("unmatched initial pose")
    diff = np.abs(b["commands"] - a["commands"])
    head = np.flatnonzero(diff[:, 5:9].max(axis=1) > 1e-5)
    legs = np.flatnonzero(diff[:, [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]].max(axis=1) > 1e-5)
    k = int(head[0]) if len(head) else None
    leg = int(legs[0]) if len(legs) else None
    if leg is not None and (k is None or leg < k):
        raise ValueError(f"leg commands diverged before any head correction on {index}")
    prefix = k if k is not None else len(diff)
    for name in ("joints", "tilt", "com", "loads"):
        if not np.allclose(a[name][:prefix], b[name][:prefix], rtol=0, atol=1e-7):
            raise ValueError(f"{name} diverged before head intervention on {index}")
    if k is None and (
        x["passed"] != y["passed"] or not np.allclose(a["com"], b["com"], atol=1.0e-7, rtol=0)
    ):
        raise ValueError("different motion without a head correction")
    times = [round(t["first"] * DT, 3) if t["first"] is not None else None for t in (a, b)]
    return {
        "index": index,
        "pair": x["pair"],
        "pose": x["pose"],
        "already_back": a["initial"] > 0.86,
        "back_s": times,
        "head_command_k": k,
        "leg_command_k": leg,
        "coordination": intervention(a, b, k),
        "first_delta_forward_mm": (
            round(float(np.mean(b["com"][k : k + 15] - a["com"][k : k + 15])) * 1000, 4)
            if k is not None
            else None
        ),
        "passed": [x["passed"], y["passed"]],
    }


def analyze(task, docs, details):
    a, b = [[row for d in docs for row in d["episodes"][key]] for key in ("base", "learned")]
    ix = np.random.default_rng(3934).integers(0, len(a), size=(4000, len(a)))

    def pair(fn):
        return effect([fn(r) for r in a], [fn(r) for r in b], ix)

    measures = {
        "pass_pct": pair(lambda r: 100 * r["passed"]),
        "strict_pct": pair(lambda r: 100 * r["strict"]),
        "head_peak_N": pair(lambda r: r["head_peak_N"]),
        "head_contact_s": pair(lambda r: r["head_contact_s"]),
        "fore_aft_head_mm": pair(lambda r: r["head_com_span_mm"][0]),
        "stable_fraction": pair(lambda r: r["stable_frac"]),
    }
    if task == "rise":
        measures["time_or_10_s"] = pair(lambda r: r["hold_start_s"] if r["passed"] else 10)
    else:
        measures.update(
            mean_peak_deg=pair(lambda r: np.mean([p["peak_deg"] for p in r["pushes"]])),
            drift_cm=pair(lambda r: 100 * r["max_drift_m"]),
            mean_recovery_or_2_s=pair(
                lambda r: np.mean([p["recover_s"] if p["passed"] else 2 for p in r["pushes"]])
            ),
            gaze_tracking_pct=pair(lambda r: 100 * r["head_verified"]),
        )
    r = {
        "n": len(a),
        "model": docs[0]["onnx"],
        "base": stats(task, a),
        "learned": stats(task, b),
        "paired": compare(task, a, b),
        "effects": measures,
        "saved": [i for i in range(len(a)) if b[i]["passed"] and not a[i]["passed"]],
        "lost": [i for i in range(len(a)) if a[i]["passed"] and not b[i]["passed"]],
    }
    if details:
        arrivals = [d["back_s"] for d in details if not d["already_back"]]
        common = [(x, y) for x, y in arrivals if x is not None and y is not None]
        by_action = {}
        for label in ("forward", "reverse", "turn", "none", "small residual"):
            seq = [x for x in details if x["coordination"]["first_kind"] == label]
            if not seq:
                continue
            tilted = [
                x["coordination"]["tilt_at_300ms_deg"]
                for x in seq
                if "tilt_at_300ms_deg" in x["coordination"]
            ]
            by_action[label] = {
                "starts": len(seq),
                "passed": [sum(x["passed"][i] for x in seq) for i in range(2)],
                "avg_first_delta_forward_mm": avg(
                    [x["first_delta_forward_mm"] for x in seq if x["first_delta_forward_mm"] is not None]
                ),
                "avg_delta_tilt_deg_at_300ms": avg([b - a for a, b in tilted]),
                "windows_300ms": len(tilted),
            }
            if label == "forward":
                ext = [
                    z["coordination"]["forward_mm_before_extension"] for z in seq
                    if "forward_mm_before_extension" in z["coordination"]
                ]
                by_action[label].update(
                    observed_extensions=len(ext),
                    mean_head_shift_at_extension_mm=avg(ext),
                    at_least_2mm_before_extension=sum(v >= 2 for v in ext),
                )
            if label == "turn":
                by_action[label]["contact_during_first_300ms_of_action"] = sum(
                    z["coordination"].get("turn_contact_frames", 0) > 0 for z in seq
                )
        r["staging"] = {
            "first_action": by_action,
            "assisted_turns": sum(d["coordination"]["turn"] is not None for d in details),
            "assisted_launches": sum(d["coordination"]["bow"] is not None for d in details),
            "starts": len(arrivals),
            "reached": [sum(p[i] is not None for p in arrivals) for i in range(2)],
            "both": len(common),
            "earlier": sum(x > y for x, y in common),
            "later": sum(x < y for x, y in common),
            "time_saved_s": avg([x - y for x, y in common]),
            "traces": details,
        }
    return r


def report(folders):
    out = {
        "geometry": nominal_shift(),
        "unit": "one paired start; interval is 4000 paired percentile resamples; delta = learned - base",
        "inputs": [],
    }
    seeds = set()
    for t in ("rise", "balance"):
        docs = []
        traces = []
        feet = {"base": [], "learned": []}
        for folder in folders:
            path = folder / (t + ".json")
            d = json.loads(path.read_text("utf8"))
            if (
                d["task"] != t
                or d["status"] != "complete"
                or d["backend"] != "native-BAM"
                or d["stage"] not in ("audit", "repeat")
                or not d["frames"]
                or not d["onnx"]
            ):
                raise ValueError("only finished paired development replays are supported")
            if docs and any(
                d[k] != docs[0][k]
                for k in ("onnx", "models", "hashes", "code", "runtime_code", "evaluator")
            ):
                raise ValueError("different actors or evaluator")
            if d["n"] != len(d["episodes"]["base"]):
                raise ValueError("incomplete report")
            for j, (a, b) in enumerate(
                zip(d["episodes"]["base"], d["episodes"]["learned"], strict=True)
            ):
                check_stop()
                if a["pair"] != b["pair"] or a["seed"] != b["seed"] or a["seed"] in seeds:
                    raise ValueError("unpaired or duplicated starting condition")
                seeds.add(a["seed"])
                for arm, row in (("base", a), ("learned", b)):
                    with np.load(folder / f"{t}_{j:02}_{arm}.npz", allow_pickle=False) as f:
                        feet[arm].append(stance(f, row))
                if t == "rise":
                    traces.append(dict(stage=d["stage"], **staging(folder, j, a, b)))
            docs.append(d)
            out["inputs"].append(
                {"stage": d["stage"], "task": t, "sha256": sha256(path.read_bytes()).hexdigest()}
            )
        out[t] = analyze(t, docs, traces)
        out[t]["stance"] = {
            arm: summary([row for d in docs for row in d["episodes"][arm]], samples)
            for arm, samples in feet.items()
        }
    return out


def main():
    restrict()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = report(a.folders)
    with a.out.open("x", encoding="utf8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=2, allow_nan=False)
        fp.write("\n")
    for t in ("rise", "balance"):
        print(t, out[t]["n"], out[t]["paired"])


if __name__ == "__main__":
    main()
