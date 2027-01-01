"""Fresh development starts for three frozen controllers. No fitting or official holdout.

Evaluate parent, timing winner, then the feedback-only update. Half the cases
follow the existing distribution, half are an extrapolation to steeper planes
and longer latencies. Keep both denominators separate.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import active_runtime, support
from .active_policy import SHAPE, digest, read_weights
from .base import check_stop
from .paired_report import effect
from .protocol import DT
from .quiet import Budget, restrict
from .quiet_eval import HipTape, compare, stats
from .quiet_fit import Session, code_chain, scenario

ARMS = ("base", "timed", "more")
OFFSETS = {"standard": 25200, "steep_delay": 33600}


def test_case(group, i):
    p, cfg = scenario("rise", OFFSETS[group] + i, "dev")
    if group == "steep_delay":
        # Same inertia randomization and angular drag as standard, but >4.5 degrees
        # and a 15-25 ms command latency. The direction is drawn by native.place.
        rng = np.random.default_rng([p.seed, 41435])
        cfg["slope_deg"] = float(rng.uniform(4.6, 7.5))
        cfg["dynamics"]["delay"] = int(rng.integers(3, 6))
    return p, cfg


def augment(row, tape):
    row["support"] = support.stance(tape.data, row)
    co = tape.data["coordination"]
    stage = np.flatnonzero(
        np.convolve((co[:, 1] > 0.86).astype(int), np.ones(5), "valid") == 5
    )
    bow = np.flatnonzero((co[:, 4] == 7) & (np.max(abs(co[:, 2:4]), axis=1) > 1e-5))
    turn = np.flatnonzero(abs(co[:, 5]) > 1e-5)
    for key, mask in [("back", stage), ("lift_change", bow), ("turn_change", turn)]:
        row[key] = round(float(DT * mask[0]), 4) if len(mask) else None
    return row


def pairs(a, b):
    ix = np.random.default_rng(1785).integers(0, len(a), size=(4000, len(a)))

    def diff(fn):
        return effect([fn(r) for r in a], [fn(r) for r in b], ix)

    common = compare("rise", a, b)
    return dict(
        **common,
        pass_pct=diff(lambda r: 100 * r["passed"]),
        strict_pct=diff(lambda r: 100 * r["strict"]),
        double_pct=diff(
            lambda r: 100 * (r["passed"] and r["support"]["stable_on_both"])
        ),
        time_or_10_s=diff(lambda r: r["hold_start_s"] if r["passed"] else 10),
        saved_cases=[
            x["case"]
            for x, y in zip(a, b, strict=True)
            if not x["passed"] and y["passed"]
        ],
        lost_cases=[
            x["case"]
            for x, y in zip(a, b, strict=True)
            if x["passed"] and not y["passed"]
        ],
        new_head_overruns=sum(
            x["head_overrun_deg"] == 0 < y["head_overrun_deg"]
            for x, y in zip(a, b, strict=True)
        ),
    )


def summarize(rows):
    series = {key: [r[key] for r in rows] for key in ARMS}
    result = {}
    for key, data in series.items():
        result[key] = dict(
            **stats("rise", data),
            double=sum(r["passed"] and r["support"]["stable_on_both"] for r in data),
            staged=sum(r["back"] is not None for r in data),
            lift_changed=sum(r["lift_change"] is not None for r in data),
            turn_changed=sum(r["turn_change"] is not None for r in data),
        )
    for left, right in [("base", "timed"), ("base", "more"), ("timed", "more")]:
        result[left + "_to_" + right] = pairs(series[left], series[right])
    return result


def review(rows, n):
    seen = set()
    ids = set()
    for j, row in enumerate(rows):
        group = list(OFFSETS)[j % 2]
        p, cfg = test_case(group, j // 2)
        if (
            row["group"] != group
            or row["index"] != j // 2
            or p.seed in seen
            or row["base"]["pair"] in ids
        ):
            raise ValueError("repeated or changed draw")
        seen.add(p.seed)
        ids.add(row["base"]["pair"])
        for name in ARMS:
            r = row[name]
            if not (
                r["seed"] == p.seed
                and r["case"] == p.block
                and r["draw"] == cfg
                and r["pair"] == row["base"]["pair"]
                and r["initial_tilt_deg"] == row["base"]["initial_tilt_deg"]
            ):
                raise ValueError(f"unmatched trial at {j} for {name}")
            if r["strict"] and not r["passed"]:
                raise ValueError("invalid strict result")
    if len(rows) != n * 2:
        raise ValueError("wrong number of trials")
    results = {g: summarize([r for r in rows if r["group"] == g]) for g in OFFSETS}
    # A conservative recommendation. No deployment or file promotion.
    blockers = []
    for group, r in results.items():
        a, b, d = r["timed"], r["more"], r["timed_to_more"]
        if d["lost"] or b["strict"] < a["strict"] or b["double"] < a["double"]:
            blockers.append(group + ":regression")
        if d["new_head_overruns"] or b["peak_head_N"] > a["peak_head_N"]:
            blockers.append(group + ":head_limits_or_load")
    if not any(r["timed_to_more"]["saved"] for r in results.values()):
        blockers.append("no_additional_recovery")
    return dict(results=results, more_blockers=blockers)


def run(args):
    from common import save

    path = args.out / "audit.json"
    weights = {"base": np.zeros(SHAPE)}
    actors = {}
    for arm, fit, bundle in [
        ("timed", args.fit, args.bundle),
        ("more", args.more_fit, args.more_bundle),
    ]:
        weights[arm] = read_weights(fit / "rise.json", "rise")
        actors[arm] = active_runtime.Combined(bundle, "rise", weights[arm])
    if (
        digest(weights["timed"]) == digest(weights["more"])
        or actors["timed"].rule != actors["more"].rule
        or actors["timed"].guard != actors["more"].guard
    ):
        raise ValueError("expected the same timing and distinct feedback matrices")
    n = args.samples_per_group
    header = dict(
        backend="native-BAM",
        split="dev",
        worlds=1,
        offsets=OFFSETS,
        samples_per_group=n,
        rule=actors["timed"].rule,
        gate=actors["timed"].guard,
        code=code_chain(),
        evaluator=sha256(Path(__file__).read_bytes()).hexdigest(),
        runtime_code=sha256(Path(active_runtime.__file__).read_bytes()).hexdigest(),
        onnx={k: model.sha for k, model in actors.items()},
    )
    if args.check or args.resume:
        doc = json.loads(path.read_text("utf8"))
        if any(doc[k] != v for k, v in header.items()) or args.check != (
            doc["status"] == "complete"
        ):
            raise ValueError("review inputs have changed")
        if args.check:
            if review(doc["rows"], n) != doc["summary"]:
                raise ValueError("summary mismatch")
            print("VERIFIED", len(doc["rows"]), "three-way comparisons")
            return
        if "runtime" in doc:
            doc.setdefault("prior_sessions", []).append(doc["runtime"])
    else:
        args.out.mkdir(parents=True)
        doc = dict(**header, status="running", rows=[])
    pace = Budget(args.share)
    session = Session(pace, False)
    if doc.setdefault("hashes", session.hashes) != session.hashes:
        raise ValueError("physics changed")
    for j in range(len(doc["rows"]), n * 2):
        check_stop()
        group = list(OFFSETS)[j % 2]
        case = test_case(group, j // 2)
        row = dict(group=group, index=j // 2)
        tapes = {}
        # Keep the order of cases fixed and alternate the order of controllers.
        for arm in ARMS if (j // 2) % 2 == 0 else reversed(ARMS):
            tape = HipTape(session, actors.get(arm))
            if arm == "base":
                r = session.roll(case, weights[arm], observe=tape, raw_base=True)
            else:
                r = active_runtime.audit_roll(
                    session, case, weights[arm], actors[arm], observe=tape
                )
            row[arm] = augment(r, tape)
            tapes[arm] = tape
        if len({row[k]["pair"] for k in ARMS}) != 1:
            raise ValueError("trial was not matched")
        if len({row[k]["passed"] for k in ARMS}) > 1:
            for arm in ARMS:
                tapes[arm].write(args.out / f"{j:03}_{arm}.npz")
        doc["rows"].append(row)
        doc["runtime"] = pace.stats()
        save(path, doc)
        print(
            "TEST",
            j + 1,
            "/",
            n * 2,
            group,
            [row[k]["passed"] for k in ARMS],
            flush=True,
        )
    doc["summary"] = review(doc["rows"], n)
    doc["status"] = "complete"
    save(path, doc)
    for name, group in doc["summary"]["results"].items():
        print(name, [group[k]["passed"] for k in ARMS])
    print("COMPLETE", doc["summary"]["more_blockers"], pace.stats())


def main():
    restrict()
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "bundle", "more-fit", "more-bundle", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--samples-per-group", type=int, default=56)
    p.add_argument("--share", type=float, default=0.25)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not 1 <= a.samples_per_group <= 256:
        p.error("samples-per-group must be 1..256")
    run(a)


if __name__ == "__main__":
    main()
