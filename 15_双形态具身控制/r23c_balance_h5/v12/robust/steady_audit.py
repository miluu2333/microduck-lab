"""Paired 50 Hz evaluations of the selected head residuals on independent ground profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import active_runtime, relief, steady_fit
from .active_policy import SHAPE, digest, read_weights
from .base import check_stop
from .paired_report import effect
from .quiet import Budget, restrict
from .quiet_eval import compare, mean, stats
from .quiet_fit import Session, reward

GROUPS = {"standard": 48, "uneven": 48, "rise": 28}


def paired(task, a, b):
    ix = np.random.default_rng(15219).integers(0, len(a), (4000, len(a)))

    def shift(fn):
        return effect([fn(r) for r in a], [fn(r) for r in b], ix)

    def changed(test):
        return [x["case"] for x, y in zip(a, b, strict=True) if not test(x) and test(y)]

    out = dict(
        **compare(task, a, b),
        saved_cases=changed(lambda r: r["passed"]),
        lost_cases=changed(lambda r: not r["passed"]),
        new_head_overruns=changed(lambda r: r["head_overrun_deg"] > 0),
        pass_pct=shift(lambda r: 100 * r["passed"]),
        strict_pct=shift(lambda r: 100 * r["strict"]),
        double_pct=shift(
            lambda r: 100 * (r["passed"] and r["support"]["stable_on_both"])
        ),
    )
    if task == "balance":
        out.update(
            new_falls=changed(lambda r: r["fell"]),
            drift_cm=shift(lambda r: 100 * r["max_drift_m"]),
            recovery_s=shift(
                lambda r: np.mean(
                    [e["recover_s"] if e["passed"] else 2 for e in r["pushes"]]
                )
            ),
            peak_deg=shift(lambda r: np.mean([e["peak_deg"] for e in r["pushes"]])),
            track_rad=[shift(lambda r: r["head_rmse_rad"][i]) for i in range(4)],
        )
    else:
        out["time_or_10_s"] = shift(lambda r: r["hold_start_s"] if r["passed"] else 10)
    return out


def scores(task, data):
    trace = stats(task, data)
    trace.update(
        double=sum(r["passed"] and r["support"]["stable_on_both"] for r in data),
        strict_double=sum(r["strict"] and r["support"]["stable_on_both"] for r in data),
        contact_offset_mean_mm=mean(
            [
                r["max_contact_offset_mm"]
                for r in data
                if r["max_contact_offset_mm"] is not None
            ]
        ),
        head_forward_span_mean_mm=mean([r["head_com_span_mm"][0] for r in data]),
    )
    return trace


def review(group, rows, arms, *, final):
    task = "rise" if group == "rise" else "balance"
    if len(rows) > GROUPS[group] or final and len(rows) != GROUPS[group]:
        raise ValueError("unexpected number of paired starts")
    seen = set()
    for i, row in enumerate(rows):
        p, cfg = relief.case(group, i)
        if set(row) != set(arms) or p.split != "dev" or p.seed in seen:
            raise ValueError("wrong arms, split or duplicate seed")
        seen.add(p.seed)
        for arm in arms:
            r = row[arm]
            if (
                r["case"] != p.block
                or r["seed"] != p.seed
                or r["draw"] != cfg
                or r["pair"] != row["base"]["pair"]
                or r["initial_tilt_deg"] != row["base"]["initial_tilt_deg"]
                or not r["motion_sha"]
                or r["return"] != round(float(reward(task, r)), 7)
                or r["strict"]
                != bool(
                    r["passed"]
                    and not r["command_clip_fraction"]
                    and not r["max_measured_limit_overrun_rad"]
                )
                or not 0 <= r["support"]["both_frames"] <= 50
                or ("relief" in cfg) != (r["field_bound_m"] is not None)
                or arm == "base"
                and r["assisted_frames"]
            ):
                raise ValueError(f"wrong pair at {i}/{arm}")
    if not final:
        return
    data = {arm: [r[arm] for r in rows] for arm in arms}
    values = {name: scores(task, rs) for name, rs in data.items()}
    for a, b in (("base", "timed"), ("base", "more"), ("timed", "more")):
        if b in arms:
            values[a + "_to_" + b] = paired(task, data[a], data[b])
    return values


def blockers(groups):
    if set(groups) != {"standard", "uneven"}:
        raise ValueError("both balance comparisons required")
    fail = []
    for name, value in groups.items():
        old, new, diff = value["timed"], value["more"], value["timed_to_more"]
        if diff["lost_cases"] or any(
            new[k] < old[k]
            for k in ("strict", "double", "head_verified", "recovered_count")
        ):
            fail.append(name + ":lost_outcome")
        if diff["new_head_overruns"] or diff["new_falls"]:
            fail.append(name + ":head_or_fall")
    if not any(v["timed_to_more"]["saved"] for v in groups.values()) and not all(
        v["timed_to_more"]["drift_cm"]["delta"] <= 0
        and v["timed_to_more"]["recovery_s"]["delta"] < 0
        for v in groups.values()
    ):
        fail.append("no_clear_gain")
    return fail


def run(args):
    from common import save, sha

    group = args.group
    task = "rise" if group == "rise" else "balance"
    path = args.out / (group + ".json")
    weights = {"base": np.zeros(SHAPE)}
    actors = {}
    extra = True
    if task == "rise":
        prior = json.loads(args.prior.read_text("utf8"))
        if prior["status"] != "complete" or prior["samples_per_group"] != 56:
            raise ValueError("need the frozen full retry comparison")
        extra = not prior["summary"]["more_blockers"]
    for name, fit, bundle in (
        ("timed", args.fit, args.bundle),
        ("more", args.more_fit, args.more_bundle),
    ):
        if name == "more" and not extra:
            continue
        w = read_weights(fit / (task + ".json"), task)
        weights[name] = w
        model = actors[name] = active_runtime.Combined(bundle, task, w)
        if task == "rise" and model.sha != prior["onnx"][name]:
            raise ValueError("changed rise actor")
    if extra and digest(weights["more"]) == digest(weights["timed"]):
        raise ValueError("unchanged feedback")
    arms = list(weights)
    meta = dict(
        group=group,
        backend="native-BAM",
        split="dev",
        task=task,
        worlds=1,
        n=GROUPS[group],
        offset=relief.START[group],
        arms=arms,
        onnx={k: v.sha for k, v in actors.items()},
        code=steady_fit.signature(),
        evaluator=sha(Path(__file__)),
        runtime_code=sha(active_runtime.__file__),
        prior=sha(args.prior) if task == "rise" else None,
    )
    if task == "balance":
        record = json.loads((args.more_fit / "steady.json").read_text("utf8"))
        if (
            record["status"] != "complete"
            or record["code"] != steady_fit.signature()
            or record["history"][-1]["sha"] != digest(weights["more"])
            or record["parent"] != digest(weights["timed"])
        ):
            raise ValueError("unexpected feedback source")
        meta["training"] = sha(args.more_fit / "steady.json")
    if args.check or args.resume:
        doc = json.loads(path.read_text("utf8"))
        if any(doc[k] != v for k, v in meta.items()) or args.check != (
            doc["status"] == "complete"
        ):
            raise ValueError("inputs or status changed")
        summary = review(group, doc["rows"], arms, final=args.check)
        if args.check:
            if doc["summary"] != summary:
                raise ValueError("grade changed")
            print("VERIFIED", group, len(doc["rows"]), "paired starts")
            return
        doc.setdefault("earlier", []).append(doc["runtime"])
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        doc = dict(**meta, rows=[], status="running")
    pace = Budget(args.share)
    session = (
        Session(pace, False) if group == "standard" else relief.ReliefSession(pace)
    )
    if doc.setdefault("hashes", session.hashes) != session.hashes:
        raise ValueError("physics changed")
    for i in range(len(doc["rows"]), meta["n"]):
        check_stop()
        case = relief.case(group, i)
        tapes, row = {}, {}
        for arm in arms if i % 2 == 0 else reversed(arms):
            tape = tapes[arm] = relief.FootTape()
            if arm == "base":
                r = session.roll(case, weights[arm], raw_base=True, observe=tape)
            else:
                r = active_runtime.audit_roll(
                    session, case, weights[arm], actors[arm], observe=tape
                )
            row[arm] = r
        if len({r["pair"] for r in row.values()}) != 1:
            raise ValueError("unmatched controllers")
        if len({r["passed"] for r in row.values()}) > 1:
            for arm in arms:
                tapes[arm].write(args.out / f"{group}_{i:02}_{arm}.npz")
        doc["rows"].append(row)
        doc["runtime"] = pace.stats()
        save(path, doc)
        print(
            "PAIR",
            group,
            i + 1,
            "/",
            meta["n"],
            [row[a]["passed"] for a in arms],
            flush=True,
        )
    doc["summary"] = review(group, doc["rows"], arms, final=True)
    doc["status"] = "complete"
    save(path, doc)
    print("COMPLETE", group, [doc["summary"][a]["passed"] for a in arms], pace.stats())


def select(path):
    from common import save, sha

    sources, reports = {}, {}
    subject = None
    all_seeds = set()
    for group in GROUPS:
        p = path / (group + ".json")
        doc = json.loads(p.read_text("utf8"))
        if (
            doc["status"] != "complete"
            or doc["group"] != group
            or doc["summary"] != review(group, doc["rows"], doc["arms"], final=True)
        ):
            raise ValueError("incomplete comparison")
        for row in doc["rows"]:
            k = row["base"]["seed"]
            if k in all_seeds:
                raise ValueError("repeated seed")
            all_seeds.add(k)
        sources[group] = sha(p)
        if group != "rise":
            expected = (doc["onnx"], doc["training"], doc["evaluator"])
            if subject is not None and expected != subject:
                raise ValueError("different feedback candidates")
            subject = expected
            reports[group] = doc["summary"]
    verdict = dict(
        sources=sources, blockers=blockers(reports), dev_seeds=len(all_seeds)
    )
    dest = path / "selection.json"
    if not dest.exists():
        save(dest, verdict)
    if json.loads(dest.read_text("utf8")) != verdict:
        raise ValueError("different selection already exists")
    print("BLOCKERS", verdict["blockers"])


def main():
    restrict()
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "bundle", "more-fit", "more-bundle", "prior"):
        ap.add_argument("--" + k, type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--share", type=float, default=0.25)
    ap.add_argument("--group", choices=(*GROUPS, "select"), required=True)
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.group == "select":
        return select(a.out)
    if not (a.fit and a.bundle and a.more_fit and a.more_bundle) or (
        a.group == "rise" and not a.prior
    ):
        ap.error("controller folders required, plus prior feedback comparison for rise")
    run(a)


if __name__ == "__main__":
    main()
