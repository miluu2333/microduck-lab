"""Learn whether to assist a stalled turn or a missed hip launch, in one simulation."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

from . import hip_fit, rescue_policy
from .active_policy import digest, read_weights
from .base import check_stop
from .hip_head import rule_id, setting
from .quiet import Budget, restrict
from .quiet_fit import Session
from .rescue_policy import RescueHead, first_turn, gate, gate_id

# Number of elapsed 50-Hz control steps in a side/front phase. The last gate
# opens only if the actor has already started a previous back-rise action.
WINDOWS = ((10, False), (19, False), (27, False), (0, True))
SWEEPS = (0.24, 0.48, 0.92, -0.48)
# Delay from the last tuck, not from the start of the episode. The source
# trials have 13-16 ticks until extension. Include a reversed control.
BOWS = (
    ("lead", 8, 0.38),
    ("lead", 8, 0.76),
    ("lead", 11, 0.38),
    ("lead", 11, 0.76),
    ("sync", 0, 0.35),
    ("sync", 0, 0.76),
    ("sync", 0, -0.76),
    ("lag", 0, 0.76),
)


def signature():
    return dict(
        **hip_fit.signature(),
        fitter=sha256(Path(__file__).read_bytes()).hexdigest(),
        triggers=sha256(Path(rescue_policy.__file__).read_bytes()).hexdigest(),
    )


def release(row, rule, cfg):
    times, counts = (
        ("tucks", "tuck_counts") if rule["when"] == "lead" else ("extensions", "extension_counts")
    )
    return next(
        (
            t
            for t, n in zip(row[times], row[counts], strict=True)
            if n >= cfg["min_attempt"] and t >= rule["wait"]
        ),
        None,
    )


def turn_gate(t, retry, original=None):
    return dict(original or gate(), turn_age=t, stalled=True, retry_turn=retry)


def rank(entry):
    return (*hip_fit.priority(entry), entry["gate"]["turn_age"])


def score(base, rows, rule, cfg):
    out = hip_fit.score(base, rows)
    return dict(
        rule=rule,
        gate=cfg,
        **out,
        turn_cases=sum(r["started_sweep"] is not None for r in rows),
        bow_cases=sum(bool(r["started_bows"]) for r in rows),
    )


def select(n, source, run, update=lambda *args: None):
    """Fit the hip action, then change only the rolling part on the same draws.

    The observed triggers in the unmodified prefix are used to skip provably
    identical trajectories. Evaluation never selects an action per episode.
    """
    base = [run(i, "base", setting(), gate()) for i in range(n)]
    zero = score(base, base, setting(), gate())
    update("BASE", zero)
    options = []
    if source["bow"]:
        # Preserve the previous learned schedule as an alternative. Check its
        # hip part on the new training starts even if it used a turn as well.
        options.append((dict(source, roll=0.0), gate()))
    for when, delay, bow in BOWS:
        options.append((setting(when, bow), gate(min_attempt=2, lead_delay=delay)))
    candidates = [(zero, base)]
    for j, (rule, cfg) in enumerate(options):
        rows = []
        for i, old in enumerate(base):
            k = release(old, rule, cfg)
            if k is None:
                rows.append(old)
                continue
            r = run(i, f"bow/{j}", rule, cfg)
            if release(r, rule, cfg) != k or (
                r["first_added"] is not None and r["first_added"] < k + cfg["lead_delay"]
            ):
                raise ValueError("anticipating a future hip signal")
            rows.append(r)
        val = score(base, rows, rule, cfg)
        update("BOW", val)
        candidates.append((val, rows))
    selected, parent = max(candidates, key=lambda pair: rank(pair[0]))
    turns = [selected]
    for j, (t, retry) in enumerate(WINDOWS):
        cfg = turn_gate(t, retry, selected["gate"])
        indices = [r["turn_open"][j] for r in parent]
        for gain in SWEEPS:
            rule = dict(selected["rule"], roll=gain)
            rows = []
            for i, (row, k) in enumerate(zip(parent, indices, strict=True)):
                if k is None:
                    rows.append(row)
                    continue
                r = run(i, f"turn/{j}/{gain}", rule, cfg)
                if r["started_sweep"] != k or r["turn_open"][j] != k:
                    raise ValueError("turn began before the trigger")
                rows.append(r)
            val = score(base, rows, rule, cfg)
            val["vs_bow"] = hip_fit.score(parent, rows)
            update("TURN", val)
            turns.append(val)
    # Do not count a silent gate as evidence for a useful turn. A sweep must
    # also pass the regression test with respect to the hip-only controller.
    good = [
        v
        for v in turns[1:]
        if v["turn_cases"] and hip_fit.priority(dict(v["vs_bow"], rule=v["rule"]))[0]
    ]
    winner = max([selected, *good], key=rank)
    return {
        "base": zero,
        "bows": [e for e, _ in candidates[1:]],
        "best_bow": selected,
        "sweeps": turns[1:],
        "winner": winner,
    }


def configs(doc):
    rule = doc["results"]["winner"]["rule"]
    cfg = doc["results"]["winner"]["gate"]
    return (
        {"rule": rule, "sha": rule_id(rule), "weights": doc["weights"]},
        {"gate": cfg, "sha": gate_id(cfg, rule)},
    )


def fit(args):
    from common import save

    pace = Budget(args.share)
    if args.out.exists() and not args.resume:
        raise FileExistsError(args.out)
    src = json.loads((args.hips / "hips.json").read_text("utf8"))
    w = read_weights(args.weights, "rise")
    if src["weights"] != digest(w) or src["sha"] != rule_id(src["rule"]):
        raise ValueError("wrong warm start")
    batch = hip_fit.cases(args.offset, args.samples)
    sim = Session(pace, False)
    header = dict(
        **signature(),
        source=src,
        weights=digest(w),
        hashes=sim.hashes,
        worlds=1,
        split="train",
        backend="native-BAM",
        seeds=[int(p.seed) for p, draw in batch],
        offset=args.offset,
        n=args.samples,
    )
    path = args.out / "search.json"
    if args.resume:
        doc = json.loads(path.read_text("utf8"))
        if doc["status"] != "running" or any(doc[k] != v for k, v in header.items()):
            raise ValueError("resume inputs changed")
    else:
        args.out.mkdir(parents=True)
        doc = dict(**header, blocks=[{} for _ in batch], evaluations=0, status="running")

    def write():
        doc["runtime"] = pace.stats()
        save(path, doc)

    def run(i, name, rule, cfg):
        block = doc["blocks"][i]
        if name not in block:
            check_stop()
            ctrl = RescueHead(w, rule, cfg, sim)
            r = ctrl.label(sim.roll(batch[i], w, control=ctrl))
            r["turn_open"] = [first_turn(ctrl.turn_trace, turn_gate(*window)) for window in WINDOWS]
            if name != "base" and r["pair"] != block["base"]["row"]["pair"]:
                raise ValueError("different initial conditions")
            block[name] = {"rule": rule, "gate": cfg, "row": r}
            doc["evaluations"] += 1
            if doc["evaluations"] % 4 == 0:
                write()
        if (block[name]["rule"], block[name]["gate"]) != (rule, cfg):
            raise ValueError("cache parameters changed")
        return block[name]["row"]

    def update(stage, row):
        write()
        print(
            stage,
            doc["evaluations"],
            row["rule"],
            row["gate"],
            {
                k: row[k]
                for k in (
                    "passed",
                    "strict",
                    "saved",
                    "lost",
                    "new_head_overruns",
                    "peak",
                    "bow_cases",
                    "turn_cases",
                    "objective",
                )
            },
            flush=True,
        )

    doc["results"] = select(len(batch), src["rule"], run, update)
    for key, value in zip(("hips", "rescue"), configs(doc), strict=True):
        save(args.out / (key + ".json"), value)
    doc["status"] = "complete"
    update("COMPLETE", doc["results"]["winner"])


def main():
    restrict()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hips", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--offset", type=int, default=125440)
    p.add_argument("--share", type=float, default=0.25)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not 1 <= args.samples <= 128:
        p.error("use 1 to 128 serial starts")
    fit(args)


if __name__ == "__main__":
    main()
