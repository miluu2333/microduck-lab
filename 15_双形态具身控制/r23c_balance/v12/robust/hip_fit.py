"""Fit neck-assisted rolling and hip-synchronized bowing on matched single-world starts."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

from . import active_timing, hip_head
from .active_policy import digest, read_weights
from .active_timing import merit
from .base import check_stop
from .hip_head import TIMES, HipHead, rule_id, setting
from .quiet import Budget, restrict
from .quiet_fit import Session, code_chain, scenario

# A turn is fitted first. Then the entire turn policy is held fixed for all
# hip variants. Evaluate the opposite direction and the unmodified parent too.
TURNS = (0.0, 0.48, -0.48, 0.92, -0.92)
WAITS = (0, 100, 160, 220)
BOWS = [(t, 0.76) for t in TIMES] + [("sync", -0.76), ("sync", 0.35)]


def signature():
    return dict(
        code=code_chain(),
        motion=sha256(Path(hip_head.__file__).read_bytes()).hexdigest(),
        search=sha256(Path(__file__).read_bytes()).hexdigest(),
        objective=sha256(Path(active_timing.__file__).read_bytes()).hexdigest(),
    )


def cases(offset, n):
    return [scenario("rise", offset + i) for i in range(n)]


def score(base, rows):
    result = merit(base, rows)

    def delay(r):
        # Arrival towards supine is useful only when not already standing.
        return min(3.0, 0.02 * (r["first_back"] if r["first_back"] is not None else 500))

    change = sum(
        delay(x) - delay(y)
        for x, y in zip(base, rows, strict=True)
        if x["initial_tilt_deg"] >= 60 and x["first_back"] != 0
    )
    new_over = sum(
        x["head_overrun_deg"] == 0 < y["head_overrun_deg"] for x, y in zip(base, rows, strict=True)
    )
    peak = max(r["head_peak_N"] for r in rows)
    new_peak = max(0, peak - max(r["head_peak_N"] for r in base))
    # Full recovery has much more weight than reaching the staging pose.
    value = result["merit"] + 0.8 * change - 2 * new_over - 0.3 * new_peak
    return dict(
        **result,
        objective=round(value, 6),
        back_s_saved=round(change, 5),
        passed=sum(r["passed"] for r in rows),
        strict=sum(r["strict"] for r in rows),
        new_head_overruns=new_over,
        peak=peak,
        active=sum(bool(r["assisted_frames"]) for r in rows),
    )


def priority(entry):
    # The zero-action policy is always available. A clean improvement outranks
    # a faster policy that breaks an already successful start.
    good = not entry["lost"] and entry["strict_delta"] >= 0 and not entry["new_head_overruns"]
    return (
        good,
        entry["objective"],
        -abs(entry["rule"]["bow"]),
        -abs(entry["rule"]["roll"]),
        entry["rule"]["wait"],
    )


def onset(row, rule):
    seq = row["tucks"] if rule["when"] == "lead" else row["extensions"]
    return next((k for k in seq if k >= rule["wait"]), None)


def select(blocks, evaluate, notify=lambda *x: None):
    """Deterministic search. Identical causal prefixes reuse a full recorded trajectory."""
    base = [evaluate(i, setting(), "base") for i in range(len(blocks))]
    turns = []
    for a in TURNS:
        rule = setting(roll=a)
        rows = [
            evaluate(i, rule, "roll/" + str(a)) if a and r["first_roll"] is not None else r
            for i, r in enumerate(base)
        ]
        entry = dict(rule=rule, **score(base, rows))
        turns.append((entry, rows))
        notify("TURN", entry)
    turn, parent = max(turns, key=lambda x: priority(x[0]))
    roll = turn["rule"]["roll"]
    hip = [turn]
    for when, bow in BOWS:
        for wait in WAITS:
            rule = setting(when, bow, roll, wait)
            rows = []
            for i, r in enumerate(parent):
                k = onset(r, rule)
                if k is None:
                    rows.append(r)
                    continue
                # The switch is sampled only at a new tuck or extension.
                # Different waits pointing at the same event use the same action
                # forever after, because elapsed episode time is monotonic.
                name = f"{when}/{bow}/{k}"
                row = evaluate(i, rule, name)
                if onset(row, rule) != k:
                    raise ValueError("hip trigger changed before activation")
                if not roll and row["first_added"] is not None and row["first_added"] < k:
                    raise ValueError("early intervention")
                rows.append(row)
            entry = dict(rule=rule, **score(base, rows))
            hip.append(entry)
            notify("BOW", entry)
    return dict(turn=[e for e, _ in turns], roll=turn, bow=hip[1:], winner=max(hip, key=priority))


def config(cfg):
    r = cfg["results"]["winner"]["rule"]
    return dict(weights=cfg["weights"], rule=r, sha=rule_id(r))


def fit(args):
    from common import save

    pace = Budget(args.share)
    check_stop()
    out = args.out
    if out.exists() and not args.resume:
        raise FileExistsError(out)
    w = read_weights(args.fit / f"rise_{args.iteration:04}.json", "rise")
    session = Session(pace, not args.bam)
    batch = cases(args.offset, args.samples)
    head = dict(
        **signature(),
        weights=digest(w),
        iteration=args.iteration,
        hashes=session.hashes,
        offset=args.offset,
        n=len(batch),
        seeds=[int(p.seed) for p, _ in batch],
        split="train",
        worlds=1,
        backend="native-BAM" if args.bam else "native-search",
    )
    out.mkdir(parents=True, exist_ok=True)
    path = out / "search.json"
    if args.resume:
        cfg = json.loads(path.read_text("utf8"))
        if cfg["status"] != "running" or any(cfg[k] != v for k, v in head.items()):
            raise ValueError("incompatible or completed hip fit")
    else:
        cfg = dict(**head, blocks=[{} for _ in batch], status="running", evaluations=0)

    def write():
        cfg["runtime"] = pace.stats()
        save(path, cfg)

    def evaluate(i, rule, name):
        block = cfg["blocks"][i]
        if name not in block:
            check_stop()
            ctrl = HipHead(w, rule, session)
            row = ctrl.label(session.roll(batch[i], w, control=ctrl))
            if name != "base" and row["pair"] != block["base"]["row"]["pair"]:
                raise RuntimeError("different start")
            block[name] = dict(rule=rule, row=row)
            cfg["evaluations"] += 1
            if cfg["evaluations"] % 4 == 0:
                write()
        return block[name]["row"]

    def notify(tag, entry):
        write()
        print(
            tag,
            cfg["evaluations"],
            entry["rule"],
            {
                k: entry[k]
                for k in (
                    "passed",
                    "strict",
                    "saved",
                    "lost",
                    "active",
                    "objective",
                    "back_s_saved",
                    "new_head_overruns",
                    "peak",
                )
            },
            flush=True,
        )

    cfg["results"] = select(cfg["blocks"], evaluate, notify)
    cfg["status"] = "complete"
    save(out / "hips.json", config(cfg))
    write()
    print("COMPLETE", cfg["evaluations"], cfg["results"]["winner"], cfg["runtime"], flush=True)


def main():
    restrict()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--offset", type=int, default=95600)
    p.add_argument("--samples", type=int, choices=range(8, 97), default=32)
    p.add_argument("--share", type=float, default=0.27)
    p.add_argument("--bam", action="store_true")
    p.add_argument("--resume", action="store_true")
    fit(p.parse_args())


if __name__ == "__main__":
    main()
