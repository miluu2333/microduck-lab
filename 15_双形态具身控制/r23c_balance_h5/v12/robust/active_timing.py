"""Learn how much to use a trained neck motion on successive rocking attempts."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .active_policy import ActiveHead, digest, read_weights
from .base import check_stop
from .quiet import Budget, restrict
from .quiet_fit import Session, code_chain, scenario

UNIT = (1.0, 1.0, 1.0)
# Unitless multipliers BEFORE the common head amplitude and slew limits.
# A negative candidate permits the opposite response. The incumbent is always tested.
PROPOSALS = (0.0, 0.25, 0.62, 1.0, -0.55)


def validate(gains):
    if len(gains) != 3 or any(not -1.0 <= v <= 1.0 for v in gains):
        raise ValueError("expected three finite attempt gains in [-1,1]")
    return tuple(map(float, gains))


def timing_id(gains):
    return sha256(np.array(validate(gains), dtype="<f8").tobytes()).hexdigest()


def load_gains(folder, task, weights):
    file = Path(folder) / "timing.json"
    if task != "rise" or not file.is_file():
        return UNIT
    cfg = json.loads(file.read_text("utf8"))
    if cfg["policy"] != digest(weights) or cfg["timing_sha"] != timing_id(cfg["gains"]):
        raise ValueError("timing / weights mismatch")
    return validate(cfg["gains"])


class TimedHead(ActiveHead):
    """Count releases from the observed base command and gravity, with no case labels."""

    def __init__(self, weights, gains):
        super().__init__("rise", weights)
        self.gains = validate(gains)
        self.releases = 0

    def features(self, q, g, w):
        f = super().features(q, g, w)
        if self.state[3] == 1:
            self.releases += 1
        if f is None:
            return None
        a, x, y = f
        return a * self.gains[min(2, self.releases - 1)], x, y


def merit(baseline, rows):
    """Strong penalty for breaking a previously successful or clean start."""
    if [r["pair"] for r in baseline] != [r["pair"] for r in rows]:
        raise ValueError("unpaired timing training")
    saved = sum(y["passed"] and not x["passed"] for x, y in zip(baseline, rows, strict=True))
    lost = sum(x["passed"] and not y["passed"] for x, y in zip(baseline, rows, strict=True))
    strict = sum(int(y["strict"]) - int(x["strict"]) for x, y in zip(baseline, rows, strict=True))
    delta = sum(y["return"] - x["return"] for x, y in zip(baseline, rows, strict=True))
    hard = sum(y["head_peak_N"] - x["head_peak_N"] for x, y in zip(baseline, rows, strict=True))
    return dict(
        merit=round(14 * saved - 24 * lost + 2.5 * strict + delta - 0.025 * hard, 6),
        saved=saved,
        lost=lost,
        strict_delta=strict,
        delta=round(delta, 6),
        head_delta=round(hard, 5),
    )


def training_cases(offset, n):
    # Disjoint blocks, alternating the harder targeted starts and broad domain draws.
    for i in range(n):
        block = offset + i
        yield scenario("rise", block, focus=(i // 8) % 2 == 0)


def fit(args):
    from common import save

    pace = Budget(args.share)
    check_stop()
    w = read_weights(args.fit / f"rise_{args.iteration:04}.json", "rise")
    a = args.out
    state_path = a / "search.json"
    if a.exists() and not args.resume:
        raise FileExistsError(a)
    a.mkdir(parents=True, exist_ok=True)
    session = Session(pace, True)
    cases = list(training_cases(args.offset, args.samples))
    head = dict(
        code=code_chain(),
        timing_code=sha256(Path(__file__).read_bytes()).hexdigest(),
        hashes=session.hashes,
        policy=digest(w),
        iteration=args.iteration,
        n=args.samples,
        offset=args.offset,
        split="train",
        worlds=1,
        seeds=[int(p.seed) for p, _ in cases],
    )
    if args.resume:
        state = json.loads(state_path.read_text("utf8"))
        if any(state[k] != v for k, v in head.items()) or state["status"] == "complete":
            raise ValueError("incompatible or finished timing run")
    else:
        state = dict(**head, status="running", rollouts={}, path=[], evaluations=0)

    def get(i, gains):
        check_stop()
        key = timing_id(gains)
        entry = state["rollouts"].setdefault(key, dict(gains=list(gains), cases={}))
        by = entry["cases"]
        if str(i) not in by:
            ctrl = TimedHead(w, gains)
            row = session.roll(cases[i], w, control=ctrl)
            row["releases"] = ctrl.releases
            by[str(i)] = row
            state["evaluations"] += 1
            if state["evaluations"] % 4 == 0:
                save(state_path, state)
        return by[str(i)]

    gains = [0.0, 0.0, 0.0]
    refs = [get(i, gains) for i in range(args.samples)]
    print(
        "REFERENCE",
        sum(x["passed"] for x in refs),
        "of",
        len(refs),
        "releases",
        [x["releases"] for x in refs],
        flush=True,
    )
    best = refs
    # Fit later attempts first. If a release was never reached, a change to its
    # gain cannot affect this trajectory. Reuse that exact recorded result.
    state["path"] = []
    for j in (2, 1, 0):
        options = []
        for gain in PROPOSALS:
            candidate = gains.copy()
            candidate[j] = gain
            rows = [
                row if gain == gains[j] or row["releases"] <= j else get(i, candidate)
                for i, row in enumerate(best)
            ]
            result = merit(refs, rows)
            options.append((result, candidate, rows))
            print("TRIAL", candidate, result, "evaluations", state["evaluations"], flush=True)
        # Exact ties prefer keeping the lower absolute amplitude.
        result, gains, best = max(options, key=lambda item: (item[0]["merit"], -abs(item[1][j])))
        state["path"].append(
            dict(index=j, selected=gains, candidates=[dict(gains=w0, **r) for r, w0, _ in options])
        )
        state["runtime"] = pace.stats()
        save(state_path, state)
        print("CHOSEN", j, gains, result, flush=True)
    state.update(status="complete", gains=gains, timing_sha=timing_id(gains), runtime=pace.stats())
    save(a / "timing.json", {k: state[k] for k in ("policy", "iteration", "gains", "timing_sha")})
    save(state_path, state)
    print("COMPLETE", gains, merit(refs, best), state["evaluations"], pace.stats(), flush=True)


def main():
    restrict()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--offset", type=int, default=81200)
    p.add_argument("--samples", type=int, default=24, choices=range(8, 65))
    p.add_argument("--share", type=float, default=0.27)
    fit(p.parse_args())


if __name__ == "__main__":
    main()
