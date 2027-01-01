"""Paired short-horizon parameter search from the trained 50 Hz R23C controller.

Keep the chosen timing/roll gains, parent networks and balance arm fixed. Adapt
the 4 x 5 rise feedback matrix on warm retries and a new stream of training starts.
There are no dev labels or per-case action lookups in the controller.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import hip_fit, rescue_fit, retry_replay
from .active_policy import SHAPE, digest, parameters, read_weights
from .base import check_stop
from .hip_head import load_rule, rule_id
from .quiet import Budget, restrict
from .quiet_fit import Session, mirrored_update, scenario
from .rescue_policy import gate_id, load_gate
from .retry_replay import MIN_STEPS, STEPS, Retry

FRESH = 172560
DIRS = 2
BATCH = 6


def signature():
    return dict(
        **rescue_fit.signature(),
        replay=sha256(Path(retry_replay.__file__).read_bytes()).hexdigest(),
        adaptation=sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def schedule(warm, fresh, seed):
    ids = [*warm, *range(FRESH, FRESH + fresh)]
    if len(ids) != len(set(ids)) or any(k >= FRESH or k < 0 for k in warm):
        raise ValueError("duplicate or wrong training block")
    return np.random.default_rng([seed, 511]).permutation(ids).tolist()


def setup(args):
    w = read_weights(args.fit / "rise.json", "rise")
    rule = load_rule(args.fit, "rise", w)
    cfg = load_gate(args.fit, "rise", rule)
    if not cfg or not rule["bow"]:
        raise ValueError("expected a trained retry controller")
    sources = []
    selected = []
    for folder in (args.hips, args.rescue):
        path = folder / "search.json"
        doc = json.loads(path.read_text("utf8"))
        if (
            doc["split"] != "train"
            or doc["status"] != "complete"
            or doc["worlds"] != 1
            or doc["backend"] != "native-BAM"
            or doc["weights"] != digest(w)
            or any(doc[k] != v for k, v in hip_fit.signature().items())
        ):
            raise ValueError("not a warm training draw")
        sources.append(sha256(path.read_bytes()).hexdigest())
        for i, group in enumerate(doc["blocks"]):
            r = group["base"]["row"]
            if r["case"] != doc["offset"] + i:
                raise ValueError("inconsistent id")
            if len(r["extensions"]) >= 2:
                selected.append(r["case"])
    winner = doc["results"]["winner"]
    if winner["rule"] != rule or winner["gate"] != cfg:
        raise ValueError("not the frozen warm start")
    meta = dict(
        **signature(),
        sources=sources,
        hashes=doc["hashes"],
        seed=args.seed,
        worlds=1,
        backend="native-BAM",
        split="train",
        initial=digest(w),
        rule=rule,
        gate=cfg,
        warm=selected,
        fresh=args.fresh,
        batch=BATCH,
        directions=DIRS,
        horizon=STEPS,
        order=schedule(selected, args.fresh, args.seed),
    )
    return meta, w


def noise_at(seed, gen, k):
    x = np.random.default_rng([seed, gen, k, 9854]).normal(size=(DIRS, *SHAPE))
    x /= np.sqrt(np.mean(x * x, axis=(1, 2), keepdims=True))
    # Give the two sagittal axes more exploration, without disabling lateral stabilization.
    x[:, 2:] *= 0.55
    return x


def scales(gen):
    r = float(np.sqrt(1 + gen / 6))
    return 0.44 / r, 0.17 / r


def params(w, gen, block, seed):
    radius, _ = scales(gen)
    return [[w + s * radius * v for s in (1, -1)] for v in noise_at(seed, gen, block)]


def rollout(session, entry, w, gen, meta):
    r = Retry(session, scenario("rise", entry), w, meta["rule"], meta["gate"])
    row = r.parent
    sample = dict(
        block=entry,
        generation=gen,
        initial=digest(w),
        seed=row["seed"],
        pair=row["pair"],
        origin="new" if entry >= FRESH else "retries",
        parent=row,
        frame=r.record.snap["when"] if r.record.snap is not None else None,
        n=len(r.record.frames),
        eligible=r.eligible,
    )
    if r.eligible:
        sample.update(
            proof=r.proof,
            center=r.center,
            pairs=[
                [dict(**r.play(u), policy=digest(u)) for u in pair]
                for pair in params(w, gen, entry, meta["seed"])
            ],
        )
    return sample


def step(w, rows, gen, seed):
    if not rows or any(not r["eligible"] or r["generation"] != gen for r in rows):
        raise ValueError("empty or mixed update")
    directions = np.concatenate([noise_at(seed, gen, r["block"]) for r in rows])
    returns = np.asarray(
        [[q["reward"] for q in pair] for r in rows for pair in r["pairs"]]
    )
    radius, rate = scales(gen)
    result = mirrored_update(w, directions, returns, radius, rate)
    return result, dict(
        generation=gen + 1,
        blocks=[r["block"] for r in rows],
        radius=radius,
        rate=rate,
        positive=int((returns[:, 0] > returns[:, 1]).sum()),
        non_ties=int((np.ptp(returns, axis=1) > 0).sum()),
        delta_norm=round(float(np.linalg.norm(result - w)), 6),
        policy=digest(result),
    )


def verify(meta, start, doc, folder, *, final):
    if any(doc[k] != v for k, v in meta.items()) or final != (
        doc["status"] == "complete"
    ):
        raise ValueError("inputs or status changed")
    if len(doc["episodes"]) > len(meta["order"]) or (
        final and len(doc["episodes"]) != len(meta["order"])
    ):
        raise ValueError("draw count")
    used, pairs, ids, batch, history = 0, set(), set(), [], []
    w = start.copy()
    for i, s in enumerate(doc["episodes"]):
        k, g = meta["order"][i], len(history)
        p, draw = scenario("rise", k)
        parent = s["parent"]
        if (
            s["block"] != k
            or s["seed"] != int(p.seed)
            or s["seed"] in ids
            or s["generation"] != g
            or s["initial"] != digest(w)
            or s["pair"] in pairs
            or parent["draw"] != draw
            or parent["seed"] != s["seed"]
            or parent["pair"] != s["pair"]
            or parent["case"] != k
            or s["eligible"] != (s["n"] >= MIN_STEPS)
            or s["n"] != (0 if s["frame"] is None else min(STEPS, p.steps - s["frame"]))
        ):
            raise ValueError(f"training draw {i} is not reproducible")
        ids.add(s["seed"])
        pairs.add(s["pair"])
        if s["eligible"]:
            if (
                len(bytes.fromhex(s["proof"])) != 32
                or s["frame"] not in parent["events"]
            ):
                raise ValueError("bad branch point")
            for values, controls in zip(
                s["pairs"], params(w, g, k, meta["seed"]), strict=True
            ):
                for obs, u in zip(values, controls, strict=True):
                    if digest(u) != obs["policy"] or not np.isfinite(obs["reward"]):
                        raise ValueError("wrong perturbation")
            batch.append(s)
            used += 1
        if len(batch) == BATCH or (batch and i + 1 == len(meta["order"])):
            w, log = step(w, batch, g, meta["seed"])
            history.append(log)
            if not np.array_equal(
                w, read_weights(folder / f"rise_{g + 1:04}.json", "rise")
            ):
                raise ValueError("update does not reproduce")
            batch.clear()
    if history != doc["history"]:
        raise ValueError("update log changed")
    if final and (not used or digest(w) == digest(start) or batch):
        raise ValueError("no completed update")
    return w, batch, used


def write_pick(folder, fit, w, meta, check):
    from common import save

    values = dict(
        rise=parameters("rise", w),
        balance=json.loads((fit / "balance.json").read_text("utf8")),
        hips=dict(rule=meta["rule"], sha=rule_id(meta["rule"]), weights=digest(w)),
        rescue=dict(gate=meta["gate"], sha=gate_id(meta["gate"], meta["rule"])),
    )
    for name, data in values.items():
        p = folder / f"{name}.json"
        if check or p.exists():
            if data != json.loads(p.read_text("utf8")):
                raise ValueError("changed output")
        else:
            save(p, data)


def fit(args):
    from common import save

    meta, start = setup(args)
    f = args.out / "updates.json"
    if args.check or args.resume:
        doc = json.loads(f.read_text("utf8"))
        w, batch, n = verify(meta, start, doc, args.out, final=args.check)
        if args.check:
            write_pick(args.out, args.fit, w, meta, True)
            print(
                "VERIFIED",
                n,
                "verified prefixes",
                n * DIRS,
                "directions",
                len(doc["history"]),
                "updates",
            )
            return
        if "runtime" in doc:
            doc.setdefault("prior_sessions", []).append(doc["runtime"])
    else:
        args.out.mkdir(parents=True)
        doc = dict(**meta, episodes=[], history=[], status="running")
        w, batch, n = start.copy(), [], 0
        save(f, doc)

    pace = Budget(args.share)
    session = Session(pace, False)
    if session.hashes != meta["hashes"]:
        raise ValueError("physics changed")
    todo = meta["order"]
    for i in range(len(doc["episodes"]), len(todo)):
        check_stop()
        gen = len(doc["history"])
        row = rollout(session, todo[i], w, gen, meta)
        doc["episodes"].append(row)
        if row["eligible"]:
            n += 1
            batch.append(row)
        if len(batch) == BATCH or (batch and i + 1 == len(todo)):
            w, log = step(w, batch, gen, args.seed)
            doc["history"].append(log)
            save(args.out / f"rise_{gen + 1:04}.json", parameters("rise", w))
            batch.clear()
            print("UPDATE", log, flush=True)
        doc.update(runtime=pace.stats())
        save(f, doc)
        print(
            "DRAW",
            i + 1,
            "/",
            len(todo),
            "case",
            todo[i],
            "segments",
            n,
            "anchor",
            row["frame"],
            flush=True,
        )
    doc["status"] = "complete"
    verify(meta, start, doc, args.out, final=True)
    write_pick(args.out, args.fit, w, meta, False)
    save(f, doc)
    print(
        "COMPLETE",
        len(todo),
        "starts",
        n,
        "verified retries",
        n * DIRS * 2,
        "short alternatives",
        pace.stats(),
    )


def main():
    restrict()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--hips", type=Path, required=True)
    ap.add_argument("--rescue", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fresh", type=int, default=120)
    ap.add_argument("--seed", type=int, default=8772)
    ap.add_argument("--share", type=float, default=0.25)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not 0 <= a.fresh <= 512:
        ap.error("fresh must be in 0..512")
    fit(a)


if __name__ == "__main__":
    main()
