"""Continue the selected 3050 head residual in full BAM on shallow relief."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import relief, support
from .active_policy import SHAPE, digest, parameters, read_weights
from .base import check_stop
from .protocol import HEAD_RMSE_MAX
from .quiet import Budget, restrict
from .quiet_fit import code_chain, mirrored_update, reward

BATCH = 8
N = 128
SEED = 132877
PRESERVE = ("hips.json", "rescue.json", "rise.json")


def signature():
    return dict(
        chain=code_chain(),
        change=sha256(Path(__file__).read_bytes()).hexdigest(),
        relief=sha256(Path(relief.__file__).read_bytes()).hexdigest(),
        support=sha256(Path(support.__file__).read_bytes()).hexdigest(),
    )


def objective(r):
    # Evaluate the actual user command, keeping large head movements in the task.
    raw = reward("balance", r)
    if round(float(raw), 7) != r["return"]:
        raise ValueError("training score mismatch")
    timeout = np.mean([u["recover_s"] if u["passed"] else 2.0 for u in r["pushes"]])
    peak = np.mean([min(40, u["peak_deg"]) for u in r["pushes"]])
    err = np.mean(np.minimum(2, np.asarray(r["head_rmse_rad"]) / HEAD_RMSE_MAX))
    both = r["support"]["stable_on_both"]
    return round(
        float(
            raw
            + 0.45 * r["strict"]
            + 0.55 * both
            - 1.6 * timeout
            - 0.024 * peak
            - 0.43 * err
            - 3.0 * min(0.35, r["max_drift_m"])
        ),
        9,
    )


def noise(i):
    return np.random.default_rng([SEED, i]).normal(size=SHAPE)


def schedule(g):
    t = g / (N // BATCH - 1)
    return 0.19 - 0.095 * t, 0.076 - 0.043 * t


def proposal(w, i):
    radius, _ = schedule(i // BATCH)
    eps = radius * noise(i)
    return [w + eps, w - eps]


def update(w, batch, g):
    if len(batch) != BATCH:
        raise ValueError("invalid batch size")
    radius, rate = schedule(g)
    losses = np.array([r["objectives"] for r in batch])
    dirs = np.stack([noise(g * BATCH + i) for i in range(BATCH)])
    theta = mirrored_update(w, dirs, losses, radius, rate)
    return theta, dict(
        generation=g + 1,
        radius=radius,
        rate=rate,
        weights=theta.tolist(),
        sha=digest(theta),
        difference=(losses[:, 0] - losses[:, 1]).tolist(),
    )


def match(row, w, i):
    p, cfg = relief.case("fit", i)
    if p.split != "train" or row["weights"] != [digest(u) for u in proposal(w, i)]:
        raise ValueError("wrong split or weights")
    a, b = row["arms"]
    if a["pair"] != b["pair"] or a["initial_tilt_deg"] != b["initial_tilt_deg"]:
        raise ValueError("mismatched rollout")
    for r in (a, b):
        if (
            r["case"] != p.block
            or p.seed != r["seed"]
            or r["draw"] != cfg
            or not r["motion_sha"]
        ):
            raise ValueError("mismatched training draw")
    if row["objectives"] != [objective(a), objective(b)]:
        raise ValueError("edited training score")


def verify(doc, meta, start, complete):
    if not all(doc[k] == v for k, v in meta.items()) or doc["status"] != (
        "complete" if complete else "running"
    ):
        raise ValueError("unexpected branch, status or parent")
    count = len(doc["episodes"])
    if count > N or complete and count != N or len(doc["history"]) != count // BATCH:
        raise ValueError("partial or unexpected update")
    w = start
    seen = set()
    for i, row in enumerate(doc["episodes"]):
        match(row, w, i)
        seed = row["arms"][0]["seed"]
        if seed in seen:
            raise ValueError("duplicate training seed")
        seen.add(seed)
        if (i + 1) % BATCH == 0:
            g = i // BATCH
            w, expected = update(w, doc["episodes"][g * BATCH : i + 1], g)
            if expected != doc["history"][g]:
                raise ValueError("feedback update changed")
    return w


def output(folder, fit, w, check):
    from common import save

    items = {f: json.loads((fit / f).read_text("utf8")) for f in PRESERVE}
    items["balance.json"] = parameters("balance", w)
    for k, obj in items.items():
        dest = folder / k
        if not check and not dest.exists():
            save(dest, obj)
        if json.loads(dest.read_text("utf8")) != obj:
            raise ValueError("unexpected archived parameters")


def train(a):
    from common import save, sha

    file = a.out / "steady.json"
    start = read_weights(a.fit / "balance.json", "balance")
    reset = json.loads(a.reset.read_text("utf8"))
    if (
        reset["trials"][0] != reset["trials"][2]
        or not reset["trials"][0]["max_contact_offset_mm"]
    ):
        raise ValueError("missing replay check")
    meta = dict(
        status_source="balance-refinement-native-BAM",
        split="train",
        worlds=1,
        offset=relief.START["fit"],
        samples=N,
        batch=BATCH,
        noise_seed=SEED,
        parent=digest(start),
        reset_sha=sha(a.reset),
        preserved={f: sha(a.fit / f) for f in PRESERVE},
        hashes=reset["hashes"],
        code=signature(),
    )
    if a.resume or a.check:
        doc = json.loads(file.read_text("utf8"))
        w = verify(doc, meta, start, a.check)
        if a.check:
            output(a.out, a.fit, w, True)
            print(
                "VERIFIED",
                len(doc["episodes"]),
                "paired attempts",
                len(doc["history"]),
                "updates",
                digest(w),
            )
            return
        doc.setdefault("prior", []).append(doc["runtime"])
    else:
        a.out.mkdir(parents=True)
        w = start
        doc = dict(**meta, episodes=[], history=[], status="running")
    pace = Budget(a.share)
    session = relief.ReliefSession(pace)
    if session.hashes != meta["hashes"]:
        raise ValueError("changed environment")
    for i in range(len(doc["episodes"]), N):
        check_stop()
        cond = relief.case("fit", i)
        candidate = proposal(w, i)
        arms = [session.roll(cond, u, observe=relief.FootTape()) for u in candidate]
        row = dict(
            weights=[digest(u) for u in candidate],
            arms=arms,
            objectives=[objective(r) for r in arms],
        )
        match(row, w, i)
        doc["episodes"].append(row)
        if (i + 1) % BATCH == 0:
            w, info = update(w, doc["episodes"][-BATCH:], i // BATCH)
            doc["history"].append(info)
            print(
                "FEEDBACK", i + 1, "/", N, "generation", info["generation"], flush=True
            )
        doc["runtime"] = pace.stats()
        save(file, doc)
    doc["status"] = "complete"
    repeated = verify(doc, meta, start, True)
    np.testing.assert_array_equal(w, repeated)
    output(a.out, a.fit, w, False)
    save(file, doc)
    print("COMPLETE", digest(w), pace.stats(), flush=True)


if __name__ == "__main__":
    restrict()
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "reset", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--share", type=float, default=0.25)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--resume", action="store_true")
    train(ap.parse_args())
