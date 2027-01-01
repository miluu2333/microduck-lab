"""Single-robot, simulation-only test of the handoff from getting up to standing.

Carry qpos, qvel, ground, servo lag, actuator targets and the previous joint
command into the balance policy. Never inject a reset or a stabilising force.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import active_runtime, support
from .active_policy import TASKS, read_weights
from .base import check_stop
from .hip_head import PHASES
from .protocol import DT, broaden, head_track
from .quiet import Budget, restrict
from .quiet_eval import HipTape
from .quiet_fit import Session, code_chain, scenario

START = 16800
SECTIONS = 3
STABLE_TICKS = 20
ARMS = ("base", "learned")


def plan_after(block):
    """Three seven-second recordings of push times and one continuous gaze target."""
    # Determined before the fall. Forces are in the world frame in both arms.
    plans = [scenario("balance", block + 280 * j, "dev")[0] for j in range(SECTIONS)]
    first = plans[0]
    n = first.steps
    rng = np.random.default_rng([first.seed, 24506])
    target = head_track(rng, DT * np.arange(n * SECTIONS), 1, first.level)
    if block % 3 != 1:
        target = broaden(target)
    data = replace(
        first,
        head=target,
        twist=np.concatenate([p.twist for p in plans]),
        force=np.concatenate([p.force for p in plans]),
        pulses=np.concatenate([p.pulses + n * j for j, p in enumerate(plans)], axis=1),
    )
    h = sha256()
    for x in (data.force, data.pulses, data.twist, data.head):
        h.update(np.ascontiguousarray(x).tobytes())
    return data, {
        "plan_sha": h.hexdigest(),
        "seeds": [p.seed for p in plans],
        "wide": block % 3 != 1,
    }


def ready(phase, tilt, omega):
    """Fixed test boundary at 10 s. This decision uses only controller phase and IMU."""
    if min(len(x) for x in (phase, tilt, omega)) < STABLE_TICKS:
        return False
    return bool(
        np.all(np.asarray(phase[-STABLE_TICKS:]) == 1)
        and np.all(np.asarray(tilt[-STABLE_TICKS:]) <= 10)
        and np.all(np.asarray(omega[-STABLE_TICKS:]) <= 1.4)
    )


def continue_balance(session, p, draw, model):
    from world import HOME

    from .native import snapshot, trial
    from .surface_probe import Surface

    sim = session.sim
    teacher = session.teachers["balance"]
    normal = sim.d.geom_xmat[0].reshape(3, 3)[:, 2].copy()
    last = sim.lastgoal.copy()
    before = snapshot(sim)
    time0 = float(sim.d.time)
    # Match exactly the same terrain constants used by quiet_fit.Session.roll.
    floor = Surface(sim, "angular" if draw["soft"] else "firm")
    floor.coeff[3:] = draw["drag"]
    sim.m.geom_friction[0, 0] = draw["mu"]
    floor.contact[:2] = draw["mu"]
    if model is not None:
        model.reset()

    class Previous:
        home = teacher.home
        count = 0

        def predict(self, obs):
            if not self.count:
                obs = obs.copy()
                obs[0, 34:48] = (last - HOME).astype(np.float32)
            self.count += 1
            if model is None:
                return teacher.predict(obs)
            model.step(obs)
            return (model.raw - HOME)[None]

    actor = Previous()
    diag = {}
    jumps = []

    def check(sim, k, foot, raw, goal, head):
        if not k:
            jumps.append(abs(last - goal))
        if model is not None and (
            np.abs(raw - model.raw).max() > 1e-6
            or np.abs(goal - model.goal).max() > 1e-6
            or len(model.commands) != k + 1
        ):
            raise ValueError("balance goal does not match the combined graph")

    first, row = trial(
        sim,
        p,
        0,
        actor,
        True,
        normal,
        session.pace,
        surface=floor,
        diagnostic=diag,
        recorder=check,
        head_mode="roll",
        head_reflex=model,
    )
    if (
        before != first
        or abs(sim.d.time - time0 - DT * p.steps) > 1e-7
        or floor.n < 1
        or floor.error > 1e-5
        or actor.count != p.steps
    ):
        raise ValueError("interrupted handoff or unexpected floor contact properties")
    row.update(
        strict=bool(
            row["passed"]
            and not row["command_clip_fraction"]
            and not row["max_measured_limit_overrun_rad"]
        ),
        handoff_snapshot=before,
        handoff_at_s=round(time0, 5),
        duration_s=round(p.steps * DT, 5),
        first_change_deg=np.round(np.degrees(jumps[0]), 5).tolist(),
        first_second_peak_deg=round(float(diag["tilt"][:50].max()), 5),
        stance=support.stance(diag, row),
    )
    return row


def run_case(session, actors, weights, block):
    p, meta = plan_after(block)
    result = {}
    for arm in ARMS:
        rise, draw = case = scenario("rise", block, "dev")
        learned = arm == "learned"
        capture = HipTape(session, actors["rise"] if learned else None)
        if learned:
            row = active_runtime.audit_roll(
                session, case, weights["rise"], actors["rise"], observe=capture
            )
        else:
            row = session.roll(
                case, np.zeros_like(weights["rise"]), raw_base=True, observe=capture
            )
        tr = capture.data
        switch = ready(tr["coordination"][:, 4], tr["tilt"], tr["omega"])
        row["stance"] = support.stance(tr, row)
        row["last_phase"] = int(tr["coordination"][-1, 4])
        if abs(session.sim.d.time - DT * rise.steps) > 1e-6:
            raise ValueError("unexpected simulator clock")
        if not np.allclose(
            tr["goal"][-1] + capture.home, session.sim.lastgoal, rtol=0, atol=1e-6
        ):
            raise ValueError("previous command lost")
        tail = (
            continue_balance(session, p, draw, actors["balance"] if learned else None)
            if switch
            else None
        )
        ok = bool(row["passed"] and tail and tail["passed"])
        result[arm] = {
            "rise": row,
            "switched": switch,
            "balance": tail,
            "passed": ok,
            "strict": bool(ok and row["strict"] and tail["strict"]),
            "both": bool(
                ok
                and row["stance"]["stable_on_both"]
                and tail["stance"]["stable_on_both"]
            ),
        }
    if result["base"]["rise"]["pair"] != result["learned"]["rise"]["pair"]:
        raise ValueError("unmatched starting conditions")
    return {"block": block, **meta, **result}


def aggregate(rows):
    def counts(arr):
        tails = [r["balance"] for r in arr if r["switched"]]
        events = [p for t in tails for p in t["pushes"]]
        return {
            "n": len(arr),
            "rise": sum(x["rise"]["passed"] for x in arr),
            "switched": len(tails),
            "pushes": len(events),
            "recovered": sum(p["passed"] for p in events),
            "stand": sum(t["passed"] for t in tails),
            "no_fall": sum(not t["fell"] and not t["body_ground"] for t in tails),
            "track": sum(t["head_verified"] for t in tails),
            "drift_ok": sum(t["max_drift_m"] <= 0.12 for t in tails),
            "first_second_peak_deg": max(
                (t["first_second_peak_deg"] for t in tails), default=None
            ),
            **{k: sum(x[k] for x in arr) for k in ("passed", "strict", "both")},
        }

    common = [r for r in rows if all(r[k]["switched"] for k in ARMS)]
    return {
        "all": {k: counts([r[k] for r in rows]) for k in ARMS},
        "both_switched": {k: counts([r[k] for r in common]) for k in ARMS},
        "saved": [
            r["block"]
            for r in rows
            if not r["base"]["passed"] and r["learned"]["passed"]
        ],
        "lost": [
            r["block"]
            for r in rows
            if r["base"]["passed"] and not r["learned"]["passed"]
        ],
    }


def check(doc):
    if doc["status"] != "complete" or len(doc["rows"]) != doc["n"]:
        raise ValueError("incomplete sequence")
    if doc["summary"] != aggregate(doc["rows"]):
        raise ValueError("summary mismatch")
    unique = set()
    for i, r in enumerate(doc["rows"]):
        block = doc["start"] + i
        p, meta = plan_after(block)
        s, draw = scenario("rise", block, "dev")
        if r["block"] != block or any(r[k] != val for k, val in meta.items()):
            raise ValueError("wrong continuation plan")
        seeds = [s.seed, *meta["seeds"]]
        if len(set(seeds)) != len(seeds) or not unique.isdisjoint(seeds):
            raise ValueError("repeat draw")
        unique.update(seeds)
        if r["base"]["rise"]["pair"] != r["learned"]["rise"]["pair"]:
            raise ValueError("unmatched starts")
        for arm in ARMS:
            a = r[arm]
            first, tail = a["rise"], a["balance"]
            if first["seed"] != s.seed or first["draw"] != draw:
                raise ValueError("wrong initial draw")
            if a["switched"] != bool(tail):
                raise ValueError("missing tail")
            if tail:
                if (
                    first["last_phase"] != 1
                    or tail["handoff_at_s"] != DT * s.steps
                    or tail["duration_s"] != DT * p.steps
                ):
                    raise ValueError("wrong switch or duration")
                for (start, finish), pulse in zip(
                    p.pulses[0], tail["pushes"], strict=True
                ):
                    np.testing.assert_allclose(
                        p.force[start:finish, 0, :2].sum(0) * DT,
                        pulse["impulse_xy_Ns"],
                        atol=1e-5,
                        rtol=0,
                    )
                    if abs(pulse["at_s"] - start * DT) > 1e-6:
                        raise ValueError("push timing")
            ok = bool(first["passed"] and tail and tail["passed"])
            if (
                a["passed"] != ok
                or a["strict"] != bool(ok and first["strict"] and tail["strict"])
                or a["both"]
                != bool(
                    ok
                    and first["stance"]["stable_on_both"]
                    and tail["stance"]["stable_on_both"]
                )
            ):
                raise ValueError("sequence outcome")
    return len(unique)


def main():
    restrict()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--share", type=float, default=0.25)
    parser.add_argument("--start", type=int, default=START)
    parser.add_argument("--samples", type=int, default=28)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.start < START or not 1 <= args.samples <= 280:
        raise ValueError("choose unused development draws")
    from common import save

    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.out.exists() and not (args.resume or args.check):
        raise FileExistsError(args.out)
    pace = Budget(args.share)
    weights = {t: read_weights(args.fit / (t + ".json"), t) for t in TASKS}
    actors = {t: active_runtime.Combined(args.bundle, t, weights[t]) for t in TASKS}
    fingerprint = {
        **code_chain(),
        "runtime": sha256(Path(active_runtime.__file__).read_bytes()).hexdigest(),
        "stance": sha256(Path(support.__file__).read_bytes()).hexdigest(),
        "handoff": sha256(Path(__file__).read_bytes()).hexdigest(),
        "reader": sha256(
            Path(__file__).with_name("quiet_eval.py").read_bytes()
        ).hexdigest(),
    }
    header = {
        "n": args.samples,
        "start": args.start,
        "split": "dev",
        "stages": SECTIONS,
        "worlds": 1,
        "backend": "native-BAM",
        "code": fingerprint,
        "onnx": {k: a.sha for k, a in actors.items()},
    }
    if args.check:
        doc = json.loads(args.out.read_text("utf8"))
        if any(doc[k] != val for k, val in header.items()):
            raise ValueError("actor, schedule or code changed")
        print("checked seeds", check(doc))
        return
    session = Session(pace, False)
    if session.teachers["rise"].meta["phase_names"] != PHASES:
        raise ValueError("phase order")
    header["hashes"] = session.hashes
    doc = {**header, "rows": [], "status": "running"}
    if args.resume:
        doc = json.loads(args.out.read_text("utf8"))
        if (
            any(doc[k] != val for k, val in header.items())
            or doc["status"] != "running"
        ):
            raise ValueError("changed or complete exercise")
        doc.setdefault("prior_sessions", []).append(doc["runtime"])
    for i in range(len(doc["rows"]), args.samples):
        check_stop()
        doc["rows"].append(run_case(session, actors, weights, args.start + i))
        doc.update(runtime=pace.stats(), summary=aggregate(doc["rows"]))
        save(args.out, doc)
        print(
            "PAIR",
            i + 1,
            "/",
            args.samples,
            [
                tuple(v[k] for k in ("rise", "switched", "passed", "strict"))
                for v in doc["summary"]["all"].values()
            ],
            flush=True,
        )
    doc["status"] = "complete"
    checked = check(doc)
    save(args.out, doc)
    print("COMPLETE", checked, "seeds", doc["summary"]["all"], flush=True)


if __name__ == "__main__":
    main()
