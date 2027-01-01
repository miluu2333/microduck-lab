"""Train the bounded R23C head policy using antithetic rollouts in one MuJoCo world."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from .active_policy import SHAPE, TASKS, ActiveHead, parameters, read_weights
from .base import AXES, V11_SHA, Frozen, check_stop
from .protocol import (
    BASE_SHA,
    DT,
    HEAD,
    HEAD_RMSE_MAX,
    broaden,
    fallen_quats,
    plan,
)
from .quiet import Budget, restrict


def scenario(task, block, split="train", focus=False):
    """One deterministic draw. Development and training use disjoint RNG streams."""
    if split not in ("train", "dev") or task not in TASKS or (focus and split != "train"):
        raise ValueError("unsupported training/evaluation split")
    level = 2 if task == "rise" or block % 4 == 0 else 3
    p = plan(task, split, block, level, 1)
    rng = np.random.default_rng([p.seed, 8172])
    kind = block % 4
    if task == "rise" and focus:
        # Emphasize the transition with the greatest available head momentum first.
        p.pose[0] = (1, 1, 4, 1, 0, 1, 3, 6)[block % 8]
        p.start_q[:] = fallen_quats(rng, p.pose)
        p.random_joints[0] = block % 8 in (3, 6, 7)
    wide = task == "balance" and block % 3 != 1
    if wide:
        p = replace(p, head=broaden(p.head))
    mu = rng.uniform(0.32, 0.55) if kind in (1, 2) else rng.uniform(0.70, 1.22)
    slope = rng.uniform(0.5, 4.5) if kind in (2, 3) else 0.0
    soft = task == "rise" and kind in (1, 2)
    drag = rng.uniform(0.0035, 0.009) if soft else 0.0
    if task == "rise" and focus and block % 4 < 2:
        slope = 0.0
        soft = True
        mu = 0.33
        drag = rng.uniform(0.005, 0.008)
    cfg = {
        "pack_g": rng.uniform(40, 70),
        "head": rng.uniform(0.93, 1.07),
        "mu": 1.0,
        "volt": rng.uniform(6.9, 7.5),
        "kp": rng.uniform(4.6, 5.3),
        "delay": int(rng.integers(0, 4)),
    }
    if focus and block % 8 == 1 and task == "rise":
        cfg = {}
    setup = {"dynamics": cfg, "slope_deg": slope, "mu": mu, "soft": soft, "drag": drag, "wide": wide}
    return p, setup


def reward(task, row):
    """Terminal outcome plus timing and penalties; score() remains independent."""
    penalty = (
        0.7 * row["command_clip_fraction"]
        + 2.0 * min(1.0, row["max_measured_limit_overrun_rad"] / 0.08)
        + 0.45 * min(1.0, row["head_overrun_deg"] / 3.0)
        + 0.05 * row["effort"]
    )
    if task == "rise":
        return (
            4.0 * row["passed"]
            + 1.2 * row["final_hold"]
            + 3.5 * row["stable_frac"]
            - 0.33 * (row["hold_start_s"] if row["hold_start_s"] is not None else 10.0)
            - 1.8 * row["lost_after_hold"]
            - 0.014 * min(60.0, row["head_peak_N"])
            - 0.35 * row["head_contact_s"]
            - penalty
        )
    pushes = row["pushes"]
    if len(pushes) != 2:
        raise ValueError("expected two unannounced disturbances")
    return (
        3 * row["passed"]
        + 1.0 * row["final_hold"]
        - 3.0 * row["fell"]
        - 2.0 * row["body_ground"]
        + 1.4 * row["stable_frac"]
        + 1.0 * row["head_verified"]
        - 5.5 * min(row["max_drift_m"], 0.55)
        - 2 * min(row["final_drift_m"], 0.45)
        - 0.3 * sum(np.array(row["head_rmse_rad"]) / HEAD_RMSE_MAX)
        + sum(
            0.7 * u["passed"] - 0.82 * (u["recover_s"] or 2.0) - 0.022 * min(u["peak_deg"], 50.0)
            for u in pushes
        )
        - penalty
    )


def code_chain():
    root = Path(__file__).resolve().parent
    files = [
        "active_policy",
        "quiet_fit",
        "protocol",
        "base",
        "scoring",
        "native",
        "head_control",
        "r23c",
        "surface_probe",
        "../../world",
        "../../actor",
        "../../fast14",
    ]
    return {k: sha256((root / (k + ".py")).read_bytes()).hexdigest() for k in files}


class Session:
    def __init__(self, pace, search):
        from actor import RecurrentDuck
        from common import MODEL, sha
        from world import HD, Sim

        from .native import V11
        from .r23c import replay_model

        self.pace = pace
        check_stop()
        if sha(V11) != V11_SHA:
            raise ValueError("V11R hash mismatch")
        self.sim = Sim(fast=search, source="scene", compiled=replay_model())
        self.teachers = {"rise": RecurrentDuck(V11), "balance": Frozen("mud")}
        self.hashes = {f.name: sha(f) for f in (MODEL / "robot.xml", MODEL / "scene.xml", HD)}
        self.hashes.update(v11r=V11_SHA, velstand=BASE_SHA)
        if (
            tuple(self.sim.names) != AXES
            or tuple(self.teachers["rise"].joints) != AXES
            or not np.isclose(self.sim.m.opt.timestep * 4, DT)
        ):
            raise RuntimeError("unexpected servo mapping or step")
        self.pace.check()

    def roll(self, case, weights, *, observe=None, control=None, raw_base=False):
        import mujoco as mj

        from .native import place, trial
        from .surface_probe import Surface

        sim = self.sim
        self.pace.check()
        p, params = case
        sim.vary(**params["dynamics"])
        normal_rng = np.random.default_rng([p.seed, 14017])
        floor = Surface(sim, "angular" if params["soft"] else "firm")
        floor.coeff[3:] = params["drag"]
        sim.m.geom_friction[0, 0] = params["mu"]
        floor.contact[:2] = params["mu"]
        normal = place(sim, p, 0, normal_rng, params["slope_deg"])
        start = sim.d.qpos.copy()
        controller = control if control is not None else ActiveHead(p.task, weights)
        ids = np.array(HEAD)
        head_bodies = {
            sim.m.body(name).id for name in ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft")
        }
        is_head = np.array([int(i) in head_bodies for i in sim.m.geom_bodyid])
        loads = np.zeros(p.steps)
        angles = np.empty((p.steps, 4))
        wrench = np.empty(6)
        tr = {}
        if observe is not None:
            observe.begin(sim, p, normal)

        def record(sim, k, foot, raw, goal, head):
            angles[k] = sim.d.qpos[7:][ids]
            for j, c in enumerate(sim.d.contact):
                a, b = c.geom
                if (a == 0 and is_head[b]) or (b == 0 and is_head[a]):
                    mj.mj_contactForce(sim.m, sim.d, j, wrench)
                    loads[k] += abs(wrench[0])
            if observe is not None:
                observe.frame(sim, k, foot, raw, goal, head, loads[k])

        net = self.teachers[p.task]
        key, row = trial(
            sim,
            p,
            0,
            net,
            p.task == "balance",
            normal,
            self.pace,
            head_mode="roll",
            surface=floor,
            diagnostic=tr,
            recorder=record,
            head_reflex=None if raw_base else controller,
        )
        if floor.n < 1 or floor.error > 1.0e-5 or not np.isfinite(angles).all():
            raise ValueError(f"unexpected contact or no ground: {floor.n} {floor.error}")
        pair = sha256(
            bytes.fromhex(key)
            + p.head.tobytes()
            + p.force.tobytes()
            + json.dumps(params, sort_keys=True).encode()
            + start.tobytes()
        ).hexdigest()
        cmd = np.zeros_like(angles) if raw_base else np.asarray(controller.commands)
        if cmd.shape != (p.steps, 4) or not np.isfinite(cmd).all():
            raise FloatingPointError("bad head residual")
        err = np.maximum(sim.lo[ids] - angles, angles - sim.hi[ids])
        row.update(
            pair=pair,
            seed=int(p.seed),
            draw=params,
            level=p.level,
            added_max_deg=np.round(np.rad2deg(abs(cmd).max(0)), 5).tolist(),
            assisted_frames=int((abs(cmd).max(1) > 1.0e-5).sum()),
            head_peak_N=round(float(loads.max()), 5),
            head_contact_s=float((loads >= 1.0).sum() * DT),
            head_overrun_deg=round(float(np.rad2deg(max(0.0, err.max()))), 5),
            effort=round(
                float(np.square(cmd).sum(1).mean() + 4 * np.square(np.diff(cmd, axis=0)).sum(1).mean()),
                6,
            ),
            strict=bool(
                row["passed"]
                and not row["command_clip_fraction"]
                and not row["max_measured_limit_overrun_rad"]
            ),
        )
        row["return"] = round(float(reward(p.task, row)), 7)
        if observe is not None:
            observe.finish(row, tr)
        return row


def mirrored_update(w, noise, returns, radius, rate):
    """Symmetric finite-difference policy search with common random numbers."""
    if noise.shape != (len(returns), *SHAPE) or returns.shape[1] != 2 or not np.isfinite(returns).all():
        raise ValueError("bad search batch")
    advantage = returns[:, 0] - returns[:, 1]
    # Diminishing influence of a single low-probability failure.
    signal = np.sign(advantage) * np.sqrt(np.minimum(4.0, np.abs(advantage)))
    direction = (noise * signal[:, None, None]).mean(0)
    direction /= max(float(np.sqrt(np.mean(direction**2))), 0.045)
    return np.clip(w + rate * direction, -1.8, 1.8)


def load_checkpoint(folder):
    obj = json.loads((folder / "state.json").read_text("utf8"))
    w = {t: read_weights(folder / obj["snapshot"][t], t) for t in TASKS}
    return obj, w


def train(a):
    from common import save

    check_stop()
    if a.out.exists():
        raise FileExistsError(a.out)
    pace = Budget(a.share)
    session = Session(pace, True)
    check_stop()
    if a.resume:
        prev, w = load_checkpoint(a.resume)
        if prev["hashes"] != session.hashes or prev["code"] != code_chain() or prev["seed"] != a.seed:
            raise ValueError("incompatible resume")
        start = prev["next"]
    else:
        start = 0
        w = {t: np.zeros(SHAPE) for t in TASKS}
    a.out.mkdir(parents=True)
    state = {
        "status": "running",
        "backend": "native-search",
        "worlds": 1,
        "hashes": session.hashes,
        "code": code_chain(),
        "seed": a.seed,
        "next": start,
        "from_checkpoint": a.resume.name if a.resume else None,
        "snapshot": {},
        "directions": a.directions,
        "history": [],
    }
    for t in TASKS:
        state["snapshot"][t] = f"{t}_{start:04}.json"
        save(a.out / state["snapshot"][t], parameters(t, w[t]))
    save(a.out / "state.json", state)
    print("TRAIN", a.out, "one R23C, alternating rise and balance", pace.stats(), flush=True)
    for gen in range(start, start + a.rounds):
        for j, task in enumerate(TASKS):
            rng = np.random.default_rng([a.seed, gen, 145, j])
            directions = rng.normal(size=(a.directions, *SHAPE))
            directions /= np.sqrt((directions**2).mean((1, 2), keepdims=True))
            radius = (0.54 if task == "rise" else 0.28) / np.sqrt(1 + gen / 8)
            rate = (0.21 if task == "rise" else 0.105) / np.sqrt(1 + gen / 5)
            if task == "rise":
                directions[:, 2:] *= 0.28
            rows = []
            for n, d in enumerate(directions):
                block = gen * 64 + (n + gen % 8) % 32 + 8 * (a.seed % 8192)
                case = scenario(task, block, focus=True)
                pair = [session.roll(case, w[task] + s * radius * d) for s in (1, -1)]
                if pair[0]["pair"] != pair[1]["pair"]:
                    raise ValueError("unmatched training states")
                rows.append(pair)
                print(
                    "draw",
                    gen,
                    task,
                    n,
                    "seed",
                    int(case[0].seed),
                    "returns",
                    [r["return"] for r in pair],
                    "passes",
                    [int(r["passed"]) for r in pair],
                    "frames",
                    [r["assisted_frames"] for r in pair],
                    flush=True,
                )
            returns = np.array([[r["return"] for r in pair] for pair in rows])
            w[task] = mirrored_update(w[task], directions, returns, radius, rate)
            filename = f"{task}_{gen + 1:04}.json"
            save(a.out / filename, parameters(task, w[task]))
            save(a.out / f"draws_{task}_{gen + 1:04}.json", rows)
            state["history"].append(
                {
                    "generation": gen + 1,
                    "task": task,
                    "radius": float(radius),
                    "rate": float(rate),
                    "mean_reward": float(returns.mean()),
                    "non_ties": int((np.ptp(returns, axis=1) > 0).sum()),
                    "updated": float(np.linalg.norm(w[task])),
                    "checkpoint": filename,
                }
            )
            print("UPDATED", task, gen + 1, state["history"][-1], pace.stats(), flush=True)
        state["next"] = gen + 1
        state["snapshot"] = {t: f"{t}_{gen + 1:04}.json" for t in TASKS}
        state["runtime"] = pace.stats()
        save(a.out / "state.json", state)
    state["status"] = "complete"
    save(a.out / "state.json", state)
    print("COMPLETE", state["next"], pace.stats(), flush=True)


def main():
    restrict()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=2, choices=range(1, 51))
    p.add_argument("--directions", type=int, default=6, choices=range(3, 33))
    p.add_argument("--resume", type=Path)
    p.add_argument("--share", type=float, default=0.27)
    p.add_argument("--seed", type=int, default=7041)
    train(p.parse_args())


if __name__ == "__main__":
    main()
