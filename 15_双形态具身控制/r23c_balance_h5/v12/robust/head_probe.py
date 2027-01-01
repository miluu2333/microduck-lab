"""Paired, single-world R23C head/neck ablations. Does not update a model or contact hardware."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from actor import RecurrentDuck
from common import MODEL, Pace, save, sha
from world import Sim

from .base import V11_SHA, Frozen, check_stop
from .head_control import HeadAssist
from .native import V11, place, trial
from .protocol import ASSIST_HIGH, ASSIST_LOW, BASE_SHA, DT, HEAD, broaden, plan
from .r23c import replay_model
from .scoring import summarize
from .surface_probe import Surface

# Absolute, simulation-only soft targets. Do not change joint ranges in the XML.
LOW = np.array(ASSIST_LOW)
HIGH = np.array(ASSIST_HIGH)


class Reflex:
    """Small causal ablation. No access to future commands, resets, world state, or applied force."""

    def __init__(self, mode):
        self.mode = mode
        self.bias = np.zeros(4)
        self.latched = False
        self.armed = False
        self.ticks = 0
        self.initial_back = None
        self.cycles = 0
        self.elapsed = 0
        self.follow_up = 0
        self.reaching = False
        self.commands = []
        if mode in ("select", "phase", "imu"):
            # Work in absolute radians with a zero offset; equivalent to
            # relative actions plus the home offset in Driver.
            self.unit_control = HeadAssist(np.zeros((1, 4)), "balance" if mode == "imu" else "rise")

    def __call__(self, q, gravity, gyro):
        gx, gy, gz = gravity
        wx, wy, _wz = gyro
        target = np.zeros(4)
        if self.mode == "wide":
            return q
        if self.initial_back is None:
            self.initial_back = bool(gx < -0.9 and abs(gy) < 0.25)
        if self.mode in ("counter", "imu"):
            # Coordinate sign: positive pitch joint at the lower neck retracts the head.
            # Counter pitch/roll when trunk tips. Never replace the requested head motion.
            target[0] = np.clip(1.55 * gx + 0.075 * wy, -0.21, 0.115)
            target[1] = -0.40 * target[0]
            target[3] = np.clip(0.33 * gy - 0.025 * wx, -0.023, 0.023)
        elif self.mode == "tuck":
            # Back-down, then release smoothly on the way up.
            strength = np.clip((-gx - 0.21) / 0.61, 0.0, 1.0)
            target[:2] = [-0.42 * strength, 0.18 * strength]
        elif self.mode == "swing":
            # Delay forward reach until the upper body has rocked backwards.
            self.latched = self.latched or (gx < -0.58 and (gz > 0.19 or wy > 1.55))
            if gx > -0.24:
                self.latched = False
            if self.latched:
                strength = np.clip((-gx - 0.22) / 0.51, 0.0, 1.0)
                target[:2] = [-0.46 * strength, 0.24 * strength]
        elif self.mode in ("reach", "launch", "select", "phase"):
            # Ready -> backward rock -> forward swing. Detect the change from
            # the teacher pitch target locally; do not use a future phase.
            self.elapsed += 1
            self.follow_up = max(0, self.follow_up - 1)
            if gx > -0.2:
                self.follow_up = 0
                self.armed = False
                self.ticks = 0
            if gx < -0.76 and gz > 0.05 and q[1] < -0.04:
                self.armed = True
            if self.armed and gx < -0.70 and q[1] > 0.11:
                self.cycles += 1
                # Straight back starts may use the first swing. Preserve
                # the initial leg maneuver on other starts until a retry.
                if self.mode == "phase":
                    # A forward-moving trunk needs less help. Permit a short,
                    # coordinated tuck when the base is still rocking backward,
                    # plus the matching follow-through on the next release.
                    # A slower, aligned supine start may reach further.
                    aligned = abs(gy) < 0.35
                    rocking = wy < -0.5 and aligned
                    self.reaching = bool(
                        self.cycles == 1
                        and self.initial_back
                        and self.elapsed * DT >= 0.8
                        and aligned
                        and 0.0 < wy < 2.5
                    )
                    if rocking or (self.follow_up and aligned) or self.reaching:
                        self.ticks = 22
                    self.follow_up = round(1.2 / DT) if rocking else 0
                elif self.mode != "select" or self.initial_back or self.cycles >= 2:
                    self.ticks = 22
                self.armed = False
            if self.ticks:
                self.ticks -= 1
                strength = np.clip((-gx - 0.19) / 0.43, 0, 1)
                if self.mode in ("reach", "select") or self.reaching:
                    target[:2] = [-0.46 * strength, 0.075 * strength]
                else:
                    target[:2] = [-0.28 * strength, 0.16 * strength]
        elif self.mode == "expand":
            strength = np.clip((gz + 0.96) * 2.2, 0, 1)
            target[:2] = (
                np.clip((q[:2] - [0.32, 0.27]) * [1.5, 0.45], [-0.32, -0.16], [0.045, 0.18]) * strength
            )
        else:
            raise ValueError(self.mode)
        if self.mode in ("select", "phase", "imu"):
            control = self.unit_control
            nominal = q.copy()
            if self.mode == "imu":
                # Requests proportional to tilt / body rates, through
                # all four extra channels. Taper at rest in HeadAssist.
                target[2] = np.clip(-gyro[2] * 0.08, -0.10, 0.10)
            unit = target / (control.full if self.mode == "imu" else control.rise)
            assert np.max(np.abs(unit)) <= 1.0
            v = control.apply(nominal[None, :], unit[None, :], np.r_[gyro, gravity][None, :])
            self.commands.append(control.bias[0].copy())
            return v[0]
        slew = DT * np.array([2.45, 2.8, 1.0, 0.8])
        self.bias += np.clip(target - self.bias, -slew, slew)
        limited = np.clip(q + self.bias, LOW, HIGH)
        # Never narrow the teacher's existing movement during unchanged intervals.
        return np.where(abs(self.bias) > 1.0e-7, limited, q)


def head_observer(sim):
    heads = [sim.m.body(name).id for name in ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft")]
    mass = sim.m.body_mass[heads]

    def observe(sim, goal):
        d = sim.d
        head_com = np.average(d.xipos[heads], axis=0, weights=mass)
        rel = d.xmat[sim.base].reshape(3, 3).T @ (head_com - d.xpos[sim.base])
        force = np.zeros(6)
        load = 0.0
        for j, c in enumerate(d.contact):
            if 0 in c.geom and sim.m.geom_bodyid[max(c.geom)] in heads:
                mj.mj_contactForce(sim.m, d, j, force)
                load += abs(force[0])
        return np.r_[goal[list(HEAD)], (d.qpos[7:])[list(HEAD)], rel, load]

    return observe


def one(sim, p, i, net, mode, pace, drag, config, slope):
    sim.vary(**config)
    surface = None
    if p.task == "rise":
        surface = Surface(sim, "angular" if drag else "soft")
        surface.coeff *= drag
    normal = place(sim, p, i, np.random.default_rng([p.seed, i, 14578, 17]), slope)
    q0 = sha256(sim.d.qpos.tobytes() + sim.d.qvel.tobytes() + sim.d.ctrl.tobytes()).hexdigest()
    trace = {}
    angles = []
    sample = head_observer(sim)

    def read(sim, k, foot, raw, goal, head):
        angles.append(sample(sim, goal))

    ref = None if mode in ("base", "wide") else Reflex(mode)
    if mode == "wide":
        p = replace(p, head=broaden(p.head))
    initial, row = trial(
        sim,
        p,
        i,
        net,
        p.task != "rise",
        normal,
        pace,
        head_mode="roll",
        surface=surface,
        diagnostic=trace,
        recorder=read,
        head_reflex=ref,
    )
    x = np.array(angles)
    q = x[:, 4:8]
    e = np.maximum(sim.lo[list(HEAD)] - q, q - sim.hi[list(HEAD)])
    if mode in ("select", "phase", "imu"):
        commands = np.stack(ref.commands)
        assert commands.shape == (p.steps, 4)
        row["added_max_deg"] = np.round(np.rad2deg(abs(commands).max(0)), 4).tolist()
        row["assisted_frames"] = int((abs(commands).max(1) > 0.00001).sum())
    row["start"] = q0
    row["snapshot"] = initial
    row["command_sha"] = sha256(p.head[:, i].tobytes()).hexdigest()
    row["force_sha"] = sha256(p.force[:, i].tobytes()).hexdigest()
    row["q_deg"] = np.round(np.rad2deg([q.min(0), q.max(0)]), 3).tolist()
    row["span_deg"] = np.round(np.rad2deg(np.ptp(q, axis=0)), 3).tolist()
    row["goal_span_deg"] = np.round(np.rad2deg(np.ptp(x[:, :4], axis=0)), 3).tolist()
    row["head_com_span_mm"] = np.round(np.ptp(x[:, 8:11], axis=0) * 1000, 3).tolist()
    row["head_peak_N"] = round(float(x[:, -1].max()), 4)
    row["head_contact_s"] = round(float(np.count_nonzero(x[:, -1] >= 1.0) * DT), 3)
    row["head_overrun_deg"] = round(float(np.rad2deg(max(0.0, e.max()))), 4)
    row["strict"] = bool(
        row["passed"]
        and row["command_clip_fraction"] == 0
        and row["max_measured_limit_overrun_rad"] == 0
    )
    return row


def conditions(p, i):
    rng = np.random.default_rng([p.seed, i, 14578])
    if p.task == "rise":
        return {}, 0.0
    config = {
        "pack_g": rng.uniform(40, 70),
        "head": rng.uniform(0.93, 1.07),
        "mu": rng.uniform(0.52, 1.25),
        "volt": rng.uniform(6.9, 7.5),
        "kp": rng.uniform(4.6, 5.3),
        "delay": int(rng.integers(0, 4)),
    }
    return config, rng.uniform(1.0, 5.0) if i % 2 else 0.0


def stats(ep):
    return {
        **summarize(ep),
        "strict": sum(x["strict"] for x in ep),
        "head_overruns": sum(x["head_overrun_deg"] > 0 for x in ep),
        "median_span_deg": np.round(np.median([x["span_deg"] for x in ep], axis=0), 2).tolist(),
        "head_peak_N": max(x["head_peak_N"] for x in ep),
    }


def run(task, block, n, level, modes, drag, path, source=None):
    if path.exists():
        raise FileExistsError(path)
    p = plan(task, "dev", block, level, n)
    assert sha(V11) == V11_SHA
    baseline = None
    if source is not None:
        from .verify import read

        verify_report(source)
        parent = read(source)
        if (parent["task"], parent["block"], parent["n"], parent["level"], parent["angular_drag"]) != (
            task,
            block,
            n,
            level,
            0.07 * drag,
        ):
            raise ValueError("different probe baseline")
        baseline = parent["episodes"]["base"]
    sim = Sim(fast=False, source="scene", compiled=replay_model())
    net = RecurrentDuck(V11) if task == "rise" else Frozen("mud")
    pace = Pace(0.23)
    report = {
        "status": "running",
        "task": task,
        "block": block,
        "level": level,
        "seed": int(p.seed),
        "n": n,
        "worlds": 1,
        "scene": sha(MODEL / "scene.xml"),
        "agent": V11_SHA if task == "rise" else BASE_SHA,
        "angular_drag": 0.07 * drag if task == "rise" else 0.0,
        "modes": modes,
        "episodes": {k: [] for k in modes},
        "summary": {},
    }
    for i in range(n):
        check_stop()
        config, slope = conditions(p, i)
        paired = None
        for mode in modes:
            if mode == "base" and baseline is not None:
                r = baseline[i]
            else:
                r = one(sim, p, i, net, mode, pace, drag, config, slope)
                if (
                    mode in ("select", "phase", "imu")
                    and r["assisted_frames"] == 0
                    and baseline is not None
                ):
                    assert all(r[k] == v for k, v in baseline[i].items()), "unchanged run diverged"
            k = (r["snapshot"], r["start"], r["force_sha"])
            if paired is not None and paired != k:
                raise RuntimeError("paired conditions differ")
            paired = k
            ep = report["episodes"][mode]
            ep.append(r)
            report["summary"][mode] = stats(ep)
        print(i + 1, task, {mode: report["summary"][mode]["passed"] for mode in modes}, flush=True)
        save(path, report)
    report["status"] = "complete"
    save(path, report)


def verify_report(path):
    """Check identity, pairs, target sequences, outcome rules and aggregation."""
    from .protocol import POSES
    from .verify import DIR, read, require

    report = read(path)
    t = report["task"]
    n = report["n"]
    p = plan(t, "dev", report["block"], report["level"], n)
    require(report["seed"] == p.seed and report["worlds"] == 1, "bad head probe plan")
    require(report["scene"] == sha(MODEL / "scene.xml"), "changed scene")
    require(report["agent"] == (V11_SHA if t == "rise" else BASE_SHA), "head actor")
    arms = report["episodes"]
    require(list(arms) == list(report["summary"]) == report["modes"] and "base" in arms, "bad arms")
    require(0 <= report["angular_drag"] <= 0.07 and (t == "rise" or not report["angular_drag"]), "drag")
    external = broaden(p.head)
    unit_control = HeadAssist(np.zeros((1, 4)), t)
    for mode, ep in arms.items():
        require(len(ep) == n and report["summary"][mode] == stats(ep), "wrong probe count or summary")
        for i, r in enumerate(ep):
            b = arms["base"][i]
            require(
                r["case"] == p.block * n + i
                and all(r[k] == b[k] for k in ("start", "snapshot", "force_sha", "initial_tilt_deg")),
                "pair drift",
            )
            target = external if mode == "wide" else p.head
            require(
                r["command_sha"] == sha256(target[:, i].tobytes()).hexdigest()
                and r["force_sha"] == sha256(p.force[:, i].tobytes()).hexdigest(),
                "changed commands or forces",
            )
            if mode in ("select", "phase", "imu"):
                require(
                    (t, mode) in (("rise", "phase"), ("rise", "select"), ("balance", "imu")),
                    "incorrect head task",
                )
                cap = unit_control.rise if t == "rise" else unit_control.full
                maximum = np.array(r["added_max_deg"])
                require(
                    maximum.shape == (4,)
                    and np.all(maximum >= 0.0)
                    and np.all(maximum <= np.degrees(cap) + 0.0001)
                    and 0 <= r["assisted_frames"] <= p.steps,
                    "head residual budget",
                )
                if not r["assisted_frames"]:
                    require(
                        max(maximum) <= 0.00065 and all(r[k] == v for k, v in b.items()),
                        "neutral assistance changed reference",
                    )
            a, z = np.array(r["q_deg"])
            np.testing.assert_allclose(z - a, r["span_deg"], atol=0.0011)
            require(0 <= r["head_contact_s"] <= p.steps * DT and r["head_peak_N"] >= 0, "force data")
            require(
                r["head_overrun_deg"] <= np.degrees(r["max_measured_limit_overrun_rad"]) + 0.00035,
                "head range",
            )
            require(
                r["strict"]
                == (
                    r["passed"]
                    and r["command_clip_fraction"] == 0
                    and r["max_measured_limit_overrun_rad"] == 0
                ),
                "strict flag",
            )
            if t == "rise":
                require(r["pose"] == POSES[p.pose[i]] and r["initial_tilt_deg"] >= 49.9, "bad rise")
                if r["passed"]:
                    require(
                        r["hold_start_s"] is not None and r["final_hold"] and not r["lost_after_hold"],
                        "false stand",
                    )
            else:
                require(
                    len(r["pushes"]) == 2
                    and r["head_target_span_rad"]
                    == np.round(np.ptp(target[round(1.15 / DT) :, i], axis=0), 5).tolist(),
                    "moving head",
                )
                if r["passed"]:
                    require(
                        r["head_verified"]
                        and r["final_hold"]
                        and not r["body_ground"]
                        and not r["fell"]
                        and r["max_drift_m"] <= 0.12
                        and all(x["passed"] for x in r["pushes"]),
                        "false recovery",
                    )
    # Anchor baseline controls against independent archived runs on their exact starts.
    if t == "balance" and n == 16 and p.block == 3 and p.level == 3:
        old = read(DIR / "r23c_plane_stress16_roll" / "metrics.json")["episodes"]["mud_roll_balance"]
        for a, b in zip(old, arms["base"], strict=True):
            require(
                a["initial_sha256"] == b["snapshot"] and all(a[k] == b[k] for k in a.keys() & b.keys()),
                "balance reference changed",
            )
    if t == "rise" and n == 14 and p.block == 4 and p.level == 2:
        old = read(DIR / "surface_probe.json")["episodes"]["soft"]
        for a, b in zip(old, arms["base"], strict=True):
            require(a["start"] == b["start"], "rise reference changed")
            if not report["angular_drag"]:
                require(all(a[k] == b[k] for k in a.keys() & b.keys()), "rise baseline differs")
    print("PASS paired head", path.name, {k: x["passed"] for k, x in report["summary"].items()})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=["rise", "balance"])
    cli.add_argument("--block", type=int)
    cli.add_argument("--n", type=int, choices=range(1, 17), default=7)
    cli.add_argument("--drag", type=float, default=0.0)
    cli.add_argument("--modes", nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, help="optional matching checked dev baseline")
    args = cli.parse_args()
    rise = args.task == "rise"
    modes = args.modes or (["base", "tuck", "swing", "expand"] if rise else ["base", "wide", "counter"])
    allowed = (
        {"base", "swing", "tuck", "expand", "launch", "reach", "select", "phase"}
        if rise
        else {"base", "wide", "counter", "imu"}
    )
    if not modes or modes[0] != "base" or not set(modes) <= allowed or (not rise and args.drag):
        cli.error("invalid control or missing base")
    if not 0 <= args.drag <= 1 or len(set(modes)) != len(modes):
        cli.error("bad drag fraction or repeated mode")
    run(
        args.task,
        args.block if args.block is not None else 4 if rise else 3,
        args.n,
        2 if rise else 3,
        modes,
        args.drag,
        args.out,
        args.baseline,
    )

    verify_report(args.out)
