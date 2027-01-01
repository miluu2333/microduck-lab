"""Reuse the identical causal prefix when learning how hard to bow during a retry.

Only a snapshot of the live one-world BAM simulation is kept. We run the original
trial function serially after restoring the same prefix. Every draw must reproduce
the uninterrupted parent *bit for bit* before it can contribute a policy update.
Only the short segment is used for the extra gradient, never as a 10 s success.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

import numpy as np

from .active_policy import digest
from .base import check_stop
from .hip_head import PHASES
from .protocol import DT, HEAD
from .rescue_policy import RescueHead

MIN_STEPS = 64
STEPS = 105


def arm(head, raw, imu, velocity, memory):
    """Last instant before a weight change can alter the first bow."""
    k = len(head.commands)
    if (
        int(memory[0, 0]) != 7
        or memory[0, 4] < head.cfg["min_attempt"]
        or k < head.rule["wait"]
        or imu[0] >= -0.18
    ):
        return False
    h = float((raw[2] - raw[11]) * 0.5)
    tuck = not head.armed and h > 1.21 and raw[6] > 0.10 and imu[0] < -0.60
    return bool(
        (head.state[2] == 1 or tuck)
        and (head.rule["when"] == "lead" or (velocity < -1.5 and h < 1.18))
    )


def copy_head(session, ctrl):
    # The numerical backend in HeadAssist.xp is a module. Preserve it and
    # the single physical world, copying only per-controller mutable state.
    if ctrl.session is not session or ctrl.assist.xp is not np:
        raise ValueError("expected the single-world NumPy controller")
    return deepcopy(ctrl, {id(session): session, id(np): np})


def checkpoint(session, ctrl):
    """Snapshot after the current teacher output, before head action or integration."""
    import mujoco as mj

    s, p = session.sim, session.teachers["rise"]
    if s.fast or s.rate is not None or p.meta["phase_names"] != PHASES:
        raise ValueError(
            "only the original single-world V11R plus BAM path is supported"
        )
    data = mj.MjData(s.m)
    mj.mj_copyData(data, s.m, s.d)
    return dict(
        data=data,
        when=len(ctrl.commands),
        head=copy_head(session, ctrl),
        teacher=deepcopy(
            {k: getattr(p, k) for k in ("phase", "memory", "orders", "last")}
        ),
        targets=deepcopy((s.lastgoal, s.oldergoal)),
        friction=s.m.dof_frictionloss.copy(),
        damping=s.m.dof_damping.copy(),
        bam=deepcopy(
            {
                k: getattr(s.bam, k)
                for k in ("last_ts", "actuator_state", "control", "q_target")
            }
        ),
        duty=s.bam.model.actuator.duty_cycle.copy(),
    )


def restore(session, snap, w):
    import mujoco as mj

    digest(w)
    s, p = session.sim, session.teachers["rise"]
    mj.mj_copyData(s.d, s.m, snap["data"])
    s.m.dof_damping[:] = snap["damping"]
    s.m.dof_frictionloss[:] = snap["friction"]
    s.lastgoal, s.oldergoal = deepcopy(snap["targets"])
    for k, v in snap["teacher"].items():
        setattr(p, k, deepcopy(v))
    for k, v in snap["bam"].items():
        setattr(s.bam, k, deepcopy(v))
    s.bam.model.actuator.duty_cycle = snap["duty"].copy()
    head = copy_head(session, snap["head"])
    head.w = np.array(w, dtype=float, copy=True)
    head.zero = not bool(head.w.any())
    return head


def fingerprint(s, parent, goal, load):
    return np.concatenate(
        (
            s.d.qpos,
            s.d.qvel,
            parent.memory[0],
            goal,
            [load],
            s.d.actuator_force,
            s.d.ctrl,
        )
    )


class Capture:
    def __init__(self, session, weights, rule, cfg):
        self.session = session
        self.actor = session.teachers["rise"]
        self.ctrl = RescueHead(weights, rule, cfg, session)
        self.commands = self.ctrl.commands
        self.snap = None
        self.frames = []

    def begin(self, sim, p, normal):
        self.normal = normal.copy()
        self.steps = p.steps

    def __call__(self, q, gravity, gyro):
        d = self.session.sim.d
        speed = 0.5 * float(np.float32(d.qvel[8]) - np.float32(d.qvel[17]))
        first = self.snap is None and arm(
            self.ctrl,
            self.actor.last,
            gravity.astype(np.float32),
            speed,
            self.actor.memory,
        )
        if first:
            self.snap = checkpoint(self.session, self.ctrl)
        result = self.ctrl(q, gravity, gyro)
        if first and self.ctrl.events[-1:] != [self.snap["when"]]:
            raise ValueError("trigger does not match actor")
        if self.ctrl.bows and self.snap is None:
            raise ValueError("prefix depends on trainable bow weights")
        return result

    def frame(self, sim, k, foot, raw, goal, head, load):
        if self.snap is not None and len(self.frames) < STEPS:
            self.frames.append(fingerprint(sim, self.actor, goal, load))

    def finish(self, row, tr):
        if self.snap is None:
            return
        k = self.snap["when"]
        if len(self.frames) != min(STEPS, self.steps - k):
            raise ValueError("wrong parent segment")
        self.frames = np.stack(self.frames)
        self.trace = {
            name: v[k : k + len(self.frames)].copy() for name, v in tr.items()
        }


def probe(teacher):
    """native.trial resets its supplied adapter. The restored teacher stays intact."""
    from actor import RecurrentDuck

    class Prefix(RecurrentDuck):
        def __init__(self):
            self.home = teacher.home

        def reset(self):
            self.first = True

        def __call__(self, sim):
            if self.first:
                self.first = False
                return teacher.last
            return teacher(sim)

    return Prefix()


def signal(row, tr, added, loads, overrun):
    # Partial training reward only. Evaluate the frozen candidate separately
    # on uninterrupted 500-frame rollouts under the original scoring rules.
    last = slice(-25, None)
    level = np.mean(np.clip((75 - tr["tilt"]) / 65, 0, 1))
    calm = np.mean(np.clip((3.5 - tr["omega"][last]) / 3.5, 0, 1))
    upright = np.mean(np.clip((30 - tr["tilt"][last]) / 20, 0, 1))
    foot = (tr["left"] > 0.25) & (tr["right"] > 0.25) & (tr["nonfoot"] < 1)
    both = np.mean(foot[last])
    effort = np.mean(np.sum(added**2, 1)) + 4 * np.mean(
        np.sum(np.diff(added, axis=0) ** 2, 1)
    )
    held = (
        row["hold_start_s"] is not None
        and row["final_hold"]
        and not row["lost_after_hold"]
    )
    reward = (
        3.5 * held
        + 4 * row["stable_frac"]
        + 1.25 * level
        + upright * (0.65 * calm + 0.8 * both)
        - min(0.8, loads.max() * 0.014)
        - 0.35 * DT * np.sum(loads >= 1)
        - min(2.0, 24.0 * overrun)
        - min(1.0, 10 * row["max_measured_limit_overrun_rad"])
        - 0.5 * row["command_clip_fraction"]
        - 0.24 * effort
    )
    return dict(
        reward=round(float(reward), 7),
        segment_held=bool(held),
        final_deg=row["last_tilt_deg"],
        stable=row["stable_frac"],
        head_N=round(float(loads.max()), 5),
        head_over_deg=round(float(np.rad2deg(overrun)), 5),
        head_action_deg=np.rad2deg(abs(added).max(0)).round(4).tolist(),
    )


class Retry:
    """Lifetime limited to one training draw. Never keep a population of worlds."""

    def __init__(self, session, case, w, rule, cfg):
        from .surface_probe import Surface

        self.session = session
        self.case = case
        p, params = case
        if p.task != "rise" or p.split != "train" or p.steps != 500 or not rule["bow"]:
            raise ValueError("retry data are for training only")
        record = self.record = Capture(session, w, rule, cfg)
        self.parent = record.ctrl.label(
            session.roll(case, w, observe=record, control=record)
        )
        self.eligible = len(record.frames) >= MIN_STEPS
        if not self.eligible:
            return
        k, n = record.snap["when"], len(record.frames)
        self.sub = replace(
            p,
            **{
                name: getattr(p, name)[k : k + n] for name in ("head", "force", "twist")
            },
        )
        s = session.sim
        self.floor = Surface(s, "angular" if params["soft"] else "firm")
        self.floor.coeff[3:] = params["drag"]
        s.m.geom_friction[0, 0] = params["mu"]
        self.floor.contact[:2] = params["mu"]
        self.geometry = {
            s.m.body(name).id
            for name in ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft")
        }
        self.center = self.play(w, verify=True)

    def play(self, w, verify=False):
        import mujoco as mj

        from .native import trial

        if not self.eligible:
            raise ValueError("no useful suffix")
        check_stop()
        session, rec = self.session, self.record
        session.pace.check()
        s, actor = session.sim, session.teachers["rise"]
        ctrl = restore(session, rec.snap, w)
        k = rec.snap["when"]
        n = self.sub.steps
        trace = {}
        loads = np.zeros(n)
        ids = list(HEAD)
        angles = np.zeros((n, 4))
        wrench = np.empty(6)
        frames = []

        def observe(sim, i, foot, raw, goal, head):
            for j, c in enumerate(sim.d.contact):
                a, b = c.geom
                if (a == 0 and sim.m.geom_bodyid[b] in self.geometry) or (
                    b == 0 and sim.m.geom_bodyid[a] in self.geometry
                ):
                    mj.mj_contactForce(sim.m, sim.d, j, wrench)
                    loads[i] += abs(wrench[0])
            angles[i] = sim.d.qpos[7:][ids]
            if verify:
                frames.append(fingerprint(sim, actor, goal, loads[i]))

        _, row = trial(
            s,
            self.sub,
            0,
            probe(actor),
            False,
            rec.normal,
            session.pace,
            head_mode="roll",
            surface=self.floor,
            diagnostic=trace,
            recorder=observe,
            head_reflex=ctrl,
        )
        if self.floor.error > 1e-5 or len(ctrl.commands) != k + n:
            raise ValueError("invalid ground or command count")
        added = np.asarray(ctrl.commands[k:])
        if verify:
            actual = np.stack(frames)
            np.testing.assert_array_equal(actual, rec.frames)
            for key in trace:
                np.testing.assert_array_equal(trace[key], rec.trace[key], err_msg=key)
            self.proof = sha256(actual.tobytes()).hexdigest()
        error = np.maximum(s.lo[ids] - angles, angles - s.hi[ids])
        return signal(row, trace, added, loads, max(0.0, float(error.max())))
