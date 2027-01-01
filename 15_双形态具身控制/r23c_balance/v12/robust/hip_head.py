"""Two head actions tied to the observed hip motion and the frozen V11R phase.

Only the original actor input, its current output and its own phase are used.
The head's ground reaction and the outcome are labels for fitting, not sensors.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .active_policy import ActiveHead, digest
from .protocol import HEAD

PHASES = "idle,balance,ready,side,front_roll,back_set,seated_rise,back_rise"
TIMES = ("lead", "sync", "lag")


def setting(when="sync", bow=0.0, roll=0.0, wait=0):
    if when not in TIMES or type(wait) is not int or not 0 <= wait <= 400:
        raise ValueError("invalid hip timing")
    if any(not -1 <= v <= 1 for v in (bow, roll)):
        raise ValueError("gain outside [-1,1]")
    return dict(when=when, bow=float(bow), roll=float(roll), wait=wait)


def rule_id(rule):
    if rule is not None and rule != setting(**rule):
        raise ValueError("missing parameters")
    tag = json.dumps(rule, sort_keys=True, allow_nan=False)
    return sha256(("r23c.hip.1/" + tag).encode()).hexdigest()


def load_rule(folder, task, w):
    path = Path(folder) / "hips.json"
    if task != "rise" or not path.is_file():
        return None
    cfg = json.loads(path.read_text("utf8"))
    if cfg["weights"] != digest(w) or cfg["sha"] != rule_id(cfg["rule"]):
        raise ValueError("wrong hip settings for these weights")
    if (Path(folder) / "timing.json").exists():
        raise ValueError("choose hip coordination or count-based timing")
    return cfg["rule"]


def clip(x):
    return min(1.0, max(0.0, x))


class HipHead(ActiveHead):
    """Release on the final tuck, measured extension, or four samples later."""

    def __init__(self, w, rule, session=None):
        super().__init__("rise", w)
        self.rule = setting(**rule)
        self.session = session
        if session is not None and session.teachers["rise"].meta["phase_names"] != PHASES:
            raise ValueError("unknown V11R phase order")
        self.events = []
        self.tucks = []
        self.extensions = []
        self.armed = 0
        self.roll_steps = []
        self.gravity_x = []
        self.modes = []
        self.hips = []

    def __call__(self, q, gravity, gyro):
        # Same sensors and precision as RecurrentDuck.step. The two hips have
        # opposite hinge signs. No root translation or contacts are used.
        actor = self.session.teachers["rise"]
        obs = np.concatenate(
            (gyro, gravity, self.session.sim.d.qpos[7:] - actor.home, self.session.sim.d.qvel[6:])
        ).astype(np.float32)
        if not np.array_equal(actor.last[list(HEAD)], q):
            raise ValueError("head reference does not belong to this frame")
        return self.sample(obs, actor.last, int(actor.memory[0, 0]))

    def sample(self, obs, raw, mode):
        k = len(self.commands)
        r = self.rule
        wx, wy, wz, gx, gy, gz = np.asarray(obs[:6], float)
        h = float((raw[2] - raw[11]) * 0.5)
        speed = float((obs[22] - obs[31]) * 0.5)
        q = raw[list(HEAD)]
        self.gravity_x.append(gx)
        self.modes.append(mode)
        self.hips.append((h, speed))
        s = self.state
        s[:2] += 0.13 * (np.array([gx, gy]) - s[:2])

        # The smaller preliminary reversal is not the push-off. Require the
        # final tuck and a positive head pitch from the original parent.
        back = mode == 7 and gx < -0.18
        if not back:
            self.armed = 0
            s[2], s[3] = 0, -1
        if back and self.armed == 0 and h > 1.21 and q[1] > 0.10 and gx < -0.60:
            self.tucks.append(k)
            self.armed = 1
            s[2] = 1
        extension = speed < -1.5 and h < 1.18
        if self.armed == 1 and extension:
            self.armed = 2
            self.extensions.append(k)
        if s[2] == 1 and (r["when"] == "lead" or extension):
            self.events.append(k)
            s[2:6] = 2, 0, wy, gz
        u = np.zeros((1, 4))
        if s[3] >= 0:
            age = s[3] - (4 if r["when"] == "lag" else 0)
            if 0 <= age < 14 and self.events[-1] >= r["wait"] and r["bow"]:
                fade = clip((14 - age) / 7) * clip((-gx - 0.18) / 0.48) * clip((0.63 - abs(gy)) / 0.27)
                f = [
                    1.0,
                    clip(age / 11),
                    np.tanh(s[4] / 1.45),
                    np.tanh((s[5] - 0.28) * 6),
                    np.tanh(wy / 3),
                ]
                side = [gy * 4, wx / 2, wz / 2, s[1] * 4, gy * age / 4]
                # neck_pitch is -Y, head_pitch is +Y. Positive gain brings
                # the head forward and down. The learned matrix shapes both.
                a = np.tanh(self.w[:2] @ np.clip(f, -2.0, 2.0))
                b = np.tanh(self.w[2:] @ np.clip(side, -2.0, 2.0))
                u[0] = (
                    r["bow"]
                    * fade
                    * np.array([-0.55 + 0.45 * a[0], 0.5 + 0.5 * a[1], 0.35 * b[0], 0.35 * b[1]])
                )
            s[3] += 1

        # Sweep only in the parent side/front transfer. Fade out before the
        # back launch so the two behaviours can be assessed independently.
        if mode in (3, 4):
            strength = clip((gx + 0.78) / 0.44) * clip((max(abs(gy), gz) - 0.30) / 0.45)
            if strength:
                self.roll_steps.append(k)
                sign = 1 if gy >= 0 else -1
                u[0] = r["roll"] * strength * np.array([0.62, -0.70, 0.94 * sign, -0.75 * sign])
        if not u.any() and not self.assist.bias.any():
            self.commands.append(np.zeros(4))
            return q
        result = self.assist.apply(q[None], u, np.asarray(obs, float)[None, :6])[0]
        self.commands.append(self.assist.bias[0].copy())
        return result

    def label(self, row):
        """Diagnostic only. Five consecutive back-facing IMU samples (100 ms)."""
        gx = np.array(self.gravity_x)
        is_back = gx < -0.86
        reached = np.flatnonzero(np.convolve(is_back.astype(int), np.ones(5), "valid") == 5)
        active = np.flatnonzero(np.max(np.abs(self.commands), axis=1) > 1e-5)
        row.update(
            events=self.events,
            tucks=self.tucks,
            extensions=self.extensions,
            event_hip=[[round(v, 5) for v in self.hips[k]] for k in self.events],
            first_roll=self.roll_steps[0] if self.roll_steps else None,
            first_back=int(reached[0]) if len(reached) else None,
            first_added=int(active[0]) if len(active) else None,
            back_rise_frames=self.modes.count(7),
        )
        return row
