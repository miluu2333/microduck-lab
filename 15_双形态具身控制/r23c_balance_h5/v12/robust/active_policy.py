"""Small trainable 4-axis policy on top of the R23C references. No simulator imports."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .base import V11_SHA
from .head_control import HeadAssist
from .protocol import BASE_SHA, DT

TASKS = ("rise", "balance")
FORMAT = "microduck.active.r23c.1"
SHAPE = (4, 5)
AXES = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")


def digest(weights):
    v = np.ascontiguousarray(weights, dtype="<f8")
    if v.shape != SHAPE or not np.isfinite(v).all():
        raise ValueError("invalid active head parameters")
    return sha256(v.tobytes()).hexdigest()


def model_id():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def parameters(task, weights):
    if task not in TASKS:
        raise ValueError("no active head training for gait")
    return {
        "schema": FORMAT,
        "task": task,
        "dt": DT,
        "drive": "roll",
        "axes": list(AXES),
        "base": V11_SHA if task == "rise" else BASE_SHA,
        "policy_code": model_id(),
        "weights_sha": digest(weights),
        "weights": np.asarray(weights).tolist(),
    }


def read_weights(path, task):
    obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    x = np.array(obj["weights"], dtype=float)
    for k, v in parameters(task, x).items():
        if obj[k] != v:
            raise ValueError(f"active policy mismatch: {k}")
    return x


class ActiveHead:
    """Causal features from the existing head targets and torso IMU only.

    In a rise, follow the reference's rock/release transition. The amount,
    sign and timing of the added motion are learned. In balance, feed back
    instantaneous and filtered roll/pitch errors. No case ID or ground truth.
    """

    def __init__(self, task, weights):
        digest(weights)
        if task not in TASKS:
            raise ValueError(task)
        self.w = np.array(weights, dtype=float, copy=True)
        self.task = task
        self.assist = HeadAssist(np.zeros((1, 4)), task)
        self.state = np.zeros(6)  # filtered tilt x,y, arm, age, release gyro/tilt
        self.state[3] = -1
        self.zero = not bool(self.w.any())
        self.commands = []

    def features(self, q, g, w):
        gx, gy, gz = g
        wx, wy, wz = w
        s = self.state
        s[:2] += 0.13 * (g[:2] - s[:2])
        if self.task == "rise":
            # Eligibility comes from the current base command, not a privileged phase label.
            if gx > -0.18:
                s[2], s[3] = 0, -1
            if gx < -0.68 and gz > 0.02 and q[1] < -0.04:
                s[2], s[3] = 1, -1
            if s[2] and gx < -0.62 and q[1] > 0.105:
                s[2:6] = 0, 0, wy, gz
            age = s[3]
            if age < 0 or age >= 26:
                return None
            s[3] += 1
            # Temporal basis functions permit learned anticipation and follow-through.
            a = min(1.0, max(0.0, (-gx - 0.18) / 0.52)) * min(1.0, (26 - age) / 5)
            a *= min(1.0, max(0.0, (0.62 - abs(gy)) / 0.28))
            if a == 0:
                return None
            f = np.array(
                [
                    1.0,
                    min(1.0, age / 11),
                    np.tanh(s[4] / 1.45),
                    np.tanh((s[5] - 0.28) * 6),
                    np.tanh(wy / 3),
                ]
            )
            side = np.array([gy * 4, wx / 2, wz / 2, s[1] * 4, gy * age / 4])
            return a, f, side
        f = np.array([gx / 0.14, wy / 2.0, s[0] / 0.10, wz * gy * 4.0, (q[0] - 0.25) * gx * 18])
        side = np.array([gy / 0.14, wx / 2.0, s[1] / 0.10, wz / 1.8, (gy - s[1]) / 0.11])
        return 1.0, f, side

    def __call__(self, q, gravity, gyro):
        feat = self.features(q, gravity, gyro)
        if self.zero or (feat is None and not self.assist.bias.any()):
            self.commands.append(np.zeros(4))
            return q
        unit = np.zeros((1, 4))
        if feat is not None:
            a, f, side = feat
            unit[0, :2] = a * np.tanh(self.w[:2] @ np.clip(f, -2.0, 2.0))
            unit[0, 2:] = a * np.tanh(self.w[2:] @ np.clip(side, -2.0, 2.0))
        obs = np.concatenate([gyro, gravity])[None, :]
        goal = self.assist.apply(q[None, :], unit, obs)[0]
        self.commands.append(self.assist.bias[0].copy())
        return goal
