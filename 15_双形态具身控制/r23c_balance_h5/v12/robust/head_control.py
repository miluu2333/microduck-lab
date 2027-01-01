"""The same head actuator interface for the GPU learner and native single-world diagnostics."""

import numpy as np

from .protocol import ASSIST_HIGH, ASSIST_LOW, ASSIST_RATE, DT


class HeadAssist:
    """Rate-limited residuals. No push, contact or privileged CoM input.

    The nominal V11R reference on the way up and the user's gaze during
    balancing are preserved at zero input. A moving teacher can itself exceed
    the soft band. Limit only additions away from that band in such frames.
    """

    def __init__(self, home, task):
        self.task = task
        if isinstance(home, np.ndarray):
            self.xp = np
            self.norm = lambda a: np.linalg.norm(a, axis=-1, keepdims=True)

            def new(x):
                return np.asarray(x, dtype=home.dtype)
        else:
            import torch

            self.xp = torch
            self.norm = lambda a: a.norm(dim=-1, keepdim=True)
            new = home.new_tensor
        self.bias = self.xp.zeros_like(home)
        self.lo = new(ASSIST_LOW) - home
        self.hi = new(ASSIST_HIGH) - home
        self.slew = new(ASSIST_RATE) * DT
        self.rise = new([0.54, 0.46, 0.19, 0.062])
        self.full = new([0.36, 0.31, 0.12, 0.044])
        self.trim = new([0.048, 0.042, 0.028, 0.012])

    def apply(self, nominal, unit, actor):
        xp = self.xp
        if self.task == "gait":
            return nominal
        if self.task == "rise":
            amplitude = self.rise
        else:
            # Increase authority when the IMU sees a disturbance. At rest,
            # keep the original command dominant, even during large head turns.
            tilt = self.norm(actor[:, 3:5])
            gyro = self.norm(actor[:, :2])
            u = xp.clip(xp.maximum((tilt - 0.025) / 0.16, (gyro - 0.28) / 2.2), 0, 1)
            amplitude = self.trim + u * (self.full - self.trim)
        requested = unit * amplitude
        self.bias = self.bias + xp.clip(requested - self.bias, -self.slew, self.slew)
        # Anti-windup on the additional offset. Never force an existing
        # reference (including a roll compensation) back to a new home.
        zero = xp.zeros_like(nominal)
        self.bias = xp.clip(
            self.bias, xp.minimum(self.lo - nominal, zero), xp.maximum(self.hi - nominal, zero)
        )
        return nominal + self.bias
