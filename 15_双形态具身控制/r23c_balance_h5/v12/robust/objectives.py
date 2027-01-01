"""Causal training signals. Do not concatenate ground-truth labels to actor input."""

import torch

from .protocol import DT, HEAD_RMSE_MAX


def dense_terms(task, s, target, slip):
    # Saturate dense progress rewards. A low tilt without leg support is insufficient.
    z, tilt = s["xyz"][:, 2], s["tilt"]
    valid = (z > 0.080) & (tilt < 22) & (s["touch"] < 1.0)
    loaded = s["loaded"].any(-1)
    upright = torch.exp(-(tilt / 11).square())
    near = torch.exp(-(s["capture"] / 0.045).square())
    vx, vy = s["vel"][:, 0], s["vel"][:, 1]
    wz = s["ang"][:, 2]
    tracking = torch.exp(-((vx - target[:, 0]) / 0.13).square() - (vy / 0.11).square())
    heading = torch.exp(-((wz - target[:, 2]) / 0.5).square())
    support = valid & loaded
    if task == "rise":
        progress = (0.5 + 0.5 * torch.cos(torch.deg2rad(tilt))) + (z / 0.11).clamp(0, 1)
        terms = {
            "progress": progress,
            "support": 1.2 * support,
            "upright": upright * support,
            "capture": near * support,
            "speed": tracking * support,
            "yaw": 0.5 * heading * support,
        }
    elif task == "balance":
        terms = {
            "support": 1.0 * support,
            "upright": upright * support,
            "capture": near * support,
            "speed": tracking * support,
            "yaw": 0.5 * heading * support,
            "invalid": -2.0 * (~valid),
            "drift": -torch.log1p(s["xyz"][:, :2].norm(dim=1) / 0.06).clamp(max=3.5),
        }
    elif task == "gait":
        # Optional, bounded velocity progress. It cannot pay during a stop, a fall or a turn.
        straight = (target[:, 0] > 0.05) & (target[:, 2].abs() < 0.04)
        forward = straight * support * (vx / target[:, 0].clamp_min(0.05)).clamp(-1, 1)
        terms = {
            "forward": forward,
            "upright": 0.65 * upright * valid,
            "capture": 0.65 * near * support,
            "speed": 2.0 * tracking * valid,
            "yaw": 1.5 * heading * valid,
            "invalid": -2.0 * (~valid),
        }
    else:
        raise ValueError(task)
    terms["slip"] = -0.25 * slip.clamp(0.0, 0.5) / 0.5
    return {k: DT * x for k, x in terms.items()}


def limit_terms(clamp_rad, violation):
    return {"clip": -DT * 0.12 * clamp_rad, "overrun": -DT * 4.0 * violation}


def head_terms(task, s, angles=None, limits=None, error=None, scale=None):
    """Optional terms shared with the lab. Neither pays for amplitude alone."""
    if task == "rise":
        lo, hi = limits.unbind(-1)
        reserve = torch.minimum(angles - lo, hi - angles) / (hi - lo)
        return {"head_margin": -DT * (1 - reserve.amin(-1) / 0.03).clamp(0, 1)}
    if task == "balance":
        # Compensate freely during loss of balance. When stable, the original
        # command (not the agent's own adjusted target) remains the reference.
        steady = (
            (s["tilt"] <= 10)
            & (s["xyz"][..., 2] >= 0.08)
            & s["loaded"].any(-1)
            & (s["touch"] < 1)
            & (s["vel"].norm(dim=-1) <= 0.11)
            & (s["ang"].norm(dim=-1) <= 1.4)
        )
        # Keep smaller-travel axes visible. Use the same radian scales as
        # the independent RMSE tests, with no reward for extra motion.
        if error.shape != (*steady.shape, 4):
            raise ValueError("head feedback needs four axis errors per frame")
        if scale is None:
            scale = error.new_tensor(HEAD_RMSE_MAX)
        accuracy = torch.exp(-(error / scale).square()).mean(-1)
        return {"head_follow": DT * 0.4 * steady * accuracy}
    return {}


def weighted(parts, weights=None):
    if weights is None:
        return sum(v for k, v in parts.items() if k not in ("forward", "head_margin", "head_follow"))
    # Avoid many extra GPU kernels at the default weights.
    return sum(v if weights[k] == 1 else weights[k] * v for k, v in parts.items())


def residual_penalty(du, prev_du):
    # Extra head channels must not dilute the original 10-axis leg cost.
    def regularize(a, previous):
        return 0.06 * a.square().mean(1) + 0.16 * (a - previous).square().mean(1)

    result = regularize(du[:, :10], prev_du[:, :10])
    if du.shape[1] == 14:
        result = result + regularize(du[:, 10:], prev_du[:, 10:])
    return result


def feedback(task, s, target, du, prev_du, cost, slip, weights=None):
    # Residual regularisation and environment costs are not observed by native replays.
    reg = residual_penalty(du, prev_du)
    return weighted(dense_terms(task, s, target, slip), weights) - DT * reg + cost.clamp(-0.20, 0.0)


class MotionEvents:
    """Pay for first recovery, real changes of support and a controlled stop."""

    def __init__(self, n, device):
        self.hold = torch.zeros(n, device=device, dtype=torch.long)
        self.recovered = torch.zeros(n, device=device, dtype=torch.bool)
        self.since_push = torch.full_like(self.hold, -1)
        self.has_stood = torch.zeros_like(self.recovered)
        self.support = torch.zeros_like(self.hold)
        self.single = torch.zeros_like(self.hold)
        self.last_leg = torch.zeros_like(self.hold)
        self.yaw_cmd = torch.zeros(n, device=device)
        self.last_switch = torch.full_like(self.hold, -50)

    def step(self, task, tick, s, target, yaw0, force, weights=None):
        return weighted(self.terms(task, tick, s, target, yaw0, force), weights)

    def terms(self, task, tick, s, target, yaw0, force):
        # All events are batched. Compare only past and present frames, no lookahead.
        loaded = s["loaded"]
        good = (s["tilt"] <= 10.0) & (s["xyz"][:, 2] >= 0.080) & loaded.any(1) & (s["touch"] < 1.0)
        steady = good & (s["vel"].norm(dim=1) <= 0.11) & (s["ang"].norm(dim=1) <= 1.4)
        if task == "rise":
            self.hold = torch.where(steady, self.hold + 1, 0)
            first = (self.hold == round(1.0 / DT)) & ~self.has_stood
            self.has_stood |= first
            relapse = self.has_stood & (
                (s["tilt"] >= 30.0) | (s["touch"] >= 1.0) | (s["xyz"][:, 2] < 0.066)
            )
            # A second collapse and a second rise cannot earn the bonus twice.
            return {"first": 0.22 * first, "steady": DT * 0.45 * steady, "relapse": -DT * 1.35 * relapse}
        if task == "balance":
            pushing = force[:, :2].abs().sum(1) > 0
            self.since_push = torch.where(
                pushing, 0, torch.where(self.since_push >= 0, self.since_push + 1, -1)
            )
            self.recovered &= ~pushing
            self.hold = torch.where(steady & ~pushing, self.hold + 1, 0)
            window = round(0.40 / DT)
            onset = (self.since_push - window + 1) * DT
            first = (self.hold == window) & (self.since_push >= window) & ~self.recovered
            self.recovered |= first
            # Faster return within the same 1.25 s evaluation window earns more.
            return {
                "recover": 0.20 * first * (1.0 - onset / 1.25).clamp(0.0, 1.0),
                "steady": DT * 0.30 * steady,
            }
        if task != "gait":
            raise ValueError(task)
        # Require >=60 ms of exclusive support. Enforce a refractory period to
        # discourage earning repeated switches by shaking the soles.
        state = loaded[:, 0].long() - loaded[:, 1].long()
        self.single = torch.where(state == self.support, self.single + 1, 1)
        self.support = state
        straight = (target[:, 0] > 0.05) & (target[:, 2].abs() < 0.04)
        accepted = (self.single == 3) & (state != 0) & straight
        switch = accepted & (state == -self.last_leg) & (tick - self.last_switch >= 7)
        self.last_leg = torch.where(accepted, state, self.last_leg)
        self.last_switch = torch.where(switch, tick, self.last_switch)
        self.yaw_cmd += target[:, 2] * DT
        err = s["yaw"] - yaw0 - self.yaw_cmd
        straightness = torch.exp(-2.0 * (1.0 - err.cos()) / 0.26**2)
        stop = target.abs().amax(1) < 1.0e-5
        return {
            "switch": 0.035 * (switch & good & (s["vel"][:, 0] > 0.04)),
            "direction": DT * 0.35 * straightness * good,
            "brake": DT * 0.65 * stop * steady,
        }
