"""Inner-loop reward for the cascade roller architecture (branch A, D4/D8).

Scope
-----
Pure PyTorch + stdlib, CPU-testable: no simulator, no ``mjlab``/``mujoco``
import, no dependency on the old ``rewards.py``.  This module is **not** wired
into ``roller_env.py`` yet; the opt-in integration (``ROLLER_ARCH=cascade``)
is R2-ARCH-03 / lead's integration card.  The old ``rewards.py`` stays the
default (D7/D8) and is not modified or imported here.

What the inner loop learns
--------------------------
The outer loop (``roller_control.py`` + ``roller_course``) owns heading/path
errors and publishes ``obs[48:51] = [drive, 0, clip(wz_cmd, +-0.6)]``.  The
inner policy only learns balance, propulsion/speed tracking, and tracking the
yaw-rate command ``wz_cmd``.  Therefore this reward contains **no**
``heading`` / ``closing`` / ``crossing`` / ``damping`` / ``center`` terms, and
no ``braking`` / ``coast_distance`` terms (those have the old v0=0 flaw and
belong to a separate coast design).  ``error`` / ``prev_error`` / ``offset`` /
``track`` / ``yaw_ref_rate`` may be carried on ``Batch`` for logs and gates but
are never read by ``terms`` / ``reward``.

Term table (weights are signed magnitudes, initial suggestions only; R2/R3
training + ablations must tune them; they are NOT validated performance):

    upright       quality(1 - up, .055)                         +2.0   kept
    lateral       1 - quality(vy, .10)                          -0.6   kept (0 at vy=0)
    reverse       1 - quality(min(vx, 0), .05)                  -1.0   kept
    speed         moving * gating * quality(vx - speed_ref, .08) +1.5  kept
    progress      moving * ratio                                +3.0   changed: no cos(err)
    yaw_rate      yaw_gate * quality(yaw_rate - wz_cmd, .15)    +2.0   NEW (D4 A)
    stand         idle * quality(planar, .025) * upright        +2.0   kept, no free heading
    fall          fallen                                        -20    impulse (-20 per fall)
    effort_delta  (~discontinuity) * cost/(cost + .04)          -0.18  kept

where:
    moving = (speed_ref > .025) & ~brake
    idle   = ~moving & ~brake
    ref    = clamp_min(speed_ref, 0)
    ratio  = clamp(vx / max(ref, .05), -1, 1)          # signed: reverse < 0
    gating = relu(ratio)
    planar = sqrt(vx^2 + vy^2)
    yaw_gate = 1 if |wz_cmd| > .02 else moving * relu(ratio)

``yaw_gate`` (D4 A: positive quality + gate) gives no free credit when a
standstill/braking robot has zero yaw command; a nonzero outer-loop command
(|wz_cmd| > 0.02 rad/s) opens the gate even for turn-in-place.  With zero
command and forward motion (``vx > 0``) the gate is ``relu(ratio)``, so holding
``yaw_rate ~= 0`` during straight travel earns partial credit (intended).
If training shows standstill/turn-only reward farming, D4's fallback is a
negative residual ``-w*(yaw_rate - wz_cmd)^2`` or an extra ``vx`` gate, with
an ablation; do not silently change the total weight.

Scaling / dt contract
---------------------
``terms`` returns per-step raw values; the reward manager multiplies by
``dt`` once (same convention as the old ``rewards.py``).  ``reward`` therefore
does NOT multiply normal terms by ``dt``; only the terminal ``fall`` impulse is
divided by ``dt`` so that manager ``* dt`` yields exactly ``-20`` per fall.
For a non-falling moving/aligned robot the raw maximum is ``2 + 3 + 1.5 + 2 =
8.5`` per step (~102 per 12 s episode before gait/action-rate terms); stand
still is 4/step (48/episode); moving-still and braking-still are 2/step
(24/episode).  Gait (separate term), reference-config action-rate/torque/collision
terms and DR are not included here; actual ``Mean reward`` differs.

Batch contract
--------------
``Batch`` below is the new inner-loop container.  Required inputs are the
physical state plus ``yaw_rate_cmd`` (= outer-loop ``wz_cmd``, rad/s, left
positive; use the value actually written to ``obs[50]``, i.e. after the ±0.6
clip).  ``yaw_rate`` must be in the same frame/sign convention as
``yaw_rate_cmd`` (currently world z in ``roller_env``; board gyro may be body
z -- unify in R3/COMPAT).  Optional fields are carried for logs/gates only and
are ignored by the reward.  ``brake``, ``discontinuity`` and ``fallen`` must be
torch.bool; ``action_delta`` has shape [N, 14].

The old ``rewards.Batch`` / ``rewards.py`` is untouched; tests run the old
``test_rewards.py`` as a regression guard.  Old-mode training keeps using the
old module; cascade mode must opt in explicitly and use a new run name (D7).
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import torch

__all__ = [
    "ACTION_DIM",
    "Batch",
    "EFFORT_DELTA_EPS",
    "LATERAL_WIDTH",
    "MOVING_SPEED_EPS",
    "RATIO_MIN_REF",
    "REMOVED_TERMS",
    "REVERSE_WIDTH",
    "SPEED_WIDTH",
    "STAND_PLANAR_WIDTH",
    "UPRIGHT_WIDTH",
    "WEIGHTS",
    "YAW_CMD_DEADBAND",
    "YAW_RATE_WIDTH",
    "diagnostics",
    "gating",
    "moving_mask",
    "quality",
    "ratio",
    "reward",
    "terms",
    "weighted_terms",
    "yaw_gate",
]

# --- weights: initial suggestions from CASCADE_ARCH_PLAN §3.2 / reward_plan §3.2
# (signed magnitudes; NOT tuned or validated performance) ---------------------
WEIGHTS = dict(
    upright=2.0,
    lateral=-0.6,
    reverse=-1.0,
    speed=1.5,
    progress=3.0,
    yaw_rate=2.0,
    stand=2.0,
    fall=-20.0,
    effort_delta=-0.18,
)

# Terms deliberately removed from the inner loop (old heading_error reward /
# path-following / coast).  Kept as an auditable constant; tests assert they
# are absent from WEIGHTS and from terms().
REMOVED_TERMS = (
    "heading",
    "closing",
    "crossing",
    "damping",
    "center",
    "braking",
    "coast_distance",
)

# --- widths / thresholds (mirror the design table; initial suggestions) ------
UPRIGHT_WIDTH = 0.055          # quality(1 - up, .055)
LATERAL_WIDTH = 0.10           # quality(vy, .10)
REVERSE_WIDTH = 0.05           # quality(min(vx, 0), .05)
SPEED_WIDTH = 0.08             # quality(vx - speed_ref, .08)
YAW_RATE_WIDTH = 0.15          # quality(yaw_rate - wz_cmd, .15) rad/s
STAND_PLANAR_WIDTH = 0.025     # quality(planar, .025) m/s
EFFORT_DELTA_EPS = 0.04        # cost/(cost + .04)
MOVING_SPEED_EPS = 0.025       # speed_ref > .025 m/s
RATIO_MIN_REF = 0.05           # ratio = vx / max(ref, .05)
YAW_CMD_DEADBAND = 0.02        # |wz_cmd| > .02 rad/s opens the yaw gate
ACTION_DIM = 14                # action_delta last dim (61 -> 14 contract)


@dataclass
class Batch:
    """Per-step inner-loop batch.  All per-env fields are [N] tensors.

    Required (read by the reward):
        up: trunk up dot world up
        vx, vy: body-frame planar velocity, m/s (vx forward, left positive)
        speed_ref: nonnegative physical speed reference, m/s (NOT obs[48])
        yaw_rate: measured yaw rate, rad/s (same frame/sign as yaw_rate_cmd)
        yaw_rate_cmd: outer-loop wz_cmd, rad/s, left positive (obs[50] value)
        action_delta: [N, 14] action change since the previous step
        brake: [N] bool; true through the whole coast decel + stop hold
        discontinuity: [N] bool; reset, reference step, vision reacquisition
        fallen: [N] bool; actual failure only, never timeout

    Optional (carried for logs/gates/old-mode compatibility; NEVER read by
    ``terms``/``reward``; tests prove changing them does not move the reward):
        error, prev_error, yaw_ref_rate, offset, track
    """

    up: torch.Tensor
    vx: torch.Tensor
    vy: torch.Tensor
    speed_ref: torch.Tensor
    yaw_rate: torch.Tensor
    yaw_rate_cmd: torch.Tensor
    action_delta: torch.Tensor
    brake: torch.Tensor
    discontinuity: torch.Tensor
    fallen: torch.Tensor
    error: torch.Tensor | None = None
    prev_error: torch.Tensor | None = None
    yaw_ref_rate: torch.Tensor | None = None
    offset: torch.Tensor | None = None
    track: torch.Tensor | None = None

    @property
    def wz_cmd(self) -> torch.Tensor:
        """Alias for ``yaw_rate_cmd`` (outer-loop command); read-only."""
        return self.yaw_rate_cmd


def quality(x: torch.Tensor, width: float) -> torch.Tensor:
    """1 / (1 + (x/width)^2); 1 when matched, falls off with |x|/width."""
    if isinstance(width, bool) or not isinstance(width, numbers.Real):
        raise ValueError(f"width must be a positive real number, got {width!r}")
    w = float(width)
    if not math.isfinite(w) or w <= 0.0:
        raise ValueError(f"width must be positive and finite, got {width!r}")
    return 1.0 / (1.0 + (x / w).square())


def moving_mask(b: Batch) -> torch.Tensor:
    """True while the course expects forward motion (not braking)."""
    return (b.speed_ref > MOVING_SPEED_EPS) & ~b.brake


def ratio(b: Batch) -> torch.Tensor:
    """Signed forward-speed ratio vx / max(speed_ref, .05), clamped to [-1, 1]."""
    ref = b.speed_ref.clamp_min(0.0)
    return (b.vx / ref.clamp_min(RATIO_MIN_REF)).clamp(-1.0, 1.0)


def gating(b: Batch) -> torch.Tensor:
    """Nonnegative speed ratio gate; 0 at vx <= 0 (no free credit at standstill)."""
    return ratio(b).relu()


def yaw_gate(b: Batch) -> torch.Tensor:
    """D4 A gate for the yaw-rate term.

    * ``|yaw_rate_cmd| > YAW_CMD_DEADBAND`` -> 1 (track the outer-loop command,
      including turn-in-place while standing/braking);
    * otherwise -> ``moving * relu(ratio)``: straight-line hold credit only while
      actually moving forward; standstill/braking with zero command gets 0.
    """
    ones = torch.ones_like(b.yaw_rate_cmd)
    return torch.where(b.yaw_rate_cmd.abs() > YAW_CMD_DEADBAND, ones, moving_mask(b) * gating(b))


def _validate(b: Batch, dt) -> int:
    """Validate shapes/dtypes and dt; return the batch size N."""
    if not isinstance(b, Batch):
        raise TypeError(f"batch must be rewards_inner.Batch, got {type(b).__name__}")
    if isinstance(dt, bool) or not isinstance(dt, numbers.Real):
        raise ValueError(f"dt must be a positive real number, got {dt!r}")
    dt_v = float(dt)
    if not math.isfinite(dt_v) or dt_v <= 0.0:
        raise ValueError(f"dt must be positive and finite, got {dt!r}")

    n = None
    for name in (
        "up", "vx", "vy", "speed_ref", "yaw_rate", "yaw_rate_cmd",
        "brake", "discontinuity", "fallen",
    ):
        t = getattr(b, name)
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"batch.{name} must be a torch.Tensor, got {type(t).__name__}")
        if t.ndim != 1:
            raise ValueError(f"batch.{name} must be 1-D [N], got shape {tuple(t.shape)}")
        if n is None:
            n = t.numel()
        elif t.numel() != n:
            raise ValueError(
                f"batch.{name} has {t.numel()} envs but batch.up has {n}"
            )
    for name in ("brake", "discontinuity", "fallen"):
        t = getattr(b, name)
        if t.dtype != torch.bool:
            raise ValueError(f"batch.{name} must be torch.bool, got {t.dtype}")
    ad = b.action_delta
    if not isinstance(ad, torch.Tensor):
        raise TypeError(f"batch.action_delta must be a torch.Tensor, got {type(ad).__name__}")
    if ad.ndim != 2 or ad.shape[0] != n or ad.shape[1] != ACTION_DIM:
        raise ValueError(
            f"batch.action_delta must have shape [{n}, {ACTION_DIM}], got {tuple(ad.shape)}"
        )
    return n


def diagnostics(b: Batch) -> dict[str, torch.Tensor]:
    """Unweighted gate/ratio diagnostics for logs and audits (not reward terms)."""
    moving = moving_mask(b)
    idle = ~moving & ~b.brake
    planar = torch.sqrt(b.vx.square() + b.vy.square())
    upright = quality(1.0 - b.up.clamp(-1.0, 1.0), UPRIGHT_WIDTH)
    cost = b.action_delta.square().mean(-1)
    return dict(
        moving=moving,
        idle=idle,
        ratio=ratio(b),
        gating=gating(b),
        planar=planar,
        yaw_gate=yaw_gate(b),
        upright=upright,
        cost_delta=cost,
    )


def terms(b: Batch, dt: float = 0.02) -> dict[str, torch.Tensor]:
    """Unweighted per-step inner-loop terms; keys == WEIGHTS keys.

    ``dt`` is validated and used only for the fall impulse convention in
    ``reward``; the normal shaping terms are per-step values and do not depend
    on ``dt`` (the manager multiplies by dt once).  Fallen envs get every
    shaping term zeroed; the ``fall`` term stays 0/1 and is charged in
    ``reward``.
    """
    _validate(b, dt)
    moving = moving_mask(b)
    idle = ~moving & ~b.brake
    ref = b.speed_ref.clamp_min(0.0)
    r = ratio(b)
    g = gating(b)
    planar = torch.sqrt(b.vx.square() + b.vy.square())
    upright = quality(1.0 - b.up.clamp(-1.0, 1.0), UPRIGHT_WIDTH)
    yg = yaw_gate(b)
    cost = b.action_delta.square().mean(-1)
    out = dict(
        upright=upright,
        lateral=1.0 - quality(b.vy, LATERAL_WIDTH),
        reverse=1.0 - quality(b.vx.clamp_max(0.0), REVERSE_WIDTH),
        speed=moving * g * quality(b.vx - ref, SPEED_WIDTH),
        progress=moving * r,
        yaw_rate=yg * quality(b.yaw_rate - b.yaw_rate_cmd, YAW_RATE_WIDTH),
        stand=idle * quality(planar, STAND_PLANAR_WIDTH) * upright,
        effort_delta=(~b.discontinuity) * cost / (cost + EFFORT_DELTA_EPS),
        fall=b.fallen.to(b.vx.dtype),
    )
    return {
        k: torch.where(b.fallen, torch.zeros_like(v), v) if k != "fall" else v
        for k, v in out.items()
    }


def _resolve_weights(weights: dict | None) -> dict[str, float]:
    w = dict(WEIGHTS)
    if weights is None:
        return w
    if not isinstance(weights, dict):
        raise TypeError(f"weights must be a dict or None, got {type(weights).__name__}")
    unknown = set(weights) - set(WEIGHTS)
    if unknown:
        raise ValueError(f"unknown reward weight(s) {sorted(unknown)}; allowed {sorted(WEIGHTS)}")
    for key, value in weights.items():
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"weight {key!r} must be a real number, got {value!r}")
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"weight {key!r} must be finite, got {value!r}")
        w[key] = v
    return w


def weighted_terms(
    b: Batch, dt: float = 0.02, weights: dict | None = None
) -> dict[str, torch.Tensor]:
    """Weighted per-step contributions (fall already divided by dt).

    ``sum(weighted_terms(b, dt).values()) == reward(b, dt)``.  Useful for
    audit/logging and for weight-ablation tests.
    """
    t = terms(b, dt)
    w = _resolve_weights(weights)
    dt_v = float(dt)
    return {k: w[k] * t[k] / (dt_v if k == "fall" else 1.0) for k in t}


def reward(b: Batch, dt: float = 0.02, weights: dict | None = None) -> torch.Tensor:
    """Total per-step inner-loop reward.  The manager multiplies by dt once.

    ``fall`` is the only term divided by ``dt`` here (terminal impulse), so
    ``reward(b, dt) * dt`` charges exactly -20 at a fall.
    """
    return sum(weighted_terms(b, dt, weights).values())
