"""Speed curriculum: physical m/s targets encoded into the 61-dim command slot.

Rules this module is built on
-----------------------------
* The observation stays 61 wide. Only ``obs[..., 48:51]`` is written:
  ``[drive, 0, clip(wrap(target_yaw - yaw), +-0.5)]``. The other 58 entries belong
  to the reference task config and are never touched here.
* ``obs[48]`` is a *drive* in ``[0, 0.6]``, never a speed. drive 0.6 is a push,
  not 0.6 m/s: the default assumption map puts it near 2.60 m/s. The map is always
  reported as unverified until measured (drive, speed) pairs are supplied.
* Every target in ``SPEED_TARGETS_MPS`` has exactly one drive code, and adjacent
  codes are at least ``MIN_DRIVE_GAP`` apart, so decoding the observed code
  recovers the target the curriculum asked for. ``encode_levels()`` re-checks it
  on whatever map is installed instead of trusting it.
* Negative drive is *reverse rolling*, not a brake. "Active deceleration" here
  means: push -> command zero at a scheduled onset -> hold zero, with a stopping
  distance budget from the measured ``v0`` and a reference ramp at ``A_STOP``.
  The module never emits a negative drive.
* A push inside the deadband maps to zero speed and the table always starts at
  drive 0, so obs[48]==0 has a defined speed. The placeholder map is reachable
  only through ``placeholder_speed()`` and can never certify an encoding
  (``EncodedLevels.certified`` requires a measured map); ``SpeedCourse``
  derives the real ladder from measured pairs instead of hard-coding it.
* Pure torch: every public function takes/returns tensors; the only scalar
  Python API is the stage/advance bookkeeping. No file I/O, no numpy, no sim.

Nothing in this file has been executed. The drag model below is an explicit
placeholder and must be replaced by calibration before any result is quoted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# --------------------------------------------------------------------- contract
OBS_DIM = 61                     # the observation width is frozen
CMD_SLICE = slice(48, 51)        # [drive, 0, heading error]
COMMAND_DIM = 3
DT = 0.02                        # control period, matches course.json dt_s
EPISODE_S = 12.0
DRIVE_MAX = 0.6                  # drive clip, not a speed
ERROR_CLIP = 0.5                 # heading-error clip in obs[50]

# ------------------------------------------------------- physical / path limits
G = 9.81
DEFAULT_MU = 0.35                # ground friction placeholder, must be measured
FRICTION_RESERVE = 0.70          # usable share of friction for lateral demand
MIN_CRUISE_MPS = 0.15            # slowest target this curriculum will command
STRAIGHT_CAP_MPS = 1.0e3         # "no curvature limit" sentinel
A_STOP = 0.45                    # planned decel, m/s^2 (course.json max_decel)
STOP_MARGIN_M = 0.05             # stopping-distance allowance
STOP_LEAD_S = 1.0                # push time before the decel onset
STOP_LEAD_PER_MPS = 1.5          # extra push time per m/s of target
STOP_HOLD_S = 1.8                # required standstill at the end of a stop episode

# ------------------------------------------------------------------- encoding
SPEED_TARGETS_MPS = (0.15, 0.25, 0.40, 0.60, 0.85, 1.15, 1.50, 1.85, 2.20)
TOP_TARGET_MPS = 2.20           # mission top speed; a measured map may not exceed it
MIN_DRIVE_GAP = 0.01             # two targets closer than this are not unique
ROUNDTRIP_TOL = 1.0e-3           # code -> speed -> target, m/s

# ---------------------------------------------------------------- reward bands
NOT_MOVING = 0.02                # m/s below which a target counts as idle
TRACK_BAND = 0.08                # m/s, speed-tracking quality width
SLIP_DEADBAND = 0.05             # m/s of wheel/body mismatch that is free
SLIP_SCALE = 0.30                # m/s of mismatch that saturates the penalty
STALL_MPS = 0.06                 # m/s: pushing above this fraction but going nowhere
STALL_PUSH_FRAC = 0.75           # share of the nominal drive that counts as pushing
STALL_MIN_DRIVE = 0.02           # drive below this is a coast, not a stall
OV_BAND = 0.10                   # m/s over target that is tolerated
OV_SCALE = 0.25                  # m/s over band that saturates the overspeed term
STOP_MPS = 0.04                  # m/s: standstill threshold
STOP_BAND = 0.10                 # m/s, decel-reference tracking width
STOP_HOLD_BAND = 0.03            # m/s, standstill quality width
STOP_RESIDUAL_SCALE = 0.50       # m/s of residual speed that saturates the penalty

RADII_M = (3.0, 2.0, 1.5)        # course.json radius_m


def wrap(x: torch.Tensor) -> torch.Tensor:
    """Wrap an angle to (-pi, pi]."""
    return torch.atan2(torch.sin(x), torch.cos(x))


def quality(x: torch.Tensor, width: float) -> torch.Tensor:
    """1 on target, 0.5 at one width, -> 0 far away. Never negative."""
    return 1.0 / (1.0 + (x / float(width)).square())


def _as_float(x) -> torch.Tensor:
    """Coerce a scalar, list or tensor to a floating-point tensor."""
    if isinstance(x, torch.Tensor):
        return x if x.is_floating_point() else x.to(torch.float32)
    return torch.as_tensor(x, dtype=torch.float32)


def check_obs(obs: torch.Tensor) -> torch.Tensor:
    """Reject anything that is not the frozen 61-wide observation."""
    if obs.shape[-1] != OBS_DIM:
        raise ValueError(f"observation must be {OBS_DIM}-wide, got {tuple(obs.shape)}")
    return obs


def command_view(obs: torch.Tensor) -> torch.Tensor:
    """The three command slots, without copying the other 58 entries."""
    return check_obs(obs)[..., CMD_SLICE]


def cmd3(out: dict, error: torch.Tensor) -> torch.Tensor:
    """Build obs[48:51] = [drive, 0, clip(wrap(error))] from an evaluate() dict.

    The drive is copied bit-for-bit from ``out['drive']`` so whatever the policy
    observes decodes back to exactly the target evaluate() used.
    """
    drive = out["drive"]
    err = wrap(error).clamp(-ERROR_CLIP, ERROR_CLIP)
    zero = torch.zeros_like(drive)
    return torch.stack((drive, zero, err), dim=-1)


def decode_speed(cmd_or_obs: torch.Tensor, model: "DriveSpeed | None" = None) -> torch.Tensor:
    """Recover the physical speed target from a command view (or a full obs).

    ``model`` is mandatory: decoding the observed drive is only meaningful
    against the same map the encoder used, and there is no implicit one.
    """
    if model is None:
        raise ValueError("decode_speed needs an explicit DriveSpeed map; "
                         "pass placeholder_speed() only for shape checks")
    view = cmd_or_obs if cmd_or_obs.shape[-1] == COMMAND_DIM else command_view(cmd_or_obs)
    drive = view[..., 0].clamp(0.0, DRIVE_MAX)
    return model.speed(drive)


# ------------------------------------------------------------- drive <-> speed


@dataclass(frozen=True)
class DragModel:
    """Steady planar speed of a pushed roller skate.

    Force balance ``k*u = c0 + c1*v + c2*v^2`` (thrust against rolling, viscous
    and quadratic drag) with the positive root taken. These numbers are a
    *placeholder* for the low-friction Unity track, not a measurement; the
    resulting steady speed at drive 0.6 is 2.60 m/s, which is why drive and speed
    must never be confused.
    """

    rolling_n: float = 0.05          # N, overcome before anything moves
    viscous_ns_m: float = 0.30       # N per (m/s)
    quadratic_ns2_m2: float = 0.05   # N per (m/s)^2
    thrust_n_per_drive: float = 1.95 # N per unit of drive command

    def __post_init__(self) -> None:
        if self.thrust_n_per_drive <= 0.0:
            raise ValueError("thrust must be positive")
        if self.viscous_ns_m <= 0.0 and self.quadratic_ns2_m2 <= 0.0:
            raise ValueError("at least one drag term must be positive")
        if self.rolling_n < 0.0:
            raise ValueError("rolling resistance cannot be negative")

    @property
    def deadband_drive(self) -> float:
        """Smallest drive that produces motion at all."""
        return self.rolling_n / self.thrust_n_per_drive

    def speed(self, drive: torch.Tensor) -> torch.Tensor:
        u = _as_float(drive).clamp_min(0.0)
        thrust = (self.thrust_n_per_drive * u - self.rolling_n).clamp_min(0.0)
        if self.quadratic_ns2_m2 > 0.0:
            disc = self.viscous_ns_m ** 2 + 4.0 * self.quadratic_ns2_m2 * thrust
            return (-self.viscous_ns_m + torch.sqrt(disc)) / (2.0 * self.quadratic_ns2_m2)
        return thrust / self.viscous_ns_m

    def drive(self, speed: torch.Tensor) -> torch.Tensor:
        v = _as_float(speed).clamp_min(0.0)
        return (self.rolling_n + self.viscous_ns_m * v
                + self.quadratic_ns2_m2 * v.square()) / self.thrust_n_per_drive


class UnmeasuredSpeedMap(RuntimeError):
    """Raised when a placeholder map is about to be treated as a measurement."""


class DriveSpeed:
    """Monotone drive -> physical speed map, either analytic or measured.

    Stored as knots so both directions share one interpolation path. ``levels``
    (drive) strictly increases from 0; ``speeds`` starts at 0 and is
    non-decreasing, with a leading run of zero-speed knots describing the
    deadband (the push rolling resistance still eats), then strictly increasing.
    Anything outside the table clamps, and ``reachable()`` says so honestly.
    """

    def __init__(self, levels, speeds, source: str, verified: bool):
        lev = torch.as_tensor(levels, dtype=torch.float32).flatten().clone()
        spd = torch.as_tensor(speeds, dtype=torch.float32).flatten().clone()
        if lev.numel() != spd.numel() or lev.numel() < 3:
            raise ValueError("levels and speeds must match and hold >= 3 points")
        if bool((lev[1:] <= lev[:-1]).any()):
            raise ValueError("drive levels must strictly increase")
        if float(lev[0]) != 0.0:
            raise ValueError("the table must start at drive 0")
        if float(spd[0]) != 0.0:
            raise ValueError("a zero push must map to zero speed")
        if bool((spd[1:] < spd[:-1]).any()):
            raise ValueError("speeds must not decrease")
        # Leading knots may share speed 0: that is the deadband, the push that
        # rolling resistance still eats. Everything after it must strictly
        # increase, so the inverse stays single-valued.
        first = int((spd > 0).nonzero().flatten()[0]) if bool((spd > 0).any()) else -1
        if first < 1:
            raise ValueError("the table needs a zero-speed knot inside the deadband")
        if bool((spd[first + 1:] <= spd[first:-1]).any()):
            raise ValueError("speeds must strictly increase after the deadband")
        self.levels = lev
        self.speeds = spd
        self._first = first
        self.source = str(source)
        self.verified = bool(verified)
        self._cache: dict = {}

    # -- constructors -------------------------------------------------------
    @classmethod
    def analytic(cls, drag: "DragModel | None" = None, n: int = 240,
                 drive_max: float = DRIVE_MAX) -> "DriveSpeed":
        """Placeholder map from DragModel: never a measurement, never a baseline."""
        drag = DragModel() if drag is None else drag
        if n < 2:
            raise ValueError("need at least two knots")
        if drag.deadband_drive >= drive_max:
            raise ValueError("no motion is possible inside the drive clip")
        # (0, 0) is the origin, (deadband, 0) the end of the deadband, then the
        # analytic curve. Without the leading zero knot obs[48]==0 would have no
        # defined speed and the table would not contain its own origin.
        u = torch.linspace(drag.deadband_drive, float(drive_max), int(n))
        s = drag.speed(u)
        s[0] = 0.0
        zero = torch.zeros(1, dtype=u.dtype)
        levels = torch.cat((zero, u))
        speeds = torch.cat((zero, s))
        return cls(levels, speeds,
                   "analytic placeholder: NOT a measurement, DragModel defaults "
                   "(drive 0.6 -> 2.60 m/s is a guess, not data)", False)

    @classmethod
    def measured(cls, points, source: str = "measured", verified: bool = True) -> "DriveSpeed":
        """Build from measured (drive, speed) pairs; a deadband point is allowed."""
        pairs = sorted((float(u), float(v)) for u, v in points)
        merged: list[tuple[float, float]] = []
        for u, v in pairs:
            if merged and abs(u - merged[-1][0]) <= 1e-9:
                if abs(v - merged[-1][1]) > 1e-9:
                    raise ValueError(f"conflicting speeds at drive {u}")
                continue
            merged.append((u, v))
        if not merged:
            raise ValueError("no points")
        if merged[0][0] > 1e-9:
            merged.insert(0, (0.0, 0.0))
        elif merged[0][1] != 0.0:
            raise ValueError("a zero push must mean zero speed")
        if merged[-1][0] > DRIVE_MAX + 1e-9:
            raise ValueError(f"drive level above the clip {DRIVE_MAX}")
        return cls([p[0] for p in merged], [p[1] for p in merged], source, verified)

    # -- description --------------------------------------------------------
    def describe(self) -> dict:
        return dict(source=self.source, verified=self.verified,
                    placeholder=not self.verified,
                    deadband_drive=self.deadband_drive,
                    levels=self.levels.tolist(), speeds=self.speeds.tolist(),
                    max_drive=self.max_drive, max_speed=self.max_speed)

    def require_measured(self) -> "DriveSpeed":
        """Return self, or refuse to be used as a calibrated reference."""
        if not self.verified:
            raise UnmeasuredSpeedMap(
                "this DriveSpeed is not measured and must not back a quoted "
                "speed or a production curriculum: " + self.source)
        return self

    @property
    def n(self) -> int:
        return int(self.levels.numel())

    @property
    def deadband_drive(self) -> float:
        """Largest drive that still produces no motion (the last zero-speed knot)."""
        return float(self.levels[self._first - 1])

    @property
    def max_drive(self) -> float:
        return float(self.levels[-1])

    @property
    def max_speed(self) -> float:
        return float(self.speeds[-1])

    # -- interpolation ------------------------------------------------------
    def _table(self, ref: torch.Tensor):
        key = (str(ref.device), str(ref.dtype))
        if key not in self._cache:
            self._cache[key] = (self.levels.to(device=ref.device, dtype=ref.dtype),
                                self.speeds.to(device=ref.device, dtype=ref.dtype))
        return self._cache[key]

    def speed(self, drive: torch.Tensor) -> torch.Tensor:
        ref = _as_float(drive)
        levels, speeds = self._table(ref)
        x = ref.clamp(0.0, self.max_drive)
        idx = (torch.searchsorted(levels, x.contiguous(), right=True) - 1).clamp(0, self.n - 2)
        x0, x1 = levels[idx], levels[idx + 1]
        y0, y1 = speeds[idx], speeds[idx + 1]
        w = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0)
        out = y0 + (y1 - y0) * w
        return torch.where(ref > 0, out, torch.zeros_like(out))

    def drive(self, speed: torch.Tensor) -> torch.Tensor:
        ref = _as_float(speed)
        levels, speeds = self._table(ref)
        v = ref.clamp_min(0.0)
        idx = (torch.searchsorted(speeds, v.contiguous(), right=True) - 1).clamp(0, self.n - 2)
        s0, s1 = speeds[idx], speeds[idx + 1]
        u0, u1 = levels[idx], levels[idx + 1]
        span = (s1 - s0).clamp_min(1e-9)   # deadband knots can share speed 0
        w = ((v - s0) / span).clamp(0.0, 1.0)
        out = u0 + (u1 - u0) * w
        return torch.where(ref > 0, out, torch.zeros_like(out)).clamp(0.0, self.max_drive)

    def reachable(self, speed: torch.Tensor) -> torch.Tensor:
        """True when the drive clip can actually hold this speed."""
        ref = _as_float(speed)
        return (ref <= self.max_speed + 1e-6) & (ref >= 0.0)


_PLACEHOLDER: "DriveSpeed | None" = None


def placeholder_speed() -> DriveSpeed:
    """The unverified analytic map, for shape checks and unit tests only.

    There is deliberately no implicit default anywhere: ``evaluate``,
    ``decode_speed`` and ``encode_levels`` all demand an explicit map, so the
    "drive 0.6 = 2.60 m/s" guess can never be reached by omission and then
    quoted as a measurement.
    """
    global _PLACEHOLDER
    if _PLACEHOLDER is None:
        _PLACEHOLDER = DriveSpeed.analytic()
    return _PLACEHOLDER


# ---------------------------------------------------------------- path limits


def curvature_limit(kappa: torch.Tensor, mu: torch.Tensor | None = None,
                    reserve: float = FRICTION_RESERVE,
                    min_speed: float = MIN_CRUISE_MPS) -> tuple[torch.Tensor, torch.Tensor]:
    """Fastest speed the ground friction can hold on a curve of curvature kappa.

    ``v_cap = sqrt(reserve * mu * g / |kappa|)``: the lateral demand ``v^2*kappa``
    stays inside the reserved friction budget. A straight (kappa ~ 0) is uncapped.
    ``feasible`` is False when even ``min_speed`` exceeds the cap, i.e. the corner
    cannot be driven at any speed this curriculum is allowed to command; the
    caller must then not ask for that cell at all.
    """
    k = _as_float(kappa).abs()
    if mu is None:
        m = torch.full_like(k, DEFAULT_MU)
    else:
        m = _as_float(mu).to(dtype=k.dtype, device=k.device)
        m = m.expand_as(k) if m.shape != k.shape else m
    budget = (float(reserve) * m * G).clamp_min(1e-6)
    straight = k <= 1e-9
    v_cap = torch.sqrt(budget / k.clamp_min(1e-9))
    v_cap = torch.where(straight, torch.full_like(v_cap, STRAIGHT_CAP_MPS), v_cap)
    return v_cap, v_cap >= float(min_speed)


def stop_timeline(target: float, a: float = A_STOP, lead_s: float = STOP_LEAD_S,
                  hold_s: float = STOP_HOLD_S,
                  episode_s: float = EPISODE_S) -> dict:
    """When a stop episode brakes, when it should be stationary, and whether it fits."""
    tgt = float(target)
    if tgt < 0.0:
        raise ValueError("target speed cannot be negative")
    if a <= 0.0:
        raise ValueError("decel must be positive")
    t_brake = float(lead_s) + STOP_LEAD_PER_MPS * tgt
    decel_s = tgt / float(a)
    total = t_brake + decel_s + float(hold_s)
    return dict(target_mps=tgt, t_brake_s=t_brake, decel_s=decel_s, hold_s=float(hold_s),
                total_s=total, fits=bool(total <= float(episode_s)))


# --------------------------------------------------------------- the encoding


@dataclass(frozen=True)
class EncodedLevels:
    """Report of one target list against one map; ``unique`` is the contract."""

    targets: torch.Tensor
    drives: torch.Tensor
    recovered: torch.Tensor
    feasible: torch.Tensor
    min_gap: float
    unique: bool
    verified: bool
    source: str

    @property
    def certified(self) -> bool:
        """Unique *and* measured; a placeholder report is never a certificate."""
        return bool(self.unique and self.verified)

    def describe(self) -> dict:
        return dict(source=self.source, verified=self.verified,
                    certified=self.certified, unique=self.unique,
                    min_gap=self.min_gap,
                    targets=self.targets.tolist(), drives=self.drives.tolist(),
                    recovered=self.recovered.tolist(),
                    feasible=self.feasible.tolist())


def encode_levels(model: "DriveSpeed | None" = None,
                  targets=SPEED_TARGETS_MPS,
                  allow_placeholder: bool = False) -> EncodedLevels:
    """Encode every speed target as a drive code and prove the code is unique.

    A level is usable only if (a) the map can reach it inside the drive clip,
    (b) decoding the code returns the target within ``ROUNDTRIP_TOL`` and
    (c) neighbouring codes are at least ``MIN_DRIVE_GAP`` apart. Level reports
    that fail (a) or (c) are reported, never silently merged.

    A placeholder map is refused by default: producing a "unique encoding"
    certificate from an unmeasured guess is exactly the mistake this guards.
    """
    if model is None:
        raise ValueError("encode_levels needs an explicit DriveSpeed map")
    if not model.verified and not allow_placeholder:
        raise UnmeasuredSpeedMap(
            "refusing to certify an unmeasured map; pass allow_placeholder=True "
            "only for unit tests, and never quote the result: " + model.source)
    tgt = torch.as_tensor(targets, dtype=torch.float32).flatten()
    if tgt.numel() < 2:
        raise ValueError("need at least two targets")
    if bool((tgt[1:] <= tgt[:-1]).any()):
        raise ValueError("targets must strictly increase")
    drives = model.drive(tgt)
    recovered = model.speed(drives)
    feasible = model.reachable(tgt) & ((recovered - tgt).abs() <= ROUNDTRIP_TOL)
    gaps = drives[1:] - drives[:-1]
    min_gap = float(gaps.min()) if gaps.numel() else float("inf")
    unique = bool(min_gap >= MIN_DRIVE_GAP) and bool(feasible.all())
    return EncodedLevels(targets=tgt, drives=drives, recovered=recovered,
                         feasible=feasible, min_gap=min_gap, unique=unique,
                         verified=model.verified, source=model.source)


# --------------------------------------------------------- per-episode command


@dataclass
class State:
    """What the plan needs to know about the robot right now. All [N] tensors."""

    t: torch.Tensor                     # s since episode start
    v0: torch.Tensor                    # planar speed frozen at the decel onset
    speed: torch.Tensor                 # measured planar speed now
    mu: torch.Tensor | None = None      # ground friction, None = DEFAULT_MU


@dataclass
class Plan:
    """Per-environment speed plan. All fields are [N] tensors."""

    level: torch.Tensor        # long, index into the ladder the plan was built on
    target: torch.Tensor       # m/s, curriculum target before the curvature cap
    radius: torch.Tensor       # m, 0 = straight, sign = left/right arc
    stop: torch.Tensor         # bool, this episode decelerates to a stop
    t_brake: torch.Tensor      # s, decel onset (inf when not stopping)
    ramp: torch.Tensor         # s, drive ramp; 0 keeps the code exact every step

    @property
    def n(self) -> int:
        return int(self.level.numel())

    @property
    def device(self):
        return self.level.device

    def select(self, ids) -> "Plan":
        return Plan(**{k: v[ids] for k, v in vars(self).items()})

    def copy_from(self, other: "Plan", ids) -> None:
        """Copy this plan's rows ``ids`` from ``other`` (full or len(ids)-sized)."""
        for k, v in vars(self).items():
            src = other.__dict__[k]
            v[ids] = src if src.numel() == len(ids) else src[ids]


def _build_plan(targets, spec: SpeedStage, n: int, device, episode: int = 0) -> Plan:
    """Allocate a plan over one ladder ``targets`` for one stage spec."""
    if n <= 0:
        raise ValueError("n must be positive")
    if len(targets) == 0:
        raise ValueError("the ladder is empty")
    counts = allocate(stage_mix(spec, len(targets)), n)
    levels: list[int] = []
    for i, k in enumerate(counts):
        levels.extend([i] * k)
    span = max(n // len(targets), 1)
    order = sorted(range(n), key=lambda i: (i % span, i))
    levels = [levels[i] for i in order]
    f = dict(dtype=torch.float32, device=device)
    level = torch.tensor(levels, dtype=torch.long, device=device)
    target = torch.tensor([float(targets[i]) for i in levels], **f)
    radius = torch.zeros(n, **f)
    if spec.curvature:
        vals = []
        for i in range(n):
            k = i + episode
            block = k // len(RADII_M)
            if block % 3 == 0:
                vals.append(0.0)          # one third straight
            else:
                vals.append(RADII_M[k % len(RADII_M)] * (1.0 if block % 2 else -1.0))
        radius = torch.tensor(vals, **f)
    stop = torch.zeros(n, dtype=torch.bool, device=device)
    if spec.stop:
        if spec.name == "unity":
            stop = torch.tensor([(i + episode) % 2 == 0 for i in range(n)],
                                dtype=torch.bool, device=device)
        else:
            stop = torch.ones(n, dtype=torch.bool, device=device)
    t_brake = torch.full((n,), float("inf"), **f)
    if spec.stop:
        lead = STOP_LEAD_S + STOP_LEAD_PER_MPS * target
        t_brake = torch.where(stop, lead, t_brake)
    return Plan(level=level, target=target, radius=radius, stop=stop,
                t_brake=t_brake, ramp=torch.zeros(n, **f))


def make_plan(n: int, stage, device, episode: int = 0) -> Plan:
    """Allocate ``n`` episodes of ``stage`` on the reference 0.15-2.20 ladder.

    Level counts follow the stage mixture exactly (largest remainder), and every
    block cycles radii so both arc directions and the straight appear whenever
    the block is long enough. Nothing is sampled per step. Use
    ``SpeedCourse.make_plan`` when the ladder must follow measured data.
    """
    return _build_plan(SPEED_TARGETS_MPS, stage_spec(stage), n, device, episode)


def forced_plan(n: int, device, target: float = 0.60, radius: float = 0.0,
                stop: bool = False, t_brake: float | None = None,
                ramp: float = 0.0) -> Plan:
    """One exact cell replicated n times (evaluator and unit tests)."""
    if n <= 0:
        raise ValueError("n must be positive")
    f = dict(dtype=torch.float32, device=device)
    tgt = torch.full((n,), float(target), **f)
    gaps = [abs(t - float(target)) for t in SPEED_TARGETS_MPS]
    level = torch.full((n,), int(min(range(len(gaps)), key=gaps.__getitem__)),
                       dtype=torch.long, device=device)
    if t_brake is not None:
        tb = float(t_brake)
    elif stop:
        tb = stop_timeline(target)["t_brake_s"]
    else:
        tb = float("inf")
    return Plan(level=level, target=tgt,
                radius=torch.full((n,), float(radius), **f),
                stop=torch.full((n,), bool(stop), dtype=torch.bool, device=device),
                t_brake=torch.full((n,), tb, **f),
                ramp=torch.full((n,), float(ramp), **f))


def evaluate(plan: Plan, st: State, model: "DriveSpeed | None" = None,
             dt: float = DT) -> dict:
    """This step's command, capped target, stop reference and diagnostics.

    ``model`` is mandatory so the target/command pair always comes from a named
    map; the returned dict carries ``verified`` and ``source`` with it.
    """
    if model is None:
        raise ValueError("evaluate needs an explicit DriveSpeed map; "
                         "pass placeholder_speed() only for shape checks")
    t = st.t
    mu = st.mu if st.mu is not None else torch.full_like(t, DEFAULT_MU)
    safe_r = plan.radius.abs().clamp_min(1e-6)
    kappa = torch.where(plan.radius.abs() > 1e-9, 1.0 / safe_r, torch.zeros_like(safe_r))
    v_cap, curve_ok = curvature_limit(kappa, mu)
    target = torch.minimum(plan.target.clamp_min(0.0), v_cap)
    u_nom = model.drive(target)
    feasible = curve_ok & model.reachable(target)
    target = torch.where(feasible, target, torch.zeros_like(target))
    u_nom = torch.where(feasible, u_nom, torch.zeros_like(u_nom))
    brake = plan.stop & (t >= plan.t_brake)
    elapsed = (t - plan.t_brake).clamp_min(0.0)
    stop_ref = (st.v0 - A_STOP * elapsed).clamp_min(0.0)
    speed_ref = torch.where(brake, stop_ref, target)
    ramp = torch.where(plan.ramp > 0.0,
                       (t / plan.ramp.clamp_min(1e-6)).clamp(0.0, 1.0),
                       torch.ones_like(t))
    zero = torch.zeros_like(u_nom)
    drive = torch.where(brake, zero, u_nom * ramp)
    drive_ref = torch.where(brake, zero, u_nom)
    budget = st.v0.square() / (2.0 * A_STOP) + STOP_MARGIN_M
    onset = brake & ~(plan.stop & ((t - dt) >= plan.t_brake))
    return dict(drive=drive, drive_ref=drive_ref, target=target,
                stage_target=plan.target, speed_ref=speed_ref, v_cap=v_cap,
                kappa=kappa, mu=mu, brake=brake, stop_budget=budget,
                curve_ok=curve_ok, feasible=feasible,
                over_cap=st.speed.clamp_min(0.0) > v_cap,
                discontinuity=onset | (t < dt), ramp=ramp,
                verified=model.verified, source=model.source)


# ----------------------------------------------------------------- the reward


@dataclass
class Batch:
    """Measured roller state for one control step. Scalars are [N] tensors.

    ``v``/``vx`` are physical m/s from the simulator, never obs[48]. ``drive`` is
    the commanded (observed) code and ``drive_ref`` the code the curriculum asked
    for, so surplus push can be charged without forbidding acceleration.
    """

    v: torch.Tensor              # planar speed m/s
    vx: torch.Tensor             # body-frame forward velocity m/s
    target: torch.Tensor         # physical target after the curvature cap, m/s
    stage_target: torch.Tensor   # curriculum target before the cap, m/s
    drive: torch.Tensor          # commanded drive in [0, 0.6] (obs[48])
    drive_ref: torch.Tensor      # nominal drive for the target
    kappa: torch.Tensor          # |curvature|, 1/m
    mu: torch.Tensor             # ground friction
    brake: torch.Tensor          # bool, decel phase including the hold
    stop_ref: torch.Tensor       # m/s decel reference during brake
    stop_path: torch.Tensor      # m travelled since the decel onset
    stop_budget: torch.Tensor    # m budget frozen from v0 at the onset
    fallen: torch.Tensor         # bool, real failure (never a timeout)
    discontinuity: torch.Tensor  # bool, reset / decel onset
    wheel: torch.Tensor | None = None   # driven-wheel contact speed m/s


def slip_value(b: Batch) -> torch.Tensor:
    """Wheel-vs-body mismatch, 0 where the wheels roll freely or are unknown."""
    if b.wheel is None:
        return torch.zeros_like(b.v)
    err = (b.wheel - b.vx).abs()
    val = ((err - SLIP_DEADBAND).clamp_min(0.0) / SLIP_SCALE).clamp(0.0, 1.0)
    active = (b.target > NOT_MOVING) | b.brake
    return val * active.to(val.dtype)


def stall_value(b: Batch) -> torch.Tensor:
    """Full push with no motion: the anti-"freeze and farm" term."""
    planar = b.v.clamp_min(0.0)
    moving = (~b.brake) & (b.target > NOT_MOVING)
    thr = (STALL_PUSH_FRAC * b.drive_ref.clamp_min(0.0)).clamp_min(STALL_MIN_DRIVE)
    pushing = b.drive.clamp_min(0.0) >= thr
    val = ((STALL_MPS - planar).clamp_min(0.0) / STALL_MPS).clamp(0.0, 1.0)
    return val * (moving & pushing).to(val.dtype)


def overspeed_value(b: Batch) -> torch.Tensor:
    """Graded speed excess over the target: no credit for blasting past it."""
    target = b.target.clamp_min(0.0)
    planar = b.v.clamp_min(0.0)
    moving = (~b.brake) & (target > NOT_MOVING)
    val = ((planar - target - OV_BAND).clamp_min(0.0) / OV_SCALE).clamp(0.0, 1.0)
    return val * moving.to(val.dtype)


def corner_value(b: Batch) -> torch.Tensor:
    """Lateral demand beyond the reserved friction budget, 0 on a straight."""
    planar = b.v.clamp_min(0.0)
    budget = (FRICTION_RESERVE * b.mu * G).clamp_min(0.05)
    demand = planar.square() * b.kappa.abs()
    return ((demand - budget).clamp_min(0.0) / budget).clamp(0.0, 1.0)


def overdrive_value(b: Batch) -> torch.Tensor:
    """Push beyond the nominal code once at speed (or at all while braking)."""
    surplus = ((b.drive.clamp_min(0.0) - b.drive_ref.clamp_min(0.0))
               / DRIVE_MAX).clamp(0.0, 1.0)
    over = (b.v.clamp_min(0.0) > b.target.clamp_min(0.0)) | b.brake
    return surplus * over.to(surplus.dtype)


# Positive magnitudes, signed weights - same convention as rewards.WEIGHTS.
WEIGHTS = dict(speed=2.0, progress=1.5, stop_ref=2.0, stopped=2.5,
               slip=-1.2, stall=-1.5, overspeed=-2.5, corner=-2.0,
               overdrive=-1.0, stop_overrun=-2.0, stop_residual=-1.5, fall=-20.0)


def flags(b: Batch) -> dict:
    """Boolean diagnostics; thresholds mirror the graded terms."""
    target = b.target.clamp_min(0.0)
    return dict(sliding=slip_value(b) > 0.0,
                stalling=stall_value(b) > 0.0,
                overspeed=overspeed_value(b) > 0.0,
                corner_over=corner_value(b) > 0.0,
                overdrive=overdrive_value(b) > 0.0,
                curve_limited=(b.stage_target - target) > 1e-3)


def terms(b: Batch, dt: float = DT) -> dict:
    """Every reward term, each roughly in [0, 1]. Manager scales by dt once."""
    if dt <= 0:
        raise ValueError("dt must be positive")
    target = b.target.clamp_min(0.0)
    planar = b.v.clamp_min(0.0)
    dtype = planar.dtype
    live = (~b.discontinuity).to(dtype)
    moving = (~b.brake) & (target > NOT_MOVING)
    braking = b.brake.to(dtype)
    hold = b.brake & (b.stop_ref <= STOP_MPS)
    decel = b.brake & (b.stop_ref > STOP_MPS)
    frac = (b.vx / target.clamp_min(NOT_MOVING)).clamp(0.0, 1.0)
    gating = torch.where(moving, frac, torch.ones_like(frac))
    overrun = ((b.stop_path - b.stop_budget).clamp_min(0.0) / STOP_MARGIN_M).clamp(0.0, 1.0)
    residual = ((planar - STOP_MPS).clamp_min(0.0) / STOP_RESIDUAL_SCALE).clamp(0.0, 1.0)
    out = dict(
        speed=moving.to(dtype) * gating * quality(b.vx - target, TRACK_BAND),
        progress=moving.to(dtype) * frac,
        stop_ref=decel.to(dtype) * quality(planar - b.stop_ref.clamp_min(0.0), STOP_BAND),
        stopped=hold.to(dtype) * quality(planar, STOP_HOLD_BAND),
        slip=slip_value(b) * live,
        stall=stall_value(b) * live,
        overspeed=overspeed_value(b),
        corner=corner_value(b),
        overdrive=overdrive_value(b),
        stop_overrun=braking * overrun,
        stop_residual=hold.to(dtype) * residual,
        fall=b.fallen.to(dtype),
    )
    fallen = b.fallen
    return {k: (v if k == "fall" else torch.where(fallen, torch.zeros_like(v), v))
            for k, v in out.items()}


def reward(b: Batch, dt: float = DT) -> torch.Tensor:
    """Weighted total; the terminal charge is an impulse so dt is divided out."""
    t = terms(b, dt)
    return sum(WEIGHTS[k] * v / (dt if k == "fall" else 1.0) for k, v in t.items())


# ------------------------------------------------------------- the curriculum


@dataclass(frozen=True)
class SpeedStage:
    """One curriculum cell: which target indices, whether arcs, whether stopping.

    A stage only owns *indices*; how long the ladder is belongs to the course
    (``SpeedCourse``) or to the reference ladder (``SPEED_TARGETS_MPS``). The
    upper bound is therefore checked by ``check_stages`` where the ladder is
    known, not here - hard-coding the reference length here rejected valid
    stages on a measured 12-level ladder.
    """

    name: str
    kind: str                     # "speed" advances the frontier, "skill" mixes it
    levels: tuple[int, ...]       # indices into the ladder this stage is used with
    curvature: bool = False
    stop: bool = False

    def __post_init__(self) -> None:
        if not self.levels:
            raise ValueError("a stage must sample at least one level")
        if sorted(set(self.levels)) != sorted(self.levels):
            raise ValueError("levels must be unique")
        for i in self.levels:
            if not 0 <= i:
                raise ValueError(f"level {i} is negative")
        if self.kind not in ("speed", "skill"):
            raise ValueError(f"unknown stage kind {self.kind!r}")

    @property
    def headline_level(self) -> int:
        """Highest ladder index this stage samples."""
        return int(max(self.levels))

    def headline_mps(self, ladder=SPEED_TARGETS_MPS) -> float:
        """Physical speed of the headline level on the given ladder."""
        check_stages((self,), len(ladder))
        return float(ladder[self.headline_level])

    def describe(self, ladder=SPEED_TARGETS_MPS) -> dict:
        check_stages((self,), len(ladder))
        return dict(name=self.name, kind=self.kind, curvature=self.curvature,
                    stop=self.stop, levels=list(self.levels),
                    targets=[float(ladder[i]) for i in self.levels],
                    headline_level=self.headline_level,
                    headline_mps=float(ladder[self.headline_level]))


def check_stages(stages, n_levels: int) -> None:
    """Validate a stage table against the ladder it will be sampled from.

    This is the only place that knows how long the ladder is, so it is the only
    place allowed to reject an index. Raises ``ValueError`` naming the stage.
    """
    n = int(n_levels)
    if n <= 0:
        raise ValueError("the ladder must have at least one level")
    names = set()
    for stage in stages:
        if stage.name in names:
            raise ValueError(f"duplicate stage name {stage.name!r}")
        names.add(stage.name)
        if not stage.levels:
            raise ValueError(f"stage {stage.name!r} is empty")
        if sorted(set(stage.levels)) != sorted(stage.levels):
            raise ValueError(f"stage {stage.name!r} repeats a level")
        for level in stage.levels:
            if not 0 <= int(level) < n:
                raise ValueError(f"stage {stage.name!r}: level {level} "
                                 f"outside a {n}-level ladder")


# Speed stages walk the frontier 0.15 -> 2.20 m/s and keep sampling everything
# behind it; skill stages re-use the frontier at a curvature / stopping task.
STAGES = (
    SpeedStage("creep", "speed", (0,)),
    SpeedStage("walk", "speed", (0, 1)),
    SpeedStage("cruise", "speed", (0, 1, 2, 3)),
    SpeedStage("brisk", "speed", (0, 2, 3, 4)),
    SpeedStage("fast", "speed", (1, 3, 4, 5, 6)),
    SpeedStage("sprint", "speed", (2, 4, 6, 7, 8)),
    SpeedStage("curve", "skill", (1, 2, 3, 4), curvature=True),
    SpeedStage("stop", "skill", (3, 4, 5), stop=True),
    SpeedStage("unity", "skill", tuple(range(len(SPEED_TARGETS_MPS))),
               curvature=True, stop=True),
)
check_stages(STAGES, len(SPEED_TARGETS_MPS))


def stage_names() -> list[str]:
    return [s.name for s in STAGES]


def stage_spec(stage) -> SpeedStage:
    """Accept a name, an index or a SpeedStage."""
    if isinstance(stage, SpeedStage):
        return stage
    if isinstance(stage, int):
        if not 0 <= stage < len(STAGES):
            raise KeyError(f"stage index {stage} outside 0..{len(STAGES) - 1}")
        return STAGES[stage]
    for s in STAGES:
        if s.name == stage:
            return s
    raise KeyError(f"unknown stage {stage!r}, expected one of {stage_names()}")


def allocate(mix: list[float], n: int) -> list[int]:
    """Largest-remainder allocation: exact mixture, no sampling noise."""
    if n <= 0:
        raise ValueError("n must be positive")
    total = float(sum(mix))
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"mixture must sum to 1, got {total}")
    if any(m < 0.0 for m in mix):
        raise ValueError("mixture cannot be negative")
    raw = [m * n for m in mix]
    counts = [int(math.floor(v)) for v in raw]
    order = sorted(range(len(mix)), key=lambda i: (raw[i] - counts[i], mix[i]), reverse=True)
    for i in order[: n - sum(counts)]:
        counts[i] += 1
    if sum(counts) != n:
        raise RuntimeError("largest-remainder allocation failed")
    return counts


def stage_mix(stage, n_levels: int | None = None) -> list[float]:
    """Weights over a ladder for one stage; earlier speeds stay in.

    ``n_levels`` is the ladder length when it is not the reference 9 levels
    (``SpeedCourse`` passes its own count).
    """
    spec = stage_spec(stage)
    size = len(SPEED_TARGETS_MPS) if n_levels is None else int(n_levels)
    if size <= 0:
        raise ValueError("the ladder must have at least one level")
    share = 1.0 / len(spec.levels)
    w = [0.0] * size
    for i in spec.levels:
        if not 0 <= i < size:
            raise ValueError(f"level {i} outside a {size}-level ladder")
        w[i] = share
    return w


def stage_weights(current: int, decay: float = 0.55,
                  total: int | None = None) -> list[float]:
    """Mix over stages up to ``current``: the frontier leads, history stays in.

    Earlier stages are never dropped (every weight stays positive), which is the
    stage-retention half of the contract; ``next_stage`` is the advancement half.
    """
    if current < 0:
        raise ValueError("current stage cannot be negative")
    if not 0.0 < decay <= 1.0:
        raise ValueError("decay must be in (0, 1]")
    total = len(STAGES) if total is None else int(total)
    if current >= total:
        raise ValueError("current stage outside the ladder")
    raw = [decay ** (current - i) for i in range(current + 1)]
    norm = sum(raw)
    return [v / norm for v in raw] + [0.0] * (total - current - 1)


# ------------------------------------------------- real-data course interface

SPEED_STAGE_NAMES = ("creep", "walk", "cruise", "brisk", "fast", "sprint")
COURSE_FRACTIONS = (0.0, 0.18, 0.36, 0.55, 0.75, 1.0)


def course_stages(n_levels: int) -> tuple[SpeedStage, ...]:
    """Stage table for a ladder of ``n_levels`` derived targets.

    Same shape as the reference ladder (six speed stages whose frontier advances
    while keeping the previous frontier, plus curve/stop/unity), but generated so
    a measured map with more or fewer separable speeds still gets a valid course.
    """
    n = int(n_levels)
    if n < 2:
        raise ValueError("a course needs at least two levels")
    marks: list[int] = []
    for fraction in COURSE_FRACTIONS:
        m = min(max(int(round(fraction * (n - 1))), 0), n - 1)
        if not marks or m > marks[-1]:
            marks.append(m)
    if marks[-1] != n - 1:
        marks.append(n - 1)
    stages: list[SpeedStage] = []
    for i, m in enumerate(marks):
        if i == 0:
            levels = (0,)
        else:
            prev = marks[i - 1]
            levels = tuple(sorted({prev, m, (prev + m) // 2}))
        stages.append(SpeedStage(SPEED_STAGE_NAMES[i], "speed", levels))
    middle = max(0, int(round(0.40 * (n - 1))))
    curve = tuple(range(max(0, middle - 1), min(n, middle + 2)))
    if len(curve) < 2:
        curve = (0, n - 1)
    upper = max(0, int(round(0.60 * (n - 1))))
    stop = tuple(range(upper, min(n, upper + 2)))
    if len(stop) < 2:
        stop = (max(0, n - 2), n - 1)
    stages.append(SpeedStage("curve", "skill", curve, curvature=True))
    stages.append(SpeedStage("stop", "skill", stop, stop=True))
    stages.append(SpeedStage("unity", "skill", tuple(range(n)),
                             curvature=True, stop=True))
    speed = [s for s in stages if s.kind == "speed"]
    if not speed or max(speed[-1].levels) != n - 1:
        raise RuntimeError("the last speed stage must reach the top level")
    check_stages(stages, n)
    return tuple(stages)


@dataclass
class SpeedCourse:
    """A speed ladder and stage table derived from one DriveSpeed map.

    Use ``SpeedCourse.from_model(measured_map)`` in the real pipeline: only
    targets this robot can actually reach, separated by at least ``min_gap`` in
    drive, are kept. The placeholder map is refused unless the caller explicitly
    opts in for a shape check.
    """

    targets: tuple
    drives: torch.Tensor
    stages: tuple
    model: DriveSpeed
    source: str
    verified: bool

    def __post_init__(self) -> None:
        # A directly built course must satisfy the same invariant as a derived
        # one: every stage index lives inside this course's ladder.
        if len(self.targets) < 2:
            raise ValueError("a course needs at least two targets")
        check_stages(self.stages, len(self.targets))

    @property
    def level_count(self) -> int:
        return len(self.targets)

    @property
    def top_mps(self) -> float:
        return float(self.targets[-1])

    def stage_names(self) -> list[str]:
        return [s.name for s in self.stages]

    def stage(self, name) -> SpeedStage:
        if isinstance(name, int):
            return self.stages[name]
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(f"unknown stage {name!r}, expected one of {self.stage_names()}")

    def stage_mix(self, stage) -> list[float]:
        return stage_mix(self.stage(stage), self.level_count)

    def make_plan(self, n: int, stage, device, episode: int = 0) -> Plan:
        return _build_plan(self.targets, self.stage(stage), n, device, episode)

    def report(self) -> EncodedLevels:
        return encode_levels(self.model, self.targets,
                             allow_placeholder=not self.verified)

    def describe(self) -> dict:
        return dict(source=self.source, verified=self.verified,
                    targets=list(self.targets), drives=self.drives.tolist(),
                    level_count=self.level_count, top_mps=self.top_mps,
                    stages=[s.describe(self.targets) for s in self.stages])

    @classmethod
    def from_model(cls, model: "DriveSpeed", targets=None,
                   min_mps: float = MIN_CRUISE_MPS,
                   max_mps: float | None = None, count: int = 9,
                   min_gap: float = MIN_DRIVE_GAP,
                   allow_placeholder: bool = False) -> "SpeedCourse":
        """Derive the ladder from the map, or validate explicit targets on it."""
        if not isinstance(model, DriveSpeed):
            raise TypeError("model must be a DriveSpeed")
        if not model.verified and not allow_placeholder:
            raise UnmeasuredSpeedMap(
                "SpeedCourse.from_model refuses an unmeasured map; calibrate "
                "drive->speed first or pass allow_placeholder=True: " + model.source)
        if targets is None:
            hi = model.max_speed if max_mps is None else min(float(max_mps), model.max_speed)
            hi = min(hi, TOP_TARGET_MPS)
            lo = float(min_mps)
            if hi <= lo:
                raise ValueError(f"the map tops out at {hi:.3f} m/s, at or below "
                                 f"the slowest target {lo:.3f}")
            cand = torch.logspace(math.log(lo), math.log(hi), max(2, int(count))).tolist()
            accepted: list[float] = []
            last_u = None
            for v in cand:
                probe = torch.tensor([v], dtype=torch.float32)
                u = float(model.drive(probe).flatten()[0])
                back = float(model.speed(torch.tensor([u])).flatten()[0])
                if abs(back - v) > ROUNDTRIP_TOL:
                    continue
                if last_u is not None and u - last_u < float(min_gap):
                    continue
                accepted.append(float(v))
                last_u = u
            if len(accepted) < 2:
                raise ValueError("this map holds fewer than two separable speeds; "
                                 "recalibrate before building a course")
            targets = tuple(accepted)
        else:
            targets = tuple(float(v) for v in targets)
            if len(targets) < 2:
                raise ValueError("a course needs at least two targets")
            if any(b <= a for a, b in zip(targets, targets[1:])):
                raise ValueError("targets must strictly increase")
            for v in targets:
                if not bool(model.reachable(torch.tensor([v], dtype=torch.float32))):
                    raise ValueError(f"target {v:.3f} m/s is above this map's "
                                     f"{model.max_speed:.3f} m/s")
        report = encode_levels(model, targets, allow_placeholder=allow_placeholder)
        if not report.unique:
            raise ValueError(f"ladder is not uniquely encodable on this map: "
                             f"{report.describe()}")
        drives = model.drive(torch.tensor(targets, dtype=torch.float32))
        return cls(targets=tuple(targets), drives=drives,
                   stages=course_stages(len(targets)), model=model,
                   source=model.source, verified=model.verified)


# ------------------------------------------------------------- pass criteria


class SpeedTracker:
    """Per-environment episode accumulators and the objective pass/fail verdict.

    Pass needs a continuous in-band hold at the *physical* target, no overspeed
    spree, no stall spree, bounded wheel slip, and - for stop episodes - a real
    standstill hold. Falls always fail; a timeout never does.
    """

    def __init__(self, n: int, device=None, hold_s: float = 0.8,
                 stop_hold_s: float = 1.0, slip_limit: float = 0.30,
                 overspeed_frac: float = 0.10, stall_frac: float = 0.02,
                 hold_band: float = 0.05, band_slope: float = 0.05,
                 band_max: float = 0.15):
        self.n = int(n)
        if self.n <= 0:
            raise ValueError("n must be positive")
        self.device = device
        self.hold_s = float(hold_s)
        self.stop_hold_s = float(stop_hold_s)
        self.slip_limit = float(slip_limit)
        self.overspeed_frac = float(overspeed_frac)
        self.stall_frac = float(stall_frac)
        self.hold_band = float(hold_band)
        self.band_slope = float(band_slope)
        self.band_max = float(band_max)
        self.reset()

    def _zeros(self, dtype=torch.float32) -> torch.Tensor:
        return torch.zeros(self.n, dtype=dtype, device=self.device)

    def reset(self, ids=None) -> None:
        """Zero all accumulators, or only the listed environments (local reset)."""
        if ids is None:
            self.run_hold = self._zeros()
            self.best_hold = self._zeros()
            self.in_band_steps = self._zeros()
            self.overspeed_steps = self._zeros()
            self.stall_steps = self._zeros()
            self.slip_sum = self._zeros()
            self.slip_time = self._zeros()
            self.stop_run = self._zeros()
            self.best_stop = self._zeros()
            self.has_brake = self._zeros(torch.bool)
            self.fallen_ever = self._zeros(torch.bool)
            self.steps = 0
            return
        for name in ("run_hold", "best_hold", "in_band_steps", "overspeed_steps",
                     "stall_steps", "slip_sum", "slip_time", "stop_run", "best_stop"):
            getattr(self, name)[ids] = 0.0
        self.has_brake[ids] = False
        self.fallen_ever[ids] = False

    def update(self, *, v: torch.Tensor, target: torch.Tensor, drive: torch.Tensor,
               drive_ref: torch.Tensor, brake: torch.Tensor | None = None,
               stop_ref: torch.Tensor | None = None,
               wheel: torch.Tensor | None = None,
               fallen: torch.Tensor | None = None, dt: float = DT) -> None:
        if dt <= 0:
            raise ValueError("dt must be positive")
        v = torch.as_tensor(v, dtype=torch.float32, device=self.device)
        target = torch.as_tensor(target, dtype=torch.float32, device=self.device)
        drive = torch.as_tensor(drive, dtype=torch.float32, device=self.device)
        drive_ref = torch.as_tensor(drive_ref, dtype=torch.float32, device=self.device)
        if brake is None:
            brake = self._zeros(torch.bool)
        if stop_ref is None:
            stop_ref = self._zeros()
        brake = torch.as_tensor(brake, dtype=torch.bool, device=self.device)
        stop_ref = torch.as_tensor(stop_ref, dtype=torch.float32, device=self.device)
        band = (self.hold_band + self.band_slope * target).clamp(max=self.band_max)
        cruise = (~brake) & (target > NOT_MOVING)
        in_band = cruise & ((v - target).abs() <= band)
        self.run_hold = torch.where(in_band, self.run_hold + dt, torch.zeros_like(v))
        self.best_hold = torch.maximum(self.best_hold, self.run_hold)
        self.in_band_steps = self.in_band_steps + in_band.to(torch.float32)
        self.overspeed_steps = self.overspeed_steps + (
            cruise & (v > target + 2.0 * band)).to(torch.float32)
        thr = (STALL_PUSH_FRAC * drive_ref.clamp_min(0.0)).clamp_min(STALL_MIN_DRIVE)
        self.stall_steps = self.stall_steps + (
            cruise & (drive >= thr) & (v < STALL_MPS)).to(torch.float32)
        if wheel is not None:
            wheel = torch.as_tensor(wheel, dtype=torch.float32, device=self.device)
            err = (wheel - v).abs()
            slip = ((err - SLIP_DEADBAND).clamp_min(0.0) / SLIP_SCALE).clamp(0.0, 1.0)
            active = (cruise | brake).to(torch.float32)
            self.slip_sum = self.slip_sum + slip * active * dt
        self.slip_time = self.slip_time + dt
        hold = brake & (stop_ref <= STOP_MPS)
        self.has_brake = self.has_brake | brake
        self.stop_run = torch.where(hold & (v <= 2.0 * STOP_MPS),
                                    self.stop_run + dt, torch.zeros_like(v))
        self.best_stop = torch.maximum(self.best_stop, self.stop_run)
        if fallen is not None:
            self.fallen_ever = self.fallen_ever | torch.as_tensor(
                fallen, dtype=torch.bool, device=self.device)
        self.steps += 1

    def verdict(self) -> dict:
        steps = max(self.steps, 1)
        slip_mean = torch.where(self.slip_time > 0.0,
                                self.slip_sum / self.slip_time.clamp_min(1e-6),
                                torch.zeros_like(self.slip_sum))
        overspeed = self.overspeed_steps / steps
        stall = self.stall_steps / steps
        hold_ok = self.best_hold >= self.hold_s
        speed_ok = (hold_ok & (overspeed <= self.overspeed_frac)
                    & (stall <= self.stall_frac) & (slip_mean <= self.slip_limit))
        stop_ok = (~self.has_brake) | (self.best_stop >= self.stop_hold_s)
        return dict(passed=speed_ok & stop_ok & (~self.fallen_ever),
                    hold_ok=hold_ok, speed_ok=speed_ok, stop_ok=stop_ok,
                    best_hold_s=self.best_hold.clone(),
                    best_stop_s=self.best_stop.clone(),
                    overspeed_frac=overspeed, stall_frac=stall, slip_mean=slip_mean,
                    in_band_frac=self.in_band_steps / steps)

    def reasons(self) -> list[str]:
        """Which criteria any environment failed; empty means an honest pass."""
        v = self.verdict()
        out = []
        if not bool(v["hold_ok"].all()):
            out.append("hold")
        if not bool(v["stop_ok"].all()):
            out.append("stop")
        if bool((v["overspeed_frac"] > self.overspeed_frac).any()):
            out.append("overspeed")
        if bool((v["stall_frac"] > self.stall_frac).any()):
            out.append("stall")
        if bool((v["slip_mean"] > self.slip_limit).any()):
            out.append("slip")
        if bool(self.fallen_ever.any()):
            out.append("fall")
        return out


class Progress:
    """Rolling pass-rate window and the advancement decision.

    One ``observe`` per finished batch: the fraction of environments that passed
    plus how many fell. ``ready`` requires a full window (or ``min_episodes``) and
    a rate above ``min_rate`` with no more than ``max_falls`` in the window.
    Advancement is monotone and never leaves the ladder; retention is handled by
    ``stage_weights``, which keeps every earlier stage in the mix.
    """

    def __init__(self, window: int = 10, min_rate: float = 0.8,
                 min_episodes: int | None = None, max_falls: int = 0):
        self.window = int(window)
        if self.window <= 0:
            raise ValueError("window must be positive")
        self.min_rate = float(min_rate)
        need = self.window if min_episodes is None else int(min_episodes)
        self.min_episodes = max(1, min(need, self.window))
        self.max_falls = int(max_falls)
        self.rates = [0.0] * self.window
        self.falls = [0] * self.window
        self.filled = 0
        self.pos = 0

    def observe(self, passed, fallen=None) -> float:
        p = torch.as_tensor(passed, dtype=torch.float32).flatten()
        rate = float(p.mean()) if p.numel() else 0.0
        f = 0
        if fallen is not None:
            f = int(torch.as_tensor(fallen).flatten().sum())
        self.rates[self.pos] = rate
        self.falls[self.pos] = f
        self.pos = (self.pos + 1) % self.window
        self.filled = min(self.filled + 1, self.window)
        return rate

    def pass_rate(self) -> float:
        return sum(self.rates) / self.filled if self.filled else 0.0

    def falls_in_window(self) -> int:
        return sum(self.falls)

    def ready(self, min_rate: float | None = None,
              min_episodes: int | None = None,
              max_falls: int | None = None) -> bool:
        rate = self.min_rate if min_rate is None else float(min_rate)
        need = self.min_episodes if min_episodes is None else int(min_episodes)
        falls = self.max_falls if max_falls is None else int(max_falls)
        if self.filled < need:
            return False
        if self.falls_in_window() > falls:
            return False
        return self.pass_rate() >= rate

    def next_stage(self, current: int, total: int, **kw) -> int:
        """Advance at most one stage, only when ready, and never past the end."""
        total = int(total)
        if total <= 0:
            raise ValueError("total must be positive")
        current = int(current)
        if current < 0:
            raise ValueError("current cannot be negative")
        if self.ready(**kw) and current + 1 < total:
            return current + 1
        return min(current, total - 1)

    def reset(self) -> None:
        self.rates = [0.0] * self.window
        self.falls = [0] * self.window
        self.filled = 0
        self.pos = 0


__all__ = [
    "OBS_DIM", "CMD_SLICE", "COMMAND_DIM", "DT", "EPISODE_S", "DRIVE_MAX",
    "ERROR_CLIP", "G", "DEFAULT_MU", "FRICTION_RESERVE", "MIN_CRUISE_MPS",
    "A_STOP", "STOP_MARGIN_M", "STOP_HOLD_S", "SPEED_TARGETS_MPS",
    "TOP_TARGET_MPS", "MIN_DRIVE_GAP", "ROUNDTRIP_TOL", "WEIGHTS", "STAGES",
    "SPEED_STAGE_NAMES", "DragModel", "DriveSpeed", "EncodedLevels",
    "UnmeasuredSpeedMap", "SpeedStage", "SpeedCourse", "SpeedTracker",
    "Progress", "Batch", "Plan", "State", "wrap", "quality", "check_obs",
    "command_view", "cmd3", "decode_speed", "placeholder_speed",
    "curvature_limit", "stop_timeline", "encode_levels", "make_plan",
    "forced_plan", "evaluate", "terms", "reward", "flags", "slip_value",
    "stall_value", "overspeed_value", "corner_value", "overdrive_value",
    "allocate", "stage_mix", "stage_names", "stage_spec", "stage_weights",
    "course_stages", "check_stages",
]
