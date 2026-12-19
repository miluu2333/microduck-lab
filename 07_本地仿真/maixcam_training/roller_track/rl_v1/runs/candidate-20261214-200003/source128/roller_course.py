"""Deterministic roller course: mode mixture, drive/speed reference, heading profiles.

Pure tensor maths - no mjlab, no simulator, no I/O beyond reading course.json and
an optional measured drive->speed map. The training env, the evaluator and the
unit tests all call these functions, so the command a policy sees while it is
being graded is the same function it saw during training.

Command contract (obs[48:51]):
    [drive, 0, clip(wrap(target_yaw - yaw), -0.5, 0.5)]  left positive, radians.
    drive > 0 propel, drive < 0 roll backwards (NOT a brake).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
COURSE_PATH = HERE / "course.json"
SPEED_MAP_PATH = HERE / "drive_speed_map.json"

MODES = ("stand", "straight", "accelerate", "coast", "heading", "track")
PROFILES = ("step", "reverse", "ramp", "sine", "s_curve")

DT = 0.02                 # control period, must match course.json dt_s
STEP_HOLD_S = 2.0         # straight glide before the heading task starts
COAST_ONSET_S = 2.0       # drive starts ramping to zero here
REVERSE_PERIOD_S = 1.5    # +A / -A alternation period for the reverse profile
S_CURVE_PERIOD_S = 2.0    # one full left-right triangle
RAMP_RISE_S = 1.0         # ramp profile reaches full amplitude here
DRIVE_RAMP_S = 0.5        # push ramp for straight / heading / coast
ACCEL_RAMP_S = 1.5        # slower push ramp for the accelerate mode
TRACK_PREVIEW_M = 0.6     # look-ahead used to turn cross-track into a heading
WRAP_TOL = 1e-9


def wrap(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(x), torch.cos(x))


_course_cache: dict | None = None
_speed_map_cache: dict = {}


def speed_map(device=None) -> DriveSpeedMap:
    """Cached per-device map: evaluate() runs at 50 Hz, it must not touch disk."""
    key = str(device)
    if key not in _speed_map_cache:
        _speed_map_cache[key] = DriveSpeedMap.from_files(device=device)
    return _speed_map_cache[key]


def course() -> dict:
    global _course_cache
    if _course_cache is None:
        _course_cache = json.loads(COURSE_PATH.read_text(encoding="utf-8"))
        check_course(_course_cache)
    return _course_cache


def check_course(c: dict) -> None:
    """Fail loudly on an internally inconsistent course.json."""
    modes = c["modes"]
    assert tuple(modes) == MODES, modes
    assert tuple(c["profiles"]) == PROFILES, c["profiles"]
    assert c["obs"] == 61 and c["actions"] == 14
    assert c["dt_s"] == DT, c["dt_s"]
    assert c["hardware_approved"] is False, "hardware approval must stay false"
    assert abs(c["action_scale"] - 0.8) < 1e-9
    assert len(c["drive_levels"]) == len(c["initial_speed_targets_mps"])
    for stage in c["stages"]:
        mix = stage["mix"]
        assert len(mix) == len(modes), stage
        assert abs(sum(mix) - 1.0) < 1e-9, stage
    levels = c["drive_levels"]
    assert all(b > a for a, b in zip(levels, levels[1:])), "drive levels must increase"
    speeds = c["initial_speed_targets_mps"]
    assert all(b > a for a, b in zip(speeds, speeds[1:])), "speed targets must increase"


def stage_names() -> list[str]:
    return [s["name"] for s in course()["stages"]]


def stage_mix(stage: str | int) -> list[float]:
    stages = course()["stages"]
    if isinstance(stage, int):
        stage = stages[stage]["name"]
    for s in stages:
        if s["name"] == stage:
            return list(s["mix"])
    raise KeyError(f"unknown stage {stage!r}, expected one of {stage_names()}")


def stage_index(stage: str) -> int:
    return stage_names().index(stage)


def allocate(mix: list[float], n: int) -> list[int]:
    """Largest-remainder allocation: exact mixture, no sampling noise.

    A multinomial draw could, with 64 envs and a 5 % mode, hand out zero samples
    of that mode; the smoke run is required to actually cover both turn
    directions, so the counts are allocated deterministically instead.
    """
    total = sum(mix)
    assert abs(total - 1.0) < 1e-9, mix
    raw = [m * n for m in mix]
    counts = [int(math.floor(v)) for v in raw]
    order = sorted(range(len(mix)), key=lambda i: (raw[i] - counts[i], mix[i]), reverse=True)
    for i in order[: n - sum(counts)]:
        counts[i] += 1
    assert sum(counts) == n
    return counts


class DriveSpeedMap:
    """Drive command -> steady planar speed (m/s).

    course.json ships four (drive, speed) pairs that are explicitly only a
    starting assumption; `calibrate_drive.py` measures the real pairs in the
    simulator and writes drive_speed_map.json, which then wins. Anything not
    measured is reported as unverified by `describe()` instead of being passed
    off as a physical reference.
    """

    def __init__(self, levels: torch.Tensor, speeds: torch.Tensor, source: str, verified: bool):
        self.levels = levels
        self.speeds = speeds
        self.source = source
        self.verified = verified

    @classmethod
    def from_files(cls, device=None, path: Path = SPEED_MAP_PATH) -> "DriveSpeedMap":
        c = course()
        source = "course.json initial_speed_targets_mps (starting assumption, not measured)"
        verified = False
        levels = c["drive_levels"]
        speeds = c["initial_speed_targets_mps"]
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            pts = sorted((float(p[0]), float(p[1])) for p in data["points"])
            levels = [p[0] for p in pts]
            speeds = [p[1] for p in pts]
            source = data.get("source", str(path.name))
            verified = bool(data.get("verified", False))
        if levels[0] > 0.0:  # a zero push must mean a zero reference
            levels = [0.0] + list(levels)
            speeds = [0.0] + list(speeds)
        assert all(b > a for a, b in zip(levels, levels[1:])), f"duplicate drive levels: {levels}"
        t = dict(dtype=torch.float32, device=device)
        return cls(torch.tensor(levels, **t), torch.tensor(speeds, **t), source, verified)

    def describe(self) -> dict:
        return dict(source=self.source, verified=self.verified,
                    levels=self.levels.tolist(), speeds=self.speeds.tolist())

    def speed(self, drive: torch.Tensor) -> torch.Tensor:
        """Interpolate on |drive|; outside the table it clamps."""
        mag = drive.abs().clamp(max=float(self.levels[-1]))
        lo = torch.clamp(torch.searchsorted(self.levels, mag.contiguous(), right=True) - 1,
                         0, len(self.levels) - 2)
        x0 = self.levels[lo]
        x1 = self.levels[lo + 1]
        y0 = self.speeds[lo]
        y1 = self.speeds[lo + 1]
        w = ((mag - x0) / (x1 - x0)).clamp(0, 1)
        return y0 + (y1 - y0) * w


def path_geometry(x: torch.Tensor, y: torch.Tensor, radius: torch.Tensor):
    """Cross-track offset (m, left positive) and path tangent for a circle.

    radius == 0 is a straight line along +x through the episode origin; the arc
    is tangent to +x at that origin. Identical to vision.offset() so the truth
    task and the camera task describe the same road.
    """
    straight = radius == 0
    safe = torch.where(straight, torch.ones_like(radius), radius)
    r = safe
    rho = (r.abs() - torch.hypot(x, y - r)) * torch.sign(r)
    offset = torch.where(straight, y, rho)
    left = torch.atan2(x, r - y)
    right = -torch.atan2(x, y + r.abs())
    tangent = torch.where(straight, torch.zeros_like(x), torch.where(r > 0, left, right))
    return offset, wrap(tangent)


@dataclass
class Plan:
    """Per-environment episode plan. All fields are [N] tensors."""

    mode: torch.Tensor            # long, index into MODES
    level: torch.Tensor           # drive magnitude, >= 0
    t_hold: torch.Tensor          # s of straight glide before the task starts
    profile: torch.Tensor         # long, index into PROFILES
    amplitude: torch.Tensor       # rad, >= 0
    sign: torch.Tensor            # +-1, applies to step / ramp
    hz: torch.Tensor              # sine / S-curve frequency
    radius: torch.Tensor          # m, 0 = straight

    @property
    def n(self) -> int:
        return int(self.mode.numel())

    @property
    def device(self):
        return self.mode.device

    def index(self, name: str) -> torch.Tensor:
        return self.mode == MODES.index(name)

    def select(self, ids) -> "Plan":
        return Plan(**{k: v[ids] for k, v in vars(self).items()})

    def copy_from(self, other: "Plan", ids) -> None:
        """Copy environment `ids` of this plan from `other`.

        `other` may be a full-size plan or one built for exactly len(ids) envs.
        """
        for k, v in vars(self).items():
            src = other.__dict__[k]
            v[ids] = src if src.numel() == len(ids) else src[ids]


def make_plan(n: int, stage: str, device, episode: int = 0, seed: int | None = None) -> Plan:
    """Allocate `n` episodes of `stage` with deterministic, balanced coverage.

    Coverage rules (deliberately not random):
      * mode counts follow the stage mixture exactly (largest remainder);
      * every mode block cycles through all profiles / amplitudes / drive levels,
        so both turn directions and both signs of every step appear whenever the
        block has at least two members.
    """
    c = course()
    mix = stage_mix(stage)
    counts = allocate(mix, n)
    modes = []
    for i, k in enumerate(counts):
        modes += [i] * k
    # Interleave so neighbouring envs differ (a block of identical envs makes a
    # reset-order artefact look like a learning signal).
    order = sorted(range(n), key=lambda i: (i % max(n // len(MODES), 1), i))
    modes = [modes[i] for i in order]

    t = dict(dtype=torch.float32, device=device)
    i64 = dict(dtype=torch.long, device=device)
    levels = c["drive_levels"]
    mags = c["step_deg_abs"]
    hzs = c["wave_hz"]
    radii = c["radius_m"]
    prof = torch.zeros(n, **i64)
    amp = torch.zeros(n, **t)
    sign = torch.ones(n, **t)
    hz = torch.zeros(n, **t)
    radius = torch.zeros(n, **t)
    level = torch.zeros(n, **t)
    t_hold = torch.zeros(n, **t)
    for i in range(n):
        k = i + episode
        prof[i] = k % len(PROFILES)
        amp[i] = math.radians(mags[k % len(mags)])
        sign[i] = 1.0 if (k % 2 == 0) else -1.0
        hz[i] = hzs[k % len(hzs)]
        j = k // len(radii)
        # one third straight, otherwise an arc whose direction alternates
        radius[i] = 0.0 if j % 3 == 0 else radii[k % len(radii)] * (1.0 if j % 2 else -1.0)
        level[i] = levels[k % len(levels)]
    mode = torch.tensor(modes, **i64)
    t_hold = torch.where((mode == MODES.index("heading")) | (mode == MODES.index("track")),
                         torch.full_like(t_hold, STEP_HOLD_S), torch.zeros_like(t_hold))
    return Plan(mode=mode, level=level, t_hold=t_hold, profile=prof, amplitude=amp,
                sign=sign, hz=hz, radius=radius)


def drive(plan: Plan, t: torch.Tensor) -> torch.Tensor:
    """Push magnitude at episode time t (s). Ramps, and a coast ramp to zero."""
    ramp = torch.where(plan.index("accelerate"),
                       torch.full_like(t, ACCEL_RAMP_S), torch.full_like(t, DRIVE_RAMP_S))
    base = plan.level * (t / ramp).clamp(0, 1)
    down = (1.0 - ((t - COAST_ONSET_S) / DRIVE_RAMP_S).clamp(0, 1))
    coast = base * down
    out = torch.where(plan.index("coast"), coast, base)
    return torch.where(plan.index("stand"), torch.zeros_like(out), out)


def braking(plan: Plan, t: torch.Tensor) -> torch.Tensor:
    """True from the start of the coast deceleration through the stop hold."""
    return plan.index("coast") & (t >= COAST_ONSET_S)


def _profile(plan: Plan, tau: torch.Tensor, dt: float):
    """Signed heading target (rad), its analytic derivative and a step flag."""
    amp, sign, hz = plan.amplitude, plan.sign, plan.hz
    two_pi = 2.0 * math.pi
    out = torch.zeros_like(tau)
    rate = torch.zeros_like(tau)
    jump = torch.zeros_like(tau, dtype=torch.bool)

    # step: one jump at tau = 0, then held
    m = plan.profile == 0
    out = torch.where(m, sign * amp, out)
    jump |= m & (tau < dt)
    # reverse: +A / -A alternating, a jump every REVERSE_PERIOD_S
    m = plan.profile == 1
    q = torch.floor(tau / REVERSE_PERIOD_S)
    alt = torch.where(torch.remainder(q, 2.0) < 0.5, sign * amp, -sign * amp)
    out = torch.where(m, alt, out)
    q_prev = torch.floor((tau - dt).clamp_min(0.0) / REVERSE_PERIOD_S)
    jump |= m & (q != q_prev)
    # ramp: slew to +A over RAMP_RISE_S then hold; constant slope is not a jump
    m = plan.profile == 2
    out = torch.where(m, sign * amp * (tau / RAMP_RISE_S).clamp(0, 1), out)
    rate = torch.where(m & (tau < RAMP_RISE_S), sign * amp / RAMP_RISE_S, rate)
    jump |= m & (tau < dt)  # slope onset: a corner, not a step
    # sine: smooth, never discontinuous
    m = plan.profile == 3
    ph = two_pi * hz * tau
    out = torch.where(m, sign * amp * torch.sin(ph), out)
    rate = torch.where(m, sign * amp * two_pi * hz * torch.cos(ph), rate)
    # s_curve: triangle wave (alternating constant-curvature arcs), corners flagged
    m = plan.profile == 4
    tri = (2.0 / math.pi) * torch.asin(torch.sin(two_pi * hz * tau).clamp(-1, 1))
    out = torch.where(m, sign * amp * tri, out)
    cos = torch.cos(two_pi * hz * tau)
    rate = torch.where(m & (cos.abs() > 0.1), sign * amp * 4.0 * hz * torch.sign(cos), rate)
    jump |= m & (cos.abs() <= 0.1)
    return out, rate, jump


@dataclass
class State:
    """What the plan needs to know about the robot right now."""

    t: torch.Tensor               # s since episode start
    v0: torch.Tensor              # planar speed captured at the decel onset
    x: torch.Tensor
    y: torch.Tensor
    yaw: torch.Tensor
    reacquired: torch.Tensor | None = None   # bool, vision re-acquired


def forced_plan(n: int, device, mode: str = "stand", profile: str = "step",
                amp_deg: float = 0.0, sign: float = 1.0, hz: float = 0.3,
                radius: float = 0.0, level: float = 0.5) -> Plan:
    """One exact cell replicated n times (evaluator / integration tests)."""
    t = dict(dtype=torch.float32, device=device)
    i64 = dict(dtype=torch.long, device=device)
    md = torch.full((n,), MODES.index(mode), **i64)
    hold = STEP_HOLD_S if mode in ("heading", "track") else 0.0
    return Plan(mode=md,
                level=torch.full((n,), float(level), **t),
                t_hold=torch.full((n,), hold, **t),
                profile=torch.full((n,), PROFILES.index(profile), **i64),
                amplitude=torch.full((n,), math.radians(float(amp_deg)), **t),
                sign=torch.full((n,), float(sign), **t),
                hz=torch.full((n,), float(hz), **t),
                radius=torch.full((n,), float(radius), **t))


def level_for_speed(target: float, device=None) -> tuple[float, bool]:
    """Smallest drive whose reference table entry reaches `target` m/s."""
    smap = speed_map(device)
    levels = smap.levels.tolist()
    speeds = smap.speeds.tolist()
    if speeds[-1] + 1e-9 < target:
        return levels[-1], False
    for level, speed in zip(levels, speeds):
        if speed >= target:
            return level, True
    return levels[-1], False


def evaluate(plan: Plan, st: State, dt: float = DT) -> dict:
    """Everything the reward, the observation and the metrics need for this step."""
    push = drive(plan, st.t)
    brake = braking(plan, st.t)
    tau = (st.t - plan.t_hold).clamp_min(0.0)
    raw, rate, jump = _profile(plan, tau, dt)

    offset, tangent = path_geometry(st.x, st.y, plan.radius)
    steer = torch.atan2(offset, torch.full_like(offset, TRACK_PREVIEW_M))
    track = plan.index("track")
    heading = plan.index("heading")
    target = torch.where(track, tangent - steer, torch.where(heading,raw,0.))
    yaw_rate_ref = torch.where(heading, rate, torch.zeros_like(rate))
    target = torch.where((st.t < plan.t_hold) & (track | plan.index("heading")),
                         torch.zeros_like(target), target)
    yaw_rate_ref = torch.where((st.t < plan.t_hold) & (track | plan.index("heading")),
                               torch.zeros_like(yaw_rate_ref), yaw_rate_ref)
    error = wrap(target - st.yaw)

    ref = speed_map(st.t.device).speed(push)
    a = course()["max_decel_mps2"]
    decel = (st.v0 - a * (st.t - COAST_ONSET_S).clamp_min(0.0)).clamp_min(0.0)
    ref = torch.where(brake, decel, ref)

    discontinuity = (jump & heading & (st.t >= plan.t_hold)) | (st.t < dt) | ((st.t >= plan.t_hold) & (tau < dt*.5) & (track | heading))
    if st.reacquired is not None:
        discontinuity = discontinuity | st.reacquired
    return dict(drive=push, brake=brake, target=target, error=error,
                yaw_ref_rate=yaw_rate_ref, speed_ref=ref, offset=offset,
                track=track.expand_as(push), discontinuity=discontinuity,
                tangent=tangent)


def coast_budget(v0: torch.Tensor) -> torch.Tensor:
    """Distance budget of a pure slide-to-zero, plus the 5 cm allowance."""
    a = course()["max_decel_mps2"]
    return v0.square() / (2.0 * a) + 0.05
