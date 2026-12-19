"""Pure outer-loop yaw controller for the cascade roller architecture (branch A).

Scope
-----
Pure PyTorch + stdlib: no simulator, no ``mjlab``/``mujoco`` import, no env
state, no GPU requirement.  This module is the CPU-testable outer loop only; it
is NOT yet wired into ``roller_env.py`` (R2-ARCH-03 owns the opt-in
integration) and it does not touch ``course.json``, gates or shared code.

Architecture contract (branch A; D1/D3 signed in
``reports/lead/ARCH_DECISIONS.md``, design in
``reports/team/redteam/CASCADE_ARCH_PLAN.md`` §2/§5.1)
-------------------------------------------------------------------------------
The path/course layer (``roller_course.evaluate``) already provides the target
heading and its analytic rate.  This module turns the heading error into a
yaw-rate command for the inner-loop policy:

* ``e_yaw``       rad, ``wrap(target_yaw - yaw)``, left positive (callers pass
                  ``out["error"]`` from ``roller_course.evaluate`` unchanged).
* ``yaw_rate``    rad/s, measured yaw rate, same sign convention as ``wz``.
* ``yaw_ref_rate`` rad/s, analytic derivative of the target yaw (feed-forward).
* ``wz_cmd``      rad/s, left positive, hard-limited to ``[-wmax, +wmax]``.
* ``dt``          s.
* ``yaw``         rad (left positive); it is not a controller input because
                  ``roller_course`` already converts target/yaw to ``error``
                  with the relative/world convention handled per mode.
* ``target_yaw``  rad; likewise not a controller input (use ``out["error"]``).
  If a world target is needed for logging, define it as
  ``wrap(yaw_world + e_yaw)``; never feed it into the PID as well.

First-version gains (suggested initial values, NOT tuned for the real robot):
``wmax=0.6`` rad/s (board/6.3A compatible), ``kp=2.0`` s^-1, ``ki=0``
(P+FF), ``kd=0.03`` s acting on measured ``yaw_rate``, ``k_ff=1.0``,
``e_clip=0.6`` rad (numeric guard only), ``i_max=0.15`` rad*s.
``ki`` is configurable; when ``ki == 0`` the integrator is bypassed and the
stored integral is held at zero (no hidden state accumulates).

Anti-windup: conditional integration (default; freeze the integrator when the
output is saturated and the error still pushes into the saturation) with an
integral clamp ``|I| <= i_max``.  A tracking back-calculation mode
(``anti_windup="backcalc"``, tracking time ``t_track``) is also provided for
comparison; see the notes for why conditional is the default.

Reset: pass ``reset`` (bool / Tensor) for episode reset, local env reset,
``out["discontinuity"]``, fallen, or vision reacquire.  The reset mask is
per-env; other envs in the batch are untouched.  ``reset`` clears the integral;
the step still uses the current (post-reset) error, as in the design plan.

Derivative kick: ``kd`` acts on measured ``yaw_rate`` only; the code never
differentiates ``e_yaw``, so a target step cannot inject a derivative spike.
Feed-forward covers the known analytic target rate; it is clamped to
``ff_clip`` (default ``wmax``) and the final command is clamped to ``wmax``.

NaN/inf: every input is checked per env.  A non-finite input forces that env's
integral to zero and its output to zero for that step (the fault is reported
in ``YawPidStep.nonfinite``); all outputs and the stored integral are finite.
An intermediate overflow (e.g. extreme finite ``yaw_rate * kd``) is handled the
same way.  Invalid parameters raise ``ValueError`` at construction.

Profile guard (D1, branch A)
----------------------------
``wmax=0.6`` rad/s cannot follow the highest-frequency course profiles (for
example 25 deg @ 0.5 Hz sine needs ~1.37 rad/s).  The guard functions below
only *reject and record* such cells; they never rewrite ``course.json``, the
profiles, or gate thresholds.  Callers (training/eval entry, acceptance table)
must record rejected cells as not verified.  See ``ARCH_CPU_NOTES.md``.

Units summary: angles in rad, rates in rad/s, time in s, ``kp`` in s^-1,
``ki`` in s^-2, ``kd`` in s, integral in rad*s.
"""
from __future__ import annotations

import json
import math
import numbers
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

__all__ = [
    "ANTI_WINDUP_MODES",
    "DT_DEFAULT",
    "E_CLIP_DEFAULT",
    "I_MAX_DEFAULT",
    "KD_DEFAULT",
    "KFF_DEFAULT",
    "KI_DEFAULT",
    "KP_DEFAULT",
    "OBS_WZ_LIMIT",
    "PROFILES",
    "ProfileGuardReport",
    "ProfileGuardResult",
    "RAMP_RISE_S",
    "S_CURVE_RATE_FACTOR",
    "T_TRACK_DEFAULT",
    "WMAX_DEFAULT",
    "YawPidParams",
    "YawPidState",
    "YawPidStep",
    "guard_course",
    "guard_evaluator_heading_cells",
    "guard_profile_cell",
    "profile_peak_rate",
    "to_obs_wz",
    "yaw_pid_step",
]

# --- defaults: branch A / D1 / D3 (see reports/lead/ARCH_DECISIONS.md) --------
DT_DEFAULT = 0.02          # s, must match course.json dt_s
WMAX_DEFAULT = 0.6         # rad/s, board/6.3A-compatible hard limit
KP_DEFAULT = 2.0           # s^-1
KI_DEFAULT = 0.0           # first version: P+FF; I disabled by default
KD_DEFAULT = 0.03          # s (derivative on measured yaw_rate, never on e)
KFF_DEFAULT = 1.0
E_CLIP_DEFAULT = 0.6       # rad, numeric protection only (not an eval gate)
I_MAX_DEFAULT = 0.15       # rad*s, integral clamp
T_TRACK_DEFAULT = 0.1      # s, back-calculation tracking time constant
OBS_WZ_LIMIT = 0.6         # rad/s, obs[50] hard limit (board/6.3A)
ANTI_WINDUP_MODES = ("conditional", "backcalc")

# Heading-profile constants mirrored from roller_course._profile.  The unit
# test cross-checks the analytic peak rates against roller_course._profile
# itself; if that function changes, update these constants and re-run tests.
PROFILES = ("step", "reverse", "ramp", "sine", "s_curve")
WAVE_PROFILES = ("sine", "s_curve")
RAMP_RISE_S = 1.0          # roller_course.RAMP_RISE_S
S_CURVE_RATE_FACTOR = 4.0  # |rate|max = 4 * amp * hz for the triangle wave
COURSE_PATH = Path(__file__).resolve().parent / "course.json"

_UNSET = object()


# --------------------------------------------------------------------------- #
# Parameter validation helpers
# --------------------------------------------------------------------------- #
def _finite_number(
    name: str,
    value: Any,
    *,
    positive: bool = False,
    minimum: float | None = None,
) -> float:
    """Validate one real scalar and return it as float."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return out


# --------------------------------------------------------------------------- #
# Controller parameters / state / step record
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class YawPidParams:
    """Outer-loop controller parameters.  All units are SI (see module docstring).

    ``ff_clip=None`` means "clamp the feed-forward to ``wmax``".
    ``anti_windup`` is ``"conditional"`` (default) or ``"backcalc"``.
    ``t_track`` is only used by ``"backcalc"``.
    """

    dt: float = DT_DEFAULT
    wmax: float = WMAX_DEFAULT
    kp: float = KP_DEFAULT
    ki: float = KI_DEFAULT
    kd: float = KD_DEFAULT
    k_ff: float = KFF_DEFAULT
    e_clip: float = E_CLIP_DEFAULT
    i_max: float = I_MAX_DEFAULT
    ff_clip: float | None = None
    anti_windup: str = "conditional"
    t_track: float = T_TRACK_DEFAULT

    def __post_init__(self) -> None:
        bounded = (
            ("dt", dict(positive=True)),
            ("wmax", dict(positive=True)),
            ("kp", dict(minimum=0.0)),
            ("ki", dict(minimum=0.0)),
            ("kd", dict(minimum=0.0)),
            ("k_ff", dict(minimum=0.0)),
            ("e_clip", dict(positive=True)),
            ("i_max", dict(minimum=0.0)),
            ("t_track", dict(positive=True)),
        )
        for name, opts in bounded:
            object.__setattr__(self, name, _finite_number(name, getattr(self, name), **opts))
        if self.ff_clip is not None:
            object.__setattr__(
                self, "ff_clip", _finite_number("ff_clip", self.ff_clip, minimum=0.0)
            )
        if not isinstance(self.anti_windup, str) or self.anti_windup not in ANTI_WINDUP_MODES:
            raise ValueError(
                f"anti_windup must be one of {ANTI_WINDUP_MODES}, got {self.anti_windup!r}"
            )


@dataclass
class YawPidState:
    """Per-env controller state.

    ``integral`` has shape [N] (or broadcastable to the inputs) and units rad*s.
    The state is never modified in place: ``yaw_pid_step`` returns a new state.
    """

    integral: torch.Tensor

    @classmethod
    def zeros(cls, n: int = 1, *, device=None, dtype=torch.float32) -> "YawPidState":
        return cls(torch.zeros(n, device=device, dtype=dtype))

    def clone(self) -> "YawPidState":
        return YawPidState(self.integral.clone())


@dataclass
class YawPidStep:
    """Record of one outer-loop step (output + logging fields).

    Attributes
    ----------
    wz_cmd : Tensor  clamped yaw-rate command, rad/s, left positive, in [-wmax, wmax].
    wz_unsat : Tensor  pre-clamp command used to derive ``saturated`` (finite).
    state : YawPidState  new state (integral rad*s); do not mutate the old state.
    saturated : Tensor[bool]  ``wz_cmd != wz_unsat`` for the final command.
    frozen : Tensor[bool]  conditional anti-windup held the integral this step.
    reset : Tensor[bool]  effective reset mask (requested reset or non-finite input).
    ff : Tensor  applied feed-forward after ``ff_clip`` clamp, rad/s.
    e : Tensor  error actually used: wrapped and clipped to [-e_clip, e_clip], rad.
    e_clipped : Tensor[bool]  clipping to ``e_clip`` triggered (diagnostic).
    nonfinite : Tensor[bool]  non-finite input/overflow; output and integral were zeroed.
    params : YawPidParams  parameters used for this step.
    """

    wz_cmd: torch.Tensor
    wz_unsat: torch.Tensor
    state: YawPidState
    saturated: torch.Tensor
    frozen: torch.Tensor
    reset: torch.Tensor
    ff: torch.Tensor
    e: torch.Tensor
    e_clipped: torch.Tensor
    nonfinite: torch.Tensor
    params: YawPidParams

    @property
    def integral(self) -> torch.Tensor:
        return self.state.integral


def _resolve_params(
    params: YawPidParams | None,
    overrides: dict[str, Any],
) -> YawPidParams:
    base = YawPidParams() if params is None else params
    if not isinstance(base, YawPidParams):
        raise TypeError(f"params must be YawPidParams or None, got {type(base).__name__}")
    clean = {k: v for k, v in overrides.items() if v is not _UNSET}
    return replace(base, **clean) if clean else base


def _as_float_tensor(x: Any, *, dtype: torch.dtype, device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        if x.dtype != dtype:
            return x.to(dtype=dtype)
        return x if x.device == device else x.to(device=device)
    return torch.as_tensor(x, dtype=dtype, device=device)


# --------------------------------------------------------------------------- #
# The controller step
# --------------------------------------------------------------------------- #
def yaw_pid_step(
    e_yaw,
    yaw_rate,
    yaw_ref_rate,
    state: YawPidState | None = None,
    *,
    reset=None,
    params: YawPidParams | None = None,
    dt=_UNSET,
    wmax=_UNSET,
    kp=_UNSET,
    ki=_UNSET,
    kd=_UNSET,
    k_ff=_UNSET,
    e_clip=_UNSET,
    i_max=_UNSET,
    ff_clip=_UNSET,
    anti_windup=_UNSET,
    t_track=_UNSET,
) -> YawPidStep:
    """Advance the outer yaw controller by one control step.

    Parameters
    ----------
    e_yaw : Tensor | float
        Heading error in rad, ``wrap(target_yaw - yaw)``, left positive.  The
        value is wrapped and clipped to ``[-e_clip, e_clip]`` internally.
    yaw_rate : Tensor | float
        Measured yaw rate in rad/s, same sign convention as ``wz_cmd``.
    yaw_ref_rate : Tensor | float
        Analytic target-yaw rate in rad/s (feed-forward); 0 for step/reverse/
        track in the current course.
    state : YawPidState | None
        Previous state; ``None`` starts from a zero integral and the shape of
        ``e_yaw``.  The passed state is not modified.
    reset : bool | Tensor[bool] | None
        Per-env reset mask (episode/local reset, ``discontinuity``, fallen,
        vision reacquire).  Resetting clears the integral for those envs only;
        the current error is still used for the output of this step.
    params : YawPidParams | None
        Base parameters (defaults: D1/D3 first version).  Keyword arguments
        below override individual fields for this call only.
    dt, wmax, kp, ki, kd, k_ff, e_clip, i_max, ff_clip, anti_windup, t_track
        Optional per-call overrides; see ``YawPidParams``.

    Returns
    -------
    YawPidStep
        ``wz_cmd`` rad/s left positive, guaranteed finite and within
        ``[-wmax, +wmax]``; plus ``integral``/``state``, saturation/reset/
        non-finite diagnostics and the applied parameters.
    """
    p = _resolve_params(
        params,
        dict(
            dt=dt,
            wmax=wmax,
            kp=kp,
            ki=ki,
            kd=kd,
            k_ff=k_ff,
            e_clip=e_clip,
            i_max=i_max,
            ff_clip=ff_clip,
            anti_windup=anti_windup,
            t_track=t_track,
        ),
    )

    # Pick dtype/device from the inputs (CPU float32 by default).
    if isinstance(e_yaw, torch.Tensor):
        dtype = e_yaw.dtype if e_yaw.is_floating_point() else torch.float32
        device = e_yaw.device
    elif state is not None and isinstance(state.integral, torch.Tensor):
        dtype = state.integral.dtype if state.integral.is_floating_point() else torch.float32
        device = state.integral.device
    else:
        dtype, device = torch.float32, None

    e_raw = _as_float_tensor(e_yaw, dtype=dtype, device=device)
    yr_raw = _as_float_tensor(yaw_rate, dtype=dtype, device=device)
    rr_raw = _as_float_tensor(yaw_ref_rate, dtype=dtype, device=device)
    if reset is None:
        reset_raw = torch.zeros((), dtype=torch.bool, device=device)
    else:
        reset_raw = torch.as_tensor(reset, device=device).to(torch.bool)

    if state is None:
        int_raw = torch.zeros_like(e_raw)
    else:
        if not isinstance(state.integral, torch.Tensor):
            raise TypeError("state.integral must be a torch.Tensor")
        int_raw = _as_float_tensor(state.integral, dtype=dtype, device=device)

    try:
        shape = torch.broadcast_shapes(
            e_raw.shape, yr_raw.shape, rr_raw.shape, reset_raw.shape, int_raw.shape
        )
    except RuntimeError as exc:  # mismatched env dimensions
        raise ValueError(
            "e_yaw, yaw_rate, yaw_ref_rate, reset and state.integral must be broadcastable; "
            f"got {e_raw.shape}, {yr_raw.shape}, {rr_raw.shape}, {reset_raw.shape}, {int_raw.shape}"
        ) from exc

    e_raw = e_raw.expand(shape)
    yr_raw = yr_raw.expand(shape)
    rr_raw = rr_raw.expand(shape)
    reset_raw = reset_raw.expand(shape)
    int_raw = int_raw.expand(shape)

    zero = torch.zeros(shape, dtype=dtype, device=device)

    # NaN/inf guard: a bad input zeroes that env's output and integral.
    finite = (
        torch.isfinite(e_raw)
        & torch.isfinite(yr_raw)
        & torch.isfinite(rr_raw)
        & torch.isfinite(int_raw)
    )
    e_in = torch.where(finite, e_raw, zero)
    yr_in = torch.where(finite, yr_raw, zero)
    rr_in = torch.where(finite, rr_raw, zero)
    i_prev = torch.where(finite, int_raw, zero)

    reset_eff = reset_raw | ~finite
    i_prev = torch.where(reset_eff, zero, i_prev)

    # Wrap to (-pi, pi] and apply the numeric error clip.
    e_wrap = torch.atan2(torch.sin(e_in), torch.cos(e_in))
    e_use = torch.clamp(e_wrap, -p.e_clip, p.e_clip)
    e_clipped = e_use != e_wrap

    ff_limit = p.wmax if p.ff_clip is None else p.ff_clip
    ff = torch.clamp(p.k_ff * rr_in, -ff_limit, ff_limit)

    p_term = p.kp * e_use
    d_term = -p.kd * yr_in  # derivative on measurement; e is never differentiated

    # --- integrator + anti-windup -----------------------------------------:
    if p.ki == 0.0:
        # First version (D3): integrator bypassed, no hidden state accumulates.
        i_trial = zero
        i_new = zero
        u_trial = p_term + ff + d_term
        u_trial_sat = torch.clamp(u_trial, -p.wmax, p.wmax)
        frozen = torch.zeros(shape, dtype=torch.bool, device=device)
    else:
        i_trial = torch.clamp(i_prev + e_use * p.dt, -p.i_max, p.i_max)
        u_trial = p_term + p.ki * i_trial + ff + d_term
        u_trial_sat = torch.clamp(u_trial, -p.wmax, p.wmax)
        if p.anti_windup == "conditional":
            # Freeze the integrator while saturated and the error still pushes
            # into the saturation; allow integration when it unwinds.
            frozen = (u_trial_sat != u_trial) & (e_use * u_trial_sat > 0.0)
            i_new = torch.where(frozen, i_prev, i_trial)
        else:  # "backcalc": tracking back-calculation
            corr = (u_trial_sat - u_trial) * (p.dt / (p.t_track * p.ki))
            i_new = torch.clamp(i_trial + corr, -p.i_max, p.i_max)
            frozen = torch.zeros(shape, dtype=torch.bool, device=device)

    u = p_term + p.ki * i_new + ff + d_term
    u_finite = torch.isfinite(u)
    wz_cmd = torch.clamp(u, -p.wmax, p.wmax)
    saturated = wz_cmd != u

    # Final guard: non-finite inputs or intermediate overflow -> zero output.
    nonfinite = ~finite | ~u_finite
    bad = nonfinite
    wz_cmd = torch.where(bad, zero, wz_cmd)
    u = torch.where(bad, zero, u)
    i_new = torch.where(bad, zero, i_new)
    saturated = saturated & ~bad
    frozen = frozen & ~bad
    reset_eff = reset_eff | (bad & ~reset_raw)
    e_use = torch.where(bad, zero, e_use)
    e_clipped = e_clipped & ~bad
    ff = torch.where(bad, zero, ff)

    new_state = YawPidState(integral=i_new)
    return YawPidStep(
        wz_cmd=wz_cmd,
        wz_unsat=u,
        state=new_state,
        saturated=saturated,
        frozen=frozen,
        reset=reset_eff,
        ff=ff,
        e=e_use,
        e_clipped=e_clipped,
        nonfinite=nonfinite,
        params=p,
    )


def to_obs_wz(wz_cmd, *, limit: float = OBS_WZ_LIMIT) -> torch.Tensor:
    """Convert ``wz_cmd`` to the ``obs[50]`` value (rad/s, left positive).

    Enforces the board/6.3A hard limit ``OBS_WZ_LIMIT = 0.6`` even if the
    controller was configured with a larger ``wmax``.  Non-finite inputs map to
    0 (defense in depth; ``yaw_pid_step`` already returns finite values).
    """
    lim = _finite_number("limit", limit, positive=True)
    t = wz_cmd if isinstance(wz_cmd, torch.Tensor) else torch.as_tensor(wz_cmd)
    if not t.is_floating_point():
        t = t.to(torch.float32)
    t = torch.where(torch.isfinite(t), t, torch.zeros_like(t))
    return torch.clamp(t, -lim, lim)


# --------------------------------------------------------------------------- #
# Heading-profile guard (D1: reject + record only; never edits profiles/gates)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ProfileGuardResult:
    """One heading-profile cell checked against ``wmax``.

    ``peak_rate`` is the analytic peak ``|yaw_ref_rate|`` in rad/s (the
    feed-forward demand, independent of gains).  ``accepted`` means
    ``peak_rate <= wmax + tolerance``.  Step/reverse/ramp/s_curve cells carry
    discontinuities (``has_jump``): a rate-based accept does NOT mean the cell
    is verified; it still needs saturation/reset/anti-windup evidence.
    """

    cell: str
    profile: str
    amplitude_deg: float
    hz: float
    peak_rate: float
    wmax: float
    tolerance: float
    accepted: bool
    has_jump: bool
    reason: str

    @property
    def ratio(self) -> float:
        """``peak_rate / wmax``: > 1 means the reference cannot be tracked."""
        return self.peak_rate / self.wmax

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell": self.cell,
            "profile": self.profile,
            "amplitude_deg": self.amplitude_deg,
            "hz": self.hz,
            "peak_rate_rad_s": self.peak_rate,
            "wmax_rad_s": self.wmax,
            "ratio": self.ratio,
            "tolerance": self.tolerance,
            "accepted": self.accepted,
            "has_jump": self.has_jump,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ProfileGuardReport:
    """Collection of guard results; JSON-serializable for the acceptance table."""

    label: str
    wmax: float
    tolerance: float
    cells: tuple[ProfileGuardResult, ...]

    @property
    def accepted(self) -> tuple[ProfileGuardResult, ...]:
        return tuple(c for c in self.cells if c.accepted)

    @property
    def rejected(self) -> tuple[ProfileGuardResult, ...]:
        return tuple(c for c in self.cells if not c.accepted)

    @property
    def rejected_cells(self) -> tuple[str, ...]:
        return tuple(c.cell for c in self.rejected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "wmax_rad_s": self.wmax,
            "tolerance": self.tolerance,
            "n_cells": len(self.cells),
            "n_accepted": len(self.accepted),
            "n_rejected": len(self.rejected),
            "rejected_cells": list(self.rejected_cells),
            "cells": [c.to_dict() for c in self.cells],
        }

    def save_json(self, path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return target


def profile_peak_rate(profile: str, amplitude_deg: float, hz: float = 0.0):
    """Return ``(peak_|yaw_ref_rate|_rad_s, has_jump, note)`` for one cell.

    Mirrors the analytic derivative of ``roller_course._profile``:

    * sine:    ``|rate|max = amp * 2*pi*hz``
    * s_curve: ``|rate|max = 4 * amp * hz`` (triangle wave); corners are
      flagged as jumps by ``roller_course``
    * ramp:    ``amp / RAMP_RISE_S``; the slope onset is flagged as a jump
    * step/reverse: analytic rate is 0; target jumps are handled by saturation
      and reset/anti-windup, not by the rate guard.

    ``hz`` is ignored for step/reverse/ramp.  This function never modifies the
    profile; it is a reporting/feasibility calculation only.
    """
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {PROFILES}")
    amp_deg = _finite_number("amplitude_deg", amplitude_deg, minimum=0.0)
    hz_v = _finite_number("hz", hz, minimum=0.0)
    amp = math.radians(amp_deg)
    if profile == "step":
        return 0.0, True, "target step at tau=0; analytic rate 0, jump handled by saturation"
    if profile == "reverse":
        return 0.0, True, "target alternates +-amp every 1.5 s; analytic rate 0, jump"
    if profile == "ramp":
        return amp / RAMP_RISE_S, True, f"ramp over RAMP_RISE_S={RAMP_RISE_S:g} s; slope onset jump"
    if profile == "sine":
        return amp * 2.0 * math.pi * hz_v, False, "sine peak rate = amp*2*pi*hz"
    return amp * S_CURVE_RATE_FACTOR * hz_v, True, "s_curve peak rate = 4*amp*hz; corners jump"


def guard_profile_cell(
    profile: str,
    amplitude_deg: float,
    hz: float = 0.0,
    *,
    wmax: float = WMAX_DEFAULT,
    tolerance: float = 1e-9,
    cell: str | None = None,
) -> ProfileGuardResult:
    """Check one heading-profile cell against ``wmax``; reject/record only."""
    wmax_v = _finite_number("wmax", wmax, positive=True)
    tol = _finite_number("tolerance", tolerance, minimum=0.0)
    peak, has_jump, note = profile_peak_rate(profile, amplitude_deg, hz)
    hz_rec = float(hz) if profile in WAVE_PROFILES else 0.0
    amp_rec = float(amplitude_deg)
    accepted = peak <= wmax_v + tol
    if accepted:
        reason = (
            f"accepted: peak |yaw_ref_rate|={peak:.6g} rad/s <= wmax={wmax_v:.6g} rad/s "
            f"({note}); step/reverse/ramp/s_curve jumps still need saturation/anti-windup evidence"
            if has_jump
            else f"accepted: peak |yaw_ref_rate|={peak:.6g} rad/s <= wmax={wmax_v:.6g} rad/s ({note})"
        )
    else:
        reason = (
            f"rejected: peak |yaw_ref_rate|={peak:.6g} rad/s > wmax={wmax_v:.6g} rad/s ({note}); "
            f"reference rate exceeds the board-compatible limit -> record as not verified; "
            f"profile/gate unchanged"
        )
    if cell is None:
        if profile in WAVE_PROFILES:
            cell = f"{profile}_{amp_rec:g}deg_{hz_rec:g}hz"
        else:
            cell = f"{profile}_{amp_rec:g}deg"
    return ProfileGuardResult(
        cell=str(cell),
        profile=profile,
        amplitude_deg=amp_rec,
        hz=hz_rec,
        peak_rate=peak,
        wmax=wmax_v,
        tolerance=tol,
        accepted=accepted,
        has_jump=has_jump,
        reason=reason,
    )


def _course_dict(course_data: dict | None, course_path) -> dict:
    if course_data is None:
        course_data = json.loads(Path(course_path).read_text(encoding="utf-8"))
    if not isinstance(course_data, dict):
        raise ValueError("course_data must be a dict")
    for key in ("profiles", "step_deg_abs", "wave_hz"):
        if key not in course_data:
            raise ValueError(f"course data missing key {key!r}")
    return course_data


def guard_course(
    wmax: float = WMAX_DEFAULT,
    *,
    tolerance: float = 1e-9,
    course_data: dict | None = None,
    course_path=COURSE_PATH,
    label: str = "course_matrix",
) -> ProfileGuardReport:
    """Guard every profile/amplitude/frequency cell in ``course.json``.

    Full sweep: each wave profile (sine, s_curve) over ``step_deg_abs`` x
    ``wave_hz``; step/reverse/ramp over ``step_deg_abs`` (hz ignored, recorded
    as 0).  The course data is only read; nothing is written back.
    """
    c = _course_dict(course_data, course_path)
    wmax_v = _finite_number("wmax", wmax, positive=True)
    tol = _finite_number("tolerance", tolerance, minimum=0.0)
    waves = [float(h) for h in c["wave_hz"]]
    results: list[ProfileGuardResult] = []
    for profile in c["profiles"]:
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r} in course data")
        hz_grid = waves if profile in WAVE_PROFILES else [0.0]
        for amp in c["step_deg_abs"]:
            for hz in hz_grid:
                results.append(
                    guard_profile_cell(
                        profile, float(amp), hz, wmax=wmax_v, tolerance=tol
                    )
                )
    return ProfileGuardReport(
        label=label, wmax=wmax_v, tolerance=tol, cells=tuple(results)
    )


def guard_evaluator_heading_cells(
    wmax: float = WMAX_DEFAULT,
    *,
    tolerance: float = 1e-9,
    course_data: dict | None = None,
    course_path=COURSE_PATH,
    pattern_amp_deg: float = 15.0,
    label: str = "evaluator_heading_cells",
) -> ProfileGuardReport:
    """Guard the heading cells currently graded by ``evaluate_roller.cells()``.

    Mirrors the 2026-12-15 20:48 evaluator definition: ``step_L/R_<deg>`` for
    every ``step_deg_abs`` and ``reverse_15``/``ramp_15``/``sine_15``/
    ``s_curve_15`` at the top ``wave_hz`` (15 deg is the evaluator's pattern
    amplitude, not a course-wide constant).  Reporting only: re-check this
    helper if ``evaluate_roller.cells()`` changes.
    """
    c = _course_dict(course_data, course_path)
    wmax_v = _finite_number("wmax", wmax, positive=True)
    tol = _finite_number("tolerance", tolerance, minimum=0.0)
    pattern_amp = _finite_number("pattern_amp_deg", pattern_amp_deg, minimum=0.0)
    top_hz = float(c["wave_hz"][-1])
    results: list[ProfileGuardResult] = []
    for deg in c["step_deg_abs"]:
        for side in ("L", "R"):
            results.append(
                guard_profile_cell(
                    "step",
                    float(deg),
                    0.0,
                    wmax=wmax_v,
                    tolerance=tol,
                    cell=f"step_{side}_{deg}",
                )
            )
    for profile in ("reverse", "ramp", "sine", "s_curve"):
        results.append(
            guard_profile_cell(
                profile,
                pattern_amp,
                top_hz,
                wmax=wmax_v,
                tolerance=tol,
                cell=f"{profile}_{pattern_amp:g}",
            )
        )
    return ProfileGuardReport(
        label=label, wmax=wmax_v, tolerance=tol, cells=tuple(results)
    )
