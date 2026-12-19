"""Independent acceptance evaluation for the roller course.

Same 50 Hz simulator, same repaired start (vin 6.0 V, 4-step delay, no pushes),
reset-time domain randomisation ON so the 20 trials of a cell really differ, and
one seed shared by every checkpoint being compared - so two policies meet the
same 20 start conditions ("同条件配对").

Gates come from course.json. The ladder never advances on its own: a group that
fails its gate marks every later group `skipped_prereq`. Standing still can never
pass a heading cell (forward progress is required), and a timeout is never a fall.

NOT RUN YET - see STATUS.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

import roller_course as rc
import roller_env

HERE = Path(__file__).resolve().parent
COURSE = rc.course()
GATES = COURSE["gates"]
TOP_DRIVE = max(COURSE["drive_levels"])
CLIP = roller_env.runner_cfg().clip_actions

# R2-METRIC-02: additive, non-gating metrics.  The gate formulas and thresholds
# below (stand/straight5m/speed03) are deliberately unchanged; these fields are
# reported alongside the legacy outputs for audit and cross-run comparison.
METRICS_VERSION = "r2-metric-02b"
CASCADE_WMAX = 0.6  # D1 signed: cascade obs[50]/wz_cmd hard limit, rad/s
WZ_LIMIT_EPS = 1e-6  # |wz_cmd| >= wmax - eps counts as at-limit
PROFILE_GUARD_PATH = (
    HERE / "reports" / "team" / "arch" / "profile_guard.json")
METRICS_UNITS = {
    "speed_err": "m/s",
    "speed_err_step_p95": "m/s",
    "speed_err_tail": "m/s",
    "vx_mean": "m/s",
    "vx_step_p95_abs": "m/s",
    "mean_speed": "m/s (legacy abs(vx) gate)",
    "mean_speed_signed": "m/s",
    "reverse_fraction": "ratio",
    "heading_err": "rad",
    "heading_err_deg": "deg",
    "heading_err_step_p95": "rad",
    "heading_err_post": "rad",
    "lateral_drift_final": "m",
    "lateral_drift_p95": "m",
    "lateral_drift_max": "m",
    "yaw_rate_err": "rad/s",
    "yaw_rate_err_ref": "rad/s",
    "yaw_rate_err_step_p95": "rad/s",
    "wz_sat_frac": "ratio",
    "wz_unsat_over_wmax_frac": "ratio",
    "wz_cmd_at_limit_frac": "ratio",
    "speed_ref": "m/s",
    "vx": "m/s",
    "yaw_rate_w": "rad/s",
    "yaw_rate_b": "rad/s",
    "wz_cmd": "rad/s",
    "wz_unsat": "rad/s",
}


def detect_arch(term=None) -> str:
    """Best-effort detection of the command architecture ('cascade' or legacy).

    R2-ARCH-03 owns the actual switch (`ROLLER_ARCH`, cache fields).  The
    evaluator must not guess from obs[50] or from error_vel_* values; it accepts
    an explicit `arch` attribute on the command term / its cfg/env cfg and
    falls back to the environment variable, defaulting to the legacy mode.
    """
    sources = []
    if term is not None:
        sources.append(term)
        sources.append(getattr(term, "cfg", None))
        env = getattr(term, "env", None)
        sources.append(env)
        env_cfg = getattr(env, "cfg", None)
        sources.append(env_cfg)
        # config may carry the switch on commands["roller"] rather than at top level
        commands = getattr(env_cfg, "commands", None)
        if isinstance(commands, dict):
            sources.append(commands.get("roller"))
    for source in sources:
        if source is None:
            continue
        for attr in ("arch", "arch_mode", "architecture"):
            value = getattr(source, attr, None)
            if isinstance(value, str) and value.strip():
                return "cascade" if "cascade" in value.lower() else "heading_error"
    env_arch = os.environ.get("ROLLER_ARCH", "").strip().lower()
    if env_arch:
        return "cascade" if "cascade" in env_arch else "heading_error"
    return "heading_error"


def _cache_or_nan(cache: dict, names: tuple[str, ...], n: int, device):
    """Return the first available cache field as a [N] tensor, else NaN."""
    for name in names:
        value = cache.get(name)
        if value is None:
            continue
        if torch.is_tensor(value):
            return value
        tensor = torch.as_tensor(value, device=device)
        if tensor.ndim == 0:
            return tensor.expand(n)
            return tensor
    return torch.full((n,), float("nan"), device=device)


def load_profile_guard(path: Path | None = None) -> dict:
    """Read the D1 profile guard record (read-only; never modifies it).

    Missing/corrupt files are reported as available=False instead of raising,
    so a cascade run cannot silently claim a complete angle gate.
    """
    path = PROFILE_GUARD_PATH if path is None else Path(path)
    out = {
        "available": False,
        "wmax": CASCADE_WMAX,
        "wmax_rad_s": CASCADE_WMAX,
        "rejected_cells": [],
        "cells": [],
        "cells_by_name": {},
        "n_cells": 0,
        "n_accepted": 0,
        "n_rejected": 0,
        "source": str(path),
        "hash": None,
        "generated_at_utc": None,
        "error": None,
    }
    try:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        section = data.get("evaluator_heading_cells")
        if not isinstance(section, dict):
            raise ValueError("missing evaluator_heading_cells section")
        cells = section.get("cells") or []
        if not cells:
            raise ValueError("evaluator_heading_cells has no cells")
        rejected = section.get("rejected_cells")
        if rejected is None:
            rejected = [c.get("cell") for c in cells
                        if not c.get("accepted", True)]
        wmax = section.get("wmax_rad_s", data.get("wmax_rad_s", CASCADE_WMAX))
        out.update(
            available=True,
            wmax=float(wmax),
            wmax_rad_s=float(wmax),
            rejected_cells=[str(c) for c in rejected],
            cells=cells,
            cells_by_name={str(c.get("cell")): c for c in cells},
            n_cells=len(cells),
            n_accepted=int(section.get("n_accepted", 0)),
            n_rejected=int(section.get("n_rejected", len(rejected))),
            source=str(path),
            hash=hashlib.sha256(raw).hexdigest(),
            generated_at_utc=data.get("generated_at_utc"),
        )
    except Exception as exc:  # missing/corrupt guard must not crash the eval
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def profile_guard_report(guard: dict, arch: str) -> dict:
    """Summarise the guard for JSON; the guard applies to cascade only."""
    applicable = arch == "cascade"
    available = bool(guard.get("available"))
    rejected = list(guard.get("rejected_cells") or [])
    not_verified = rejected if (applicable and available) else []
    return {
        "applicable": applicable,
        "available": available,
        "wmax": float(guard.get("wmax", CASCADE_WMAX)),
        "wmax_rad_s": float(guard.get("wmax_rad_s", CASCADE_WMAX)),
        "rejected_cells": rejected,
        "not_verified_cells": not_verified,
        "source": guard.get("source"),
        "hash": guard.get("hash"),
        "generated_at_utc": guard.get("generated_at_utc"),
        "n_cells": guard.get("n_cells", 0),
        "n_accepted": guard.get("n_accepted", 0),
        "n_rejected": guard.get("n_rejected", 0),
        "guarded_is_diagnostic_only": True,
        "note": (
            "D1 profile guard: cascade only. Rejected cells are not_verified; raw "
            "pass_rate/passed retain all evaluated cells. guarded_pass_rate/"
            "guarded_cells are a separate diagnostic and never enter pass/passed. "
            "Old heading_error does not apply this guard."),
    }


def apply_profile_guard(row: dict, cell_name: str, arch: str,
                        guard: dict) -> dict:
    """Annotate one cell row; never changes the raw pass/pass_rate values."""
    applicable = arch == "cascade"
    available = bool(guard.get("available"))
    info = (guard.get("cells_by_name") or {}).get(cell_name, {}) or {}
    rejected = (applicable and available
                and cell_name in set(guard.get("rejected_cells") or []))
    row["not_verified"] = bool(rejected)
    row["guarded_available"] = available if applicable else True
    row["guard"] = {
        "applicable": applicable,
        "available": available,
        "rejected": bool(rejected),
        "accepted": info.get("accepted"),
        "peak_rate_rad_s": info.get("peak_rate_rad_s"),
        "has_jump": info.get("has_jump"),
    }
    if rejected:
        row["not_verified_reason"] = (
            f"D1 profile guard (cascade): peak |yaw_ref_rate|="
            f"{info.get('peak_rate_rad_s')} rad/s > wmax="
            f"{guard.get('wmax', CASCADE_WMAX)} rad/s; raw result retained, "
            "cell is not_verified")
    elif applicable and not available:
        row["not_verified_reason"] = (
            "profile_guard unavailable; cascade cell cannot be verified "
            "against the D1 guard")
    else:
        row["not_verified_reason"] = None
    return row


def cells() -> dict:
    """Every graded cell, keyed by name."""
    c = COURSE
    lvl03, reach03 = rc.level_for_speed(0.3)
    out = {
        "stand": dict(mode="stand", level=0.0, horizon=60.0, episode=61.0, family="stand"),
        "straight5m": dict(mode="straight", level=TOP_DRIVE, horizon=60.0, episode=61.0,
                           family="progress", goal_m=5.0),
        "speed03": dict(mode="straight", level=lvl03, horizon=10.0, episode=11.0,
                        family="speed", target=0.3, reachable=reach03),
        "coast": dict(mode="coast", level=TOP_DRIVE, horizon=8.0, episode=9.0, family="coast"),
    }
    for deg in c["step_deg_abs"]:
        for sign, side in ((1, "L"), (-1, "R")):
            out[f"step_{side}_{deg}"] = dict(mode="heading", profile="step", amp=deg, sign=sign,
                                             level=TOP_DRIVE, horizon=6.0, episode=7.0,
                                             family="heading", step_deg=sign * deg)
    for prof in ("reverse", "ramp", "sine", "s_curve"):
        out[f"{prof}_15"] = dict(mode="heading", profile=prof, amp=15.0, sign=1,
                                 hz=c["wave_hz"][-1], level=TOP_DRIVE, horizon=8.0,
                                 episode=9.0, family="pattern", step_deg=None)
    for off in c["camera_offset_abs_m"]:
        for sign, side in ((1, "L"), (-1, "R")):
            out[f"track_{int(off * 100)}cm_{side}"] = dict(
                mode="track", radius=0.0, offset0=off * sign, level=TOP_DRIVE,
                horizon=8.0, episode=9.0, family="track")
    for rad in c["radius_m"]:
        for sign, side in ((1, "L"), (-1, "R")):
            out[f"arc_{rad:g}m_{side}"] = dict(
                mode="track", radius=rad * sign, offset0=0.0, level=TOP_DRIVE,
                horizon=10.0, episode=11.0, family="track")
    return out


GROUPS = (
    ("stand", ("stand",)),
    ("straight", ("straight5m",)),
    ("speed", ("speed03",)),
    ("angle", tuple(n for n in cells()
                    if n.startswith(("step_", "reverse_", "ramp_", "sine_", "s_curve_")))),
    ("track", tuple(n for n in cells() if n.startswith(("track_", "arc_")))),
)


def first_hold(values: np.ndarray, band: float, duration: float, dt: float):
    """Earliest time from which |value| stays inside band for `duration`."""
    n = int(math.ceil(duration / dt))
    if len(values) < n:
        return None
    ok = (np.abs(values) <= band).astype(np.int32)
    sums = np.convolve(ok, np.ones(n, dtype=np.int32), "valid")
    idx = np.flatnonzero(sums == n)
    return float(idx[0] * dt) if len(idx) else None


def hold(values: np.ndarray, band: float, duration: float, dt: float, never: float):
    """First-hold time, with "never happened" reported as the whole cell."""
    out = []
    for i in range(values.shape[1]):
        t = first_hold(values[:, i], band, duration, dt)
        out.append(never if t is None else t)
    return np.asarray(out, dtype=float)


def run_cell(cell: dict, actor, trials: int, seed: int, device: str, vision: bool = False,
             arch: str | None = None):
    """Roll one cell for `trials` paired trials; return the metric dict."""
    cfg = roller_env.make_cfg(play=True, stage="vision" if vision else "angle",
                              vision=vision)
    cfg.scene.num_envs = trials
    cfg.seed = seed
    cfg.episode_length_s = cell["episode"]
    yaws = (0.0, 0.0)
    cfg.events["reset_base"].params["pose_range"]["yaw"] = yaws
    cfg.events["reset_base"].params["pose_range"]["x"] = (0.0, 0.0)
    y0 = float(cell.get("offset0", 0.0))
    cfg.events["reset_base"].params["pose_range"]["y"] = (y0, y0)

    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        wrapper = RslRlVecEnvWrapper(env, clip_actions=CLIP)
        plan = rc.forced_plan(trials, env.device, mode=cell["mode"],
                              profile=cell.get("profile", "step"),
                              amp_deg=cell.get("amp", 0.0), sign=cell.get("sign", 1.0),
                              hz=cell.get("hz", 0.3),
                              radius=cell.get("radius", 0.0), level=cell["level"])
        term = env.command_manager.get_term("roller")
        term.force_plan(plan)
        wrapper.reset()
        if arch is None:
            arch = detect_arch(term)
        dt = float(env.step_dt)
        steps = int(round(cell["horizon"] / dt))
        rows = []
        asset = env.scene["robot"]
        origins = env.scene.terrain.env_origins
        with torch.inference_mode():
            for _ in range(steps):
                obs = env.observation_manager.compute_group("actor")
                actions = actor.mlp(actor.obs_normalizer(obs))
                wrapper.step(actions)
                pos = asset.data.root_link_pos_w - origins
                quat = asset.data.root_link_quat_w
                w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
                yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
                rows.append(torch.stack((
                    pos[:, 0], pos[:, 1], pos[:, 2], yaw,
                    asset.data.root_link_lin_vel_b[:, 0],
                    asset.data.root_link_lin_vel_b[:, 1],
                    term.cache["error"], term.cache["offset"],
                    term.cache["speed_ref"], term.cache["drive"],
                    term.cache["brake"].float(), term.lost.float(),
                    roller_env.fallen_mask(env).float(),
                    # Appended R2-METRIC-02 columns; the old 0..12 order above
                    # is preserved so existing traces/consumers stay valid.
                    asset.data.root_link_ang_vel_w[:, 2],
                    getattr(asset.data, "root_link_ang_vel_b",
                            asset.data.root_link_ang_vel_w)[:, 2],
                    _cache_or_nan(term.cache, ("yaw_ref_rate",), trials, env.device),
                    # cascade cache may call this wz_cmd or yaw_rate_cmd
                    _cache_or_nan(term.cache, ("wz_cmd", "yaw_rate_cmd"), trials, env.device),
                    _cache_or_nan(term.cache, ("wz_unsat",), trials, env.device),
                    _cache_or_nan(term.cache, ("target",), trials, env.device),
                ), dim=-1))
        trace = torch.stack(rows).cpu().numpy()          # [T, N, 19] (13 legacy + 6 new)
        return metrics(cell, trace, dt, arch=arch)
    finally:
        env.close()


def metrics(cell: dict, trace: np.ndarray, dt: float, arch: str = "heading_error") -> dict:
    """Per-trial metrics; every returned vector has length N.

    The legacy 13-column trace remains fully supported; R2-METRIC-02 fields
    (speed_err/heading_err/yaw_rate_err/...) are computed from the existing
    columns where possible and additionally from appended columns when present.
    Missing optional columns produce None (JSON null), never an exception.
    The legacy stand/straight5m/speed03 pass formulas are intentionally intact.
    """
    x, y, z, yaw, vx, vy = (trace[:, :, i] for i in range(6))
    err, offset, ref, drive = (trace[:, :, i] for i in range(6, 10))
    brake, lost, fallen = (trace[:, :, i] for i in range(10, 13))
    n = x.shape[1]
    horizon = x.shape[0] * dt
    any_fall = fallen.max(axis=0) > 0
    out = dict(family=cell["family"], trials=n, falls=int(any_fall.sum()), arch=arch)

    # ---- R2-METRIC-02 additive truth metrics (never enter pass) ----------
    # speed_err = |vx - speed_ref| (m/s); speed_ref is the physical reference
    # (cache["speed_ref"]), not drive and not vel_command_b[0].
    speed_err_t = np.abs(vx - ref)
    out["speed_err"] = speed_err_t.mean(axis=0)
    out["speed_err_step_p95"] = np.percentile(speed_err_t, 95, axis=0)
    out["vx_mean"] = vx.mean(axis=0)
    out["vx_step_p95_abs"] = np.percentile(np.abs(vx), 95, axis=0)
    # heading_err = |wrap(target - yaw_used)| = |cache["error"]| (rad, truth).
    # For heading the error is relative to spawn; for track it is world-frame;
    # rc.evaluate already applied the right convention and wrap().
    heading_err_rad = np.abs(err)
    out["heading_err"] = heading_err_rad.mean(axis=0)
    out["heading_err_deg"] = np.degrees(out["heading_err"])
    out["heading_err_step_p95"] = np.percentile(heading_err_rad, 95, axis=0)
    out["heading_err_post"] = None
    # Lateral drift from the existing offset column (m); stand's total drift_cm
    # (x/y norm) is kept separately and is the only one in the stand gate.
    out["lateral_drift_final"] = np.abs(offset[-1])
    out["lateral_drift_p95"] = np.percentile(np.abs(offset), 95, axis=0)
    out["lateral_drift_max"] = np.abs(offset).max(axis=0)

    # yaw-rate metrics: only cascade has a real wz_cmd.  Trace columns 13..18
    # are optional (append-only); a legacy 13-column trace yields None.
    extra = trace.shape[2]
    yaw_rate_w = trace[:, :, 13] if extra > 13 else None
    yaw_rate_b = trace[:, :, 14] if extra > 14 else None
    yaw_ref_rate = trace[:, :, 15] if extra > 15 else None
    wz_cmd = trace[:, :, 16] if extra > 16 else None
    wz_unsat = trace[:, :, 17] if extra > 17 else None
    out["yaw_rate_err"] = None
    out["yaw_rate_err_ref"] = None
    out["yaw_rate_err_step_p95"] = None
    out["wz_sat_frac"] = None
    out["wz_unsat_over_wmax_frac"] = None
    out["wz_cmd_at_limit_frac"] = None
    if yaw_rate_w is not None and np.isfinite(yaw_rate_w).all():
        if yaw_ref_rate is not None and np.isfinite(yaw_ref_rate).all():
            ref_err = np.abs(yaw_rate_w - yaw_ref_rate)
            out["yaw_rate_err_ref"] = ref_err.mean(axis=0)
        if (arch == "cascade" and wz_cmd is not None
                and np.isfinite(wz_cmd).all()):
            yaw_rate_err_t = np.abs(yaw_rate_w - wz_cmd)
            out["yaw_rate_err"] = yaw_rate_err_t.mean(axis=0)
            out["yaw_rate_err_step_p95"] = np.percentile(
                yaw_rate_err_t, 95, axis=0)
            # Actual saturated command at limit, independent of whether the
            # pre-clip value exceeded wmax (covers FF-only clipping).
            out["wz_cmd_at_limit_frac"] = (
                np.abs(wz_cmd) >= (CASCADE_WMAX - WZ_LIMIT_EPS)).mean(axis=0)
            if wz_unsat is not None and np.isfinite(wz_unsat).all():
                over = (np.abs(wz_unsat) > CASCADE_WMAX).mean(axis=0)
                # Legacy name kept for compatibility; same formula as the
                # clearly named field.  It misses FF-only clipping at ==wmax.
                out["wz_sat_frac"] = over
                out["wz_unsat_over_wmax_frac"] = over

    if cell["family"] == "stand":
        drift = np.linalg.norm(np.stack((x[-1] - x[0], y[-1] - y[0])), axis=0)
        out["drift_cm"] = drift * 100
        out["yaw_drift_deg"] = np.degrees(np.abs(np.unwrap(yaw, axis=0)[-1] - yaw[0]))
        out["pass"] = ~any_fall & (drift < 0.05) & (out["yaw_drift_deg"] < 12.0)

    elif cell["family"] == "progress":
        goal = cell["goal_m"]
        out["forward_m"] = x[-1] - x[0]
        out["pass"] = ~any_fall & (out["forward_m"] >= goal - 1e-6)

    elif cell["family"] == "speed":
        tail = slice(max(len(vx) - int(3.0 / dt), 0), None)
        out["mean_speed"] = np.abs(vx[tail]).mean(axis=0)
        out["pass"] = (~any_fall) & (out["mean_speed"] >= cell["target"] - 0.02)
        out["reachable"] = bool(cell.get("reachable", True))
        # R2-METRIC-02 reference-only additions; gate above is unchanged.
        out["mean_speed_signed"] = vx[tail].mean(axis=0)
        out["speed_err_tail"] = np.abs(vx[tail] - ref[tail]).mean(axis=0)
        out["reverse_fraction"] = (vx[tail] < -0.02).mean(axis=0)

    elif cell["family"] == "coast":
        # Coast is graded on the slide it actually produced, never on a claim of
        # active braking: distance from the decel onset and the fixed budget.
        a = COURSE["max_decel_mps2"]
        onset = min(int(round(rc.COAST_ONSET_S / dt)), len(x) - 1)
        speed = np.sqrt(vx ** 2 + vy ** 2)[onset]
        budget = speed ** 2 / (2.0 * a) + 0.05
        path = np.linalg.norm(np.diff(np.stack((x[onset:], y[onset:]), axis=-1),
                                      axis=0), axis=-1).sum(axis=0)
        out["v0_mps"] = speed
        out["coast_path_m"] = path
        out["budget_m"] = budget
        out["excess_m"] = path - budget
        out["final_speed"] = np.sqrt(vx ** 2 + vy ** 2)[-1]
        # Acceptance of a *slide* stop; active braking stays unaccepted.
        out["pass"] = ~any_fall & (out["excess_m"] <= 0.05) & (out["final_speed"] < 0.03)

    elif cell["family"] in ("heading", "pattern"):
        out.update(heading_metrics(cell, np.degrees(err), vx, any_fall, dt, horizon))
        onset = min(int(round(rc.STEP_HOLD_S / dt)), max(len(err) - 1, 0))
        out["heading_err_post"] = np.abs(err[onset:]).mean(axis=0)

    elif cell["family"] == "track":
        out.update(track_metrics(cell, offset, x, y, lost, any_fall, dt, horizon))

    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in out.items()}


def heading_metrics(cell, err_deg, vx, any_fall, dt, horizon):
    """Metrics measured from the first heading switch, not from episode start.

    Step cells use the course.json gates (overshoot / settle time). Pattern cells
    (reverse, ramp, sine, S-curve) cannot be judged by step overshoot - their
    target moves by design - so they are judged on RMS tracking of the moving
    target, with the bound stated here as an assumption (course.json defines no
    gate for them).
    """
    step = cell.get("step_deg")
    sign = 1.0 if (step is None or step >= 0) else -1.0
    onset = int(round(rc.STEP_HOLD_S / dt))
    e = sign * err_deg[onset:]                          # +, 0, - overshoot
    settle = GATES["settle_band_deg"]
    moved = np.abs(vx).sum(axis=0) * dt                 # never passing by standing still
    overshoot = np.maximum(0.0, -e.min(axis=0))
    common = dict(overshoot_deg=overshoot, peak_deg=e.max(axis=0), travel_m=moved,
                  rms_deg=np.sqrt((e ** 2).mean(axis=0)))
    if cell["family"] == "pattern":
        bound = 4.0 * settle                            # documented assumption
        out = dict(entry_s=np.full(e.shape[1], horizon), **common)
        out["pass"] = ~any_fall & (moved > 0.10) & (out["rms_deg"] <= bound)
        out["gate"] = f"rms<={bound:g}deg (assumption, no course.json gate)"
        return out
    entry = hold(e, settle, GATES["hold_s"], dt, horizon)
    out = dict(entry_s=entry,
               mae_final_deg=np.abs(e[-int(1.0 / dt):]).mean(axis=0), **common)
    out["pass"] = (~any_fall & (moved > 0.10) & (entry <= GATES["settle_s"])
                   & (overshoot <= GATES["overshoot_deg"]))
    return out


def track_metrics(cell, offset, x, y, lost, any_fall, dt, horizon):
    start = offset[0]
    band = GATES["recover_band_m"]
    entry = hold(offset, band, GATES["recover_hold_s"], dt, horizon)
    path = np.linalg.norm(np.diff(np.stack((x, y), axis=-1), axis=0), axis=-1).sum(axis=0)
    return dict(
        initial_cm=start * 100,
        entry_s=entry,
        p95_abs_cm=np.percentile(np.abs(offset), 95, axis=0) * 100,
        final_cm=offset[-1] * 100,
        path_m=path,
        lost_frames=lost.sum(axis=0),
        **{"pass": ~any_fall & (entry <= GATES["settle_s"]) & (path > 0.10)},
    )


def summarise(rows: list[dict], group: str) -> dict:
    """Aggregate a group: mean of every metric, pass rate, and the gate verdict."""
    numeric = {}
    for row in rows:
        for key, value in row.items():
            if isinstance(value, list) and value and isinstance(value[0], (int, float)):
                numeric.setdefault(key, []).extend(value)
    rates = [float(np.mean(np.asarray(r["pass"], dtype=float))) for r in rows if "pass" in r]
    falls = sum(r.get("falls", 0) for r in rows)
    not_verified_cells = [r.get("cell") for r in rows
                          if r.get("not_verified") and r.get("cell")]
    guarded_available = all(bool(r.get("guarded_available", True))
                            for r in rows)
    if guarded_available:
        guarded_rows = [r for r in rows if not r.get("not_verified")]
        guarded_rates = [float(np.mean(np.asarray(r["pass"], dtype=float)))
                         for r in guarded_rows if "pass" in r]
        guarded_falls = sum(r.get("falls", 0) for r in guarded_rows)
        guarded_pass_rate = (float(np.mean(guarded_rates))
                             if guarded_rates else None)
        guarded_passed = bool(
            guarded_pass_rate is not None
            and guarded_pass_rate >= GATES["min_pass_rate"]
            and guarded_falls <= GATES["max_falls"])
    else:
        guarded_rows = []
        guarded_falls = None
        guarded_pass_rate = None
        guarded_passed = None
    verdict = dict(group=group,
                   pass_rate=float(np.mean(rates)) if rates else None,
                   falls=falls,
                   min_pass_rate=GATES["min_pass_rate"],
                   max_falls=GATES["max_falls"])
    verdict["passed"] = bool(
        verdict["pass_rate"] is not None
        and verdict["pass_rate"] >= GATES["min_pass_rate"]
        and falls <= GATES["max_falls"])
    # R2-METRIC-02B: guarded diagnostics are additive; raw pass_rate/falls/
    # passed above still include every evaluated cell (and are the only gate).
    verdict["not_verified_cells"] = not_verified_cells
    verdict["guarded_cells"] = len(guarded_rows)
    verdict["guarded_pass_rate"] = guarded_pass_rate
    verdict["guarded_falls"] = guarded_falls
    verdict["guarded_passed"] = guarded_passed
    verdict["metrics"] = {k: float(np.mean(v)) for k, v in numeric.items()}
    # R2-METRIC-02 additive summaries; means above are unchanged.
    verdict["metrics_p50"] = {
        k: float(np.percentile(np.asarray(v, dtype=float), 50))
        for k, v in numeric.items()}
    verdict["metrics_p95"] = {
        k: float(np.percentile(np.asarray(v, dtype=float), 95))
        for k, v in numeric.items()}
    verdict["metrics_max"] = {
        k: float(np.max(np.asarray(v, dtype=float)))
        for k, v in numeric.items()}
    # Explicitly null (not silently absent) for metrics that do not apply to
    # this group/architecture/trace, e.g. yaw_rate_err in legacy mode.
    for key in ("yaw_rate_err", "yaw_rate_err_ref", "yaw_rate_err_step_p95",
                "wz_sat_frac", "wz_unsat_over_wmax_frac",
                "wz_cmd_at_limit_frac", "heading_err_post"):
        if key not in verdict["metrics"]:
            verdict["metrics"][key] = None
            verdict["metrics_p50"][key] = None
            verdict["metrics_p95"][key] = None
            verdict["metrics_max"][key] = None
    verdict["cells"] = len(rows)
    return verdict


def _json_number(value):
    """Convert numpy scalars to JSON numbers; non-finite -> None (JSON null)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def cell_entry(cell_name: str, group: str, row: dict) -> dict:
    """Per-cell additive audit entry for report['cells'].

    `values` holds per-trial scalar metrics; `summary` holds mean/p50/p95/
    min/max.  Nullable metrics (yaw_rate_err in legacy mode, missing trace
    columns) are reported as None instead of being silently dropped or zeroed.
    `pass` is deliberately kept out of `values`; pass_rate/falls are explicit.
    """
    values = {}
    summary = {}
    for key, value in row.items():
        if key == "pass":
            continue
        if isinstance(value, list) and value and not isinstance(value[0], bool):
            if isinstance(value[0], (int, float)):
                finite = np.asarray(
                    [v for v in value if isinstance(v, (int, float))
                     and math.isfinite(float(v))], dtype=float)
                if finite.size:
                    summary[key] = {
                        "mean": float(finite.mean()),
                        "p50": float(np.percentile(finite, 50)),
                        "p95": float(np.percentile(finite, 95)),
                        "min": float(finite.min()),
                        "max": float(finite.max()),
                    }
                else:
                    summary[key] = None
                values[key] = [_json_number(v) for v in value]
        elif value is None:
            summary[key] = None
    pass_list = row.get("pass")
    pass_rate = (float(np.mean(np.asarray(pass_list, dtype=float)))
                 if isinstance(pass_list, list) and pass_list else None)
    not_verified = bool(row.get("not_verified", False))
    guarded_available = bool(row.get("guarded_available", True))
    falls = int(row.get("falls", 0))
    guarded_cells = 1 if (guarded_available and not not_verified) else 0
    guarded_pass_rate = (pass_rate if guarded_cells else None)
    guarded_passed = (
        bool(pass_rate is not None and pass_rate >= GATES["min_pass_rate"]
             and falls <= GATES["max_falls"])
        if guarded_cells else None)
    return {
        "cell": cell_name,
        "group": group,
        "family": row.get("family"),
        "trials": int(row.get("trials", 0)),
        "falls": falls,
        "pass_rate": pass_rate,
        "arch": row.get("arch"),
        "not_verified": not_verified,
        "not_verified_cells": [cell_name] if not_verified else [],
        "guarded_cells": guarded_cells,
        "guarded_pass_rate": guarded_pass_rate,
        "guarded_passed": guarded_passed,
        "not_verified_reason": row.get("not_verified_reason"),
        "guarded_available": guarded_available,
        "guard": row.get("guard"),
        "values": values,
        "summary": summary,
        "legacy_metric_note": (
            "error_vel_xy/error_vel_yaw are legacy mixed-unit training-log "
            "metrics (not physical speed/heading errors); see "
            "reports/team/metrics/metrics_plan.md"),
    }


def load_actor(runner, path: Path):
    actor = runner.alg.actor
    try:
        device = next(actor.parameters()).device
    except (AttributeError, StopIteration):
        device = actor.obs_normalizer._mean.device
    saved = torch.load(path, map_location=device, weights_only=False)
    actor.load_state_dict(saved["actor_state_dict"])
    actor.eval()
    return actor


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cells", default="")
    p.add_argument("--groups", default="stand,straight,speed,angle,track")
    p.add_argument("--trials", type=int, default=GATES["trials_per_cell"])
    p.add_argument("--seed", type=int, default=1216)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--vision", action="store_true",
                   help="grade the vision variant of the track cells too")
    args = p.parse_args()

    torch.set_num_threads(2)
    configure_torch_backends()
    table = cells()
    chosen = [c.strip() for c in args.cells.split(",") if c.strip()] or None
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]

    cfg = roller_env.make_cfg(play=True)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg, device=args.device)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=CLIP)
    runner = MjlabOnPolicyRunner(wrapper, asdict(roller_env.runner_cfg()), device=args.device)
    actor = load_actor(runner, args.checkpoint)
    arch = detect_arch(env.command_manager.get_term("roller"))
    env.close()
    guard = load_profile_guard()
    guard_report = profile_guard_report(guard, arch)

    report = dict(checkpoint=str(args.checkpoint), seed=args.seed, trials=args.trials,
                  gates=GATES, speed_map=rc.speed_map().describe(),
                  vision=dict(hz=COURSE["vision_hz"], enabled=bool(args.vision)),
                  hardware_approved=False, groups={},
                  # R2-METRIC-02 additive fields (old keys above are unchanged)
                  arch=arch, metrics_version=METRICS_VERSION,
                  metrics_units=dict(METRICS_UNITS),
                  new_metrics_are_gates=False,
                  scope="flat_vision" if args.vision else "flat_truth",
                  cells=[],
                  # R2-METRIC-02B additive guard/not_verified fields
                  profile_guard=guard_report,
                  not_verified=list(guard_report["not_verified_cells"]))
    blocked = None
    group_cells = dict(GROUPS)
    if chosen:
        plan_groups = [("custom", chosen)]
    else:
        plan_groups = [(g, list(group_cells.get(g, ()))) for g in groups]
    for group, names in plan_groups:
        if not names:
            report["groups"][group] = dict(skipped="no cells")
            continue
        if blocked:
            report["groups"][group] = dict(skipped_prereq=blocked)
            continue
        rows = []
        for name in names:
            cell = table[name]
            row = run_cell(cell, actor, args.trials, args.seed, args.device,
                           vision=args.vision and cell["family"] == "track",
                           arch=arch)
            row["cell"] = name
            row = apply_profile_guard(row, name, arch, guard)
            rows.append(row)
            print(name, {k: v for k, v in row.items() if k not in ("pass",)}, flush=True)
            entry = cell_entry(name, group, row)
            report["cells"].append(entry)
            summary = entry["summary"]
            print("NEW_METRICS", name,
                  "speed_err", (summary.get("speed_err") or {}).get("mean"),
                  "heading_err", (summary.get("heading_err") or {}).get("mean"),
                  "yaw_rate_err", (summary.get("yaw_rate_err") or {}).get("mean")
                  if summary.get("yaw_rate_err") is not None else None,
                  "arch", arch, flush=True)
        verdict = summarise(rows, group)
        report["groups"][group] = verdict
        print("GROUP", verdict["group"], "pass_rate", verdict["pass_rate"],
              "falls", verdict["falls"], "passed", verdict["passed"], flush=True)
        if not verdict["passed"]:
            blocked = group
    report["stopped_at"] = blocked
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
