"""Gait / stability shaping **v2 (candidate)** for the MaixCAM Duck roller course.

This is a *drop-in compatible* candidate for ``integrated/gait.py``: it exposes
the same public API (``gait_reward`` / ``gait_breakdown`` / ``gait_eval`` /
``reset_state`` / ``gait_term`` / ``probe`` / ``describe``) and keeps the eight
legacy metric keys (glide, push, slip, airborne, bounce, chatter, shake,
camera) so ``roller_env.py`` can log ``Episode_Metrics/gait_*`` without a
key error.  It lives in ``reports/team/gait_v2/`` on purpose; nothing here
touches the shared modules.

Why v2
------
v1 `glide` preferred DOUBLE support (support_q = 0.6 single, 1.0 double) and
charged a contact-frequency `chatter` penalty.  The official reference
(``12_复刻参考/.../microduck_velocity_rollers_env_cfg.py`` ~253-328) does the
opposite: ``glide`` requires exactly one blade down, ``single_support`` pays
the stride and mildly penalises both-down while pushing, and a
``contact_frequency`` penalty was explicitly reverted because it pushes
towards never lifting a foot (the swizzle).

v2 therefore flips the support preference and replaces the cadence tax:

positive
    glide       exactly ONE truck loaded, body moving, wheels rolling, legs
                quiet  -> single-support coast/glide (0 for double support)
    push        a push is commanded, exactly ONE truck loaded, wheels rolling
                with the body  -> the stride/push phase
    swing       the lifted side has been off the ground for a sane window
                (0.15-0.45 s) while pushing -> calm cadence, replaces chatter
negative
    double_push both trucks loaded while a push is commanded -> anti-swizzle.
                Scaled by speed_ref/0.20 so stand/coast (speed_ref=0) and
                brake cost nothing; `brake` is excluded through `moving`.
    symmetry    cumulative left/right swing-time imbalance |L-R|/(L+R+eps)
                -> one-leg farming is taxed, and the three stride positives
                are multiplied by (1 - 0.75*imbalance) so a permanently
                one-sided stride loses most of its reward.
    slip, airborne, bounce, shake, camera
                unchanged from v1 (P1 constants) - safety/posture terms.
    chatter     still computed and logged, weight 0: diagnostic only.  The
                official config reverted contact-frequency penalties.

No sensor fallback: if the contact sensor is missing, v2 degrades to v1's
double-support glide/push (so the term stays finite and positive when moving)
and disables the support-conditioned double_push/symmetry/swing terms.

The module is pure PyTorch and duck-types the live environment.  It does not
import ``integrated.gait`` or mjlab, and it uses its own state attribute
``_gait_state_v2`` so v1 and v2 can run side by side in a CPU comparison.

    gait_reward(env, batch)          -> FloatTensor [N]
    gait_breakdown(env, batch)       -> dict[str, FloatTensor [N]]
    gait_eval(env, batch)            -> (total, breakdown)
    reset_state(env)                 -> drop cached per-env filter state
    gait_term(env)                   -> RewardTermCfg adapter (rolls "roller")
    describe()                       -> plain dict for logs/READMEs
"""
from __future__ import annotations

import math
from typing import Mapping

import torch

# --------------------------------------------------------------------- tuning
# Signed weights; every term below is normalised to [0, 1] before weighting.
# Same magnitude philosophy as v1: positive stride terms can add ~+3.4/step,
# negative terms can cost ~-9.4/step before the 0.35 reward-term weight.
WEIGHTS: dict[str, float] = {
    # legacy metric keys (kept first for readability; all still exist)
    "glide": 1.8,          # single-support coasting, quiet legs
    "push": 0.9,           # single-support propulsive stride
    "slip": -1.5,          # wheel/ground mismatch (unchanged)
    "airborne": -2.5,      # both trucks off the ground (unchanged)
    "bounce": -1.2,        # vertical trunk vibration (unchanged)
    "chatter": 0.0,        # DIAGNOSTIC ONLY: official reverted contact_frequency
    "shake": -1.5,         # high-pass roll/pitch (unchanged)
    "camera": -1.0,        # high-pass head/neck speed (unchanged)
    # v2 additions
    "swing": 0.7,          # lifted-side air time inside [0.15, 0.45] s while pushing
    "double_push": -0.8,   # both trucks loaded while a push is commanded
    "symmetry": -0.8,      # cumulative L/R swing-time imbalance
    # zero-weight diagnostics (logged, never contribute to the total)
    "single": 0.0,         # fraction of steps with exactly one truck loaded
    "double": 0.0,         # fraction of steps with both trucks loaded
    "fallen": 0.0,
}

WHEEL_RADIUS_M = 0.0175          # m, from the reference roller model
CONTACT_SENSOR = "feet_ground_contact"
CONTACT_FORCE_N = 0.20           # below this a truck counts as unloaded
MOTION_SCALE_MPS = 0.08          # "moving" smoothstep scale for glide (P1)
PUSH_MOTION_SCALE_MPS = 0.10     # scale for the push term (P1)
SWING_MOTION_SCALE_MPS = 0.08    # speed gate for the swing reward
SLIP_DEADBAND_MPS = 0.03         # wheel radius / contact geometry uncertainty
SLIP_SCALE_MPS = 0.10            # mismatch that counts as half slip
AIR_GRACE_S = 0.06               # both trucks may unload together this long
AIR_SOFT_S = 0.10                # extra airtime that saturates the penalty
BOOT_GRACE_S = 0.25              # ignore the spawn drop after a reset
BOUNCE_SCALE_MPS = 0.06          # high-pass vertical speed that counts
SHAKE_SCALE_RADPS = 0.70         # high-pass roll/pitch rate that counts
CAMERA_SCALE_RADPS = 0.90        # high-pass neck/head speed that counts
LEG_QUIET_SCALE_RADPS = 3.0      # leg joint RMS that fully kills glide quiet
CHATTER_HZ = 6.0                 # diagnostic threshold only (weight 0)
TAU_BODY_S = 0.03                # high-pass time constant, body rotation (P1)
TAU_BOUNCE_S = 0.025             # high-pass time constant, vertical motion (P1)
TAU_CAMERA_S = 0.025             # high-pass time constant, head joints (P1)
STEP_DT_DEFAULT = 0.02

# v2-only constants
SWING_MIN_S = 0.15               # official skating_air_time lower bound
SWING_MAX_S = 0.45               # official skating_air_time upper bound
DOUBLE_PUSH_REF_MPS = 0.20       # speed_ref that earns the full double_push tax
SYMMETRY_EPS_S = 0.10            # softens the imbalance ratio early in an episode
SYMMETRY_GATE = 0.75             # max fraction of stride reward removed at |L-R|/(L+R)=1
# Contact flicker guard: a raw side must disagree with the debounced state for
# this long before the gait state flips.  0.0 = use the raw sensor directly.
# Rationale: the current policy logs gait_chatter ~= 0.51 at the 6 Hz/12 Hz
# ramp, which is ~97% of the term's theoretical mean maximum (0.53) -> the
# support slot is toggling at >= 12 changes/s.  A 60 ms debounce ignores
# 1-2 step contact drop-outs and brief (<= 0.04 s) double-support transfers
# while keeping real 0.15-0.45 s single-support phases.  Set to 0.0 to A/B
# the pure formula change.
SUPPORT_DEBOUNCE_S = 0.06

STATE_ATTR = "_gait_state_v2"


# ------------------------------------------------------------------ internals
def _sat(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Smooth saturation in [0, 1): 0 at 0, 0.5 at `scale`, -> 1 above."""
    if scale <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}")
    r = (x / scale).clamp(-1.0e5, 1.0e5)
    return 1.0 - 1.0 / (1.0 + r * r)


def _finite(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _vector(value, n: int, device, default: float = 0.0) -> torch.Tensor:
    """Any per-env quantity -> finite float32 [N], with a safe default."""
    if value is None:
        return torch.full((n,), float(default), device=device)
    t = value if torch.is_tensor(value) else torch.as_tensor(value)
    t = t.to(device=device, dtype=torch.float32)
    t = _finite(t).reshape(-1)
    if t.numel() != n:
        raise ValueError(f"gait: expected a per-env tensor of length {n}, got {t.numel()}")
    return t


def _matrix(value, n: int, device) -> torch.Tensor | None:
    if value is None:
        return None
    t = value if torch.is_tensor(value) else torch.as_tensor(value)
    t = _finite(t.to(device=device, dtype=torch.float32))
    if t.ndim == 1:
        t = t.reshape(-1, 1)
    if t.ndim != 2 or t.shape[0] != n:
        raise ValueError(f"gait: expected joint data shaped [{n}, J], got {tuple(t.shape)}")
    return t


def _flags(value, n: int, device) -> torch.Tensor:
    if value is None:
        return torch.zeros(n, dtype=torch.bool, device=device)
    t = value if torch.is_tensor(value) else torch.as_tensor(value, device=device)
    t = t.to(device=device).reshape(-1).to(torch.bool)
    if t.numel() != n:
        raise ValueError(f"gait: expected a flag tensor of length {n}, got {t.numel()}")
    return t


def _robot(env):
    scene = getattr(env, "scene", None)
    if scene is None:
        raise TypeError("gait: env.scene is missing")
    try:
        return scene["robot"]
    except (KeyError, TypeError):
        robot = getattr(scene, "robot", None)
        if robot is None:
            raise KeyError("gait: env.scene['robot'] is missing") from None
        return robot


def _sensor(env, name: str):
    scene = getattr(env, "scene", None)
    if scene is None:
        return None
    sensors = getattr(scene, "sensors", None)
    if sensors is not None:
        try:
            return sensors[name]
        except (KeyError, TypeError):
            pass
    try:
        return scene[name]
    except (KeyError, TypeError):
        return None


def _slots(x: torch.Tensor, force: bool) -> torch.Tensor:
    """Contact data -> (N, 2) float slots, tolerating (N,K,1)/(N,K,1,3)."""
    t = x if torch.is_tensor(x) else torch.as_tensor(x)
    t = _finite(t.to(dtype=torch.float32))
    if force:
        if t.ndim >= 3 and t.shape[-1] == 3:
            t = torch.linalg.vector_norm(t, dim=-1)
        while t.ndim > 2 and t.shape[-1] == 1:
            t = t.squeeze(-1)
    else:
        while t.ndim > 2 and t.shape[-1] == 1:
            t = t.squeeze(-1)
        if t.ndim == 1:
            t = t.reshape(-1, 1)
    if t.ndim > 2:
        t = t.reshape(t.shape[0], -1)
    if t.ndim != 2:
        raise ValueError(f"gait: cannot interpret contact data shaped {tuple(t.shape)}")
    if t.shape[1] < 2:
        pad = t.new_zeros(t.shape[0], 2 - t.shape[1])
        t = torch.cat((t, pad), dim=-1)
    return t[:, :2]


def _contact_support(env, n: int, device) -> torch.Tensor | None:
    """(N, 2) bool: each truck group actually carries load, or None if no sensor."""
    sensor = _sensor(env, CONTACT_SENSOR)
    if sensor is None:
        return None
    data = getattr(sensor, "data", None)
    found = getattr(data, "found", None) if data is not None else None
    if found is None:
        return None
    found = _slots(found, force=False)
    if found.shape[0] != n:
        raise ValueError(f"gait: contact sensor has {found.shape[0]} rows, batch has {n}")
    support = found.to(device=device) > 0.5
    force = getattr(data, "force", None)
    if force is not None:
        force = _slots(force, force=True)
        if force.shape != support.shape:
            raise ValueError(
                f"gait: contact force shape {tuple(force.shape)} does not match "
                f"found {tuple(support.shape)}"
            )
        support = support & (force.to(device=device) >= CONTACT_FORCE_N)
    return support


def _resolve_ids(asset, device) -> dict:
    """Wheel / leg / head joint indices by name; None groups are harmless."""
    names = getattr(asset, "joint_names", None)
    if names is None:
        return {"wheels": None, "left": None, "right": None, "leg": None, "head": None}
    names = [str(name) for name in names]

    def pick(pred):
        return [i for i, name in enumerate(names) if pred(name)]

    wheels = pick(lambda name: name.startswith("passive_") and "wheel" in name)
    left = pick(lambda name: "wheel" in name and ("LF" in name or "LR" in name))
    right = pick(lambda name: "wheel" in name and ("RF" in name or "RR" in name))
    if not left or not right or len(left) + len(right) != len(wheels):
        left = right = []        # unknown layout -> use the all-wheel mean
    leg = pick(lambda name: not name.startswith("passive_")
               and any(key in name for key in ("hip", "knee", "ankle")))
    head = pick(lambda name: any(key in name for key in
                                 ("neck_pitch", "head_pitch", "head_yaw", "head_roll")))

    def ids(values):
        if not values:
            return None
        return torch.tensor(values, dtype=torch.long, device=device)

    return {"wheels": ids(wheels), "left": ids(left), "right": ids(right),
            "leg": ids(leg), "head": ids(head)}


def _new_state(n: int, device) -> dict:
    zero = lambda *shape: torch.zeros(*shape, device=device)
    return {
        "n": n,
        "device": device,
        "cache_tag": None,
        "cache": None,
        "fallback_tag": 0,
        "ids": None,
        "age": zero(n),
        "both_air": zero(n),
        "z0": zero(n),
        "seen": torch.zeros(n, dtype=torch.bool, device=device),
        "ema_ang": zero(n, 2),
        "ema_vz": zero(n),
        "ema_head": zero(n, 4),
        "prev_support": torch.zeros(n, 2, dtype=torch.bool, device=device),
        "chatter_count": zero(n),
        "chatter_time": zero(n),
        # v2: debounced support (flicker guard) state
        "stable_support": torch.zeros(n, 2, dtype=torch.bool, device=device),
        "stable_flip": zero(n, 2),
        # v2: current continuous unloaded time per side [N, 2]
        "air_side": zero(n, 2),
        # v2: cumulative unloaded time per side this episode [N, 2]
        "swing_accum": zero(n, 2),
    }


def _state(env, n: int, device) -> dict:
    state = getattr(env, STATE_ATTR, None)
    if state is None or state.get("n") != n or state.get("device") != device:
        state = _new_state(n, device)
        setattr(env, STATE_ATTR, state)
    return state


def _tag(env, state) -> tuple:
    """Cheap per-step identity so a reward + a breakdown share one update."""
    counter = getattr(env, "common_step_counter", None)
    if counter is not None:
        try:
            return ("counter", int(counter))
        except (TypeError, ValueError):
            pass
    buf = getattr(env, "episode_length_buf", None)
    if buf is not None:
        return ("buf", tuple(int(v) for v in buf.reshape(-1).tolist()))
    state["fallback_tag"] += 1
    return ("call", state["fallback_tag"])


def _reset_mask(env, batch, n: int, device) -> torch.Tensor:
    buf = getattr(env, "episode_length_buf", None)
    if buf is not None:
        return _flags(buf <= 1, n, device)
    return _flags(getattr(batch, "discontinuity", None), n, device)


# -------------------------------------------------------------------- compute
def _compute(env, batch, state) -> dict:
    asset = _robot(env)
    data = getattr(asset, "data", None)
    if data is None:
        raise TypeError("gait: env.scene['robot'].data is missing")

    vx_t = getattr(batch, "vx", None)
    if vx_t is None:
        raise TypeError("gait: batch.vx is required")
    n = int(vx_t.numel()) if torch.is_tensor(vx_t) else int(torch.as_tensor(vx_t).numel())
    device = getattr(env, "device", None) or (vx_t.device if torch.is_tensor(vx_t) else torch.device("cpu"))
    dt = float(getattr(env, "step_dt", STEP_DT_DEFAULT))
    if not math.isfinite(dt) or dt <= 0.0:
        dt = STEP_DT_DEFAULT

    vx = _vector(vx_t, n, device)
    vy = _vector(getattr(batch, "vy", None), n, device)
    up = _vector(getattr(batch, "up", None), n, device, default=1.0)
    speed_ref = _vector(getattr(batch, "speed_ref", None), n, device)
    brake = _flags(getattr(batch, "brake", None), n, device)
    fallen = _flags(getattr(batch, "fallen", None), n, device)
    reset = _reset_mask(env, batch, n, device)

    planar = torch.sqrt(vx.square() + vy.square())
    alive_bool = (~fallen) & (up > 0.5)
    alive = alive_bool.to(torch.float32)

    # --- raw robot state ---------------------------------------------------
    jvel = _matrix(getattr(data, "joint_vel", None), n, device)
    if state["ids"] is None:
        state["ids"] = _resolve_ids(asset, device)
    ids = state["ids"]

    wheels_ok = jvel is not None and ids["wheels"] is not None
    if wheels_ok:
        omega = jvel[:, ids["wheels"]]
        v_roll = omega.mean(dim=-1) * WHEEL_RADIUS_M
        if ids["left"] is not None:
            v_left = jvel[:, ids["left"]].mean(dim=-1) * WHEEL_RADIUS_M
            v_right = jvel[:, ids["right"]].mean(dim=-1) * WHEEL_RADIUS_M
        else:
            v_left = v_right = v_roll
    else:
        v_roll = torch.zeros(n, device=device)
        v_left = v_right = v_roll

    if jvel is not None and ids["leg"] is not None and ids["leg"].numel():
        leg_rms = torch.sqrt(jvel[:, ids["leg"]].square().mean(dim=-1).clamp_min(0.0))
    else:
        leg_rms = torch.zeros(n, device=device)

    head_rms = torch.zeros(n, device=device)
    head_vel = None
    if jvel is not None and ids["head"] is not None and ids["head"].numel():
        head_vel = jvel[:, ids["head"]]

    ang_b = getattr(data, "root_link_ang_vel_b", None)
    if ang_b is None:
        ang_w = getattr(data, "root_link_ang_vel_w", None)
        if ang_w is None:
            ang = torch.zeros(n, 3, device=device)
        else:
            ang = _matrix(ang_w, n, device)
    else:
        ang = _matrix(ang_b, n, device)
    if ang is None:
        ang = torch.zeros(n, 3, device=device)
    if ang.shape[1] < 3:
        ang = torch.cat((ang, torch.zeros(n, 3 - ang.shape[1], device=device)), dim=-1)
    ang_xy = ang[:, :2]

    lin_w = getattr(data, "root_link_lin_vel_w", None)
    vz = _vector(lin_w[:, 2] if lin_w is not None else None, n, device)

    pos_w = getattr(data, "root_link_pos_w", None)
    z = _vector(pos_w[:, 2] if pos_w is not None else None, n, device)

    support = _contact_support(env, n, device)
    support_observed = support is not None
    first = reset | ~state["seen"]
    z0 = torch.where(reset | ~state["seen"], z, state["z0"])
    state["z0"] = z0
    state["seen"] = torch.ones(n, dtype=torch.bool, device=device)
    if support is None:
        jump = torch.relu(z - z0 - 0.02)
        both_air_now = jump > 0.01
        support = torch.ones(n, 2, dtype=torch.bool, device=device)
        support[:, 0] = ~both_air_now
        support[:, 1] = ~both_air_now
    else:
        both_air_now = ~support.any(dim=-1)

    # --- support debounce (v2) ---------------------------------------------
    raw_support = support
    if support_observed and SUPPORT_DEBOUNCE_S > 0.0:
        same = raw_support == state["stable_support"]
        pending = torch.where(same, torch.zeros_like(state["stable_flip"]),
                              state["stable_flip"] + dt)
        flip_now = pending >= (SUPPORT_DEBOUNCE_S - 1.0e-9)
        stable = torch.where(flip_now, raw_support, state["stable_support"])
        pending = torch.where(flip_now, torch.zeros_like(pending), pending)
        stable = torch.where(first.unsqueeze(-1), raw_support, stable)
        pending = torch.where(first.unsqueeze(-1), torch.zeros_like(pending), pending)
        state["stable_support"] = stable
        state["stable_flip"] = pending
    else:
        stable = raw_support
        if support_observed:
            state["stable_support"] = raw_support
            state["stable_flip"] = torch.zeros_like(state["stable_flip"])

    # --- filters (exactly one update per control step) ---------------------
    state["age"] = torch.where(reset, torch.zeros(n, device=device), state["age"] + dt)
    booted = state["age"] > BOOT_GRACE_S

    beta_body = dt / (TAU_BODY_S + dt)
    state["ema_ang"] = torch.where(
        reset.unsqueeze(-1), ang_xy,
        state["ema_ang"] + (ang_xy - state["ema_ang"]) * beta_body,
    )
    hp_ang = ang_xy - state["ema_ang"]

    beta_bounce = dt / (TAU_BOUNCE_S + dt)
    state["ema_vz"] = torch.where(
        reset, vz, state["ema_vz"] + (vz - state["ema_vz"]) * beta_bounce
    )
    hp_vz = vz - state["ema_vz"]

    if head_vel is not None:
        if state["ema_head"].shape[1] != head_vel.shape[1]:
            state["ema_head"] = torch.zeros_like(head_vel)
        beta_cam = dt / (TAU_CAMERA_S + dt)
        state["ema_head"] = torch.where(
            reset.unsqueeze(-1), head_vel,
            state["ema_head"] + (head_vel - state["ema_head"]) * beta_cam,
        )
        head_rms = torch.sqrt(
            (head_vel - state["ema_head"]).square().mean(dim=-1).clamp_min(0.0)
        )

    # --- support bookkeeping ----------------------------------------------
    n_sup = support.to(torch.float32).sum(dim=-1)
    contact_any = (n_sup >= 1.0).to(torch.float32)
    n_stable = stable.to(torch.float32).sum(dim=-1)
    if support_observed:
        single_bool = n_stable == 1.0
        double_bool = n_stable >= 2.0
    else:
        # cannot observe support -> never claim a stride, never punish double
        single_bool = torch.zeros(n, dtype=torch.bool, device=device)
        double_bool = n_sup >= 2.0
    single = single_bool.to(torch.float32)
    double = double_bool.to(torch.float32)

    air = torch.where(
        both_air_now & booted & alive_bool,
        state["both_air"] + dt,
        torch.zeros(n, device=device),
    )
    state["both_air"] = air

    # v2: per-side current unloaded time + cumulative swing time
    unloaded = (~support).to(torch.float32)
    unloaded_stable = (~stable).to(torch.float32)
    active = (booted & alive_bool).unsqueeze(-1).to(torch.float32)
    air_side = torch.where(
        reset.unsqueeze(-1) | (active == 0.0),
        torch.zeros_like(state["air_side"]),
        torch.where(support, torch.zeros_like(state["air_side"]), state["air_side"] + dt),
    )
    state["air_side"] = air_side
    swing_accum = torch.where(
        reset.unsqueeze(-1),
        torch.zeros_like(state["swing_accum"]),
        state["swing_accum"] + unloaded_stable * dt * active,
    )
    state["swing_accum"] = swing_accum

    if support_observed:
        swing_total = swing_accum.sum(dim=-1)
        imbalance = (swing_accum[:, 0] - swing_accum[:, 1]).abs() / (
            swing_total + SYMMETRY_EPS_S
        )
        imbalance = imbalance.clamp(0.0, 1.0)
    else:
        imbalance = torch.zeros(n, device=device)
    balance = 1.0 - SYMMETRY_GATE * imbalance

    prev_support = torch.where(reset.unsqueeze(-1), support, state["prev_support"])
    changed = (support != prev_support).any(dim=-1) & ~reset
    count = torch.where(reset, torch.zeros(n, device=device),
                        state["chatter_count"] + changed.to(torch.float32))
    ctime = torch.where(reset, torch.zeros(n, device=device), state["chatter_time"] + dt)
    freq = count / ctime.clamp_min(0.2)
    chatter_on = (ctime > 0.5) & ~reset
    chatter = (torch.relu(freq - CHATTER_HZ) / CHATTER_HZ).clamp(0.0, 1.0) * chatter_on.to(torch.float32)
    rollover = ctime >= 1.0
    state["chatter_count"] = torch.where(rollover, torch.zeros(n, device=device), count)
    state["chatter_time"] = torch.where(rollover, torch.zeros(n, device=device), ctime)
    state["prev_support"] = support

    # --- rolling / slip ----------------------------------------------------
    if wheels_ok:
        side_roll = torch.stack((v_left, v_right), dim=-1)
        roll_sum = (support.to(torch.float32) * side_roll).sum(dim=-1)
        # v2 fix: push alignment only looks at the SUPPORTED side's wheels
        v_roll_sup = torch.where(n_sup >= 1.0, roll_sum / n_sup.clamp_min(1.0), v_roll)
        side_mismatch = torch.stack(((v_left - vx).abs(), (v_right - vx).abs()), dim=-1)
        mismatch = ((support.to(torch.float32) * side_mismatch).sum(dim=-1)
                    / n_sup.clamp_min(1.0))
        mismatch = torch.where(n_sup >= 1.0, mismatch, (v_roll - vx).abs())
        mismatch = _finite(mismatch)
    else:
        # No wheel joints exposed: never punish motion for an unobservable
        # quantity.  `glide`/`push` keep working through body speed + support.
        mismatch = torch.zeros(n, device=device)
        v_roll_sup = v_roll

    moving = (speed_ref > 0.025) & ~brake
    motion = _sat(planar, MOTION_SCALE_MPS)
    quiet = 1.0 - _sat(leg_rms, LEG_QUIET_SCALE_RADPS)
    if wheels_ok:
        rolling_q = 1.0 - _sat(torch.relu(mismatch - SLIP_DEADBAND_MPS), SLIP_SCALE_MPS)
        rolling_q = torch.where(n_sup >= 1.0, rolling_q, torch.ones_like(rolling_q))
        align = (v_roll_sup * vx) / (v_roll_sup.abs() * vx.abs() + 1.0e-3)
        align = align.clamp(0.0, 1.0)
    else:
        rolling_q = torch.ones(n, device=device)
        align = torch.ones(n, device=device)

    push_motion = _sat(planar, PUSH_MOTION_SCALE_MPS)
    swing_motion = _sat(planar, SWING_MOTION_SCALE_MPS)
    cmd_scale = (speed_ref / DOUBLE_PUSH_REF_MPS).clamp(0.0, 1.0)

    # --- terms (all bounded in [0, 1] before weighting) -------------------
    if support_observed:
        glide = single * motion * rolling_q * (0.5 + 0.5 * quiet) * balance
        push = (single * moving.to(torch.float32) * rolling_q * align
                * push_motion * balance)
        in_window = ((air_side > SWING_MIN_S) & (air_side < SWING_MAX_S)).any(dim=-1)
        swing = (single * in_window.to(torch.float32) * moving.to(torch.float32)
                 * swing_motion * rolling_q * balance)
        double_push = double * moving.to(torch.float32) * cmd_scale
        symmetry = imbalance
    else:
        # Degrade to v1's double-support shaping when contact is unobservable.
        contact = contact_any
        glide = motion * rolling_q * (0.5 + 0.5 * quiet) * contact
        push = (moving.to(torch.float32) * contact * rolling_q * align * push_motion)
        swing = torch.zeros(n, device=device)
        double_push = torch.zeros(n, device=device)
        symmetry = torch.zeros(n, device=device)

    slip = contact_any * _sat(torch.relu(mismatch - SLIP_DEADBAND_MPS), SLIP_SCALE_MPS)
    if not wheels_ok:
        slip = torch.zeros(n, device=device)
    airborne = _sat(torch.relu(air - AIR_GRACE_S), AIR_SOFT_S)
    bounce = contact_any * _sat(hp_vz.abs(), BOUNCE_SCALE_MPS)
    shake = _sat(torch.linalg.vector_norm(hp_ang, dim=-1), SHAKE_SCALE_RADPS)
    camera = _sat(head_rms, CAMERA_SCALE_RADPS)
    dead = (~alive_bool).to(torch.float32)

    mask = alive
    out = {
        "glide": glide * mask,
        "push": push * mask,
        "slip": slip * mask,
        "airborne": airborne * mask,
        "bounce": bounce * mask,
        "chatter": chatter * mask,
        "shake": shake * mask,
        "camera": camera * mask,
        "swing": swing * mask,
        "double_push": double_push * mask,
        "symmetry": symmetry * mask,
        "single": single * mask,
        "double": double * mask,
        "fallen": dead,
    }
    return {name: _finite(value) for name, value in out.items()}


# ----------------------------------------------------------------------- API
def gait_breakdown(env, batch) -> dict:
    """Per-term tensors for this control step, keyed exactly like WEIGHTS."""
    vx_t = getattr(batch, "vx", None)
    if vx_t is None:
        raise TypeError("gait: batch.vx is required")
    n = int(vx_t.numel()) if torch.is_tensor(vx_t) else int(torch.as_tensor(vx_t).numel())
    device = getattr(env, "device", None) or (
        vx_t.device if torch.is_tensor(vx_t) else torch.device("cpu")
    )
    state = _state(env, n, device)
    tag = _tag(env, state)
    if state["cache_tag"] == tag and state["cache"] is not None:
        return dict(state["cache"])
    with torch.no_grad():
        parts = _compute(env, batch, state)
    state["cache_tag"] = tag
    state["cache"] = parts
    return dict(parts)


def _combine(parts: Mapping[str, torch.Tensor], weights: Mapping[str, float] | None) -> torch.Tensor:
    table = WEIGHTS if weights is None else weights
    first = next(iter(parts.values()))
    total = torch.zeros_like(first)
    for name, value in parts.items():
        weight = float(table.get(name, 0.0)) if hasattr(table, "get") else 0.0
        if weight:
            total = total + value * weight
    return _finite(total)


def gait_reward(env, batch, weights: Mapping[str, float] | None = None) -> torch.Tensor:
    """Signed gait shaping for this control step, shape [N].

    `weights` overrides individual entries of WEIGHTS (missing entries default
    to 0 when an override is supplied).
    """
    return _combine(gait_breakdown(env, batch), weights)


def gait_eval(env, batch, weights: Mapping[str, float] | None = None):
    """Return (total, breakdown) from a single snapshot - preferred for logging."""
    parts = gait_breakdown(env, batch)
    return _combine(parts, weights), parts


def reset_state(env) -> None:
    """Forget cached filters for this env (evaluator reuse / debugging)."""
    if hasattr(env, STATE_ATTR):
        delattr(env, STATE_ATTR)


def probe(env) -> dict:
    """Introspect the live env; read-only, does not advance any filter state."""
    info = {
        "contact_sensor": None,
        "contact_shape": None,
        "n_joints": None,
        "wheel_joints": [],
        "leg_joints": [],
        "head_joints": [],
    }
    try:
        asset = _robot(env)
        names = [str(name) for name in (getattr(asset, "joint_names", None) or [])]
        ids = _resolve_ids(asset, getattr(env, "device", torch.device("cpu")))
        pick = lambda key: ([names[i] for i in ids[key].tolist()]
                            if ids[key] is not None else [])
        info.update(n_joints=len(names), wheel_joints=pick("wheels"),
                    leg_joints=pick("leg"), head_joints=pick("head"))
    except Exception as error:                       # pragma: no cover - live env
        info["error"] = f"{type(error).__name__}: {error}"
        return info
    sensor = _sensor(env, CONTACT_SENSOR)
    if sensor is not None:
        found = getattr(getattr(sensor, "data", None), "found", None)
        info["contact_sensor"] = CONTACT_SENSOR
        info["contact_shape"] = tuple(found.shape) if torch.is_tensor(found) else None
    return info


def gait_term(env) -> torch.Tensor:
    """RewardTermCfg adapter compatible with `roller_env.py` (term "roller")."""
    term = env.command_manager.get_term("roller")
    return gait_reward(env, term.batch(env))


def describe() -> dict:
    """Static description for logs / READMEs; no env instance required."""
    return {
        "version": "v2-candidate",
        "terms": list(WEIGHTS),
        "weights": dict(WEIGHTS),
        "positive": ["glide", "push", "swing"],
        "penalties": ["slip", "airborne", "bounce", "shake", "camera",
                      "double_push", "symmetry"],
        "diagnostics": ["chatter", "single", "double"],
        "wheel_radius_m": WHEEL_RADIUS_M,
        "contact_sensor": CONTACT_SENSOR,
        "contact_force_n": CONTACT_FORCE_N,
        "air_grace_s": AIR_GRACE_S,
        "swing_window_s": [SWING_MIN_S, SWING_MAX_S],
        "double_push_ref_mps": DOUBLE_PUSH_REF_MPS,
        "symmetry_eps_s": SYMMETRY_EPS_S,
        "symmetry_gate": SYMMETRY_GATE,
        "support_debounce_s": SUPPORT_DEBOUNCE_S,
        "chatter_hz": CHATTER_HZ,
        "note": "per control step; the reward manager applies dt once",
    }
