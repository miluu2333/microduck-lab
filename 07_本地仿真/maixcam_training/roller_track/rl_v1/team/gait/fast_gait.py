"""Fast, zero-sync equivalent of team/gait/gait.py.

Why this file
-------------
`gait.py` is the readable reference.  At 512/1024 worlds each avoidable
host<->device synchronization and each redundant kernel is visible in sampler
time, so this module re-implements the same shaping reward with:

* no per-environment Python loop and no `.item()/.tolist()/.cpu()/.numpy()`
  (or `int(tensor)`) anywhere in the per-step path - every quantity is a [N]
  tensor operation;
* one cached snapshot per step, keyed on the Python *int*
  `env.common_step_counter`, so `gait_reward` followed by `gait_breakdown`
  updates the filters once (the gait.py contract) without ever syncing.  If the
  counter is a tensor or missing, the cache is disabled instead of syncing -
  call `gait_eval` once per step in that case;
* zero-weight terms are not folded into the default total;
* side sums instead of `torch.stack`, and squared magnitudes instead of an
  explicit sqrt followed by a square (`_sat(||x||, s)` == `_sat2(||x||^2, s^2)`).

Semantics are otherwise identical; test_fast_gait.py cross-checks every term
and the total against gait.py on the same fake environment.

Conventions (checked in the roller XML and reference mdp.py)
------------------------------------------------------------
* `joint_vel` is rad/s (MuJoCo hinge), so `v_roll = omega * 0.0175` m/s.
* all four passive wheels spin positive for forward motion; per-wheel signs are
  in WHEEL_SIGNS (LF, LR, RF, RR), so a hardware flip is a one-line change.
* contact slots are left ankle subtree first, right second; each slot nets that
  truck's two tires, so two slots = four-wheel support.
* `root_link_ang_vel_b` is rad/s, `root_link_lin_vel_w` m/s.

No benchmark was run in this session; REVIEW2.md states that explicitly.
"""
from __future__ import annotations

from typing import Mapping

import torch

# Mirror of gait.WEIGHTS; test_fast_gait.py asserts equality of all constants.
WEIGHTS: dict[str, float] = {
    "glide": 1.2,
    "push": 0.8,
    "slip": -1.5,
    "airborne": -2.5,
    "bounce": -1.2,
    "chatter": -0.8,
    "shake": -1.5,
    "camera": -1.0,
    "fallen": 0.0,
}

WHEEL_RADIUS_M = 0.0175
WHEEL_SIGNS = (1.0, 1.0, 1.0, 1.0)              # LF, LR, RF, RR: +1 = forward
WHEEL_NAMES = (
    "passive_LF_wheel", "passive_LR_wheel",
    "passive_RF_wheel", "passive_RR_wheel",
)
CONTACT_SENSOR = "feet_ground_contact"
CONTACT_FORCE_N = 0.20
MOTION_SCALE_MPS = 0.15
PUSH_MOTION_SCALE_MPS = 0.20
SLIP_DEADBAND_MPS = 0.03
SLIP_SCALE_MPS = 0.10
AIR_GRACE_S = 0.06
AIR_SOFT_S = 0.10
BOOT_GRACE_S = 0.25
BOUNCE_SCALE_MPS = 0.06
SHAKE_SCALE_RADPS = 0.70
CAMERA_SCALE_RADPS = 0.90
LEG_QUIET_SCALE_RADPS = 3.0
CHATTER_HZ = 4.0
TAU_BODY_S = 0.06
TAU_BOUNCE_S = 0.05
TAU_CAMERA_S = 0.05
STEP_DT_DEFAULT = 0.02

STATE_ATTR = "_fast_gait_state_v1"

# Squared scales: _sat(x, s) == _sat2(x * x, s * s), no sqrt in the hot path.
_MOTION_SQ = MOTION_SCALE_MPS ** 2
_PUSH_SQ = PUSH_MOTION_SCALE_MPS ** 2
_SLIP_SQ = SLIP_SCALE_MPS ** 2
_BOUNCE_SQ = BOUNCE_SCALE_MPS ** 2
_SHAKE_SQ = SHAKE_SCALE_RADPS ** 2
_CAMERA_SQ = CAMERA_SCALE_RADPS ** 2
_LEG_SQ = LEG_QUIET_SCALE_RADPS ** 2
_AIR_SQ = AIR_SOFT_S ** 2
_FORCE_SQ = CONTACT_FORCE_N ** 2

def _sat2(x_sq, scale_sq):
    """1 - 1/(1 + x_sq/scale_sq), i.e. gait._sat(||x||, sqrt(scale_sq))."""
    r = (x_sq / scale_sq).clamp(0.0, 1.0e10)
    return 1.0 - 1.0 / (1.0 + r)


def _finite(x):
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _col(value, n, device, default=0.0):
    """Any per-env quantity -> finite float32 [N] on `device`."""
    if value is None:
        return torch.full((n,), float(default), device=device)
    t = value if torch.is_tensor(value) else torch.as_tensor(value)
    if t.dtype != torch.float32:
        t = t.to(dtype=torch.float32)
    if t.device != device:
        t = t.to(device=device)
    if t.ndim != 1:
        t = t.reshape(-1)
    if t.numel() != n:
        raise ValueError(f"fast_gait: expected {n} values, got {t.numel()}")
    return _finite(t)


def _flag(value, n, device):
    """Any per-env boolean -> bool [N] on `device`."""
    if value is None:
        return torch.zeros(n, dtype=torch.bool, device=device)
    t = value if torch.is_tensor(value) else torch.as_tensor(value)
    if t.device != device:
        t = t.to(device=device)
    t = t.reshape(-1)
    if t.numel() != n:
        raise ValueError(f"fast_gait: expected {n} flags, got {t.numel()}")
    return t if t.dtype == torch.bool else t.to(torch.bool)


def _mat(value, n, device):
    """Joint matrix [N, J] -> finite float32 on `device` (None stays None)."""
    if value is None:
        return None
    t = value if torch.is_tensor(value) else torch.as_tensor(value)
    if t.dtype != torch.float32:
        t = t.to(dtype=torch.float32)
    if t.device != device:
        t = t.to(device=device)
    if t.ndim != 2 or t.shape[0] != n:
        raise ValueError(f"fast_gait: expected joint data [{n}, J], got {tuple(t.shape)}")
    return _finite(t)

def _robot(env):
    scene = getattr(env, "scene", None)
    if scene is None:
        raise TypeError("fast_gait: env.scene is missing")
    try:
        return scene["robot"]
    except (KeyError, TypeError):
        robot = getattr(scene, "robot", None)
        if robot is None:
            raise KeyError("fast_gait: env.scene['robot'] is missing") from None
        return robot


def _sensor(env):
    scene = getattr(env, "scene", None)
    if scene is None:
        return None
    sensors = getattr(scene, "sensors", None)
    if sensors is not None:
        try:
            return sensors[CONTACT_SENSOR]
        except (KeyError, TypeError):
            pass
    try:
        return scene[CONTACT_SENSOR]
    except (KeyError, TypeError):
        return None


def _sign_for(name):
    for tag, sign in zip(("LF", "LR", "RF", "RR"), WHEEL_SIGNS):
        if tag in name:
            return sign
    return 1.0


def _layout(asset, device):
    """Resolve four wheels (LF, LR, RF, RR), signs, leg/head indices once."""
    names = [str(name) for name in (getattr(asset, "joint_names", None) or [])]
    index = {name: i for i, name in enumerate(names)}
    wheels = [name for name in WHEEL_NAMES if name in index]
    if len(wheels) != 4:
        wheels = [name for name in names
                  if name.startswith("passive_") and "wheel" in name]
    if len(wheels) != 4:
        return None
    signs = tuple(_sign_for(name) for name in wheels)
    left = [i for i, name in enumerate(wheels) if "LF" in name or "LR" in name]
    right = [i for i, name in enumerate(wheels) if "RF" in name or "RR" in name]
    side_ok = (len(left) == 2 and len(right) == 2
               and not set(left) & set(right))
    leg = [i for i, name in enumerate(names)
           if not name.startswith("passive_")
           and any(key in name for key in ("hip", "knee", "ankle"))]
    head = [i for i, name in enumerate(names)
            if any(key in name for key in
                   ("neck_pitch", "head_pitch", "head_yaw", "head_roll"))]
    idx = lambda values: torch.tensor(values, dtype=torch.long, device=device)
    return {
        "names": tuple(wheels),
        "signs": signs,
        "wheels": idx([index[name] for name in wheels]),
        "wheel_scale": torch.tensor(
            [WHEEL_RADIUS_M * sign for sign in signs],
            dtype=torch.float32, device=device),
        "left": idx(left) if side_ok else None,
        "right": idx(right) if side_ok else None,
        "leg": idx(leg) if leg else None,
        "leg_scale": (1.0 / len(leg)) if leg else 0.0,
        "head": idx(head) if head else None,
        "head_scale": (1.0 / len(head)) if head else 0.0,
        "side_ok": side_ok,
    }


def wheel_layout(env):
    """Diagnostic: resolved four-wheel order, signs and left/right groups."""
    plan = _layout(_robot(env), torch.device("cpu"))
    if plan is None:
        return {"names": [], "signs": (), "left": [], "right": [],
                "side_ok": False, "radius_m": WHEEL_RADIUS_M}
    names = plan["names"]
    left = [name for name in names if "LF" in name or "LR" in name]
    right = [name for name in names if "RF" in name or "RR" in name]
    return {"names": list(names), "signs": tuple(plan["signs"]),
            "left": left if plan["side_ok"] else [],
            "right": right if plan["side_ok"] else [],
            "side_ok": plan["side_ok"], "radius_m": WHEEL_RADIUS_M}

def _new_state(n, device, plan):
    zero = lambda *shape: torch.zeros(*shape, dtype=torch.float32, device=device)
    head_width = plan["head"].numel() if plan["head"] is not None else 1
    return {
        "n": n, "device": device, "dt": STEP_DT_DEFAULT,
        "robot": None, "plan": plan,
        "age": zero(n), "air": zero(n), "z0": zero(n),
        "seen": torch.zeros(n, dtype=torch.bool, device=device),
        "ema_ang": zero(n, 2), "ema_vz": zero(n),
        "ema_head": zero(n, head_width), "head_width": head_width,
        "prev_support": torch.zeros(n, 2, dtype=torch.bool, device=device),
        "chatter_count": zero(n), "chatter_time": zero(n),
        "tag": None, "total": None, "parts": None,
    }


def _prepare(env, batch):
    """Return the per-env state, resolving the joint layout on first use."""
    vx = getattr(batch, "vx", None)
    if vx is None:
        raise TypeError("fast_gait: batch.vx is required")
    if not torch.is_tensor(vx):
        vx = torch.as_tensor(vx)
    n = int(vx.numel())
    device = getattr(env, "device", None)
    if device is None:
        device = vx.device
    device = torch.device(device)
    state = getattr(env, STATE_ATTR, None)
    if state is not None and state["n"] == n and state["device"] == device:
        return state
    robot = _robot(env)
    plan = _layout(robot, device)
    if plan is None:
        raise ValueError("fast_gait: expected four passive_*wheel joints")
    state = _new_state(n, device, plan)
    state["robot"] = robot
    dt = getattr(env, "step_dt", STEP_DT_DEFAULT)
    try:
        dt = float(dt)
    except (TypeError, ValueError):
        dt = STEP_DT_DEFAULT
    state["dt"] = dt if 0.0 < dt < 10.0 else STEP_DT_DEFAULT
    setattr(env, STATE_ATTR, state)
    return state


def _tag(env):
    """Python-int step identity, or None.  Never converts a tensor."""
    counter = getattr(env, "common_step_counter", None)
    if type(counter) is int:
        return counter
    return None

def _rolling(jvel, plan, n, device):
    """Per-wheel rolling speed (m/s), mean, and left/right truck means."""
    if jvel is None:
        zero = torch.zeros(n, dtype=torch.float32, device=device)
        return zero, zero, zero
    om = jvel[:, plan["wheels"]] * plan["wheel_scale"]      # rad/s * m = m/s
    v_roll = om.sum(dim=-1) * 0.25                          # all four wheels
    if plan["side_ok"]:
        v_left = om[:, plan["left"]].sum(dim=-1) * 0.5      # LF + LR
        v_right = om[:, plan["right"]].sum(dim=-1) * 0.5    # RF + RR
    else:
        v_left = v_right = v_roll
    return v_roll, v_left, v_right


def _support(env, n, device):
    """(N, 2) bool support per truck group, or None without the sensor."""
    sensor = _sensor(env)
    if sensor is None:
        return None
    data = getattr(sensor, "data", None)
    found = getattr(data, "found", None) if data is not None else None
    if found is None:
        return None
    if found.device != device:
        found = found.to(device=device)
    if found.ndim == 3 and found.shape[-1] == 1:
        found = found[..., 0]
    if found.ndim != 2:
        found = found.reshape(found.shape[0], -1)
    if found.shape[0] != n:
        raise ValueError(f"fast_gait: contact sensor has {found.shape[0]} rows, batch {n}")
    support = found[:, :2] > 0.5
    force = getattr(data, "force", None)
    if force is not None:
        if force.ndim >= 3 and force.shape[-1] == 3:
            fsq = force.square().sum(dim=-1)
            while fsq.ndim > 2 and fsq.shape[-1] == 1:
                fsq = fsq.squeeze(-1)
        else:
            fsq = force.square()
        if fsq.ndim > 2:
            fsq = fsq.reshape(fsq.shape[0], -1)
        if fsq.shape != support.shape:
            raise ValueError(
                f"fast_gait: contact force {tuple(fsq.shape)} != found {tuple(support.shape)}")
        if fsq.device != device:
            fsq = fsq.to(device=device)
        support = support & (fsq >= _FORCE_SQ)     # squared threshold, no sqrt
    return support


def _filters(state, data, jvel, fresh, dt):
    """Update the three high-pass filters once; return squared residuals."""
    n, device = state["n"], state["device"]
    ang_b = getattr(data, "root_link_ang_vel_b", None)
    if ang_b is None:
        ang_b = getattr(data, "root_link_ang_vel_w", None)
    if ang_b is None:
        ang = torch.zeros(n, 2, dtype=torch.float32, device=device)
    else:
        ang = ang_b[:, :2]
        if ang.device != device:
            ang = ang.to(device=device)
        ang = _finite(ang.to(dtype=torch.float32) if ang.dtype != torch.float32 else ang)

    lin_w = getattr(data, "root_link_lin_vel_w", None)
    if lin_w is None:
        vz = torch.zeros(n, dtype=torch.float32, device=device)
    else:
        vz = lin_w[:, 2]
        if vz.device != device:
            vz = vz.to(device=device)
        vz = _finite(vz.to(dtype=torch.float32) if vz.dtype != torch.float32 else vz)

    beta = dt / (TAU_BODY_S + dt)
    ema_ang = torch.where(fresh.unsqueeze(-1), ang,
                          state["ema_ang"] + (ang - state["ema_ang"]) * beta)
    state["ema_ang"] = ema_ang
    hp_ang_sq = (ang - ema_ang).square().sum(dim=-1)

    beta = dt / (TAU_BOUNCE_S + dt)
    ema_vz = torch.where(fresh, vz, state["ema_vz"] + (vz - state["ema_vz"]) * beta)
    state["ema_vz"] = ema_vz
    hp_vz = vz - ema_vz

    plan = state["plan"]
    if jvel is not None and plan["head"] is not None:
        hv = jvel[:, plan["head"]]
        if state["ema_head"].shape[1] != hv.shape[1]:
            state["ema_head"] = torch.zeros_like(hv)
        beta = dt / (TAU_CAMERA_S + dt)
        ema_head = torch.where(fresh.unsqueeze(-1), hv,
                               state["ema_head"] + (hv - state["ema_head"]) * beta)
        state["ema_head"] = ema_head
        head_sq = (hv - ema_head).square().sum(dim=-1) * plan["head_scale"]
    else:
        head_sq = torch.zeros(n, dtype=torch.float32, device=device)
    return hp_ang_sq, hp_vz, head_sq

def _update(env, batch, state):
    """One control step: gather -> filters -> support bookkeeping -> terms."""
    n, device, dt = state["n"], state["device"], state["dt"]
    plan = state["plan"]
    vx = _col(getattr(batch, "vx", None), n, device)
    vy = _col(getattr(batch, "vy", None), n, device)
    up = _col(getattr(batch, "up", None), n, device, default=1.0)
    speed_ref = _col(getattr(batch, "speed_ref", None), n, device)
    brake = _flag(getattr(batch, "brake", None), n, device)
    fallen = _flag(getattr(batch, "fallen", None), n, device)

    buf = getattr(env, "episode_length_buf", None)
    if buf is not None:
        reset = _flag(buf <= 1, n, device)
    else:
        reset = _flag(getattr(batch, "discontinuity", None), n, device)

    alive_bool = (~fallen) & (up > 0.5)
    alive = alive_bool.to(torch.float32)

    data = getattr(state["robot"], "data", None)
    if data is None:
        raise TypeError("fast_gait: robot.data is missing")
    jvel = _mat(getattr(data, "joint_vel", None), n, device)
    v_roll, v_left, v_right = _rolling(jvel, plan, n, device)
    if jvel is not None and plan["leg"] is not None:
        leg_sq = jvel[:, plan["leg"]].square().sum(dim=-1) * plan["leg_scale"]
    else:
        leg_sq = torch.zeros(n, dtype=torch.float32, device=device)

    support = _support(env, n, device)
    fresh = reset | ~state["seen"]
    if support is None:
        pos = getattr(data, "root_link_pos_w", None)
        if pos is None:
            z = torch.zeros(n, dtype=torch.float32, device=device)
        else:
            z = pos[:, 2]
            if z.device != device:
                z = z.to(device=device)
            z = _finite(z.to(dtype=torch.float32) if z.dtype != torch.float32 else z)
        z0 = torch.where(fresh, z, state["z0"])
        state["z0"] = z0
        both_air = torch.relu(z - z0 - 0.02) > 0.01
        support = torch.ones(n, 2, dtype=torch.bool, device=device)
        support[:, 0] = ~both_air
        support[:, 1] = ~both_air
    else:
        both_air = ~support.any(dim=-1)
    state["seen"].fill_(True)

    hp_ang_sq, hp_vz, head_sq = _filters(state, data, jvel, fresh, dt)
    state["age"] = torch.where(fresh, 0.0, state["age"] + dt)
    booted = state["age"] > BOOT_GRACE_S

    air = torch.where(both_air & booted & alive_bool, state["air"] + dt, 0.0)
    state["air"] = air

    prev = torch.where(fresh.unsqueeze(-1), support, state["prev_support"])
    changed = (support != prev).any(dim=-1) & ~fresh
    count = torch.where(fresh, 0.0, state["chatter_count"] + changed.to(torch.float32))
    ctime = torch.where(fresh, 0.0, state["chatter_time"] + dt)
    freq = count / ctime.clamp_min(0.2)
    chatter_on = (ctime > 0.5) & ~fresh
    chatter = ((torch.relu(freq - CHATTER_HZ) / CHATTER_HZ).clamp(0.0, 1.0)
               * chatter_on.to(torch.float32))
    rollover = ctime >= 1.0
    state["chatter_count"] = torch.where(rollover, 0.0, count)
    state["chatter_time"] = torch.where(rollover, 0.0, ctime)
    state["prev_support"] = support

    ctx = {
        "n": n, "device": device, "alive": alive,
        "vx": vx, "vy": vy, "speed_ref": speed_ref, "brake": brake,
        "v_roll": v_roll, "v_left": v_left, "v_right": v_right,
        "leg_sq": leg_sq, "support": support, "hp_ang_sq": hp_ang_sq,
        "hp_vz": hp_vz, "head_sq": head_sq, "air": air, "chatter": chatter,
        "wheels_ok": jvel is not None, "side_ok": plan["side_ok"],
    }
    return _terms(ctx)

def _terms(c):
    """Reward terms from the per-step intermediate tensors."""
    n, device = c["n"], c["device"]
    support = c["support"]
    n_sup = support.sum(dim=-1).to(torch.float32)
    any_ = (n_sup >= 1.0).to(torch.float32)
    support_q = any_ * 0.6 + (n_sup >= 2.0).to(torch.float32) * 0.4

    if c["wheels_ok"]:
        c0 = support[:, 0].to(torch.float32)
        c1 = support[:, 1].to(torch.float32)
        denom = n_sup.clamp_min(1.0)
        mm_left = (c["v_left"] - c["vx"]).abs()
        mm_right = (c["v_right"] - c["vx"]).abs()
        mismatch = (c0 * mm_left + c1 * mm_right) / denom
        mismatch = torch.where(n_sup >= 1.0, mismatch,
                               (c["v_roll"] - c["vx"]).abs())
        v_sup = (c0 * c["v_left"] + c1 * c["v_right"]) / denom
        v_sup = torch.where(n_sup >= 1.0, v_sup, c["v_roll"])
        slip_x = torch.relu(mismatch - SLIP_DEADBAND_MPS)
        rolling_q = 1.0 - _sat2(slip_x.square(), _SLIP_SQ)
        rolling_q = torch.where(n_sup >= 1.0, rolling_q, torch.ones_like(rolling_q))
        align = (v_sup * c["vx"]) / (v_sup.abs() * c["vx"].abs() + 1.0e-3)
        align = align.clamp(0.0, 1.0)
    else:
        mismatch = torch.zeros(n, dtype=torch.float32, device=device)
        slip_x = mismatch
        rolling_q = torch.ones(n, dtype=torch.float32, device=device)
        align = torch.ones(n, dtype=torch.float32, device=device)

    speed_sq = c["vx"].square() + c["vy"].square()
    motion = _sat2(speed_sq, _MOTION_SQ)
    quiet = 1.0 - _sat2(c["leg_sq"], _LEG_SQ)
    moving = (c["speed_ref"] > 0.025) & ~c["brake"]
    glide = support_q * motion * rolling_q * (0.5 + 0.5 * quiet)
    push = (moving.to(torch.float32) * any_ * rolling_q * align
            * _sat2(speed_sq, _PUSH_SQ))
    slip = any_ * _sat2(slip_x.square(), _SLIP_SQ)
    if not c["wheels_ok"]:
        slip = torch.zeros(n, dtype=torch.float32, device=device)
    airborne = _sat2(torch.relu(c["air"] - AIR_GRACE_S).square(), _AIR_SQ)
    bounce = any_ * _sat2(c["hp_vz"].square(), _BOUNCE_SQ)
    shake = _sat2(c["hp_ang_sq"], _SHAKE_SQ)
    camera = _sat2(c["head_sq"], _CAMERA_SQ)
    dead = 1.0 - c["alive"]

    mask = c["alive"]
    parts = {
        "glide": glide * mask,
        "push": push * mask,
        "slip": slip * mask,
        "airborne": airborne * mask,
        "bounce": bounce * mask,
        "chatter": c["chatter"] * mask,
        "shake": shake * mask,
        "camera": camera * mask,
        "fallen": dead,
    }
    parts = {name: _finite(value) for name, value in parts.items()}
    return _total(parts), parts


def _total(parts, weights: Mapping[str, float] | None = None):
    """Weighted sum in WEIGHTS order; zero-weight terms are skipped."""
    table = WEIGHTS if weights is None else weights
    total = None
    for name, weight in table.items():
        if weight:
            value = parts.get(name)
            if value is not None:
                term = value * weight
                total = term if total is None else total + term
    if total is None:
        total = torch.zeros_like(parts["glide"])
    return _finite(total)

def _snapshot(env, batch):
    state = _prepare(env, batch)
    tag = _tag(env)
    if tag is not None and state["tag"] == tag and state["parts"] is not None:
        return state["total"], state["parts"]
    with torch.no_grad():
        total, parts = _update(env, batch, state)
    if tag is not None:
        state["tag"] = tag
        state["total"] = total
        state["parts"] = parts
    return total, parts


def gait_reward(env, batch, weights: Mapping[str, float] | None = None):
    """Per-control-step gait shaping, shape [N] (manager applies dt once)."""
    total, parts = _snapshot(env, batch)
    return total if weights is None else _total(parts, weights)


def gait_breakdown(env, batch):
    """Unweighted per-term tensors, keyed exactly like WEIGHTS."""
    return dict(_snapshot(env, batch)[1])


def gait_eval(env, batch, weights: Mapping[str, float] | None = None):
    """(total, breakdown) from one snapshot - preferred when logging."""
    total, parts = _snapshot(env, batch)
    if weights is not None:
        total = _total(parts, weights)
    return total, dict(parts)


def contributions(parts: Mapping[str, torch.Tensor],
                  weights: Mapping[str, float] | None = None) -> dict:
    table = WEIGHTS if weights is None else weights
    return {name: value * float(table.get(name, 0.0))
            for name, value in parts.items()}


def rolling_speed(env, batch):
    """(all-wheel, left-truck, right-truck) rolling speed in m/s.

    Diagnostic for direction/units; does not advance the filters.
    """
    state = _prepare(env, batch)
    data = getattr(state["robot"], "data", None)
    jvel = _mat(getattr(data, "joint_vel", None), state["n"], state["device"])
    return _rolling(jvel, state["plan"], state["n"], state["device"])


def active_terms(weights: Mapping[str, float] | None = None) -> dict:
    """Terms that actually enter the total (zero weights are skipped)."""
    table = WEIGHTS if weights is None else weights
    return {name: weight for name, weight in table.items() if weight}


def term_peaks(parts: Mapping[str, torch.Tensor]) -> dict:
    """Per-term [scalar tensor] maxima; the caller decides when to sync."""
    return {name: value.max() for name, value in parts.items()}


def reset_state(env) -> None:
    """Forget cached filters for this env (evaluator reuse / debugging)."""
    if hasattr(env, STATE_ATTR):
        delattr(env, STATE_ATTR)


def describe() -> dict:
    return {
        "terms": list(WEIGHTS),
        "weights": dict(WEIGHTS),
        "active": list(active_terms()),
        "wheel_names": list(WHEEL_NAMES),
        "wheel_signs": tuple(WHEEL_SIGNS),
        "wheel_radius_m": WHEEL_RADIUS_M,
        "contact_sensor": CONTACT_SENSOR,
        "contact_force_n": CONTACT_FORCE_N,
        "state_attr": STATE_ATTR,
        "cache": "int env.common_step_counter only; no tensor conversion",
        "note": "per control step; the reward manager applies dt once",
    }
