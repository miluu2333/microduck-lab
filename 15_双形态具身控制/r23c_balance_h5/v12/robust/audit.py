"""Checks that every physical draw and the initial observation agree between paired runs."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import torch

from .protocol import COM, FRICTION
from .scene import terrain


def draws(driver):
    e = driver.env
    m = e.sim.model
    r = e.scene["robot"]
    idx = r.data.indexing.body_ids
    fields = dict(
        q=e.sim.data.qpos,
        v=e.sim.data.qvel,
        mass=m.body_mass[:, idx],
        ipos=m.body_ipos[:, idx],
        inertia=m.body_inertia[:, idx],
        armature=m.dof_armature,
        feet=m.geom_friction[:, e.surface.feet, 0],
        encoder=r.data.encoder_bias,
        mount=e._imu_misalign_quat,
        initial_actor=driver.obs["actor"],
        pulses=driver.force.transpose(0, 1),
        **e._v12_mud_state,
    )
    for index, a in enumerate(r.actuators):
        for attr in ("vin_tensor", "vin_drop_resistance", "friction_scale", "kp_scale", "kd_scale"):
            value = getattr(a, attr, None)
            if isinstance(value, torch.Tensor):
                fields[f"{attr}_{index}"] = value
    return {k: v.detach().cpu().numpy().copy() for k, v in fields.items()}


def fingerprint(fields):
    h = sha256()
    for key in sorted(fields):
        h.update(key.encode())
        arr = np.ascontiguousarray(fields[key])
        # Ramped sine targets start at +0 or -0. Numerical equality is exact
        # for either sign, so hash a canonical zero without rounding anything.
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr.copy()
            arr[arr == 0] = 0
        h.update(arr.dtype.str.encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def verify_pair(a, b):
    changed = [k for k in set(a) | set(b) if k not in a or k not in b or not np.array_equal(a[k], b[k])]
    if changed:
        raise RuntimeError(f"unmatched static/moving resets: {changed}")
    if fingerprint(a) != fingerprint(b):
        raise RuntimeError("inconsistent reset field dtypes or shapes")


def rows(driver, fields):
    env = driver.env
    m = env.sim.mj_model
    ix = env.scene["robot"].data.indexing.body_ids.cpu().numpy()
    delta = fields["ipos"] - m.body_ipos[ix][None]
    trunk = delta[:, 0]
    head_ids = [i for i, j in enumerate(ix) if "head" in m.body(j).name or "neck" in m.body(j).name]
    if driver.contract["robot"] == "r23c":
        from .r23c import BODY_HEAD

        head_ids = [i for i, j in enumerate(ix) if m.body(j).name.rsplit("/", 1)[-1] in BODY_HEAD]
        if len(head_ids) != len(BODY_HEAD):
            raise ValueError("R23C head mapping failed")
    if not head_ids:
        raise RuntimeError("head body ids")
    mu = fields["feet"].mean(1)
    lo, hi = FRICTION[driver.p.level]
    if min(mu) < lo - 1.0e-5 or max(mu) > hi + 1.0e-5:
        raise ValueError(f"foot friction DR inactive: {mu}")
    if np.abs(trunk).max() > COM[driver.p.level][0] + 1.0e-5:
        raise ValueError("accumulating CoM randomization")
    if not all(np.isfinite(x).all() for x in fields.values()):
        raise ValueError("non-finite initial data")
    result = []
    for i, stat in enumerate(env.surface.stats):
        result.append(
            {
                **stat,
                "terrain": terrain.TERRAIN_ORDER[driver.p.cols[i]],
                "foot_mu": float(mu[i]),
                "predicted_contact_mu": stat["ground_mu"]
                if stat["ground_priority"] == 2
                else float(mu[i]),
                "mass_g": float(1000 * fields["mass"][i].sum()),
                "trunk_com_shift_mm": np.round(1000 * trunk[i], 4).tolist(),
                "head_com_absmax_mm": float(np.abs(delta[i, head_ids]).max() * 1000),
                "drag_xy": float(fields["xy"][i]) if stat["ground_priority"] == 2 else 0.0,
                "drag_z": float(fields["z"][i]) if stat["ground_priority"] == 2 else 0.0,
                "drag_rot": float(fields["rot"][i]) if stat["ground_priority"] == 2 else 0.0,
            }
        )
    return result
