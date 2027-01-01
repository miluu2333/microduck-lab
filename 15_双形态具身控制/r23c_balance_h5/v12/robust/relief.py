"""Independent 24 mm grid with shallow, deterministic undulations, never a holdout."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import support
from .protocol import broaden
from .quiet_eval import Tape
from .quiet_fit import Session, scenario

SIDE = 81
HALF = 0.96
HEIGHT = 0.003
START = {
    "fit": 216000,
    "standard": 42000,
    "uneven": 50400,
    "rise": 58800,
    "reset": 220800,
}


def heights(seed, mm):
    if not 0 < mm <= HEIGHT * 1000:
        raise ValueError("unexpected relief amplitude")
    rng = np.random.default_rng([seed, 32182])
    y, x = np.mgrid[-HALF : HALF : complex(SIDE), -HALF : HALF : complex(SIDE)]
    h = np.zeros_like(x)
    for amplitude, period in ((1.0, 0.115), (0.7, 0.158), (0.4, 0.087)):
        phi, phase = rng.uniform(-np.pi, np.pi, 2)
        u = x * np.cos(phi) + y * np.sin(phi)
        h += amplitude * np.sin(2 * np.pi / period * u + phase)
    # MuJoCo's hfield data are normalized. The box always bounds all draws.
    h = 0.5 + (mm / 3.0) * ((h - h.min()) / np.ptp(h) - 0.5)
    return np.ascontiguousarray(h.clip(0, 1), dtype="<f4")


def case(group, i):
    task = "rise" if group == "rise" else "balance"
    train = group in ("fit", "reset")
    p, cfg = scenario(task, START[group] + i, "train" if train else "dev")
    if group == "standard":
        return p, cfg
    if task == "balance":
        if not cfg["wide"]:
            p = replace(p, head=broaden(p.head))
            cfg["wide"] = True
        if not train or i % 4 == 3:
            rng = np.random.default_rng([p.seed, 19308])
            cfg["dynamics"]["delay"] = int(rng.integers(2, 6))
    amp = 1 + min(2, i // 40) if train else 3
    cfg["relief"] = dict(mm=amp, sha=sha256(heights(p.seed, amp)).hexdigest())
    return p, cfg


def model():
    import mujoco as mj

    from . import r23c

    spec = mj.MjSpec.from_file(str(r23c.MODEL / "scene.xml"))
    spec.compiler.usethread = False
    spec.add_hfield(
        name="undulation", nrow=SIDE, ncol=SIDE, size=[HALF, HALF, HEIGHT, 0.025],
        # Pin storage at compile time. A complete keyed grid replaces it before every reset.
        userdata=[0.0] * SIDE**2,
    )
    g = spec.geom("floor")
    if g.type != mj.mjtGeom.mjGEOM_PLANE:
        raise ValueError("expected a single plane")
    g.type = mj.mjtGeom.mjGEOM_HFIELD
    g.hfieldname = "undulation"
    g.pos[2] = -HEIGHT / 2
    m = r23c.without_visuals(spec, keep_indices=True).compile()
    if (m.nhfield, m.nhfielddata, m.geom_dataid[0]) != (1, SIDE**2, 0):
        raise ValueError("could not bind floor height data")
    return m


class ReliefSession(Session):
    def __init__(self, pace):
        from . import r23c

        with patch.object(r23c, "replay_model", model):
            super().__init__(pace, False)
        self.hashes["relief"] = sha256(Path(__file__).read_bytes()).hexdigest()

    def roll(self, case, *args, **kwargs):
        p, cfg = case
        field = heights(p.seed, cfg["relief"]["mm"])
        if sha256(field).hexdigest() != cfg["relief"]["sha"]:
            raise ValueError("height grid changed")
        self.sim.m.hfield_data[:] = field.ravel()
        # vary and place rebuild static bounds and reset the state after this write.
        return super().roll(case, *args, **kwargs)


class FootTape(Tape):
    """Collect contact metrics out of policy, including two-foot support on the last second."""

    def begin(self, sim, p, normal):
        super().begin(sim, p, normal)
        self.grid = sim.m.nhfield > 0
        self.bound = 0.0
        self.contact_gap = []
        self.hash = sha256(self.q0.tobytes())
        if self.grid:
            self.hash.update(sim.m.hfield_data.tobytes())

    def frame(self, sim, k, foot, raw, goal, head, load):
        super().frame(sim, k, foot, raw, goal, head, load)
        for arr in (sim.d.qpos, sim.d.qvel, goal):
            self.hash.update(arr.tobytes())
        if self.grid:
            d = sim.d
            xy = (d.xpos[1:] - d.geom_xpos[0]) @ d.geom_xmat[0].reshape(3, 3)[:, :2]
            self.bound = max(self.bound, float(np.abs(xy).max()))
            # Measured contact positions, not the undeformed height field.
            both = {}
            for c in d.contact:
                if 0 in c.geom:
                    other = int(c.geom[0]) + int(c.geom[1])
                    if other in sim.soles:
                        both.setdefault(other, []).append(float(c.pos @ self.normal))
            if len(both) == 2:
                self.contact_gap.append(
                    float(np.ptp([np.mean(z) for z in both.values()]))
                )

    def finish(self, row, tr):
        super().finish(row, tr)
        if self.bound >= HALF - 0.09:
            raise ValueError("motion too close to height field edge")
        row["support"] = support.stance(self.data, row)
        for arr in ("left", "right", "nonfoot", "tilt"):
            self.hash.update(self.data[arr].tobytes())
        row["motion_sha"] = self.hash.hexdigest()
        row["field_bound_m"] = round(self.bound, 5) if self.grid else None
        row["max_contact_offset_mm"] = (
            round(1000 * max(self.contact_gap), 5) if self.contact_gap else None
        )
        if self.grid != ("relief" in row["draw"]):
            raise ValueError("floor does not match draw")
