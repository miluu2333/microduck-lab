"""Change one ground property at a time in the independent R23C solver, one world."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from actor import RecurrentDuck
from common import MODEL, Pace, save, sha
from world import HD, Sim

from .base import V11_SHA, check_stop
from .native import V11, place, trial
from .protocol import POSES, plan
from .scoring import summarize
from .verify import require

# Same floor priority, contact dimension and torsional/rolling parameters across arms.
# Last arm uses a velocity wrench at the inertial centre, held for one control period.
ARMS = {
    "firm": (1.0, 0.020, 1.0, False),
    "slippery": (0.33, 0.020, 1.0, False),
    "soft": (0.33, 0.050, 1.7, False),
    "damped": (0.33, 0.050, 1.7, True),
}
DAMPING = (3.25, 3.25, 1.25, 0.07, 0.07, 0.07)  # xyz translation then xyz rotation
BLOCK = 4
ISOLATE = {k: ARMS["damped"] for k in ("linear", "angular")}


class Surface:
    def __init__(self, sim, arm):
        mu, t, d, self.drag = (ISOLATE if arm in ISOLATE else ARMS)[arm]
        self.coeff = np.array(DAMPING)
        if arm == "linear":
            self.coeff[3:] = 0
        if arm == "angular":
            self.coeff[:3] = 0
        self.contact = np.array([mu, mu, t, d])
        m = sim.m
        m.geom_priority[0] = max(2, int(m.geom_priority[1:].max()) + 1)
        m.geom_friction[0] = [mu, 0.02, 0.005]
        m.geom_solref[0] = [t, d]
        self.n = 0
        self.error = 0.0
        self.v = np.empty(6)
        self.peak = 0.0
        self.torque = 0.0

    def apply(self, sim):
        if self.drag:
            mj.mj_objectVelocity(sim.m, sim.d, mj.mjtObj.mjOBJ_BODY, sim.base, self.v, 0)
            w = -self.coeff * np.roll(self.v, 3)
            self.torque = max(self.torque, float(np.linalg.norm(w[3:])))
            sim.d.xfrc_applied[sim.base] += w
            self.peak = max(self.peak, float(np.linalg.norm(w[:3])))

    def observe(self, sim):
        for c in sim.d.contact:
            if 0 in c.geom:
                actual = (c.friction[0], c.friction[1], c.solref[0], c.solref[1])
                self.error = max(self.error, float(np.max(np.abs(actual - self.contact))))
                self.n += 1


def verify(obj, reference=None):
    isolate = obj.get("isolate", False)
    arms = ISOLATE if isolate else ARMS
    if reference is not None:
        require(
            isolate and not reference.get("isolate") and obj["n"] == reference["n"],
            "wrong isolation pair",
        )
        verify(reference)
    require(
        obj["status"] == "complete" and obj["n"] in (7, 14) and obj["block"] == BLOCK,
        "incomplete plane sweep",
    )
    require(
        obj["sha"] == [V11_SHA, sha(MODEL / "scene.xml"), sha(MODEL / "robot.xml"), sha(HD)],
        "wrong model",
    )
    require(list(obj["arms"]) == list(arms) and list(obj["episodes"]) == list(arms), "sweep arms")
    require(tuple(obj["damping"]) == DAMPING, "damping")
    p = plan("rise", "dev", BLOCK, 2, obj["n"])
    starts = {}
    for a, cfg in arms.items():
        rows = obj["episodes"][a]
        require(tuple(obj["arms"][a]) == cfg and len(rows) == obj["n"], "incomplete cases")
        require(summarize(rows) == obj["summary"][a], "sweep summary")
        for i, r in enumerate(rows):
            require(
                r["case"] == BLOCK * obj["n"] + i
                and r["seed"] == p.seed
                and r["pose"] == POSES[p.pose[i]],
                "sweep plan",
            )
            require(
                r["random_joints"] == p.random_joints[i] and r["initial_tilt_deg"] >= 49.9, "bad start"
            )
            require(starts.setdefault(i, r["start"]) == r["start"], "unpaired qpos")
            require(r["contacts"] > 0 and r["max_error"] < 1e-7, "contact terms not active")
            require((r["peak_drag_N"] > 0) == (cfg[3] and a != "angular"), "translational drag")
            if isolate:
                require((r["peak_torque_Nm"] > 0) == (a == "angular"), "rotational drag")
                if reference is not None:
                    require(
                        reference["episodes"]["soft"][i]["start"] == r["start"],
                        "different isolated starts",
                    )
            if r["passed"]:
                require(
                    r["final_hold"] and not r["lost_after_hold"] and r["hold_start_s"] is not None,
                    "false success",
                )


def run(file, n, isolate=False):
    arms = ISOLATE if isolate else ARMS
    check_stop()
    if file.exists() or file.with_suffix(file.suffix + ".part").exists():
        raise FileExistsError(file)
    sim = Sim(fast=False, source="scene")
    sim.vary()
    require(sha(V11) == V11_SHA, "changed reference")
    ref = RecurrentDuck(V11)
    p = plan("rise", "dev", BLOCK, 2, n)
    pace = Pace(0.25)
    obj = {
        "status": "incomplete",
        "worlds": 1,
        "mode": "dev_native_plane_probe",
        "n": n,
        "block": BLOCK,
        "mujoco": mj.__version__,
        "arms": arms,
        "isolate": isolate,
        "damping": DAMPING,
        "sha": [V11_SHA, sha(MODEL / "scene.xml"), sha(MODEL / "robot.xml"), sha(HD)],
        "episodes": {a: [] for a in arms},
        "summary": {},
    }
    for i in range(n):
        for a in arms:
            surface = Surface(sim, a)
            normal = place(sim, p, i, np.random.default_rng([p.seed, i, 14578, 17]), 0.0)
            start = sha256(
                sim.d.qpos.tobytes() + sim.d.qvel.tobytes() + sim.d.ctrl.tobytes()
            ).hexdigest()
            _, row = trial(sim, p, i, ref, False, normal, pace, surface=surface)
            row.pop("terrain_id")
            row.pop("row")
            row.update(
                start=start,
                seed=p.seed,
                contacts=surface.n,
                max_error=surface.error,
                peak_drag_N=surface.peak,
                peak_torque_Nm=surface.torque,
            )
            require(surface.n and surface.error < 1e-7, "contact did not match")
            obj["episodes"][a].append(row)
            obj["summary"][a] = summarize(obj["episodes"][a])
        print(i + 1, POSES[p.pose[i]], {a: r["passed"] for a, r in obj["summary"].items()}, flush=True)
        save(file, obj)
    obj["status"] = "complete"
    verify(obj)
    save(file, obj)
    print("PASS surface probe", file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, choices=(7, 14), default=14)
    parser.add_argument(
        "--isolate", action="store_true", help="two additional controls: linear alone and rotation alone"
    )
    args = parser.parse_args()
    run(args.out, args.n, args.isolate)
