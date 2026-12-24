"""Independent native MuJoCo 4.0.1 + BAM-HD1910 check of a headless policy.

No MuJoCo-Warp, no GPU, no training config.  Reads a NumPy actor dump or the
61->14 ONNX is verified separately.  Run with ``.venv312/Scripts/python.exe``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from bam.model import load_model
from bam.mujoco import MujocoController

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
XML = ROOT / "12_复刻参考/microduck-replica/software/training/src/mjlab_microduck/robot/microduck/robot_headless_allcollisions.xml"
HD = ROOT / "12_复刻参考/microduck-replica/software/training/src/mjlab_microduck/robot/hd1910/1910_m6.json"
HOME = np.array([0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.0, 0.0873, 0.4579, 0.0049, -0.4530], dtype=np.float64)
DELTA = np.array([0.0, 0.0, 0.4, 0.0, -0.4, 0.0, 0.0, -0.4, 0.0, 0.4], dtype=np.float64)
BALANCED = HOME + DELTA
SIT = HOME.copy()
for i, v in {1: 0.0, 2: -0.4079, 3: 1.35, 4: 0.0, 6: 0.0, 7: 0.4079, 8: -1.35, 9: 0.0}.items():
    SIT[i] = v
CROUCH = HOME.copy()
for i, v in {2: 0.6471, 3: 0.4881, 4: -0.1590, 7: -0.6471, 8: -0.4881, 9: 0.1590}.items():
    CROUCH[i] = v
STAND_Z = 0.1095


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


class Policy:
    def __init__(self, path: Path, onnx_model: bool = False, raw14: bool = False):
        self.onnx_model = onnx_model
        self.raw14 = raw14
        if onnx_model:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.input = self.sess.get_inputs()[0].name
            return
        z = np.load(path)
        self.mean = z["mean"].astype(np.float32)
        self.std = z["std"].astype(np.float32)
        self.W = [z["w0"].astype(np.float32), z["w1"].astype(np.float32), z["w2"].astype(np.float32), z["w3"].astype(np.float32)]
        self.b = [z["b0"].astype(np.float32), z["b1"].astype(np.float32), z["b2"].astype(np.float32), z["b3"].astype(np.float32)]

    def __call__(self, obs):
        if self.onnx_model:
            out = self.sess.run(None, {self.input: np.asarray(obs, dtype=np.float32)[None, :]})[0][0]
            assert out.shape == (14,)
            if not self.raw14:
                assert np.all(out[5:9] == 0.0)
            return np.r_[out[:5], out[9:]].astype(np.float32)
        x = (np.asarray(obs, dtype=np.float32) - self.mean) / (self.std + 0.01)
        for i in range(3):
            x = elu(x @ self.W[i].T + self.b[i])
        return x @ self.W[3].T + self.b[3]


class Sim:
    def __init__(self):
        spec = mj.MjSpec.from_file(str(XML))
        floor = spec.worldbody.add_geom()
        floor.name = "native_floor"; floor.type = mj.mjtGeom.mjGEOM_PLANE; floor.size = [0, 0, 1]
        floor.friction = [1.0, 0.005, 0.0001]; floor.rgba = [0.34, 0.37, 0.40, 1]
        motor = load_model(str(HD)); motor.actuator.kp = 5.0; motor.actuator.vin = 7.4; motor.actuator.max_current = None
        bound = 7.4 * motor.kt.value / motor.R.value
        for act in spec.actuators:
            tgt = act.target.name if not isinstance(act.target, str) else act.target
            j = spec.joint(tgt)
            act.set_to_motor(); act.forcelimited = True; act.forcerange = (-bound, bound)
            act.ctrllimited = False; act.gear = [1, 0, 0, 0, 0, 0]
            j.damping = np.zeros((3, 1)); j.frictionloss = 0.0
            j.solref_friction = (-5e4, -2e2); j.solimp_friction = (0.99, 0.9999, 0.001, 0.5, 2.0)
        self.m = spec.compile(); self.m.opt.timestep = 0.005
        # make sure the compiled floor is the only plane used by native stepping
        self.m.geom("native_floor").friction[0] = 1.0
        self.d = mj.MjData(self.m)
        self.names = [self.m.actuator(i).name for i in range(self.m.nu)]
        self.q = self.m.jnt_qposadr[self.m.actuator_trnid[:, 0]]
        self.v = self.m.jnt_dofadr[self.m.actuator_trnid[:, 0]]
        self.lo, self.hi = self.m.jnt_range[self.m.actuator_trnid[:, 0]].T
        self.bam = MujocoController(motor, self.names, self.m, self.d, 0.1, 6.8)
        self.base = self.m.body("trunk_base").id

    def reset(self, joints, quat, z):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:3] = [0.0, 0.0, float(z)]
        q = np.asarray(quat, dtype=float); self.d.qpos[3:7] = q / np.linalg.norm(q)
        self.d.qpos[self.q] = np.clip(joints, self.lo, self.hi)
        self.d.qvel[:] = 0.0
        self.bam.reset(); self.bam.q_target[:] = self.d.qpos[self.q]
        mj.mj_forward(self.m, self.d)

    def obs(self, prev):
        o = np.zeros(61, dtype=np.float32)
        o[:3] = self.d.qvel[3:6]
        o[3:6] = self.d.xmat[self.base].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        qrel = self.d.qpos[self.q] - HOME
        o[6:11] = qrel[:5]; o[15:20] = qrel[5:]
        vel = self.d.qvel[self.v]
        o[20:25] = vel[:5]; o[29:34] = vel[5:]
        prev14 = np.zeros(14, dtype=np.float32); prev14[:5] = prev[:5]; prev14[9:14] = prev[5:]
        o[34:48] = prev14
        return o

    def state(self):
        q = self.d.xquat[self.base]
        cos_tilt = 1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2)
        tilt = math.acos(max(-1.0, min(1.0, cos_tilt)))
        return float(self.d.qpos[2]), tilt


def uniform_quat(rng):
    u1, u2, u3 = rng.random(3)
    s1, s2 = math.sqrt(1 - u1), math.sqrt(u1)
    return np.array([s2 * math.cos(2 * math.pi * u3), s1 * math.sin(2 * math.pi * u2),
                     s1 * math.cos(2 * math.pi * u2), s2 * math.sin(2 * math.pi * u3)])


def cases(random_cases=12):
    rng = np.random.default_rng(20261224)
    out = [
        ("stand_nominal", BALANCED.copy(), [1, 0, 0, 0], STAND_Z),
        ("stand_tilt8", BALANCED.copy(), [math.cos(math.radians(4)), math.sin(math.radians(4)), 0, 0], STAND_Z),
        ("sit", SIT.copy(), [1, 0, 0, 0], 0.075),
        ("crouch", CROUCH.copy(), [1, 0, 0, 0], 0.085),
        ("face_down", HOME + rng.normal(0, 0.22, 10), [math.sqrt(.5), 0, math.sqrt(.5), 0], 0.065),
        ("face_up", HOME + rng.normal(0, 0.22, 10), [math.sqrt(.5), 0, -math.sqrt(.5), 0], 0.065),
        ("side_left", HOME + rng.normal(0, 0.22, 10), [math.sqrt(.5), math.sqrt(.5), 0, 0], 0.065),
        ("side_right", HOME + rng.normal(0, 0.22, 10), [math.sqrt(.5), -math.sqrt(.5), 0, 0], 0.065),
    ]
    lo = np.array([-0.4363, -0.3840, -1.5708, -1.5708, -1.5708, -0.5236, -0.3840, -1.5708, -1.5708, -1.5708])
    hi = np.array([0.5236, 0.3840, 1.5708, 1.5708, 1.5708, 0.4363, 0.3840, 1.5708, 1.5708, 1.5708])
    for k in range(random_cases):
        j = lo + (hi - lo) * (0.2 + 0.6 * rng.random(10))
        out.append((f"random_{k:02d}", j, uniform_quat(rng), 0.085 + 0.03 * rng.random()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=Path, help="NPZ from dump_policy_npz.py")
    ap.add_argument("--onnx", type=Path, help="61->14 deployment ONNX; mutually exclusive with --policy")
    ap.add_argument("--raw14", action="store_true", help="for --onnx: accept nonzero original head outputs and ignore them")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--hold-steps", type=int, default=100)
    ap.add_argument("--save-trace", type=Path)
    ap.add_argument("--random-cases", type=int, default=12)
    a = ap.parse_args()
    if bool(a.policy) == bool(a.onnx):
        raise SystemExit("give exactly one of --policy or --onnx")
    pol = Policy(a.onnx or a.policy, onnx_model=a.onnx is not None, raw14=a.raw14); sim = Sim()
    rows = {}
    trace = {}
    for name, joints, quat, z in cases(a.random_cases):
        sim.reset(joints, quat, z)
        prev = np.zeros(10, dtype=np.float32)
        z0, tilt0 = sim.state()
        zs, ts, angs = [], [], []
        for i in range(a.steps):
            o = sim.obs(prev)
            aa = pol(o).astype(np.float32)
            target = np.clip(HOME + aa, sim.lo, sim.hi)
            sim.bam.q_target[:] = target
            for _ in range(4):
                sim.bam.update(); mj.mj_step(sim.m, sim.d)
            prev = aa
            z1, tilt1 = sim.state(); ang = float(np.linalg.norm(sim.d.qvel[3:6]))
            zs.append(z1); ts.append(tilt1); angs.append(ang)
        zs = np.array(zs); ts = np.array(ts); angs = np.array(angs)
        good = (zs >= 0.085) & (ts <= math.radians(20.0)) & (angs <= 1.5)
        hold = bool(good[-a.hold_steps:].all())
        rows[name] = {
            "initial_tilt_deg": round(math.degrees(tilt0), 1), "initial_z": round(z0, 4),
            "final_z": round(float(zs[-a.hold_steps:].mean()), 4),
            "final_tilt_deg": round(float(math.degrees(ts[-a.hold_steps:].mean())), 1),
            "max_final_tilt_deg": round(float(math.degrees(ts[-a.hold_steps:].max())), 1),
            "hold_steps": int(good.sum()), "success": hold,
            "last_good_step": int(np.where(good)[0].max()) if good.any() else -1,
        }
        if a.save_trace is not None:
            trace[name] = {"z": zs.astype(np.float32), "tilt": ts.astype(np.float32), "ang": angs.astype(np.float32)}
        print(name, json.dumps(rows[name]), flush=True)
    n = len(rows); succ = sum(v["success"] for v in rows.values())
    fallen = [k for k, v in rows.items() if v["initial_tilt_deg"] > 25 or v["initial_z"] < 0.085]
    fs = sum(rows[k]["success"] for k in fallen)
    summary = {"cases": n, "success": succ, "fallen_cases": len(fallen), "fallen_success": fs,
               "rows": rows, "notes": "Native MuJoCo 4.0.1, 200 Hz, 50 Hz control, HD1910 BAM M6 7.4 V; no domain randomisation; independent of training runtime."}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if a.save_trace is not None:
        np.savez(a.save_trace, **{f"{k}_{q}": v[q] for k, v in trace.items() for q in ("z", "tilt", "ang")})
    print("SUMMARY", json.dumps({k: summary[k] for k in ("cases", "success", "fallen_cases", "fallen_success")}))


if __name__ == "__main__":
    main()
