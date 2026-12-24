"""Systematic orientation sweep from physically settled falls.

Every trial is first released from 0.16 m in a chosen orientation and joint
posture, settles on the floor, and only then does the policy start from that
resting state.  This avoids the criticism that a hand-placed flat pose is not
what a real fall looks like.

Run with the native CPU environment (MuJoCo 4.0.1 + BAM).  The trial set is a
dense grid of tilt angles and directions plus uniform SO(3) samples; it is
still finite, so the output is an estimate, not a proof over a continuum.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_native as vn  # noqa: E402


def lower_priority() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # BELOW_NORMAL
        except Exception:
            pass


def axis_angle_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / max(1e-12, np.linalg.norm(axis))
    return np.r_[math.cos(angle / 2.0), math.sin(angle / 2.0) * axis]


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


PROTOS = {
    "upright": np.array([0.0, 0.0, -1.0]),
    "face_down": np.array([1.0, 0.0, 0.0]),
    "face_up": np.array([-1.0, 0.0, 0.0]),
    "left_side": np.array([0.0, 1.0, 0.0]),
    "right_side": np.array([0.0, -1.0, 0.0]),
}


def gravity_body(sim: vn.Sim) -> np.ndarray:
    R = sim.d.xmat[sim.base].reshape(3, 3)
    return R.T @ np.array([0.0, 0.0, -1.0])


def classify(g: np.ndarray) -> str:
    return max(PROTOS, key=lambda k: float(np.dot(PROTOS[k], g)))


def make_cases(rng: np.random.Generator, grid_angles, grid_dirs, n_random: int):
    """Return (name, quat, joints, kind, theta_deg, phi_deg)."""
    out = []
    for k, theta in enumerate(grid_angles):
        for d, phi in enumerate(grid_dirs):
            yaw = rng.uniform(-math.pi, math.pi)
            q_y = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
            q_t = axis_angle_quat([math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0], math.radians(theta))
            q = quat_mul(q_y, q_t)
            # Alternate fully uniform joint samples with noisy HOME postures.
            if (k * len(grid_dirs) + d) % 2 == 0:
                joints = rng.uniform(vn.HOME - 1.3, vn.HOME + 1.3, 10)  # clipped to real ranges by reset
                jmode = "uniform"
            else:
                joints = vn.HOME + rng.normal(0, 0.35, 10)
                jmode = "home_noise"
            out.append((f"grid_t{int(round(theta)):03d}_p{int(round(phi)):03d}", q, joints, "grid", float(theta), float(phi), jmode))
    for i in range(n_random):
        q = vn.uniform_quat(rng)
        if i % 2 == 0:
            joints = rng.uniform(vn.HOME - 1.3, vn.HOME + 1.3, 10)
            jmode = "uniform"
        else:
            joints = vn.HOME + rng.normal(0, 0.35, 10)
            jmode = "home_noise"
        out.append((f"so3_{i:03d}", q, joints, "so3", None, None, jmode))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=400, help="policy control ticks after settling")
    ap.add_argument("--settle-physics", type=int, default=160, help="200 Hz physics steps of passive settling")
    ap.add_argument("--grid-step", type=float, default=15.0)
    ap.add_argument("--grid-dirs", type=int, default=8)
    ap.add_argument("--random-so3", type=int, default=96)
    ap.add_argument("--drop-z", type=float, default=0.16)
    ap.add_argument("--seed", type=int, default=20261224)
    a = ap.parse_args()
    lower_priority()
    rng = np.random.default_rng(a.seed)
    angles = list(np.arange(0.0, 180.0 + 0.1, a.grid_step))
    dirs = list(np.linspace(0.0, 360.0, a.grid_dirs, endpoint=False))
    case_list = make_cases(rng, angles, dirs, a.random_so3)
    sim = vn.Sim()
    pol = vn.Policy(a.policy)
    rows = []
    t0 = time.perf_counter()
    for n, (name, q, joints, kind, theta, phi, jmode) in enumerate(case_list, 1):
        # Let it fall naturally with the initial joints held.
        sim.reset(joints, q, a.drop_z)
        for _ in range(a.settle_physics):
            sim.bam.update()
            mj.mj_step(sim.m, sim.d)
        g0 = gravity_body(sim)
        cls0 = classify(g0)
        zs0, tilt0 = sim.state()
        settled_q = sim.d.qpos[sim.q].copy()
        settled_v = sim.d.qvel[sim.v].copy()
        # Start the policy from this resting state with a fresh controller.
        sim.bam.reset()
        sim.bam.q_target[:] = settled_q
        prev = np.zeros(10, dtype=np.float32)
        zs, ts, angs = [], [], []
        for i in range(a.steps):
            aa = pol(sim.obs(prev)).astype(np.float32)
            sim.bam.q_target[:] = np.clip(vn.HOME + aa, sim.lo, sim.hi)
            for _ in range(4):
                sim.bam.update()
                mj.mj_step(sim.m, sim.d)
            prev = aa
            z1, t1 = sim.state()
            zs.append(z1); ts.append(t1); angs.append(float(np.linalg.norm(sim.d.qvel[3:6])))
        zs = np.asarray(zs); ts = np.asarray(ts); angs = np.asarray(angs)
        good = (zs >= 0.085) & (ts <= math.radians(20.0)) & (angs <= 1.5)
        rows.append({
            "name": name, "kind": kind, "tilt_deg": theta, "direction_deg": phi, "joint_mode": jmode,
            "settled_class": cls0, "settled_z": round(float(zs0), 4), "settled_tilt_deg": round(math.degrees(tilt0), 1),
            "settled_gravity": [round(float(x), 3) for x in g0],
            "final_z": round(float(zs[-100:].mean()), 4), "final_tilt_deg": round(float(math.degrees(ts[-100:].mean())), 1),
            "hold_steps": int(good.sum()), "success": bool(good[-100:].all()),
            "last_good_step": int(np.where(good)[0].max()) if good.any() else -1,
            "settled_joint_speed": round(float(np.linalg.norm(settled_v)), 3),
        })
        if n % 20 == 0 or n == len(case_list):
            cur = sum(r["success"] for r in rows)
            print(f"{n}/{len(case_list)} success={cur} elapsed={time.perf_counter()-t0:.0f}s", flush=True)

    def rate(sub):
        return round(sum(r["success"] for r in sub) / len(sub), 4) if sub else None

    summary = {
        "policy": str(a.policy), "cases": len(rows), "success": sum(r["success"] for r in rows),
        "success_rate": rate(rows), "elapsed_s": round(time.perf_counter() - t0, 1),
        "protocol": "release from z=%.2f, settle %.2fs passively, then policy for %.2fs, hold last 2s" % (
            a.drop_z, a.settle_physics * 0.005, a.steps * 0.02),
        "by_kind": {k: {"n": len([r for r in rows if r["kind"] == k]), "success_rate": rate([r for r in rows if r["kind"] == k])} for k in ("grid", "so3")},
        "by_settled_class": {c: {"n": len([r for r in rows if r["settled_class"] == c]), "success_rate": rate([r for r in rows if r["settled_class"] == c])} for c in PROTOS},
        "grid_by_angle": {
            str(a0): {"n": len([r for r in rows if r["kind"] == "grid" and r["tilt_deg"] == a0]),
                       "success_rate": rate([r for r in rows if r["kind"] == "grid" and r["tilt_deg"] == a0])}
            for a0 in angles
        },
        "rows": rows,
        "notes": "Native MuJoCo 4.0.1 + BAM-HD1910; 50 Hz policy; no DR; finite test set, not a proof over every angle.",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps({k: summary[k] for k in ("cases", "success", "success_rate", "by_kind", "by_settled_class")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
