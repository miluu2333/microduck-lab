"""Collect and replay accepted R23C V11R sequences on a training-only stream.

Only the original recurrent controller generates labels. No gradients, model edits,
or updates. Preserve the temporal order; individual frames are not Markov labels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from actor import RecurrentDuck
from common import MODEL, Pace, save, sha
from world import HD, HOME, Sim

from .base import AXES, V11_SHA, Frozen, RiseReference, check_stop
from .native import V11, place, trial
from .protocol import DT, LEGS, POSES, fallen_quats, plan


def check_clip(obs, goals, phase, reference, base, sim):
    """Causal reconstruction. Compare the ten joints to the reachable correction band."""
    if (
        len(obs) < 50
        or obs.shape != (len(goals), 61)
        or goals.shape != (len(obs), 14)
        or len(phase) != len(goals)
    ):
        raise ValueError("malformed demonstration")
    if not np.isfinite(obs).all() or not np.isfinite(goals).all():
        raise ValueError("non-finite demonstration")
    np.testing.assert_allclose(obs[1:, 34:48], goals[:-1], atol=1.0e-6)
    assert not np.any(obs[0, 34:48]) and not np.any(obs[:, 48:])
    reference.reset()
    predictions = []
    phases = []
    for row in obs:
        predictions.append(reference.predict(row[None], HOME))
        phases.append(int(reference.mem[0, 0]))
    np.testing.assert_array_equal(phases, phase)
    predicted = np.vstack(predictions)
    np.testing.assert_allclose(predicted, goals, atol=2.0e-5)
    # This is teacher forcing on the same states, not a closed-loop success rate.
    proposed = np.clip(base.predict(obs), sim.lo - HOME, sim.hi - HOME)
    gap = abs(goals[:, LEGS] - proposed[:, LEGS])
    return {
        "replay_absmax_rad": float(abs(predicted - goals).max()),
        "leg_gap_p95_rad": float(np.quantile(gap, 0.95)),
        "frames_outside_0p10_rad": int((gap.max(1) > 0.1).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--n", type=int, choices=(7, 14), default=14)
    a = parser.parse_args()
    check_stop()
    sim = Sim(fast=False, source="scene")
    ref = RiseReference(1)
    teacher = RecurrentDuck(V11)
    base = Frozen("mud")
    if tuple(sim.names) != AXES or a.block < 0:
        raise ValueError("model or block")
    # Separate index and RNG from the developer comparison files. The two passes
    # cover the same seven pose families, with HOME first and random joints second.
    p = plan("rise", "train", 10_000_000 + a.block, 2, a.n)
    p.pose[:] = np.arange(a.n) % len(POSES)
    p.random_joints[:] = np.arange(a.n) >= len(POSES)
    p.start_q[:] = fallen_quats(np.random.default_rng([p.seed, 331]), p.pose)
    a.out.mkdir(exist_ok=False, parents=True)
    rows = []
    manifest = {
        "schema": 1,
        "status": "incomplete",
        "split": p.split,
        "seed": p.seed,
        "block": p.block,
        "dt": DT,
        "teacher_sha256": V11_SHA,
        "comparison_sha256": base.digest,
        "scene_sha256": sha(MODEL / "scene.xml"),
        "hd1910_sha256": sha(HD),
        "joints": list(AXES),
        "phase_names": teacher.phases,
        "home_rad": HOME.tolist(),
        "trials": rows,
    }
    pace = Pace(0.25)
    for i in range(a.n):
        check_stop()
        rng = np.random.default_rng([p.seed, i, 1449])
        cfg = {
            "pack_g": rng.uniform(44.0, 66.0),
            "head": rng.uniform(0.96, 1.04),
            "mu": rng.uniform(0.72, 1.18),
            "volt": rng.uniform(7.0, 7.5),
            "kp": rng.uniform(4.8, 5.2),
            "delay": int(rng.integers(0, 3)),
        }
        sim.vary(**cfg)
        slope = 0.0 if i < len(POSES) else rng.uniform(1.0, 4.0)
        normal = place(sim, p, i, rng, slope)
        trace = []
        start, result = trial(sim, p, i, teacher, False, normal, pace, record=trace)
        row = {
            "index": i,
            "pose": result["pose"],
            "random_joints": bool(p.random_joints[i]),
            "slope_deg": slope,
            "normal": normal.tolist(),
            "initial_sha256": start,
            "domain": cfg,
            "stable": result["passed"],
            "hold_start_s": result["hold_start_s"],
            "peak_overrun_rad": result["max_measured_limit_overrun_rad"],
            "clipped": result["command_clip_fraction"] > 0,
            "neck_outside": result["neck_outside_R23C"],
        }
        row["accepted"] = bool(
            row["stable"]
            and not row["clipped"]
            and not row["neck_outside"]
            and row["peak_overrun_rad"] == 0
        )
        if row["accepted"]:
            # Keep the first steady second. Use the entire 10 s for gating relapses.
            end = round((result["hold_start_s"] + 1.0) / DT)
            obs, goals, phase = zip(*trace[:end], strict=True)
            obs = np.asarray(obs, dtype=np.float32)
            goals = np.asarray(goals, dtype=np.float32)
            ids = np.asarray([teacher.phases.index(name) for name in phase], dtype=np.int16)
            stat = check_clip(obs, goals, ids, ref, base, sim)
            path = a.out / f"rise_{i:02d}.npz"
            np.savez_compressed(path, obs=obs, target_delta_rad=goals, phase_id=ids)
            with np.load(path, allow_pickle=False) as v:
                for key, actual in zip(
                    ("obs", "target_delta_rad", "phase_id"), (obs, goals, ids), strict=True
                ):
                    np.testing.assert_array_equal(v[key], actual)
            row.update(file=path.name, frames=len(obs), sha256=sha(path), **stat)
        rows.append(row)
        save(a.out / "manifest.json", manifest)
        print(i, row["pose"], "accepted", row["accepted"], flush=True)
    manifest.update(
        status="complete",
        accepted=sum(row["accepted"] for row in rows),
        frames=sum(row.get("frames", 0) for row in rows),
        outside_frames=sum(row.get("frames_outside_0p10_rad", 0) for row in rows),
    )
    save(a.out / "manifest.json", manifest)
    print("REPLAY COMPLETE", manifest["accepted"], manifest["frames"], manifest["outside_frames"])


if __name__ == "__main__":
    main()
