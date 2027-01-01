"""Additional stance checks. Never change the original training reward or pass flag."""

from __future__ import annotations

import numpy as np

from .protocol import DT


def stance(trace, row):
    """Inspect the final full second. score() ordinarily accepts single support."""
    n = round(1 / DT)
    keys = ("tilt", "z", "speed", "omega", "nonfoot", "left", "right")
    t = {k: np.asarray(trace[k]) for k in keys}
    if any(a.shape != t["left"].shape or not np.isfinite(a).all() for a in t.values()):
        raise ValueError("invalid load trajectory")
    if t["left"].ndim != 1 or len(t["left"]) < n:
        raise ValueError("need a second of contact data")
    left, right = t["left"] > 0.25, t["right"] > 0.25
    stable = (
        (t["tilt"] <= 10)
        & (t["z"] >= 0.080)
        & (t["speed"] <= 0.11)
        & (t["omega"] <= 1.4)
        & (t["nonfoot"] < 1.0)
        & (left | right)
    )
    both = left & right
    if (
        abs(np.mean(both) - row["both_loaded_frac"]) > 1e-5
        or abs(np.mean(stable) - row["stable_frac"]) > 1e-5
        or bool(stable[-25:].all()) != row["final_hold"]
    ):
        raise ValueError("contact data disagree with the original grade")
    low = np.minimum(t["left"], t["right"])[-n:]
    return {
        "both_frames": int(both[-n:].sum()),
        "stable_frames": int(stable[-n:].sum()),
        "min_foot_load_N": round(float(low.min()), 5),
        "stable_on_both": bool((both & stable)[-n:].all()),
    }


def summary(rows, samples):
    checked = list(zip(rows, samples, strict=True))
    return {
        "n": len(rows),
        "last_second_both_loaded": sum(s["both_frames"] == round(1 / DT) for s in samples),
        "last_second_stable_on_both": sum(s["stable_on_both"] for s in samples),
        "pass_and_stable_on_both": sum(r["passed"] and s["stable_on_both"] for r, s in checked),
        "strict_and_stable_on_both": sum(r["strict"] and s["stable_on_both"] for r, s in checked),
        "lost_with_extra_requirement": [
            i for i, (r, s) in enumerate(checked) if r["passed"] and not s["stable_on_both"]
        ],
        "samples": samples,
    }
