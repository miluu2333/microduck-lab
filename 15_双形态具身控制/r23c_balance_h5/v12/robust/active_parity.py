"""Step the merged graph and the two original policies with identical sensor traces."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .active_policy import TASKS, ActiveHead, read_weights
from .active_runtime import Combined
from .active_timing import UNIT, TimedHead, load_gains
from .base import AXES, Frozen, r23c_limits
from .hip_head import HipHead, load_rule
from .protocol import HEAD, head_drive
from .quiet import Budget, restrict
from .rescue_policy import RescueHead, load_gate


def reference_trace(task, length):
    rng = np.random.default_rng(707)
    x = rng.normal(0, 0.18, (length, 34 if task == "rise" else 61))
    x[:, :3] *= 7
    x[:, 20:34] *= 3
    x[:, 5] = -1
    if task == "rise":
        # Hold three orientations, then emulate a roll back to standing.
        for start, stop, g in (
            (0, 155, [-0.95, 0.02, 0.34]),
            (165, 212, [0.98, 0.01, 0.15]),
            (218, 255, [0.05, -0.98, -0.15]),
            (255, 420, [-0.8, -0.25, 0.42]),
        ):
            x[start:stop, 3:6] = g + rng.normal(0, 0.04, x[start:stop, 3:6].shape)
    else:
        x[:, 48:] = 0
        x[:, 51:55] = np.sin(
            np.arange(length)[:, None] * np.array([0.071, 0.053, 0.015, 0.13]) + 0.5
        ) * [0.32, 0.35, 0.5, 0.06]
    x[:, 3:6] /= np.linalg.norm(x[:, 3:6], axis=1)[:, None]
    return x.astype(np.float32)


def verify(task, weights, bundle, pace, gains=UNIT, rule=None, guard=None):
    from actor import RecurrentDuck
    from world import HOME

    from .native import V11

    net = Combined(bundle, task, weights)
    if net.gains != gains or net.rule != rule or net.guard != guard:
        raise ValueError("different export timing")
    original = RecurrentDuck(V11) if task == "rise" else Frozen("mud")
    lo, hi = np.array([r23c_limits()[k] for k in AXES]).T
    seq = reference_trace(task, 512)
    if task == "balance":
        ref = head_drive(seq[:, None, 51:55], "roll")[:, 0]
    errors = np.zeros(4)
    active = 0
    streams = [seq, seq[:50]]
    if rule is not None:
        from .base import ROOT

        # Provide an unambiguous late extension on the random IMU trace and
        # check real hip signals separately. Neither is a physics score.
        seq[401:441, 22] = -4
        seq[401:441, 31] = 4
        if guard:
            # Force multiple failed attempts, then a prolonged side and front
            # transfer. These are synthetic sensor inputs, not scored trials.
            retry = np.zeros((500, 34), np.float32)
            retry[:, 3:6] = (-0.94, 0.0, 0.34)
            retry[:, 22] = -4
            retry[:, 31] = 4
            retry[320:399, 3:6] = (0.0, 1.0, 0.0)
            retry[399:, 3:6] = (0.88, 0.0, 0.475)
            retry[:, 3:6] /= np.linalg.norm(retry[:, 3:6], axis=1)[:, None]
            streams.append(retry)
        for name in ("back", "left", "right", "front", "inverted"):
            with np.load(ROOT / "references/r23c_v11_base" / (name + ".npz")) as z:
                v = z["qvel"]
                obs = np.column_stack(
                    (v[:, 3:6], z["gravity"], z["qpos"][:, 7:] - original.home, v[:, 6:])
                )
            trace = obs[40:230].astype(np.float32)
            streams.append(trace)
    bow_active = roll_active = 0
    for j, stream in enumerate(streams):
        net.reset()
        if task == "rise":
            original.reset()
        head = TimedHead(weights, gains) if task == "rise" else ActiveHead(task, weights)
        if rule is not None:
            head = RescueHead(weights, rule, guard) if guard else HipHead(weights, rule)
        for k, x in enumerate(stream):
            if k % 20 == 0:
                pace.check()
            if task == "rise":
                q = original.act(x)
            else:
                q = original.predict(x[None])[0].astype(float) + HOME
                q[list(HEAD)] = HOME[list(HEAD)] + ref[k]
            if rule is not None:
                q = q.copy()
                mode = int(original.memory[0, 0])
                q[list(HEAD)] = (
                    head.sample(x, q, mode, original.memory) if guard else head.sample(x, q, mode)
                )
                if np.abs(head.commands[-1]).max() > 1e-5:
                    bow_active += int(head.modes[-1] == 7)
                    roll_active += int(head.modes[-1] in (3, 4))
            else:
                q[list(HEAD)] = head(q[list(HEAD)], x[3:6].astype(float), x[:3].astype(float))
            net.step(x)
            d = [
                np.max(abs(net.raw - q)),
                np.max(abs(net.goal - np.clip(q, lo, hi))),
                np.max(abs(net.commands[-1] - head.commands[-1])),
                np.max(abs(net.memory - original.memory)) if task == "rise" else 0,
            ]
            if not np.isfinite(d).all() or max(d) > 1e-5:
                raise ValueError((task, j, k, d))
            active += int(np.max(abs(net.commands[-1])) > 1e-5)
            errors = np.maximum(errors, d)
    if not active:
        raise ValueError("test did not exercise the learned branch")
    if rule and ((rule["bow"] and not bow_active) or (rule["roll"] and not roll_active)):
        raise ValueError(f"incomplete action coverage: bow={bow_active} roll={roll_active}")
    return dict(
        model=net.sha,
        frames=sum(map(len, streams)),
        resets=len(streams),
        turn_frames=roll_active,
        bow_frames=bow_active,
        active=active,
        **dict(
            zip(
                ("max_raw_rad", "max_goal_rad", "max_bias_rad", "max_memory"),
                errors.tolist(),
                strict=True,
            )
        ),
    )


def main():
    restrict()
    from common import save

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--iteration", type=int)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    pace = Budget(0.25)
    result = {}
    for t in TASKS:
        w = read_weights(
            args.fit / (f"{t}_{args.iteration:04}.json" if args.iteration is not None else f"{t}.json"),
            t,
        )
        rule = load_rule(args.fit, t, w)
        result[t] = verify(
            t, w, args.bundle, pace, load_gains(args.fit, t, w), rule, load_gate(args.fit, t, rule)
        )
        print("PASS", t, result[t], flush=True)
    if args.out:
        save(args.out, result)


if __name__ == "__main__":
    main()
