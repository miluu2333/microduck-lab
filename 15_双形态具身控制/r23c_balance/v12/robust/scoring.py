"""Independent episode metrics. A fall and subsequent recovery cannot pass balance."""

import numpy as np

from .protocol import DT, HEAD_RMSE_MAX, POSES


def first_run(mask, seconds):
    length = round(seconds / DT)
    if len(mask) < length:
        return None
    runs = np.convolve(mask.astype(np.int32), np.ones(length, dtype=np.int32), "valid")
    hit = np.flatnonzero(runs == length)
    return None if not len(hit) else int(hit[0])


def steps_from_load(left, right):
    """Alternating exclusive support phases lasting at least 60 ms, not toe chatter."""
    state = (left & ~right).astype(int) - (right & ~left).astype(int)
    switches, prev = 0, 0
    for i in range(2, len(state)):
        if state[i] and state[i] == state[i - 1] == state[i - 2]:
            switches += int(prev == -state[i])
            prev = state[i]
    return switches


def metric(x):
    return round(float(x), 5)


def vector(x):
    return [metric(a) for a in x]


def score(p, trace, i, moving, initial_tilt, home, trace_column=None):
    if np.asarray(home).shape != (4,):
        raise ValueError("pass only the four head/neck home angles")
    column = i if trace_column is None else trace_column
    t = {key: a[:, column].astype(float) for key, a in trace.items()}
    if any(len(x) != p.steps or not np.isfinite(x).all() for x in t.values()):
        raise ValueError("nonfinite/partial trajectories cannot be scored")
    left = t["left"] > 0.25
    right = t["right"] > 0.25
    support = left | right
    touch = t["nonfoot"] >= 1.0
    tilted = t["tilt"] >= 60.0
    fall = bool(tilted.any())
    eligible = (
        (t["tilt"] <= 10)
        & (t["z"] >= 0.080)
        & (t["speed"] <= 0.11)
        & (t["omega"] <= 1.4)
        & ~touch
        & support
    )
    active = slice(round(1.15 / DT), None)
    observed = np.stack([t[key] for key in ("neck", "pitch", "pan", "roll")], 1)
    movement = np.ptp(observed[active], 0)
    hd_ok = True
    out = {
        "case": p.block * len(p.cols) + i,
        "terrain_id": int(p.cols[i]),
        "row": int(p.rows[i]),
        "initial_tilt_deg": metric(initial_tilt),
        "max_tilt_deg": metric(t["tilt"].max()),
        "last_tilt_deg": metric(t["tilt"][-1]),
        "both_loaded_frac": metric((left & right).mean()),
        "nonfoot_peak_N": metric(t["nonfoot"].max()),
        "stable_frac": metric(eligible.mean()),
        "com_excursion_mm": vector(
            1000 * np.ptp(np.stack([t[k] for k in ("com_x", "com_y", "com_z")])[..., active], 1)
        ),
        "max_slip_proxy_mps": metric(t["support_speed"].max()),
        "foot_height_diff_peak_mm": metric(1000 * t["gap_foot"].max()),
        "final_hold": bool(eligible[-25:].all()),
        "max_measured_limit_overrun_rad": metric(t["limit_error"].max()),
        "command_clip_fraction": metric((t["clamp_rad"] > 0.00001).mean()),
        "head_span_rad": vector(movement),
        "max_abs_neck_rad": metric(np.abs(home[0] + t["neck"]).max()),
        "neck_outside_R23C": bool(((t["neck"] + home[0] > 0.46) | (t["neck"] + home[0] < -0.30)).any()),
    }
    if p.task == "rise":
        start = first_run(eligible, 1.0)
        again = start is not None and bool(
            ((t["tilt"] >= 30.0) | touch | (t["z"] < 0.066))[start + 50 :].any()
        )
        out.update(
            pose=POSES[p.pose[i]],
            random_joints=bool(p.random_joints[i]),
            hold_start_s=None if start is None else metric((start + 1) * DT),
            lost_after_hold=again,
        )
        out["passed"] = bool(
            initial_tilt >= 49.9 and start is not None and not again and eligible[-50:].all()
        )
        return out
    if moving:
        target = p.head[:, i]
        span = np.ptp(target[active], 0)
        err = np.sqrt(((observed[active] - target[active]) ** 2).mean(0))
        # An immobile head, or shaking from a fall, must not count as tracking.
        hd_ok = bool(
            (span > 0.02).all() and (movement >= 0.40 * span).all() and np.all(err <= HEAD_RMSE_MAX)
        )
        out.update(head_target_span_rad=vector(span), head_rmse_rad=vector(err))
    out.update(fell=fall, body_ground=bool(touch.any()), head_verified=hd_ok)
    acceptable = not fall and not out["body_ground"] and hd_ok
    pushes = []
    for a, b in p.pulses[i]:
        if b <= a:
            continue
        impulse = DT * np.stack([t["push_x"][a:b], t["push_y"][a:b]], 1).sum(0)
        pushes.append(
            {
                "at_s": metric(a * DT),
                "duration_s": metric((b - a) * DT),
                "impulse_xy_Ns": vector(impulse),
                "force_N": metric(np.linalg.norm(impulse) / ((b - a) * DT)),
            }
        )
    out["pushes"] = pushes
    if p.task == "balance":
        pos = np.stack([t["dx"], t["dy"]], 1)
        base = pos[round(1.0 / DT) : round(1.4 / DT)].mean(0)
        drift = np.linalg.norm(pos[active] - base, axis=1)
        for j, event in enumerate(pushes):
            a, b = p.pulses[i, j]
            end = p.pulses[i, j + 1, 0] if j + 1 < len(pushes) else len(eligible)
            ready = bool(eligible[a - 10 : a].all())
            start = first_run(eligible[b:end], 0.40)
            delay = None if start is None else metric((start + 1) * DT)
            event.update(
                ready=ready,
                recover_s=delay,
                peak_deg=metric(t["tilt"][a:end].max()),
                passed=bool(
                    ready and delay is not None and delay <= 1.25 and not (tilted | touch)[a:end].any()
                ),
            )
        out.update(max_drift_m=metric(drift.max()), final_drift_m=metric(drift[-1]))
        out["passed"] = bool(
            acceptable
            and out["final_hold"]
            and drift.max() <= 0.12
            and all(q["passed"] for q in pushes)
            and (pushes or eligible[active].mean() >= 0.90)
        )
        return out
    if p.task != "gait":
        raise ValueError(p.task)
    straight = slice(55, 156)
    turn = slice(209, 294)
    yaw = np.unwrap(t["yaw"])
    vx = t["vx"][straight].mean()
    cmd = p.twist[100, i, 0]
    yaw_cmd, actual = p.twist[250, i, 2], t["wz"][turn].mean()
    count = steps_from_load(left[straight], right[straight])
    straight_error = abs(vx - cmd)
    turn_error = abs(actual - yaw_cmd)
    heading_err = abs(np.rad2deg(yaw[155] - yaw[55]))
    brake = first_run(eligible[320:], 0.4)
    out.update(
        vx_cmd=metric(cmd),
        vx=metric(vx),
        vx_error=metric(straight_error),
        yaw_cmd=metric(yaw_cmd),
        yaw_rate=metric(actual),
        yaw_error=metric(turn_error),
        straight_heading_drift_deg=metric(heading_err),
        load_switches=count,
        stop_s=None if brake is None else metric((brake + 1) * DT),
    )
    out["passed"] = bool(
        acceptable
        and out["final_hold"]
        and count >= 2
        and straight_error <= 0.40 * cmd
        and heading_err <= 15
        and yaw_cmd * actual > 0
        and turn_error <= 0.4 * abs(yaw_cmd)
        and brake is not None
        and (brake + 1) * DT <= 1.2
    )
    return out


def summarize(rows):
    n = len(rows)
    if not n:
        raise ValueError("empty sample")
    summary = {
        "n": n,
        "passed": sum(r["passed"] for r in rows),
        "final_holds": sum(r["final_hold"] for r in rows),
        "neck_outside_R23C": sum(r["neck_outside_R23C"] for r in rows),
    }
    if "fell" in rows[0]:
        summary.update(
            falls=sum(r["fell"] for r in rows),
            body_ground=sum(r["body_ground"] for r in rows),
            head_verified=sum(r["head_verified"] for r in rows),
        )
    if "max_drift_m" in rows[0]:
        pushes = [event for r in rows for event in r["pushes"]]
        recovered = [e["recover_s"] for e in pushes if e["passed"]]
        summary.update(
            pushes=len(pushes),
            pushes_passed=len(recovered),
            unready=sum(not e["ready"] for e in pushes),
            successful_only_p95_s=metric(np.quantile(recovered, 0.95)) if recovered else None,
            drift_p95_m=metric(np.quantile([r["max_drift_m"] for r in rows], 0.95)),
        )
    if "hold_start_s" in rows[0]:
        ok = [r["hold_start_s"] for r in rows if r["passed"]]
        summary.update(
            secondary_loss=sum(r["lost_after_hold"] for r in rows),
            successful_only_p95_s=metric(np.quantile(ok, 0.95)) if ok else None,
        )
    if "vx" in rows[0]:
        summary.update(
            vx_mae=metric(np.mean([r["vx_error"] for r in rows])),
            yaw_mae=metric(np.mean([r["yaw_error"] for r in rows])),
            alternating=sum(r["load_switches"] >= 2 for r in rows),
        )
    return summary
