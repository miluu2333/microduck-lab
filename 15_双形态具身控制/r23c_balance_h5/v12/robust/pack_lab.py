"""Bundle checked R23C replays and the *training* reward decomposition. No simulator or optimizer."""

from __future__ import annotations

import base64
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from .head_cases import LABELS, PROBES
from .profile import KEYS, LIMIT, NOTES, defaults
from .protocol import DT, HORIZON

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
ASSETS = HERE / "lab" / "assets"
CACHE = ROOT / "logs/lab_capture"
PAIRS = {"rise": range(7), "balance": (13, 6, 0), "gait": (3, 10)}
POSES = {
    "belly": "俯卧",
    "back": "仰卧",
    "side_a": "侧卧 A",
    "side_b": "侧卧 B",
    "inverted": "倒立",
    "oblique": "斜倒",
    "random_SO3": "随机姿态",
}
SIGNALS = (
    "tilt",
    "z",
    "speed",
    "omega",
    "dx",
    "dy",
    "vx",
    "vy",
    "wz",
    "yaw",
    "left",
    "right",
    "nonfoot",
    "support_speed",
    "limit_error",
    "clamp_rad",
    "capture",
    "head_err",
    "push_x",
    "push_y",
)
AXIS_CN = [
    "左髋偏航",
    "左髋侧摆",
    "左髋俯仰",
    "左膝",
    "左踝",
    "颈俯仰",
    "头俯仰",
    "头偏航",
    "头侧摆",
    "右髋偏航",
    "右髋侧摆",
    "右髋俯仰",
    "右膝",
    "右踝",
]


def collect(task, i, arm, opposed=True, slug=None):
    prefix = slug or f"{task}-{i}"
    with np.load(CACHE / f"{prefix}-{arm}.npz", allow_pickle=False) as stream:
        f = {name: stream[name] for name in stream.files}
    report = HERE / "evidence" / str(f["source"])
    if str(f["source_sha"]) != sha256(report.read_bytes()).hexdigest():
        raise ValueError("stale capture source")
    expected = json.loads(report.read_text(encoding="utf-8-sig"))["episodes"][str(f["key"])][i]
    if json.loads(str(f["result"])) != expected or (opposed and expected["passed"] != (arm == "a")):
        raise ValueError("unexpected grade or data")
    assert f["bodies"].shape == (1 + HORIZON[task], 15, 7)
    np.testing.assert_allclose(np.linalg.norm(f["bodies"][:, :, 3:], axis=-1), 1, atol=1e-6)
    np.testing.assert_allclose(abs(f["raw_clip"]).max(1), f["clamp_rad"], atol=1e-7)
    return f


def contributions(task, items):
    import torch

    from .base import AXES, r23c_limits
    from .objectives import (
        MotionEvents,
        dense_terms,
        feedback,
        head_terms,
        limit_terms,
        weighted,
    )
    from .protocol import HEAD

    # Horizontal body velocities and yaw rate are recorded. Events need just
    # the two vector norms. Reproduce those exactly up to float32 rounding.
    def tensor(k):
        return torch.from_numpy(np.stack([f[k] for f in items], axis=1)).float()

    vx, vy, wz = tensor("vx"), tensor("vy"), tensor("wz")
    vz = (tensor("speed").square() - vx.square() - vy.square()).clamp_min(0).sqrt()
    wxy = (tensor("omega").square() - wz.square()).clamp_min(0).sqrt()
    n, steps = len(items), HORIZON[task]
    state = {
        "tilt": tensor("tilt"),
        "yaw": tensor("yaw"),
        "touch": tensor("nonfoot"),
        "capture": tensor("capture"),
        "xyz": torch.stack([tensor(k) for k in ("dx", "dy", "z")], dim=-1),
        "vel": torch.stack([vx, vy, vz], dim=-1),
        "ang": torch.stack([wxy, torch.zeros_like(wxy), wz], dim=-1),
        "loaded": torch.stack([tensor("left"), tensor("right")], dim=-1) > 0.25,
    }
    push = torch.stack([tensor("push_x"), tensor("push_y")], dim=-1)
    yaw0 = torch.tensor([float(f["yaw0"]) for f in items], dtype=torch.float32)
    twist = tensor("twist")
    flat = {key: x.flatten(0, 1) for key, x in state.items()}
    command = twist.flatten(0, 1)
    slip = tensor("support_speed").flatten()
    parts = {k: v.reshape(steps, n) for k, v in dense_terms(task, flat, command, slip).items()}
    limits = limit_terms(tensor("clamp_rad"), tensor("limit_error"))
    parts.update(limits)
    head = {}
    if task == "rise":
        home = torch.as_tensor(
            np.stack([f.get("home", [0.349, 0.349, 0, 0]) for f in items]), dtype=torch.float32
        )
        q = tensor("joint")[:, :, HEAD] + home
        domain = r23c_limits()
        head = head_terms(task, state, angles=q, limits=torch.tensor([domain[AXES[j]] for j in HEAD]))
    if task == "balance":
        error = tensor("joint")[:, :, HEAD] - tensor("head_command")
        torch.testing.assert_close(error.norm(dim=-1), tensor("head_err"), atol=1e-6, rtol=1e-5)
        head = head_terms(task, state, error=error)
    parts.update(head)
    ev = MotionEvents(n, "cpu")
    events = []
    for k in range(steps):
        row = {field: value[k] for field, value in state.items()}
        events.append(ev.terms(task, k, row, twist[k], yaw0, push[k]))
    for name in events[0]:
        parts[name] = torch.stack([e[name] for e in events])
    assert set(parts) == set(KEYS[task])
    # Check per-frame accounting for defaults and a deliberately uneven profile.
    for profile in (
        defaults()["weights"][task],
        {key: (j % 5) * 0.63 for j, key in enumerate(KEYS[task])},
    ):
        du = torch.zeros(n * steps, 10)
        score = feedback(task, flat, command, du, du, torch.zeros(n * steps), slip, profile).reshape(
            steps, n
        )
        score += weighted(limits, profile)
        if head:
            score += weighted(head, profile)
        score += torch.stack([weighted(e, profile) for e in events])
        torch.testing.assert_close(score, weighted(parts, profile), atol=3e-7, rtol=2e-6)
    return torch.stack([parts[k] for k in KEYS[task]], dim=-1).permute(1, 0, 2).numpy()


def packed(data, dtype="<f4"):
    assert np.isfinite(data).all()
    return base64.b64encode(np.asarray(data, dtype=dtype).tobytes()).decode("ascii")


def coordination(f):
    from .paired_report import motions

    co, sig = f["coordination"], f["signals"]
    launches, turn = motions({"co": co, "sig": sig})
    struck = next((r for r in launches if r["bow"] is not None), None)
    action = struck or next((r for r in launches if r["extension"] is not None), {})
    aligned = np.convolve((co[:, 1] > 0.86).astype(int), np.ones(5), "valid")
    back = np.flatnonzero(aligned == 5)
    cue = {
        "back": int(back[0]) if len(back) else -1,
        "turn": int(turn) if turn is not None else -1,
        "launches": launches,
        "attempt": action.get("attempt", 0),
        **{key: action[key] if action.get(key) is not None else -1 for key in ("tuck", "bow", "extension")},
    }
    return cue


def bundle(f, values):
    row = json.loads(str(f["result"]))
    body = f["bodies"].copy()
    body[:, :, :3] *= 10000
    body[:, :, 3:] *= 32760
    assert np.max(abs(body)) < 32767
    pos = np.stack([f["dx"], f["dy"]], axis=1)
    drift = np.linalg.norm(pos - pos[50:70].mean(0), axis=1)
    if "max_drift_m" in row:
        assert abs(drift[round(1.15 / DT) :].max() - row["max_drift_m"]) < 1e-5
    series = {k: f[k] for k in SIGNALS}
    if "head_load" in f:
        series.update(head_load=f["head_load"], head_com=f["head_com"])
    if "momentum" in f:
        total, head, rest = f["momentum"][:, :3].T
        np.testing.assert_allclose(total, head + rest, atol=1e-9, rtol=0)
        series.update(momentum_total=total, momentum_head=head, momentum_rest=rest)
    if "coordination" in f:
        values_hip = f["coordination"]
        assert values_hip.shape == (len(f["joint"]), 6)
        series["hip_bend"] = f["hip_bend"]
        series["pitch_rate"] = f["signals"][:, 1]
        series.update(
            zip(
                ("hip_rate", "back_axis", "extra_neck", "extra_pitch", "parent_mode", "turn_assist"),
                values_hip.T,
                strict=True,
            )
        )
    series.update(
        drift=drift,
        cmd=f["twist"][:, 0],
        turnCmd=f["twist"][:, 2],
        torque=np.linalg.norm(f["wrench"][:, 3:], axis=1),
    )
    for j, k in enumerate("xyz"):
        series["com_" + k] = f["com"][:, j]
        for side, foot in enumerate("lr"):
            series[foot + "_" + k] = f["feet"][:, side, j]
    return {
        "result": row,
        **({"cue": coordination(f)} if "coordination" in f else {}),
        "ref": str(f["source"]),
        "sourceSha": str(f["source_sha"]),
        "key": str(f["key"]),
        "normal": f["normal"].tolist(),
        "poses": packed(np.rint(body), "<i2"),
        "headRef": packed(f["head_command"]) if "head_target_span_rad" in row else None,
        "data": {k: packed(v) for k, v in series.items()},
        "terms": packed(values),
        "clip": packed(f["raw_clip"]),
        "joint": packed(f["joint"]),
        "goal": packed(f["goal"]),
    }


def emit(path, lhs, obj):
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    value = (lhs + "=" + text + ";\n").encode()
    path = ASSETS / path
    if not path.exists() or path.read_bytes() != value:
        path.with_suffix(".part").write_bytes(value)
        path.with_suffix(".part").replace(path)
    return sha256(value).hexdigest()


def paired_margin(task, data):
    """Use precisely the same float32 inputs as the browser, then sum in float64."""
    passed = [o["result"]["passed"] for o in data]
    if passed[0] == passed[1]:
        return None
    terms = [np.frombuffer(base64.b64decode(o["terms"]), "<f4") for o in data]
    parts = [v.reshape(-1, len(KEYS[task])).astype(float).sum(0) for v in terms]
    win = passed.index(True)
    return {"win": win, "delta": (parts[win] - parts[1 - win]).tolist()}


def head_guide():
    from .base import AXES, r23c_limits
    from .protocol import ASSIST_HIGH, ASSIST_LOW, HEAD

    bounds = r23c_limits()
    return {
        "limits": [list(bounds[AXES[i]]) for i in HEAD],
        "assist": [list(v) for v in zip(ASSIST_LOW, ASSIST_HIGH, strict=True)],
    }


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(1)
    assets = {}
    frames = 0
    for task, idx in PAIRS.items():
        items = [collect(task, i, arm) for i in idx for arm in "ab"]
        values = contributions(task, items)
        for j, i in enumerate(idx):
            k = 2 * j
            a, b = items[k : k + 2]
            for key in ("q0", "normal", "twist", "head_command", "push_x", "push_y"):
                np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_array_equal(a["bodies"][0], b["bodies"][0])
            data = [bundle(d, v) for d, v in zip([a, b], values[k : k + 2], strict=True)]
            slug = f"{task}-{i}"
            digest = emit(slug + ".js", f'window.DUCK_DATA["{slug}"]', data)
            assets[slug] = {
                "task": task,
                "idx": i,
                "name": POSES.get(data[0]["result"].get("pose"), ""),
                "margin": paired_margin(task, data),
                "sha": digest,
            }
            frames += HORIZON[task] * 2
            baseline = np.array([defaults()["weights"][task][name] for name in KEYS[task]])
            print(
                slug,
                "default A/B",
                np.round(values[k : k + 2].astype(float).sum(1) @ baseline, 4),
                flush=True,
            )
    for slug, src, i, mode, title, context, note in PROBES:
        report = json.loads((HERE / "evidence" / (src + ".json")).read_text("utf-8"))
        task = report["task"]
        cases = report["episodes"]
        extra = {
            "n": report["n"],
            "arms": [
                {
                    k: report["summary"][arm][k]
                    for k in ("passed", "strict", "head_overruns", "median_span_deg")
                }
                for arm in ("base", mode)
            ],
        }
        extra["wins"] = sum(
            b["passed"] and not a["passed"] for a, b in zip(cases["base"], cases[mode], strict=True)
        )
        extra["losses"] = sum(
            a["passed"] and not b["passed"] for a, b in zip(cases["base"], cases[mode], strict=True)
        )
        a, b = [collect(task, i, arm, False, slug) for arm in "ab"]
        assert str(a["key"]) == "base" and str(b["key"]) == mode
        for key in ("q0", "normal", "twist", "push_x", "push_y"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a["bodies"][0], b["bodies"][0])
        assert np.array_equal(a["head_command"], b["head_command"]) == (mode != "wide")
        items = [a, b]
        data = [bundle(d, v) for d, v in zip(items, contributions(task, items), strict=True)]
        digest = emit(slug + ".js", f'window.DUCK_DATA["{slug}"]', data)
        assets[slug] = {
            "task": task,
            "idx": i,
            "name": title,
            "probe": True,
            "margin": paired_margin(task, data),
            "study": extra,
            "context": context,
            "note": note,
            "sides": ["重试前弓" if src == "head_rescue_train_rise" else "原动作", LABELS[mode]],
            **({"training": mode} if mode in ("learned", "screened") else {}),
            **({"training": "candidate"} if report.get("split") == "train" else {}),
            "sha": digest,
        }
        frames += HORIZON[task] * 2
    # Dev-only score diagnostics. Do not pick only successful calibrations.
    gait = [collect("gait", i, arm, False) for i in range(16) for arm in "ab"]
    components = contributions("gait", gait).astype(float).sum(1)
    cohort = []
    for i in range(16):
        a, b = gait[2 * i : 2 * i + 2]
        for key in ("q0", "normal", "twist", "head_command", "push_x", "push_y"):
            np.testing.assert_array_equal(a[key], b[key])
        cohort.append(
            [
                {
                    "passed": json.loads(str(f["result"]))["passed"],
                    "parts": components[2 * i + j].tolist(),
                }
                for j, f in enumerate((a, b))
            ]
        )
    assert sum(row["passed"] for pair in cohort for row in pair) == 2
    emit(
        "catalog.js",
        "window.DUCK_CATALOG",
        {
            "defaults": defaults(),
            "limit": LIMIT,
            "notes": NOTES,
            "cohort": cohort,
            "terms": KEYS,
            "axes": AXIS_CN,
            "headGuide": head_guide(),
            "cases": assets,
            "dt": DT,
            "frames": frames,
            "modelSha": sha256((ROOT / "model/scene.xml").read_bytes()).hexdigest(),
        },
    )
    print(
        "PASS",
        len(assets),
        "pairs",
        frames,
        "measured timesteps,",
        sum(p.stat().st_size for p in ASSETS.glob("*.js")),
        "bytes",
    )


if __name__ == "__main__":
    main()
