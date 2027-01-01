"""Append the learned head model to the verified ONNX teachers, for simulation only.

No conversion of the base weights. All inputs and outputs are float32, batch 1.
The added state is explicit so resets, angles, feedback and history are testable.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from .active_policy import TASKS, digest, model_id, read_weights
from .active_timing import UNIT, load_gains, timing_id, validate
from .base import AXES, ROOT, V11_SHA, model_path, r23c_limits
from .hip_head import PHASES, load_rule, rule_id
from .protocol import ASSIST_HIGH, ASSIST_LOW, ASSIST_RATE, BASE_SHA, DT
from .quiet import restrict
from .rescue_policy import gate_id, load_gate

EXTRA = "head_state"
WIDTH = 13
API = "microduck.r23c.coordinated.1"


class Builder:
    """Append ONNX arithmetic to the existing graph without changing its opset."""

    def __init__(self, model):
        from onnx import helper, numpy_helper

        self.g = model.graph
        self.h = helper
        self.init = numpy_helper.from_array
        self.count = 0
        self.pool = {}

    def tensor(self, name, size, inputs=False):
        group = self.g.input if inputs else self.g.output
        group.append(self.h.make_tensor_value_info(name, 1, [1, size]))
        return name

    def constant(self, a):
        if isinstance(a, str):
            return a
        value = np.array(a, dtype=np.int64 if isinstance(a, range) else np.float32)
        if not value.ndim:
            value = value.reshape(1, 1)
        k = (value.dtype.str, value.shape, value.tobytes())
        if k not in self.pool:
            name = f"active.const.{len(self.pool)}"
            self.g.initializer.append(self.init(value, name))
            self.pool[k] = name
        return self.pool[k]

    def __call__(self, op, *args, out=None, **attrs):
        self.count += 1
        name = out or f"active.op.{self.count}"
        self.g.node.append(
            self.h.make_node(op, [self.constant(a) for a in args], [name], name=name, **attrs)
        )
        return name

    def col(self, x, i, n=1):
        return self("Gather", x, range(i, i + n), axis=1)

    def cat(self, *args, out=None):
        return self("Concat", *args, out=out, axis=1)

    def sat(self, v, lo, hi):
        return self("Min", hi, self("Max", lo, v))


def graph(task, w, gains=UNIT, rule=None, guard=None):
    import onnx

    from world import HOME

    gains = validate(gains)
    gate_sha = gate_id(guard, rule)
    if rule is not None and (task != "rise" or gains != UNIT):
        raise ValueError("hip mode controls rise timing directly")
    if task != "rise" and gains != UNIT:
        raise ValueError("attempt gains are for rise only")

    path = ROOT / "checkpoints/r23c_v11.onnx" if task == "rise" else model_path("mud")
    parent = sha256(path.read_bytes()).hexdigest()
    if parent != (V11_SHA if task == "rise" else BASE_SHA):
        raise ValueError("teacher changed")
    m = onnx.load(str(path))
    if rule is not None and {p.key: p.value for p in m.metadata_props}["phase_names"] != PHASES:
        raise ValueError("unexpected parent phases")
    g = m.graph
    before = [i.SerializeToString() for i in g.initializer]
    if [i.name for i in g.input] != (["obs", "memory"] if task == "rise" else ["obs"]):
        raise ValueError("unexpected parent input")
    base = g.output[0].name
    if task == "rise" and g.output[1].name != "next_memory":
        raise ValueError("unexpected recurrent model")
    del g.output[0]
    b = Builder(m)
    col = b.col
    cat = b.cat
    sat = b.sat
    aux = b.tensor(EXTRA, WIDTH, True)

    def add(x, y):
        return b("Add", x, y)

    def sub(x, y):
        return b("Sub", x, y)

    def mul(x, y):
        return b("Mul", x, y)

    def div(x, y):
        return b("Div", x, y)

    def filt(x, i):
        u = col(aux, i)
        return add(u, mul(0.13, sub(x, u)))

    wx, wy, wz, gx, gy, gz = [col("obs", i) for i in range(6)]
    tx = filt(gx, 0)
    ty = filt(gy, 1)
    if task == "rise":
        q = col(base, 5, 4)
        pitch = col(q, 1)

        def lt(x, y):
            return b("Less", x, y)

        def gt(x, y):
            return b("Greater", x, y)

        def both(*args):
            y = args[0]
            for x in args[1:]:
                y = b("And", y, x)
            return y

        def pick(cond, x, y):
            return b("Where", cond, x, y)

        # Encode inactive age -1 as zero so an all-zero state starts clean.
        if rule is None:
            off = gt(gx, -0.18)
            armed = both(lt(gx, -0.68), gt(gz, 0.02), lt(pitch, -0.04))
            use = pick(armed, 1.0, pick(off, 0.0, col(aux, 2)))
            release = both(gt(use, 0.5), lt(gx, -0.62), gt(pitch, 0.105))
            age = pick(release, 0.0, pick(b("Or", off, armed), -1.0, sub(col(aux, 3), 1.0)))
        else:
            phase = col("next_memory", 0)
            back = both(gt(phase, 6.5), lt(gx, -0.18))
            hip = mul(0.5, sub(col(base, 2), col(base, 11)))
            speed = mul(0.5, sub(col("obs", 22), col("obs", 31)))
            old = pick(back, col(aux, 2), 0.0)
            tuck = both(back, lt(old, 0.5), gt(hip, 1.21), gt(pitch, 0.1), lt(gx, -0.60))
            use = pick(tuck, 1.0, old)
            release = both(gt(use, 0.5), lt(use, 1.5))
            if rule["when"] != "lead":
                release = both(release, lt(speed, -1.5), lt(hip, 1.18))
            raw_age = pick(release, 0.0, pick(back, sub(col(aux, 3), 1.0), -1.0))
            delay = guard["lead_delay"] if guard else 0
            age = sub(raw_age, 4.0 if rule["when"] == "lag" else float(delay))
        at_w = pick(release, wy, col(aux, 4))
        at_g = pick(release, gz, col(aux, 5))
        if rule is None:
            active = both(gt(age, -1.0), lt(age, 26.0))
            strength = mul(
                sat(div(sub(-0.18, gx), 0.52), 0.0, 1.0), sat(div(sub(26.0, age), 5.0), 0.0, 1.0)
            )
            strength = pick(
                active, mul(strength, sat(div(sub(0.62, b("Abs", gy)), 0.28), 0.0, 1.0)), 0.0
            )
            extra = cat(pick(release, 0.0, use), pick(active, add(age, 2.0), add(age, 1.0)), at_w, at_g)
            count = sat(add(col(aux, 10), pick(release, 1.0, 0.0)), 0.0, 3.0)
            gain = pick(lt(count, 1.5), gains[0], pick(lt(count, 2.5), gains[1], gains[2]))
            strength = mul(strength, gain)
            roll_state = cat(count, col(aux, 11, 2))
        else:

            def unit(x):
                return sat(x, 0.0, 1.0)

            # The threshold is evaluated at the trigger and latched. No ground
            # contact, external forces or simulated pose labels enter the graph.
            tick = col(aux, 10)
            allowed = pick(release, pick(lt(tick, float(rule["wait"])), 0.0, 1.0), col(aux, 11))
            active = both(gt(age, -1.0), lt(age, 14.0), gt(allowed, 0.5))
            if guard:
                attempt = col("next_memory", 4)
                active = both(active, gt(attempt, float(guard["min_attempt"]) - 0.5))
            fade = mul(unit(div(sub(14.0, age), 7.0)), unit(div(sub(-0.18, gx), 0.48)))
            fade = mul(fade, unit(div(sub(0.63, b("Abs", gy)), 0.27)))
            strength = pick(active, mul(fade, rule["bow"]), 0.0)
            extra = cat(
                pick(release, 2.0, use), pick(gt(raw_age, -1.0), add(raw_age, 2.0), 0.0), at_w, at_g
            )
            moving = both(gt(phase, 2.5), lt(phase, 4.5))
            sweep = mul(
                unit(div(add(gx, 0.78), 0.44)), unit(div(sub(b("Max", b("Abs", gy), gz), 0.30), 0.45))
            )
            if guard:
                moving = both(moving, gt(col("next_memory", 1), float(guard["turn_age"])))
                if guard["retry_turn"]:
                    moving = both(moving, gt(attempt, 0.5))
                if guard["stalled"]:
                    speed_back = sub(mul(wy, gz), mul(wz, gy))
                    sweep = mul(sweep, unit(div(sub(0.9, speed_back), 0.9)))
            sweep = pick(moving, mul(sweep, rule["roll"]), 0.0)
            sign = pick(lt(gy, 0.0), -1.0, 1.0)
            turn = mul(sweep, cat(0.62, -0.70, mul(sign, 0.94), mul(sign, -0.75)))
            roll_state = cat(b("Min", 500.0, add(tick, 1.0)), allowed, sweep)
        f = cat(
            1.0,
            sat(div(age, 11.0), 0.0, 1.0),
            b("Tanh", div(at_w, 1.45)),
            b("Tanh", mul(sub(at_g, 0.28), 6.0)),
            b("Tanh", div(wy, 3.0)),
        )
        side = cat(mul(gy, 4.0), div(wx, 2.0), div(wz, 2.0), mul(ty, 4.0), div(mul(gy, age), 4.0))
        amp = [0.54, 0.46, 0.19, 0.062]
        target = base
    elif task == "balance":
        # Same causal roll-drive compensation as head_drive(...,"roll").
        roll = col("obs", 54)
        last = col(aux, 11)
        rate = mul(col(aux, 12), div(sub(roll, col(aux, 10)), DT))
        request = sat(
            add(add(roll, mul(0.037, b("Tanh", div(roll, 0.015)))), mul(0.05, rate)), -0.078, 0.078
        )
        applied = add(last, sat(sub(request, last), -DT, DT))
        roll_state = cat(roll, applied, 1.0)
        q = add(cat(col("obs", 51, 3), applied), HOME[5:9])
        target = add(base, HOME)
        extra = col(aux, 2, 4)
        f = cat(
            div(gx, 0.14),
            div(wy, 2.0),
            div(tx, 0.10),
            mul(mul(wz, gy), 4.0),
            mul(mul(sub(col(q, 0), 0.25), gx), 18.0),
        )
        side = cat(div(gy, 0.14), div(wx, 2.0), div(ty, 0.10), div(wz, 1.8), div(sub(gy, ty), 0.11))

        def norm(x, y):
            return b("Sqrt", add(mul(x, x), mul(y, y)))

        x = sat(
            b("Max", div(sub(norm(gx, gy), 0.025), 0.16), div(sub(norm(wx, wy), 0.28), 2.2)), 0.0, 1.0
        )
        trim = np.array([0.048, 0.042, 0.028, 0.012])
        amp = add(trim, mul(x, np.array([0.36, 0.31, 0.12, 0.044]) - trim))
        strength = 1.0
    else:
        raise ValueError(task)

    # Learned activation with the same polarity, units, soft corridor and slew as HeadAssist.
    def project(x, a):
        return b("Tanh", b("MatMul", sat(x, -2.0, 2.0), a.T))

    motion = cat(project(f, w[:2]), project(side, w[2:]))
    if rule is not None:
        motion = add(mul(motion, [0.45, 0.5, 0.35, 0.35]), [-0.55, 0.50, 0.0, 0.0])
        u = add(mul(strength, motion), turn)
    else:
        u = mul(strength, motion)
    prev = col(aux, 6, 4)
    slew = DT * np.array(ASSIST_RATE)
    inc = add(prev, sat(sub(mul(amp, u), prev), -slew, slew))
    bias = sat(inc, b("Min", sub(ASSIST_LOW, q), 0.0), b("Max", sub(ASSIST_HIGH, q), 0.0))
    cat(tx, ty, extra, bias, roll_state, out=b.tensor("next_head_state", WIDTH))
    b("Identity", bias, out=b.tensor("added_rad", 4))
    raw = cat(col(target, 0, 5), add(q, bias), col(target, 9, 5), out=b.tensor("raw_rad", 14))
    r = r23c_limits()
    lo, hi = np.array([r[n] for n in AXES]).T
    b("Identity", sat(raw, lo, hi), out=b.tensor("goal_rad", 14))
    if before != [i.SerializeToString() for i in g.initializer[: len(before)]]:
        raise ValueError("base graph parameters changed")
    # Avoid the original controller API being mistaken for a compatible drop-in file.
    meta = {
        p.key: p.value
        for p in m.metadata_props
        if p.key in ("home_rad", "phase_names", "default_joint_pos", "observation_names", "observations")
    }
    meta.update(
        model_api=API,
        task=task,
        frequency_hz="50",
        joint_names=",".join(AXES),
        role="simulation only",
        parent_sha256=parent,
        residual_sha256=digest(w),
        residual_source=model_id(),
        timing_sha256=timing_id(gains),
        hips_sha256=rule_id(rule),
        head_state="reset to 13 zeros on episode start; feed next_head_state",
        target="goal_rad is the absolute target after clipping, raw_rad is for audit only",
    )
    if gate_sha:
        meta["rescue_sha256"] = gate_sha
    del m.metadata_props[:]
    onnx.helper.set_model_props(m, meta)
    g.name = f"R23C_{task}_active"
    onnx.checker.check_model(m, full_check=True)
    return m


def main():
    restrict()
    from common import save, sha

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iteration", type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for t in TASKS:
        src = a.fit / (f"{t}_{a.iteration:04}.json" if a.iteration is not None else f"{t}.json")
        w = read_weights(src, t)
        gains = load_gains(a.fit, t, w)
        rule = load_rule(a.fit, t, w)
        guard = load_gate(a.fit, t, rule)
        model = graph(t, w, gains, rule, guard)
        f = a.out / f"r23c_{t}_active.onnx"
        f.write_bytes(model.SerializeToString())
        manifest[t] = {
            "sha256": sha(f),
            "policy": digest(w),
            "gains": list(gains),
            "timing_sha": timing_id(gains),
            "hips": rule,
            "rescue": guard,
            "file": f.name,
            "base": V11_SHA if t == "rise" else BASE_SHA,
            "nodes": len(model.graph.node),
        }
        print(t, manifest[t], flush=True)
    save(a.out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
