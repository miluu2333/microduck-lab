"""Load an exported head-coordinated policy and audit it through the original simulator."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .active_export import API, EXTRA, WIDTH
from .active_policy import TASKS, digest, model_id
from .active_timing import UNIT, timing_id, validate
from .base import AXES, V11_SHA
from .hip_head import rule_id
from .protocol import BASE_SHA, HEAD
from .rescue_policy import gate_id


class Combined:
    """A single CPU session. Reset all causal memories at episode boundaries."""

    def __init__(self, folder, task, weights):
        import onnxruntime as ort

        if task not in TASKS:
            raise ValueError(task)
        self.task = task
        doc = json.loads((Path(folder) / "manifest.json").read_text("utf-8-sig"))[task]
        path = Path(folder) / f"r23c_{task}_active.onnx"
        parent = V11_SHA if task == "rise" else BASE_SHA
        policy = digest(weights)
        self.gains = validate(doc["gains"])
        self.rule = doc["hips"]
        self.guard = doc.get("rescue")
        if self.rule is not None and (task != "rise" or self.gains != UNIT):
            raise ValueError("wrong hip actuator configuration")
        if doc["timing_sha"] != timing_id(self.gains) or (task == "balance" and self.gains != UNIT):
            raise ValueError("invalid timing schedule")
        raw = path.read_bytes()
        self.sha = sha256(raw).hexdigest()
        if (doc["file"], doc["sha256"], doc["policy"], doc["base"]) != (
            path.name,
            self.sha,
            policy,
            parent,
        ):
            raise ValueError("bundle does not match the frozen policy")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        for kind in ("inter", "intra"):
            opts.add_session_config_entry(f"session.{kind}_op.allow_spinning", "0")
        self.net = ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])
        meta = self.net.get_modelmeta().custom_metadata_map
        if meta.get("rescue_sha256") != gate_id(self.guard, self.rule):
            raise ValueError("rescue settings do not match ONNX")
        expected = {
            "task": task,
            "model_api": API,
            "parent_sha256": parent,
            "residual_sha256": policy,
            "residual_source": model_id(),
            "timing_sha256": timing_id(self.gains),
            "hips_sha256": rule_id(self.rule),
            "frequency_hz": "50",
            "joint_names": ",".join(AXES),
        }
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError("invalid active actor metadata")
        self.n = 34 if task == "rise" else 61
        inputs = {"obs": self.n, EXTRA: WIDTH}
        outputs = {"raw_rad": 14, "goal_rad": 14, "next_head_state": WIDTH, "added_rad": 4}
        if task == "rise":
            inputs["memory"] = outputs["next_memory"] = 36
        for fields, sizes in ((self.net.get_inputs(), inputs), (self.net.get_outputs(), outputs)):
            if {f.name for f in fields} != set(sizes) or any(
                f.shape not in ([1, sizes[f.name]], ["batch", sizes[f.name]], [None, sizes[f.name]])
                or f.type != "tensor(float)"
                for f in fields
            ):
                raise ValueError(
                    f"unexpected input/output {[(f.name, f.shape, f.type) for f in fields]}"
                )
        self.names = [f.name for f in self.net.get_outputs()]
        self.reset()

    def reset(self):
        self.state = np.zeros((1, WIDTH), np.float32)
        self.memory = np.zeros((1, 36), np.float32)
        self.commands = []
        self.raw = self.goal = None

    def step(self, obs):
        x = np.asarray(obs, dtype=np.float32).reshape(1, self.n)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite observation")
        feed = {"obs": x, EXTRA: self.state}
        if self.task == "rise":
            feed["memory"] = self.memory
        values = self.net.run(None, feed)
        if not all(np.isfinite(v).all() for v in values):
            raise FloatingPointError("nonfinite actor output")
        out = dict(zip(self.names, values, strict=True))
        self.state = out["next_head_state"]
        if self.task == "rise":
            self.memory = out["next_memory"]
        self.commands.append(out["added_rad"][0].astype(float))
        self.raw = out["raw_rad"][0].astype(float)
        self.goal = out["goal_rad"][0].astype(float)
        return self.goal

    def __call__(self, _q, _gravity, _gyro):
        # native.trial restores the requested gaze between its leg and head hooks.
        # Reinstall the ONNX output without running the head controller twice.
        return self.raw[list(HEAD)]


def audit_roll(session, case, weights, model, observe=None):
    """Replay the exported ONNX for *all* joints with native.trial's clipping diagnostics."""
    from actor import RecurrentDuck
    from world import HOME

    t = case[0].task
    if t != model.task:
        raise ValueError("wrong task")
    teacher = session.teachers[t]

    class Rise(RecurrentDuck):
        def __init__(self):
            self.home = teacher.home

        def reset(self):
            model.reset()

        def act(self, features):
            model.step(features)
            return model.raw

    class Balance:
        home = teacher.home

        def predict(self, obs):
            model.step(obs)
            return (model.raw - HOME)[None]

    class Audit:
        def begin(self, *args):
            if observe is not None:
                observe.begin(*args)

        def frame(self, sim, k, foot, raw, goal, head, load):
            if (
                np.abs(raw - model.raw).max() > 1e-6
                or np.abs(goal - model.goal).max() > 1e-6
                or len(model.commands) != k + 1
            ):
                raise ValueError("simulator target differs from ONNX")
            if observe is not None:
                observe.frame(sim, k, foot, raw, goal, head, load)

        def finish(self, *args):
            if observe is not None:
                observe.finish(*args)

    model.reset()
    session.teachers[t] = Rise() if t == "rise" else Balance()
    try:
        return session.roll(case, weights, observe=Audit(), control=model)
    finally:
        session.teachers[t] = teacher
