"""Sequence imitation for the rise task. Default is a CPU-only, no-update integrity check.

The same 61 physical inputs are used at each tick. Targets are bounded joint
offsets; phase is an auxiliary label, never an input. No deployment or auto-fit.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from common import Pace, save

from .base import AXES, ROOT, V11_SHA, check_stop
from .protocol import POSES
from .verify import DIR, clips, digest, read


def files():
    return [DIR / "mimic14b" / "manifest.json", DIR / "mimic14" / "manifest.json"]


def signature():
    return {
        "schema": 1,
        "task": "rise",
        "teacher": V11_SHA,
        "joints": AXES,
        "manifests": [digest(f) for f in files()],
        "robot": digest(ROOT / "model/robot.xml"),
    }


def batch(path):
    data = read(path)
    items = []
    for r in data["trials"]:
        if r["accepted"]:
            with np.load(path.parent / r["file"], allow_pickle=False) as v:
                items.append((v["obs"], v["target_delta_rad"], v["phase_id"], r["pose"]))
    if not items:
        raise ValueError("no accepted sequences")
    dims = [(61,), (14,), ()]
    n = max(len(v[0]) for v in items)
    padded = [
        torch.zeros((len(items), n, *d), dtype=torch.long if not d else torch.float32) for d in dims
    ]
    keep = torch.zeros((len(items), n), dtype=torch.bool)
    for i, item in enumerate(items):
        k = len(item[0])
        keep[i, :k] = True
        for channel, source in zip(padded, item[:3], strict=True):
            channel[i, :k] = torch.from_numpy(source)
    return (*padded, keep)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        from .base import r23c_limits

        meta = read(files()[0])
        ranges = r23c_limits()
        home = torch.tensor(meta["home_rad"], dtype=torch.float32)
        self.register_buffer("home", home)
        lim = torch.tensor([ranges[j] for j in AXES], dtype=torch.float32) - home[:, None]
        self.register_buffer("lo", lim[:, 0])
        self.register_buffer("hi", lim[:, 1])
        # Zero weights on the action readout produce the home pose, not mid-range.
        self.register_buffer("bias", torch.atanh(-(self.hi + self.lo) / (self.hi - self.lo)))
        self.register_buffer("mu", torch.zeros(61))
        self.register_buffer("std", torch.ones(61))
        self.core = nn.GRU(61, 64, batch_first=True)
        self.target = nn.Linear(64, 14)
        self.phase = nn.Linear(64, len(meta["phase_names"]))
        nn.init.zeros_(self.target.weight)
        nn.init.zeros_(self.target.bias)

    def forward(self, x, h=None):
        y, h = self.core(((x - self.mu) / self.std).clamp(-6, 6), h)
        u = torch.tanh(self.target(y) + self.bias)
        return self.lo + (self.hi - self.lo) * (0.5 + 0.5 * u), self.phase(y), h


def loss(model, data):
    x, y, phase, keep = data
    u, logits, _ = model(x)
    if not torch.isfinite(u).all() or not torch.isfinite(logits).all():
        raise FloatingPointError("invalid student")

    # One vote per sequence. A slow recovery may have many more frames.
    def mean(a, mask):
        return ((a * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()

    action = mean(torch.nn.functional.smooth_l1_loss(u, y, reduction="none", beta=0.07).mean(2), keep)
    diff = (u[:, 1:] - u[:, :-1]) - (y[:, 1:] - y[:, :-1])
    transition = mean(diff.abs().mean(2), keep[:, 1:])
    stage = mean(
        torch.nn.functional.cross_entropy(logits.transpose(1, 2), phase, reduction="none"), keep
    )
    return action + 0.15 * transition + 0.015 * stage


class Feedback:
    """Single-environment closed-loop inference. A new simulation always clears history."""

    def __init__(self, path):
        obj = torch.load(path, weights_only=True, map_location="cpu")
        if obj["signature"] != signature():
            raise ValueError("other student contract")
        self.net = Student().eval()
        self.net.load_state_dict(obj["weights"], strict=True)
        self.home = self.net.home.numpy().copy()
        self.digest = digest(path)
        self.reset()

    def reset(self):
        self.h = None

    @torch.no_grad()
    def predict(self, x):
        if x.shape != (1, 61) or not np.isfinite(x).all():
            raise ValueError("one current observation required")
        goal, _, self.h = self.net(torch.as_tensor(x, dtype=torch.float32)[:, None], self.h)
        if not torch.isfinite(goal).all():
            raise FloatingPointError("invalid target")
        return goal[:, 0].numpy()


def write_weights(path, model, epoch):
    tmp = path.with_suffix(".part")
    torch.save({"signature": signature(), "epoch": epoch, "weights": model.state_dict()}, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def check(model, data):
    x, y, phase, keep = data
    prediction, _, _ = model(x)
    assert (prediction >= model.lo - 1.0e-6).all() and (prediction <= model.hi + 1.0e-6).all()
    # Changing a padded tail cannot alter the masked objective.
    alternate = [a.clone() for a in (x, y, phase, keep)]
    alternate[0][~keep] = 6.0
    alternate[1][~keep] = -3.0
    torch.testing.assert_close(loss(model, alternate), loss(model, data))
    with TemporaryDirectory() as temp:
        f = Path(temp) / "dry.pt"
        # Nonzero temporary weights make this a meaningful recurrence check.
        test = Student().eval()
        test.load_state_dict(model.state_dict())
        test.target.weight.copy_(
            torch.linspace(-0.1, 0.1, test.target.weight.numel()).reshape_as(test.target.weight)
        )
        write_weights(f, test, 0)
        net = Feedback(f)
        z = x[0, :40]
        v = test(z[None])[0][0].numpy()
        for _ in range(2):
            net.reset()
            u = np.concatenate([net.predict(row.numpy()[None]) for row in z])
            np.testing.assert_allclose(u, v, atol=1.0e-6)
    assert prediction.abs().max() < 1.0e-5
    print("PASS padded loss, causal GRU, reset, bounds and checkpoint; zero updates")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", nargs="?", choices=("check", "fit"), default="check")
    p.add_argument("--out", type=Path)
    p.add_argument("--epochs", type=int, default=50)
    a = p.parse_args()
    if (a.mode == "fit") != (a.out is not None) or a.epochs < 1:
        p.error("only fit requires --out and a positive epoch count")
    check_stop()
    torch.set_num_threads(1)
    torch.manual_seed(9245)
    paths = files()
    counts = clips(paths, False)
    meta, other = map(read, paths)
    if (
        set(counts) != set(POSES)
        or meta["seed"] == other["seed"]
        or meta["phase_names"] != other["phase_names"]
    ):
        raise ValueError("demo split mismatch")
    batches = [batch(f) for f in paths]
    fit, validation = batches
    model = Student().cpu()
    x = fit[0][fit[3]]
    model.mu.copy_(x.mean(0))
    model.std.copy_(x.std(0).clamp_min(0.05))
    print("whole clips for fit / internal validation", len(fit[0]), len(validation[0]))
    check(model, validation)
    if a.mode == "check":
        return
    a.out.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    rate = Pace(0.25)
    best = float("inf")
    report = {
        "status": "incomplete",
        "task": "rise",
        "signature": signature(),
        "train_seed": meta["seed"],
        "internal_validation_seed": other["seed"],
        "epochs": [],
    }
    for epoch in range(1, a.epochs + 1):
        check_stop()
        rate.check()
        optimizer.zero_grad(set_to_none=True)
        train = loss(model, fit)
        train.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            val = float(loss(model, validation))
        if not np.isfinite(val):
            raise FloatingPointError("invalid internal loss")
        if val < best:
            best = val
            write_weights(a.out / "student.pt", model, epoch)
            report["best_epoch"] = epoch
        report["epochs"].append({"fit": float(train.detach()), "internal_validation": val})
        save(a.out / "imitation.json", report)
    report["status"] = "complete"
    save(a.out / "imitation.json", report)
    print("FIT COMPLETE; imitation loss is not a recovery rate")


if __name__ == "__main__":
    main()
