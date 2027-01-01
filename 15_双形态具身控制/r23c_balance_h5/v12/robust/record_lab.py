"""Opt-in R23C MJLab recorder. Store a completed block, never open a window in PPO."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .audit import fingerprint
from .base import ROOT, check_stop
from .pack_lab import bundle, contributions, packed
from .profile import KEYS
from .protocol import DT, HEAD
from .r23c import BODY_HEAD
from .scoring import score


def grid(surface, origin, path):
    """Measure the static collision surface in a separate CPU data object, never in the training state."""
    m = surface.model
    scratch = mj.MjData(m)
    scratch.qpos[:3] = [0.0, 0.0, -8.0]
    mj.mj_forward(m, scratch)
    hit = np.full(1, -1, dtype=np.int32)
    lower, upper = path.min(0) - 0.31, path.max(0) + 0.31
    n = 45
    axis = [np.linspace(lo, hi, n) for lo, hi in zip(lower, upper, strict=True)]
    heights = np.empty((n, n))
    ray = np.array([0.0, 0.0, -1.0])
    start = np.array([0.0, 0.0, 2.0])
    hits = 0
    for j, y in enumerate(axis[1]):
        if j % 10 == 0:
            check_stop()
        start[1] = y + origin[1]
        for i, x in enumerate(axis[0]):
            start[0] = x + origin[0]
            dist = mj.mj_ray(m, scratch, start, ray, None, 1, -1, hit)
            if dist >= 0 and m.geom_bodyid[hit[0]] == surface.terrain_body:
                heights[j, i] = 2 - dist - origin[2]
                hits += 1
            else:
                heights[j, i] = -4.0  # mark holes as empty, do not invent support
    if hits < 1:
        raise ValueError("no terrain intersections")
    return {"n": n, "lo": lower.tolist(), "hi": upper.tolist(), "height": packed(heights)}


class ReplayTape:
    """Store only explicitly requested trajectories, never used by the actor or evaluator."""

    def __init__(self, d, label, fields):
        if d.p.split not in ("train", "dev") or d.contract["robot"] != "r23c":
            raise ValueError("unsupported replay")
        self.label = label
        self.reset = fingerprint(fields)
        simulation = d.env.sim
        lookup = {
            simulation.mj_model.body(i).name.rsplit("/", 1)[-1]: i
            for i in range(simulation.mj_model.nbody)
        }
        catalog = Path(__file__).with_name("lab") / "assets/model.js"
        mesh = json.loads(catalog.read_text("ascii").split("=", 1)[1].rstrip(";\n\r"))
        self.source = mesh["sha"]
        if self.source != sha256((ROOT / "model" / "scene.xml").read_bytes()).hexdigest():
            raise ValueError("outdated R23C geometry")
        self.ids = [lookup[name] for name in mesh["bodies"]]
        self.origin = d.env.scene.env_origins.clone()
        self.bodies = [self.pose(d)]
        self.frames = []
        robot = d.env.scene["robot"]
        self.head_indices = [list(robot.body_names).index(n) for n in BODY_HEAD]
        self.head_global = [lookup[n] for n in BODY_HEAD]
        mass = simulation.model.body_mass[:, self.head_global]
        self.share = mass / mass.sum(dim=1, keepdim=True)

    def head_metrics(self, d):
        # Only the recorder sees this. Keep the original four physical bodies.
        data = d.env.scene["robot"].data
        center = (data.body_com_pos_w[:, self.head_indices] * self.share.unsqueeze(-1)).sum(dim=1)
        w, x, y, z = data.root_link_quat_w.unbind(-1)
        forward = torch.stack(
            [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], dim=-1
        )
        reach = ((center - data.root_link_pos_w) * forward).sum(-1)
        load = d.env.scene["head_ground_contact"].data.force.norm(dim=-1).sum(-1)
        return torch.stack([reach, load], dim=-1)

    def pose(self, d):
        data = d.env.sim.data
        pos = data.xpos[:, self.ids] - self.origin[:, None, :]
        return torch.cat((pos, data.xquat[:, self.ids]), dim=2).detach()

    def observe(self, d, state, target, bounded, raw, u, net, torque, reward, regcost):
        self.bodies.append(self.pose(d))
        feet = state["foot"] - self.origin[:, None, :]
        self.frames.append(
            torch.cat(
                (
                    state["xyz"] + state["com"],
                    feet.flatten(1),
                    target - bounded,
                    raw - u,
                    state["joints"],
                    u,
                    net,
                    torque,
                    reward[:, None],
                    regcost[:, None],
                    self.head_metrics(d),
                ),
                dim=1,
            ).detach()
        )

    @torch.no_grad()
    def write(self, d, out, meta, base_tag):
        if len(self.frames) != d.p.steps:
            raise ValueError("incomplete episode")
        tr = d.checked_trace()
        poses = torch.stack(self.bodies).cpu().numpy()
        origins = self.origin.cpu().numpy()
        values = torch.stack(self.frames).cpu().numpy()
        yaw = d.yaw0.cpu().numpy()
        head = d.head.cpu().numpy()
        assert values.shape == (d.p.steps, d.num_envs, 75)
        assert poses.shape == (d.p.steps + 1, d.num_envs, 15, 7)
        np.testing.assert_allclose(np.linalg.norm(poses[:, :, :, 3:], axis=-1), 1, atol=1e-4)
        clips = []
        data = []
        for i in range(d.num_envs):
            row = {**meta[i], **score(d.p, tr, i, d.moving, d.start_tilt[i], d.home)}
            x = values[:, i]
            f = {k: v[:, i] for k, v in tr.items()}
            joint = x[:, 37:51]
            # Two saturation stages are separate. Show both instead of adding
            # opposite-signed clipping deltas as a fictitious angle request.
            first, second = x[:, 9:23], x[:, 23:37]
            amount = abs(first) + abs(second)
            np.testing.assert_allclose(amount.max(1), f["clamp_rad"], atol=1e-6)
            f.update(
                bodies=poses[:, i],
                feet=x[:, 3:9].reshape(-1, 2, 3),
                com=x[:, :3],
                twist=d.p.twist[:, i],
                head_command=head[:, i],
                head_com=x[:, 73],
                head_load=x[:, 74],
                head_err=np.linalg.norm(joint[:, list(HEAD)] - head[:, i], axis=1),
                yaw0=yaw[i],
                raw_clip=amount,
                goal=x[:, 51:65],
                joint=joint,
                wrench=x[:, 65:71],
                normal=np.array([0, 0, 1.0]),
                key=self.label,
                source="MJLab",
                source_sha=self.reset,
                result=json.dumps(row, allow_nan=False),
            )
            f["home"] = d.home
            clips.append(f)
        parts = contributions(d.p.task, clips)
        keys = KEYS[d.p.task]
        weights = d.reward_profile["weights"][d.p.task]
        if d.p.split == "train":
            score_now = parts @ np.array([weights[k] for k in keys])
            np.testing.assert_allclose(
                score_now.T + values[:, :, 72], values[:, :, 71], atol=5e-6, rtol=1e-5
            )
        folder = out / "replays"
        folder.mkdir(exist_ok=True)
        for i, f in enumerate(clips):
            check_stop()
            frame = bundle(f, parts[i])
            x = values[:, i]
            grid_data = grid(d.env.surface, origins[i], poses[:, i, 0, :2])
            frame.update(
                grid=grid_data,
                refClip=packed(x[:, 9:23]),
                resClip=packed(x[:, 23:37]),
                measuredReward=packed(x[:, 71]) if d.p.split == "train" else None,
                fixedReward=packed(x[:, 72]) if d.p.split == "train" else None,
            )
            track = {
                "schema": "microduck.r23c.rollout.v1",
                "task": d.p.task,
                "phase": d.p.split,
                "dt": DT,
                "terms": keys,
                "modelSha": self.source,
                "level": d.p.level,
                "block": d.p.block,
                "seed": int(d.p.seed),
                "index": i,
                "label": self.label,
                "teacher": base_tag,
                "mode": d.contract["head_mode"],
                "moving": bool(d.moving),
                "gait": d.contract["gait_mode"],
                "activeHead": d.active_head,
                "wideHead": d.wide_head and d.p.task == "balance" and d.moving,
                "home": d.home.tolist(),
                "weights": weights,
                "clip": frame,
            }
            suffix = "pass" if frame["result"]["passed"] else "fail"
            path = folder / f"{d.p.block:05d}_{self.label}_{i:02d}_{suffix}.json"
            part = path.with_suffix(".part")
            part.write_text(json.dumps(track, allow_nan=False, separators=(",", ":")), encoding="utf-8")
            part.replace(path)
            data.append(path.name)
        print("REPLAYS", data, flush=True)
        return data
