"""Frozen V12 actor + leg correction and optional bounded head assistance. Only simulation can see the critic."""

from __future__ import annotations

import numpy as np
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab_microduck.tasks import mdp
from tensordict import TensorDict

from .base import AXES, OBSERVATIONS, Frozen, RiseReference
from .head_control import HeadAssist
from .objectives import (
    MotionEvents,
    feedback,
    head_terms,
    limit_terms,
    residual_penalty,
    weighted,
)
from .profile import defaults
from .protocol import (
    DT,
    HEAD,
    HEAD_RMSE_MAX,
    LEGS,
    GaitCalibrator,
    head_drive,
    stage_rise_drag,
)
from .scene import apply_wrench, r23c_limits

MAX_CORRECTION = 0.10  # rad, additive before the native BAM actuator
FIELDS = (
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
    "neck",
    "pitch",
    "pan",
    "roll",
    "com_x",
    "com_y",
    "com_z",
    "capture",
    "push_x",
    "push_y",
    "duty",
    "gap_foot",
    "support_speed",
    "net_x",
    "net_y",
    "torque_x",
    "torque_y",
    "limit_error",
    "clamp_rad",
)


class Teacher(Frozen):
    def __call__(self, obs):
        return torch.as_tensor(self.predict(obs.detach().cpu().numpy()), device=obs.device)


def compose(reference, residual, head, rise):
    """Apply only the ten leg channels, before any optional head compensation."""
    cmd = reference.clone()
    cmd[:, LEGS] += MAX_CORRECTION * residual[:, :10].tanh()
    if not rise:
        cmd[:, HEAD] = head
    return cmd


def measurements(env):
    robot = env.scene["robot"]
    r = robot.data
    bodies = r.indexing.body_ids
    mass = env.sim.model.body_mass[:, bodies, None]
    w = mass / mass.sum(dim=1, keepdim=True)
    com = (r.body_com_pos_w * w).sum(dim=1)
    vcom = (r.body_com_lin_vel_w * w).sum(dim=1)
    soles = env.scene["feet_ground_contact"].data.force[:, :, 2].abs()
    loaded = soles > 0.25
    body_touch = (
        torch.cat([env.scene[k + "_ground_contact"].data.force for k in ("servo", "head", "trunk")], 1)
        .norm(dim=-1)
        .amax(-1)
    )
    foot = env.sim.data.geom_xpos[:, env.surface.feet]
    force_share = soles / soles.sum(1, keepdim=True).clamp(min=0.01)
    mid = torch.where(loaded.any(1, keepdim=True), force_share, 0.5)
    support = (foot * mid[:, :, None]).sum(1)
    # Capture-point proxy, used for training feedback, not a stability proof.
    h = (com[:, 2] - support[:, 2]).clamp(0.04, 0.22)
    cp = com[:, :2] + vcom[:, :2] * torch.sqrt(h[:, None] / 9.81)
    capture = (cp - support[:, :2]).norm(dim=-1)
    tilt = torch.rad2deg(torch.acos((-r.projected_gravity_b[:, 2]).clamp(-1, 1)))
    xyz = r.root_link_pos_w - env.scene.env_origins
    a, b, c, d = r.root_link_quat_w.unbind(-1)
    yaw = torch.atan2(2 * (a * d + b * c), 1 - 2 * (c * c + d * d))
    return {
        "xyz": xyz,
        "tilt": tilt,
        "yaw": yaw,
        "vel": r.root_link_lin_vel_b,
        "ang": r.root_link_ang_vel_b,
        "soles": soles,
        "loaded": loaded,
        "touch": body_touch,
        "joints": mdp.joint_pos_rel_backlash(env, asset_cfg=env.servo_cfg),
        "foot": foot,
        "com": com - r.root_link_pos_w,
        "vcom": vcom,
        "capture": capture,
    }


class Driver:
    """Synchronous, no in-episode reset. Optional channels 10:14 assist the four head joints."""

    num_actions = 10

    def __init__(
        self,
        env,
        teacher,
        rise_teacher="base",
        head_mode="direct",
        gait_mode="direct",
        robot_kind="v12",
        *,
        active_head=False,
    ):
        self.env, self.teacher = env, teacher
        self.reward_profile = defaults()
        self.reference = RiseReference(env.num_envs) if rise_teacher == "v11r" else None
        self.head_mode = head_mode
        self.contract = {
            "robot": robot_kind,
            "rise_teacher": rise_teacher,
            "head_mode": head_mode,
            "gait_mode": gait_mode,
        }
        self.active_head = active_head
        if active_head:
            if robot_kind != "r23c":
                raise ValueError("active head needs R23C joint geometry")
            self.num_actions = 14
            self.contract["head_assist"] = "imu-reserve-v1"
        if robot_kind == "r23c":
            self.contract["assembly"] = env.assembly["hashes"]
        self.unwrapped = env
        self.num_envs, self.device = env.num_envs, env.device
        self.cfg = env.cfg
        term = env.action_manager.get_term("joint_pos")
        if tuple(term.target_names) != AXES or term.scale != 1.0:
            raise ValueError(f"unexpected V12 target names/scale {term.target_names} {term.scale}")
        names = tuple(env.observation_manager.active_terms["actor"])
        expected = OBSERVATIONS
        if names != expected or env.action_manager.total_action_dim != 14:
            raise ValueError(f"unexpected V12 observation ordering {names}")
        robot = env.scene["robot"]
        ids = mdp._servo_joint_ids(env, robot)
        if tuple(robot.joint_names[i] for i in ids) != AXES:
            raise RuntimeError("incorrect mapping of active joints")
        env.servo_cfg = SceneEntityCfg("robot", joint_ids=ids)
        ranges = r23c_limits()
        self.limits = torch.tensor([ranges[n] for n in AXES], device=self.device)
        self.effective_lo = self.limits[:, 0] - term.offset
        self.effective_hi = self.limits[:, 1] - term.offset
        self.all_home = term.offset[0].detach().cpu().numpy().copy()
        if not np.allclose(self.all_home, teacher.home, atol=0.001):
            raise ValueError("action offset differs from metadata")
        self.head_limits = self.limits[list(HEAD)]
        self.tracking_scale = self.limits.new_tensor(HEAD_RMSE_MAX)
        self.head_home = term.offset[0, list(HEAD)]
        self.home = self.head_home.detach().cpu().numpy()
        if not np.allclose(self.home, [0.3491, 0.3491, 0.0, 0.0], atol=0.001):
            raise ValueError(f"incorrect head reference {self.home}")

    def reset(self, p, moving=True):
        e = self.env
        if len(p.cols) != self.num_envs:
            raise ValueError("batch mismatch")
        e.case = self.p = p
        self.tick = 0
        self.mapper = (
            GaitCalibrator(self.num_envs)
            if self.contract["gait_mode"] == "calibrated" and p.task == "gait"
            else None
        )
        self.moving = moving and p.task != "rise"
        self.max_episode_length = p.steps
        self.trace = []
        self.tape = None
        self.assist = (
            HeadAssist(self.limits.new_tensor(self.home).expand(self.num_envs, 4), p.task)
            if self.active_head
            else None
        )
        self.events = MotionEvents(self.num_envs, self.device)
        e._imu_misalign_quat = None  # re-draw one fixed mount per robot per episode
        x, _ = e.reset(seed=p.seed)
        self.drag_scale = stage_rise_drag(p, e._v12_mud_state)
        self.twist = torch.as_tensor(p.twist, device=self.device, dtype=torch.float32)
        self.head = torch.as_tensor(p.head, device=self.device, dtype=torch.float32)
        if self.reference is not None:
            self.reference.reset()
        if not self.moving:
            self.head = torch.zeros_like(self.head)
            self.driven = self.head
        else:
            self.driven = torch.as_tensor(
                head_drive(p.head, self.head_mode), device=self.device, dtype=torch.float32
            )
        self.state = s = measurements(e)
        self.yaw0 = s["yaw"].clone()
        self.start_tilt = s["tilt"].cpu().numpy().copy()
        co, si = self.yaw0.cos(), self.yaw0.sin()
        f = torch.as_tensor(p.force, device=self.device, dtype=torch.float32)
        self.force = torch.stack(
            [co * f[:, :, 0] - si * f[:, :, 1], si * f[:, :, 0] + co * f[:, :, 1], f[:, :, 2]], -1
        )
        self.prev_du = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self.previous_foot = s["foot"].clone()
        self.broken = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.wrench_error = torch.zeros((), device=self.device)
        self.history_error = torch.zeros((), device=self.device)
        self._observation(x, s)
        return self.get_observations()

    def _observation(self, x, s):
        a = x["actor"].clone()
        if a.shape != (self.num_envs, 61):
            raise ValueError(f"bad observations {a.shape}")
        k = min(self.tick, self.p.steps - 1)
        # These are the only command slots used by the actor. Never send actual
        # terrain, wrench, damping, task id, CoM or true base speed to it.
        a[:, 48:51] = self.twist[k]
        a[:, 51:55] = self.head[k]
        a[:, 55:] = 0.0
        c = torch.cat(
            [
                a,
                s["vel"],
                s["com"],
                s["vcom"],
                s["soles"].clamp_max(30),
                s["capture"][:, None],
                s["xyz"],
            ],
            -1,
        )
        self.obs = TensorDict({"actor": a, "critic": c}, batch_size=[self.num_envs])

    def get_observations(self):
        return self.obs

    def step(self, residual):
        k, e, task = self.tick, self.env, self.p.task
        if k >= self.p.steps:
            raise RuntimeError("episode complete")
        if task == "rise" and self.reference is not None:
            base = torch.as_tensor(
                self.reference.predict(self.obs["actor"].cpu().numpy(), self.all_home),
                device=self.device,
            )
        elif self.mapper is not None:
            base = torch.as_tensor(
                self.teacher.predict(self.mapper.apply(self.obs["actor"].cpu().numpy())),
                device=self.device,
            )
        else:
            base = self.teacher(self.obs["actor"])
        # Project the nominal reference first. A residual can always move a
        # saturated knee back inward, even if the original request was far out.
        target = base.clone()
        if task != "rise":
            target[:, HEAD] = self.driven[k]
        bounded = target.clamp(self.effective_lo, self.effective_hi)
        raw = compose(bounded, residual, self.driven[k], task == "rise")
        if residual.shape != (self.num_envs, self.num_actions):
            raise ValueError("wrong residual action shape")
        du = residual.tanh()
        if self.assist is not None:
            if task == "gait" or (task == "balance" and not self.moving):
                # A fixed-head reference remains fixed. Do not charge ignored channels.
                du = du.clone()
                du[:, 10:] = 0
            else:
                raw[:, HEAD] = self.assist.apply(raw[:, HEAD], du[:, 10:], self.obs["actor"])
        u = raw.clamp(self.effective_lo, self.effective_hi)
        clamp_rad = ((raw - u).abs() + (target - bounded).abs()).amax(-1)
        f = self.force[k]
        net, torque = apply_wrench(e, f)
        written = e.scene["robot"].data.body_external_wrench[:, 0]
        self.wrench_error = torch.maximum(
            self.wrench_error, (written - torch.cat([net, torque], dim=-1)).abs().max()
        )
        x, cost, terminated, truncated, _ = e.step(u)
        self.history_error = torch.maximum(self.history_error, (x["actor"][:, 34:48] - u).abs().max())
        self.broken |= terminated | truncated
        s = self.state = measurements(e)
        foot_velocity = (s["foot"][:, :, :2] - self.previous_foot[:, :, :2]).norm(dim=-1) / DT
        self.previous_foot = s["foot"].clone()
        slip = (s["loaded"] * foot_velocity).amax(-1)
        weights = self.reward_profile["weights"][task]
        reward = feedback(task, s, self.twist[k], du, self.prev_du, cost, slip, weights)
        if self.p.split == "train":
            reward += self.events.step(task, k, s, self.twist[k], self.yaw0, f, weights)
        actual = s["joints"]
        if task == "rise" and weights["head_margin"]:
            reward += weighted(
                head_terms(task, s, angles=actual[:, HEAD] + self.head_home, limits=self.head_limits),
                weights,
            )
        if task == "balance" and weights["head_follow"]:
            error = actual[:, HEAD] - self.head[k]
            reward += weighted(head_terms(task, s, error=error, scale=self.tracking_scale), weights)
        violation = (
            torch.maximum(self.effective_lo - actual, actual - self.effective_hi).amax(-1).clamp_min(0.0)
        )
        reward += weighted(limit_terms(clamp_rad, violation), weights)
        if self.tape is not None:
            regcost = cost.clamp(-0.20, 0.0) - DT * residual_penalty(du, self.prev_du)
            self.tape.observe(self, s, target, bounded, raw, u, net, torque, reward, regcost)
        self.prev_du = du.clone()
        self.trace.append(
            torch.stack(
                [
                    s["tilt"],
                    s["xyz"][:, 2],
                    s["vel"].norm(dim=-1),
                    s["ang"].norm(dim=-1),
                    *s["xyz"][:, :2].unbind(-1),
                    *s["vel"][:, :2].unbind(-1),
                    s["ang"][:, 2],
                    s["yaw"],
                    *s["soles"].unbind(-1),
                    s["touch"],
                    *actual[:, HEAD].unbind(-1),
                    *s["com"].unbind(-1),
                    s["capture"],
                    f[:, 0],
                    f[:, 1],
                    du.abs().amax(-1),
                    s["foot"][:, :, 2].diff(dim=1)[:, 0].abs(),
                    slip,
                    net[:, 0],
                    net[:, 1],
                    torque[:, 0],
                    torque[:, 1],
                    violation,
                    clamp_rad,
                ],
                dim=-1,
            )
        )
        self.tick += 1
        self._observation(x, s)
        return self.obs, reward

    def checked_trace(self):
        data = torch.stack(self.trace).cpu().numpy()
        if data.shape[-1] != len(FIELDS) or not np.isfinite(data).all() or self.broken.any():
            raise FloatingPointError("invalid state or unplanned reset")
        if getattr(self.env, "allowed_tiles", None) is not None:
            from .scene import terrain

            xy = data[:, :, [FIELDS.index("dx"), FIELDS.index("dy")]] + self.p.offset
            if np.any(np.abs(xy) > np.asarray(terrain.SIZE) / 2 - 0.5):
                raise RuntimeError("trajectory left the compact interior, rerun on full terrain")
        if self.wrench_error.item() > 1.0e-5 or self.history_error.item() > 1.0e-5:
            raise RuntimeError(
                f"apply/history mismatch {self.wrench_error.item()} {self.history_error.item()}"
            )
        return dict(zip(FIELDS, data.transpose(2, 0, 1)))
