"""MaixCAM Duck roller-skate course environment.

Built by deep-copying the reference Swizzle roller config
(`make_microduck_velocity_swizzle_env_cfg`) so the robot, the 61 -> 14 layout,
the domain randomisation, the contact sensors and the actuator plumbing stay the
reference implementation, then changing exactly what the course needs:

  * robot   : rollers XML + the back-mounted MaixCAM inertia from assembly_model,
              driven by the 1910_m6 Feetech BAM actuator (kp_fw 5, 5.4 V floor,
              2-6 physics-step delay). No world/ground duplication.
  * commands: one deterministic per-episode plan from course.json instead of the
              Swizzle velocity command; obs[48:51] = [drive, 0, heading error].
  * rewards : the reference recipe is replaced by rewards.reward(Batch, dt) at
              weight 1.0; only hard limits and collision terms are kept.

Nothing here is validated by a real run yet - see STATUS.md.
"""
from __future__ import annotations

import math
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import mujoco
import torch
from mjlab.managers import (
    MetricsTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.tasks.registry import register_mjlab_task

from mjlab_microduck.actuator.feetech_bam import FeetechBamActuatorCfg
from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_ALLCOLLISIONS_ROLLERS_XML,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg
from mjlab_microduck.tasks.microduck_velocity_swizzle_env_cfg import (
    make_microduck_velocity_swizzle_env_cfg,
)

import assembly_model
import rewards as roller_rewards
import rewards_inner
import roller_control
import roller_course as rc
import vision_bridge

TASK = "Mjlab-MicroDuck-RollerCourse"
TASK_PLAY = TASK + "-Play"

# Physics / control (§1 of the handoff).
PHYSICS_DT = 0.005
DECIMATION = 4
ACTION_SCALE = 0.8
EPISODE_S = 12.0
FALL_Z = 0.075          # trunk height below this = fallen
FALL_UP = 0.5           # trunk-up . world-up below this = fallen
WHEEL_JOINTS = r"^passive_.*wheel"
DRIVEN_JOINTS = r"^(?!passive_).*"

# Rewards kept from the reference recipe: hard limits and collision only. Every
# other reference term scores something rewards.py already scores (upright,
# speed, heading, wheels, posture) or would pay for standing still.
KEEP_REWARDS = ("action_rate_l2", "joint_torques_l2", "action_over_limit", "self_collisions")
DROP_CURRICULA = ("heading_hold_weight", "heading_tracking_weight",
                  "head_pose_tracking_weight", "head_pose_range", "body_pose_range",
                  "wheel_friction", "terrain_levels", "command_vel")

# Architecture switch (D7): legacy heading_error is the default and is unchanged;
# only ROLLER_ARCH=cascade opts into the outer-loop controller + inner reward.
ARCH_MODES = ("heading_error", "cascade")
CASCADE_METRICS = (
    "target_yaw", "e_yaw", "yaw_ref_rate", "wz_cmd", "wz_unsat", "ff",
    "pid_integral", "pid_saturated", "pid_frozen", "pid_reset",
    "yaw_rate", "yaw_rate_err", "nan_state",
)


def roller_arch() -> str:
    """Resolve ROLLER_ARCH; default is the old heading_error architecture."""
    raw = os.environ.get("ROLLER_ARCH", "heading_error").strip().lower()
    if raw in ("", "heading_error"):
        return "heading_error"
    if raw == "cascade":
        return "cascade"
    raise ValueError(
        f"unknown ROLLER_ARCH={raw!r}; expected 'heading_error' (default) or 'cascade'"
    )


def roller_spec() -> mujoco.MjSpec:
    """Rollers robot + back-mounted MaixCAM mass/inerita (assembly_model build)."""
    original = assembly_model.MICRODUCK_WALK_XML
    assembly_model.MICRODUCK_WALK_XML = MICRODUCK_ALLCOLLISIONS_ROLLERS_XML
    try:
        spec = assembly_model.build_robot_spec()
    finally:
        assembly_model.MICRODUCK_WALK_XML = original
    meshdir = Path(spec.meshdir)
    if not meshdir.is_absolute():
        spec.meshdir = str(MICRODUCK_ALLCOLLISIONS_ROLLERS_XML.parent / meshdir)
    spec.modelname = "microduck_roller_rear"
    return spec


def fallen_mask(env, z_min: float = FALL_Z, up_min: float = FALL_UP) -> torch.Tensor:
    """Real failure only: on the ground or tipped over. Never a timeout."""
    asset = env.scene["robot"]
    origins = getattr(env.scene, "terrain", None)
    origins = origins.env_origins if origins is not None else env.scene.env_origins
    z = asset.data.root_link_pos_w[:, 2] - origins[:, 2]
    up = -asset.data.projected_gravity_b[:, 2]
    return (z < z_min) | (up < up_min) | ~torch.isfinite(z)


def roller_fall(env) -> torch.Tensor:
    return fallen_mask(env)


# ---------------------------------------------------------------- command term


@dataclass(kw_only=True)
class RollerCourseCommandCfg(microduck_mdp.VelocityCommandCommandOnlyCfg):
    stage: str = "angle"
    vision: bool = False
    arch: str = "heading_error"

    def build(self, env) -> "RollerCourseCommand":
        return RollerCourseCommand(self, env)


class RollerCourseCommand(microduck_mdp.VelocityCommandCommandOnly):
    """Publishes one course plan per episode and the 3-D twist command.

    obs[48:51] = [drive, 0, clip(wrap(target_yaw - yaw), +-0.5)]. Left positive,
    radians, never a yaw rate. The truth error is kept for the reward and the
    evaluator; with `vision` on, the *observed* slot is replaced by the camera
    estimate, and three consecutive lost frames drop the push.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = self.num_envs
        self.env = env
        self.stage = cfg.stage
        self.vision = bool(cfg.vision)
        self.dt = float(env.step_dt)
        self.plan = rc.make_plan(n, self.stage, self.device)
        self.forced: rc.Plan | None = None
        self.forced_only_truth = False
        self.tick = torch.zeros(n, dtype=torch.long, device=self.device)
        self.spawn_yaw = torch.zeros(n, device=self.device)
        self.prev_error = torch.zeros(n, device=self.device)
        self.prev_action = torch.zeros(n, 14, device=self.device)
        self.v0 = torch.zeros(n, device=self.device)
        self.decel = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.path = torch.zeros(n, device=self.device)
        self.budget = torch.zeros(n, device=self.device)
        self.prev_xy = torch.zeros(n, 2, device=self.device)
        self.episodes = 0
        self.cache: dict[str, torch.Tensor] = {}
        self.lost = torch.zeros(n, dtype=torch.long, device=self.device)
        self.prev_lost = torch.zeros(n, dtype=torch.long, device=self.device)
        self.obs_error = torch.zeros(n, device=self.device)
        self.arch = getattr(cfg, "arch", "heading_error")
        if self.arch not in ARCH_MODES:
            raise ValueError(f"unknown arch {self.arch!r}; expected one of {ARCH_MODES}")
        self.cascade = self.arch == "cascade"
        if self.cascade and self.vision:
            raise ValueError(
                "ROLLER_ARCH=cascade with vision=True is not supported this round "
                "(D5: vision outer loop deferred; use vision=False)"
            )
        # Cascade-only state; the legacy heading_error path never touches these.
        self.pid_params = roller_control.YawPidParams() if self.cascade else None
        self.pid_state = (
            roller_control.YawPidState.zeros(n, device=self.device)
            if self.cascade else None
        )
        self.nan_state = torch.zeros(n, dtype=torch.bool, device=self.device)

    # -- helpers ------------------------------------------------------------
    @property
    def action_dim(self) -> int:
        manager = self.env.action_manager
        dim = getattr(manager, "total_action_dim", None)
        if dim is None:
            dim = manager.action.shape[1]
        return int(dim)

    def _yaw(self) -> torch.Tensor:
        quat = self.robot.data.root_link_quat_w
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def _xy(self) -> torch.Tensor:
        origins = getattr(self.env.scene, "terrain", None)
        origins = origins.env_origins if origins is not None else self.env.scene.env_origins
        return self.robot.data.root_link_pos_w[:, :2] - origins[:, :2]

    def force_plan(self, plan: rc.Plan) -> None:
        """Used by the evaluator: one exact cell, no resampling."""
        assert plan.n == self.num_envs
        self.forced = plan
        self.plan = plan
        self.time_left.fill_(1e9)

    def reset_history(self, env_ids) -> None:
        self.tick[env_ids] = 0
        self.prev_error[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0
        self.v0[env_ids] = 0.0
        self.decel[env_ids] = False
        self.path[env_ids] = 0.0
        self.budget[env_ids] = 0.0
        self.lost[env_ids] = 0
        self.prev_lost[env_ids] = 0
        self.obs_error[env_ids] = 0.0
        self.prev_xy[env_ids] = self._xy()[env_ids]
        pid_state = getattr(self, "pid_state", None)
        if pid_state is not None:
            pid_state.integral[env_ids] = 0.0
        nan_state = getattr(self, "nan_state", None)
        if nan_state is not None:
            nan_state[env_ids] = False

    # -- command lifecycle ---------------------------------------------------
    def _resample_command(self, env_ids) -> None:
        super()._resample_command(env_ids)
        n = len(env_ids)
        if self.forced is None:
            self.episodes += 1
            sub = rc.make_plan(n, self.stage, self.device, episode=self.episodes)
            self.plan.copy_from(sub, env_ids)
        self.vel_command_b[env_ids] = 0.0
        self.reset_history(env_ids)

    def _update_command(self) -> None:
        # Commands are built from the state at the step boundary (as in the
        # reference implementation), so the reward's speed/rate terms are read a
        # control step later than the error they are paired with. That 20 ms
        # mismatch is inherent to the manager order, not a course bug.
        t = self.tick.to(torch.float32) * self.dt
        xy = self._xy()
        yaw = self._yaw()
        fresh = self.tick.eq(0)
        self.spawn_yaw = torch.where(fresh,yaw,self.spawn_yaw)
        # Re-anchor on the real spawn pose: the reset event may run after the
        # command term's own reset, and a first-step jump must not look like travel.
        self.prev_xy = torch.where(fresh.unsqueeze(-1), xy, self.prev_xy)
        planar = torch.sqrt(self.robot.data.root_link_lin_vel_b[:, 0].square()
                            + self.robot.data.root_link_lin_vel_b[:, 1].square())

        # Freeze the deceleration start: distance budget from real v0, not from
        # the current speed, and never re-derived once the slide has begun.
        on = rc.braking(self.plan, t) & ~self.decel
        self.v0 = torch.where(on,planar,self.v0)
        self.budget = torch.where(on,rc.coast_budget(self.v0),self.budget)
        self.decel |= on
        self.path = torch.where(on,0.,self.path)
        self.prev_xy = torch.where(on[:,None],xy,self.prev_xy)
        moved = torch.linalg.norm(xy - self.prev_xy, dim=-1)
        self.path = torch.where(self.decel, self.path + moved, self.path)
        self.prev_xy = xy

        state = rc.State(t=t, v0=self.v0, x=xy[:, 0], y=xy[:, 1], yaw=torch.where(self.plan.index("track"),yaw,rc.wrap(yaw-self.spawn_yaw)),
                         reacquired=(self.lost.eq(0) & (self.prev_lost >= vision_bridge.LOST_LIMIT)))
        out = rc.evaluate(self.plan, state, self.dt)

        if self.cascade:
            # Opt-in cascade (D1/D3/D4): outer yaw PID from the course error; the
            # inner policy sees [drive, 0, wz_cmd(+-0.6)] instead of heading error.
            if self.vision and not self.forced_only_truth:
                raise RuntimeError(
                    "ROLLER_ARCH=cascade does not support vision=True "
                    "(D5: vision outer loop deferred)"
                )
            push = out["drive"]
            yaw_rate_w = self.robot.data.root_link_ang_vel_w[:, 2]
            fallen = fallen_mask(self.env)
            pid, wz_obs = cascade_pid_step(
                out, yaw_rate_w, fallen, fresh, self.pid_state, self.pid_params
            )
            self.pid_state = pid.state
            self.obs_error = wz_obs  # cascade: obs[50] is a yaw-rate command
            out.update(dict(
                target_yaw=out["target"],
                e_yaw=out["error"],
                obs50=wz_obs,
                wz_cmd=wz_obs,
                wz_cmd_raw=pid.wz_cmd,
                yaw_rate_cmd=wz_obs,
                wz_unsat=pid.wz_unsat,
                ff=pid.ff,
                yaw_rate=yaw_rate_w,
                yaw_rate_err=(yaw_rate_w - wz_obs).abs(),
                pid_integral=pid.integral,
                pid_saturated=pid.saturated,
                pid_frozen=pid.frozen,
                pid_reset=pid.reset,
                pid_e=pid.e,
                pid_e_clipped=pid.e_clipped,
                pid_nonfinite=pid.nonfinite,
            ))
            self.vel_command_b[:, 0] = push
            self.vel_command_b[:, 1] = 0.0
            self.vel_command_b[:, 2] = wz_obs
        else:
            # Legacy heading_error path: unchanged (obs[50] = clip(error, +-0.5)).
            obs_error = out["error"]
            push = out["drive"]
            if self.vision and not self.forced_only_truth:
                est, lost = vision_bridge.estimate(self, out["error"])
                self.prev_lost = self.lost
                self.lost = lost
                dead = self.lost >= vision_bridge.LOST_LIMIT
                obs_error = torch.where(dead, torch.zeros_like(obs_error), est)
                push = torch.where(dead, torch.zeros_like(push), push)
            else:
                self.prev_lost = self.lost
                self.lost = torch.zeros_like(self.lost)

            self.obs_error = obs_error
            self.vel_command_b[:, 0] = push
            self.vel_command_b[:, 1] = 0.0
            self.vel_command_b[:, 2] = rc.wrap(obs_error).clamp(-0.5, 0.5)
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        self.vel_command_w[:, 0] = cos * push
        self.vel_command_w[:, 1] = sin * push
        self.vel_command_w[:, 2] = self.vel_command_b[:, 2]

        self.cache = out
        self.tick += 1

    # -- reward bridge -------------------------------------------------------
    def batch(self, env) -> roller_rewards.Batch:
        """Snapshot this step's roller state; the reward and the tests use it."""
        asset = env.scene["robot"]
        action = env.action_manager.action
        return roller_rewards.Batch(
            up=-asset.data.projected_gravity_b[:, 2],
            vx=asset.data.root_link_lin_vel_b[:, 0],
            vy=asset.data.root_link_lin_vel_b[:, 1],
            speed_ref=self.cache["speed_ref"],
            error=self.cache["error"],
            prev_error=self.prev_error,
            yaw_rate=asset.data.root_link_ang_vel_w[:, 2],
            yaw_ref_rate=self.cache["yaw_ref_rate"],
            action_delta=action - self.prev_action,
            offset=self.cache["offset"],
            coast_path=self.path,
            coast_budget=self.budget,
            brake=self.cache["brake"],
            track=self.cache["track"],
            discontinuity=self.cache["discontinuity"],
            fallen=fallen_mask(env),
        )

    def inner_batch(self, env) -> rewards_inner.Batch:
        """Cascade reward input; finite-safe fallback (non-finite -> fall charge)."""
        b, nan_state = build_inner_batch(
            env, self.cache, self.prev_action, prev_error=self.prev_error
        )
        self.nan_state = nan_state
        return b

    def reward(self, env) -> torch.Tensor:
        if self.cascade:
            b = self.inner_batch(env)
            self.last_terms = rewards_inner.terms(b, env.step_dt) if getattr(self, "capture_terms", False) else None
            out = rewards_inner.reward(b, env.step_dt)
            self.prev_error = self.cache["error"].detach().clone()   # one update per step
            self.prev_action = env.action_manager.action.detach().clone()
            return out
        b = self.batch(env)
        self.last_terms = roller_rewards.terms(b, env.step_dt) if getattr(self, "capture_terms", False) else None
        out = roller_rewards.reward(b, env.step_dt)
        self.prev_error = b.error.detach().clone()   # one update per step
        self.prev_action = env.action_manager.action.detach().clone()
        return out


def cascade_pid_step(out: dict, yaw_rate: torch.Tensor, fallen: torch.Tensor,
                     fresh: torch.Tensor, state, params=None):
    """Pure cascade outer-loop step used by ``_update_command``.

    reset = episode/local reset (fresh) | course discontinuity | fallen;
    yaw_rate is world z (root_link_ang_vel_w[:,2]); the PID output is clipped
    to +-wmax=0.6 and then to the board/3A obs limit via to_obs_wz's default.
    """
    reset = fresh | out["discontinuity"] | fallen
    step = roller_control.yaw_pid_step(
        out["error"], yaw_rate, out["yaw_ref_rate"], state,
        reset=reset, params=params,
    )
    return step, roller_control.to_obs_wz(step.wz_cmd)


def _inner_state_tensors(env, cache, prev_action) -> dict[str, torch.Tensor]:
    """Physical inner-loop inputs from the env + cascade cache (world-z yaw_rate)."""
    asset = env.scene["robot"]
    action = env.action_manager.action
    return dict(
        up=-asset.data.projected_gravity_b[:, 2],
        vx=asset.data.root_link_lin_vel_b[:, 0],
        vy=asset.data.root_link_lin_vel_b[:, 1],
        yaw_rate=asset.data.root_link_ang_vel_w[:, 2],
        yaw_rate_cmd=cache["wz_cmd"],
        speed_ref=cache["speed_ref"],
        action_delta=action - prev_action,
    )


def inner_nan_state(env, cache, prev_action) -> torch.Tensor:
    """Per-env mask: any non-finite physical inner-loop input (QA P0 NaN guard)."""
    tensors = _inner_state_tensors(env, cache, prev_action)
    finite = torch.isfinite(tensors["up"])
    for value in tensors.values():
        if value.ndim > 1:
            finite = finite & torch.isfinite(value).all(dim=-1)
        else:
            finite = finite & torch.isfinite(value)
    return ~finite


def build_inner_batch(env, cache, prev_action, *, prev_error=None):
    """Build ``rewards_inner.Batch`` from the cascade cache/robot snapshot.

    QA P0: ``rewards_inner`` propagates non-finite physical fields (it only
    isolates optional log fields).  The env-side guard therefore:
      * computes ``nan_state = ~finite(up, vx, vy, yaw_rate, yaw_rate_cmd,
        speed_ref, action_delta)``;
      * zeroes those non-finite physical inputs before calling the reward;
      * sets that env's inner ``fallen`` True (actual fall | nan_state), so the
        reward is a finite ``-20/dt`` fall charge with all shaping zeroed, and
        ``cascade_nan_state`` records the fault.
    It does not modify ``rewards_inner.py`` or the old ``rewards.py``/mode.
    """
    tensors = _inner_state_tensors(env, cache, prev_action)
    nan_state = inner_nan_state(env, cache, prev_action)
    safe = {}
    for name, value in tensors.items():
        if value.ndim > 1:
            safe[name] = torch.where(
                nan_state.unsqueeze(-1), torch.zeros_like(value), value
            )
        else:
            safe[name] = torch.where(nan_state, torch.zeros_like(value), value)
    fallen = fallen_mask(env) | nan_state
    batch = rewards_inner.Batch(
        up=safe["up"],
        vx=safe["vx"],
        vy=safe["vy"],
        speed_ref=safe["speed_ref"],
        yaw_rate=safe["yaw_rate"],
        yaw_rate_cmd=safe["yaw_rate_cmd"],
        action_delta=safe["action_delta"],
        brake=cache["brake"].bool(),
        discontinuity=cache["discontinuity"].bool(),
        fallen=fallen,
        error=cache.get("error"),
        prev_error=prev_error,
        yaw_ref_rate=cache.get("yaw_ref_rate"),
        offset=cache.get("offset"),
        track=cache.get("track"),
    )
    return batch, nan_state


def cascade_metric(env, name: str) -> torch.Tensor:
    """Per-step cascade diagnostic metric (finite-safe; NaN counted by nan_state)."""
    term = env.command_manager.get_term("roller")
    cache = term.cache
    n = int(getattr(term, "num_envs", None) or term.tick.numel())
    device = getattr(term, "device", None)
    if name == "nan_state":
        if not all(k in cache for k in ("wz_cmd", "speed_ref")):
            return torch.zeros(n, dtype=torch.float32, device=device)
        return inner_nan_state(env, cache, term.prev_action).to(torch.float32)
    value = cache.get(name)
    if not isinstance(value, torch.Tensor):
        return torch.zeros(n, dtype=torch.float32, device=device)
    if value.dtype == torch.bool:
        value = value.to(torch.float32)
    return torch.where(torch.isfinite(value), value, torch.zeros_like(value))


def roller_reward(env) -> torch.Tensor:
    """Single RewardTermCfg(weight=1.0): rewards.py already owns the shaping."""
    return env.command_manager.get_term("roller").reward(env)


def gait_module():
    """Select the active gait shaping module (v1 default, v2 opt-in)."""
    if os.environ.get("ROLLER_GAIT", "v1").lower() == "v2":
        from integrated import gait_v2

        return gait_v2
    from integrated import gait

    return gait


def gait_metric(env, name: str) -> torch.Tensor:
    """One per-step gait breakdown term for Episode_Metrics logging."""
    term = env.command_manager.get_term("roller")
    return gait_module().gait_breakdown(env, term.batch(env))[name]


def arch_check_report(stage: str = "angle", vision: bool = False) -> dict:
    """Architecture summary for ``ROLLER_MODE=check`` (old report fields intact).

    Single source for arch/wmax/PID/inner weights/obs semantics so train_roller
    does not duplicate constants.  Read-only: does not build a simulator or
    touch course.json/gates; ``ROLLER_ARCH`` defaults to heading_error.
    """
    arch = roller_arch()
    if arch == "cascade" and vision:
        raise ValueError(
            "ROLLER_ARCH=cascade with vision=True is not supported this round "
            "(D5: vision outer loop deferred; use vision=False)"
        )
    if arch == "cascade":
        p = roller_control.YawPidParams()
        return dict(
            arch="cascade",
            wmax=p.wmax,
            pid=dict(dt=p.dt, wmax=p.wmax, kp=p.kp, ki=p.ki, kd=p.kd, k_ff=p.k_ff,
                     e_clip=p.e_clip, i_max=p.i_max, ff_clip=p.ff_clip,
                     anti_windup=p.anti_windup, t_track=p.t_track),
            inner_weights=dict(rewards_inner.WEIGHTS),
            obs_semantics=dict(
                obs_dim=61,
                obs48="drive (0-0.6, unchanged; not m/s, not vx)",
                obs49=0.0,
                obs50="to_obs_wz(wz_cmd) = clip(wz_cmd, +-0.6) rad/s, left positive",
                obs50_clip=roller_control.OBS_WZ_LIMIT,
                obs50_units="rad/s",
                obs50_semantics="yaw-rate command wz_cmd (not heading error)",
                obs51_61="zero (head/body commands)",
                e_yaw="roller_course.evaluate out['error'] (rad, left positive)",
                yaw_rate_frame="world z (root_link_ang_vel_w[:,2]); board/gyro body z unverified (R3/COMPAT)",
                reset_mask="episode/local reset | out['discontinuity'] | fallen",
                vision="disabled for cascade (D5); vision=True raises ValueError",
                reward="rewards_inner.reward (dt multiplied once by RewardManager; fall -20/dt)",
                target_yaw="out['target'] (log only; PID input is out['error'])",
                hardware_approved=rc.course()["hardware_approved"],
                stage=stage,
            ),
        )
    return dict(
        arch="heading_error",
        wmax=None,
        pid=None,
        inner_weights=None,
        obs_semantics=dict(
            obs_dim=61,
            obs48="drive (0-0.6, unchanged; not m/s, not vx)",
            obs49=0.0,
            obs50="clip(heading_error, +-0.5) rad, left positive (legacy; unchanged)",
            obs50_clip=0.5,
            obs50_units="rad",
            obs50_semantics="heading error (legacy heading_error mode)",
            obs51_61="zero (head/body commands)",
            e_yaw="roller_course.evaluate out['error'] (rad, left positive)",
            yaw_rate_frame=None,
            reset_mask=None,
            vision="legacy vision_bridge path (unchanged; D5 defer)",
            reward="rewards.reward (old; unchanged)",
            target_yaw="out['target'] (log only)",
            hardware_approved=rc.course()["hardware_approved"],
            stage=stage,
        ),
    )


# ------------------------------------------------------------------- configs


def make_cfg(play: bool = False, stage: str = "angle", vision: bool = False):
    rc.course()  # validates course.json before anything expensive happens
    arch = roller_arch()
    if arch == "cascade" and vision:
        raise ValueError(
            "ROLLER_ARCH=cascade with vision=True is not supported this round "
            "(D5: vision outer loop deferred; use vision=False)"
        )
    cfg = deepcopy(make_microduck_velocity_swizzle_env_cfg(play=play))

    robot = deepcopy(cfg.scene.entities["robot"])
    robot.spec_fn = roller_spec
    robot.articulation.actuators = (
        FeetechBamActuatorCfg(
            json_path=str(HD1910_M6_JSON),
            target_names_expr=(DRIVEN_JOINTS,),
            kp_fw=5.0,
            vin_range=(5.7, 6.15),
            vin_drop_gain_range=(0.0, 0.2),
            vin_min=5.4,
            delay_min_lag=2,
            delay_max_lag=6,
        ),
    )
    cfg.scene.entities["robot"] = robot

    cfg.episode_length_s = EPISODE_S
    assert abs(cfg.sim.mujoco.timestep - PHYSICS_DT) < 1e-12, cfg.sim.mujoco.timestep
    assert cfg.decimation == DECIMATION, cfg.decimation
    cfg.actions["joint_pos"].scale = ACTION_SCALE
    assert abs(cfg.actions["joint_pos"].scale - rc.course()["action_scale"]) < 1e-9

    # One plan per episode: never resample the target per step.
    cfg.commands["roller"] = RollerCourseCommandCfg(
        **vars(cfg.commands["twist"]), stage=stage, vision=vision, arch=arch
    )
    cfg.commands["roller"].resampling_time_range = (EPISODE_S, EPISODE_S)
    cfg.commands["roller"].rel_standing_envs = 0.0
    cfg.commands["roller"].rel_turn_in_place_envs = 0.0
    cfg.commands["roller"].rel_heading_envs = 0.0
    cfg.commands["roller"].heading_command = False
    cfg.commands["roller"].ranges.heading = None
    cfg.commands["roller"].ranges.lin_vel_x = (-0.6, 0.6)
    cfg.commands["roller"].ranges.lin_vel_y = (0.0, 0.0)
    # obs[50] range: legacy heading error +-0.5 rad; cascade wz_cmd +-0.6 rad/s.
    cfg.commands["roller"].ranges.ang_vel_z = (
        (-0.6, 0.6) if arch == "cascade" else (-0.5, 0.5)
    )
    # Point every command observation at the new term before dropping the old one.
    for group in ("actor", "critic"):
        for term in cfg.observations[group].terms.values():
            params = getattr(term, "params", None)
            if isinstance(params, dict) and params.get("command_name") == "twist":
                params["command_name"] = "roller"
    del cfg.commands["twist"]
    cfg.commands.pop("head_pose", None)
    cfg.commands.pop("body_pose", None)
    for group in ("actor", "critic"):
        # Head/body stay zeroed: this course only commands the twist slot.
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 4}
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 6}
        )

    # Rewards: drop every reference term, keep limits, add the single roller term.
    missing = [name for name in KEEP_REWARDS if name not in cfg.rewards]
    assert not missing, f"reference config no longer has these limit terms: {missing}"
    for name in list(cfg.rewards):
        if name not in KEEP_REWARDS:
            del cfg.rewards[name]
    cfg.rewards["action_rate_l2"].weight = -1.0
    if "action_over_limit" in cfg.rewards:
        cfg.rewards["action_over_limit"].params["action_name"] = "joint_pos"
    cfg.rewards["roller"] = RewardTermCfg(func=roller_reward, weight=1.0)

    for name in DROP_CURRICULA:
        cfg.curriculum.pop(name, None)
    for name in list(cfg.curriculum):
        if any(k in name for k in ("heading", "head_pose", "body_pose", "wheel_friction")):
            cfg.curriculum.pop(name)

    # Optional controlled ablation of the action-rate curriculum (e.g. -1.0
    # to test whether the -2.0 stage suppresses the propulsion amplitude).
    action_rate_override = os.getenv("ROLLER_ACTION_RATE_WEIGHT")
    if action_rate_override:
        cfg.rewards["action_rate_l2"].weight = float(action_rate_override)
        cfg.curriculum.pop("action_rate_weight", None)

    # Wheel-bearing drag (N.m) and ground friction are separate things: the
    # ground friction lives in the XML, the bearing loss is drawn per episode.
    lo, hi = rc.course()["wheel_friction_nm"]
    if "randomize_wheel_friction" in cfg.events:
        cfg.events["randomize_wheel_friction"].params["ranges"] = (lo, hi)

    cfg.terminations["roller_fall"] = TerminationTermCfg(
        func=roller_fall, time_out=False
    )
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.1335, 0.1435)
    cfg.events["reset_base"].params["pose_range"]["y"] = (-0.10, 0.10)

    cfg.events["reset_base"].params["pose_range"]["yaw"] = (-.15,.15)
    cfg.events["reset_base"].params["pose_range"]["x"] = (0.,0.)
    if play:
        # Evaluation keeps the reset-time domain randomisation (it is what makes
        # 20 trials differ) but pins battery voltage and actuation delay, drops
        # the random pushes and the curricula, and turns observation noise off.
        cfg.curriculum.clear()
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        actuator = robot.articulation.actuators[0]
        actuator.vin_range = (6.0, 6.0)
        actuator.delay_min_lag = actuator.delay_max_lag = 4
    if os.getenv('ROLLER_DOMAIN'):
        from integrated.domain import apply_domain
        gait = gait_module()
        apply_domain(cfg, os.environ['ROLLER_DOMAIN'], play=play)
        cfg.rewards['gait'] = RewardTermCfg(func=gait.gait_term,weight=.35)
        # Observability only: expose the gait breakdown without changing the
        # reward.  The cached breakdown makes these eight metrics share one
        # filter update with the gait reward term.
        for _name in gait.WEIGHTS:
            if _name == "fallen":
                continue
            cfg.metrics[f"gait_{_name}"] = MetricsTermCfg(
                func=gait_metric, params={"name": _name}
            )
    if arch == "cascade":
        # R3 observability only (no reward/gate change): obs[50]/PID/NaN logs.
        for _name in CASCADE_METRICS:
            cfg.metrics[f"cascade_{_name}"] = MetricsTermCfg(
                func=cascade_metric, params={"name": _name}
            )
    return cfg


from train_maixcam import WarmStartRunner
from mjlab.rl import MjlabOnPolicyRunner

class RollerRunner(WarmStartRunner):
    def learn(self, *args, **kwargs):
        if self.current_learning_iteration == 0 and not getattr(self, '_checkpoint_loaded', False):
            teacher = Path(__file__).resolve().parents[4] / '04_预训练策略/roller.onnx'
            print('Roller teacher, actor only:',teacher,flush=True)
            self.import_onnx_actor(teacher)
            if os.getenv('ROLLER_PARENT'):
                saved=torch.load(os.environ['ROLLER_PARENT'],map_location=self.device,weights_only=False)
                self.alg.actor.load_state_dict(saved['actor_state_dict'])
                print('Initialized candidate actor from',os.environ['ROLLER_PARENT'],flush=True)
        return MjlabOnPolicyRunner.learn(self,*args,**kwargs)


def runner_cfg(run_name: str = "roller"):
    cfg = deepcopy(MicroduckRlCfg)
    cfg.experiment_name = "microduck_roller_course"
    cfg.run_name = run_name
    cfg.logger = "tensorboard"
    cfg.save_interval = int(os.getenv("ROLLER_SAVE", "25"))
    cfg.algorithm.learning_rate = 3e-5
    cfg.algorithm.schedule = "fixed"
    cfg.algorithm.entropy_coef = .001
    return cfg


def register(stage: str = "angle", vision: bool = False, run_name: str = "roller") -> None:
    register_mjlab_task(TASK, make_cfg(False, stage, vision),
                        make_cfg(True, stage, vision), runner_cfg(run_name), RollerRunner)
