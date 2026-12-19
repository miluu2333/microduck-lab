"""MaixCAM assembly mobility tasks with per-world inclined planes and PLA traction."""
import math
import os
from dataclasses import dataclass

import mujoco
import torch
from mjlab.managers import EventTermCfg, RewardTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from train_maixcam import (
    ManeuverTwist, ManeuverTwistCfg, ManeuverBody, ManeuverBodyCfg,
    WarmStartRunner, ROOT, SEED, STAND_Z, SQUAT_DELTA, make_cfg as posture_cfg,
    runner_cfg as posture_runner_cfg, height_tracking, squat_joint_tracking,
)

WALK = 'Mjlab-MicroDuck-MaixCAM-PLA-Gait'
JUMP = 'Mjlab-MicroDuck-MaixCAM-PLA-Jump'
SQUAT_SEED = ROOT / 'guided_239_sim.onnx'
FEET = ('left_foot_collision', 'right_foot_collision')
FRICTION = (0.22, 0.45)
MAX_SLOPE_DEG = 23.0


@requires_model_fields('geom_pos', 'geom_quat', 'geom_friction')
def traction_and_ramp(env, env_ids, *, profile=None, jump=False):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    count = len(env_ids)
    if profile is None:
        friction = torch.empty(count, device=env.device).uniform_(*FRICTION)
        # Keep a dedicated flat population. Inclines above the estimated traction
        # limit are kept for evaluation, with a 2 degree margin for training.
        cap = (torch.rad2deg(torch.atan(friction)) - 2).clamp(0, MAX_SLOPE_DEG)
        slope = torch.rand(count, device=env.device) * cap
        slope *= torch.rand(count, device=env.device) < 0.53
        if jump:
            slope.zero_()
    else:
        values = torch.as_tensor(profile, dtype=torch.float32, device=env.device)
        assert values.shape == (env.num_envs, 2), values.shape
        slope, friction = values[env_ids].unbind(dim=1)
    radians = torch.deg2rad(slope)
    env.mobility_slope = radians
    env.mobility_friction = friction
    model = env.sim.mj_model
    geom_type = mujoco.mjtObj.mjOBJ_GEOM
    plane_id = next(i for i in range(model.ngeom) if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE)
    feet = [i for i in range(model.ngeom) if (mujoco.mj_id2name(model, geom_type, i) or '').split('/')[-1] in FEET]
    assert len(feet) == 2, feet
    # Higher-priority geoms choose friction in MuJoCo. Set both sides of the
    # contact to the same value and give both feet identical traction per world.
    env.sim.model.geom_friction[env_ids, plane_id, 0] = friction
    env.sim.model.geom_friction[env_ids[:, None], feet, 0] = friction[:, None]
    env.sim.model.geom_pos[env_ids, plane_id] = env.scene.env_origins[env_ids]
    quat = quat_from_euler_xyz(torch.zeros_like(radians), -radians, torch.zeros_like(radians))
    env.sim.model.geom_quat[env_ids, plane_id] = quat
    # Warp caches the world pose of static geoms. Update the cache explicitly
    # since these planes differ by world and are positioned during startup.
    cosine, sine, zero = torch.cos(radians), torch.sin(radians), torch.zeros_like(radians)
    matrix = torch.stack((cosine, zero, -sine, zero, torch.ones_like(radians), zero,
                          sine, zero, cosine), dim=1).reshape(-1, 3, 3)
    env.sim.data.geom_xpos[env_ids, plane_id] = env.scene.env_origins[env_ids]
    env.sim.data.geom_xmat[env_ids, plane_id] = matrix.reshape_as(env.sim.data.geom_xmat[env_ids, plane_id])
    env.mobility_plane_id = plane_id
    env.mobility_feet_ids = feet


def reset_on_ramp(env, env_ids, *, yaw_range, pose_noise):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    robot = env.scene['robot']
    state = robot.data.default_root_state[env_ids].clone()
    angle = env.mobility_slope[env_ids]
    zero = torch.zeros_like(angle)
    yaw = torch.empty_like(angle).uniform_(*yaw_range)
    # Body starts over the local origin, with both soles aligned to the ramp.
    state[:, :3] += env.scene.env_origins[env_ids]
    state[:, 2] += STAND_Z + torch.empty_like(angle).uniform_(*pose_noise)
    state[:, 3:7] = quat_mul(quat_from_euler_xyz(zero, -angle, zero),
                             quat_from_euler_xyz(zero, zero, yaw))
    robot.write_root_link_pose_to_sim(state[:, :7], env_ids=env_ids)
    robot.write_root_link_velocity_to_sim(state[:, 7:13], env_ids=env_ids)


class MobilityTwist(ManeuverTwist):
    def _resample_command(self, env_ids):
        count = len(env_ids)
        rand = torch.rand((count, 4), device=self.device)
        ramp = self._env.mobility_slope[env_ids] > 0.015
        progress = min(1.0, self._env.common_step_counter / 1700)
        # A deliberate fraction of each batch covers straight, turning and stand.
        ceiling = torch.where(ramp, 0.33 + 0.05 * progress, 0.39 + 0.23 * progress)
        speed = 0.12 + rand[:, 0] * (ceiling - 0.12)
        yaw = (0.30 + 0.62 * rand[:, 1]) * torch.where(rand[:, 2] > 0.5, 1, -1)
        yaw = torch.where(rand[:, 3] > 0.51, yaw, 0)
        yaw *= torch.where(ramp, 0.62, 1.0)
        speed = torch.where(rand[:, 3] < 0.12, 0, speed)
        self.vel_command_b[env_ids] = torch.stack((speed, torch.zeros_like(speed), yaw), dim=1)
        self.is_heading_env[env_ids] = False
        self.is_standing_env[env_ids] = False
        self.is_world_env[env_ids] = False


@dataclass(kw_only=True)
class MobilityTwistCfg(ManeuverTwistCfg):
    def build(self, env):
        return MobilityTwist(self, env)


def jump_targets(t):
    # One command: stand -> preload -> push -> tuck -> absorb -> stand.
    # Heights are relative to the normal standing pose. Phase lives in body yaw
    # for this task and has to be supplied by the jump trigger on the host.
    down = ((t - 0.55) / 0.64).clamp(0, 1)
    push = ((t - 1.23) / 0.14).clamp(0, 1)
    absorb = ((t - 1.41) / 0.10).clamp(0, 1) * (1 - (t - 1.59).div(0.42).clamp(0, 1))
    z = SQUAT_DELTA * down * (1 - push) - 0.014 * absorb
    phase = 0.24 * ((t - 1.18) / 0.08).clamp(0, 1) * (1 - (t - 1.43).div(0.12).clamp(0, 1))
    return z, phase


class JumpBody(ManeuverBody):
    def _update_command(self):
        t = self._env.episode_length_buf * self._env.step_dt
        self._command[:, 2], self._command[:, 5] = jump_targets(t)


@dataclass(kw_only=True)
class JumpBodyCfg(ManeuverBodyCfg):
    def build(self, env):
        return JumpBody(self, env)


def gait_progress(env):
    cmd = env.command_manager.get_command('twist')[:, 0]
    v = env.scene['robot'].data.root_link_lin_vel_b[:, 0]
    ratio = v / cmd.clamp_min(0.12)
    return (cmd > 0.09) * (ratio.clamp(-0.8, 1.0) - 0.5 * (ratio - 1.12).clamp(0, 1))


def jump_lift(env):
    robot = env.scene['robot']
    t = env.episode_length_buf * env.step_dt
    feet = env.scene['feet_ground_contact'].data.found.reshape(env.num_envs, 2) > 0
    height = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    upward = robot.data.root_link_lin_vel_w[:, 2]
    upright = (-robot.data.projected_gravity_b[:, 2]).clamp(0, 1).pow(6)
    lift = ((t >= 1.23) & (t <= 1.46)) * (upward / 0.62).clamp(-0.5, 1.0)
    flight = ((t >= 1.29) & (t <= 1.56)) * ~feet.any(dim=1) * ((height - STAND_Z) / 0.022).clamp(0, 1)
    return upright * (lift + 1.6 * flight)


def jump_height(env):
    t = env.episode_length_buf * env.step_dt
    return height_tracking(env) * ((t < 1.23) | (t > 1.62))


def make_cfg(*, play=False, jump=False, profile=None):
    cfg = posture_cfg(play=play)
    cfg.episode_length_s = 3.6 if jump else 10.0
    cfg.events.pop('foot_friction', None)
    cfg.events['pla_surface'] = EventTermCfg(func=traction_and_ramp, mode='startup',
                                            params=dict(profile=profile, jump=jump))
    yaw = (-0.025, 0.025) if jump or play else (-0.23, 0.23)
    cfg.events['reset_base'] = EventTermCfg(func=reset_on_ramp, mode='reset',
                                           params=dict(yaw_range=yaw, pose_noise=(0.001, 0.006)))
    cfg.commands['head_pose'].zero_command_prob = 1.0
    cfg.commands['head_pose'].ranges = ((0, 0),) * 4
    cfg.rewards.pop('maix_squat_reference', None)
    cfg.rewards.pop('maix_turn_progress', None)
    twist = dict(vars(cfg.commands['twist']))
    twist['resampling_time_range'] = (10000., 10000.) if jump else (3.0, 5.0)
    if jump:
        cfg.commands['twist'] = JumpTwistCfg(**twist)
        cfg.commands['body_pose'] = JumpBodyCfg(resampling_time_range=(10000., 10000.),
                                               ranges=((0, 0),) * 6)
        cfg.rewards['maix_height'] = RewardTermCfg(func=jump_height, weight=3.2)
        cfg.rewards['jump_preload'] = RewardTermCfg(func=squat_joint_tracking, weight=2.2)
        cfg.rewards['jump_lift'] = RewardTermCfg(func=jump_lift, weight=18.)
        cfg.rewards['air_time'].weight = 0.
        cfg.rewards['track_linear_velocity'].params['std'] = 0.22
    else:
        cfg.commands['twist'] = MobilityTwistCfg(**twist)
        cfg.rewards.pop('maix_height', None)
        cfg.rewards['track_linear_velocity'].weight = 5.
        cfg.rewards['track_linear_velocity'].params['std'] = 0.18
        cfg.rewards['track_angular_velocity'].weight = 4.
        cfg.rewards['pla_progress'] = RewardTermCfg(func=gait_progress, weight=2.5)
        cfg.rewards['foot_slip'].weight = -0.35
    return cfg


class JumpTwist(ManeuverTwist):
    def _resample_command(self, env_ids):
        self.vel_command_b[env_ids] = 0
        self.height_target[env_ids] = 0
        self.is_heading_env[env_ids] = False
        self.is_standing_env[env_ids] = False
        self.is_world_env[env_ids] = False


@dataclass(kw_only=True)
class JumpTwistCfg(ManeuverTwistCfg):
    def build(self, env):
        return JumpTwist(self, env)


class MobilityRunner(WarmStartRunner):
    def learn(self, *args, **kwargs):
        if self.current_learning_iteration == 0 and not getattr(self, '_checkpoint_loaded', False):
            self.import_onnx_actor(SEED)
            self.alg.actor.distribution.std_param.data.fill_(0.14)
        return MjlabOnPolicyRunner.learn(self, *args, **kwargs)


class JumpRunner(WarmStartRunner):
    def learn(self, *args, **kwargs):
        if self.current_learning_iteration == 0 and not getattr(self, '_checkpoint_loaded', False):
            self.import_onnx_actor(SQUAT_SEED)
            phase = self.alg.actor.mlp[0]
            # The previous model's body yaw command was always zero. Give this
            # column a bounded initialization before assigning it a jump phase.
            with torch.no_grad():
                phase.weight[:, 60].zero_()
                self.alg.actor.distribution.std_param.fill_(0.16)
        return MjlabOnPolicyRunner.learn(self, *args, **kwargs)


def runner_cfg(jump=False):
    cfg = posture_runner_cfg()
    cfg.experiment_name = 'microduck_maixcam_pla_jump' if jump else 'microduck_maixcam_pla_gait'
    cfg.run_name = 'pla'
    cfg.save_interval = 20
    cfg.algorithm.learning_rate = 4e-4
    cfg.algorithm.entropy_coef = 0.0015
    # Reflection does not also mirror the world-fixed ramp; jump phase is scalar.
    cfg.algorithm.symmetry_cfg = None
    return cfg


if __name__ == '__main__':
    for task, jump, runner in ((WALK, False, MobilityRunner), (JUMP, True, JumpRunner)):
        register_mjlab_task(task, make_cfg(jump=jump), make_cfg(play=True, jump=jump),
                            runner_cfg(jump), runner)
    from mjlab.scripts.train import main
    main()

