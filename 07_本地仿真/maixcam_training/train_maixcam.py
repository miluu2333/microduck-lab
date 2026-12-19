"""50 Hz standing, turning and squat training for the MaixCAM assembly."""
import json
import os
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import mjlab
import onnx
import onnxruntime as ort
import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import make_microduck_hd1910_velocity_env_cfg
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg
from onnx.numpy_helper import to_array

from assembly_model import ROOT, build_robot_spec

TASK = 'Mjlab-MicroDuck-MaixCAM-Posture'
SEED = ROOT.parent.parent / '06_MaixCAM/device/microduck_app/velstand.onnx'
STAND_Z = 0.115
SQUAT_DELTA = -0.025
REFERENCE_GUIDANCE = os.environ.get('MAIX_REFERENCE_GUIDANCE') == '1'


class ManeuverTwist(mdp.VelocityCommandCommandOnly):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.height_target = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        count = len(env_ids)
        draw = torch.rand(count, device=self.device)
        self.vel_command_b[env_ids] = 0
        yaw = torch.empty(count, device=self.device).uniform_(0.35, 0.8)
        self.vel_command_b[env_ids, 2] = torch.where(draw < 0.24, yaw,
                                                  torch.where(draw < 0.48, -yaw, 0))
        depth = torch.empty(count, device=self.device).uniform_(SQUAT_DELTA, -0.015)
        self.height_target[env_ids] = torch.where(draw >= 0.73, depth, 0)
        self.is_heading_env[env_ids] = False
        self.is_standing_env[env_ids] = False


@dataclass(kw_only=True)
class ManeuverTwistCfg(mdp.VelocityCommandCommandOnlyCfg):
    def build(self, env):
        return ManeuverTwist(self, env)


class ManeuverBody(mdp.UniformPoseCommand):
    def _update_command(self):
        target = self._env.command_manager.get_term('twist').height_target
        self._command[:, 2].add_((target - self._command[:, 2]).clamp(-0.0007, 0.0007))

    def _resample_command(self, env_ids):
        pass

    def reset(self, env_ids=None):
        self._command[slice(None) if env_ids is None else env_ids] = 0
        return super().reset(env_ids)


@dataclass(kw_only=True)
class ManeuverBodyCfg(mdp.UniformPoseCommandCfg):
    def build(self, env):
        return ManeuverBody(self, env)


def height_tracking(env):
    robot = env.scene['robot']
    target = STAND_Z + env.command_manager.get_command('body_pose')[:, 2]
    height = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return torch.exp(-((target - height) / 0.013).square())


def squat_joint_reference(command):
    # Reference is an IK solution with both foot poses fixed on the ground.
    # A square-root interpolation approximates knee flexion near full extension.
    return torch.sqrt((-command / abs(SQUAT_DELTA)).clamp(0, 1))[:, None]


def squat_joint_tracking(env):
    robot = env.scene['robot']
    command = env.command_manager.get_command('body_pose')[:, 2]
    active = command < -0.001
    if not hasattr(env, '_maix_squat_ik'):
        reference = json.loads((ROOT / 'squat_reference.json').read_text(encoding='utf-8'))[-1]
        env._maix_squat_ik = torch.tensor(reference['joint_delta_rad'], device=env.device)
    target = robot.data.default_joint_pos + squat_joint_reference(command) * env._maix_squat_ik
    legs = (2, 3, 4, 11, 12, 13)
    error = (robot.data.joint_pos[:, legs] - target[:, legs]).square().mean(dim=1)
    feet = env.scene['feet_ground_contact'].data.found.reshape(env.num_envs, 2)
    return active * torch.exp(-error / 0.07) * (0.25 + 0.75 * (feet > 0).all(dim=1))


def turn_progress(env):
    command = env.command_manager.get_command('twist')[:, 2]
    yaw = env.scene['robot'].data.root_link_ang_vel_w[:, 2]
    active = command.abs() > 0.2
    signed_yaw = yaw * command.sign()
    return active * (signed_yaw / command.abs().clamp_min(0.3)).clamp(-1, 1)


def make_cfg(play=False):
    cfg = make_microduck_hd1910_velocity_env_cfg(play=play)
    robot = cfg.scene.entities['robot']
    robot.spec_fn = build_robot_spec
    actuator = robot.articulation.actuators[0]
    actuator.vin_range = (5.7, 6.15)
    actuator.vin_min = 5.4
    actuator.delay_min_lag = 2
    actuator.delay_max_lag = 6
    cfg.episode_length_s = 14
    assert abs(cfg.sim.mujoco.timestep * cfg.decimation - 0.02) < 1e-8
    tw = dict(vars(cfg.commands['twist']))
    tw.update(resampling_time_range=(2.2, 3.4), heading_command=False,
              rel_standing_envs=0.0, rel_turn_in_place_envs=0.0)
    tw['ranges'].heading = None
    cfg.commands['twist'] = ManeuverTwistCfg(**tw)
    cfg.commands['body_pose'] = ManeuverBodyCfg(resampling_time_range=(10000.0, 10000.0),
                                                ranges=((0, 0),) * 6)
    cfg.commands['head_pose'].zero_command_prob = 0.75
    for name in ('head_pose_range', 'body_pose_range'):
        cfg.curriculum.pop(name, None)
    cfg.rewards['pose'].weight = 0.18
    cfg.rewards['track_angular_velocity'].weight = 3.0
    cfg.rewards['track_angular_velocity'].params['std'] = 0.36
    cfg.rewards['track_linear_velocity'].params['std'] = 0.15
    cfg.rewards['maix_height'] = RewardTermCfg(func=height_tracking, weight=3.2)
    if REFERENCE_GUIDANCE:
        cfg.rewards['maix_squat_reference'] = RewardTermCfg(func=squat_joint_tracking, weight=5.0)
        cfg.rewards['maix_turn_progress'] = RewardTermCfg(func=turn_progress, weight=4.0)
        cfg.rewards['track_angular_velocity'].weight = 5.0
        cfg.rewards['track_linear_velocity'].params['std'] = 0.24
        cfg.rewards['air_time'].weight = 1.0
    cfg.events['reset_base'].params['pose_range']['z'] = (0.114, 0.121)
    cfg.events.pop('push_robot', None)
    if play:
        cfg.curriculum.clear()
        cfg.observations['actor'].enable_corruption = False
        for key in tuple(cfg.events):
            if key.startswith('random') or key in ('push_robot',):
                cfg.events.pop(key)
        actuator.vin_range = (6.0, 6.0)
        actuator.delay_min_lag = actuator.delay_max_lag = 4
    return cfg


class WarmStartRunner(MjlabOnPolicyRunner):
    def load(self, *args, **kwargs):
        result = super().load(*args, **kwargs)
        self._checkpoint_loaded = True
        self.alg.actor.obs_normalizer.until = 1
        return result

    def learn(self, *args, **kwargs):
        if self.current_learning_iteration == 0 and not getattr(self, '_checkpoint_loaded', False):
            self.import_onnx_actor(SEED)
            if REFERENCE_GUIDANCE:
                self.fit_squat_reference()
        return super().learn(*args, **kwargs)

    def fit_squat_reference(self):
        reference = json.loads((ROOT / 'squat_reference.json').read_text(encoding='utf-8'))[-1]
        actor = self.alg.actor
        norm = actor.obs_normalizer
        optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=6e-4)
        generator = torch.Generator(device=self.device).manual_seed(1906)
        samples = torch.randn((8192, 61), device=self.device, generator=generator)
        obs = norm._mean + 0.18 * samples * norm._std
        obs[:, 48:61] = 0
        obs[:2048, 50] = samples[:2048, 50].clamp(-1.2, 1.2) * 0.58
        obs[:, 3:6] *= 0.4
        obs[:, 5] = -0.999
        obs[4096:, 57] = torch.rand(4096, device=self.device, generator=generator) * SQUAT_DELTA
        full_delta = torch.tensor(reference['joint_delta_rad'], device=self.device)
        offset = squat_joint_reference(obs[:, 57]) * full_delta
        with torch.no_grad():
            expected = actor.mlp(norm(obs)).clone()
            expected[4096:] = 0.15 * expected[4096:] + offset[4096:]
            obs[4096:, 6:20] += offset[4096:] * torch.rand((4096, 1), device=self.device, generator=generator)
            obs[4096:, 34:48] += offset[4096:] * torch.rand((4096, 1), device=self.device, generator=generator)
        for step in range(240):
            idx = torch.randint(8192, (512,), device=self.device, generator=generator)
            output = actor.mlp(norm(obs[idx]))
            loss = (output - expected[idx]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f'[MaixCAM] Fitted fixed-foot squat reference, MSE {loss.item():.5f}', flush=True)

    @torch.no_grad()
    def import_onnx_actor(self, path: Path):
        actor = self.alg.actor
        graph = onnx.load(str(path)).graph
        initializers = {t.name: torch.from_numpy(to_array(t).copy()).to(self.device)
                        for t in graph.initializer}
        for key, parameter in actor.mlp.named_parameters():
            parameter.copy_(initializers[f'mlp.{key}'])
        norm = actor.obs_normalizer
        norm._mean.copy_(initializers['obs_normalizer._mean'])
        norm._std.copy_(initializers['onnx::Div_24'] - norm.eps)
        norm._var.copy_(norm._std.square())
        # Retain the deployed normalization while the newly sampled command and
        # actuator dynamics change. Critic normalization learns from scratch.
        norm.until = 1
        norm.count.fill_(1)
        actor.distribution.std_param.fill_(0.12)
        probe = torch.Generator(device=self.device).manual_seed(42)
        obs = torch.randn((1, 61), generator=probe, device=self.device) * 0.05
        result = actor.mlp(norm(obs))
        teacher = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        expected = torch.as_tensor(teacher.run(None, {'obs': obs.cpu().numpy()})[0],
                                   device=self.device)
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)
        print(f'[MaixCAM] Warm start reproduced deployed ONNX, max error {(result - expected).abs().max().item():.2g}')


def runner_cfg():
    cfg = deepcopy(MicroduckRlCfg)
    cfg.experiment_name = 'microduck_maixcam_posture'
    cfg.run_name = 'maixcam'
    cfg.logger = 'tensorboard'
    cfg.save_interval = 25
    cfg.algorithm.learning_rate = 3e-4
    cfg.algorithm.entropy_coef = 0.003
    return cfg


def register():
    register_mjlab_task(TASK, make_cfg(), make_cfg(play=True), runner_cfg(), WarmStartRunner)


if __name__ == '__main__':
    register()
    from mjlab.scripts.train import main
    main()
