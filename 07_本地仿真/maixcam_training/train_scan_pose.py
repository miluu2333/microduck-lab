"""Warm-start the original posture policy on stopped camera scan commands."""
from dataclasses import dataclass
import math
import os

os.environ['MAIX_REFERENCE_GUIDANCE'] = '1'
import torch
from mjlab.managers import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task
from train_maixcam import WarmStartRunner, make_cfg, mdp, runner_cfg

TASK = 'MicroDuck-ScanPose-V1'
JOINTS = ('neck_pitch', 'head_pitch', 'head_yaw', 'head_roll')
# Absolute joint targets from the navigation camera's ordinary stopped views.
VIEWS = ((20,20,0,0), (26,-25,0,0), (35,-36,0,0), (36,-42,12,0),
         (36,-42,-12,0), (22,-49,6,0), (28,-43,-6,0), (-20,25,0,0),
         (20,20,45,0), (20,20,-45,0))


def stopped(env):
    twist = env.command_manager.get_term('twist')
    return (twist.command[:,2].abs() < .05) & (twist.height_target.abs() < .001)


class ScanPose(mdp.UniformPoseCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        robot = env.scene['robot']
        ids = [robot.joint_names.index(name) for name in JOINTS]
        self._deltas = torch.deg2rad(torch.tensor(VIEWS, device=self.device, dtype=torch.float32))
        self._deltas = self._deltas[None,:,:] - robot.data.default_joint_pos[:,None,ids]
        self._target = torch.zeros_like(self._command)

    def _resample_command(self, env_ids):
        index = torch.randint(len(VIEWS)+3, (len(env_ids),), device=self.device)
        self._target[env_ids] = self._deltas[env_ids, index.clamp_max(len(VIEWS)-1)]
        self._target[env_ids[index>=len(VIEWS)]] = 0.

    def _update_command(self):
        target = self._target * stopped(self._env)[:,None]
        slew = math.radians(.8)
        self._command.add_((target-self._command).clamp(-slew,slew))

    def reset(self, env_ids=None):
        self._command[slice(None) if env_ids is None else env_ids] = 0.
        return super().reset(env_ids)


@dataclass(kw_only=True)
class ScanPoseCfg(mdp.UniformPoseCommandCfg):
    def build(self, env):
        return ScanPose(self, env)


def steady_scan(env):
    v = env.scene['robot'].data.root_link_lin_vel_w[:,:2]
    feet = env.scene['feet_ground_contact'].data.found.reshape(env.num_envs,2)
    return stopped(env) * (feet>0).all(dim=1) * torch.exp(-v.square().sum(dim=1)/.07**2)


def config(play=False):
    cfg = make_cfg(play)
    cfg.commands['head_pose'] = ScanPoseCfg(resampling_time_range=(2.0,3.8), ranges=((0,0),)*4)
    cfg.rewards['head_pose_tracking'].weight = 5.
    cfg.rewards['head_pose_tracking'].params['std'] = .21
    cfg.rewards['maix_steady_scan'] = RewardTermCfg(func=steady_scan, weight=3.)
    return cfg


if __name__ == '__main__':
    from mjlab.scripts.train import main
    register_mjlab_task(TASK, config(), config(True), runner_cfg(), WarmStartRunner)
    main()
