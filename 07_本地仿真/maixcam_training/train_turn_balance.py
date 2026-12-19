"""Balanced turning continuation.

The 300-iteration turn-stable run collapsed to "stand still" (left/right 0/12,
squat 0/12, drift 0.53 cm): with accuracy at 2.5 and drift at 4.0 the cheapest
policy is to stop moving. This variant keeps turn accuracy at the turnrate
baseline (4.0) and only adds drift/quiet as weak tie-breakers.
"""
import os

os.environ['MAIX_REFERENCE_GUIDANCE'] = '1'
import torch

from mjlab.managers import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task
from train_turnrate import config as turnrate_config
from train_maixcam import runner_cfg, WarmStartRunner


def low_drift_turn(env):
    twist = env.command_manager.get_command('twist')
    robot = env.scene['robot'].data
    active = twist[:, 2].abs() > .2
    speed2 = robot.root_link_lin_vel_w[:, :2].square().sum(dim=1)
    return active * torch.exp(-speed2 / .05 ** 2)


def quiet_at_zero(env):
    twist = env.command_manager.get_command('twist')
    robot = env.scene['robot'].data
    return (twist[:, 2].abs() < .05) * torch.exp(-(robot.root_link_ang_vel_w[:, 2] / .15).square())


def make(play=False):
    cfg = turnrate_config(play=play)
    cfg.rewards['maix_turn_drift'] = RewardTermCfg(func=low_drift_turn, weight=1.)
    cfg.rewards['maix_turn_quiet'] = RewardTermCfg(func=quiet_at_zero, weight=.8)
    return cfg


if __name__ == '__main__':
    from mjlab.scripts.train import main
    register_mjlab_task('MicroDuck-TurnBalance-V1', make(), make(True), runner_cfg(), WarmStartRunner)
    main()
