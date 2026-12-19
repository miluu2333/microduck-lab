"""Balanced turning continuation v2.

v1 (train_turn_balance.py) fixed the freeze but still lost squat/rise. The base
turnrate config lowers `maix_turn_progress` from 4.0 to 1.0 and adds strong turn
accuracy; with only 80 iterations the policy drifts away from the posture
reference. v2 keeps the full progress reward, raises the posture-reference and
height terms, and lowers the learning rate so the turning gain is paid for
without forgetting the squat/rise behaviour.
"""
import os

os.environ['MAIX_REFERENCE_GUIDANCE'] = '1'
import torch

from mjlab.managers import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task
from train_turnrate import rate_reward
from train_maixcam import runner_cfg, WarmStartRunner, make_cfg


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
    cfg = make_cfg(play=play)                      # stock posture rewards
    cfg.rewards['maix_turn_accuracy'] = RewardTermCfg(func=rate_reward, weight=4.)
    cfg.rewards['maix_turn_progress'].weight = 4.
    cfg.rewards['maix_turn_drift'] = RewardTermCfg(func=low_drift_turn, weight=1.)
    cfg.rewards['maix_turn_quiet'] = RewardTermCfg(func=quiet_at_zero, weight=.8)
    cfg.rewards['maix_squat_reference'].weight = 7.
    cfg.rewards['maix_height'].weight = 4.
    return cfg


def runner():
    cfg = runner_cfg()
    cfg.algorithm.learning_rate = 2e-4
    return cfg


if __name__ == '__main__':
    from mjlab.scripts.train import main
    register_mjlab_task('MicroDuck-TurnBalance-V2', make(), make(True), runner(), WarmStartRunner)
    main()
