"""Opt-in posture continuation prioritizing drift and stable braking."""
import torch

from train_turnrate import config, runner_cfg, WarmStartRunner, RewardTermCfg, register_mjlab_task


def low_drift_turn(env):
    twist=env.command_manager.get_command('twist')
    robot=env.scene['robot'].data
    active=twist[:,2].abs()>.2
    speed2=robot.root_link_lin_vel_w[:,:2].square().sum(dim=1)
    return active*torch.exp(-speed2/.05**2)


def quiet_at_zero(env):
    twist=env.command_manager.get_command('twist')
    robot=env.scene['robot'].data
    return (twist[:,2].abs()<.05)*torch.exp(-(robot.root_link_ang_vel_w[:,2]/.15).square())


def make(play=False):
    cfg=config(play=play)
    cfg.rewards['maix_turn_accuracy'].weight=2.5
    cfg.rewards['maix_turn_drift']=RewardTermCfg(func=low_drift_turn,weight=4.)
    cfg.rewards['maix_turn_quiet']=RewardTermCfg(func=quiet_at_zero,weight=1.5)
    return cfg


if __name__=='__main__':
    from mjlab.scripts.train import main
    register_mjlab_task('MicroDuck-TurnStable-V1',make(),make(True),runner_cfg(),WarmStartRunner)
    main()
