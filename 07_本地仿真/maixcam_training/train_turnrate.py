"""Opt-in continuation experiment. Baseline trainer and checkpoints are unchanged."""
import os
os.environ['MAIX_REFERENCE_GUIDANCE']='1'
import torch
from mjlab.managers import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task
from train_maixcam import make_cfg, runner_cfg, WarmStartRunner

def rate_reward(env):
    cmd=env.command_manager.get_command('twist')[:,2]
    actual=env.scene['robot'].data.root_link_ang_vel_w[:,2]
    return (cmd.abs()>.2)*torch.exp(-((actual-cmd)/.45).square())

def config(play=False):
    c=make_cfg(play=play)
    c.rewards['maix_turn_progress'].weight=1.
    c.rewards['maix_turn_accuracy']=RewardTermCfg(func=rate_reward,weight=4.)
    return c

if __name__=='__main__':
    from mjlab.scripts.train import main
    register_mjlab_task('MicroDuck-TurnRate-V1',config(),config(True),runner_cfg(),WarmStartRunner)
    main()
