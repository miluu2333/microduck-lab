"""6.3A PLA walking only. Do not mix the posture or jump command layouts."""
import torch
from mjlab.managers import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task
from train_mobility import make_cfg, runner_cfg, MobilityRunner
from rewards_63a import gait_quality


def supported_progress(env):
    robot = env.scene['robot']
    if not hasattr(env, '_gait_foot_ids'):
        env._gait_foot_ids, _ = robot.find_sites(('left_foot', 'right_foot'), preserve_order=True)
    slope = env.mobility_slope
    normal = torch.stack((-slope.sin(), torch.zeros_like(slope), slope.cos()), dim=1)
    contacts = env.scene['feet_ground_contact'].data.found.reshape(env.num_envs, 2) > 0
    return gait_quality(env.command_manager.get_command('twist'), robot.data.root_link_lin_vel_b,
                        robot.data.root_link_ang_vel_w[:, 2], contacts,
                        robot.data.site_lin_vel_w[:, env._gait_foot_ids], normal)


def make(play=False):
    cfg = make_cfg(play=play)
    cfg.rewards['pla_supported_progress'] = RewardTermCfg(func=supported_progress, weight=1.2)
    return cfg


class GaitContinuation(MobilityRunner):
    def load(self, *args, **kwargs):
        result = super().load(*args, **kwargs)
        for group in self.alg.optimizer.param_groups:
            group['lr'] = self.alg.learning_rate
        return result


if __name__ == '__main__':
    from mjlab.scripts.train import main
    cfg = runner_cfg()
    cfg.experiment_name = 'microduck_maixcam_gait63a'
    cfg.algorithm.learning_rate = 5e-5
    cfg.algorithm.schedule = 'fixed'
    register_mjlab_task('MicroDuck-Gait-6.3A', make(), make(True), cfg, GaitContinuation)
    main()
