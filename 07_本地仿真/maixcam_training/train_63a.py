"""Short, low-rate continuation of the balanced MaixCAM posture policy."""
from train_turn_balance_v2 import make as balanced, runner as balanced_runner
from train_maixcam import WarmStartRunner
from mjlab.tasks.registry import register_mjlab_task
from rewards_63a import pivot_terms


def pivot(env, index):
    robot = env.scene['robot'].data
    return pivot_terms(env.command_manager.get_command('twist'),
                       robot.root_link_ang_vel_w[:, 2],
                       robot.root_link_lin_vel_w[:, :2])[index]


def make(play=False):
    cfg = balanced(play)
    for i, name in enumerate(('progress', 'accuracy', 'drift')):
        term = cfg.rewards['maix_turn_' + name]
        term.func = pivot
        term.params = {'index': i}
    return cfg


class ContinuationRunner(WarmStartRunner):
    def load(self, *args, **kwargs):
        result = super().load(*args, **kwargs)
        # A resumed adaptive optimizer can carry the parent's higher rate.
        for group in self.alg.optimizer.param_groups:
            group['lr'] = self.alg.learning_rate
        return result


def runner():
    cfg = balanced_runner()
    cfg.algorithm.learning_rate = 5e-5
    cfg.algorithm.schedule = 'fixed'
    return cfg


if __name__ == '__main__':
    from mjlab.scripts.train import main
    register_mjlab_task('MicroDuck-Posture-6.3A', make(), make(True), runner(), ContinuationRunner)
    main()
