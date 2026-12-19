"""MicroDuck adapter for upstream SuperMimic generalized-coordinate training."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

HERE = Path(__file__).resolve().parent
MOTION_SOURCE = HERE.parents[2] / '09_动作库' / 'clips'
CLIPS = ('stand', 'walk_slow', 'turn_left', 'turn_right')
ROOT_BODY = 'trunk_base'
TRACKED_BODIES = (ROOT_BODY, 'upper_leg_left', 'leg', 'ankle_left',
                  'upper_leg_right', 'leg_2', 'ankle_right', 'neck', 'jaw_soft')


def prepare_references(out: Path, names: tuple[str, ...]) -> list[str]:
    from assembly_model import MICRODUCK_WALK_XML, build_robot_spec

    model = mujoco.MjModel.from_xml_path(str(MICRODUCK_WALK_XML))
    duck = build_robot_spec().compile()
    hinges = [i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    joints = [model.joint(i).name for i in hinges]
    assert len(joints) == len(set(joints)) == 14 and model.nq == 21 and model.nv == 20
    assert duck.nq == model.nq and duck.nv == model.nv
    assert [model.joint(i).name for i in range(model.njnt)] == [duck.joint(i).name for i in range(duck.njnt)]
    out.mkdir(parents=True, exist_ok=True)
    files, manifest = [], []
    for name in names:
        source = MOTION_SOURCE / f'{name}.npz'
        with np.load(source, allow_pickle=False) as clip:
            qpos = clip['qpos'].copy()
            qvel = clip['qvel']
            time = clip['time']
        assert qpos.shape == (len(time), model.nq) and qvel.shape == (len(time), model.nv)
        assert np.isfinite(qpos).all() and np.isfinite(qvel).all()
        assert np.allclose(np.diff(time), 0.02, atol=1e-5)
        qpos[:, :2] -= qpos[0, :2].copy()
        quat = qpos[:, 3:7]
        assert np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-4)
        # MuJoCo free-joint angular velocity is local; MotionLoader uses world frame.
        angular_world = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).apply(qvel[:, 3:6])
        data = dict(root_pos_w=qpos[:, :3], root_quat_w=quat, root_lin_vel_w=qvel[:, :3],
                    root_ang_vel_w=angular_world, joint_pos=qpos[:, model.jnt_qposadr[hinges]],
                    joint_vel=qvel[:, model.jnt_dofadr[hinges]])
        path = out / f'{name}.npz'
        np.savez_compressed(path, fps=50.0, joint_names=joints,
                            **{key: value.astype(np.float32) for key, value in data.items()})
        meta = json.loads(source.with_suffix('.json').read_text(encoding='utf-8'))
        manifest.append(dict(clip=name, source=str(source), frames=len(time),
                             source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), teacher=meta))
        files.append(str(path))
    (out / 'manifest.json').write_text(json.dumps(dict(fps=50, joints=joints, clips=manifest),
                                                 ensure_ascii=False, indent=2), encoding='utf-8')
    return files


def make_env(files: list[str], count: int, seed: int, device: str, *, evaluate=False, friction=None,
             train_push=False):
    from assembly_model import MICRODUCK_WALK_XML, build_robot_spec
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.managers import EventTermCfg
    from mjlab.managers.event_manager import requires_model_fields
    from mjlab_microduck.actuator.feetech_bam import FeetechBamActuatorCfg
    from supermimic.tasks.env_cfgs import gencoord_env_cfg
    from supermimic.scripts.train_utils import create_env

    cfg = gencoord_env_cfg()
    actuator = FeetechBamActuatorCfg(
        json_path=str(MICRODUCK_WALK_XML.parent.parent / 'hd1910' / '1910_m6.json'),
        target_names_expr=(r'^(left|right)_(hip_(yaw|roll|pitch)|knee|ankle)$', r'^(neck_pitch|head_(pitch|yaw|roll))$'), kp_fw=5.0, vin_min=5.4,
        vin_range=(6.0, 6.0) if evaluate else (5.7, 6.15), vin_drop_gain_range=(0.0, 0.2),
        delay_min_lag=4 if evaluate else 2, delay_max_lag=4 if evaluate else 6,
    )
    home = dict(left_hip_yaw=0.0, right_hip_yaw=0.0, left_hip_roll=-0.0873,
                right_hip_roll=0.0873, left_hip_pitch=-0.4579, right_hip_pitch=0.4579,
                left_knee=-0.0049, right_knee=0.0049, left_ankle=0.4530,
                right_ankle=-0.4530, neck_pitch=0.3491, head_pitch=0.3491,
                head_yaw=0.0, head_roll=0.0)

    def robot_spec():
        spec = build_robot_spec()
        for foot in ('left_foot_collision', 'right_foot_collision'):
            geom = spec.geom(foot)
            geom.condim, geom.priority = 3, 1
        return spec

    @requires_model_fields('dof_frictionloss', 'dof_damping')
    def expand_bam_fields(env, env_ids):
        pass

    cfg.scene.entities = {'robot': EntityCfg(
        spec_fn=robot_spec,
        init_state=EntityCfg.InitialStateCfg(joint_pos=home, joint_vel={'.*': 0.0}),
        articulation=EntityArticulationInfoCfg(actuators=(actuator,), soft_joint_pos_limit_factor=0.9),
    )}
    cfg.scene.sensors = ()
    cfg.viewer.body_name = ROOT_BODY
    cfg.sim.mujoco.timestep = 0.005
    cfg.decimation = 4
    cfg.episode_length_s = 12.0
    cfg.seed = seed
    cfg.actions['joint_pos'].scale = {'.*': 1.0}
    cfg.events['expand_bam_fields'] = EventTermCfg(func=expand_bam_fields, mode='startup')
    feet = cfg.events['foot_friction'].params
    feet['asset_cfg'].geom_names = ('left_foot_collision', 'right_foot_collision')
    feet['ranges'] = (friction, friction) if friction is not None else (0.22, 0.45)
    cfg.events['base_com'].params['asset_cfg'].body_names = (ROOT_BODY,)
    cfg.events['base_com'].params['ranges'] = dict(enumerate([(-0.004, 0.004)] * 3))
    cfg.events['encoder_bias'].params['bias_range'] = (-0.004, 0.004)
    if train_push:
        from mjlab.envs.mdp.events import push_by_setting_velocity

        cfg.events['recovery_push'] = EventTermCfg(
            func=push_by_setting_velocity, mode='interval', interval_range_s=(1.1, 2.3),
            params={'velocity_range': {'x': (-0.08, 0.08), 'y': (-0.13, 0.13),
                                       'roll': (-0.35, 0.35)}})
    motion = cfg.commands['motion']
    motion.anchor_body_name = ROOT_BODY
    motion.body_names = TRACKED_BODIES
    motion.motion_file = files
    motion.sampling_mode = 'start' if evaluate else 'uniform'
    motion.pose_range = {} if evaluate else {'roll': (-0.04, 0.04), 'pitch': (-0.04, 0.04)}
    motion.velocity_range = {} if evaluate else {'x': (-0.025, 0.025), 'y': (-0.02, 0.02)}
    motion.joint_position_range = (0.0, 0.0) if evaluate else (-0.025, 0.025)
    cfg.terminations['anchor_pos'].params['threshold'] = 0.036
    cfg.terminations['anchor_ori'].params['threshold'] = 0.23
    return create_env(cfg, count, device)


def runner_config(steps: int):
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
    from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
    from supermimic.learners.wm_learner import WorldModelLearnerCfg

    return SuperMimicRunnerCfg(
        run_name='maixcam-microduck-basic', max_iterations=steps, log_interval=25,
        save_interval=max(1, steps - 1), buffer_size=300, history_length=2,
        actor_obs='proprio', sampling_mode='uniform', replay_ratio=2,
        dynamics_hidden_dims=(192, 192, 192), actor_hidden_dims=(192, 128, 96),
        critic_hidden_dims=(128, 96), latent_dim=24,
        wm=WorldModelLearnerCfg(batch_size=64, num_batches=1, horizon=5),
        policy=ActorCriticPolicyLearnerCfg(batch_size=64, horizon=10),
    )


def train(args, files, device):
    from supermimic.runners import supermimic_runner as upstream

    # Local-only artifacts; keep same learner/rollouts while bypassing W&B upload
    # and the periodic upstream ONNX exporter for this experiment.
    def save_snapshot(paths):
        if not args.residual:
            return
        run = Path(paths[0]).parent
        snapshots = run / 'snapshots'
        snapshots.mkdir(exist_ok=True)
        stage = snapshots / f'{len(list(snapshots.iterdir())) * cfg.save_interval:05d}'
        stage.mkdir()
        for path in paths:
            shutil.copy2(path, stage)
        shutil.copy2(run / 'experiment.json', stage)
        print(f'[INFO] Saved snapshot {stage}', flush=True)

    upstream.log_model_artifact = save_snapshot
    upstream.export_actor_as_onnx = lambda **_: []
    cfg = runner_config(args.steps)
    if args.residual:
        from residual_actor import StockPolicy, build_residual_actor

        if args.steps < 2 or (args.steps - 1) % args.save_every:
            raise ValueError('--steps minus one must be a positive multiple of --save-every')
        teacher_path = HERE.parents[2] / '04_预训练策略/velstand.onnx'
        with np.load(MOTION_SOURCE / 'walk_slow.npz', allow_pickle=False) as reference:
            StockPolicy(teacher_path).check_onnx_parity(teacher_path, reference['obs'][::11])
        cfg.save_interval = args.save_every
        cfg.policy.lr = 8e-5
        original = upstream.build_actor
        upstream.build_actor = lambda *params: build_residual_actor(
            original, *params, files, args.residual_limit)

    env = make_env(files, args.envs, args.seed, device, train_push=args.residual)
    class MicroDuckRunner(upstream.SuperMimicRunner):
        def _create_log_dir(self):
            run = Path(super()._create_log_dir())
            config = {**vars(args), 'reference_shas': [
                hashlib.sha256((MOTION_SOURCE / f'{name}.npz').read_bytes()).hexdigest()
                for name in args.clips
            ]}
            if args.residual:
                config['teacher_sha256'] = hashlib.sha256(teacher_path.read_bytes()).hexdigest()
            (run / 'experiment.json').write_text(json.dumps(config, indent=2, default=str), encoding='utf-8')
            return run

        def _init_policy(self):
            if args.architecture == '6.3A':
                from residual_actor import add_63a_reward

                add_63a_reward(self._representation)
            elif args.root_velocity_reward:
                from residual_actor import add_root_velocity_reward

                add_root_velocity_reward(self._representation)
            super()._init_policy()
            if args.resume:
                self._wm.load_bundle(torch.load(args.resume / 'world_model.pt', map_location=device,
                                                weights_only=False))
                self.policy_learner.actor.load_state_dict(torch.load(args.resume / 'actor.pt', map_location=device))
                self.policy_learner.critic.load_state_dict(torch.load(args.resume / 'critic.pt', map_location=device))
            if args.bc_steps:
                from teacher_warmstart import warmstart

                warmstart(self, args.bc_steps)

    runner = MicroDuckRunner(env, cfg, 'MicroDuck-MaixCAM-SuperMimic', None, device)
    runner.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'train', 'evaluate'))
    parser.add_argument('--clips', nargs='+', default=CLIPS)
    parser.add_argument('--envs', type=int, default=128)
    parser.add_argument('--steps', type=int, default=201)
    parser.add_argument('--seed', type=int, default=907)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--bc-steps', type=int, default=0)
    parser.add_argument('--teacher-baseline', action='store_true')
    parser.add_argument('--residual', action='store_true')
    parser.add_argument('--architecture', choices=('legacy', '6.3A'), default='legacy',
                        help='6.3A adds world-frame tracking during residual training only')
    parser.add_argument('--root-velocity-reward', action='store_true',
                        help='Penalize reference-relative local velocity error in residual rollouts')
    parser.add_argument('--residual-limit', type=float, default=0.045)
    parser.add_argument('--save-every', type=int, default=200)
    parser.add_argument('--resume', type=Path, help='Warm restart from actor, world model, and critic weights')
    parser.add_argument('--push-test', action='store_true')
    parser.add_argument('--push-speed', type=float, default=0.12)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.architecture == '6.3A' and (
            args.mode != 'train' or not args.residual or args.root_velocity_reward):
        parser.error('6.3A requires train --residual without --root-velocity-reward')
    if args.residual and args.bc_steps:
        parser.error('--bc-steps trains standalone imitation, not the residual')
    if args.root_velocity_reward and not args.residual:
        parser.error('--root-velocity-reward requires --residual')
    if args.residual_limit <= 0 or args.save_every <= 0 or args.push_speed <= 0:
        parser.error('residual limit, snapshot interval and push speed must be positive')
    clip_names = tuple(args.clips)
    reference_dir = HERE / 'references'
    if clip_names != CLIPS:
        reference_dir = reference_dir / '-'.join(clip_names)
    files = prepare_references(reference_dir, clip_names)
    if args.mode == 'prepare':
        return
    from supermimic.scripts.train_utils import setup_device

    torch.set_num_threads(2)
    device = setup_device(args.device)
    if args.mode == 'train':
        train(args, files, device)
    else:
        from evaluate_tracking import evaluate

        evaluate(args, files, device)


if __name__ == '__main__':
    main()
