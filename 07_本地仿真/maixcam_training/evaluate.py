"""Evaluate deterministic stand / left / right / squat-rise on the same 50 Hz sim."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.utils.torch import configure_torch_backends
from train_maixcam import SEED, SQUAT_DELTA, WarmStartRunner, make_cfg, runner_cfg

SCENARIOS = ['stand', 'left', 'right', 'squat_then_rise']
TRIALS = 12


def evaluate(env, wrapper, policy, seed, record=False):
    env.seed(seed)
    wrapper.reset()
    twist = env.command_manager.get_term('twist')
    body = env.command_manager.get_term('body_pose')
    head = env.command_manager.get_term('head_pose')
    for term in (twist, body, head):
        term.time_left.fill_(10000)
    robot = env.scene['robot']
    device = env.device
    failed = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
    history = []
    frames = []
    state = env.sim.data
    for tick in range(400):
        yaw = twist.vel_command_b
        yaw.zero_()
        yaw[TRIALS:2*TRIALS, 2] = 0.6 if 50 <= tick < 300 else 0
        yaw[2*TRIALS:3*TRIALS, 2] = -0.6 if 50 <= tick < 300 else 0
        target = twist.height_target
        target.zero_()
        if 75 <= tick < 230:
            target[3*TRIALS:] = SQUAT_DELTA
        twist.is_standing_env.fill_(False)
        twist.is_world_env.fill_(False)
        head.command.zero_()
        # The step computes body_pose for the next observation, with the same
        # slew rate as training. Rebuild the current observation after setting twist.
        obs = env.observation_manager.compute_group('actor')
        assert obs.shape == (env.num_envs, 61)
        actions = policy(obs)
        assert actions.shape == (env.num_envs, 14)
        _, _, done, _ = wrapper.step(actions)
        failed |= done.bool()
        if record and tick % 2 == 0:
            chosen = [0, TRIALS, 2*TRIALS, 3*TRIALS]
            frames.append(state.qpos[chosen].clone())
        position = robot.data.root_link_pos_w - env.scene.env_origins
        heading = robot.data.heading_w
        tilted = (robot.data.projected_gravity_b[:, 2] > -0.9063)
        feet = env.scene['feet_ground_contact'].data.found
        history.append(torch.cat((position, heading[:, None], tilted[:, None],
                                  (feet > 0).view(env.num_envs, 2), failed[:, None]), dim=1))
    trajectory = torch.stack(history).cpu().numpy()
    heading = np.unwrap(trajectory[:, :, 3], axis=0)
    rows = []
    for index, scenario in enumerate(SCENARIOS):
        sel = slice(index * TRIALS, (index+1) * TRIALS)
        trial = trajectory[:, sel]
        stayed_up = trial[-1, :, 7] == 0
        start = np.mean(trial[40:70, :, 2], axis=0)
        low = np.mean(trial[165:225, :, 2], axis=0)
        end = np.mean(trial[345:395, :, 2], axis=0)
        displacement = np.linalg.norm(trial[-1, :, :2] - trial[39, :, :2], axis=-1)
        yaw_change = np.degrees(heading[299, sel] - heading[49, sel])
        dual = trial[165:225, :, 5:7].all(axis=2).mean(axis=0)
        upright_fraction = 1 - trial[40:, :, 4].mean(axis=0)
        stable = stayed_up & (upright_fraction >= 0.95)
        if scenario == 'stand':
            passed = stable & (displacement < 0.05) & (np.abs(yaw_change) < 12)
        elif scenario == 'left':
            passed = stable & (yaw_change > 75) & (displacement < 0.15)
        elif scenario == 'right':
            passed = stable & (yaw_change < -75) & (displacement < 0.15)
        else:
            down = (start - low >= 0.014) & (dual >= 0.8)
            up = np.abs(end - start) <= 0.01
            passed = stable & down & up
        rows.append(dict(scenario=scenario, trials=TRIALS, passed=int(passed.sum()),
                         finished_without_fall=int(stayed_up.sum()),
                         yaw_deg=float(np.median(yaw_change)), drift_cm=float(np.median(displacement) * 100),
                         stand_height_mm=float(np.median(start) * 1000),
                         squat_drop_mm=float(np.median(start-low) * 1000),
                         final_height_error_mm=float(np.median(np.abs(end-start)) * 1000),
                         dual_support_fraction=float(np.median(dual)),
                         down_passed=int((stable & down).sum()) if scenario == 'squat_then_rise' else None,
                         rise_passed=int((stable & down & up).sum()) if scenario == 'squat_then_rise' else None))
    return rows, (torch.stack(frames).cpu().numpy() if frames else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--export', type=Path)
    parser.add_argument('--trajectory', type=Path)
    parser.add_argument('--seed', type=int, default=903)
    args = parser.parse_args()
    torch.set_num_threads(2)
    configure_torch_backends()
    cfg = make_cfg(play=True)
    cfg.scene.num_envs = len(SCENARIOS) * TRIALS
    cfg.seed = args.seed
    env = ManagerBasedRlEnv(cfg, device='cuda:0')
    agent = runner_cfg()
    wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = WarmStartRunner(wrapper, asdict(agent), device='cuda:0')
    report = {}
    with torch.inference_mode():
        for file in args.checkpoint:
            if file.suffix == '.onnx':
                runner.import_onnx_actor(file)
            else:
                saved = torch.load(file, map_location=env.device, weights_only=False)
                runner.alg.actor.load_state_dict(saved['actor_state_dict'])
            actor = runner.alg.actor
            actor.eval()
            recording = args.trajectory is not None and file == args.checkpoint[-1]
            rows, frames = evaluate(env, wrapper, lambda obs: actor.mlp(actor.obs_normalizer(obs)), args.seed, recording)
            if recording:
                np.save(args.trajectory, frames)
            report[str(file)] = rows
            for row in rows:
                print(file.name, row, flush=True)
        if args.export:
            file = args.checkpoint[-1]
            runner.export_policy_to_onnx(str(args.export.parent), args.export.name)
            metadata = get_base_metadata(env, run_path=str(file))
            metadata['microduck_control_hz'] = '50'
            metadata['microduck_squat_command'] = 'body_pose[2]=-0.025 m, twist=0, slew at most 0.0007 m per tick; rise=body_pose[2] ramp to 0'
            attach_metadata_to_onnx(str(args.export), metadata)
            teacher_metadata = {p.key: p.value for p in onnx.load(str(SEED)).metadata_props}
            export_metadata = {p.key: p.value for p in onnx.load(str(args.export)).metadata_props}
            for key in ('joint_names', 'default_joint_pos', 'command_names', 'observation_names', 'action_scale'):
                assert export_metadata[key] == teacher_metadata[key], (key, export_metadata[key], teacher_metadata[key])
            model = onnxruntime.InferenceSession(str(args.export), providers=['CPUExecutionProvider'])
            assert model.get_inputs()[0].shape == [1, 61] and model.get_outputs()[0].shape == [1, 14]
            probe = torch.randn(1, 61, device='cuda:0') * 0.04
            ref = actor.mlp(actor.obs_normalizer(probe)).cpu().numpy()
            got = model.run(None, {model.get_inputs()[0].name: probe.cpu().numpy()})[0]
            np.testing.assert_allclose(got, ref, rtol=1e-4, atol=2e-6)
            report['onnx_export_max_abs_error'] = float(np.max(np.abs(got-ref)))
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    env.close()


if __name__ == '__main__':
    main()
