"""Fixed-reference tracking benchmark in the MaixCAM MuJoCo model."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import torch


def yaw(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


def push_laterally(env, velocity):
    robot = env.scene['robot']
    quat = robot.data.root_link_quat_w
    heading = yaw(quat)
    vel = robot.data.root_link_vel_w.clone()
    vel[:, 0] -= velocity * torch.sin(heading)
    vel[:, 1] += velocity * torch.cos(heading)
    robot.write_root_link_velocity_to_sim(vel)


def evaluate(args, files, device):
    from experiment import HERE, make_env, runner_config
    from supermimic.runners.supermimic_runner import build_actor, build_world_model
    from supermimic.tasks.task_spec import build_actor_obs_td

    output = args.out or HERE / 'tracking_results.json'
    checkpoint = HERE.parents[2] / '04_预训练策略/velstand.onnx'
    residual = args.residual
    limit = args.residual_limit
    if not args.teacher_baseline:
        run = args.run or max(p.parent for p in Path('logs/MicroDuck-MaixCAM-SuperMimic').glob('*/actor.pt'))
        checkpoint = run if run.is_file() else run / 'actor.pt'
        config = checkpoint.parent / 'experiment.json'
        if config.is_file():
            meta = json.loads(config.read_text(encoding='utf-8'))
            residual = meta['residual']
            limit = meta['residual_limit']
    cfg = runner_config(args.steps)
    results = {}
    teacher = None
    if args.teacher_baseline:
        import onnxruntime as ort

        teacher_path = HERE.parents[2] / '04_预训练策略/velstand.onnx'
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        teacher = ort.InferenceSession(str(teacher_path), options, providers=['CPUExecutionProvider'])
        checkpoint = teacher_path
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    reference_hashes = {Path(filename).stem: hashlib.sha256(Path(filename).read_bytes()).hexdigest()
                        for filename in files}
    output.parent.mkdir(parents=True, exist_ok=True)
    for filename in files:
        clip = Path(filename).stem
        for friction in (0.27, 0.40):
            wrapper = make_env([filename], args.envs, args.seed, device,
                               evaluate=True, friction=friction)
            env = wrapper.unwrapped
            with torch.inference_mode():
                world = build_world_model(cfg, wrapper, device)
                if residual and teacher is None:
                    from residual_actor import build_residual_actor

                    actor = build_residual_actor(build_actor, cfg, world, device, [filename], limit)
                else:
                    actor = build_actor(cfg, world, device)
                if teacher is None:
                    actor.load_state_dict(torch.load(checkpoint, map_location=device))
                else:
                    manifest = json.loads((Path(filename).parent / 'manifest.json').read_text(encoding='utf-8'))
                    twist = next(item['teacher']['command'] for item in manifest['clips'] if item['clip'] == clip)
                    command_array = torch.zeros((args.envs, 13), device=device)
                    command_array[:, :3] = torch.tensor([twist['vx'], twist['vy'], twist['wz']], device=device)
                actor.eval()
                rep = world.representation
                motion = env.command_manager.get_term('motion')
                goal = next(t for t in actor.task_specs if t.name == 'motion')
                obs, _ = wrapper.reset()
                context = world.sim_context.read(env)
                previous = None
                failures = torch.zeros(args.envs, dtype=torch.bool, device=device)
                sample_counts = torch.zeros(args.envs, device=device)
                height_fail = torch.zeros_like(failures)
                tilt_fail = torch.zeros_like(failures)
                joint_square = torch.zeros_like(sample_counts)
                xy_square = torch.zeros_like(sample_counts)
                yaw_progress = torch.zeros_like(sample_counts)
                distance = torch.zeros_like(sample_counts)
                forward_progress = torch.zeros_like(sample_counts)
                cumulative_forward = torch.zeros_like(sample_counts)
                pitch_roll_peak = torch.zeros_like(sample_counts)
                stable_streak = torch.zeros_like(sample_counts)
                recovery_s = torch.full_like(sample_counts, -1)
                push_tick = round(1.2 / env.step_dt)
                signs = 1 - 2 * (torch.arange(args.envs, device=device) % 2)
                prior_yaw = None
                initial_xy = None
                initial_heading = None
                prior_xy = None
                # Stop one tick before the clip's terminal frame so the environment
                # cannot reset at normal completion and corrupt the final samples.
                ticks = motion.motion.time_step_total - 2
                for tick in range(ticks):
                    times = motion.time_steps.clone()
                    full = obs['full_state']
                    aux = rep.extract_aux_state(full)
                    sensor = rep.compute_actor_sensor(rep.represent(full), context,
                                                      aux_state=aux, sim_actor_obs=obs['actor'], noisy=False)
                    history = torch.stack((sensor if previous is None else previous, sensor), dim=1)
                    command = goal.extract_training_goal(motion.motion, times, aux)
                    if teacher is None:
                        action = actor(build_actor_obs_td({'motion': command}, history))
                    else:
                        teacher_obs = torch.cat((sensor[:, 3:6], sensor[:, :3], sensor[:, 6:], command_array), dim=-1)
                        action = torch.as_tensor(np.stack([
                            teacher.run(None, {teacher.get_inputs()[0].name: row[None]})[0][0]
                            for row in teacher_obs.cpu().numpy()
                        ]), device=device)
                    previous = sensor
                    joint_error = env.scene['robot'].data.joint_pos - motion.motion.joint_pos[times]
                    xy_error = full[:, :2] - motion.motion.root_pos_w[times, :2]
                    live = ~failures
                    robot = env.scene['robot'].data
                    quat = robot.root_link_quat_w
                    heading = yaw(quat)
                    if prior_yaw is None:
                        initial_xy = full[:, :2].clone()
                        initial_heading = torch.stack((heading.cos(), heading.sin()), dim=-1)
                    else:
                        step_yaw = heading - prior_yaw
                        yaw_progress += live * torch.atan2(step_yaw.sin(), step_yaw.cos())
                        step_forward = torch.stack((prior_yaw.cos(), prior_yaw.sin()), dim=-1)
                        cumulative_forward += live * ((full[:, :2] - prior_xy) * step_forward).sum(-1)
                    prior_yaw = heading
                    prior_xy = full[:, :2].clone()
                    distance = torch.where(live, (full[:, :2] - initial_xy).norm(dim=-1), distance)
                    forward_progress = torch.where(live, ((full[:, :2] - initial_xy) * initial_heading).sum(-1),
                                                   forward_progress)
                    sample_counts += live
                    joint_square += live * joint_error.square().mean(dim=-1)
                    xy_square += live * xy_error.square().sum(dim=-1)
                    if args.push_test and tick >= push_tick:
                        tilt = torch.acos((1 - 2 * quat[:, 1:3].square().sum(dim=-1)).clamp(-1, 1))
                        pitch_roll_peak = torch.maximum(pitch_roll_peak, live * tilt)
                        vel_error = robot.root_link_lin_vel_w - motion.motion.root_lin_vel_w[times]
                        lateral_error = -heading.sin() * vel_error[:, 0] + heading.cos() * vel_error[:, 1]
                        if tick > push_tick:
                            stable = live & (tilt < np.deg2rad(15)) & (lateral_error.abs() < 0.10)
                            stable_streak = torch.where(stable, stable_streak + 1, 0)
                            recovery_s = torch.where((stable_streak == 10) & (recovery_s < 0),
                                                     (tick - push_tick) * env.step_dt, recovery_s)
                        else:
                            push_laterally(env, signs * args.push_speed)
                    obs, _, done, _ = wrapper.step(action)
                    height_fail |= live & env.termination_manager.get_term('anchor_pos')
                    tilt_fail |= live & env.termination_manager.get_term('anchor_ori')
                    failures |= done.bool()
                    if bool(failures.all()):
                        break
                total = sample_counts.sum()
                yaw_deg = torch.rad2deg(yaw_progress)
                if clip == 'stand':
                    movement = (distance < 0.02) & (yaw_deg.abs() < 10)
                elif clip == 'walk_slow':
                    movement = forward_progress >= 0.20
                elif clip in ('turn_left', 'turn_right'):
                    turn_sign = 1 if clip == 'turn_left' else -1
                    movement = (turn_sign * yaw_deg >= 30) & (cumulative_forward >= 0.15)
                else:
                    movement = torch.ones_like(failures)
                passed = (~failures) & movement
                row = dict(trials=args.envs, completed=int((~failures).sum()),
                           motion_passed=int(passed.sum()),
                           duration_s=ticks * env.step_dt,
                           mean_tracked_s=float(sample_counts.mean() * env.step_dt),
                           joint_rmse_deg=float(torch.rad2deg((joint_square.sum() / total).sqrt())),
                           xy_rmse_cm=float(100 * (xy_square.sum() / total).sqrt()),
                           completed_mean_displacement_cm=float(100 * distance[~failures].mean())
                           if (~failures).any() else None,
                           completed_mean_forward_cm=float(100 * forward_progress[~failures].mean())
                           if (~failures).any() else None,
                           completed_mean_yaw_deg=float(yaw_deg[~failures].mean())
                           if (~failures).any() else None,
                           height_terminations=int(height_fail.sum()), tilt_terminations=int(tilt_fail.sum()),
                           errors_are_pre_failure=True)
                recovered = torch.zeros_like(passed)
                if args.push_test:
                    recovered = passed & (recovery_s > 0) & (recovery_s <= 1.5)
                    row.update(recovered=int(recovered.sum()),
                               recovery_time_s_mean=float(recovery_s[recovered].mean()) if recovered.any() else None,
                               peak_tilt_deg_mean=float(torch.rad2deg(pitch_roll_peak.mean())))
                row['trial_results'] = [
                    dict(completed=not failed, motion_passed=valid,
                         displacement_cm=100 * pos, forward_cm=100 * forward,
                         body_forward_cm=100 * body_forward, yaw_deg=angle,
                         recovery_s=recovery if recovery > 0 else None,
                         recovered=did_recover if args.push_test else None,
                         push_direction=int(direction) if args.push_test else None)
                    for failed, valid, pos, forward, body_forward, angle, recovery, did_recover, direction in zip(
                        failures.tolist(), passed.tolist(), distance.tolist(), forward_progress.tolist(),
                        cumulative_forward.tolist(), yaw_deg.tolist(), recovery_s.tolist(), recovered.tolist(),
                        signs.tolist(), strict=True)
                ]
                print(clip, friction, {key: value for key, value in row.items() if key != 'trial_results'})
                results[f'{clip}@{friction:.2f}'] = row
            wrapper.close()
            perturbation = (dict(start_s=1.2, body_lateral_speed_ms=args.push_speed, sign='alternating',
                                 max_recovery_s=1.5, consecutive_stable_ticks=10, tilt_limit_deg=15,
                                 lateral_velocity_error_limit_ms=0.10) if args.push_test else None)
            output.write_text(json.dumps(dict(checkpoint=str(checkpoint.resolve()), seed=args.seed,
                                              checkpoint_sha256=digest, reference_sha256=reference_hashes,
                                              residual=residual and teacher is None,
                                              perturbation=perturbation,
                                              criteria=dict(stand_max_drift_m=0.02, stand_max_yaw_deg=10,
                                                            walk_min_forward_m=0.20, turn_min_signed_yaw_deg=30,
                                                            turn_min_body_forward_m=0.15),
                                              tests=results),
                                         indent=2), encoding='utf-8')
