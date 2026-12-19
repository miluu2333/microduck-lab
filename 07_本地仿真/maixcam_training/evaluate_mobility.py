"""Measure flat speed, turns, slopes and clean jumps using held-out surface presets."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.utils.torch import configure_torch_backends

from train_mobility import SEED, STAND_Z, WarmStartRunner, jump_targets, make_cfg, runner_cfg


@dataclass(frozen=True)
class Scenario:
    name: str
    friction: float
    slope: float = 0.0
    vx: float = 0.0
    yaw: float = 0.0


def scenarios(jump):
    if jump:
        return [Scenario(f'jump_mu{mu:.2f}', mu) for mu in (0.18, 0.30, 0.45)]
    return [Scenario('stand', 0.30)] + [
        Scenario(f'flat_{speed:.2f}', 0.30, vx=speed)
        for speed in (0.20, 0.30, 0.40, 0.50, 0.60)
    ] + [
        Scenario('slippery_0.40', 0.18, vx=0.40),
        Scenario('flat_left', 0.30, vx=0.32, yaw=0.60),
        Scenario('flat_right', 0.30, vx=0.32, yaw=-0.60),
        Scenario('flat_fast_left', 0.30, vx=0.45, yaw=0.60),
        Scenario('flat_fast_right', 0.30, vx=0.45, yaw=-0.60),
    ] + [
        Scenario(f'uphill_{angle:02d}_mu{mu:.2f}', mu, angle, 0.20)
        for angle, mu in ((8, 0.30), (12, 0.30), (16, 0.30), (20, 0.30),
                          (20, 0.45), (25, 0.30), (25, 0.50))
    ] + [
        Scenario('ramp_left', 0.30, 12, 0.16, 0.35),
        Scenario('ramp_right', 0.30, 12, 0.16, -0.35),
    ]


def verify_surface(env):
    data = env.sim.data
    plane = env.mobility_plane_id
    normal = data.geom_xmat[:, plane].reshape(-1, 3, 3)[:, :, 2]
    expected = torch.stack((-torch.sin(env.mobility_slope), torch.zeros_like(env.mobility_slope),
                            torch.cos(env.mobility_slope)), dim=1)
    torch.testing.assert_close(normal, expected, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(data.geom_xpos[:, plane], env.scene.env_origins, atol=2e-6, rtol=1e-5)
    contacts = data.contact
    pairs = contacts.geom[:]
    on_plane = (pairs == plane).any(dim=1)
    on_feet = torch.isin(pairs, torch.as_tensor(env.mobility_feet_ids, device=env.device)).any(dim=1)
    valid = torch.arange(pairs.shape[0], device=env.device) < data.nacon.reshape(-1)[0]
    mask = on_plane & on_feet & valid
    ids = contacts.worldid[mask].long()
    friction = contacts.friction[mask, :2]
    torch.testing.assert_close(friction, env.mobility_friction[ids, None].expand_as(friction), atol=2e-6, rtol=1e-5)
    return torch.bincount(ids, minlength=env.num_envs) > 0


def measure(env, wrapper, actor, cases, trials, seed, jump):
    env.seed(seed)
    wrapper.reset()
    twist = env.command_manager.get_term('twist')
    body = env.command_manager.get_term('body_pose')
    head = env.command_manager.get_term('head_pose')
    robot = env.scene['robot']
    env_ids = torch.arange(env.num_envs, device=env.device)
    full_cmd = torch.tensor([[s.vx, 0., s.yaw] for s in cases], device=env.device).repeat_interleave(trials, dim=0)
    for term in (twist, body, head):
        term.time_left.fill_(10000)
    failed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    verified = torch.zeros_like(failed)
    buffer = []
    site_ids, _ = robot.find_sites(('left_foot', 'right_foot'), preserve_order=True)
    ticks = 167 if jump else 275
    for tick in range(ticks):
        # The gait target ramps in 0.6 s. On an incline the turn lasts 2 s, so the
        # measurement stays within the uphill traverse rather than circling down.
        gain = min(1., max(0., (tick - 15) / 30))
        twist.vel_command_b[:] = full_cmd * gain
        twist.vel_command_b[env.mobility_slope > 0.01, 2] *= tick < 150
        twist.is_standing_env.fill_(False)
        twist.is_heading_env.fill_(False)
        twist.is_world_env.fill_(False)
        body.command.zero_()
        if jump:
            time = torch.full_like(env_ids, tick * env.step_dt, dtype=torch.float32)
            body.command[:, 2], body.command[:, 5] = jump_targets(time)
        head.command.zero_()
        obs = env.observation_manager.compute_group('actor')
        assert obs.shape == (env.num_envs, 61)
        actions = actor.mlp(actor.obs_normalizer(obs))
        assert actions.shape == (env.num_envs, 14)
        _, _, done, _ = wrapper.step(actions)
        failed |= done.bool()
        if tick % 5 == 1:
            verified |= verify_surface(env)
        p = robot.data.root_link_pos_w - env.scene.env_origins
        height = p[:, 2] - p[:, 0] * torch.tan(env.mobility_slope)
        feet = env.scene['feet_ground_contact'].data.found.reshape(env.num_envs, 2) > 0
        foot_v = robot.data.site_lin_vel_w[:, site_ids]
        normal = torch.stack((-torch.sin(env.mobility_slope), torch.zeros_like(height),
                              torch.cos(env.mobility_slope)), dim=1)
        tangential = foot_v - (foot_v * normal[:, None]).sum(dim=2, keepdim=True) * normal[:, None]
        slip = (torch.linalg.vector_norm(tangential, dim=2) * feet).sum(dim=1) / feet.sum(dim=1).clamp_min(1)
        buffer.append(torch.stack((p[:, 0], p[:, 1], height, robot.data.root_link_lin_vel_b[:, 0],
                                   robot.data.root_link_ang_vel_w[:, 2], feet[:, 0], feet[:, 1],
                                   failed, slip, -robot.data.projected_gravity_b[:, 2]), dim=1))
    results = summarize(torch.stack(buffer).cpu().numpy(), cases, trials, jump, env.step_dt)
    for row, observed in zip(results, verified.reshape(-1, trials).sum(dim=1).cpu().tolist(), strict=True):
        row['contact_friction_verified_trials'] = observed
        assert observed > 0, row['name']
    return results


def max_flight(air, dt):
    current = np.zeros(air.shape[1], dtype=int)
    maximum = current.copy()
    for frame in air:
        current = np.where(frame, current + 1, 0)
        maximum = np.maximum(maximum, current)
    return maximum * dt


def summarize(history, cases, trials, jump, dt):
    results = []
    for index, case in enumerate(cases):
        sample = history[:, index*trials:(index+1)*trials, :]
        feet = sample[:, :, 5:7].astype(bool)
        no_fall = sample[-1, :, 7] == 0
        upright = (sample[20:, :, 9] > 0.86).mean(axis=0) >= 0.95
        stable = no_fall & upright
        row = {**asdict(case), 'trials': trials, 'no_fall': int(no_fall.sum()), 'stable': int(stable.sum())}
        if jump:
            start_z = sample[12:24, :, 2].mean(axis=0)
            jump_window = slice(64, 81)
            flight = max_flight(~feet[jump_window].any(axis=2), dt)
            rise = sample[jump_window, :, 2].max(axis=0) - start_z
            recovered = np.abs(sample[-15:, :, 2].mean(axis=0) - start_z) <= 0.012
            dual = feet[-15:].all(axis=2).mean(axis=0) >= 0.60
            drift = np.linalg.norm(sample[-1, :, :2] - sample[16, :, :2], axis=1)
            passed = stable & recovered & dual & (flight >= 0.04) & (rise >= 0.010) & (drift < 0.08)
            row.update(passed=int(passed.sum()), flight_ms=float(np.median(flight) * 1000),
                       rise_mm=float(np.median(rise) * 1000), recoveries=int((stable & recovered & dual).sum()),
                       valid_takeoffs=int(((flight >= 0.04) & (rise >= 0.010)).sum()))
        else:
            end = 150 if case.slope and case.yaw else 240
            win = slice(55, end)
            speed = sample[win, :, 3].mean(axis=0)
            yaw = sample[win, :, 4].mean(axis=0)
            world_uphill = (sample[end - 1, :, 0] - sample[55, :, 0]) / ((end - 1 - 55) * dt)
            foot_window = feet[win]
            switches = (foot_window[1:] & ~foot_window[:-1]).sum(axis=0)
            alternating_feet = (switches >= 2).all(axis=1)
            flight = max_flight(~foot_window.any(axis=2), dt)
            air_frames = (~foot_window.any(axis=2)).mean(axis=0)
            slip = sample[win, :, 8].mean(axis=0)
            passed = stable & (np.abs(yaw - case.yaw) <= (0.22 if case.yaw else 0.18))
            if case.vx:
                passed &= (speed >= 0.75 * case.vx) & (speed <= 1.35 * case.vx) & alternating_feet
            else:
                passed &= np.abs(speed) < 0.04
            if case.slope:
                passed &= world_uphill >= case.vx * (0.45 if case.yaw else 0.65)
            row.update(passed=int(passed.sum()), body_vx_mps=float(np.median(speed)),
                       yaw_radps=float(np.median(yaw)), uphill_vx_mps=float(np.median(world_uphill)),
                       feet_alternating=int(alternating_feet.sum()), stance_slip_mps=float(np.median(slip)),
                       aerial_percent=float(np.median(air_frames) * 100), max_aerial_ms=float(np.median(flight) * 1000))
            if passed.any():
                row['passing_speed_mps'] = float(np.median(speed[passed]))
        results.append(row)
    return results


def export(runner, env, checkpoint, path, jump):
    runner.export_policy_to_onnx(str(path.parent), path.name)
    metadata = get_base_metadata(env, run_path=str(checkpoint))
    metadata.update(microduck_control_hz='50', microduck_skill='jump' if jump else 'gait')
    if jump:
        metadata['microduck_jump_trigger'] = 'twist=0, head_pose=0; body_pose[2] and body_pose[5] = jump_targets(time_s) in train_mobility.py'
    attach_metadata_to_onnx(str(path), metadata)
    actual = {p.key: p.value for p in onnx.load(str(path)).metadata_props}
    seed = {p.key: p.value for p in onnx.load(str(SEED)).metadata_props}
    for key in ('joint_names', 'default_joint_pos', 'command_names', 'observation_names', 'action_scale'):
        assert actual[key] == seed[key], key
    model = onnxruntime.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    assert model.get_inputs()[0].shape == [1, 61] and model.get_outputs()[0].shape == [1, 14]
    probe = torch.randn(1, 61, device=env.device) * 0.04
    actor = runner.alg.actor
    expected = actor.mlp(actor.obs_normalizer(probe)).cpu().numpy()
    got = model.run(None, {model.get_inputs()[0].name: probe.cpu().numpy()})[0]
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=2e-6)
    return float(np.abs(got - expected).max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--jump', action='store_true')
    parser.add_argument('--trials', type=int, default=8)
    parser.add_argument('--seed', type=int, default=903)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--export', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    configure_torch_backends()
    cases = scenarios(args.jump)
    cfg = make_cfg(play=True, jump=args.jump,
                   profile=[(s.slope, s.friction) for s in cases for _ in range(args.trials)])
    cfg.seed = args.seed
    cfg.scene.num_envs = len(cases) * args.trials
    env = ManagerBasedRlEnv(cfg, device='cuda:0')
    agent = runner_cfg(args.jump)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = WarmStartRunner(wrapper, asdict(agent), device='cuda:0')
    report = {'control_hz': 50, 'seed': args.seed, 'evaluations': {}}
    with torch.inference_mode():
        for checkpoint in args.checkpoints:
            actor = runner.alg.actor
            if checkpoint.suffix == '.onnx':
                runner.import_onnx_actor(checkpoint)
            else:
                state = torch.load(checkpoint, map_location=env.device, weights_only=False)
                actor.load_state_dict(state['actor_state_dict'])
            actor.eval()
            results = measure(env, wrapper, actor, cases, args.trials, args.seed, args.jump)
            report['evaluations'][str(checkpoint)] = results
            for row in results:
                print(checkpoint.name, row, flush=True)
            args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
        if args.export:
            report['onnx_export_max_abs_error'] = export(runner, env, checkpoint, args.export, args.jump)
            args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    env.close()


if __name__ == '__main__':
    main()
