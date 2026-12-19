"""GPU rollouts on the original track. Ordered gates are required for a lap."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from evaluate_mobility import export
from train_unity_track import TrackRunner, lap, make_cfg, runner_cfg


def cases(segments_only=False):
    segments = (('straight', 27, 0), ('ring_entry', 2, 3), ('ring_a', 3, 4),
                ('ring_exit', 4, 5), ('ring_b', 9, 10), ('ramp', 26, 27))
    rows = [(name, 0.30, start, stop, speed) for name, start, stop in segments
            for speed in (0.22, 0.34, 0.46)]
    rows += [('ramp', mu, 26, 27, speed) for mu in (0.22, 0.42) for speed in (0.20, 0.30)]
    if segments_only:
        return rows
    rows += [('lap', 0.30, 0, 0, speed) for speed in (0.22, 0.34, 0.46)]
    return rows


@torch.inference_mode()
def run(env, wrapper, actor, rows, repeat):
    env.seed(1239)
    wrapper.reset()
    device = env.device
    route = lap()['route']
    cp = lap()['checkpoint_indices']
    step = np.linalg.norm(np.roll(route[:, :2], -1, axis=0) - route[:, :2], axis=1)
    distance = torch.as_tensor(np.r_[0., step.cumsum()], dtype=torch.float32, device=device)
    desired_ticks = 625 if all(row[0] != "lap" for row in rows) else 18000
    count = len(route)
    labels = [s[0] for s in rows for _ in range(repeat)]
    start_id = torch.tensor([r[2] for r in rows], device=device).repeat_interleave(repeat)
    stop_id = torch.tensor([r[3] for r in rows], device=device).repeat_interleave(repeat)
    start = env.track_cp[start_id]
    stop = env.track_cp[stop_id]
    total = distance[stop] - distance[start]
    total = torch.where(stop <= start, total + distance[-1], total)
    maximum = torch.zeros(len(labels), device=device)
    progress = torch.zeros_like(maximum)
    prev = start.clone()
    finished = torch.zeros_like(maximum, dtype=torch.bool)
    failed = torch.zeros_like(finished)
    ticks = torch.zeros_like(maximum)
    road_error = torch.zeros_like(maximum)
    speed = torch.zeros_like(maximum)
    peak = torch.zeros_like(maximum)
    next_gate = (start_id + 1) % len(cp)
    gates = torch.zeros_like(next_gate)
    gate_progress = distance[env.track_cp[next_gate]] - distance[start]
    gate_progress = torch.where(gate_progress < 0, gate_progress + distance[-1], gate_progress)
    min_gates = torch.where(stop_id == start_id, len(cp), (stop_id-start_id) % len(cp))
    robot = env.scene['robot']
    feet = env.scene['feet_ground_contact']
    stance = torch.zeros_like(maximum)
    last_gain = torch.zeros_like(maximum)
    for _ in range(desired_ticks):
        active = ~(failed | finished)
        if not active.any():
            break
        obs = env.observation_manager.compute_group('actor')
        action = actor.mlp(actor.obs_normalizer(obs))
        _, _, done, _ = wrapper.step(action)
        ticks += active
        failed |= active & done.bool()
        live = active & ~done.bool()
        idx = env.track_index
        delta = distance[idx] - distance[prev]
        delta = (delta + distance[-1] / 2) % distance[-1] - distance[-1] / 2
        progress += live * delta
        improving = progress > maximum + 0.04
        last_gain = torch.where(improving, ticks, last_gain)
        maximum = torch.where(improving, progress, maximum)
        prev = idx.clone()
        gate = live & (progress >= gate_progress - .016) & (gates < min_gates)
        gates += gate
        next_gate = (next_gate + gate.long()) % len(cp)
        gate_dist = distance[env.track_cp[next_gate]] - distance[start]
        gate_dist = torch.where(gate_dist <= 0, gate_dist + distance[-1], gate_dist)
        gate_progress = torch.where(gate, gate_dist, gate_progress)
        finished |= live & (progress >= total - .016) & (gates == min_gates)
        road_error += env.track_weights * live
        forward = robot.data.root_link_lin_vel_b[:, 0]
        speed += forward * live
        peak = torch.maximum(peak, torch.where(live, forward, 0))
        stance += live & (feet.data.found.reshape(env.num_envs, 2) > 0).any(dim=1)
        failed |= (ticks - last_gain > 400) & ~finished
        failed |= (ticks >= 625) & (min_gates < len(cp)) & ~finished
    result = []
    values = torch.stack((maximum, gates.float(), finished.float(), ticks, road_error / ticks.clamp_min(1),
                          speed / ticks.clamp_min(1), peak, stance / ticks.clamp_min(1)), dim=1).cpu().numpy()
    for i, (section, mu, start, stop, target) in enumerate(rows):
        dist, passed_gates, ok, elapsed, error, moving, peak_speed, contact = values[i*repeat:(i+1)*repeat].T
        summaries = dict(section=section, friction=mu, from_gate=start, to_gate=stop, target_mps=target,
                         trials=repeat, completed=int(ok.sum()), median_progress_m=float(np.median(dist)),
                         max_gates=int(passed_gates.max()), median_forward_mps=float(np.median(moving)),
                         median_peak_mps=float(np.median(peak_speed)), median_path_error_m=float(np.median(error)),
                         foot_contact_fraction=float(np.median(contact)))
        if ok.any():
            summaries['complete_speed_mps'] = float(np.median(dist[ok > 0] / (elapsed[ok > 0] * env.step_dt)))
        result.append(summaries)
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('checkpoints', nargs='+', type=Path)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--export', type=Path)
    cli.add_argument('--segments-only', action='store_true')
    cli.add_argument('--section', action='append', choices=('straight','ring_entry','ring_a','ring_exit','ring_b','ramp','lap'))
    cli.add_argument('--trials', default=3, type=int)
    args = cli.parse_args()
    torch.set_num_threads(2)
    configure_torch_backends()
    rows = cases(args.segments_only)
    if args.section:
        rows = [row for row in rows if row[0] in args.section]
    if not rows:
        cli.error("No matching evaluation sections")
    profile = [(mu, start, target) for _, mu, start, _, target in rows for _ in range(args.trials)]
    cfg = make_cfg(play=True, profile=profile)
    cfg.scene.num_envs = len(profile)
    cfg.seed = 1239
    env = ManagerBasedRlEnv(cfg, device='cuda:0')
    agent = runner_cfg()
    wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = TrackRunner(wrapper, asdict(agent), device=env.device)
    results = {}
    with torch.inference_mode():
        for checkpoint in args.checkpoints:
            state = torch.load(checkpoint, map_location=env.device, weights_only=False)
            actor = runner.alg.actor
            actor.load_state_dict(state['actor_state_dict'])
            actor.eval()
            results[checkpoint.name] = run(env, wrapper, actor, rows, args.trials)
            for row in results[checkpoint.name]:
                print(checkpoint.name, row, flush=True)
            args.out.write_text(json.dumps(results, indent=2), encoding='utf-8')
        if args.export:
            results['onnx_export_max_abs_error'] = export(runner, env, checkpoint, args.export, False)
            args.out.write_text(json.dumps(results, indent=2), encoding='utf-8')
    env.close()


if __name__ == '__main__':
    main()
