"""Initialise the upstream SuperMimic motion actor on stock policy traces."""
from __future__ import annotations

import numpy as np
import torch
from supermimic.tasks.task_spec import build_actor_obs_td


def warmstart(runner, steps: int):
    from experiment import MOTION_SOURCE

    motion = runner.motion
    actor = runner.policy_learner.actor
    device = runner.device
    tasks = [task for task in actor.task_specs if task.name == 'motion']
    assert len(tasks) == 1 and runner.cfg.history_length == 2
    task = tasks[0]
    inputs, targets = [], []
    start = 0
    for name, end in zip(motion.motion_names, motion.motion_ends.tolist(), strict=True):
        with np.load(MOTION_SOURCE / f'{name}.npz', allow_pickle=False) as recording:
            # run_policy records obs after the step, including the action just applied.
            recorded = torch.as_tensor(recording['obs'], dtype=torch.float32, device=device)
            action = torch.as_tensor(recording['action'], dtype=torch.float32, device=device)
        assert len(recorded) == end - start and action.shape[-1] == 14
        frames = torch.arange(start + 2, end, device=device)
        prev = frames - 1
        aux = torch.cat((motion.root_pos_w[prev], motion.root_quat_w[prev]), dim=-1)
        goal = task.extract_training_goal(motion, prev, aux)
        # Stock layout: IMU omega first, then gravity; SuperMimic reverses them.
        proprio = torch.cat((recorded[:, 3:6], recorded[:, :3], recorded[:, 6:48]), dim=-1)
        sensor_history = torch.stack((proprio[:-2], proprio[1:-1]), dim=1)
        inputs.append((goal, sensor_history))
        targets.append(action[2:])
        start = end
    goals = torch.cat([item[0] for item in inputs])
    history = torch.cat([item[1] for item in inputs])
    actions = torch.cat(targets)
    actor.train()
    opt = torch.optim.Adam(actor.parameters(), lr=0.001)
    with torch.no_grad():
        for _ in range(4):
            noised = runner._representation.add_proprio_noise(history)
            actor.update_normalization(build_actor_obs_td({'motion': goals}, noised))
    for iteration in range(steps):
        idx = torch.randint(len(actions), (128,), device=device)
        sensor_history = runner._representation.add_proprio_noise(history[idx])
        prediction = actor(build_actor_obs_td({'motion': goals[idx]}, sensor_history))
        loss = (prediction - actions[idx]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if iteration in (0, steps - 1):
            print(f'Teacher initialization {iteration + 1}/{steps}: action RMSE {loss.sqrt().item():.5f} rad')