"""SuperMimic residual around the frozen stock MicroDuck feedback policy."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class StockPolicy(nn.Module):
    def __init__(self, path: Path):
        super().__init__()
        import onnx
        from onnx.numpy_helper import to_array

        graph = onnx.load(str(path)).graph
        assert [n.op_type for n in graph.node] == ['Sub', 'Div', 'Gemm', 'Elu', 'Gemm', 'Elu', 'Gemm', 'Elu', 'Gemm']
        weights = {x.name: torch.from_numpy(to_array(x).copy()) for x in graph.initializer}
        self.register_buffer('mean', weights['obs_normalizer._mean'])
        self.register_buffer('divisor', weights['onnx::Div_24'])
        for index in (0, 2, 4, 6):
            self.register_buffer(f'weight_{index}', weights[f'mlp.{index}.weight'])
            self.register_buffer(f'bias_{index}', weights[f'mlp.{index}.bias'])

    def forward(self, sensor, twist):
        inputs = torch.cat((sensor[:, 3:6], sensor[:, :3], sensor[:, 6:],
                            twist, torch.zeros_like(sensor[:, :10])), dim=-1)
        # Keep the stock controller in FP32 during mixed-precision world rollouts.
        with torch.autocast(inputs.device.type, enabled=False):
            hidden = (inputs.float() - self.mean) / self.divisor
            hidden = F.elu(F.linear(hidden, self.weight_0, self.bias_0))
            hidden = F.elu(F.linear(hidden, self.weight_2, self.bias_2))
            hidden = F.elu(F.linear(hidden, self.weight_4, self.bias_4))
            return F.linear(hidden, self.weight_6, self.bias_6)

    @torch.no_grad()
    def check_onnx_parity(self, path, inputs):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        inputs = inputs[:, :61].copy().astype(np.float32)
        inputs[:, 51:] = 0
        recorded = torch.from_numpy(inputs)
        sensor = torch.cat((recorded[:, 3:6], recorded[:, :3], recorded[:, 6:48]), dim=-1)
        expected = np.concatenate([session.run(None, {'obs': row[None]})[0] for row in inputs])
        actual = self(sensor, recorded[:, 48:51])
        torch.testing.assert_close(actual, torch.from_numpy(expected), rtol=2e-5, atol=5e-6)
        print(f'[INFO] Frozen policy verified against ONNX for {len(inputs)} observations')


class ResidualActor(nn.Module):
    def __init__(self, core, teacher, limit):
        super().__init__()
        self.core = core
        self.teacher = teacher
        self.register_buffer('limit', torch.tensor(limit, dtype=torch.float32))
        self.last_penalty = 0.0
        # Exact stock controller at iteration zero.
        final = [layer for layer in core.decoder.modules() if isinstance(layer, nn.Linear)][-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    @property
    def task_specs(self):
        return self.core.task_specs

    def slot_ranges(self, size):
        return self.core.slot_ranges(size)

    @staticmethod
    def _without_twist(obs):
        return obs.copy().set('goal_motion', obs['goal_motion'][..., :-3])

    def update_normalization(self, obs):
        self.core.update_normalization(self._without_twist(obs))

    def forward(self, obs):
        twist = obs['goal_motion'][:, -3:]
        stock = self.teacher(obs['history'][:, -1], twist)
        correction = self.core(self._without_twist(obs)).float().tanh()
        self.last_penalty = 0.035 * correction.square().mean(dim=-1)
        return stock + self.limit * correction

    def auxiliary_loss(self):
        return self.core.auxiliary_loss() + self.last_penalty

    def auxiliary_stats(self):
        return self.core.auxiliary_stats()


def build_residual_actor(build_actor, cfg, world, device, files, limit):
    from experiment import HERE

    teacher_path = HERE.parents[2] / '04_预训练策略/velstand.onnx'
    teacher = StockPolicy(teacher_path)
    manifest = json.loads((Path(files[0]).parent / 'manifest.json').read_text(encoding='utf-8'))
    commands = {row['clip']: row['teacher']['command'] for row in manifest['clips']}
    core = build_actor(cfg, world, device)
    compute_goal = world.representation.compute_wm_goal
    command_table = None

    def compute_goal_with_twist(motion, times, aux_state):
        nonlocal command_table
        wm_goal, actor_goal = compute_goal(motion, times, aux_state)
        if command_table is None:
            command_table = torch.tensor(
                [[commands[name][key] for key in ('vx', 'vy', 'wz')] for name in motion.motion_names],
                device=times.device, dtype=actor_goal.dtype)
        indices = torch.searchsorted(motion.motion_ends, times.contiguous(), right=True)
        twist = command_table[indices.clamp(max=len(command_table) - 1)]
        return wm_goal, torch.cat((actor_goal, twist), dim=-1)

    world.representation.compute_wm_goal = compute_goal_with_twist
    return ResidualActor(core, teacher, limit).to(device)


def add_root_velocity_reward(representation):
    """Use the reference velocity in its own body frame, including during turns."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    base_reward = representation.compute_wm_reward_from_reference

    def reward(rep, aux, joints, action, previous, target_pos, target_quat, target_vel, target_ang):
        value = base_reward(rep, aux, joints, action, previous, target_pos, target_quat,
                            target_vel, target_ang)
        # GenCoord layout: z, gravity, linear velocity, angular velocity.
        ref_vel = quat_apply_inverse(target_quat[:, 0], target_vel[:, 0])
        ref_ang = quat_apply_inverse(target_quat[:, 0], target_ang[:, 0])
        planar_error = (rep[:, 4:6] - ref_vel[:, :2]) / 0.18
        yaw_error = (rep[:, 9] - ref_ang[:, 2]) / 1.5
        # Logarithmic penalties retain a gradient outside the tracking band.
        penalty = 0.32 * planar_error[:, 0].square().log1p()
        penalty += 0.85 * planar_error[:, 1].square().log1p()
        penalty += 0.25 * yaw_error.square().log1p()
        return value - representation.dt * penalty

    representation.compute_wm_reward_from_reference = reward


def add_63a_reward(representation):
    """Augment only imagined GenCoord rollouts. Preserve stock tracking and limits."""
    from mjlab.utils.lab_api.math import quat_apply
    from rewards_63a import imitation_cost

    base_reward = representation.compute_wm_reward_from_reference

    def reward(rep, aux, joints, action, previous, target_pos, target_quat, target_vel, target_ang):
        value = base_reward(rep, aux, joints, action, previous, target_pos, target_quat,
                            target_vel, target_ang)
        # GenCoord angular velocity is body-local; MotionLoader returns world-frame.
        yaw_world = quat_apply(aux[:, 3:7], rep[:, 7:10])[:, 2]
        cost = imitation_cost(aux, target_pos[:, 0], target_quat[:, 0],
                              yaw_world, target_ang[:, 0, 2])
        return value - representation.dt * cost

    representation.compute_wm_reward_from_reference = reward
