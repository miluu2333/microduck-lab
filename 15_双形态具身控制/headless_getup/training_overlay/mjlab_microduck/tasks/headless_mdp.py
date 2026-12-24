"""Observation, reset and helper terms for the ten-axis headless MicroDuck."""

from __future__ import annotations

import math

import torch
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab_microduck.tasks import mdp as duck_mdp

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

SPAWN_STAND = 0
SPAWN_SIT = 1
SPAWN_FACE_DOWN = 2
SPAWN_FACE_UP = 3
SPAWN_SIDE = 4
SPAWN_RANDOM = 5
SPAWN_CROUCH = 6

# Facing the robot, canonical leg order is left yaw/roll/pitch/knee/ankle then
# right yaw/roll/pitch/knee/ankle.  The deployment vector places four removed
# neck/head slots at [5:9], hence the headless -> deployment remap below.
LEGS_TO_DEPLOY = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)


def _pad_to_deploy(values: torch.Tensor) -> torch.Tensor:
    """(N, 10) leg values -> (N, 14) deployment layout, head slots zero."""
    out = values.new_zeros((values.shape[0], 14))
    out[:, [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]] = values
    return out


def joint_pos_padded(
    env: ManagerBasedRlEnv,
    biased: bool = False,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Actor joint_pos_rel in the fixed 14-slot compatible layout."""
    asset: Entity = env.scene[asset_cfg.name]
    assert asset.data.default_joint_pos is not None
    jnt_ids = asset_cfg.joint_ids
    joint_pos = asset.data.joint_pos_biased if biased else asset.data.joint_pos
    rel = joint_pos[:, jnt_ids] - asset.data.default_joint_pos[:, jnt_ids]
    return _pad_to_deploy(rel)


def joint_vel_padded(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Actor joint_vel_rel in the fixed 14-slot compatible layout."""
    asset: Entity = env.scene[asset_cfg.name]
    assert asset.data.default_joint_vel is not None
    jnt_ids = asset_cfg.joint_ids
    rel = asset.data.joint_vel[:, jnt_ids] - asset.data.default_joint_vel[:, jnt_ids]
    return _pad_to_deploy(rel)


def last_action_padded(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Last policy action in the fixed 14-slot deployment layout."""
    return _pad_to_deploy(env.action_manager.action)


def zero_command(env: ManagerBasedRlEnv, dim: int = 13) -> torch.Tensor:
    """Zero twist(3), head(4), body(6) command slots; deployment sends zeros."""
    return torch.zeros((env.num_envs, dim), device=env.device)


def _yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [torch.cos(yaw * 0.5), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw * 0.5)],
        dim=1,
    )


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(1)
    bw, bx, by, bz = b.unbind(1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=1,
    )


def _random_quat(num: int, device: torch.device) -> torch.Tensor:
    """Uniform random orientation on SO(3), wxyz order."""
    u1, u2, u3 = torch.rand((3, num), device=device).unbind(0)
    s1, s2 = torch.sqrt(1.0 - u1), torch.sqrt(u1)
    a, b = s2 * torch.cos(2.0 * math.pi * u3), s2 * torch.sin(2.0 * math.pi * u3)
    c, d = s1 * torch.sin(2.0 * math.pi * u2), s1 * torch.cos(2.0 * math.pi * u2)
    return torch.stack([a, b, c, d], dim=1)


def set_random_headless_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    # Probabilities (normalised inside; zero disables the mode).
    standing_prob: float = 0.25,
    sitting_prob: float = 0.20,
    face_down_prob: float = 0.15,
    face_up_prob: float = 0.10,
    side_prob: float = 0.10,
    random_prob: float = 0.10,
    crouch_prob: float = 0.10,
    # Heights in metres above the local terrain origin.
    standing_z_min: float = 0.110,
    standing_z_max: float = 0.125,
    sitting_z_min: float = 0.052,
    sitting_z_max: float = 0.082,
    prone_z_min: float = 0.050,
    prone_z_max: float = 0.085,
    random_z_min: float = 0.080,
    random_z_max: float = 0.115,
    random_tilt_min_deg: float = 0.0,
    random_tilt_max_deg: float = 180.0,
    random_uniform_joint_prob: float = 1.0,
    crouch_z_high: float = 0.108,
    crouch_z_low: float = 0.068,
    crouch_z_noise: float = 0.004,
    crouch_depth_power: float = 1.5,
    # Posture noise.
    sitting_joint_noise_std: float = 0.15,
    standing_joint_noise_std: float = 0.035,
    prone_joint_noise_std: float = 0.22,
    prone_uniform_joint_prob: float = 0.40,
    random_joint_margin: float = 0.15,
    sitting_tilt_max: float = math.radians(10.0),
    face_up_roll_max: float = math.radians(90.0),
    back_tilt_min_deg: float = 90.0,
    back_tilt_max_deg: float = 90.0,
    side_roll_min_deg: float = 78.0,
    side_roll_max_deg: float = 102.0,
    tilt_z_min: float = 0.050,
    tilt_z_max: float = 0.090,
    side_yaw_free: bool = True,
    standing_joint_overrides: dict[int, float] | None = None,
    sitting_joint_overrides: dict[int, float] | None = None,
    crouch_joint_overrides: dict[int, float] | None = None,
):
    """Reset to standing, sitting, crouch, face-down/up, side or arbitrary pose.

    This extends the upstream four-way ground-state reset with side-lying and
    uniformly random SO(3)+joint postures.  Probabilities are curriculum knobs:
    easy standing/sitting states first, hard face-up and arbitrary states later.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.int32)
    num = len(env_ids)
    device = env.device

    probs = torch.tensor(
        [standing_prob, sitting_prob, face_down_prob, face_up_prob, side_prob, random_prob, crouch_prob],
        device=device,
        dtype=torch.float32,
    )
    if probs.sum() <= 0:
        raise ValueError("at least one headless spawn probability must be positive")
    cdf = torch.cumsum(probs / probs.sum(), dim=0)
    mode = torch.searchsorted(cdf, torch.rand(num, device=device), right=False).clamp_max(6)
    if not hasattr(env, "_headless_spawn_modes"):
        env._headless_spawn_modes = torch.full((env.num_envs,), -1, dtype=torch.long, device=device)
    env._headless_spawn_modes[env_ids.long()] = mode

    asset: Entity = env.scene[asset_cfg.name]
    data = env.sim.data
    servo_ids = duck_mdp._servo_joint_ids(env, asset)
    joint_cols = torch.tensor([7 + int(j) for j in servo_ids], dtype=torch.long, device=device)

    yaw = torch.rand(num, device=device) * (2.0 * math.pi) - math.pi
    q_yaw = _yaw_quat(yaw)
    s = 2.0 ** -0.5
    # Same face-down/up convention as upstream: +90 pitch = face-down, -90 = back.
    face_down = torch.stack([s * q_yaw[:, 0], -s * q_yaw[:, 3], s * q_yaw[:, 0], s * q_yaw[:, 3]], dim=1)
    back_theta = torch.deg2rad(
        torch.rand(num, device=device) * (back_tilt_max_deg - back_tilt_min_deg)
        + back_tilt_min_deg
    )
    bc, bs = torch.cos(back_theta * 0.5), torch.sin(back_theta * 0.5)
    q_back = torch.stack([bc, torch.zeros_like(bc), -bs, torch.zeros_like(bc)], dim=1)
    face_up = _quat_mul(q_yaw, q_back)
    if face_up_roll_max > 0:
        theta = (torch.rand(num, device=device) * 2 - 1) * face_up_roll_max
        ct, st = torch.cos(theta * 0.5), torch.sin(theta * 0.5)
        w, x, y, z = face_up.unbind(1)
        face_up = torch.stack([w * ct - z * st, x * ct + y * st, y * ct - x * st, w * st + z * ct], dim=1)
    # Left/right side: yaw followed by a roll about body X.
    sign = torch.where(torch.rand(num, device=device) < 0.5, -1.0, 1.0)
    side_angle = torch.deg2rad(
        torch.rand(num, device=device) * (side_roll_max_deg - side_roll_min_deg)
        + side_roll_min_deg
    )
    roll = sign * side_angle
    q_roll = torch.stack(
        [torch.cos(roll * 0.5), torch.sin(roll * 0.5), torch.zeros_like(roll), torch.zeros_like(roll)], dim=1
    )
    side = _quat_mul(q_yaw, q_roll) if side_yaw_free else q_roll
    # Tilt-curriculum random bucket.  0 deg = upright, 180 deg = inverted via
    # an arbitrary horizontal axis; at 180 deg with random yaw this spans the
    # same ground orientations as the uniform SO(3) sampler, but during
    # training we can grow the tilt envelope gradually (75 -> 110 -> 150 -> 180)
    # so the policy does not have to discover a back-to-front flip from scratch.
    tilt = torch.deg2rad(
        torch.rand(num, device=device) * (random_tilt_max_deg - random_tilt_min_deg)
        + random_tilt_min_deg
    )
    axis_phi = torch.rand(num, device=device) * (2.0 * math.pi)
    st, ct = torch.sin(tilt * 0.5), torch.cos(tilt * 0.5)
    q_tilt = torch.stack(
        [ct, st * torch.cos(axis_phi), st * torch.sin(axis_phi), torch.zeros_like(ct)], dim=1
    )
    random_q = _quat_mul(q_yaw, q_tilt)

    # Upright sitting / standing tilt.
    pitch = (torch.rand(num, device=device) * 2 - 1) * sitting_tilt_max
    roll_t = (torch.rand(num, device=device) * 2 - 1) * sitting_tilt_max
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    cr, sr = torch.cos(roll_t * 0.5), torch.sin(roll_t * 0.5)
    q_y = _yaw_quat(yaw)
    q_p = torch.stack([cp, torch.zeros_like(cp), sp, torch.zeros_like(cp)], dim=1)
    q_r = torch.stack([cr, sr, torch.zeros_like(cr), torch.zeros_like(cr)], dim=1)
    upright = _quat_mul(_quat_mul(q_y, q_p), q_r)

    new_quat = torch.empty((num, 4), device=device)
    new_quat[:] = face_down
    new_quat[mode == SPAWN_FACE_UP] = face_up[mode == SPAWN_FACE_UP]
    new_quat[mode == SPAWN_SIDE] = side[mode == SPAWN_SIDE]
    new_quat[mode == SPAWN_RANDOM] = random_q[mode == SPAWN_RANDOM]
    up_mask = (mode == SPAWN_STAND) | (mode == SPAWN_SIT) | (mode == SPAWN_CROUCH)
    new_quat[up_mask] = upright[up_mask]

    def uni(lo, hi):
        return torch.rand(num, device=device) * (hi - lo) + lo

    z = uni(prone_z_min, prone_z_max)
    z = torch.where(mode == SPAWN_STAND, uni(standing_z_min, standing_z_max), z)
    z = torch.where((mode == SPAWN_SIT) | (mode == SPAWN_CROUCH), uni(sitting_z_min, sitting_z_max), z)
    z = torch.where(mode == SPAWN_RANDOM, uni(random_z_min, random_z_max), z)
    z = torch.where((mode == SPAWN_FACE_UP) | (mode == SPAWN_SIDE), uni(tilt_z_min, tilt_z_max), z)

    data.qpos[env_ids.long(), 2] = z
    data.qpos[env_ids.long(), 3:7] = new_quat
    data.qvel[env_ids.long(), :6] = 0.0

    ncols = len(joint_cols)
    # All joints start from the event-provided HOME pose for this reset.
    q_current = data.qpos[env_ids.long().unsqueeze(1), joint_cols.unsqueeze(0)].clone()
    jrange = torch.as_tensor(asset.data.joint_pos_limits, device=device, dtype=torch.float32)
    while jrange.ndim > 2:
        jrange = jrange[0]
    if jrange.ndim == 1:
        jrange = jrange.reshape(ncols, 2)
    jlo = jrange[:, 0].unsqueeze(0).expand(num, -1)
    jhi = jrange[:, 1].unsqueeze(0).expand(num, -1)
    margin = (jhi - jlo) * random_joint_margin * 0.5
    q_uniform = torch.rand((num, ncols), device=device) * (jhi - jlo - 2 * margin) + jlo + margin

    # Standing reference (+0.4 hip_pitch, -0.4 ankle from HOME).  This is the
    # zero-depth end of the crouch reverse curriculum too; interpolating from
    # the original HOME instead would put the shallow-crouch bucket on a
    # statically unstable posture and teach it to fall.
    standing_base = q_current.clone()
    if standing_joint_overrides:
        for idx, angle in standing_joint_overrides.items():
            standing_base[:, idx] = angle
    q_current[mode == SPAWN_STAND] = standing_base[mode == SPAWN_STAND]
    # Standing: reference + small Gaussian noise.
    if standing_joint_noise_std > 0:
        noise = torch.randn((num, ncols), device=device) * standing_joint_noise_std
        q_current[mode == SPAWN_STAND] += noise[mode == SPAWN_STAND]
        q_current = torch.maximum(torch.minimum(q_current, jhi), jlo)

    # Sitting: canonical bent pose plus noise.
    if sitting_joint_overrides:
        sit_mask = mode == SPAWN_SIT
        if sit_mask.any():
            for idx, angle in sitting_joint_overrides.items():
                q_current[sit_mask, idx] = angle
            if sitting_joint_noise_std > 0:
                q_current[sit_mask] += torch.randn((int(sit_mask.sum()), ncols), device=device) * sitting_joint_noise_std
            q_current = torch.maximum(torch.minimum(q_current, jhi), jlo)

    # Crouch: interpolation standing equilibrium -> deep crouch anchor by depth.
    if crouch_joint_overrides:
        crouch_mask = mode == SPAWN_CROUCH
        if crouch_mask.any():
            anchor = standing_base.clone()
            for idx, angle in crouch_joint_overrides.items():
                anchor[:, idx] = angle
            depth = (torch.rand(num, device=device) ** crouch_depth_power).unsqueeze(1)
            blend = torch.where(crouch_mask.unsqueeze(1), depth, torch.zeros_like(depth))
            q_current = q_current * (1 - blend) + anchor * blend
            if sitting_joint_noise_std > 0:
                q_current += (
                    torch.randn((num, ncols), device=device)
                    * sitting_joint_noise_std
                    * 0.5
                    * crouch_mask.unsqueeze(1)
                )
            q_current = torch.maximum(torch.minimum(q_current, jhi), jlo)
            # A shallow knee bend stays near the standing equilibrium height; a
            # deep crouch lowers the trunk.  The old blend used a random sitting
            # z for both ends, which could spawn a shallow crouch already on
            # the floor and prevented this reverse-curriculum bucket from
            # teaching the last mile to stand.
            z_c = (1 - depth.squeeze(1)) * crouch_z_high + depth.squeeze(1) * crouch_z_low
            z_c = z_c + (torch.rand(num, device=device) * 2 - 1) * crouch_z_noise
            data.qpos[env_ids.long(), 2] = torch.where(crouch_mask, z_c, data.qpos[env_ids.long(), 2])

    # Prone/side: either folded HOME + moderate noise or many-joint random posture.
    prone_mask = (mode == SPAWN_FACE_DOWN) | (mode == SPAWN_FACE_UP) | (mode == SPAWN_SIDE)
    uniform_mask = prone_mask & (torch.rand(num, device=device) < prone_uniform_joint_prob)
    noisy_mask = prone_mask & ~uniform_mask
    if prone_joint_noise_std > 0 and noisy_mask.any():
        q_current[noisy_mask] += torch.randn((int(noisy_mask.sum()), ncols), device=device) * prone_joint_noise_std
        q_current = torch.maximum(torch.minimum(q_current, jhi), jlo)
    q_current[uniform_mask] = q_uniform[uniform_mask]

    # Random bucket: tilt-curriculum orientation and a mixture of compact and
    # fully uniform joint posture.
    random_mask = mode == SPAWN_RANDOM
    uniform_random_mask = random_mask & (torch.rand(num, device=device) < random_uniform_joint_prob)
    noisy_random_mask = random_mask & ~uniform_random_mask
    if prone_joint_noise_std > 0 and noisy_random_mask.any():
        q_current[noisy_random_mask] += (
            torch.randn((int(noisy_random_mask.sum()), ncols), device=device) * prone_joint_noise_std
        )
        q_current = torch.maximum(torch.minimum(q_current, jhi), jlo)
    q_current[uniform_random_mask] = q_uniform[uniform_random_mask]

    data.qpos[env_ids.long().unsqueeze(1), joint_cols.unsqueeze(0)] = q_current
    data.qvel[env_ids.long(), 6:] = 0.0


# SIT pose from upstream SITTING_JOINT_OVERRIDES, remapped to ten joints.
SITTING_JOINT_OVERRIDES = {
    1: 0.0, 2: -0.4079, 3: 1.35, 4: 0.0,
    6: 0.0, 7: 0.4079, 8: -1.35, 9: 0.0,
}
CROUCH_JOINT_OVERRIDES = {
    # Deep symmetric squat found by fixed-target native BAM scans on the R6
    # model: offset (hip_pitch +1.105, knee +0.493, ankle -0.612) from HOME,
    # mirrored.  Fixed-target equilibrium: z=79 mm, tilt 0.1 deg.  Together
    # with the +0.4/-0.4 balanced stance this traces a stable upright path
    # (linear interpolation of targets stays upright at every tested depth).
    2: 0.6471, 3: 0.4881, 4: -0.1590,
    7: -0.6471, 8: -0.4881, 9: 0.1590,
}
