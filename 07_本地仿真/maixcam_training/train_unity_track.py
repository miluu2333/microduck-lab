"""Unity track0 in mjlab. Gait observations/actions stay compatible with MaixCAM."""
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.tasks.registry import register_mjlab_task
from mjlab.utils.lab_api.math import quat_from_euler_xyz

from train_mobility import FRICTION, FEET, MobilityRunner, MobilityTwistCfg, MobilityTwist, ROOT, STAND_Z, make_cfg as mobility_cfg, runner_cfg

TASK = 'Mjlab-MicroDuck-MaixCAM-Unity-Track0'


@lru_cache(maxsize=1)
def lap():
    with np.load(ROOT / 'unity_track/unity_track0_lap.npz') as data:
        return dict(data)


def add_track(spec):
    data = lap()
    terrain = spec.body('terrain')
    spec.delete(next(geom for geom in terrain.geoms if geom.type == mujoco.mjtGeom.mjGEOM_PLANE))
    # Resample the 1 cm source raster onto a 2 cm collision grid. A visual texture preserves
    # the white lane independently from the load-bearing floor and ramp.
    height = data['height'][::2, ::2]
    ny, nx = height.shape
    extent = 2 * data['step'] * np.array([nx - 1, ny - 1])
    center = data['origin'] + 0.5 * extent
    hfield = spec.add_hfield(name='unity_track0_height', nrow=ny, ncol=nx,
                            size=[*map(float, extent / 2), 0.16, 0.06],
                            userdata=(height / 0.16).ravel().tolist())
    texture = spec.add_texture(name='unity_track0_white_road', type=mujoco.mjtTexture.mjTEXTURE_2D,
                               width=data['road'].shape[1], height=data['road'].shape[0])
    rgb = np.where(data['road'][..., None], np.array([239, 239, 239], dtype=np.uint8),
                   np.array([42, 45, 65], dtype=np.uint8))
    texture.data = np.flipud(rgb).tobytes()
    material = spec.add_material(name='unity_track0_surface')
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
    terrain.add_geom(name='unity_track0_height', type=mujoco.mjtGeom.mjGEOM_HFIELD,
                     hfieldname=hfield.name, material=material.name, pos=(*map(float, center), 0.0),
                     friction=(0.3, 0.005, 0.0001))


@requires_model_fields('geom_friction')
def setup_track(env, env_ids, *, profile):
    device = env.device
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=device)
    data = lap()
    env.track_route = torch.tensor(data['route'], device=device, dtype=torch.float32)
    env.track_cp = torch.tensor(data['checkpoint_indices'], device=device)
    env.track_origin = torch.tensor(data['origin'], device=device, dtype=torch.float32)
    env.track_step = float(data['step'])
    env.track_height = torch.as_tensor(data['height'], device=device)
    env.track_road = torch.as_tensor(data['road'], device=device)
    env.track_index = torch.zeros(env.num_envs, device=device, dtype=torch.long)
    env.track_advance = torch.zeros(env.num_envs, device=device)
    env.track_weights = torch.zeros(env.num_envs, device=device)
    env.track_target = torch.zeros(env.num_envs, device=device)
    if profile is None:
        mu = torch.empty(env.num_envs, device=device).uniform_(*FRICTION)
        env.track_spawn = None
    else:
        cfg = torch.as_tensor(profile, device=device, dtype=torch.float32)
        mu = cfg[:, 0]
        env.track_spawn = cfg[:, 1].long()
        env.track_target[:] = cfg[:, 2]
    env.track_mu = mu
    model = env.sim.mj_model
    name = lambda i: (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or '').split('/')[-1]
    friction_ids = [i for i in range(model.ngeom) if name(i) in (*FEET, 'unity_track0_height')]
    assert len(friction_ids) == 3, friction_ids
    env.sim.model.geom_friction[env_ids[:, None], friction_ids, 0] = mu[env_ids, None]


def track_reset(env, env_ids, *, play):
    route = env.track_route
    if env.track_spawn is None:
        spawn = torch.randint(len(route), (len(env_ids),), device=env.device)
        # Oversample the genuine ramp and the circular sections.
        special = torch.rand(len(env_ids), device=env.device)
        offset = torch.rand(len(env_ids), device=env.device) * 0.85 + 0.04
        groups = torch.tensor((3, 9, 18, 26, 26, 26), device=env.device)
        pick = groups[torch.randint(len(groups), (len(env_ids),), device=env.device)]
        lo = env.track_cp[pick]
        hi = env.track_cp[pick + 1]
        spawn = torch.where(special < 0.55, lo + (offset * (hi-lo)).long(), spawn)
        ceiling = min(0.55, 0.31 + 0.00015 * env.common_step_counter)
        env.track_target[env_ids] = torch.empty(len(env_ids), device=env.device).uniform_(0.17, ceiling)
    else:
        spawn = env.track_cp[env.track_spawn[env_ids]]
    env.track_index[env_ids] = spawn
    env.track_advance[env_ids] = 0
    env.track_weights[env_ids] = 0
    robot = env.scene['robot']
    state = robot.data.default_root_state[env_ids].clone()
    state[:, :3] += route[spawn]
    state[:, 2] += STAND_Z + torch.empty(len(env_ids), device=env.device).uniform_(0.002, 0.006)
    front, back = route[(spawn + 5) % len(route)], route[(spawn - 5) % len(route)]
    direction = front - back
    yaw = torch.atan2(direction[:, 1], direction[:, 0])
    pitch = -torch.atan2(direction[:, 2], torch.linalg.vector_norm(direction[:, :2], dim=1))
    if not play:
        yaw += torch.empty_like(yaw).uniform_(-0.1, 0.1)
    state[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(yaw), pitch, yaw)
    robot.write_root_link_pose_to_sim(state[:, :7], env_ids=env_ids)
    robot.write_root_link_velocity_to_sim(state[:, 7:13], env_ids=env_ids)


def track_cells(env):
    pos = env.scene['robot'].data.root_link_pos_w
    ix = ((pos[:, :2] - env.track_origin) / env.track_step).round().long()
    ny, nx = env.track_road.shape
    return ix[:, 1].clamp(0, ny-1), ix[:, 0].clamp(0, nx-1)


def off_track(env):
    return ~env.track_road[track_cells(env)] & (env.episode_length_buf > 10)


def progress_reward(env):
    return (env.track_advance / 0.45).clamp(-1, 1) - env.track_weights.clamp_max(0.30) * 3


class TrackTwist(MobilityTwist):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.window = torch.arange(-7, 8, device=self.device)

    def _resample_command(self, env_ids):
        self.vel_command_b[env_ids] = 0
        self.is_heading_env[env_ids] = False
        self.is_standing_env[env_ids] = False
        self.is_world_env[env_ids] = False

    def _update_command(self):
        env = self._env
        route = env.track_route
        pos = env.scene['robot'].data.root_link_pos_w[:, :2]
        window = (env.track_index[:, None] + self.window) % len(route)
        sq = (route[window, :2] - pos[:, None]).square().sum(dim=2)
        nearest = sq.argmin(dim=1)
        idx = window.gather(1, nearest[:, None]).squeeze(1)
        env.track_weights[:] = sq.gather(1, nearest[:, None]).squeeze(1).sqrt()
        env.track_advance[:] = self.window[nearest] * 0.011 / env.step_dt
        env.track_index[:] = idx
        stride = (13 + 43 * env.track_target).long()
        aim = route[(idx + stride) % len(route), :2] - pos
        yaw = env.scene['robot'].data.heading_w
        dx = torch.cos(yaw) * aim[:, 0] + torch.sin(yaw) * aim[:, 1]
        dy = -torch.sin(yaw) * aim[:, 0] + torch.cos(yaw) * aim[:, 1]
        curvature = 2 * dy / aim.square().sum(dim=1).clamp_min(0.023)
        grade = (route[(idx + 14) % len(route), 2] - route[(idx - 9) % len(route), 2]).abs() / 0.24
        speed = torch.minimum(env.track_target, 0.67 / curvature.abs().clamp_min(0.1))
        speed = torch.minimum(speed, torch.where(grade > 0.075, 0.21, 0.65))
        speed = torch.where(dx < 0.015, speed * 0.38, speed)
        speed *= (env.episode_length_buf * env.step_dt / 0.65).clamp(0.03, 1)
        self.vel_command_b[:, 0] = speed
        self.vel_command_b[:, 1] = 0
        self.vel_command_b[:, 2] = (curvature * speed).clamp(-0.95, 0.95)


@dataclass(kw_only=True)
class TrackTwistCfg(MobilityTwistCfg):
    def build(self, env):
        return TrackTwist(self, env)


def make_cfg(*, play=False, profile=None):
    cfg = mobility_cfg(play=play)
    cfg.episode_length_s = 360 if play else 12
    cfg.scene.env_spacing = 0.0
    cfg.sim.nconmax = 160
    cfg.sim.njmax = 600
    cfg.scene.spec_fn = add_track
    cfg.events['pla_surface'] = EventTermCfg(func=setup_track, mode='startup', params={'profile': profile})
    cfg.events['reset_base'] = EventTermCfg(func=track_reset, mode='reset', params={'play': play})
    cfg.commands['twist'] = TrackTwistCfg(**vars(cfg.commands['twist']))
    cfg.terminations.pop('out_of_terrain_bounds', None)
    cfg.terminations['off_track'] = TerminationTermCfg(func=off_track)
    cfg.rewards['track_progress'] = RewardTermCfg(func=progress_reward, weight=1.4)
    return cfg


class TrackRunner(MobilityRunner):
    def learn(self, *args, **kwargs):
        checkpoint = os.getenv('MICRODUCK_TRACK_INIT')
        if checkpoint and not getattr(self, '_checkpoint_loaded', False):
            saved = torch.load(Path(checkpoint), map_location=self.device, weights_only=False)
            self.alg.actor.load_state_dict(saved['actor_state_dict'])
            self.alg.actor.obs_normalizer.until = 1
            self.alg.actor.distribution.std_param.data.fill_(0.09)
            self._checkpoint_loaded = True
            print(f'[Track0] initialized actor from {checkpoint}', flush=True)
        return super().learn(*args, **kwargs)


if __name__ == '__main__':
    agent = runner_cfg()
    agent.experiment_name = 'microduck_maixcam_unity_track0'
    agent.algorithm.learning_rate = 1.5e-4
    agent.algorithm.schedule = 'fixed'
    register_mjlab_task(TASK, make_cfg(), make_cfg(play=True), agent, TrackRunner)
    from mjlab.scripts.train import main
    main()
