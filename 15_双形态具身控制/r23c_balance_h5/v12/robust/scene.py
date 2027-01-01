"""MJLab 1.3 adapter. Keep V12's robot and proprioception, own the reset and wrench."""

from __future__ import annotations

import math

import mujoco as mj
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg
from mjlab_microduck.tasks import mdp

from v12 import all_terrain_mud_task as terrain

from .base import r23c_limits
from .protocol import COM, DT, FRICTION, STREAMS


def contact_setup(spec):
    # Limit only this compiled simulation. Keep the checked-in V12 and R23C models intact.
    limits = r23c_limits()
    for joint in spec.joints:
        name = joint.name.rsplit("/", 1)[-1]
        if name in limits:
            joint.range = limits.pop(name)
    if limits:
        raise RuntimeError(f"unresolved joint limits {limits}")
    # The stock global softener also overwrites mud solref. Keep it on dry tiles only.
    # Equal priorities combine friction using max(mu_foot, mu_terrain). Wet ground
    # must outrank the priority-1 feet, or the sampled lower coefficient disappears.
    wet = 0
    for g in spec.body("terrain").geoms:
        if g.priority == 1 and g.friction[0] < 0.6:
            g.priority = 2
            g.condim = 3
            wet += 1
        else:
            g.solref = [0.04, 1.0]
            g.solimp = [0.85, 0.95, 0.001, 0.5, 2.0]
    if wet != terrain.NUM_ROWS:
        raise RuntimeError(f"mud identification failed: {wet} tiles")


def set_origin(env, env_ids):
    p = env.case
    t = env.scene.terrain
    allowed = getattr(env, "allowed_tiles", None)
    if allowed is not None and not set(zip(p.rows, p.cols, strict=True)) <= allowed:
        raise RuntimeError("attempt to reset on an uncompiled terrain tile")
    if len(env_ids) != env.num_envs:
        raise RuntimeError("unexpected partial reset in fixed-length protocol")
    t.terrain_types[:] = torch.as_tensor(p.cols, device=env.device)
    t.terrain_levels[:] = torch.as_tensor(p.rows, device=env.device)
    t.env_origins[:] = torch.as_tensor(env.surface.origins(p), device=env.device)


def start_pose(env, env_ids):
    p = env.case
    states = env.sim.data.qpos
    spread = (0.25, 0.48, 0.72, 0.87)[p.level]
    if p.task == "rise":
        ids = env_ids[torch.as_tensor(p.random_joints, device=env.device)]
        if len(ids):
            mdp.randomize_servo_joints_uniform(env, ids, range_frac=spread)
        states[:, 3:7] = torch.as_tensor(p.start_q, device=env.device)
    env.sim.data.qvel[:] = 0
    # Only at reset. The lowest collision hull, rather than the free joint, is
    # placed over the local ground, including on a side or upside down.
    q = states.cpu().numpy().copy()
    if hasattr(env, "assembly"):
        from .r23c import screen_joints

        screen_joints(env.surface, q, p, spread)
    env.surface.clearance(q, env.scene.env_origins.cpu().numpy())
    states[:] = torch.as_tensor(q, device=env.device)


def build_config(num_envs, level, split, robot="v12", *, light=False):
    if robot not in ("v12", "r23c"):
        raise ValueError(robot)
    if not 1 <= num_envs <= 16:
        raise ValueError("only 1..16 worlds allowed")
    cfg = terrain.make_v12_allterrain_mud_env_cfg(play=False)
    cfg.scene.num_envs = num_envs
    cfg.seed = STREAMS[split]
    cfg.scene.terrain.terrain_generator.seed = cfg.seed
    cfg.scene.spec_fn = contact_setup
    cfg.auto_reset = False
    cfg.sim.contact_sensor_maxmatch = 192
    cfg.episode_length_s = 10000
    cfg.curriculum.clear()  # explicitly staged below, no inherited PPO counters
    cfg.terminations = {"time_out": cfg.terminations["time_out"]}
    # Rewards are computed in driver.py. Keep only impact / stall penalties from V12.
    keep = {"servo_impact", "head_impact", "trunk_impact", "servo_stall", "servo_acc_spike"}
    cfg.rewards = {k: v for k, v in cfg.rewards.items() if k in keep}
    cfg.metrics.clear()
    for k in (
        "v12_random_terrain",
        "v12_mud_drag",
        "random_prone_init",
        "push_robot",
        "topple_push",
    ):
        cfg.events.pop(k, None)
    cfg.events["reset_base"].params["pose_range"].update(x=(0.0, 0.0), y=(0.0, 0.0))
    cfg.events.pop("base_com", None)  # use one reset-based trunk offset, no duplicate startup shift
    cfg.events["encoder_bias"].mode = "reset"
    foot = cfg.events["foot_friction"]
    foot.mode = "reset"
    foot.params.update(ranges=FRICTION[level], shared_random=True)
    for term, dx in zip(("randomize_com", "randomize_head_com"), COM[level]):
        cfg.events[term].params["ranges"] = (-dx, dx)
    cfg.events = {
        "place_on_surface": EventTermCfg(func=set_origin, mode="reset"),
        **cfg.events,
        "prepare_pose": EventTermCfg(func=start_pose, mode="reset"),
    }
    for c in cfg.commands.values():
        c.resampling_time_range = (1.0e6, 1.0e6)
    if robot == "r23c":
        from .r23c import install

        return install(cfg, light=light)
    return cfg


class Surface:
    """Static ray casts for initializing and auditing actual local relief, kept off the actor."""

    def __init__(self, env):
        self.model = m = env.sim.mj_model
        self.data = mj.MjData(m)
        self.orig = env.scene.terrain.terrain_origins.cpu().numpy().copy()
        assert self.orig.shape[:2] == (terrain.NUM_ROWS, len(terrain.TERRAIN_ORDER))
        self.geom_id = np.empty(1, dtype=np.int32)
        self.terrain_body = m.body("terrain").id
        coll = (m.geom_contype | m.geom_conaffinity) != 0
        self.gids = np.where(
            (m.geom_bodyid != self.terrain_body) & (m.body_weldid[m.geom_bodyid] != 0) & coll
        )[0]
        if not len(self.gids):
            raise RuntimeError("robot collision shapes missing")
        self.feet = [i for i in self.gids if (m.geom(i).name or "").endswith("_foot_collision")]
        if len(self.feet) != 2 or np.any(m.geom_priority[self.feet] != 1):
            raise RuntimeError("check V12 foot priority and names")
        self.corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * 3)).reshape(3, -1).T
        self.local = {}
        for i in self.gids:
            if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[i]
                a = m.mesh_vertadr[mid]
                self.local[i] = m.mesh_vert[a : a + m.mesh_vertnum[mid]].astype(float)
            else:
                self.local[i] = m.geom_aabb[i, :3] + self.corners * m.geom_aabb[i, 3:]
        mj.mj_forward(m, self.data)

    def height(self, x, y):
        dist = mj.mj_ray(
            self.model,
            self.data,
            np.array([x, y, 2.0]),
            np.array([0.0, 0.0, -1.0]),
            None,
            1,
            -1,
            self.geom_id,
        )
        if dist < 0 or self.model.geom_bodyid[self.geom_id[0]] != self.terrain_body:
            raise RuntimeError(f"ray missed terrain {x}, {y}")
        return 2.0 - dist

    def origins(self, p):
        centers = self.orig[p.rows, p.cols].copy()
        centers[:, :2] += p.offset
        self.stats = []
        # Put the CPU diagnostic robot away from all sampling rays.
        self.data.qpos[:3] = (0.0, 0.0, -5.0)
        mj.mj_forward(self.model, self.data)
        for i, (x, y, _) in enumerate(centers):
            z = self.height(x, y)
            g = self.geom_id[0]
            wet = p.cols[i] == terrain.MUD_COLUMN
            if wet != bool(self.model.geom_priority[g] == 2):
                raise RuntimeError(f"incorrect mud tile at {x}, {y}")
            points = [
                self.height(x + dx, y + dy) for dx in (-0.06, 0.0, 0.06) for dy in (-0.06, 0.0, 0.06)
            ]
            centers[i, 2] = z
            self.stats.append(
                {
                    "ground_z": float(z),
                    "relief_mm": float(np.ptp(points) * 1000),
                    "ground_mu": float(self.model.geom_friction[g, 0]),
                    "ground_priority": int(self.model.geom_priority[g]),
                }
            )
        return centers

    def clearance(self, q, origins):
        m, d = self.model, self.data
        for i, row in enumerate(q):
            row[2] = origins[i, 2] + 0.38
            d.qpos[:] = row
            mj.mj_forward(m, d)
            lowest = min(
                d.geom_xpos[g, 2] + (verts @ d.geom_xmat[g, 6:9]).min()
                for g, verts in self.local.items()
            )
            row[2] += origins[i, 2] + 0.005 - lowest
            # On ledges the highest supporting triangle may differ from the centre.
            z0 = float(row[2])
            # A foot can hit the vertical riser first, giving a tiny horizontal
            # penetration even where the next tread is several cm higher.
            for attempt in range(32):
                d.qpos[:] = row
                mj.mj_forward(m, d)
                depths = [float(c.dist) for c in d.contact if self.terrain_body in m.geom_bodyid[c.geom]]
                if not depths or min(depths) >= -0.0001:
                    break
                row[2] += min(0.01, 0.003 - min(depths))
                if row[2] - z0 > 0.10:
                    raise RuntimeError(f"terrain relief out of range at {i}: {origins[i]}")
            else:
                raise RuntimeError(f"initial terrain penetration at {i}: {origins[i]}")
            self.stats[i]["start_lift_mm"] = 1000 * float(row[2] - z0)
            self.stats[i]["start_gap_adjustments"] = attempt
        return q[:, 2]


class TileColumn:
    """Preserve MJLab's curriculum draw order, including draws on discarded tiles."""

    def __init__(self, source, retained, counts):
        self.source = source
        self.proportion = source.proportion
        self.flat_patch_sampling = source.flat_patch_sampling
        self.size = source.size
        self.retained = retained
        self.counts = counts

    def function(self, difficulty, spec, rng):
        # With curriculum, [0,1) difficulty and four rows, each draw identifies
        # its row unambiguously. The original factory sees its original RNG.
        row = min(terrain.NUM_ROWS - 1, int(terrain.NUM_ROWS * difficulty))
        self.source.size = self.size
        if row in self.retained:
            return self.source.function(difficulty, spec, rng)
        scratch = mj.MjSpec()
        scratch.worldbody.add_body(name="terrain")
        output = self.source.function(difficulty, scratch, rng)
        self.counts["removed"] += len(scratch.geoms)
        # Preserve even the unused slots in terrain_origins. Never train on one.
        output.geometries = []
        return output


def select_tiles(generator, tiles, counts):
    nrows, ncols = terrain.NUM_ROWS, len(terrain.TERRAIN_ORDER)
    if not tiles or any(not (0 <= i < nrows and 0 <= j < ncols) for i, j in tiles):
        raise ValueError("invalid terrain subset")
    if (
        not generator.curriculum
        or generator.num_rows != nrows
        or tuple(generator.sub_terrains) != terrain.TERRAIN_ORDER
        or tuple(generator.difficulty_range) != (0.0, 1.0)
        or generator.color_scheme != "height"
    ):
        raise ValueError("compact scenes require the R23C curriculum grid")
    for col, (name, source) in enumerate(generator.sub_terrains.items()):
        # Keep the four small mud boxes to preserve contact_setup's assertions.
        if col != terrain.MUD_COLUMN:
            keep = {r for r, c in tiles if c == col}
            generator.sub_terrains[name] = TileColumn(source, keep, counts)


def make_env(num_envs, level, split, robot="v12", *, light=False, tiles=None):
    cfg = build_config(num_envs, level, split, robot, light=light)
    budget = {"removed": 0}
    if tiles is not None:
        if split == "holdout" or robot != "r23c":
            raise ValueError("cannot prune these surfaces")
        select_tiles(cfg.scene.terrain.terrain_generator, tiles, budget)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    if not math.isclose(env.step_dt, DT, abs_tol=1.0e-8):
        env.close()
        raise ValueError("expected V12 50 Hz")
    try:
        if robot == "r23c":
            from .r23c import verify_model

            env.assembly = verify_model(env.sim.mj_model, light=light)
            n = env.sim.mj_model.ngeom
            env.allowed_tiles = tiles
            env.terrain_budget = dict(
                before=n + budget["removed"],
                compiled=n,
                pairs=n * (n - 1) // 2,
                tiles=None if tiles is None else sorted(tiles),
            )
            print("TERRAIN BUDGET", env.terrain_budget, flush=True)
        env.surface = Surface(env)
        return env
    except Exception:
        env.close()
        raise


def apply_wrench(env, force):
    """Compose both effects each call. Never carry the final impulse into the next tick."""
    robot = env.scene["robot"]
    r = robot.data
    wet = (env.scene.terrain.terrain_types == terrain.MUD_COLUMN)[:, None]
    drag = env._v12_mud_state
    damping = torch.stack([drag["xy"], drag["xy"], drag["z"]], dim=-1)
    net = force - wet * damping * r.root_com_lin_vel_w
    torque = -wet.float() * drag["rot"][:, None] * r.root_link_ang_vel_w
    # Horizontal push 25 mm above trunk CoM, in world coordinates.
    torque[:, 0] -= 0.025 * force[:, 1]
    torque[:, 1] += 0.025 * force[:, 0]
    robot.write_external_wrench_to_sim(net[:, None, :], torque[:, None, :], body_ids=[0])
    return net, torque
