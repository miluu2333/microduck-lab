"""V12 all-terrain + random-mud extension of the official VelStand recipe.

This does not change the actor contract: 61D observations, 14 actuators.
It replaces only the terrain generator and adds reset/step mud physics.

Terrain has 16 non-inverted families from mjlab's terrain presets, scaled for
the 25 cm MicroDuck, plus a custom mud surface.  Every episode reset selects a
new terrain family/difficulty from the same compiled patch pool.

Mud is an explicit approximation (MuJoCo contact has no soft soil continuum):
  * soft, low-friction, priority-1 contact on a shallow recessed surface;
  * per-episode random viscous drag on the root (world XY, vertical, angular).
It is not a deformable-terrain model and must be described as such.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from mjlab.terrains import (
    BoxFlatTerrainCfg,
    BoxNarrowBeamsTerrainCfg,
    BoxNestedRingsTerrainCfg,
    BoxOpenStairsTerrainCfg,
    BoxPyramidStairsTerrainCfg,
    BoxRandomGridTerrainCfg,
    BoxRandomSpreadTerrainCfg,
    BoxRandomStairsTerrainCfg,
    BoxSteppingStonesTerrainCfg,
    BoxTiltedGridTerrainCfg,
    HfDiscreteObstaclesTerrainCfg,
    HfPerlinNoiseTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfWaveTerrainCfg,
)
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeneratorCfg,
    TerrainGeometry,
    TerrainOutput,
)
from mjlab.terrains.utils import make_plane
from mjlab.managers import EventTermCfg
from mjlab.tasks.registry import register_mjlab_task

from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG,
)
from mjlab_microduck.tasks import (
    MicroduckOnPolicyRunner,
    MicroduckVelStandRlCfg,
    make_backlash_variant,
    make_microduck_velstand_env_cfg,
)

TASK_ID = "Mjlab-VelStand-AllTerrainMud-Backlash-MicroDuck"
SIZE = (6.0, 6.0)
NUM_ROWS = 4

# Order matters: this is also the terrain_types column index.
TERRAIN_ORDER = (
    "flat",
    "pyramid_stairs",
    "hf_pyramid_slope",
    "random_rough",
    "wave",
    "discrete_obstacles",
    "perlin",
    "random_grid",
    "random_spread",
    "open_stairs",
    "random_stairs",
    "stepping_stones",
    "narrow_beams",
    "nested_rings",
    "tilted_grid",
    "mud",
)
PROPORTIONS = {
    "flat": 0.05,
    "pyramid_stairs": 0.06,
    "hf_pyramid_slope": 0.06,
    "random_rough": 0.06,
    "wave": 0.05,
    "discrete_obstacles": 0.06,
    "perlin": 0.06,
    "random_grid": 0.07,
    "random_spread": 0.06,
    "open_stairs": 0.06,
    "random_stairs": 0.06,
    "stepping_stones": 0.05,
    "narrow_beams": 0.05,
    "nested_rings": 0.04,
    "tilted_grid": 0.05,
    "mud": 0.16,
}
assert abs(sum(PROPORTIONS.values()) - 1.0) < 1e-9
assert tuple(PROPORTIONS) == TERRAIN_ORDER
MUD_COLUMN = TERRAIN_ORDER.index("mud")


@dataclass(kw_only=True)
class MudFlatTerrainCfg(SubTerrainCfg):
    """Shallow, soft, wet-flat surface plus root drag applied in a step event.

    Each row/patch samples its own friction, contact softness, damping and sink.
    Difficulty increases both softness and sink, while friction can vary.
    """

    friction_range: tuple[float, float] = (0.22, 0.55)
    solref_time_range: tuple[float, float] = (0.035, 0.075)
    solref_damp_range: tuple[float, float] = (1.2, 2.5)
    sink_range: tuple[float, float] = (0.001, 0.006)

    def function(
        self, difficulty: float, spec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        d = float(np.clip(difficulty, 0.0, 1.0))
        friction = float(rng.uniform(*self.friction_range)) * (1.0 - 0.35 * d)
        timeconst = float(rng.uniform(*self.solref_time_range)) * (0.8 + 0.6 * d)
        dampratio = float(rng.uniform(*self.solref_damp_range)) * (0.8 + 0.5 * d)
        sink = float(rng.uniform(*self.sink_range)) * (0.4 + 0.6 * d)
        boxes = make_plane(body, self.size, -sink, center_zero=False)
        geom = boxes[0]
        geom.friction = [friction, 0.02, 0.005]
        geom.solref = [timeconst, dampratio]
        geom.priority = 1
        geom.rgba = [0.28, 0.16, 0.08, 1.0]
        origin = np.array([self.size[0] / 2.0, self.size[1] / 2.0, 0.0])
        return TerrainOutput(
            origin=origin,
            geometries=[TerrainGeometry(geom=geom, color=(0.28, 0.16, 0.08, 1.0))],
        )


def _terrain_cfg() -> TerrainGeneratorCfg:
    """16 non-inverted mjlab terrain families plus a custom mud column.

    Inverted/pit variants are intentionally excluded because their spawn origin
    sits below the floor for a 25 cm robot.  All ranges are MicroDuck-scaled.
    """
    subs = {
        "flat": BoxFlatTerrainCfg(proportion=PROPORTIONS["flat"]),
        "pyramid_stairs": BoxPyramidStairsTerrainCfg(
            proportion=PROPORTIONS["pyramid_stairs"],
            step_height_range=(0.0, 0.010),
            step_width=0.18,
            platform_width=1.5,
            border_width=0.25,
        ),
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=PROPORTIONS["hf_pyramid_slope"],
            slope_range=(0.03, 0.12),
            platform_width=1.5,
            vertical_scale=0.001,
        ),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=PROPORTIONS["random_rough"],
            noise_range=(0.001, 0.006),
            noise_step=0.002,
            vertical_scale=0.001,
            horizontal_scale=0.1,
            border_width=0.25,
        ),
        "wave": HfWaveTerrainCfg(
            proportion=PROPORTIONS["wave"],
            amplitude_range=(0.001, 0.006),
            num_waves=2,
            vertical_scale=0.001,
            horizontal_scale=0.1,
            base_thickness_ratio=0.5,
        ),
        "discrete_obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=PROPORTIONS["discrete_obstacles"],
            obstacle_width_range=(0.04, 0.12),
            obstacle_height_range=(0.002, 0.012),
            num_obstacles=20,
            platform_width=1.2,
            horizontal_scale=0.05,
            vertical_scale=0.001,
            border_width=0.25,
        ),
        "perlin": HfPerlinNoiseTerrainCfg(
            proportion=PROPORTIONS["perlin"],
            height_range=(0.002, 0.012),
            octaves=2,
            persistence=0.4,
            scale=3.0,
            horizontal_scale=0.1,
            resolution=0.05,
            border_width=0.25,
        ),
        "random_grid": BoxRandomGridTerrainCfg(
            proportion=PROPORTIONS["random_grid"],
            grid_width=0.45,
            grid_height_range=(0.001, 0.012),
            platform_width=1.2,
            border_width=0.25,
        ),
        "random_spread": BoxRandomSpreadTerrainCfg(
            proportion=PROPORTIONS["random_spread"],
            num_boxes=16,
            box_width_range=(0.08, 0.20),
            box_length_range=(0.08, 0.22),
            box_height_range=(0.002, 0.012),
            box_yaw_range=(0.0, 360.0),
            add_floor=True,
            platform_width=1.2,
            border_width=0.25,
        ),
        "open_stairs": BoxOpenStairsTerrainCfg(
            proportion=PROPORTIONS["open_stairs"],
            step_height_range=(0.003, 0.010),
            step_width_range=(0.12, 0.18),
            platform_width=1.2,
            border_width=0.25,
            step_thickness=0.02,
            inverted=False,
        ),
        "random_stairs": BoxRandomStairsTerrainCfg(
            proportion=PROPORTIONS["random_stairs"],
            step_width=0.14,
            step_height_range=(0.002, 0.010),
            platform_width=1.2,
            border_width=0.25,
        ),
        "stepping_stones": BoxSteppingStonesTerrainCfg(
            proportion=PROPORTIONS["stepping_stones"],
            stone_size_range=(0.16, 0.24),
            stone_distance_range=(0.02, 0.05),
            stone_height=0.010,
            stone_height_variation=0.003,
            stone_size_variation=0.02,
            floor_depth=0.02,
            displacement_range=0.03,
            platform_width=0.8,
            border_width=0.25,
        ),
        "narrow_beams": BoxNarrowBeamsTerrainCfg(
            proportion=PROPORTIONS["narrow_beams"],
            num_beams=5,
            beam_width_range=(0.08, 0.12),
            beam_height=0.010,
            spacing=0.45,
            platform_width=0.8,
            border_width=0.25,
            floor_depth=0.02,
        ),
        "nested_rings": BoxNestedRingsTerrainCfg(
            proportion=PROPORTIONS["nested_rings"],
            num_rings=3,
            ring_width_range=(0.18, 0.25),
            gap_range=(0.02, 0.04),
            height_range=(0.003, 0.010),
            platform_width=0.8,
            border_width=0.25,
            floor_depth=0.02,
        ),
        "tilted_grid": BoxTiltedGridTerrainCfg(
            proportion=PROPORTIONS["tilted_grid"],
            grid_width=0.45,
            tilt_range_deg=3.0,
            height_range=0.010,
            platform_width=0.8,
            border_width=0.25,
            floor_depth=0.02,
        ),
        "mud": MudFlatTerrainCfg(proportion=PROPORTIONS["mud"]),
    }
    assert tuple(subs) == TERRAIN_ORDER
    return TerrainGeneratorCfg(
        size=SIZE,
        border_width=16.0,
        border_height=1.0,
        num_rows=NUM_ROWS,
        num_cols=len(subs),  # ignored in curriculum mode; kept readable
        curriculum=True,
        color_scheme="height",
        difficulty_range=(0.0, 1.0),
        sub_terrains=subs,
        add_lights=False,
    )


def randomize_all_terrain(env, env_ids: torch.Tensor | None = None) -> None:
    """Pick a new terrain type/difficulty on every reset, with weights."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    terrain = env.scene.terrain
    origins = terrain.terrain_origins
    if origins is None:
        return
    rows, cols = origins.shape[:2]
    n = len(env_ids)
    probs = torch.tensor(
        [PROPORTIONS[name] for name in TERRAIN_ORDER],
        device=env.device,
        dtype=torch.float32,
    )
    probs = probs[:cols] / probs[:cols].sum()
    row_ids = torch.randint(0, rows, (n,), device=env.device)
    col_ids = torch.multinomial(probs, n, replacement=True)
    terrain.terrain_levels[env_ids] = row_ids
    terrain.terrain_types[env_ids] = col_ids
    terrain.env_origins[env_ids] = origins[row_ids, col_ids]


def _mud_state(env) -> dict[str, torch.Tensor]:
    state = getattr(env, "_v12_mud_state", None)
    if state is None:
        n = env.num_envs
        dev = env.device
        state = {
            "xy": torch.zeros(n, device=dev),
            "z": torch.zeros(n, device=dev),
            "rot": torch.zeros(n, device=dev),
        }
        env._v12_mud_state = state
    return state


def reset_mud(env, env_ids: torch.Tensor | None = None, **_kwargs) -> None:
    """Sample per-episode mud drag and clear any previous root wrench."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    state = _mud_state(env)
    r = torch.rand((n, 3), device=env.device)
    state["xy"][env_ids] = 1.5 + 3.5 * r[:, 0]   # 1.5–5.0 N s/m
    state["z"][env_ids] = 0.5 + 1.5 * r[:, 1]    # 0.5–2.0 N s/m
    state["rot"][env_ids] = 0.02 + 0.10 * r[:, 2]  # 0.02–0.12 N m s
    robot = env.scene["robot"]
    z = torch.zeros((n, robot.num_bodies, 3), device=env.device)
    robot.write_external_wrench_to_sim(z, z.clone(), env_ids=env_ids)


def apply_mud_drag(env, env_ids=None, mud_col: int = MUD_COLUMN, **_kwargs) -> None:
    """Apply viscous drag only to envs currently on the mud column."""
    terrain = env.scene.terrain
    if terrain.terrain_origins is None:
        return
    mask = terrain.terrain_types == mud_col
    if env_ids is not None:
        allowed = torch.zeros_like(mask)
        allowed[env_ids] = True
        mask = mask & allowed
    ids = mask.nonzero(as_tuple=False).flatten()
    if ids.numel() == 0:
        return
    state = _mud_state(env)
    robot = env.scene["robot"]
    v = robot.data.root_com_lin_vel_w[ids]
    w = robot.data.root_link_ang_vel_w[ids]
    force = torch.empty_like(v)
    force[:, 0] = -state["xy"][ids] * v[:, 0]
    force[:, 1] = -state["xy"][ids] * v[:, 1]
    force[:, 2] = -state["z"][ids] * v[:, 2]
    torque = -state["rot"][ids, None] * w
    robot.write_external_wrench_to_sim(
        force[:, None, :], torque[:, None, :], env_ids=ids, body_ids=[0]
    )


def make_v12_allterrain_mud_env_cfg(play: bool = False):
    cfg = make_backlash_variant(
        make_microduck_velstand_env_cfg(play=play, rough=True),
        MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG,
    )
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = _terrain_cfg()
    # Many small terrain patches increase contact-sensor matches; the Warp
    # default of 64 overflowed on this scene. This only feeds reward/critic
    # contact sensors, not the actor observation.
    cfg.sim.contact_sensor_maxmatch = 128
    cfg.curriculum.pop("terrain_levels", None)
    events = {
        "v12_random_terrain": EventTermCfg(func=randomize_all_terrain, mode="reset"),
        "v12_mud_reset": EventTermCfg(func=reset_mud, mode="reset"),
    }
    events.update({k: v for k, v in cfg.events.items() if k not in events})
    events["v12_mud_drag"] = EventTermCfg(
        func=apply_mud_drag, mode="step", params={"mud_col": MUD_COLUMN}
    )
    cfg.events = events
    return cfg


def register_v12_task() -> None:
    rl = deepcopy(MicroduckVelStandRlCfg)
    rl.experiment_name = "velstand_allterrain_mud"
    rl.run_name = "allterrain_mud"
    register_mjlab_task(
        task_id=TASK_ID,
        env_cfg=make_v12_allterrain_mud_env_cfg(play=False),
        play_env_cfg=make_v12_allterrain_mud_env_cfg(play=True),
        rl_cfg=rl,
        runner_cls=MicroduckOnPolicyRunner,
    )
