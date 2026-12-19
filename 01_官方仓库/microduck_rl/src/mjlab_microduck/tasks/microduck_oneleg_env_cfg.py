"""MicroDuck one-leg balance task.

Goal: stand still on the RIGHT foot with the LEFT foot lifted ~4.5 cm,
for as long as possible, without hopping or dragging.

Built on the velocity task (same robot/obs/DR/regularisers) with the walking
terms removed, the twist/head/body commands pinned to zero, and a single-support
reward layer added:

  support_foot_grounded  +2.5  right foot in terrain contact
  swing_foot_air         +2.0  left foot NOT in contact
  swing_foot_height      +1.0  left sole at ~4.5 cm (dense shaping)
  height_stand           +1.0  trunk at the standing height
  low_height (termination)     trunk below 6 cm = fell

The velocity stack keeps upright / action-rate / torque / foot-slip /
self-collision terms, so the result is smooth and transferable.
"""

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)

from copy import deepcopy

SUPPORT_FOOT = "right"
SWING_FOOT = "left"
# foot_height_scan frames are (left_foot, right_foot) -> left is index 0
SWING_FOOT_INDEX = 0
SUPPORT_SENSOR = "support_foot_ground_contact"
SWING_SENSOR = "swing_foot_ground_contact"

STAND_Z = 0.115      # measured trunk z at the natural standing equilibrium
TARGET_LIFT = 0.045  # m, left sole above terrain


def _contact_found(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """1.0 while the sensed foot touches the terrain, else 0.0."""
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    found = env.scene.sensors[sensor_name].data.found
    if found.dim() > 1:
        found = found.sum(dim=-1)
    return torch.clamp(found.float(), 0.0, 1.0)


def swing_air_reward(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Reward the lifted (swing) foot being off the ground."""
    return 1.0 - _contact_found(env, sensor_name)


def swing_contact_penalty(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Penalty whenever the lifted foot touches down."""
    return _contact_found(env, sensor_name)


def swing_foot_vel_z_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=("left_foot",)),
    scale: float = 0.03,
) -> torch.Tensor:
    """Penalise the swing foot bobbing up and down (frequent re-stepping).

    A policy that "cheats" by repeatedly touching down and re-lifting has a
    large vertical sole velocity every step; holding the foot still at a
    constant height keeps this near zero.
    """
    asset = env.scene[asset_cfg.name]
    vz = asset.data.site_lin_vel_w[:, asset_cfg.site_ids[0], 2]
    return (vz / scale) ** 2


def swing_foot_touchdown(
    env: ManagerBasedRlEnv,
    sensor_name: str = SWING_SENSOR,
    grace_steps: int = 75,
) -> torch.Tensor:
    """Terminate the episode the moment the lifted foot touches the ground.

    The grace window only covers the weight shift at the very start of each
    episode (both feet start grounded); after 1.5 s a single support phase is
    mandatory.
    """
    contact = _contact_found(env, sensor_name) > 0.5
    past_grace = env.episode_length_buf >= grace_steps
    return contact & past_grace


def support_foot_active_balance(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=("right_foot",)),
    target_speed: float = 0.02,
    speed_std: float = 0.015,
    tilt_std: float = 0.15,
) -> torch.Tensor:
    """Reward a *moving* support foot while the trunk stays balanced.

    The standing foot must not be locked in place: a small horizontal sole
    speed (~2 cm/s) is rewarded (Gaussian around ``target_speed``), and the
    term is gated on the trunk staying upright (projected-gravity tilt small),
    so fidgeting alone does not pay.
    """
    asset = env.scene[asset_cfg.name]
    vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids[0], :2]
    speed = torch.norm(vel_xy, dim=-1)
    moving = torch.exp(-(((speed - target_speed) / speed_std) ** 2))
    tilt = torch.norm(asset.data.projected_gravity_b[:, :2], dim=-1)
    balanced = torch.exp(-((tilt / tilt_std) ** 2))
    return moving * balanced


def swing_height_linear_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "foot_height_scan",
    foot_index: int = SWING_FOOT_INDEX,
    scale: float = 0.05,
    max_value: float = 2.0,
) -> torch.Tensor:
    """Monotonic reward: the higher the lifted sole, the more reward.

    ``scale`` is the height (m) that earns 1.0; the term saturates at
    ``max_value`` (2.0 at 10 cm) so the policy is not pushed to split itself.
    """
    h = microduck_mdp.foot_height_safe(env, sensor_name)
    if h.dim() > 1:
        h = h[:, foot_index]
    return torch.clamp(h / scale, 0.0, max_value)


def swing_height_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "foot_height_scan",
    foot_index: int = SWING_FOOT_INDEX,
    target_height: float = TARGET_LIFT,
    std: float = 0.025,
) -> torch.Tensor:
    """Gaussian shaping on the lifted sole's height above the terrain."""
    h = microduck_mdp.foot_height_safe(env, sensor_name)
    if h.dim() > 1:
        h = h[:, foot_index]
    return torch.exp(-((h - target_height) / std) ** 2)


def com_over_support_foot(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=("right_foot",)),
    std: float = 0.05,
) -> torch.Tensor:
    """Reward the horizontal CoM sitting over the support (right) foot.

    Ungated version of ``microduck_mdp.com_over_support_foot`` (that one is
    gated on the kick phase, which is always 0 here). Without this, a
    two-foot stance keeps the CoM centred between the feet and the robot
    topples the moment the left foot leaves the ground.
    """
    asset = env.scene[asset_cfg.name]
    com_xy = asset.data.root_com_pos_w[:, :2]
    foot_xy = asset.data.site_pos_w[:, asset_cfg.site_ids[0], :2]
    dist2 = ((com_xy - foot_xy) ** 2).sum(dim=-1)
    return torch.exp(-dist2 / (std ** 2))


def _make_foot_sensor(foot: str, name: str) -> ContactSensorCfg:
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(
            mode="geom",
            pattern=rf"^{foot}_foot_collision$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )


def make_microduck_oneleg_env_cfg(play: bool = False):
    """Create the one-leg balance environment configuration."""
    cfg = make_microduck_velocity_env_cfg(play=play)

    cfg.episode_length_s = 12.0

    # ── Sensors: one contact sensor per foot ──────────────────────────────────
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (
        _make_foot_sensor(SUPPORT_FOOT, SUPPORT_SENSOR),
        _make_foot_sensor(SWING_FOOT, SWING_SENSOR),
    )

    # ── Commands: pinned to zero (balance, not locomotion) ────────────────────
    command = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.resampling_time_range = (cfg.episode_length_s, cfg.episode_length_s * 2)
    command.ranges.lin_vel_x = (-0.01, 0.01)
    command.ranges.lin_vel_y = (-0.01, 0.01)
    command.ranges.ang_vel_z = (-0.02, 0.02)
    if play:
        # The viser GUI builds a "Max <axis>" slider whose min is 0.1, so the
        # range max must be >= 0.1 or viser asserts. Keep every env in the
        # "standing" bucket so the sampled command stays exactly zero.
        command.ranges.lin_vel_x = (-0.2, 0.2)
        command.ranges.lin_vel_y = (-0.2, 0.2)
        command.ranges.ang_vel_z = (-0.2, 0.2)
        command.rel_standing_envs = 1.0
        # Close-up side view so the lifted foot is actually visible in play videos.
        cfg.viewer.distance = 1.6
        cfg.viewer.elevation = -12.0
        cfg.viewer.azimuth = 90.0
        cfg.viewer.width = 960
        cfg.viewer.height = 720
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))

    for name in ("head_pose", "body_pose"):
        if name in cfg.commands:
            pose_cmd = cfg.commands[name]
            pose_cmd.ranges = tuple((-0.004, 0.004) for _ in pose_cmd.ranges)
            pose_cmd.zero_command_prob = 1.0

    # From-scratch run: no curricula (several of them reference terms this task
    # deliberately removes, and fixed weights are easier to reason about).
    cfg.curriculum = {}

    # Balance task: no shoves while learning to stand on one foot.
    cfg.events.pop("push_robot", None)

    # ── Rewards: drop the walking-specific layer ──────────────────────────────
    for name in (
        "pose",            # gait-conditioned HOME pose; blocks lifting a leg
        "air_time",        # gated on forward command
        "foot_clearance",  # gated on forward command
        "foot_swing_height",
        "head_pose_tracking",
        "body_pose_tracking",
        "head_pose_bias",
    ):
        if name in cfg.rewards:
            del cfg.rewards[name]

    # Keep the core stability stack, retuned for standing still.
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["upright"].params["std"] = 0.2236  # sqrt(0.05), velocity recipe
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.08
    cfg.rewards["action_rate_l2"].weight = -0.15

    # ── Single-support layer ──────────────────────────────────────────────────
    cfg.rewards["support_foot_grounded"] = RewardTermCfg(
        func=microduck_mdp.single_foot_grounded_reward,
        weight=2.5,
        params={"sensor_name": SUPPORT_SENSOR},
    )
    cfg.rewards["swing_foot_air"] = RewardTermCfg(
        func=swing_air_reward,
        weight=2.0,
        params={"sensor_name": SWING_SENSOR},
    )
    cfg.rewards["swing_foot_contact"] = RewardTermCfg(
        func=swing_contact_penalty,
        weight=-10.0,
        params={"sensor_name": SWING_SENSOR},
    )
    cfg.rewards["swing_foot_bob"] = RewardTermCfg(
        func=swing_foot_vel_z_penalty,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot",)),
            "scale": 0.03,
        },
    )
    cfg.rewards["swing_foot_height"] = RewardTermCfg(
        func=swing_height_reward,
        weight=0.5,
        params={
            "sensor_name": "foot_height_scan",
            "foot_index": SWING_FOOT_INDEX,
            "target_height": TARGET_LIFT,
            "std": 0.02,
        },
    )
    # The support (right) foot must keep making small balance corrections
    # instead of freezing: ~2 cm/s sole motion, gated on an upright trunk.
    cfg.rewards["support_foot_active"] = RewardTermCfg(
        func=support_foot_active_balance,
        weight=4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=("right_foot",)),
            "target_speed": 0.03,
            "speed_std": 0.02,
            "tilt_std": 0.25,
        },
    )
    # Monotonic "higher = better" lift reward (the user's request): 1.0 per
    # 5 cm, saturating at 2.0 (10 cm), weight 2.0 -> 2..4 points per step.
    cfg.rewards["swing_foot_height_high"] = RewardTermCfg(
        func=swing_height_linear_reward,
        weight=8.0,
        params={
            "sensor_name": "foot_height_scan",
            "foot_index": SWING_FOOT_INDEX,
            "scale": 0.05,
            "max_value": 2.0,
        },
    )
    # Weight shift: CoM over the RIGHT foot (the prerequisite for lifting the
    # left one). Std ≈ foot size; 0.05 m is forgiving at two-foot stance.
    cfg.rewards["com_over_support"] = RewardTermCfg(
        func=com_over_support_foot,
        weight=1.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=("right_foot",)),
            "std": 0.05,
        },
    )
    cfg.rewards["height_stand"] = RewardTermCfg(
        func=microduck_mdp.height_target_gaussian,
        weight=1.0,
        params={
            "target_height": STAND_Z,
            "std": 0.035,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    # Support (right) leg stays near HOME so the robot does not squat onto it.
    cfg.rewards["support_leg_pose"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match,
        weight=1.2,
        params={
            "std": 0.3,
            "joint_indices": [9, 10, 11, 12, 13],
            "target_overrides": None,
        },
    )

    # ── Terminations: trunk dropped = fell over ───────────────────────────────
    cfg.terminations["low_height"] = TerminationTermCfg(
        func=microduck_mdp.root_height_below,
        params={
            "min_height": 0.06,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    # NOTE: an "instant death on swing-foot contact" termination was tried on
    # 2026-11-29. From a two-foot reset it collapsed every episode to ~0.9 s and
    # the policy never learned to lift, so it is intentionally NOT used. The
    # -10 contact penalty plus the bob penalty already make touch-downs costly.

    return cfg


# One-leg balance needs a much smaller initial action noise than walking:
# the walk recipe starts at std 1.0 rad (±60° on every joint), which topples
# this posture in <1 s and wastes the first few hundred iterations.
MicroduckOneLegRlCfg = deepcopy(MicroduckRlCfg)
MicroduckOneLegRlCfg.experiment_name = "oneleg"
MicroduckOneLegRlCfg.run_name = "oneleg"
MicroduckOneLegRlCfg.actor.distribution_cfg["init_std"] = 0.35
# Symmetry is meaningless here (left foot is lifted, right foot supports).
MicroduckOneLegRlCfg.algorithm.symmetry_cfg = None
MicroduckOneLegRlCfg.max_iterations = 3_000
MicroduckOneLegRlCfg.save_interval = 100
