"""Headless ten-axis HD1910 MicroDuck: get up from arbitrary posture and stand.

This task wraps the proven upstream StandUp reward/curriculum machinery but
uses a genuinely headless robot: four neck/head actuators are removed, not
masked.  The actor observation and exported action vector keep the deployment
layout (61 inputs and 14 targets; removed head slots are zero), so the ONNX can
replace ``guided_239_sim.onnx`` in the existing MaixCAM loop without changing
observations or action mapping.

The default HOME (observation zero / action offset) is the original frame.
The stable physical stance for the lighter R6 body is a constant delta from
HOME (+0.4 rad hip_pitch, -0.4 rad ankle, both sides mirrored), measured in
native MuJoCo/BAM at 7.4 V.  Rewards target that stance explicitly.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.actuator.friction_dr_bam import FrictionDRBamActuatorCfg
from mjlab_microduck.tasks import headless_mdp, mdp as duck_mdp
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON
from mjlab_microduck.tasks.microduck_standup_env_cfg import (
    MicroduckStandUpRlCfg,
    make_microduck_standup_env_cfg,
)

HEADLESS_XML = Path(__file__).resolve().parents[1] / "robot/microduck/robot_headless_allcollisions.xml"
LEG_JOINTS = list(range(10))
EPISODE_LENGTH_S = 8.0

# Original deployment zero, in headless joint order (left 5, right 5).
HOME10 = [0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.0, 0.0873, 0.4579, 0.0049, -0.4530]
# Symmetric static equilibrium measured on the R6 552 g headless model with
# native MuJoCo + HD1910 BAM M6, 7.4 V.  Trunk z settles at 0.1094 m, tilt 1.3°,
# stable for tested friction 0.5–1.4, 6.5–8.0 V and 0.11–0.13 m starts.
STAND_TARGET_OVERRIDES = {
    0: 0.0, 1: -0.0873, 2: -0.0579, 3: -0.0049, 4: 0.0530,
    5: 0.0, 6: 0.0873, 7: 0.0579, 8: 0.0049, 9: -0.0530,
}
STAND_Z = 0.1095
SIT_Z = 0.060

HEADLESS_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={
        "left_hip_yaw": HOME10[0], "left_hip_roll": HOME10[1], "left_hip_pitch": HOME10[2],
        "left_knee": HOME10[3], "left_ankle": HOME10[4],
        "right_hip_yaw": HOME10[5], "right_hip_roll": HOME10[6], "right_hip_pitch": HOME10[7],
        "right_knee": HOME10[8], "right_ankle": HOME10[9],
    },
    joint_vel={".*": 0.0},
)


def get_headless_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(HEADLESS_XML))


def _it(k: int) -> int:
    return int(round(k * 24))


def make_microduck_headless_getup_env_cfg(play: bool = False, rough: bool = False):
    if rough:
        raise ValueError("headless get-up task is defined on flat ground only")
    cfg = make_microduck_standup_env_cfg(play=play, rough=False)
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.viewer.body_name = "trunk_base"

    # ── Robot: ten real leg axes, R6 mass model, Feetech 1910 M6 BAM ──────────
    robot = deepcopy(cfg.scene.entities["robot"])
    robot.spec_fn = get_headless_spec
    robot.init_state = HEADLESS_HOME_FRAME
    assert robot.articulation is not None
    robot.articulation.actuators = (
        # The installed BAM already implements the STS3215 target-slew reset
        # (the old Feetech shim was for BAM 1.0.1 and is not needed here).
        FrictionDRBamActuatorCfg(
            json_path=str(HD1910_M6_JSON),
            target_names_expr=(r"^(?!passive_).*",),
            kp_fw=5.0,
            vin_range=(7.2, 7.8),
            vin_min=6.8,
            delay_min_lag=3,
            delay_max_lag=6,
        ),
    )
    cfg.scene.entities["robot"] = robot

    # ── Rewards: upstream recovery stack, no head/body command terms ──────────
    for name in ("head_pose_tracking", "head_pose_bias", "body_pose_tracking"):
        cfg.rewards.pop(name)

    for name in ("pose_stand_legs", "pose_stand_l1", "standing_composite"):
        p = cfg.rewards[name].params
        p["joint_indices"] = list(LEG_JOINTS)
        p["target_overrides"] = dict(STAND_TARGET_OVERRIDES)

    for name in ("height_stand", "height_stand_sharp", "height_stand_l1"):
        cfg.rewards[name].params["target_height"] = STAND_Z
    cfg.rewards["upright_sharp"].params["height_low"] = SIT_Z
    cfg.rewards["upright_sharp"].params["height_high"] = STAND_Z
    cfg.rewards["standing_composite"].params["target_height"] = STAND_Z
    cfg.rewards["com_upward_velocity"].params["max_height"] = STAND_Z + 0.015
    cfg.rewards["arrival_damping"].params["height_low"] = STAND_Z - 0.025
    cfg.rewards["arrival_damping"].params["height_high"] = STAND_Z - 0.005
    cfg.rewards["self_collisions"].params["sensor_name"] = "self_collision"

    # ── Commands: deployment zero; retain no head/body command managers ───────
    cfg.commands.pop("head_pose")
    cfg.commands.pop("body_pose")
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (0.0, 0.0)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)

    # ── 61-D deployment observation: 3+3+14+14+14+13 ─────────────────────────
    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    actor = cfg.observations["actor"].terms
    actor["joint_pos"] = deepcopy(actor["joint_pos"])
    actor["joint_pos"].func = headless_mdp.joint_pos_padded
    actor["joint_pos"].params = {"asset_cfg": deepcopy(passive_excluded), "biased": True}
    actor["joint_vel"] = deepcopy(actor["joint_vel"])
    actor["joint_vel"].func = headless_mdp.joint_vel_padded
    actor["joint_vel"].params = {"asset_cfg": deepcopy(passive_excluded)}
    actor["actions"] = ObservationTermCfg(func=headless_mdp.last_action_padded)
    # Assignment to an existing key preserves its slot after ``actions``.
    actor["command"] = ObservationTermCfg(func=headless_mdp.zero_command, params={"dim": 13})
    actor.pop("head_command", None)
    actor.pop("body_command", None)

    critic = cfg.observations["critic"].terms
    critic.pop("head_command", None)
    critic.pop("body_command", None)
    critic["command"].func = headless_mdp.zero_command
    critic["command"].params = {"dim": 13}

    # ── Resets: pose curriculum from standing/sitting to arbitrary poses ──────
    ground = cfg.events["set_ground_state"]
    ground.func = headless_mdp.set_random_headless_state
    ground.params = {
        "standing_prob": 0.20, "sitting_prob": 0.20, "face_down_prob": 0.15,
        "face_up_prob": 0.00, "side_prob": 0.00, "random_prob": 0.00,
        "crouch_prob": 0.45,
        "standing_z_min": STAND_Z - 0.012, "standing_z_max": STAND_Z + 0.014,
        "sitting_z_min": 0.052, "sitting_z_max": 0.082,
        "prone_z_min": 0.050, "prone_z_max": 0.090,
        "random_z_min": 0.085, "random_z_max": 0.120,
        "random_tilt_min_deg": 0.0, "random_tilt_max_deg": 180.0,
        "random_uniform_joint_prob": 1.0,
        "crouch_z_high": 0.110, "crouch_z_low": 0.080, "crouch_z_noise": 0.003,
        "crouch_depth_power": 1.0,
        "sitting_joint_noise_std": 0.16, "standing_joint_noise_std": 0.035,
        "prone_joint_noise_std": 0.25, "prone_uniform_joint_prob": 0.45,
        "random_joint_margin": 0.18, "sitting_tilt_max": math.radians(10.0),
        "face_up_roll_max": math.radians(90.0),
        "back_tilt_min_deg": 90.0, "back_tilt_max_deg": 90.0,
        "side_roll_min_deg": 78.0, "side_roll_max_deg": 102.0,
        "tilt_z_min": 0.050, "tilt_z_max": 0.090,
        "standing_joint_overrides": dict(STAND_TARGET_OVERRIDES),
        "sitting_joint_overrides": dict(headless_mdp.SITTING_JOINT_OVERRIDES),
        "crouch_joint_overrides": dict(headless_mdp.CROUCH_JOINT_OVERRIDES),
    }
    cfg.events.pop("randomize_head_com", None)
    cfg.events["foot_friction"].params["ranges"] = (0.55, 1.45)
    # Mass/inertia uncertainty is larger than the upstream 14-axis assembly:
    # headless R6 is an estimate, and wiring / battery placement can move mass.
    cfg.events["randomize_mass_inertia"].params["alpha_range"] = (
        math.log(0.82) / 2.0, math.log(1.18) / 2.0,
    )

    # ── Curricula, aligned with iteration = 24*num_envs samples ──────────────
    cfg.curriculum.pop("head_pose_range", None)
    cfg.curriculum.pop("head_com_range", None)
    cfg.curriculum.pop("head_pose_bias_weight", None)
    for name in (
        "body_pose_tracking_weight", "body_pose_range",
        "height_stand_sharp_weight", "upright_sharp_weight", "standing_composite_weight",
    ):
        cfg.curriculum.pop(name, None)

    cfg.curriculum["ground_state_mix"] = CurriculumTermCfg(
        func=duck_mdp.event_param_curriculum,
        params={
            "event_name": "set_ground_state",
            "param_stages": [
                # Revised after the first 700 iterations: spend longer on the
                # last mile (sitting/shallow-to-deep crouch), bias samples
                # toward deeper crouches once shallow ones work, and only then
                # introduce the harder supine, side and arbitrary poses.
                {"step": 0, "params": {
                    "standing_prob": 0.20, "sitting_prob": 0.20, "face_down_prob": 0.15,
                    "face_up_prob": 0.00, "side_prob": 0.00, "random_prob": 0.00, "crouch_prob": 0.45,
                    "crouch_depth_power": 1.0}},
                # From iteration 900 the physically consistent squat path is
                # already solved; shift sample mass to sitting, front/side/back
                # recoveries, then to fully arbitrary ground states.
                {"step": _it(900), "params": {
                    "standing_prob": 0.15, "sitting_prob": 0.30, "face_down_prob": 0.25,
                    "face_up_prob": 0.00, "side_prob": 0.025, "random_prob": 0.025, "crouch_prob": 0.25,
                    "crouch_depth_power": 1.0, "random_tilt_min_deg": 0.0, "random_tilt_max_deg": 60.0,
                    "random_uniform_joint_prob": 0.35}},
                # Tilt curriculum v6: after 1300 iters the crouch path and
                # standing hold are solid.  Grow the random ground-pose tilt
                # envelope 75 -> 110 -> 150 -> 180 deg instead of jumping from
                # upright to fully inverted all at once; raise the fraction of
                # truly uniform joint postures alongside.
                {"step": _it(1300), "params": {
                    "standing_prob": 0.15, "sitting_prob": 0.27, "face_down_prob": 0.22,
                    "face_up_prob": 0.00, "side_prob": 0.00, "random_prob": 0.18, "crouch_prob": 0.18,
                    "crouch_depth_power": 1.0, "random_tilt_min_deg": 0.0, "random_tilt_max_deg": 75.0,
                    "random_uniform_joint_prob": 0.40}},
                {"step": _it(1700), "params": {
                    "standing_prob": 0.12, "sitting_prob": 0.22, "face_down_prob": 0.20,
                    "face_up_prob": 0.03, "side_prob": 0.03, "random_prob": 0.25, "crouch_prob": 0.15,
                    "crouch_depth_power": 1.0, "random_tilt_min_deg": 0.0, "random_tilt_max_deg": 110.0,
                    "random_uniform_joint_prob": 0.65}},
                # v7 (from iteration 2000): the v6 policy recovers from forward
                # pitch falls up to ~130 deg, face-down, crouch and standing,
                # but not from lateral rolls or backward pitch.  Give those
                # two missing directions their own small-angle curtain:
                # side = roll tilt, face_up = backward pitch tilt, each grown
                # 10-45 -> 30-80 -> 45-110 -> 70-160 deg.  The old canonical
                # 90 deg states were too hard to bootstrap from on their own.
                {"step": _it(2000), "params": {
                    "standing_prob": 0.15, "sitting_prob": 0.12, "face_down_prob": 0.10,
                    "face_up_prob": 0.18, "side_prob": 0.20, "random_prob": 0.15, "crouch_prob": 0.10,
                    "crouch_depth_power": 1.0,
                    "back_tilt_min_deg": 10.0, "back_tilt_max_deg": 45.0,
                    "side_roll_min_deg": 10.0, "side_roll_max_deg": 45.0,
                    "face_up_roll_max": math.radians(15.0),
                    "tilt_z_min": 0.088, "tilt_z_max": 0.105,
                    "random_tilt_min_deg": 0.0, "random_tilt_max_deg": 70.0,
                    "random_uniform_joint_prob": 0.50}},
                {"step": _it(2300), "params": {
                    "standing_prob": 0.10, "sitting_prob": 0.10, "face_down_prob": 0.08,
                    "face_up_prob": 0.22, "side_prob": 0.24, "random_prob": 0.18, "crouch_prob": 0.08,
                    "crouch_depth_power": 1.0,
                    "back_tilt_min_deg": 30.0, "back_tilt_max_deg": 80.0,
                    "side_roll_min_deg": 30.0, "side_roll_max_deg": 80.0,
                    "face_up_roll_max": math.radians(25.0),
                    "tilt_z_min": 0.084, "tilt_z_max": 0.105,
                    "random_tilt_min_deg": 0.0, "random_tilt_max_deg": 90.0,
                    "random_uniform_joint_prob": 0.60}},
                {"step": _it(2600), "params": {
                    "standing_prob": 0.08, "sitting_prob": 0.06, "face_down_prob": 0.06,
                    "face_up_prob": 0.24, "side_prob": 0.25, "random_prob": 0.25, "crouch_prob": 0.06,
                    "crouch_depth_power": 1.0,
                    "back_tilt_min_deg": 45.0, "back_tilt_max_deg": 110.0,
                    "side_roll_min_deg": 45.0, "side_roll_max_deg": 110.0,
                    "face_up_roll_max": math.radians(35.0),
                    "tilt_z_min": 0.080, "tilt_z_max": 0.105,
                    "random_tilt_min_deg": 0.0, "random_tilt_max_deg": 120.0,
                    "random_uniform_joint_prob": 0.75}},
                {"step": _it(2900), "params": {
                    "standing_prob": 0.08, "sitting_prob": 0.04, "face_down_prob": 0.04,
                    "face_up_prob": 0.16, "side_prob": 0.18, "random_prob": 0.45, "crouch_prob": 0.05,
                    "crouch_depth_power": 1.0,
                    "back_tilt_min_deg": 70.0, "back_tilt_max_deg": 160.0,
                    "side_roll_min_deg": 70.0, "side_roll_max_deg": 160.0,
                    "face_up_roll_max": math.radians(60.0),
                    "tilt_z_min": 0.075, "tilt_z_max": 0.105,
                    "random_tilt_min_deg": 0.0, "random_tilt_max_deg": 150.0,
                    "random_uniform_joint_prob": 0.90}},
            ],
        },
    )
    cfg.curriculum["com_range"] = CurriculumTermCfg(
        func=duck_mdp.com_range_curriculum,
        params={
            "event_name": "randomize_com",
            "range_stages": [
                {"step": 0, "range": 0.003},
                {"step": _it(250), "range": 0.006},
                {"step": _it(600), "range": 0.012},
                {"step": _it(1000), "range": 0.018},
            ],
        },
    )
    cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
        func=duck_mdp.push_curriculum,
        params={
            "event_name": "push_robot",
            "push_stages": [
                {"step": 0, "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)}},
                {"step": _it(250), "velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08)}},
                {"step": _it(600), "velocity_range": {"x": (-0.20, 0.20), "y": (-0.20, 0.20)}},
                {"step": _it(1000), "velocity_range": {"x": (-0.30, 0.30), "y": (-0.30, 0.30)}},
            ],
        },
    )
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=duck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.1},
                {"step": _it(300), "weight": -0.2},
                {"step": _it(500), "weight": -0.4},
                {"step": _it(750), "weight": -0.6},
                {"step": _it(1000), "weight": -0.8},
                {"step": _it(1300), "weight": -1.0},
            ],
        },
    )
    cfg.curriculum["arrival_damping_weight"] = CurriculumTermCfg(
        func=duck_mdp.reward_weight,
        params={
            "reward_name": "arrival_damping",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": _it(1000), "weight": -0.02},
                {"step": _it(1500), "weight": -0.05},
            ],
        },
    )
    cfg.curriculum["torque_rate_weight"] = CurriculumTermCfg(
        func=duck_mdp.reward_weight,
        params={
            "reward_name": "joint_torque_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": _it(1100), "weight": -1e-3},
            ],
        },
    )
    return cfg


MicroduckHeadlessGetUpRlCfg = replace(
    deepcopy(MicroduckStandUpRlCfg),
    experiment_name="microduck_headless_getup",
    run_name="headless_getup_hd1910",
    logger="tensorboard",
    save_interval=100,
    max_iterations=6000,
)
