"""Tests for the roller domain-randomisation module.

Three layers, so the file is useful even where no simulator is installed:

* plan maths and the staged schedule (pure numbers + torch);
* ``apply_domain`` on a fake config built by hand (no mjlab required);
* the ground+tyre write / MuJoCo max-mixing proof and ``verify_domain`` on a
  fake env, including the negative cases (one-sided write, out-of-range
  sample, missing ledger, missing push);
* one optional real-simulator case that is skipped unless ``roller_env``
  imports, which is the case in the training venv.

Run from this directory:  python -m unittest test_domain -v
"""
from __future__ import annotations

import copy
import math
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:              # allow "python -m unittest test_domain" from rl_v1
    sys.path.insert(0, str(HERE))

import domain  # noqa: E402


# ---------------------------------------------------------------------------
# Fake mjlab config / terms (only the attributes apply_domain reads)
# ---------------------------------------------------------------------------
class FakeEventTerm:
    def __init__(self, func=None, mode="reset", params=None, interval_range_s=None):
        self.func = func
        self.mode = mode
        self.params = dict(params or {})
        self.interval_range_s = interval_range_s


class FakeCurriculumTerm:
    def __init__(self, func=None, params=None):
        self.func = func
        self.params = dict(params or {})


class FakeObsTerm:
    def __init__(self, func=None, params=None):
        self.func = func
        self.params = dict(params or {})


class FakeActuator:
    def __init__(self, vin=(5.7, 6.15), vin_min=5.4, delay=(2, 6),
                 drop=(0.0, 0.2), kp=5.0):
        self.vin_range = tuple(vin)
        self.vin_min = vin_min
        self.delay_min_lag, self.delay_max_lag = delay
        self.vin_drop_gain_range = tuple(drop)
        self.kp_fw = kp
        # Rated limits: apply_domain must never touch these.
        self.forcerange = (-0.96, 0.96)
        self.max_current = 1.2
        self.ctrlrange = (-10.0, 10.0)


def base_ang_vel_imu_misaligned(env=None):      # __name__ carries "imu_misaligned"
    return None


def projected_gravity_imu_misaligned(env=None):
    return None


def plain_gravity(env=None):
    return None


def make_cfg(n_envs=4, actuator=None):
    actuator = actuator or FakeActuator()
    events = {
        "randomize_wheel_friction": FakeEventTerm(
            params={"asset_cfg": object(), "operation": "abs", "ranges": (0.0, 0.0)}
        ),
        "randomize_com": FakeEventTerm(params={"ranges": (-0.003, 0.003), "operation": "add"}),
        "randomize_head_com": FakeEventTerm(params={"ranges": (-0.003, 0.003), "operation": "add"}),
        "randomize_mass_inertia": FakeEventTerm(
            mode="startup",
            params={"alpha_range": (math.log(0.95) / 2.0, math.log(1.05) / 2.0)},
        ),
        "randomize_joint_friction": FakeEventTerm(params={"scale_range": (0.9, 1.1)}),
        "randomize_armature": FakeEventTerm(params={"operation": "scale", "ranges": (0.9, 1.1)}),
        "encoder_bias": FakeEventTerm(params={"bias_range": (-0.015, 0.015)}),
        "reset_base": FakeEventTerm(params={"pose_range": {"z": (0.1335, 0.1435)}}),
        "push_robot": FakeEventTerm(
            mode="interval",
            params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}},
            interval_range_s=(3.0, 6.0),
        ),
        "expand_bam_friction_fields": FakeEventTerm(mode="startup"),
    }
    actor_terms = {
        "base_ang_vel": FakeObsTerm(func=base_ang_vel_imu_misaligned, params={"max_angle_deg": 6.0}),
        "projected_gravity": FakeObsTerm(func=projected_gravity_imu_misaligned, params={"max_angle_deg": 6.0}),
        "joint_pos": FakeObsTerm(params={"biased": False}),
    }
    critic_terms = {"joint_pos": FakeObsTerm(params={"biased": False})}
    robot = SimpleNamespace(articulation=SimpleNamespace(actuators=(actuator,)))
    return SimpleNamespace(
        num_envs=n_envs,
        events=events,
        curriculum={
            "com_range": FakeCurriculumTerm(params={"event_name": "randomize_com"}),
            "action_rate_weight": FakeCurriculumTerm(params={"reward_name": "action_rate_l2"}),
        },
        observations={"actor": SimpleNamespace(terms=actor_terms),
                      "critic": SimpleNamespace(terms=critic_terms)},
        scene=SimpleNamespace(entities={"robot": robot}),
    )


# ---------------------------------------------------------------------------
# Plan maths
# ---------------------------------------------------------------------------
class TestPlan(unittest.TestCase):
    def test_named_surfaces_get_slipperier(self):
        bands = [domain.resolve_plan(name).friction for name in domain.STAGE_NAMES]
        for (lo0, hi0), (lo1, hi1) in zip(bands, bands[1:]):
            self.assertGreater(lo0, lo1)
            self.assertGreater(hi0, hi1)
        self.assertAlmostEqual(domain.resolve_plan("grip").friction[1], 0.80)
        self.assertAlmostEqual(domain.resolve_plan("ice").friction[0], 0.04)

    def test_float_interpolates_and_clamps(self):
        grip = domain.resolve_plan(0.0)
        low = domain.resolve_plan(0.5)
        self.assertEqual(grip.stage, "grip")
        self.assertEqual(low.stage, "low")
        self.assertEqual(domain.resolve_plan(-3.0).level, 0.0)
        self.assertEqual(domain.resolve_plan(9.0).level, 1.0)
        mid = domain.resolve_plan(0.125)
        self.assertTrue(grip.friction[0] > mid.friction[0] > low.friction[0])
        self.assertAlmostEqual(float(mid.friction[0]), float(0.55 + (0.35 - 0.55) * 0.5), places=6)

    def test_every_plan_stays_inside_physical_bounds(self):
        for level in (0.0, 0.1, 0.25, 0.4, 0.5, 0.75, 0.9, 1.0):
            plan = domain.resolve_plan(level)
            self.assertGreaterEqual(plan.friction[0], 0.0)
            self.assertLessEqual(plan.friction[1], domain.MU_MAX)
            self.assertGreaterEqual(plan.bearing[0], 0.0)
            self.assertLessEqual(plan.bearing[1], domain.BEARING_MAX)
            self.assertTrue(2 <= plan.delay[0] <= plan.delay[1] <= domain.DELAY_CAP, plan.delay)
            self.assertLessEqual(plan.push_mps[1], 0.25 + 1e-9)
            self.assertLessEqual(plan.imu_deg, 8.0 + 1e-9)
            self.assertLessEqual(plan.encoder_bias[1], 0.03 + 1e-9)
            self.assertGreaterEqual(plan.mass_scale[0], domain.MASS_MIN)
            self.assertLessEqual(plan.mass_scale[1], domain.MASS_MAX)
            self.assertGreaterEqual(plan.vin_sag_v, 0.0)

    def test_play_pins_the_surface(self):
        plan = domain.resolve_plan("low", play=True)
        self.assertTrue(plan.play)
        self.assertAlmostEqual(plan.friction[0], plan.friction[1])
        self.assertAlmostEqual(plan.bearing[0], plan.bearing[1])

    def test_overrides_and_unknown_keys(self):
        plan = domain.resolve_plan({"level": 0.5, "friction": (0.12, 0.18)})
        self.assertEqual(plan.friction, (0.12, 0.18))
        self.assertEqual(plan.stage, "low")
        with self.assertRaises(ValueError):
            domain.resolve_plan({"level": 0.5, "bogus": 1})
        with self.assertRaises(ValueError):
            domain.resolve_plan("nope")
        with self.assertRaises(ValueError):
            domain.resolve_plan({"friction": (-1.0, 0.2)})

    def test_unknown_surface_message_lists_names(self):
        with self.assertRaises(ValueError) as ctx:
            domain.resolve_plan("teflon")
        for name in domain.STAGE_NAMES:
            self.assertIn(name, str(ctx.exception))

    def test_plan_dict_is_plain_json_data(self):
        data = domain.plan_dict(domain.resolve_plan(0.5))
        self.assertIsInstance(data, dict)

        def no_tensors(obj):
            if isinstance(obj, dict):
                for value in obj.values():
                    no_tensors(value)
            elif isinstance(obj, (list, tuple)):
                for value in obj:
                    no_tensors(value)
            else:
                self.assertNotIsInstance(obj, torch.Tensor)

        no_tensors(data)


class TestStages(unittest.TestCase):
    def test_default_schedule_ramps_down(self):
        table = domain.resolve_stages("curriculum")
        self.assertEqual(len(table), len(domain.STAGE_NAMES))
        self.assertEqual(table[0]["step"], 0)
        self.assertEqual(table[-1]["step"], domain.DEFAULT_TOTAL_STEPS)
        self.assertTrue(all(b["step"] > a["step"] for a, b in zip(table, table[1:])))
        self.assertTrue(all(b["level"] > a["level"] for a, b in zip(table, table[1:])))
        self.assertTrue(all(b["friction"][0] < a["friction"][0] for a, b in zip(table, table[1:])))

    def test_custom_fractions_and_absolute_steps(self):
        table = domain.resolve_stages(
            {"total_steps": 1000, "stages": [{"step": 0.0, "level": "grip"},
                                             {"step": 0.5, "level": "low"},
                                             {"step": 1000, "level": "ice"}]}
        )
        self.assertEqual([row["step"] for row in table], [0, 500, 1000])
        self.assertEqual(table[-1]["friction"], domain.resolve_plan("ice").friction)

    def test_stage_overrides_friction(self):
        table = domain.resolve_stages(
            {"stages": [{"step": 0, "level": 0.5, "friction": (0.11, 0.13), "bearing": (0.001, 0.002)}]}
        )
        self.assertEqual(table[0]["friction"], (0.11, 0.13))
        self.assertEqual(table[0]["bearing"], (0.001, 0.002))

    def test_curriculum_updates_live_event_params(self):
        table = domain.resolve_stages({"total_steps": 100, "stages": [
            {"step": 0, "level": 0.0}, {"step": 50, "level": 1.0}]})

        class Manager:
            def __init__(self):
                self.terms = {"surface_friction": FakeEventTerm(params={"friction_range": (0.55, 0.80)}),
                              "randomize_wheel_friction": FakeEventTerm(params={"ranges": (0.0015, 0.0030)})}

            def get_term_cfg(self, name):
                return self.terms[name]

        env = SimpleNamespace(common_step_counter=0, event_manager=Manager())
        out = domain.domain_stage_curriculum(env, None, table)
        self.assertAlmostEqual(float(out), 0.0)
        self.assertEqual(env.event_manager.terms["surface_friction"].params["friction_range"],
                         table[0]["friction"])
        env.common_step_counter = 60
        out = domain.domain_stage_curriculum(env, None, table)
        self.assertAlmostEqual(float(out), 1.0)
        self.assertEqual(env.event_manager.terms["surface_friction"].params["friction_range"],
                         table[1]["friction"])
        self.assertEqual(env.event_manager.terms["randomize_wheel_friction"].params["ranges"],
                         table[1]["bearing"])


# ---------------------------------------------------------------------------
# apply_domain on a fake config
# ---------------------------------------------------------------------------
class TestApplyDomain(unittest.TestCase):
    def apply(self, cfg, level="low", play=False):
        return domain.apply_domain(
            cfg, level, play=play,
            event_cfg=FakeEventTerm, curriculum_cfg=FakeCurriculumTerm,
        )

    def test_installs_surface_event_and_rebands_existing_items(self):
        cfg = make_cfg()
        plan = domain.resolve_plan("low")
        self.apply(cfg, "low")
        surface = cfg.events["surface_friction"]
        self.assertEqual(surface.mode, "reset")
        self.assertIs(surface.func, domain.surface_friction)
        self.assertEqual(tuple(surface.params["friction_range"]), plan.friction)
        self.assertFalse(surface.params["play"])
        applied = surface.params["applied"]
        self.assertAlmostEqual(applied["level"], plan.level)
        self.assertEqual(tuple(applied["friction_range"]), plan.friction)

        self.assertEqual(tuple(cfg.events["randomize_wheel_friction"].params["ranges"]), plan.bearing)
        self.assertEqual(cfg.events["randomize_wheel_friction"].params["operation"], "abs")

        bias = cfg.events["encoder_bias"].params["bias_range"]
        self.assertAlmostEqual(bias[0], -plan.encoder_bias[1])
        self.assertAlmostEqual(bias[1], plan.encoder_bias[1])
        self.assertTrue(cfg.observations["actor"].terms["joint_pos"].params["biased"])

        for name in domain.IMU_TERMS:
            self.assertAlmostEqual(
                cfg.observations["actor"].terms[name].params["max_angle_deg"], plan.imu_deg
            )

        alpha = cfg.events["randomize_mass_inertia"].params["alpha_range"]
        self.assertAlmostEqual(alpha[0], math.log(plan.mass_scale[0]) / 2.0)
        self.assertAlmostEqual(alpha[1], math.log(plan.mass_scale[1]) / 2.0)

        push = cfg.events["push_robot"].params["velocity_range"]
        self.assertAlmostEqual(push["x"][1], plan.push_mps[1])
        self.assertAlmostEqual(push["x"][0], -plan.push_mps[1])

    def test_actuator_envelope_is_respected(self):
        actuator = FakeActuator(vin=(5.7, 6.15), delay=(2, 6))
        cfg = make_cfg(actuator=actuator)
        self.apply(cfg, 0.5)
        lo, hi = actuator.vin_range
        self.assertGreaterEqual(lo, domain.VIN_FLOOR - 1e-9)
        self.assertLessEqual(hi, domain.VIN_HI_CAP + 1e-9)
        self.assertLess(lo, 5.7)                       # the low side sags with level
        self.assertAlmostEqual(hi, 6.15)               # upper bound is never raised
        self.assertGreaterEqual(actuator.delay_min_lag, domain.DELAY_FLOOR)
        self.assertLessEqual(actuator.delay_max_lag, domain.DELAY_CAP)
        # Rated limits are untouched.
        self.assertEqual(actuator.kp_fw, 5.0)
        self.assertEqual(actuator.forcerange, (-0.96, 0.96))
        self.assertEqual(actuator.max_current, 1.2)
        self.assertEqual(actuator.ctrlrange, (-10.0, 10.0))
        self.assertEqual(actuator.vin_min, 5.4)

    def test_ice_level_lowers_the_floor_but_not_below_vin_min(self):
        actuator = FakeActuator(vin=(5.7, 6.15))
        cfg = make_cfg(actuator=actuator)
        self.apply(cfg, "ice")
        self.assertAlmostEqual(actuator.vin_range[0], domain.VIN_FLOOR, places=9)
        self.assertAlmostEqual(actuator.vin_range[1], 6.15, places=9)

    def test_apply_is_idempotent(self):
        cfg = make_cfg()
        self.apply(cfg, 0.5)
        surface_first = copy.deepcopy(cfg.events["surface_friction"].params["friction_range"])
        vin_first = cfg.scene.entities["robot"].articulation.actuators[0].vin_range
        curriculum_first = set(cfg.curriculum)
        self.apply(cfg, 0.5)
        self.assertEqual(tuple(cfg.events["surface_friction"].params["friction_range"]), surface_first)
        self.assertEqual(cfg.scene.entities["robot"].articulation.actuators[0].vin_range, vin_first)
        self.assertEqual(set(cfg.curriculum), curriculum_first)

    def test_staged_level_installs_one_curriculum(self):
        cfg = make_cfg()
        self.apply(cfg, {"stages": [{"step": 0, "level": 0.0}, {"step": 24000, "level": 1.0}]})
        self.assertIn("domain_surface_stage", cfg.curriculum)
        self.assertIs(cfg.curriculum["domain_surface_stage"].func, domain.domain_stage_curriculum)
        table = cfg.curriculum["domain_surface_stage"].params["stages"]
        self.assertEqual(len(table), 2)
        # The first episode already uses the first stage, not the level-0 default.
        self.assertEqual(tuple(cfg.events["surface_friction"].params["friction_range"]),
                         tuple(table[0]["friction"]))

    def test_curriculum_level_string(self):
        cfg = make_cfg()
        self.apply(cfg, "curriculum")
        self.assertIn("domain_surface_stage", cfg.curriculum)
        self.assertGreaterEqual(len(cfg.curriculum["domain_surface_stage"].params["stages"]), 2)

    def test_play_removes_pushes_and_pins_surface(self):
        cfg = make_cfg()
        self.apply(cfg, "low", play=True)
        self.assertNotIn("push_robot", cfg.events)
        surface = cfg.events["surface_friction"]
        lo, hi = surface.params["friction_range"]
        self.assertAlmostEqual(lo, hi)
        self.assertTrue(surface.params["play"])
        self.assertNotIn("domain_surface_stage", cfg.curriculum)
        actuator = cfg.scene.entities["robot"].articulation.actuators[0]
        self.assertAlmostEqual(actuator.vin_range[0], actuator.vin_range[1])
        self.assertEqual(actuator.delay_min_lag, actuator.delay_max_lag)

    def test_play_keeps_an_existing_pin(self):
        actuator = FakeActuator(vin=(6.0, 6.0), delay=(4, 4))
        cfg = make_cfg(actuator=actuator)
        self.apply(cfg, "low", play=True)
        self.assertEqual(actuator.vin_range, (6.0, 6.0))
        self.assertEqual((actuator.delay_min_lag, actuator.delay_max_lag), (4, 4))

    def test_missing_reference_event_raises(self):
        for name in ("encoder_bias", "randomize_wheel_friction", "randomize_com",
                     "randomize_mass_inertia", "randomize_head_com", "reset_base"):
            cfg = make_cfg()
            cfg.events.pop(name)
            with self.assertRaises(RuntimeError) as ctx:
                self.apply(cfg, "low")
            self.assertIn(name, str(ctx.exception))

    def test_missing_push_is_an_error_in_training_but_not_in_play(self):
        cfg = make_cfg()
        cfg.events.pop("push_robot")
        with self.assertRaises(RuntimeError):
            self.apply(cfg, "low", play=False)
        cfg = make_cfg()
        cfg.events.pop("push_robot")
        self.apply(cfg, "low", play=True)          # already removed by roller_env

    def test_non_imu_observation_is_rejected(self):
        cfg = make_cfg()
        cfg.observations["actor"].terms["base_ang_vel"].func = plain_gravity
        with self.assertRaises(RuntimeError):
            self.apply(cfg, "low")

    def test_missing_mjlab_raises_a_clear_error(self):
        if domain._EventTermCfg is not None:
            self.skipTest("mjlab is installed; the fallback path is unreachable")
        with self.assertRaises(RuntimeError) as ctx:
            domain.apply_domain(make_cfg(), "low")
        self.assertIn("mjlab", str(ctx.exception))


# ---------------------------------------------------------------------------
# The ground + tyre write and the max-mixing trap
# ---------------------------------------------------------------------------
class TestSurfaceWrite(unittest.TestCase):
    def setUp(self):
        self.n = 4
        self.ngeom = 12
        self.gf = torch.full((self.n, self.ngeom, 3), 1.0)
        self.ground = [0, 1]
        self.wheel = [4, 5, 6, 7]

    def test_both_sides_written_and_only_slide_touched(self):
        mu = torch.tensor([0.20, 0.30, 0.40, 0.50])
        domain.write_surface_friction(self.gf, list(range(self.n)), self.ground, self.wheel, mu)
        for env in range(self.n):
            self.assertTrue(torch.allclose(self.gf[env, self.ground, 0], mu[env].expand(2)))
            self.assertTrue(torch.allclose(self.gf[env, self.wheel, 0], mu[env].expand(4)))
            # torsional / rolling components keep the XML defaults on both sides
            self.assertTrue(torch.allclose(self.gf[env, self.ground, 1:], torch.full((2, 2), 1.0)))
            self.assertTrue(torch.allclose(self.gf[env, self.wheel, 1:], torch.full((4, 2), 1.0)))

    def test_write_is_absolute_not_accumulating(self):
        domain.write_surface_friction(self.gf, [0, 1], self.ground, self.wheel,
                                      torch.tensor([0.2, 0.2]))
        domain.write_surface_friction(self.gf, [0, 1], self.ground, self.wheel,
                                      torch.tensor([0.3, 0.3]))
        self.assertTrue(torch.allclose(self.gf[:2, self.ground, 0], torch.full((2, 2), 0.3)))

    def test_partial_write_leaves_other_worlds_alone(self):
        domain.write_surface_friction(self.gf, [0, 2], self.ground, self.wheel,
                                      torch.tensor([0.2, 0.4]))
        self.assertTrue(torch.allclose(self.gf[1, self.ground, 0], torch.ones(2)))
        self.assertTrue(torch.allclose(self.gf[3, self.wheel, 0], torch.ones(4)))
        self.assertTrue(torch.allclose(self.gf[2, self.wheel, 0], torch.full((4,), 0.4)))

    def test_one_sided_write_is_the_mujoco_max_trap(self):
        """Writing only the tyre leaves the floor at 1.0, so max() ignores 0.2."""
        self.gf[:, self.wheel, 0] = 0.2
        effective = domain.effective_contact_friction(
            self.gf[:, self.ground, 0], self.gf[:, self.wheel, 0]
        )
        self.assertTrue(torch.allclose(effective, torch.ones_like(effective)))
        domain.write_surface_friction(self.gf, list(range(self.n)), self.ground, self.wheel,
                                      torch.full((self.n,), 0.2))
        effective = domain.effective_contact_friction(
            self.gf[:, self.ground, 0], self.gf[:, self.wheel, 0]
        )
        self.assertTrue(torch.allclose(effective, torch.full_like(effective, 0.2)))

    def test_empty_ids_fail_loudly(self):
        with self.assertRaises(ValueError):
            domain.write_surface_friction(self.gf, [0], [], self.wheel, torch.tensor([0.2]))
        with self.assertRaises(ValueError):
            domain.write_surface_friction(self.gf, [0], self.ground, [], torch.tensor([0.2]))


# ---------------------------------------------------------------------------
# verify_domain on a fake env
# ---------------------------------------------------------------------------
class FakeEventManager:
    def __init__(self, terms):
        self.terms = terms

    def get_term_cfg(self, name):
        if name not in self.terms:
            raise KeyError(name)
        return self.terms[name]


class FakeMjModel:
    def __init__(self, n_joints=8, n_wheels=4):
        self.njnt = n_joints
        self.jnt_dofadr = list(range(n_joints))
        self._names = [f"passive_{i}_wheel" if i < n_wheels else f"leg_{i}" for i in range(n_joints)]


def fake_mujoco_module():
    module = types.ModuleType("mujoco")
    module.mjtObj = SimpleNamespace(mjOBJ_JOINT=1)
    module.mj_id2name = lambda model, objtype, index: (
        model._names[index] if 0 <= index < len(model._names) else None
    )
    module.mjtGeom = SimpleNamespace(mjGEOM_PLANE=6, mjGEOM_HFIELD=7)
    return module


def make_fake_env(n=3, play=False, friction_range=(0.20, 0.35), mu=None):
    ngeom, ndof = 12, 8
    geom_friction = torch.full((n, ngeom, 3), 1.0)
    ground, wheel = [0, 1], [4, 5, 6, 7]
    mu = torch.tensor([0.28, 0.24, 0.31]) if mu is None else torch.as_tensor(mu, dtype=torch.float32)
    geom_friction[:, ground, 0] = mu.reshape(-1, 1)
    geom_friction[:, wheel, 0] = mu.reshape(-1, 1)
    dof = torch.tensor([[0.0012, 0.0013, 0.0014, 0.0015, 0.01, 0.02, 0.03, 0.04]] * n)
    bearing_range = (0.0009, 0.0020)

    applied = {
        "level": 0.5, "stage": "low", "play": bool(play),
        "friction_range": [float(friction_range[0]), float(friction_range[1])],
        "bearing_range": list(bearing_range),
        "encoder_bias": [-0.01875, 0.01875],
        "imu_deg": 7.0,
        "mass_scale": [0.94, 1.06],
        "push_mps": None if play else [-0.225, 0.225],
        "com_ranges": [-0.003, 0.003],
        "head_com_ranges": [-0.003, 0.003],
        "actuators": [{"index": 0, "vin_range": [6.0, 6.0] if play else [5.55, 6.15],
                       "delay": [4, 4] if play else [2, 7]}],
        "rated": [{"index": 0, "vin_lo": 5.7, "vin_hi": 6.15, "vin_min": 5.4,
                   "delay": [2, 6], "kp_fw": 5.0}],
        "curriculum": None,
        "plan": domain.plan_dict(domain.resolve_plan(0.5, play=play)),
    }
    terms = {
        "surface_friction": FakeEventTerm(params={"friction_range": tuple(friction_range)}),
        "randomize_wheel_friction": FakeEventTerm(params={"ranges": bearing_range}),
        "encoder_bias": FakeEventTerm(params={"bias_range": (-0.01875, 0.01875)}),
    }
    if not play:
        terms["push_robot"] = FakeEventTerm(params={"velocity_range": {"x": (-0.225, 0.225)}})

    live = SimpleNamespace(cfg=FakeActuator(vin=(6.0, 6.0) if play else (5.55, 6.15),
                                            delay=(4, 4) if play else (2, 7)))
    model = SimpleNamespace(geom_friction=geom_friction, dof_frictionloss=dof)
    env = SimpleNamespace(
        sim=SimpleNamespace(model=model, mj_model=FakeMjModel()),
        event_manager=FakeEventManager(terms),
        scene={"robot": SimpleNamespace(actuators=[live])},
        num_envs=n,
    )
    env.domain_ledger = {
        "friction": mu.clone(),
        "ground_ids": ground,
        "wheel_ids": wheel,
        "ground_names": ["terrain/plane", "terrain/plane"],
        "wheel_names": [f"tire/{i}" for i in range(4)],
        "friction_range": tuple(friction_range),
        "play": bool(play),
        "level": 0.5,
        "plan": applied,
        "calls": 1,
        "samples": n,
        "warnings": [],
    }
    return env


class TestVerify(unittest.TestCase):
    def verify(self, env, **kw):
        with mock.patch.dict(sys.modules, {"mujoco": fake_mujoco_module()}):
            return domain.verify_domain(env, **kw)

    def test_accepts_a_correct_sampling(self):
        env = make_fake_env()
        report = self.verify(env, strict=True)
        self.assertTrue(report["ok"], report["failures"])
        self.assertEqual(report["worlds"], 3)
        self.assertEqual(len(report["per_env"]["friction"]), 3)
        self.assertEqual(len(report["per_env"]["bearing"][0]), 4)
        self.assertTrue(all(c["ok"] for c in report["checks"]))
        names = {c["name"] for c in report["checks"]}
        self.assertIn("max_mixing_effective", names)
        self.assertIn("bearing_per_wheel_spread", names)
        self.assertIn("push_present_in_train", names)

    def test_rejects_a_one_sided_write(self):
        env = make_fake_env()
        env.sim.model.geom_friction[:, 0, 0] = 1.0
        with self.assertRaises(AssertionError) as ctx:
            self.verify(env, strict=True)
        text = str(ctx.exception)
        self.assertIn("max_mixing_effective", text)

    def test_rejects_an_out_of_range_sample(self):
        env = make_fake_env(friction_range=(0.10, 0.20))   # sampled 0.24..0.31
        with self.assertRaises(AssertionError) as ctx:
            self.verify(env, strict=True)
        self.assertIn("friction_in_range", str(ctx.exception))

    def test_rejects_missing_spread(self):
        env = make_fake_env(mu=[0.25, 0.25, 0.25])
        env.sim.model.geom_friction[:, [0, 1], 0] = 0.25
        env.sim.model.geom_friction[:, [4, 5, 6, 7], 0] = 0.25
        with self.assertRaises(AssertionError) as ctx:
            self.verify(env, strict=True)
        self.assertIn("per_env_spread", str(ctx.exception))

    def test_rejects_out_of_range_bearing(self):
        env = make_fake_env()
        env.sim.model.dof_frictionloss[:, 0] = 0.01
        with self.assertRaises(AssertionError) as ctx:
            self.verify(env, strict=True)
        self.assertIn("bearing_in_range", str(ctx.exception))

    def test_rejects_missing_push_while_training(self):
        env = make_fake_env()
        env.event_manager.terms.pop("push_robot")
        with self.assertRaises(AssertionError) as ctx:
            self.verify(env, strict=True)
        self.assertIn("push_present_in_train", str(ctx.exception))

    def test_play_env_must_be_pinned_without_pushes(self):
        env = make_fake_env(play=True, friction_range=(0.275, 0.275),
                            mu=[0.275, 0.275, 0.275])
        report = self.verify(env, strict=True)
        self.assertTrue(report["ok"], report["failures"])
        env.event_manager.terms["push_robot"] = FakeEventTerm()
        env.domain_ledger["play"] = True
        with self.assertRaises(AssertionError) as ctx:
            self.verify(env, strict=True)
        self.assertIn("push_removed_in_play", str(ctx.exception))

    def test_missing_ledger_fails(self):
        env = make_fake_env()
        del env.domain_ledger
        with self.assertRaises(AssertionError) as ctx:
            self.verify(env, strict=True)
        self.assertIn("no domain ledger", str(ctx.exception))
        report = self.verify(env, strict=False)
        self.assertFalse(report["ok"])

    def test_expected_level_is_checked(self):
        env = make_fake_env()
        self.assertTrue(self.verify(env, expected=0.5, strict=True)["ok"])
        with self.assertRaises(AssertionError):
            self.verify(env, expected=1.0, strict=True)


# ---------------------------------------------------------------------------
# Optional real-simulator check (skipped unless the training venv is present)
# ---------------------------------------------------------------------------
try:  # pragma: no cover - depends on the machine
    import roller_env  # noqa: F401

    HAS_ENV = True
    ENV_ERROR = ""
except Exception as error:  # pragma: no cover
    HAS_ENV = False
    ENV_ERROR = f"{type(error).__name__}: {error}"


@unittest.skipUnless(HAS_ENV, f"mjlab env unavailable: {globals().get('ENV_ERROR', '')}")
class TestRealEnv(unittest.TestCase):
    """Real worlds: the sampled coefficient must actually reach geom_friction."""

    N = 2

    def test_sampling_reaches_every_world(self):
        import roller_env
        from mjlab.envs import ManagerBasedRlEnv

        cfg = roller_env.make_cfg(play=False, stage="angle")
        domain.apply_domain(cfg, "low", play=False)
        cfg.scene.num_envs = self.N
        cfg.seed = 7
        env = ManagerBasedRlEnv(cfg, device="cuda:0" if torch.cuda.is_available() else "cpu")
        try:
            env.reset()
            report = domain.verify_domain(env, expected=0.5)
        finally:
            env.close()
        self.assertTrue(report["ok"], report["failures"])
        values = set(round(v, 6) for v in report["per_env"]["friction"])
        self.assertGreaterEqual(len(values), 2, f"all worlds sampled the same friction: {values}")
        self.assertTrue(all(0.20 - 1e-6 <= v <= 0.35 + 1e-6 for v in values), values)
        self.assertGreaterEqual(len(report["per_env"]["bearing"]), self.N)


if __name__ == "__main__":
    unittest.main(verbosity=2)
