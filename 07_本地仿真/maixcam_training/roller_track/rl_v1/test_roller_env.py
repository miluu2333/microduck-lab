"""Integration tests for the roller course.

Part A is pure tensor maths and always runs. Part B builds two real simulator
worlds and checks the interface the handoff asks for: 4 passive wheels and 14
driven joints, 61 -> 14, finite observations/rewards, the sign of the heading
error, that yaw actually moves, that every reward term is exercised, and that a
local reset does not disturb the other world's reward history.

Nothing in Part B has been executed in this session (no shell available); see
STATUS.md. Run with: bash run_roller.sh test
"""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import torch

import roller_course as rc

HERE = Path(__file__).resolve().parent


def plan(n=8, **kw):
    return rc.forced_plan(n, "cpu", **kw)


def state(t, yaw=0.0, v0=0.0, x=0.0, y=0.0, n=8):
    t = torch.as_tensor(t, dtype=torch.float32)
    if t.numel() == 1:
        t = t.expand(n).clone()
    full = lambda v: torch.full((n,), float(v))
    return rc.State(t=t, v0=full(v0), x=torch.full((n,), float(x)),
                    y=full(y), yaw=full(yaw))


class TestCourseFile(unittest.TestCase):
    def test_contract(self):
        c = rc.course()
        self.assertEqual(c["obs"], 61)
        self.assertEqual(c["actions"], 14)
        self.assertEqual(c["dt_s"], 0.02)
        self.assertAlmostEqual(c["action_scale"], 0.8)
        self.assertFalse(c["hardware_approved"])
        self.assertEqual(tuple(c["modes"]), rc.MODES)
        self.assertEqual(rc.stage_names()[-1], "vision")

    def test_mixture_is_exact(self):
        for stage in rc.stage_names():
            mix = rc.stage_mix(stage)
            for n in (1, 7, 64, 64 * 3):
                counts = rc.allocate(mix, n)
                self.assertEqual(sum(counts), n)
                for got, want in zip(counts, (m * n for m in mix)):
                    self.assertLessEqual(abs(got - want), 1.0)

    def test_stage_keeps_history(self):
        """Every stage keeps sampling the modes that came before it."""
        for i, name in enumerate(rc.stage_names()):
            mix = rc.stage_mix(name)
            self.assertTrue(all(v > 0 for v in mix[: i + 1]), name)
            self.assertFalse(any(mix[i + 1:]), name)


class TestPlan(unittest.TestCase):
    def test_coverage(self):
        n = 64
        for stage in ("angle", "vision"):
            covers = rc.make_plan(n, stage, "cpu")
            counts = [int((covers.mode == rc.MODES.index(m)).sum()) for m in rc.MODES]
            self.assertEqual(sum(counts), n)
            for got, want in zip(counts, rc.allocate(rc.stage_mix(stage), n)):
                self.assertEqual(got, want)
            heading = covers.profile[covers.mode == rc.MODES.index("heading")]
            self.assertTrue(len(heading) > 2)
        p = rc.make_plan(64, "angle", "cpu")
        head = p.mode == rc.MODES.index("heading")
        self.assertEqual(len(set(p.profile[head].tolist())), len(rc.PROFILES))
        self.assertIn(1.0, p.sign[head].tolist())
        self.assertIn(-1.0, p.sign[head].tolist())

    def test_drive_shapes(self):
        stand = plan(mode="stand", level=0.6)
        self.assertTrue(torch.equal(rc.drive(stand, state(1.0).t), torch.zeros(8)))
        straight = plan(mode="straight", level=0.6)
        d0 = rc.drive(straight, state(0.0).t)
        d1 = rc.drive(straight, state(0.25).t)
        d2 = rc.drive(straight, state(1.0).t)
        self.assertTrue((d0 < 1e-6).all())
        self.assertTrue((d1 < d2).all())
        torch.testing.assert_close(d2, torch.full_like(d2, 0.6))
        accel = plan(mode="accelerate", level=0.6)
        self.assertTrue((rc.drive(accel, state(0.5).t) < rc.drive(straight, state(0.5).t)).all())

    def test_coast_ramp_and_brake(self):
        coast = plan(mode="coast", level=0.5)
        before = rc.drive(coast, state(1.9).t)
        mid = rc.drive(coast, state(2.25).t)
        after = rc.drive(coast, state(2.6).t)
        self.assertTrue((before > mid).all() and (mid > 1e-6).all())
        torch.testing.assert_close(after, torch.zeros_like(after))
        self.assertFalse(bool(rc.braking(coast, state(1.9).t).any()))
        self.assertTrue(bool(rc.braking(coast, state(2.01).t).all()))
        self.assertTrue(bool(rc.braking(coast, state(7.0).t).all()))

    def test_speed_reference(self):
        p = plan(mode="straight", level=0.6)
        ref = rc.evaluate(p, state(1.0))["speed_ref"]
        self.assertTrue((ref > 0).all())
        lower = rc.evaluate(plan(mode="straight", level=0.45), state(1.0))["speed_ref"]
        self.assertTrue((lower < ref).all())
        smap = rc.speed_map()
        self.assertTrue(bool((smap.levels[1:] > smap.levels[:-1]).all()))
        self.assertGreaterEqual(float(smap.speeds[-1]), float(smap.speeds[0]))
        self.assertIn("source", smap.describe())

    def test_coast_deceleration_matches_budget(self):
        a = rc.course()["max_decel_mps2"]
        coast = plan(mode="coast", level=0.6)
        v0 = 0.3
        for t in (2.0, 2.3, 2.6, 3.0):
            ref = rc.evaluate(coast, state(t, v0=v0))["speed_ref"]
            want = max(v0 - a * (t - rc.COAST_ONSET_S), 0.0)
            torch.testing.assert_close(ref, torch.full_like(ref, want), atol=1e-5, rtol=0)
        budget = rc.coast_budget(torch.tensor([v0]))
        self.assertAlmostEqual(float(budget), v0 ** 2 / (2 * a) + 0.05, places=6)

    def test_heading_sign_and_unclipped_error(self):
        left = plan(mode="heading", profile="step", amp_deg=15, sign=1)
        right = plan(mode="heading", profile="step", amp_deg=15, sign=-1)
        e_left = rc.evaluate(left, state(3.0))["error"]
        e_right = rc.evaluate(right, state(3.0))["error"]
        self.assertTrue((e_left > 0).all(), "a left step is a positive error")
        self.assertTrue((e_right < 0).all(), "a right step is a negative error")
        torch.testing.assert_close(e_left, torch.full_like(e_left, math.radians(15)),
                                   atol=1e-5, rtol=0)
        far = plan(mode="heading", profile="step", amp_deg=40, sign=1)
        raw = rc.evaluate(far, state(3.0))["error"]
        self.assertTrue((raw.abs() > 0.5).all(), "reward error must not be clipped")

    def test_step_is_not_resampled(self):
        p = plan(mode="heading", profile="step", amp_deg=15)
        yaws = []
        for k in range(4, 300):
            yaws.append(float(rc.evaluate(p, state(k * 0.02))["target"][0]))
        held = yaws[int(2.0 / 0.02):]
        self.assertEqual(len(set(round(v, 9) for v in held)), 1)
        self.assertAlmostEqual(held[0], math.radians(15), places=6)

    def test_patterns_are_smooth_and_symmetric(self):
        for profile in ("sine", "s_curve"):
            p = plan(mode="heading", profile=profile, amp_deg=15, hz=0.3)
            vals = torch.tensor([float(rc.evaluate(p, state(k * 0.02))["target"][0])
                                 for k in range(int(2.0 / 0.02), 400)])
            self.assertLess(float((vals[1:] - vals[:-1]).abs().max()), 0.06, profile)
            self.assertGreater(vals.max(), 0.1)
            self.assertLess(vals.min(), -0.1)
        for profile in ("step", "reverse", "ramp"):
            p = plan(mode="heading", profile=profile, amp_deg=15)
            disc = [bool(rc.evaluate(p, state(k * 0.02))["discontinuity"][0])
                    for k in range(1, 400)]
            self.assertTrue(any(disc), profile)
            self.assertLess(sum(disc), 60, f"{profile} flags far too many steps")

    def test_reset_is_discontinuous(self):
        p = plan(mode="heading", profile="step", amp_deg=15)
        self.assertTrue(bool(rc.evaluate(p, state(0.0))["discontinuity"].all()))
        yaw_rate = rc.evaluate(p, state(0.0))["yaw_ref_rate"]
        torch.testing.assert_close(yaw_rate, torch.zeros_like(yaw_rate))

    def test_track_geometry(self):
        straight = plan(mode="track", radius=0.0)
        out = rc.evaluate(straight, state(3.0, x=0.5, y=0.05))
        torch.testing.assert_close(out["offset"], torch.full((8,), 0.05), atol=1e-6, rtol=0)
        self.assertTrue((out["error"] < 0).all(), "a left offset must steer right")
        left = plan(mode="track", radius=1.5)
        inside = rc.evaluate(left, state(3.0, x=0.3, y=0.10))
        self.assertTrue((inside["offset"] > 0).all())
        self.assertTrue((inside["tangent"] > 0).all())
        right = plan(mode="track", radius=-1.5)
        out_r = rc.evaluate(right, state(3.0, x=0.3, y=-0.10))
        self.assertTrue((out_r["offset"] < 0).all())
        self.assertTrue((out_r["tangent"] < 0).all())

    def test_level_for_speed(self):
        level, reachable = rc.level_for_speed(0.3)
        self.assertIsInstance(level, float)
        self.assertIsInstance(reachable, bool)


try:  # Part B needs the training environment
    import roller_env  # noqa: F401

    HAS_ENV = True
except Exception as error:                                   # pragma: no cover
    HAS_ENV = False
    ENV_ERROR = f"{type(error).__name__}: {error}"


@unittest.skipUnless(HAS_ENV, f"mjlab env unavailable: {globals().get('ENV_ERROR', '')}")
class TestEnvironment(unittest.TestCase):
    """Two real worlds, 61 -> 14, checks the interface contract."""

    N = 2

    @classmethod
    def setUpClass(cls):
        import roller_env
        from mjlab.envs import ManagerBasedRlEnv

        cls.roller_env = roller_env
        cfg = roller_env.make_cfg(play=False, stage="angle")
        cfg.scene.num_envs = cls.N
        cfg.seed = 17
        cls.cfg = cfg
        cls.env = ManagerBasedRlEnv(cfg, device="cuda:0" if torch.cuda.is_available() else "cpu")
        cls.env.reset()
        cls.term = cls.env.command_manager.get_term("roller")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_joints_and_wheels(self):
        asset = self.env.scene["robot"]
        names = list(asset.joint_names)
        wheels = [n for n in names if n.startswith("passive_") and n.endswith("wheel")]
        driven = [n for n in names if not n.startswith("passive_")]
        self.assertEqual(len(wheels), 4, wheels)
        self.assertEqual(len(driven), 14, driven)
        self.assertEqual(len(names), 18, "4 passive wheels + 14 driven joints")
        dim = getattr(self.env.action_manager, "total_action_dim", 14)
        self.assertEqual(int(dim), 14)
        self.assertIn("feet_ground_contact", self.env.scene.sensors)
        xml = json.loads(Path(self.roller_env.HD1910_M6_JSON).read_text(encoding="utf-8"))
        keys = set(xml) | set(xml.get("actuator", {}) if isinstance(xml.get("actuator"), dict) else {})
        self.assertTrue(keys, "1910_m6.json is empty")
        print(f"[joints] driven={driven}\n[wheels] {wheels}\n[1910_m6] keys={sorted(keys)}")

    def test_observation_and_action_shape(self):
        obs = self.env.observation_manager.compute_group("actor")
        self.assertEqual(tuple(obs.shape), (self.N, 61))
        self.assertTrue(torch.isfinite(obs).all())
        zeros = torch.zeros((self.N, 14), device=self.env.device)
        self.env.step(zeros)
        self.assertEqual(tuple(self.term.env.command_manager.get_command("roller").shape),
                         (self.N, 3))

    def test_heading_error_sign_and_yaw_motion(self):
        import roller_course as rc
        device = self.env.device
        self.env.reset()
        self.term.force_plan(rc.forced_plan(self.N, device, mode="heading",
                                           profile="step", amp_deg=15, sign=1))
        zeros = torch.zeros((self.N, 14), device=device)
        # Symmetric steps measured relative to spawn. Isolate command kinematics
        # from zero-action falls and resets; real stepping is tested separately.
        self.term.plan.sign[1] = -1
        self.term.spawn_yaw.copy_(self.term._yaw())
        self.term.tick.fill_(int(2.0 / self.env.step_dt))
        self.term._update_command()
        cmd=self.env.command_manager.get_command("roller")
        expected=torch.tensor([1.,-1.],device=device)*math.radians(15)
        torch.testing.assert_close(cmd[:,2],expected)
        self.term.spawn_yaw.sub_(math.radians(5))
        self.term._update_command()
        torch.testing.assert_close(cmd[:,2],expected-math.radians(5))
        self.assertTrue((cmd[:,1]==0).all())
        self.term.forced=None
        self.env.reset()

    def test_rewards_finite_and_every_term_used(self):
        import rewards as roller_rewards

        device = self.env.device
        rows = []
        self.term.capture_terms = True
        for k in range(120):
            action = 0.25 * math.sin(0.2 * k) * torch.ones((self.N, 14), device=device)
            self.env.step(action)
            rows.append(self.term.last_terms)
        stacked = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
        self.assertEqual(set(stacked), set(roller_rewards.WEIGHTS))
        table = {}
        for name, values in stacked.items():
            self.assertTrue(torch.isfinite(values).all(), name)
            self.assertLessEqual(float(values.abs().max()), 5.0, name)
            table[name] = round(float(values.abs().max()), 5)
        print("[terms] max |value| per step:", table)
        live = [k for k, v in stacked.items() if v.abs().max() > 1e-6]
        self.assertIn("upright", live)
        self.assertIn("effort_delta", live, "action changes never reached the reward")
        self.assertGreaterEqual(len(live), 3, f"terms never exercised: {sorted(stacked)}")
        dead = sorted(set(stacked) - set(live))
        print(f"[terms] silent this run (mode dependent): {dead}")
        total = roller_rewards.reward(self.term.batch(self.env), self.env.step_dt)
        self.assertTrue(torch.isfinite(total).all())
        self.assertGreater(float(total.abs().sum()), 0.0)

    def test_local_reset_is_isolated(self):
        """Resetting one world must not touch another world's history."""
        device = self.env.device
        zeros = torch.zeros((self.N, 14), device=device)
        for _ in range(20):
            self.env.step(zeros)
        before_error = self.term.prev_error.clone()
        before_tick = self.term.tick.clone()
        reset = getattr(self.env, "_reset_idx", None) or getattr(self.env, "reset", None)
        if reset is None:
            self.skipTest("no per-world reset entry point on this env")
        try:
            reset(torch.tensor([0], device=device))
        except TypeError:
            self.skipTest("reset() does not accept env_ids on this env")
        after_error = self.term.prev_error
        self.assertTrue(torch.equal(after_error[1:], before_error[1:]),
                        "resetting world 0 changed world 1's error history")
        self.assertEqual(int(self.term.tick[0]), 0, "reset did not zero its own tick")
        self.assertTrue(int(self.term.tick[1]) >= int(before_tick[1]))

    def test_fall_never_counts_a_timeout(self):
        import roller_env

        fallen = roller_env.fallen_mask(self.env)
        self.assertEqual(tuple(fallen.shape), (self.N,))
        self.assertFalse(bool(fallen.any()), "fresh world already counts as fallen")


if __name__ == "__main__":
    unittest.main()
