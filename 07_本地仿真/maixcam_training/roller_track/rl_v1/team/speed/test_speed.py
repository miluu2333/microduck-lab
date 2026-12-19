"""Unit tests for team/speed/speed.py - pure torch, no simulator, no I/O.

Run from this directory:  python test_speed.py     (or python -m unittest -v)
Nothing here has been executed yet; see STATUS.md.
"""
from __future__ import annotations

import json
import math
import unittest
from dataclasses import fields
from pathlib import Path

import torch

import speed as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BOOL_FIELDS = ("brake", "fallen", "discontinuity")
MAP = sp.placeholder_speed()          # explicit placeholder; never quoted as data


def t(*vals, dtype=torch.float32):
    return torch.tensor(vals, dtype=dtype)


def batch(n: int = 4, **kw):
    """Batch with a matched-speed-at-target default, overridable per field."""
    z = torch.zeros(n)
    d = {f.name: z.clone() for f in fields(sp.Batch)}
    for key in BOOL_FIELDS:
        d[key] = z.bool()
    d["wheel"] = z.clone()
    d["mu"] = z + 0.35
    d["target"] = z + 0.60
    d["stage_target"] = z + 0.60
    d["drive"] = z + 0.127
    d["drive_ref"] = z + 0.127
    d["v"] = z + 0.60
    d["vx"] = z + 0.60
    d["wheel"] = z + 0.60
    for key, value in kw.items():
        if key == "wheel" and value is None:
            d[key] = None
        elif key in BOOL_FIELDS:
            d[key] = torch.full_like(d[key], bool(value), dtype=torch.bool)
        else:
            d[key] = torch.full_like(d[key], float(value))
    return sp.Batch(**d)


def state(n: int = 4, time: float = 1.0, v0: float = 0.0, speed: float = 0.0,
          mu=None):
    mu_t = None if mu is None else torch.full((n,), float(mu))
    return sp.State(t=torch.full((n,), float(time)), v0=torch.full((n,), float(v0)),
                    speed=torch.full((n,), float(speed)), mu=mu_t)


class TestContract(unittest.TestCase):
    def test_frozen_shape(self):
        self.assertEqual(sp.OBS_DIM, 61)
        self.assertEqual(sp.COMMAND_DIM, 3)
        self.assertEqual(sp.CMD_SLICE, slice(48, 51))
        self.assertEqual(sp.CMD_SLICE.start, 48)
        self.assertEqual(sp.CMD_SLICE.stop, 51)
        self.assertAlmostEqual(sp.DRIVE_MAX, 0.6)
        self.assertAlmostEqual(sp.ERROR_CLIP, 0.5)
        self.assertAlmostEqual(sp.DT, 0.02)

    def test_check_obs(self):
        sp.check_obs(torch.zeros(2, 61))
        sp.check_obs(torch.zeros(61))
        with self.assertRaises(ValueError):
            sp.check_obs(torch.zeros(2, 62))
        with self.assertRaises(ValueError):
            sp.check_obs(torch.zeros(2, 60))

    def test_command_slots(self):
        out = dict(drive=t(0.05, 0.40, 0.60))
        err = t(0.0, 1.0, -2 * math.pi - 0.2)
        cmd = sp.cmd3(out, err)
        self.assertEqual(tuple(cmd.shape), (3, 3))
        torch.testing.assert_close(cmd[:, 0], out["drive"], atol=0, rtol=0)
        self.assertTrue(bool((cmd[:, 1] == 0).all()))
        torch.testing.assert_close(cmd[:, 2], t(0.0, 0.5, -0.2), atol=1e-6, rtol=0)
        self.assertTrue(bool((cmd[:, 2].abs() <= sp.ERROR_CLIP + 1e-9).all()))

    def test_command_view_and_decode_from_obs(self):
        obs = torch.zeros(4, sp.OBS_DIM)
        want = t(0.15, 0.60, 1.50, 2.20)
        drives = MAP.drive(want)
        obs[:, 48] = drives
        view = sp.command_view(obs)
        self.assertEqual(tuple(view.shape), (4, 3))
        torch.testing.assert_close(view[:, 0], drives)
        torch.testing.assert_close(sp.decode_speed(obs, MAP), want, atol=1e-3, rtol=0)
        torch.testing.assert_close(sp.decode_speed(view, MAP), want, atol=1e-3, rtol=0)

    def test_course_json_contract(self):
        path = ROOT / "course.json"
        if not path.exists():
            self.skipTest(f"{path} not present")
        c = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(c["obs"], sp.OBS_DIM)
        self.assertEqual(c["actions"], 14)
        self.assertAlmostEqual(c["dt_s"], sp.DT)
        self.assertAlmostEqual(c["clip_rad"], sp.ERROR_CLIP)
        self.assertAlmostEqual(c["max_decel_mps2"], sp.A_STOP)
        self.assertEqual(tuple(c["radius_m"]), sp.RADII_M)
        self.assertEqual(c["hardware_approved"], False)


class TestTargets(unittest.TestCase):
    def test_ladder(self):
        tgt = sp.SPEED_TARGETS_MPS
        self.assertGreaterEqual(len(tgt), 8)
        self.assertAlmostEqual(tgt[0], 0.15)
        self.assertAlmostEqual(tgt[-1], 2.20)
        self.assertTrue(all(b > a for a, b in zip(tgt, tgt[1:])))
        self.assertTrue(all(v > 0.0 for v in tgt))
        self.assertGreater(tgt[-1], 3.0 * sp.DRIVE_MAX,
                           "the top target is physical m/s, not a drive value")


class TestDriveSpeed(unittest.TestCase):
    """The core anti-confusion contract: drive is not speed."""

    def setUp(self):
        self.map = MAP

    def test_placeholder_is_unverified(self):
        d = self.map.describe()
        self.assertFalse(d["verified"])
        self.assertIn("placeholder", d["source"])
        self.assertAlmostEqual(d["max_drive"], sp.DRIVE_MAX)
        self.assertAlmostEqual(d["deadband_drive"], 0.05 / 1.95, places=6)

    def test_zero_drive_has_a_zero_speed_knot(self):
        """Regression for 'the table must start at drive 0' (18 failures)."""
        self.assertEqual(float(self.map.levels[0]), 0.0)
        self.assertEqual(float(self.map.speeds[0]), 0.0)
        self.assertAlmostEqual(float(self.map.speeds[1]), 0.0, places=6)
        self.assertAlmostEqual(float(self.map.levels[1]), 0.05 / 1.95, places=6)
        self.assertAlmostEqual(float(self.map.speed(t(0.0))), 0.0, places=6)
        self.assertAlmostEqual(float(self.map.drive(t(0.0))), 0.0, places=6)
        before = float(self.map.deadband_drive) * 0.5
        self.assertAlmostEqual(float(self.map.speed(t(before))), 0.0, places=6)
        self.assertGreater(float(self.map.speed(t(0.6))), 2.2)

    def test_drive_06_is_not_06_mps(self):
        v = self.map.speed(t(0.6))
        self.assertGreater(float(v), 2.2)
        self.assertNotAlmostEqual(float(v), 0.6, places=3)
        self.assertAlmostEqual(self.map.speed(t(0.0)).item(), 0.0, places=6)
        self.assertAlmostEqual(self.map.speed(t(0.01)).item(), 0.0, places=6)

    def test_monotone_and_roundtrip(self):
        grid = torch.linspace(0.0, sp.DRIVE_MAX, 61)
        v = self.map.speed(grid)
        self.assertTrue(bool((v[1:] >= v[:-1]).all()))
        for target in sp.SPEED_TARGETS_MPS:
            code = self.map.drive(t(target))
            self.assertGreater(float(code), 0.0)
            self.assertLessEqual(float(code), sp.DRIVE_MAX)
            back = self.map.speed(code)
            self.assertAlmostEqual(float(back), target, delta=sp.ROUNDTRIP_TOL)

    def test_reachable(self):
        self.assertTrue(bool(self.map.reachable(t(2.20))))
        self.assertFalse(bool(self.map.reachable(t(self.map.max_speed + 0.1))))

    def test_measured_map(self):
        pts = [(0.0, 0.0), (0.2, 0.5), (0.4, 1.2), (0.6, 2.0)]
        m = sp.DriveSpeed.measured(pts, source="sim calibration")
        self.assertTrue(m.describe()["verified"])
        self.assertEqual(m.describe()["source"], "sim calibration")
        self.assertAlmostEqual(float(m.drive(t(1.2))), 0.4, places=6)
        self.assertAlmostEqual(float(m.speed(t(0.4))), 1.2, places=6)
        self.assertFalse(bool(m.reachable(t(2.2))))
        self.assertTrue(bool(m.reachable(t(2.0))))

    def test_measured_deadband_point(self):
        m = sp.DriveSpeed.measured(
            [(0.0, 0.0), (0.10, 0.0), (0.30, 0.9), (0.60, 1.9)], source="deadband run")
        self.assertAlmostEqual(m.deadband_drive, 0.10, places=6)
        self.assertAlmostEqual(float(m.speed(t(0.05))), 0.0, places=6)
        self.assertAlmostEqual(float(m.speed(t(0.09))), 0.0, places=6)
        self.assertGreater(float(m.speed(t(0.15))), 0.0)
        self.assertAlmostEqual(float(m.drive(t(0.45))), 0.20, places=6)

    def test_require_measured_gate(self):
        with self.assertRaises(sp.UnmeasuredSpeedMap):
            MAP.require_measured()
        good = sp.DriveSpeed.measured([(0.0, 0.0), (0.2, 0.5), (0.4, 1.2), (0.6, 2.0)])
        self.assertIs(good.require_measured(), good)
        self.assertTrue(good.describe()["verified"])
        self.assertFalse(good.describe()["placeholder"])

    def test_measured_rejects_bad_tables(self):
        with self.assertRaises(ValueError):
            sp.DriveSpeed.measured([(0.0, 0.0), (0.2, 1.0), (0.4, 0.9)])
        with self.assertRaises(ValueError):
            sp.DriveSpeed.measured([(0.0, 0.4)])
        with self.assertRaises(ValueError):
            sp.DriveSpeed.measured([(0.0, 0.0), (0.7, 1.0)])

    def test_drag_model_closed_form(self):
        drag = sp.DragModel()
        u = t(0.1, 0.3, 0.6)
        self.assertTrue(bool((drag.drive(drag.speed(u)) - u).abs().max() < 1e-5))
        self.assertAlmostEqual(drag.speed(t(drag.deadband_drive)).item(), 0.0, places=6)
        with self.assertRaises(ValueError):
            sp.DragModel(thrust_n_per_drive=0.0)


class TestEncoding(unittest.TestCase):
    def test_levels_are_unique(self):
        report = sp.encode_levels(MAP, allow_placeholder=True)
        self.assertTrue(report.unique, report.describe())
        self.assertFalse(report.verified)
        self.assertFalse(report.certified, "a placeholder is never certified")
        self.assertGreaterEqual(report.min_gap, sp.MIN_DRIVE_GAP)
        self.assertTrue(bool(report.feasible.all()))
        self.assertTrue(bool((report.drives > 0).all()))
        self.assertTrue(bool((report.drives <= sp.DRIVE_MAX).all()))
        self.assertTrue(bool(((report.recovered - report.targets).abs()
                              <= sp.ROUNDTRIP_TOL).all()))
        self.assertAlmostEqual(float(report.drives[-1]), 0.4882, delta=2e-3)

    def test_measured_report_is_certified(self):
        good = sp.DriveSpeed.measured([(0.0, 0.0), (0.2, 0.5), (0.4, 1.2), (0.6, 2.0)])
        report = sp.encode_levels(good, targets=(0.2, 0.4, 0.8, 1.2, 1.8))
        self.assertTrue(report.unique, report.describe())
        self.assertTrue(report.certified)

    def test_placeholder_is_refused_by_default(self):
        with self.assertRaises(sp.UnmeasuredSpeedMap):
            sp.encode_levels(MAP)
        with self.assertRaises(ValueError):
            sp.encode_levels()

    def test_levels_would_collide_on_a_weak_map(self):
        weak = sp.DriveSpeed.analytic(sp.DragModel(thrust_n_per_drive=0.5))
        report = sp.encode_levels(weak, allow_placeholder=True)
        self.assertFalse(report.unique)
        self.assertFalse(bool(report.feasible.all()))

    def test_encode_rejects_unsorted(self):
        with self.assertRaises(ValueError):
            sp.encode_levels(MAP, targets=(0.4, 0.15), allow_placeholder=True)


class TestPathLimits(unittest.TestCase):
    def test_curvature_formula(self):
        kappa = t(1.0 / 1.5)
        cap, ok = sp.curvature_limit(kappa, t(0.35))
        want = math.sqrt(sp.FRICTION_RESERVE * 0.35 * sp.G * 1.5)
        self.assertAlmostEqual(float(cap), want, places=5)
        self.assertTrue(bool(ok))

    def test_straight_is_uncapped(self):
        cap, ok = sp.curvature_limit(t(0.0), t(0.35))
        self.assertAlmostEqual(float(cap), sp.STRAIGHT_CAP_MPS, places=3)
        self.assertTrue(bool(ok))

    def test_more_friction_or_wider_arc_is_faster(self):
        kap = t(1.0 / 2.0)
        slow, _ = sp.curvature_limit(kap, t(0.15))
        fast, _ = sp.curvature_limit(kap, t(0.45))
        self.assertLess(float(slow), float(fast))
        wide, _ = sp.curvature_limit(t(1.0 / 3.0), t(0.35))
        tight, _ = sp.curvature_limit(t(1.0 / 1.5), t(0.35))
        self.assertLess(float(tight), float(wide))

    def test_corner_can_be_infeasible(self):
        cap, ok = sp.curvature_limit(t(50.0), t(0.05))
        self.assertLess(float(cap), sp.MIN_CRUISE_MPS)
        self.assertFalse(bool(ok))

    def test_stop_timeline(self):
        report = sp.stop_timeline(2.20)
        self.assertAlmostEqual(report["t_brake_s"], 1.0 + 1.5 * 2.20, places=6)
        self.assertAlmostEqual(report["decel_s"], 2.20 / sp.A_STOP, places=6)
        self.assertAlmostEqual(report["total_s"], report["t_brake_s"]
                               + report["decel_s"] + report["hold_s"], places=6)
        self.assertTrue(report["fits"])
        with self.assertRaises(ValueError):
            sp.stop_timeline(-1.0)


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.map = MAP

    def out(self, plan, st):
        return sp.evaluate(plan, st, model=self.map)

    def test_model_is_mandatory(self):
        plan = sp.forced_plan(2, "cpu", target=0.60)
        with self.assertRaises(ValueError):
            sp.evaluate(plan, state(2))
        with self.assertRaises(ValueError):
            sp.decode_speed(t(0.1, 0.1))

    def test_provenance_travels_with_the_output(self):
        out = self.out(sp.forced_plan(2, "cpu", target=0.60), state(2))
        self.assertFalse(out["verified"])
        self.assertIn("placeholder", out["source"])

    def test_straight_keeps_the_target(self):
        plan = sp.forced_plan(4, "cpu", target=1.15)
        out = self.out(plan, state(4, time=1.0, speed=1.15))
        torch.testing.assert_close(out["target"], t(1.15, 1.15, 1.15, 1.15),
                                   atol=1e-6, rtol=0)
        torch.testing.assert_close(out["drive"], self.map.drive(t(1.15)).expand(4),
                                   atol=1e-6, rtol=0)
        self.assertTrue(bool(out["feasible"].all()))
        self.assertFalse(bool(out["brake"].any()))
        self.assertFalse(bool(out["over_cap"].any()))

    def test_curvature_lowers_target_and_drive(self):
        plan = sp.forced_plan(4, "cpu", target=2.20, radius=1.5)
        out = self.out(plan, state(4, time=1.0, speed=1.6, mu=0.30))
        want = math.sqrt(sp.FRICTION_RESERVE * 0.30 * sp.G * 1.5)
        torch.testing.assert_close(out["target"], torch.full((4,), want),
                                   atol=1e-5, rtol=0)
        self.assertTrue(bool((out["drive"] < self.map.drive(t(2.20))).all()))
        self.assertTrue(bool(out["curve_ok"].all()))
        self.assertTrue(bool(out["feasible"].all()))
        self.assertFalse(bool(out["over_cap"].any()))

    def test_over_cap_detected(self):
        plan = sp.forced_plan(2, "cpu", target=2.20, radius=1.5)
        out = self.out(plan, state(2, time=1.0, speed=2.50, mu=0.30))
        self.assertTrue(bool(out["over_cap"].all()))

    def test_infeasible_corner_commands_nothing(self):
        plan = sp.forced_plan(2, "cpu", target=2.20, radius=0.02)
        out = self.out(plan, state(2, time=1.0, speed=0.5, mu=0.05))
        self.assertFalse(bool(out["curve_ok"].any()))
        self.assertFalse(bool(out["feasible"].any()))
        torch.testing.assert_close(out["target"], torch.zeros(2))
        torch.testing.assert_close(out["drive"], torch.zeros(2))
        self.assertTrue(bool((out["v_cap"] < sp.MIN_CRUISE_MPS).all()))

    def test_stop_sequence(self):
        plan = sp.forced_plan(2, "cpu", target=1.00, stop=True, t_brake=2.5)
        st = state(2, time=2.49, v0=1.00, speed=1.00)
        before = self.out(plan, st)
        self.assertFalse(bool(before["brake"].any()))
        self.assertAlmostEqual(float(before["drive"][0]),
                               float(self.map.drive(t(1.0))), places=6)
        at_onset = self.out(plan, state(2, time=2.5, v0=1.00, speed=1.00))
        self.assertTrue(bool(at_onset["brake"].all()))
        torch.testing.assert_close(at_onset["drive"], torch.zeros(2))
        torch.testing.assert_close(at_onset["speed_ref"], t(1.0, 1.0), atol=1e-6, rtol=0)
        torch.testing.assert_close(at_onset["stop_budget"],
                                   torch.full((2,), 1.0 ** 2 / (2 * sp.A_STOP)
                                              + sp.STOP_MARGIN_M), atol=1e-6, rtol=0)
        self.assertTrue(bool(at_onset["discontinuity"].all()))
        mid = self.out(plan, state(2, time=3.5, v0=1.00, speed=0.55))
        self.assertAlmostEqual(float(mid["speed_ref"][0]), 1.0 - sp.A_STOP, places=6)
        self.assertFalse(bool(mid["discontinuity"].any()))
        late = self.out(plan, state(2, time=6.0, v0=1.00, speed=0.0))
        torch.testing.assert_close(late["speed_ref"], torch.zeros(2))
        self.assertTrue(bool(late["drive"].abs().max() == 0.0))

    def test_reset_step_is_discontinuous(self):
        plan = sp.forced_plan(2, "cpu", target=0.60)
        out = self.out(plan, state(2, time=0.0, speed=0.0))
        self.assertTrue(bool(out["discontinuity"].all()))
        out2 = self.out(plan, state(2, time=0.02, speed=0.0))
        self.assertFalse(bool(out2["discontinuity"].any()))

    def test_observed_code_decodes_to_the_target(self):
        """The unique-target contract, over the whole ladder."""
        for target in sp.SPEED_TARGETS_MPS:
            plan = sp.forced_plan(3, "cpu", target=target)
            out = self.out(plan, state(3, time=1.0, speed=target))
            cmd = sp.cmd3(out, torch.zeros(3))
            torch.testing.assert_close(sp.decode_speed(cmd, self.map), out["target"],
                                       atol=sp.ROUNDTRIP_TOL, rtol=0)
            torch.testing.assert_close(sp.decode_speed(cmd, self.map),
                                       torch.full((3,), target),
                                       atol=sp.ROUNDTRIP_TOL, rtol=0)
            self.assertTrue(bool((cmd[:, 0] >= 0).all()))
            self.assertTrue(bool((cmd[:, 0] <= sp.DRIVE_MAX).all()))
            self.assertTrue(bool((cmd[:, 1] == 0).all()))

    def test_drive_never_negative_or_above_clip(self):
        for target in sp.SPEED_TARGETS_MPS:
            for radius in (0.0, 1.5, -1.5):
                plan = sp.forced_plan(4, "cpu", target=target, radius=radius)
                for time in (0.0, 0.5, 3.0):
                    drive = self.out(plan, state(4, time=time, speed=target))["drive"]
                    self.assertGreaterEqual(float(drive.min()), 0.0)
                    self.assertLessEqual(float(drive.max()), sp.DRIVE_MAX + 1e-6)


class TestReward(unittest.TestCase):
    def test_terms_match_weights(self):
        b = batch()
        term = sp.terms(b)
        self.assertEqual(set(term), set(sp.WEIGHTS))
        for name, value in term.items():
            self.assertEqual(tuple(value.shape), (4,), name)
            self.assertTrue(bool(torch.isfinite(value).all()), name)
            self.assertGreaterEqual(float(value.min()), 0.0, name)
            self.assertLessEqual(float(value.max()), 1.0 + 1e-6, name)

    def test_tracking_beats_standing(self):
        good = sp.reward(batch())
        idle = sp.reward(batch(v=0.0, vx=0.0, wheel=0.0, drive=0.0, drive_ref=0.127))
        self.assertTrue(bool((good > idle).all()))
        stalled = sp.reward(batch(v=0.0, vx=0.0, wheel=0.0, drive=0.127))
        self.assertTrue(bool((idle > stalled).all()), "pushing nowhere must pay less")

    def test_no_bonus_for_standing_still(self):
        idle = batch(v=0.0, vx=0.0, wheel=0.0, drive=0.0)
        term = sp.terms(idle)
        self.assertAlmostEqual(float(term["speed"].max()), 0.0)
        self.assertAlmostEqual(float(term["progress"].max()), 0.0)
        self.assertAlmostEqual(float(term["stall"].max()), 0.0)
        self.assertAlmostEqual(float(term["slip"].max()), 0.0)

    def test_stall_is_punished(self):
        b = batch(v=0.0, vx=0.0, wheel=0.0, drive=0.127, drive_ref=0.127)
        self.assertGreater(float(sp.stall_value(b).min()), 0.9)
        self.assertGreater(float(sp.terms(b)["stall"].min()), 0.9)
        self.assertLess(float(sp.reward(b)[0]), 0.0)

    def test_overspeed_is_punished(self):
        fast = batch(v=2.60, vx=2.60, wheel=2.60, target=0.60, stage_target=0.60,
                     drive=0.60, drive_ref=0.127)
        self.assertAlmostEqual(float(sp.overspeed_value(fast).min()), 1.0)
        self.assertGreater(float(sp.overdrive_value(fast).min()), 0.0)
        self.assertTrue(bool((sp.reward(fast) < sp.reward(batch())).all()))
        self.assertTrue(bool(sp.flags(fast)["overspeed"].all()))

    def test_slip_is_punished(self):
        spinning = batch(v=0.55, vx=0.55, wheel=2.0)
        rolling = batch(v=0.55, vx=0.55, wheel=0.55)
        self.assertAlmostEqual(float(sp.slip_value(spinning).min()), 1.0)
        self.assertAlmostEqual(float(sp.slip_value(rolling).max()), 0.0)
        self.assertTrue(bool((sp.reward(rolling) > sp.reward(spinning)).all()))
        self.assertTrue(bool(sp.flags(spinning)["sliding"].all()))
        self.assertAlmostEqual(float(sp.slip_value(batch(wheel=None)).max()), 0.0)

    def test_corner_excess_is_punished(self):
        tight = batch(v=2.0, vx=2.0, wheel=2.0, kappa=1.0 / 1.5, mu=0.20)
        straight = batch(v=2.0, vx=2.0, wheel=2.0, kappa=0.0, mu=0.20)
        self.assertGreater(float(sp.corner_value(tight).min()), 0.0)
        self.assertAlmostEqual(float(sp.corner_value(straight).max()), 0.0)
        self.assertTrue(bool((sp.reward(straight) > sp.reward(tight)).all()))
        self.assertTrue(bool(sp.flags(tight)["corner_over"].all()))

    def test_curve_limited_flag(self):
        b = batch(target=1.75, stage_target=2.20)
        self.assertTrue(bool(sp.flags(b)["curve_limited"].all()))
        self.assertFalse(bool(sp.flags(batch())["curve_limited"].any()))

    def test_overdrive_only_once_at_speed(self):
        at_target = batch(v=0.60, vx=0.60, wheel=0.60, drive=0.60, drive_ref=0.127)
        self.assertAlmostEqual(float(sp.overdrive_value(at_target).max()), 0.0)
        above = batch(v=0.90, vx=0.90, wheel=0.90, drive=0.60, drive_ref=0.127)
        self.assertGreater(float(sp.overdrive_value(above).min()), 0.5)

    def test_stop_terms(self):
        decel = batch(brake=True, stop_ref=0.55, v=0.55, vx=0.55, wheel=0.55,
                      drive=0.0, drive_ref=0.0)
        coasting = batch(brake=True, stop_ref=0.55, v=0.10, vx=0.10, wheel=0.10,
                         drive=0.0, drive_ref=0.0)
        self.assertAlmostEqual(float(sp.terms(decel)["stop_ref"].min()), 1.0)
        self.assertTrue(bool((sp.reward(decel) > sp.reward(coasting)).all()))

        stopped = batch(brake=True, stop_ref=0.0, v=0.0, vx=0.0, wheel=0.0,
                        drive=0.0, drive_ref=0.0)
        rolling = batch(brake=True, stop_ref=0.0, v=0.30, vx=0.30, wheel=0.30,
                        drive=0.0, drive_ref=0.0)
        self.assertGreater(float(sp.terms(stopped)["stopped"].min()), 0.99)
        self.assertGreater(float(sp.terms(rolling)["stop_residual"].min()), 0.5)
        self.assertTrue(bool((sp.reward(stopped) > sp.reward(rolling)).all()))

    def test_stop_overrun_is_punished(self):
        inside = batch(brake=True, stop_ref=0.0, v=0.0, vx=0.0, wheel=0.0,
                       drive=0.0, drive_ref=0.0, stop_path=0.10, stop_budget=0.25)
        past = batch(brake=True, stop_ref=0.0, v=0.0, vx=0.0, wheel=0.0,
                     drive=0.0, drive_ref=0.0, stop_path=0.60, stop_budget=0.25)
        self.assertAlmostEqual(float(sp.terms(inside)["stop_overrun"].max()), 0.0)
        self.assertAlmostEqual(float(sp.terms(past)["stop_overrun"].min()), 1.0)
        self.assertTrue(bool((sp.reward(inside) > sp.reward(past)).all()))

    def test_cruise_terms_are_off_while_braking(self):
        b = batch(brake=True, v=0.60, vx=0.60, wheel=0.60, stop_ref=0.60,
                  drive=0.0, drive_ref=0.0)
        term = sp.terms(b)
        self.assertAlmostEqual(float(term["speed"].max()), 0.0)
        self.assertAlmostEqual(float(term["progress"].max()), 0.0)
        self.assertAlmostEqual(float(term["overspeed"].max()), 0.0)
        self.assertAlmostEqual(float(term["stall"].max()), 0.0)

    def test_fall_is_terminal_only(self):
        b = batch()
        b.fallen[2] = True
        term = sp.terms(b)
        for name, value in term.items():
            if name == "fall":
                continue
            self.assertAlmostEqual(float(value[2]), 0.0, msg=name)
        for dt in (0.02, 0.01):
            r = sp.reward(b, dt)
            self.assertAlmostEqual(float(r[2]) * dt, -20.0, places=6)
            self.assertTrue(bool(torch.isfinite(r).all()))

    def test_edge_cases_are_finite(self):
        cases = [batch(target=0.0, stage_target=0.0, v=0.0, vx=0.0, drive=0.0,
                       drive_ref=0.0),
                 batch(v=0.0, vx=-0.5, wheel=0.2),
                 batch(target=2.2, v=2.2, vx=2.2, wheel=2.2, kappa=1 / 1.5, mu=0.05,
                       drive=0.488, drive_ref=0.488)]
        for b in cases:
            term = sp.terms(b)
            self.assertTrue(all(bool(torch.isfinite(v).all()) for v in term.values()))
            self.assertTrue(bool(torch.isfinite(sp.reward(b)).all()))
        with self.assertRaises(ValueError):
            sp.terms(batch(), dt=0.0)


class TestCurriculum(unittest.TestCase):
    def test_stage_mixtures(self):
        self.assertEqual(len(sp.STAGES), len(sp.stage_names()))
        self.assertEqual(len(set(sp.stage_names())), len(sp.STAGES))
        for name in sp.stage_names():
            mix = sp.stage_mix(name)
            self.assertEqual(len(mix), len(sp.SPEED_TARGETS_MPS))
            self.assertAlmostEqual(sum(mix), 1.0, places=12)
            self.assertTrue(all(m >= 0.0 for m in mix))
            spec = sp.stage_spec(name)
            for i, m in enumerate(mix):
                self.assertEqual(m > 0.0, i in spec.levels)

    def test_frontier_advances_and_history_is_kept(self):
        speed = [s for s in sp.STAGES if s.kind == "speed"]
        self.assertGreaterEqual(len(speed), 4)
        self.assertAlmostEqual(speed[0].headline_mps(), sp.SPEED_TARGETS_MPS[0])
        self.assertAlmostEqual(speed[-1].headline_mps(), sp.SPEED_TARGETS_MPS[-1])
        for prev, cur in zip(speed, speed[1:]):
            self.assertGreater(cur.headline_mps(), prev.headline_mps())
            self.assertIn(max(prev.levels), cur.levels,
                          f"{cur.name} dropped {prev.name}'s frontier")
            self.assertLess(len([i for i in cur.levels
                                 if i < max(cur.levels)]), len(cur.levels),
                            "a stage must also keep something behind its frontier")

    def test_skill_stages(self):
        curve = sp.stage_spec("curve")
        self.assertTrue(curve.curvature)
        self.assertFalse(curve.stop)
        stop = sp.stage_spec("stop")
        self.assertTrue(stop.stop)
        self.assertFalse(stop.curvature)
        unity = sp.stage_spec("unity")
        self.assertEqual(tuple(unity.levels), tuple(range(len(sp.SPEED_TARGETS_MPS))))
        self.assertTrue(unity.curvature and unity.stop)
        self.assertAlmostEqual(unity.headline_mps(), 2.20)

    def test_stage_spec_lookup(self):
        self.assertIs(sp.stage_spec(0), sp.STAGES[0])
        self.assertEqual(sp.stage_spec("sprint").name, "sprint")
        self.assertIs(sp.stage_spec(sp.STAGES[2]), sp.STAGES[2])
        with self.assertRaises(KeyError):
            sp.stage_spec("nope")
        with self.assertRaises(KeyError):
            sp.stage_spec(99)

    def test_allocate(self):
        mix = sp.stage_mix("cruise")
        counts = sp.allocate(mix, 64)
        self.assertEqual(sum(counts), 64)
        self.assertEqual(counts[:4], [16, 16, 16, 16])
        self.assertEqual(sum(sp.allocate(mix, 7)), 7)
        with self.assertRaises(ValueError):
            sp.allocate([0.5, 0.4], 8)
        with self.assertRaises(ValueError):
            sp.allocate(mix, 0)

    def test_stage_weights_retain_history(self):
        w = sp.stage_weights(0)
        self.assertEqual(len(w), len(sp.STAGES))
        self.assertAlmostEqual(sum(w), 1.0, places=12)
        self.assertAlmostEqual(w[0], 1.0)
        w = sp.stage_weights(3)
        self.assertAlmostEqual(sum(w), 1.0, places=12)
        self.assertTrue(all(v > 0.0 for v in w[:4]))
        self.assertTrue(all(v == 0.0 for v in w[4:]))
        self.assertTrue(all(b > a for a, b in zip(w[:4], w[1:4])))
        with self.assertRaises(ValueError):
            sp.stage_weights(-1)
        with self.assertRaises(ValueError):
            sp.stage_weights(len(sp.STAGES))


class TestPlan(unittest.TestCase):
    def test_make_plan_counts_follow_the_mixture(self):
        plan = sp.make_plan(64, "cruise", "cpu")
        self.assertEqual(plan.n, 64)
        counts = torch.bincount(plan.level, minlength=len(sp.SPEED_TARGETS_MPS))
        self.assertEqual(counts.tolist(), sp.allocate(sp.stage_mix("cruise"), 64))
        for level, target in zip(plan.level.tolist(), plan.target.tolist()):
            self.assertAlmostEqual(target, sp.SPEED_TARGETS_MPS[level])
        self.assertFalse(bool(plan.stop.any()))
        self.assertTrue(bool((plan.radius == 0).all()))
        self.assertTrue(bool(torch.isinf(plan.t_brake).all()))
        self.assertTrue(bool((plan.ramp == 0).all()))

    def test_curvature_stage_covers_both_arc_directions(self):
        plan = sp.make_plan(64, "curve", "cpu")
        self.assertTrue(bool((plan.radius > 0).any()))
        self.assertTrue(bool((plan.radius < 0).any()))
        self.assertTrue(bool((plan.radius == 0).any()))
        used = set(abs(float(r)) for r in plan.radius if float(r) != 0.0)
        self.assertEqual(used, set(sp.RADII_M))

    def test_stop_stage_brakes_and_fits(self):
        plan = sp.make_plan(16, "stop", "cpu")
        self.assertTrue(bool(plan.stop.all()))
        self.assertTrue(bool(torch.isfinite(plan.t_brake).all()))
        for level, t_brake in zip(plan.level.tolist(), plan.t_brake.tolist()):
            want = sp.stop_timeline(sp.SPEED_TARGETS_MPS[level])
            self.assertAlmostEqual(t_brake, want["t_brake_s"], places=5)
            self.assertTrue(want["fits"], f"level {level} does not fit the episode")

    def test_unity_stage_mixes_stop_and_go(self):
        plan = sp.make_plan(32, "unity", "cpu")
        self.assertTrue(bool(plan.stop.any()) and bool((~plan.stop).any()))
        self.assertTrue(bool(torch.isfinite(plan.t_brake[plan.stop]).all()))
        self.assertTrue(bool(torch.isinf(plan.t_brake[~plan.stop]).all()))

    def test_forced_plan_and_selection(self):
        plan = sp.forced_plan(6, "cpu", target=1.50, radius=2.0)
        self.assertTrue(bool((plan.target == 1.50).all()))
        self.assertTrue(bool((plan.radius == 2.0).all()))
        self.assertEqual(int(plan.level[0]), 6)
        sub = plan.select(torch.tensor([0, 2]))
        self.assertEqual(sub.n, 2)
        torch.testing.assert_close(sub.target, t(1.50, 1.50))
        other = sp.forced_plan(2, "cpu", target=0.25, radius=-3.0)
        plan.copy_from(other, torch.tensor([1, 4]))
        self.assertAlmostEqual(float(plan.target[1]), 0.25)
        self.assertAlmostEqual(float(plan.target[4]), 0.25)
        self.assertAlmostEqual(float(plan.radius[4]), -3.0)
        self.assertAlmostEqual(float(plan.target[0]), 1.50)
        with self.assertRaises(ValueError):
            sp.make_plan(0, "creep", "cpu")

    def test_plan_is_deterministic_and_balanced(self):
        a = sp.make_plan(64, "brisk", "cpu")
        b = sp.make_plan(64, "brisk", "cpu")
        torch.testing.assert_close(a.target, b.target)
        torch.testing.assert_close(a.radius, b.radius)
        c = sp.make_plan(64, "curve", "cpu")
        d = sp.make_plan(64, "curve", "cpu", episode=3)
        self.assertFalse(bool((c.radius == d.radius).all()),
                         "the episode index must move the arc assignment")


class TestSpeedCourse(unittest.TestCase):
    """The ladder must follow measured data, not the hard-coded reference."""

    POINTS = [(0.0, 0.0), (0.10, 0.0), (0.30, 0.9), (0.60, 1.9)]

    def setUp(self):
        self.map = sp.DriveSpeed.measured(self.POINTS, source="ledger run 7")

    def test_refuses_the_placeholder(self):
        with self.assertRaises(sp.UnmeasuredSpeedMap):
            sp.SpeedCourse.from_model(MAP)
        course = sp.SpeedCourse.from_model(MAP, allow_placeholder=True)
        self.assertFalse(course.verified)
        self.assertFalse(course.report().certified)

    def test_derives_the_ladder_from_measured_data(self):
        course = sp.SpeedCourse.from_model(self.map, count=9)
        self.assertTrue(course.verified)
        self.assertGreaterEqual(course.level_count, 2)
        self.assertLessEqual(course.top_mps, sp.TOP_TARGET_MPS + 1e-9)
        self.assertLessEqual(course.top_mps, self.map.max_speed + 1e-9)
        targets = list(course.targets)
        self.assertTrue(all(b > a for a, b in zip(targets, targets[1:])))
        drives = course.drives.tolist()
        gaps = [b - a for a, b in zip(drives, drives[1:])]
        self.assertGreaterEqual(min(gaps), sp.MIN_DRIVE_GAP - 1e-9)
        report = course.report()
        self.assertTrue(report.unique)
        self.assertTrue(report.certified)
        self.assertEqual(course.stage_names()[:2], ["creep", "walk"])
        self.assertIn("unity", course.stage_names())
        self.assertEqual(course.stage("unity").levels,
                         tuple(range(course.level_count)))

    def test_stage_shape_matches_the_reference(self):
        """Regression: n=12 used to raise 'level 9 outside SPEED_TARGETS_MPS'."""
        for n in (2, 3, 4, 5, 6, 7, 8, 9, 12):
            stages = sp.course_stages(n)
            sp.check_stages(stages, n)          # must not raise
            names = [s.name for s in stages]
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(names[-3:], ["curve", "stop", "unity"])
            self.assertEqual(max(stages[-1].levels), n - 1)
            for s in stages:
                self.assertTrue(all(0 <= i < n for i in s.levels), s.name)
            speed = [s for s in stages if s.kind == "speed"]
            self.assertGreaterEqual(len(speed), 2)
            self.assertEqual(max(speed[-1].levels), n - 1,
                             "the last speed stage must reach the top level")
            for prev, cur in zip(speed, speed[1:]):
                self.assertGreater(max(cur.levels), max(prev.levels))
                self.assertIn(max(prev.levels), cur.levels)
            for stage in stages:
                self.assertAlmostEqual(sum(sp.stage_mix(stage, n)), 1.0, places=12)

    def test_course_plan_uses_the_derived_ladder(self):
        course = sp.SpeedCourse.from_model(self.map, count=9)
        plan = course.make_plan(16, "walk", "cpu")
        self.assertEqual(plan.n, 16)
        allowed = set(round(float(v), 6) for v in course.targets)
        used = set(round(float(v), 6) for v in plan.target)
        self.assertTrue(used.issubset(allowed), used - allowed)
        counts = torch.bincount(plan.level, minlength=course.level_count).tolist()
        self.assertEqual(counts, sp.allocate(course.stage_mix("walk"), 16))

    def test_course_accepts_explicit_targets(self):
        course = sp.SpeedCourse.from_model(self.map, targets=(0.2, 0.5, 0.9, 1.4))
        self.assertEqual(course.targets, (0.2, 0.5, 0.9, 1.4))
        self.assertEqual(course.level_count, 4)
        self.assertTrue(course.describe()["verified"])

    def test_rejects_impossible_requests(self):
        slow = sp.DriveSpeed.measured([(0.0, 0.0), (0.3, 0.0), (0.6, 0.05)])
        with self.assertRaises(ValueError):
            sp.SpeedCourse.from_model(slow, min_mps=0.15)
        with self.assertRaises(ValueError):
            sp.SpeedCourse.from_model(self.map, targets=(0.2, 2.5))
        with self.assertRaises(ValueError):
            sp.SpeedCourse.from_model(self.map, targets=(0.5, 0.2))
        with self.assertRaises(TypeError):
            sp.SpeedCourse.from_model("not a map")


class TestStageBounds(unittest.TestCase):
    """A stage owns indices; only the ladder owner may reject them."""

    def test_stage_does_not_assume_the_reference_ladder(self):
        wide = sp.SpeedStage("wide", "speed", (11,))
        self.assertEqual(wide.levels, (11,))
        self.assertEqual(wide.headline_level, 11)
        with self.assertRaises(ValueError):
            sp.SpeedStage("neg", "speed", (-1,))
        with self.assertRaises(ValueError):
            sp.SpeedStage("dup", "speed", (0, 0))
        with self.assertRaises(ValueError):
            sp.SpeedStage("empty", "speed", ())
        with self.assertRaises(ValueError):
            sp.SpeedStage("kind", "nope", (0,))

    def test_check_stages_rejects_out_of_bounds(self):
        sp.check_stages(sp.course_stages(12), 12)
        with self.assertRaises(ValueError):
            sp.check_stages([sp.SpeedStage("bad", "speed", (12,))], 12)
        with self.assertRaises(ValueError):
            sp.check_stages([sp.SpeedStage("bad", "speed", (0,))], 0)
        with self.assertRaises(ValueError):
            sp.check_stages(sp.course_stages(4), 3)

    def test_stage_mix_rejects_out_of_bounds(self):
        with self.assertRaises(ValueError):
            sp.stage_mix(sp.SpeedStage("s", "speed", (5,)), 4)

    def test_course_validates_its_own_stages(self):
        with self.assertRaises(ValueError):
            sp.SpeedCourse(targets=(0.1, 0.2, 0.3, 0.4), drives=torch.zeros(4),
                           stages=(sp.SpeedStage("bad", "speed", (4,)),),
                           model=MAP, source="hand made", verified=False)
        with self.assertRaises(ValueError):
            sp.SpeedCourse(targets=(0.2,), drives=torch.zeros(1), stages=(),
                           model=MAP, source="hand made", verified=False)
        ok = sp.SpeedCourse(targets=(0.2, 0.4, 0.6, 0.8), drives=torch.zeros(4),
                            stages=sp.course_stages(4), model=MAP,
                            source="hand made", verified=False)
        self.assertEqual(ok.level_count, 4)
        self.assertAlmostEqual(ok.describe()["stages"][0]["headline_mps"], 0.2)

    def test_course_stages_needs_two_levels(self):
        with self.assertRaises(ValueError):
            sp.course_stages(1)
        with self.assertRaises(ValueError):
            sp.course_stages(0)


def full(n, x, dtype=torch.float32):
    return torch.full((n,), x, dtype=dtype)


class TestTracker(unittest.TestCase):
    def _run(self, tracker, steps, n, v, target, drive, drive_ref,
             brake=0.0, stop_ref=0.0, wheel=None, fallen=0.0):
        w = None if wheel is None else full(n, wheel)
        for _ in range(steps):
            tracker.update(v=full(n, v), target=full(n, target),
                           drive=full(n, drive), drive_ref=full(n, drive_ref),
                           brake=full(n, brake, torch.bool),
                           stop_ref=full(n, stop_ref), wheel=w,
                           fallen=full(n, fallen, torch.bool))

    def test_good_cruise_passes(self):
        tr = sp.SpeedTracker(2)
        self._run(tr, 60, 2, v=2.0, target=2.0, drive=0.488, drive_ref=0.488, wheel=2.0)
        v = tr.verdict()
        self.assertTrue(bool(v["passed"].all()))
        self.assertEqual(tr.reasons(), [])
        self.assertGreaterEqual(float(v["best_hold_s"].min()), tr.hold_s)

    def test_stall_fails(self):
        tr = sp.SpeedTracker(2)
        self._run(tr, 60, 2, v=0.0, target=2.0, drive=0.488, drive_ref=0.488, wheel=0.0)
        v = tr.verdict()
        self.assertFalse(bool(v["passed"].all()))
        self.assertGreater(float(v["stall_frac"].min()), tr.stall_frac)
        self.assertIn("stall", tr.reasons())
        self.assertIn("hold", tr.reasons())

    def test_overspeed_fails(self):
        tr = sp.SpeedTracker(2)
        self._run(tr, 60, 2, v=2.60, target=2.00, drive=0.488, drive_ref=0.488, wheel=2.6)
        v = tr.verdict()
        self.assertFalse(bool(v["passed"].all()))
        self.assertGreater(float(v["overspeed_frac"].min()), tr.overspeed_frac)
        self.assertIn("overspeed", tr.reasons())

    def test_slip_fails(self):
        tr = sp.SpeedTracker(2)
        self._run(tr, 60, 2, v=0.30, target=2.00, drive=0.488, drive_ref=0.488, wheel=0.30)
        self._run(tr, 40, 2, v=0.30, target=2.00, drive=0.488, drive_ref=0.488, wheel=3.0)
        self.assertGreater(float(tr.verdict()["slip_mean"].min()), tr.slip_limit)
        self.assertIn("slip", tr.reasons())

    def test_stop_episode_needs_a_real_stop(self):
        ok = sp.SpeedTracker(2)
        self._run(ok, 50, 2, v=1.0, target=1.0, drive=0.35, drive_ref=0.35, wheel=1.0)
        self._run(ok, 60, 2, v=0.0, target=0.0, drive=0.0, drive_ref=0.0,
                  brake=1.0, stop_ref=0.0, wheel=0.0)
        self.assertTrue(bool(ok.verdict()["passed"].all()), ok.reasons())
        self.assertTrue(bool(ok.verdict()["stop_ok"].all()))

        bad = sp.SpeedTracker(2)
        self._run(bad, 50, 2, v=1.0, target=1.0, drive=0.35, drive_ref=0.35, wheel=1.0)
        self._run(bad, 60, 2, v=0.30, target=0.0, drive=0.0, drive_ref=0.0,
                  brake=1.0, stop_ref=0.0, wheel=0.30)
        self.assertFalse(bool(bad.verdict()["passed"].all()))
        self.assertIn("stop", bad.reasons())

    def test_fall_always_fails(self):
        tr = sp.SpeedTracker(2)
        self._run(tr, 60, 2, v=1.0, target=1.0, drive=0.35, drive_ref=0.35, wheel=1.0)
        self.assertTrue(bool(tr.verdict()["passed"].all()))
        self._run(tr, 1, 2, v=0.0, target=1.0, drive=0.0, drive_ref=0.35, wheel=0.0,
                  fallen=1.0)
        self.assertFalse(bool(tr.verdict()["passed"].all()))
        self.assertIn("fall", tr.reasons())

    def test_local_reset_is_isolated(self):
        tr = sp.SpeedTracker(3)
        self._run(tr, 60, 3, v=1.0, target=1.0, drive=0.35, drive_ref=0.35, wheel=1.0)
        before = tr.best_hold.clone()
        tr.reset(torch.tensor([0]))
        self.assertAlmostEqual(float(tr.best_hold[0]), 0.0)
        self.assertAlmostEqual(float(tr.best_hold[1]), float(before[1]))
        self.assertAlmostEqual(float(tr.best_hold[2]), float(before[2]))
        self.assertFalse(bool(tr.has_brake[0]))
        tr.reset()
        self.assertAlmostEqual(float(tr.best_hold.max()), 0.0)
        self.assertEqual(tr.steps, 0)

    def test_tracker_rejects_bad_dt(self):
        tr = sp.SpeedTracker(2)
        with self.assertRaises(ValueError):
            tr.update(v=full(2, 0.0), target=full(2, 1.0), drive=full(2, 0.3),
                      drive_ref=full(2, 0.3), dt=0.0)
        with self.assertRaises(ValueError):
            sp.SpeedTracker(0)


class TestProgress(unittest.TestCase):
    def test_ready_needs_a_full_window(self):
        p = sp.Progress(window=4, min_rate=0.75, min_episodes=3)
        self.assertFalse(p.ready())
        p.observe(t(1.0, 1.0))
        p.observe(t(1.0, 1.0))
        self.assertFalse(p.ready(), "two episodes is below min_episodes")
        p.observe(t(0.0, 1.0))
        self.assertAlmostEqual(p.pass_rate(), (1.0 + 1.0 + 0.5) / 3, places=6)
        self.assertTrue(p.ready())
        p.observe(t(0.0, 0.0))
        self.assertFalse(p.ready())

    def test_falls_block_advancement(self):
        p = sp.Progress(window=4, min_rate=0.5, min_episodes=2)
        p.observe(t(1.0, 1.0))
        p.observe(t(1.0, 1.0), fallen=t(1.0, 0.0))
        self.assertEqual(p.falls_in_window(), 1)
        self.assertFalse(p.ready())
        p.observe(t(1.0, 1.0))
        p.observe(t(1.0, 1.0))
        self.assertEqual(p.falls_in_window(), 1, "the fall is still inside the window")
        p.observe(t(1.0, 1.0))
        self.assertEqual(p.falls_in_window(), 1)
        p.observe(t(1.0, 1.0))
        self.assertEqual(p.falls_in_window(), 0, "the fall left the window")
        self.assertTrue(p.ready())

    def test_next_stage_is_monotone(self):
        p = sp.Progress(window=3, min_rate=0.8, min_episodes=3)
        total = len(sp.STAGES)
        for _ in range(3):
            p.observe(t(1.0, 1.0))
        self.assertTrue(p.ready())
        self.assertEqual(p.next_stage(2, total), 3)
        self.assertEqual(p.next_stage(total - 1, total), total - 1)
        with self.assertRaises(ValueError):
            p.next_stage(0, 0)
        q = sp.Progress(window=3, min_rate=0.8, min_episodes=3)
        q.observe(t(0.0, 0.0))
        q.observe(t(0.0, 0.0))
        q.observe(t(0.0, 0.0))
        self.assertEqual(q.next_stage(2, total), 2, "a failing stage must be retained")


if __name__ == "__main__":
    unittest.main()
