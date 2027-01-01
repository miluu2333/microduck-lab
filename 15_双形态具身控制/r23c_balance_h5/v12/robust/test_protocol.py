"""CPU regression tests for scenario separation and false-positive acceptance."""

import unittest

import numpy as np

from .protocol import (
    DT,
    HEAD,
    IMPULSE,
    LEGS,
    STREAMS,
    TASKS,
    FailureSampler,
    GaitCalibrator,
    bins,
    head_drive,
    indices,
    plan,
    stage_rise_drag,
)
from .run import parse, scenario, variants
from .scoring import first_run, score, steps_from_load, summarize


def mock_trace(p):
    shape = (p.steps, len(p.cols))
    tr = {
        name: np.zeros(shape)
        for name in (
            "tilt",
            "speed",
            "omega",
            "dx",
            "dy",
            "wz",
            "vx",
            "yaw",
            "nonfoot",
            "com_x",
            "com_y",
            "com_z",
            "limit_error",
            "clamp_rad",
            "gap_foot",
            "support_speed",
        )
    }
    tr.update(z=np.full(shape, 0.11), left=np.full(shape, 3.0), right=np.full(shape, 3.0))
    for j, name in enumerate(("neck", "pitch", "pan", "roll")):
        tr[name] = p.head[:, :, j].copy()
    tr["push_x"], tr["push_y"] = p.force[:, :, 0], p.force[:, :, 1]
    return tr


def grade(p, tr):
    return score(p, tr, 0, p.task != "rise", 90.0, [0.3491, 0.3491, 0, 0])


class Protocol(unittest.TestCase):
    def test_only_three(self):
        self.assertEqual(TASKS, ("rise", "balance", "gait"))
        self.assertEqual(parse([]).mode, "preflight")
        self.assertEqual(sorted((*HEAD, *LEGS)), list(range(14)))
        with self.assertRaises(ValueError):
            plan("gait", "dev", 0, 2, 17)

    def test_determinism_and_split(self):
        p = plan("balance", "dev", 1, 2, 8)
        for other in STREAMS:
            q = plan("balance", other, 1, 2, 8)
            for name in ("offset", "head", "force", "start_q"):
                self.assertEqual(np.array_equal(getattr(p, name), getattr(q, name)), other == "dev")
        with self.assertRaises(ValueError):
            plan("balance", "holdout", 0, 2, 2, weights=np.ones(16) / 16)

    def test_exposure(self):
        sets = [plan("gait", "dev", j, 2, 4) for j in range(16)]
        cols = np.concatenate([p.cols for p in sets])
        rate = np.concatenate([p.twist[250, :, 2] for p in sets])
        rows = np.concatenate([p.rows for p in sets])
        for c in range(16):
            self.assertEqual(set(rows[cols == c]), set(range(4)))
            self.assertEqual(set(np.sign(rate[cols == c])), {-1, 1})

    def test_pose_quat(self):
        p = plan("rise", "dev", 0, 2, 16)
        self.assertTrue(np.allclose(np.linalg.norm(p.start_q, axis=1), 1))
        self.assertTrue((1 - 2 * np.square(p.start_q[:, 1:3]).sum(1) < np.cos(0.85)).all())
        self.assertFalse(p.force.any())

    def test_legacy_reward_and_head_terms(self):
        from .profile import LEGACY, defaults, validate

        obj = defaults()
        obj["schema"] = LEGACY
        obj["weights"]["gait"]["forward"] = 1.75
        self.assertEqual(obj["weights"]["rise"].pop("head_margin"), 0)
        self.assertEqual(obj["weights"]["balance"].pop("head_follow"), 0)
        expected = defaults()
        expected["weights"]["gait"]["forward"] = 1.75
        self.assertEqual(validate(obj), expected)
        self.assertNotIn("head_margin", obj["weights"]["rise"])
        obj["weights"]["rise"]["head_margin"] = 1
        with self.assertRaises(ValueError):
            validate(obj)
        del expected["weights"]["balance"]["head_follow"]
        with self.assertRaises(ValueError):
            validate(expected)

    def test_head_assist_is_opt_in_and_wide_is_exogenous(self):
        base = parse([])
        self.assertFalse(base.active_head or base.wide_head)
        a = parse(["train", "--robot", "r23c", "--out", "scratch", "--active-head", "--wide-head"])
        self.assertTrue(a.wide_head and a.active_head)
        for block in range(6):
            p = plan("balance", "dev", block, 3, 16)
            self.assertIs(scenario(p, False), p)
            wide = scenario(p, True)
            np.testing.assert_array_equal(p.force, wide.force)
            self.assertEqual(p.seed, wide.seed)
            self.assertFalse(np.shares_memory(p.head, wide.head))
            q = wide.head + [0.3491, 0.3491, 0, 0]
            self.assertTrue((q > [-0.224, -0.20, -0.28, -0.078]).all())
            self.assertTrue((q < [0.412, 0.725, 0.28, 0.078]).all())
            self.assertTrue(
                (np.abs(np.diff(q, axis=0)) < DT * np.array([2.35, 3.05, 2.1, 0.8]) + 1e-6).all()
            )
            self.assertGreater(np.median(np.ptp(q[:, :, 0], axis=0)), 0.39)
        with self.assertRaises(ValueError):
            scenario(plan("balance", "holdout", 0, 2, 1), True)
        for task in ("rise", "gait"):
            p = plan(task, "train", 0, 2, 1)
            self.assertIs(scenario(p, True), p)

    def test_head_reference_and_home(self):
        from .head_control import HeadAssist
        from .protocol import ASSIST_HIGH, ASSIST_LOW, ASSIST_RATE

        hi = np.array(ASSIST_HIGH)
        lo = np.array(ASSIST_LOW)
        home = np.tile([0.3491, 0.3491, 0, 0], (2, 1))
        rest = np.zeros((2, 6))
        rest[:, 5] = -1.0
        abs_control = HeadAssist(np.zeros_like(home), "rise")
        rel_control = HeadAssist(home, "rise")
        nominal = np.stack([hi + 0.01, lo - 0.01])
        outward = np.stack([np.ones(4), -np.ones(4)])
        for u in (outward * 0, outward):
            np.testing.assert_array_equal(abs_control.apply(nominal, u, rest), nominal)
        for _ in range(16):
            old = abs_control.bias.copy()
            a = abs_control.apply(nominal, -outward, rest)
            b = rel_control.apply(nominal - home, -outward, rest)
            np.testing.assert_allclose(a, b + home, atol=1e-9)
            self.assertTrue((np.abs(abs_control.bias - old) <= DT * np.array(ASSIST_RATE) + 1e-10).all())
        self.assertTrue(((a >= lo - 1e-8) & (a <= hi + 1e-8)).all())
        for _ in range(16):
            a = abs_control.apply(nominal, outward * 0, rest)
        np.testing.assert_allclose(a, nominal)

    def test_rock_timing_requires_current_sensor_and_phase(self):
        from .head_probe import Reflex

        rest = np.array([0.30, 0.32, 0, 0])
        rock = np.array([0.30, -0.12, 0, 0])
        back = np.array([-0.92, 0.0, 0.39])
        tip = np.array([-0.81, 0.5, 0.3])
        moving = np.array([0.0, 1.8, 0.0])
        no_gyro = np.zeros(3)

        def first(delay, g, w):
            controller = Reflex("phase")
            for _ in range(delay):
                np.testing.assert_array_equal(controller(rest, back, no_gyro), rest)
            np.testing.assert_array_equal(controller(rock, back, no_gyro), rock)
            return controller(rest, g, w) - rest

        np.testing.assert_array_equal(first(22, back, moving), 0.0)
        np.testing.assert_array_equal(first(50, tip, -moving), 0.0)
        for delta in (first(50, back, moving), first(22, back, -moving)):
            self.assertLess(delta[0], 0)
            self.assertGreater(delta[1], 0)
            np.testing.assert_array_equal(delta[2:], 0.0)

    def test_head_balance_authority_and_gait(self):
        from .head_control import HeadAssist

        nominal = np.zeros((3, 4))
        actor = np.zeros((3, 58))
        actor[1, 3] = -0.24
        actor[2, 1] = 3.2
        unit = np.ones_like(nominal) * [0.5, 0.5, 1.0, -1.0]
        gait = HeadAssist(nominal, "gait")
        np.testing.assert_array_equal(gait.apply(nominal, unit, actor), nominal)
        ctl = HeadAssist(nominal, "balance")
        for _ in range(16):
            out = ctl.apply(nominal, unit, actor)
        np.testing.assert_allclose(out[0], ctl.trim * unit[0])
        np.testing.assert_allclose(out[1:], ctl.full * unit[1:])
        self.assertTrue((np.abs(out[0]) < np.abs(out[2])).all())

    def test_force_and_neck(self):
        for level in range(4):
            p = plan("balance", "dev", 2, level, 16)
            self.assertTrue((p.head[:, :, 0] + 0.3491 <= 0.41).all())
            self.assertTrue((np.abs(np.diff(p.head, axis=0) / DT) < 5.4).all())
            for i, pair in enumerate(p.pulses):
                for a, b in pair:
                    j = np.linalg.norm(p.force[a:b, i].sum(0)) * DT
                    self.assertGreaterEqual(j, IMPULSE[level][0])
                    self.assertLessEqual(j, IMPULSE[level][1])
                    self.assertEqual(np.linalg.norm(p.force[b, i]), 0.0)

    def test_gait_requires_some_unaided_starts_in_training(self):
        p = plan("gait", "train", 0, 2, 8)
        counts = np.count_nonzero(p.pulses[:, :, 1], axis=1)
        np.testing.assert_array_equal(np.bincount(counts), [2, 2, 4])
        self.assertFalse(p.force[:, counts == 0, :].any())
        self.assertFalse(p.force[:180, counts == 1, :].any())
        for stage in ("holdout", "dev"):
            p = plan("gait", stage, 0, 2, 8)
            self.assertTrue((p.pulses[:, :, 0] > 0).all())

    def test_stage_coverage_and_roundtrip(self):
        a = parse(["train", "--out", "new", "--robot", "r23c"])
        self.assertEqual((a.robot, a.blocks, a.worlds), ("r23c", 3, 4))
        for level in range(4):
            for task in TASKS:
                count = bins(task, level)
                w = np.zeros(count)
                w[-1] = 1
                p = plan(task, "train", 3, level, 8, weights=w)
                self.assertTrue((indices(p) == count - 1).all())
        with self.assertRaises(ValueError):
            plan("rise", "train", 3, 2, 8, weights=np.full(16, 1 / 16))
        self.assertEqual(bins("rise", 2), 112)

    def test_adaptation(self):
        s = FailureSampler(16)
        for _ in range(30):
            s.update(np.arange(16), np.arange(16) > 0, "train")
        w = s.weights()
        self.assertGreater(w[0], w[1])
        self.assertTrue((w >= 0.5 / 16).all())
        self.assertAlmostEqual(w.sum(), 1)
        with self.assertRaises(ValueError):
            s.update(np.arange(16), np.zeros(16), "dev")

    def test_unmodified_reference(self):
        p = plan("balance", "dev", 0, 3, 16)
        ref = p.head.copy()
        driven = head_drive(p.head, "roll")
        np.testing.assert_array_equal(ref, p.head)
        np.testing.assert_array_equal(driven[:, :, :3], ref[:, :, :3])
        self.assertLessEqual(abs(driven[..., 3]).max(), 0.078)
        self.assertLessEqual(abs(np.diff(driven[..., 3], axis=0)).max(), DT + 1e-9)
        self.assertGreater(abs(driven[..., 3] - ref[..., 3]).max(), 0.012)
        self.assertTrue((driven[:16] == 0).all())
        np.testing.assert_allclose(head_drive(ref[:100], "roll"), driven[:100])
        with self.assertRaises(ValueError):
            score(p, mock_trace(p), 0, True, 0.0, np.zeros(14))

    def test_calibration_stops(self):
        mapper = GaitCalibrator(2)
        x = np.zeros((2, 61), dtype=np.float32)
        x[:, 5] = -1
        x[:, 2] = [0.8, -0.8]
        x[:, 48] = 0.16
        orig = x.copy()
        for _ in range(50):
            u = mapper.apply(x)
        self.assertTrue((u[:, 48] > 0.25).all())
        np.testing.assert_array_equal(orig, x)
        self.assertLess(u[0, 50], 0.0)
        self.assertGreater(u[1, 50], 0.0)
        np.testing.assert_array_equal(u[:, 51:], x[:, 51:])
        x[:, 48] = 0.0
        np.testing.assert_array_equal(mapper.apply(x), x)

    def test_rise_drag_only_in_training(self):
        def check(task, split, block, level, expected):
            p = plan(task, split, block, level, 4)
            raw = {k: np.arange(1.0, 5.0) * a for k, a in zip(("xy", "z", "rot"), (1.0, 0.5, 0.02))}
            drawn = {k: v.copy() for k, v in raw.items()}
            force = p.force.copy()
            self.assertEqual(stage_rise_drag(p, drawn), expected)
            for k, v in drawn.items():
                np.testing.assert_allclose(v, raw[k] * expected)
            np.testing.assert_array_equal(p.force, force)

        for level in range(4):
            for task in TASKS:
                for split in ("dev", "holdout"):
                    check(task, split, 1, level, 1.0)
                if task != "rise" or level in (0, 3):
                    check(task, "train", 1, level, 1.0)
        check("rise", "train", 1, 1, 0.0)
        for b, expected in enumerate((0.15, 0.35, 0.65, 1.0, 0.15)):
            check("rise", "train", b, 2, expected)
        self.assertEqual({(3 * b) % 4 for b in range(4)}, set(range(4)))
        with self.assertRaises(ValueError):
            stage_rise_drag(plan("rise", "train", 1, 1, 4), {"xy": np.zeros(4)})

    def test_relative_heading(self):
        mapper = GaitCalibrator(2, heading=True)
        x = np.zeros((2, 61), dtype=np.float32)
        x[:, 48] = 0.20
        x[:, 3:6] = [0.6, 0.0, -0.8]
        x[:, 0] = 3
        before = x.copy()
        # Pitch couples roll into a vertical projection but not the Euler yaw rate.
        for _ in range(12):
            y = mapper.apply(x)
        np.testing.assert_array_equal(y[:, 50], 0.0)
        np.testing.assert_array_equal(x, before)
        x[:, 2] = [0.8, -0.8]
        for _ in range(50):
            y = mapper.apply(x)
        np.testing.assert_allclose(y[:, 50], [-0.6, 0.6], atol=1e-6)
        x[:, 48] = x[:, 2] = 0.0
        np.testing.assert_array_equal(mapper.apply(x), x)
        x[:, 50] = [0.35, -0.75]
        np.testing.assert_allclose(mapper.apply(x), GaitCalibrator(2).apply(x))
        self.assertTrue((mapper.yaw_drift == 0).all())

    def test_no_comparison_in_training(self):
        import contextlib
        import io

        a = parse(["dev", "--compare", "--out", "scratch"])
        self.assertEqual(
            [v[0] for v in variants("balance", a)], ["balance_fixed", "balance", "balance_roll"]
        )
        for args in (
            ["train", "--compare"],
            ["train", "--active-head"],
            ["dev", "--active-head", "--robot", "r23c"],
            ["train", "--wide-head", "--robot", "r23c", "--task", "gait"],
            ["holdout", "--robot", "r23c", "--blocks", "64", "--wide-head"],
            ["train", "--blocks", "2"],
            ["dev", "--robot", "unknown"],
            ["holdout", "--worlds", "16"],
            ["dev", "--worlds", "17"],
            ["train", "--policy", "official"],
        ):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse([*args, "--out", "scratch"])

    def test_balance_cheats(self):
        p = plan("balance", "dev", 0, 2, 1)
        ok = grade(p, mock_trace(p))
        self.assertTrue(ok["passed"])
        for field, value in (("tilt", 65.0), ("nonfoot", 2.0), ("dx", 0.14)):
            tr = mock_trace(p)
            tr[field][110:130] = value
            self.assertFalse(grade(p, tr)["passed"])
        tr = mock_trace(p)
        tr["pan"][:] = 0
        self.assertFalse(grade(p, tr)["head_verified"])
        tr = mock_trace(p)
        tr["left"][:] = tr["right"][:] = 0
        bad = grade(p, tr)
        self.assertFalse(bad["passed"])
        self.assertEqual(summarize([ok, bad])["pushes_passed"], 2)
        self.assertEqual(summarize([ok, bad])["pushes"], 4)

    def test_recovery_clock_after_release(self):
        p = plan("balance", "dev", 0, 2, 1)
        _, b = p.pulses[0, 0]
        tr = mock_trace(p)
        tr["tilt"][b : b + 25] = 20.0
        self.assertAlmostEqual(grade(p, tr)["pushes"][0]["recover_s"], 0.52)
        tr["tilt"][b : b + 80] = 20.0
        self.assertFalse(grade(p, tr)["passed"])
        self.assertIsNone(first_run(np.ones(19, dtype=bool), 0.4))
        self.assertEqual(first_run(np.ones(20, dtype=bool), 0.4), 0)

    def test_rise_and_relapse(self):
        p = plan("rise", "dev", 0, 2, 1)
        tr = mock_trace(p)
        tr["tilt"][:100] = 89
        self.assertTrue(grade(p, tr)["passed"])
        tr["tilt"][250:290] = 65
        self.assertFalse(grade(p, tr)["passed"])
        tr["tilt"][:-30] = 85
        self.assertIsNone(grade(p, tr)["hold_start_s"])

    def test_motionless_is_not_walking(self):
        p = plan("gait", "dev", 0, 2, 1)
        tr = mock_trace(p)
        self.assertFalse(grade(p, tr)["passed"])
        tr["vx"] = p.twist[:, :, 0]
        tr["wz"] = p.twist[:, :, 2].copy()
        self.assertFalse(grade(p, tr)["passed"])
        phases = (np.arange(p.steps) // 12) % 2 == 0
        tr["left"][phases] = 0
        tr["right"][~phases] = 0
        self.assertTrue(grade(p, tr)["passed"])
        tr["wz"] *= -1
        self.assertFalse(grade(p, tr)["passed"])
        chatter = np.arange(20) % 2 == 0
        self.assertEqual(steps_from_load(chatter, ~chatter), 0)


if __name__ == "__main__":
    unittest.main()
