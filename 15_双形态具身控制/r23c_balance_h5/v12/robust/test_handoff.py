"""Fast tests for continuity, stronger foot checks and pulse scheduling."""

import unittest

import numpy as np

from . import handoff, support
from .protocol import DT, IMPULSE
from .quiet_fit import scenario


class HandoffTests(unittest.TestCase):
    def test_fifty_double_support_samples_are_required(self):
        tr = {k: np.zeros(100) for k in ("tilt", "speed", "omega", "nonfoot")}
        tr.update(left=np.ones(100), right=np.ones(100), z=np.full(100, 0.1))
        row = dict(
            stable_frac=1.0,
            both_loaded_frac=1.0,
            final_hold=True,
            passed=True,
            strict=True,
        )
        clean = support.stance(tr, row)
        tr["right"][50] = 0.25
        row["both_loaded_frac"] = 0.99
        single = support.stance(tr, row)
        self.assertEqual(single["stable_frames"], 50)
        self.assertEqual(single["both_frames"], 49)
        self.assertFalse(single["stable_on_both"])
        tr["right"][50] = 1
        tr["right"][49] = 0
        self.assertTrue(support.stance(tr, row)["stable_on_both"])
        score = support.summary([row, row], [clean, single])
        self.assertEqual(score["pass_and_stable_on_both"], 1)
        self.assertEqual(score["lost_with_extra_requirement"], [1])
        with self.assertRaises(ValueError):
            support.stance(tr, dict(row, both_loaded_frac=1.0))

    def test_no_weight_bearing_or_nonfoot_contact(self):
        tr = {k: np.zeros(50) for k in ("tilt", "speed", "omega", "nonfoot")}
        tr.update(left=np.ones(50), right=np.ones(50), z=np.full(50, 0.1))
        tr["nonfoot"][-1] = 1.0
        row = dict(stable_frac=0.98, both_loaded_frac=1.0, final_hold=False)
        self.assertFalse(support.stance(tr, row)["stable_on_both"])
        tr["nonfoot"][-1] = tr["right"][0] = tr["left"][0] = 0
        final = support.stance(tr, dict(row, final_hold=True, both_loaded_frac=0.98))
        self.assertFalse(final["stable_on_both"])
        self.assertEqual(final["stable_frames"], 49)

    def test_latch_uses_only_recent_phase_and_imu(self):
        seq = np.ones(50)
        self.assertTrue(handoff.ready(seq, seq, seq))
        for signal, value in enumerate((7, 10.01, 1.4001)):
            v = [seq.copy() for _ in range(3)]
            v[signal][-21] = value
            self.assertTrue(handoff.ready(*v))
            v[signal][-20] = value
            self.assertFalse(handoff.ready(*v))
            v[signal][-20] = np.nan
            self.assertFalse(handoff.ready(*v))
        self.assertFalse(handoff.ready(seq[:19], seq, seq))

    def test_tail_uses_unique_draws_and_a_continuous_gaze(self):
        seeds = set()
        for i in range(handoff.START, handoff.START + 28):
            p, meta = handoff.plan_after(i)
            start = scenario("rise", i, "dev")[0]
            seeds.update([start.seed, *meta["seeds"]])
            self.assertEqual(p.steps * DT, 21)
            self.assertEqual(p.pulses.shape, (1, 6, 2))
            self.assertEqual(meta["wide"], i % 3 != 1)
            self.assertEqual(p.split, "dev")
            np.testing.assert_array_equal(p.head[0], 0)
            self.assertLess(np.abs(np.diff(p.head, axis=0)).max(), 0.07)
            pulses = np.zeros(p.steps, dtype=bool)
            for a, b in p.pulses[0]:
                self.assertFalse(pulses[a:b].any())
                pulses[a:b] = True
                value = np.linalg.norm(p.force[a:b, 0].sum(0)) * DT
                lo, hi = IMPULSE[p.level]
                self.assertLessEqual(lo, value)
                self.assertLessEqual(value, hi)
            np.testing.assert_array_equal(p.force[~pulses], 0)
        self.assertEqual(len(seeds), 112)

    def test_rise_failure_cannot_hide_in_the_denominator(self):
        missing = {
            "rise": {"passed": False},
            "balance": None,
            "switched": False,
            "passed": False,
            "strict": False,
            "both": False,
        }
        t = {
            "passed": True,
            "pushes": [{"passed": True}] * 6,
            "fell": False,
            "body_ground": False,
            "head_verified": True,
            "max_drift_m": 0.08,
            "first_second_peak_deg": 3.0,
        }
        ok = {
            "rise": {"passed": True},
            "balance": t,
            "switched": True,
            "passed": True,
            "strict": False,
            "both": True,
        }
        s = handoff.aggregate(
            [
                {"block": 91, "base": missing, "learned": ok},
                {"block": 92, "base": ok, "learned": ok},
            ]
        )
        self.assertEqual(s["all"]["base"]["n"], 2)
        self.assertEqual(s["all"]["base"]["passed"], 1)
        self.assertEqual(s["both_switched"]["learned"]["n"], 1)
        self.assertEqual(s["all"]["learned"]["recovered"], 12)
        self.assertEqual(s["saved"], [91])


if __name__ == "__main__":
    unittest.main()
