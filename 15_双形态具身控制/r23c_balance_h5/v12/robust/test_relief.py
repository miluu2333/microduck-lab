"""Resource-light tests for the extra development and training branch. No simulation."""

from __future__ import annotations

import unittest
from copy import deepcopy

import numpy as np

from . import relief, steady_audit, steady_fit
from .active_policy import SHAPE
from .protocol import DT


class ReliefTests(unittest.TestCase):
    def test_shallow_grid(self):
        for mm in [1, 2, 3]:
            h = relief.heights(453, mm)
            self.assertEqual(h.shape, (81, 81))
            self.assertAlmostEqual(
                float(np.ptp(h) * relief.HEIGHT * 1000), mm, places=5
            )
            self.assertTrue(h.min() >= 0 and h.max() <= 1)
            np.testing.assert_array_equal(h, relief.heights(453, mm))
            self.assertFalse(np.array_equal(h, relief.heights(454, mm)))
        for mm in (0, 5, float("nan")):
            with self.assertRaises(ValueError):
                relief.heights(453, mm)

    def test_draws(self):
        seen = set()
        for group, n in {**steady_audit.GROUPS, "fit": steady_fit.N}.items():
            for i in range(n):
                p, cfg = relief.case(group, i)
                self.assertNotIn(p.seed, seen)
                seen.add(p.seed)
                self.assertEqual("train" if group == "fit" else "dev", p.split)
                self.assertEqual("relief" in cfg, group != "standard")
                if group in ("fit", "uneven"):
                    self.assertTrue(cfg["wide"])
                    self.assertEqual((350, 1, 4), p.head.shape)
                    self.assertTrue(np.all(np.ptp(p.head[:, 0], axis=0) > 0.02))
                    self.assertTrue(
                        np.all(
                            abs(np.diff(p.head[:, 0], axis=0)) / DT
                            <= np.array([2.35, 3.05, 2.1, 0.80]) + 1e-9
                        )
                    )
                    self.assertEqual(p.pulses.shape, (1, 2, 2))
                if group == "uneven":
                    self.assertIn(cfg["dynamics"]["delay"], range(2, 6))
                    self.assertEqual(cfg["relief"]["mm"], 3)
        self.assertEqual(len(seen), 252)

    def test_es_update(self):
        w = np.zeros(SHAPE)
        self.assertEqual(steady_fit.BATCH, 8)
        batch = [dict(objectives=[1.0, 1.0]) for _ in range(8)]
        np.testing.assert_array_equal(w, steady_fit.update(w, batch, 0)[0])
        batch[0]["objectives"] = [2.0, 1.0]
        v = steady_fit.update(w, batch, 0)[0]
        self.assertGreater(float((v * steady_fit.noise(0)).sum()), 0)
        batch[0]["objectives"].reverse()
        np.testing.assert_array_equal(-v, steady_fit.update(w, batch, 0)[0])
        pair = steady_fit.proposal(v, 104)
        np.testing.assert_allclose((pair[0] + pair[1]) / 2, v, atol=1e-12)

    def test_selection(self):
        old = dict(strict=3, double=4, head_verified=5, recovered_count=10)
        diff = dict(
            lost_cases=[],
            saved=0,
            new_head_overruns=[],
            new_falls=[],
            recovery_s={"delta": -0.01},
            drift_cm={"delta": 0.0},
        )
        r = dict(timed=old, more=old.copy(), timed_to_more=diff)
        groups = dict(standard=r, uneven=deepcopy(r))
        self.assertFalse(steady_audit.blockers(groups))
        diff["recovery_s"]["delta"] = 0
        self.assertTrue(steady_audit.blockers(groups))
        diff["saved"] = 1
        self.assertFalse(steady_audit.blockers(groups))
        groups["uneven"]["more"]["head_verified"] = 4
        self.assertTrue(steady_audit.blockers(groups))
        groups["uneven"]["more"]["head_verified"] = 5
        for k in ("new_head_overruns", "new_falls", "lost_cases"):
            diff[k].append(1)
            self.assertTrue(steady_audit.blockers(groups))
            diff[k].clear()


if __name__ == "__main__":
    unittest.main()
