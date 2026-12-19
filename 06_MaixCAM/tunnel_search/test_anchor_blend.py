import math
import unittest

import numpy as np

from branch_turn import apply_anchor


def yaw_of(att):
    w, x, y, z = att
    return math.atan2(2*(w*z+x*y), 1-2*(z*z+y*y))


class AnchorBlend(unittest.TestCase):
    def test_zero_blend_applies_the_correction_at_once(self):
        pending = np.array([.3])
        att = apply_anchor(np.array([1., 0., 0., 0.]), pending, 0.)
        self.assertAlmostEqual(yaw_of(att), .3, places=9)
        self.assertEqual(pending[0], 0.)

    def test_blend_limits_the_step_and_still_finishes(self):
        pending = np.array([.3])
        att = np.array([1., 0., 0., 0.])
        step = .05
        seen = []
        for _ in range(6):
            att = apply_anchor(att, pending, step)
            seen.append(yaw_of(att))
        self.assertAlmostEqual(pending[0], 0., places=12)
        self.assertAlmostEqual(seen[-1], .3, places=9)
        self.assertAlmostEqual(seen[0], step, places=9)

    def test_no_pending_is_a_no_op(self):
        att = np.array([1., 0., 0., 0.])
        self.assertIs(apply_anchor(att, np.array([0.]), .05), att)


if __name__ == '__main__':
    unittest.main()
