import math
import unittest

from branch_center import REANCHOR_LIMIT, REANCHOR_MIN, residual_offset


class WallOffset(unittest.TestCase):
    def test_symmetric_walls_mean_no_offset(self):
        for front in (.5, 1., 2.5):
            with self.subTest(front=front):
                self.assertAlmostEqual(residual_offset(.6, .6, front), 0., places=12)

    def test_side_difference_signs_the_offset(self):
        self.assertGreater(residual_offset(.8, .5, 1.), 0.)
        self.assertLess(residual_offset(.5, .8, 1.), 0.)
        self.assertAlmostEqual(residual_offset(.8, .5, 1.), -residual_offset(.5, .8, 1.), places=12)

    def test_close_front_range_is_floored(self):
        near = residual_offset(.8, .5, .40)
        same = residual_offset(.8, .5, .48)
        self.assertAlmostEqual(near, same, places=12)

    def test_limits_are_ordered_below_the_guard(self):
        self.assertLess(REANCHOR_MIN, REANCHOR_LIMIT)
        self.assertLessEqual(REANCHOR_LIMIT, .22)


if __name__ == '__main__':
    unittest.main()
