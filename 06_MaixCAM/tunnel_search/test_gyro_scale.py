import math
import unittest

import numpy as np

from branch_turn import integrate_gyro


def yaw_of(att):
    w, x, y, z = att
    return math.atan2(2*(w*z+x*y), 1-2*(z*z+y*y))


class GyroScale(unittest.TestCase):
    def test_scale_multiplies_the_integrated_yaw(self):
        row = dict(gyro_avg=[0., 0., 1.])
        for scale, expected in ((1., 50*.02), (1.0225, 50*.02*1.0225)):
            with self.subTest(scale=scale):
                att = np.array([1., 0., 0., 0.])
                for _ in range(50):
                    integrate_gyro(att, row, None, scale)
                self.assertAlmostEqual(yaw_of(att), expected, places=9)

    def test_unity_scale_is_the_identity_behaviour(self):
        row = dict(gyro_avg=[.0, 0., -.4])
        a1 = np.array([1., 0., 0., 0.])
        a2 = np.array([1., 0., 0., 0.])
        for _ in range(10):
            integrate_gyro(a1, row)
            integrate_gyro(a2, row, None, 1.)
        self.assertAlmostEqual(yaw_of(a1), yaw_of(a2), places=12)


if __name__ == '__main__':
    unittest.main()
