import math
import unittest

import numpy as np

from branch_turn import integrate_gyro, standing_still

BIAS = .05


def attitude():
    return np.array([1., 0., 0., 0.])


def yaw_of(att):
    w, x, y, z = att
    return math.atan2(2*(w*z+x*y), 1-2*(z*z+y*y))


class StandingBiasEstimate(unittest.TestCase):
    def test_only_uncommanded_pose_ticks_are_bias_evidence(self):
        self.assertTrue(standing_still(dict(kind='pose', wz=0., up=.99)))
        self.assertFalse(standing_still(dict(kind='pose', wz=.4, up=.99)))
        self.assertFalse(standing_still(dict(kind='walk', wz=0., up=.99)))
        self.assertFalse(standing_still(dict(kind='pose', wz=0., up=.80)))

    def test_bias_correction_keeps_a_standing_body_heading(self):
        rows=[dict(kind='pose', wz=0., up=.99, gyro_avg=[0., 0., BIAS]) for _ in range(100)]
        raw = attitude()
        for row in rows:
            integrate_gyro(raw, row)
        self.assertGreater(abs(yaw_of(raw)), math.radians(5))

        corrected = attitude()
        bias_sum, bias_n = 0., 0
        for row in rows:
            if standing_still(row):
                bias_sum += row['gyro_avg'][2]
                bias_n += 1
            integrate_gyro(corrected, row, bias_sum/bias_n)
        self.assertAlmostEqual(yaw_of(corrected), 0., places=6)


if __name__ == '__main__':
    unittest.main()
