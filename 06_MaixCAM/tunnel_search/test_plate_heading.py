import math
import unittest

import cv2
import numpy as np

from station_adjust import plate_heading


def heading_rotvec(heading):
    """Build the plate pose a level body at `heading` would see (scene plates are world-aligned)."""
    # plate +x expressed in the body frame for a body facing `heading`
    body_axis = np.array([math.cos(-heading), math.sin(-heading), 0.])
    rot_cv = np.diag([1., -1., -1.]) @ np.array(
        [[body_axis[0], -body_axis[1], 0.],
         [body_axis[1], body_axis[0], 0.],
         [0., 0., 1.]])
    rvec, _ = cv2.Rodrigues(rot_cv)
    return rvec


class PlateHeading(unittest.TestCase):
    def test_level_body_reads_its_own_heading(self):
        for heading in (0., .3, -.4, math.pi / 2):
            with self.subTest(heading=heading):
                self.assertAlmostEqual(plate_heading(heading_rotvec(heading), np.eye(3)),
                                       heading, places=6)

    def test_estimate_tracks_the_body_rotation_one_to_one(self):
        a = plate_heading(heading_rotvec(.1), np.eye(3))
        b = plate_heading(heading_rotvec(.1 + math.radians(10)), np.eye(3))
        self.assertAlmostEqual(math.degrees(b - a), 10., places=6)

    def test_camera_roll_enters_at_one_to_one(self):
        roll = math.radians(0.05)
        cam = np.array([[math.cos(roll), -math.sin(roll), 0.],
                        [math.sin(roll), math.cos(roll), 0.],
                        [0., 0., 1.]])
        self.assertAlmostEqual(plate_heading(heading_rotvec(0.), cam), -roll, places=6)


if __name__ == '__main__':
    unittest.main()
