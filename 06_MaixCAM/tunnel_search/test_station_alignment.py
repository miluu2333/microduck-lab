import math
import unittest

from station_alignment import MAX_TURN, plan


class StationAlignmentTest(unittest.TestCase):
    def test_deadband(self):
        self.assertEqual(plan(.09,.01),0)

    def test_turn_is_bounded_in_both_directions(self):
        self.assertEqual(plan(.09,.09),MAX_TURN)
        self.assertEqual(plan(.09,-.09),-MAX_TURN)
        self.assertAlmostEqual(plan(.09,.04),math.atan2(.04,.09))

    def test_refuses_bad_geometry(self):
        for forward,left in ((math.nan,0),(.0,0),(.23,0),(.03,.11),(.10,math.inf)):
            with self.subTest(forward=forward,left=left):
                self.assertIsNone(plan(forward,left))
