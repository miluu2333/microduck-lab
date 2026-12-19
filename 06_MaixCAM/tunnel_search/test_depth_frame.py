import math
import unittest
from depth_frame import Calibration, assess


from sim_depth import C, scene


class DepthTests(unittest.TestCase):
    def test_floor(self):
        self.assertEqual(assess(scene(),C,1,0).state(),'clear')
    def test_pit_and_invalid(self):
        self.assertEqual(assess(scene(floor=False),C,2,0).state(),'unknown')
        self.assertEqual(assess(scene(dropout=True),C,3,0).state(),'unknown')
    def test_obstacle(self):
        self.assertEqual(assess(scene(wall=True),C,4,0).state(),'blocked')
    def test_stale(self):
        self.assertEqual(assess(scene(),C,5,.3).state(),'unknown')
