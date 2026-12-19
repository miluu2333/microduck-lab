import unittest
from unittest.mock import Mock

import numpy as np

from station_odometry import SupportTracker, level


class StationOdometryTest(unittest.TestCase):
    def setUp(self):
        self.tracker=object.__new__(SupportTracker)
        self.body=Mock()
        self.body.sample.return_value={'feet':[True,True]}
        self.feet=np.zeros((2,2))
        self.axes=level(0)
        self.tracker.read=lambda body:(self.axes,self.feet.copy())
        self.tracker.anchor(self.body,{'forward':.10,'left':.03})

    def test_motion_and_yaw(self):
        self.feet[:,0]-=.02
        self.axes=level(np.pi/2)
        self.tracker.update(self.body,self.body.sample())
        np.testing.assert_allclose(self.tracker.estimate(),[.03,-.08])

    def test_lost_support_stays_invalid_until_new_anchor(self):
        self.tracker.update(self.body,{'feet':[True,False]})
        self.tracker.update(self.body,self.body.sample())
        self.assertIsNone(self.tracker.estimate())
        self.tracker.anchor(self.body,{'forward':.07,'left':0})
        np.testing.assert_allclose(self.tracker.estimate(),[.07,0])

    def test_disagreeing_feet(self):
        self.feet[0,0]=.002
        self.tracker.update(self.body,self.body.sample())
        self.assertIsNone(self.tracker.estimate())
