"""Offline tests. The GL path is exercised separately via physics/preview.py."""
import json
import math
import unittest
import numpy as np

from locomotion import Locomotion, DT, _arena_geoms, _reflect_pose, _AXIS, _MIRROR


class TestLocomotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bots = [Locomotion(k) for k in ('walk','roll')]

    @classmethod
    def tearDownClass(cls):
        for robot in cls.bots:
            robot.close()

    def run_case(self, b, vx, wz, pan=0., tilt=0., n=230):
        b.reset()
        for i in range(20):
            b.step(0,0,0)
        for i in range(n):
            s = b.step(vx,0,wz,pan,tilt)
            self.assertFalse(s['fallen'])
            self.assertGreater(s['height'], .075)
        self.assertAlmostEqual(s['t'], (20+n)*DT)
        json.dumps(s, allow_nan=False)
        return s

    def test_contract(self):
        for b in self.bots:
            s = b.reset()
            self.assertEqual((s['x'],s['y'],s['yaw'],s['t']), (0,0,0,0))
            self.assertFalse(s['contact'] or s['fallen'])
            self.assertEqual(b.obs.shape,(1,61))
            self.assertEqual(b.m.nu,14)
            self.assertEqual(b.m.nq,25 if b.form == 'roll' else 21)
            self.assertEqual(b.names[5:9],['neck_pitch','head_pitch','head_yaw','head_roll'])
            first = b.step(.15,0,.15)
            b.reset()
            self.assertEqual(first,b.step(.15,0,.15))
            self.assertAlmostEqual(first['t'],.02)
            self.assertTrue(np.all(np.isfinite(b.last)))
            before = b.state()
            b.hold()
            after = b.state()
            self.assertEqual(after['drive'],0)
            self.assertEqual(after['turn'],0)
            for k in ('t','x','y','yaw','vx'):
                self.assertEqual(after[k],before[k])
            self.assertGreater(len(_arena_geoms()), 100)

    def test_stop_and_head(self):
        for b in self.bots:
            s = self.run_case(b,0,0)
            self.assertLess(math.hypot(s['x'], s['y']),.02)
            raised = self.run_case(b,0,0,.25,.17)
            self.assertGreater(raised['pan'],.13)
            self.assertGreater(raised['tilt'],s['tilt']+.035)

    def test_forward_turn_and_reverse(self):
        for b in self.bots:
            self.assertGreater(self.run_case(b,.16,0)['x'],.2)
            left = self.run_case(b,.15,.30)
            right = self.run_case(b,.15,-.30)
            self.assertGreater(left['yaw'],.2)
            self.assertGreater(left['y'],.05)
            self.assertLess(right['yaw'],-.2)
            self.assertLess(right['y'],-.05)
            r = self.run_case(b,-.15,0)
            if b.form == 'roll':
                self.assertLess(r['x'],-.2)
            else:
                self.assertEqual(r['rejected'],'walk_reverse')
                self.assertLess(abs(r['x']),.02)

    def test_stationary_pivot(self):
        for b in self.bots:
            for direction in (-1., 1.):
                s = self.run_case(b,0,.55*direction,n=150)
                self.assertLess(abs(s['yaw']-1.65*direction),.32)
                self.assertLess(math.hypot(s['x'],s['y']),.105)
                b.hold()
                self.assertEqual(b.state()['drive'],0.)

    def test_mirrored_pivot(self):
        b = self.bots[0]
        b.reset()
        axes = b.d.xaxis[b.m.actuator_trnid[:,0]]
        np.testing.assert_allclose(axes[_MIRROR] * _AXIS[:, None], axes * [-1, 1, -1], atol=.001)
        raw = np.arange(61, dtype=np.float32)[None, :]
        np.testing.assert_array_equal(_reflect_pose(_reflect_pose(raw)),raw)
        for direction in (-1,1):
            b.reset()
            for i in range(100):
                start = b.step(.16,0,0)
            rows = [b.step(0,0,.55*direction) for i in range(700)]
            yaw = np.unwrap([start['yaw']] + [r['yaw'] for r in rows])
            self.assertFalse(rows[-1]['fallen'])
            self.assertGreater(direction*(yaw[-1]-yaw[0]),math.tau)
            self.assertLess(max(math.hypot(r['x']-start['x'],r['y']-start['y']) for r in rows),.30)

    def test_invalid_and_fall(self):
        for b in self.bots:
            b.reset()
            with self.assertRaises(ValueError):
                b.step(float('nan'),0,0)
            self.assertEqual(b.state()['t'],0)
            self.assertEqual(b.step(.2,.04,.3)['rejected'],'sideways')
            b.d.qpos[2:7] = (.5, math.sqrt(.5), math.sqrt(.5), 0., 0.)
            s = b.step(0,0,0)
            self.assertTrue(s['fallen'])
            self.assertEqual(b.step(.2,0,0)['t'], s['t'])
            self.assertFalse(b.reset()['fallen'])


if __name__=='__main__':
    unittest.main()
