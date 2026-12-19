"""Run with python -B -m unittest -v test_mapping from this directory."""
import json
import math
import time
import unittest

import duck_env  # local dependency paths only
import numpy as np
from mapping import Mapper, bfs_path


def frame(mm):
    return np.full((100, 100), mm, np.uint16)


class MappingTests(unittest.TestCase):
    def test_shortest_path_and_disconnect(self):
        free = np.ones((7, 7), dtype=bool)
        free[1:, 3] = False
        path = bfs_path(free, (3,1), (3,5))
        self.assertEqual(len(path)-1, 10)
        self.assertTrue(all(free[k] for k in path))
        self.assertTrue(all(abs(a[0]-b[0])+abs(a[1]-b[1])==1 for a,b in zip(path,path[1:])))
        free[0,3] = False
        self.assertFalse(bfs_path(free,(3,1),(3,5)))
        self.assertFalse(bfs_path(free,(3,1),(3,3)))
        self.assertFalse(bfs_path(free,(-1,1),(3,5)))

    def test_invalid_frame_freezes_map_and_stops(self):
        m = Mapper()
        m.update(frame(1300),0,0,0)
        initial = m.odds.copy()
        for value in (0,65535,2550):
            self.assertFalse(m.update(frame(value),0,0,0))
            self.assertTrue(np.array_equal(initial,m.odds))
            cmd = m.plan(0,0,0,goal=(.6,0))
            self.assertEqual((cmd['vx'],cmd['vy'],cmd['wz']),(0,0,0))
        self.assertFalse(m.update(frame(1300),math.nan,0,0))
        with self.assertRaises(ValueError):
            m.update(np.zeros((3,5)),0,0,0)

    def test_missing_sector_stays_unknown(self):
        m=Mapper()
        a = frame(1300)
        a[:,25:75] = 0
        self.assertTrue(m.update(a,0,0,0))
        self.assertEqual(m.odds[m.cell(.8,0)], 0)

    def test_short_range_can_block_but_cannot_clear(self):
        m=Mapper()
        self.assertTrue(m.update(frame(120),0,0,0))
        self.assertFalse(np.any(m.odds<0))
        self.assertTrue(np.any(m.odds>0))
        cmd=m.plan(0,0,0)
        self.assertEqual((cmd["vx"],cmd["wz"]),(0.,0.))

    def test_corner_grazing_and_precise_clearance(self):
        m=Mapper()
        m._grid[:]=1
        m._grid[60,61]=2
        self.assertFalse(m._clear_segment(.025,.025,.075,.075))
        m.odds[60,61]=4
        self.assertAlmostEqual(m._precise_clearance(.025,.025),.025)
        self.assertAlmostEqual(m._precise_clearance(.075,.025),0.)

    def test_camera_turn_floor_and_edge(self):
        m=Mapper()
        m.update(frame(1050),0,0,0,pan=math.pi/2)
        self.assertGreater(np.count_nonzero(m.odds[m.cell(0,1.05)[0]-1:m.cell(0,1.05)[0]+2] > 0), 10)
        self.assertEqual(m.odds[m.cell(1.,0)],0)
        a = np.zeros((100,100),np.uint16)
        tilt = -.33
        vertical = np.sin(tilt)+m._up*np.cos(tilt)
        a[:] = np.where(vertical < -.15,np.rint(-320/vertical),0).astype(np.uint16)
        f=Mapper()
        self.assertTrue(f.update(a,0,0,0,tilt=tilt))
        self.assertFalse(np.any(f.odds>0))
        self.assertFalse(f.update(a,-3.02,0,0))
        self.assertEqual(f.plan(0,0,0,goal=(3.,0))['vx'],0)

    def test_replan_and_inflation_by_form(self):
        m=Mapper()
        m.update(frame(1950),0,0,0)
        self.assertGreater(m.plan(0,0,0,goal=(1.,0))['vx'],0.)
        m.update(frame(550),0,0,0)
        walk = m.snapshot()["grid"]
        m.plan(0,0,0,form="roll",goal=(.55,0))
        shot = m.snapshot()
        self.assertEqual(shot["path"],[])
        self.assertEqual(shot["goal"],None)
        self.assertGreater(sum(r.count('3') for r in shot["grid"]),sum(r.count('3') for r in walk))
        self.assertLess(len(json.dumps(shot)),25000)
        self.assertEqual(m.plan(0,0,0,form='fly')['vx'],0.)
        for _ in range(8):
            m.update(frame(1950),0,0,0)
        self.assertGreater(m.plan(0,0,0,goal=(1.,0))['vx'],0.)

    def test_scan_uses_measured_yaw_and_stale_stop(self):
        m=Mapper()
        for _ in range(10):
            m.update(frame(1600),0,0,0)
            self.assertEqual(m.plan(0,0,0)['wz'],.55)
        self.assertEqual(m.snapshot()['scan_progress'],0.)
        m._stamp = time.monotonic()-3
        self.assertEqual(m.plan(0,0,0)['wz'],0.)

    def test_known_goal_behind_wall(self):
        from mapping_lab.evaluate import drive
        for form in ('walk','roll'):
            result,_ = drive(form,(0.,1.8),.20,450)
            self.assertEqual(result['status'],'已到达',result)
            self.assertLess(result['goal_error_m'],.081)
            self.assertGreater(result['travel_m'],1.8)
            self.assertGreater(result['min_margin_m'],0)

    def test_autonomous_exploration(self):
        from mapping_lab.evaluate import drive
        for form in ('walk','roll'):
            result,_ = drive(form,None,.10,1100)
            self.assertEqual(result['status'],'可达前沿已探索',result)
            self.assertGreater(result['travel_m'],3)
            self.assertGreater(result['room_known_fraction'],.80)
            self.assertGreater(result['min_margin_m'],0)

    def test_rate_limited_blind_corner(self):
        from mapping_lab.evaluate import drive
        for form in ('walk','roll'):
            result,_=drive(form,(0.,1.8),.20,450,dynamics=True)
            self.assertEqual(result['status'],'已到达',result)
            self.assertLess(result['goal_error_m'],.08)
            self.assertGreater(result['min_margin_m'],.02)
            self.assertEqual(result['contacts'],0)


if __name__=='__main__':
    unittest.main()

