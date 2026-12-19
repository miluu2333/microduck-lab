"""Boundaries and independently scored replay files. No hardware transport."""
import csv
import json
import math
from pathlib import Path
import unittest

import numpy as np
import precision_env  # noqa: F401
from plant import make_plant
from fine_return import FineReturn, distance

HERE=Path(__file__).resolve().parent


class PrecisionTests(unittest.TestCase):
    def test_bad_input(self):
        with self.assertRaises(TypeError):
            FineReturn(make_plant('quick','walk'))
        b=make_plant('ft','roll')
        with self.assertRaises(ValueError):
            FineReturn(b, (0, math.inf))
        r=FineReturn(b, (.25,0))
        initial=b.state()
        r.step()
        self.assertTrue(r.done and not r.success)
        self.assertEqual(initial,b.state())
        r.close()
        b.close()

    def test_cancel_prediction_does_not_move_robot(self):
        b=make_plant('ft','walk')
        for _ in range(30):
            b.step(0,0,0)
        state=b.state()
        q=b.d.qpos.copy()
        velocity=b.d.qvel.copy()
        targets=b.bam.q_target.copy()
        r=FineReturn(b,(.071,.01),background=True)
        r.step()
        self.assertTrue(r.planning)
        r.close()
        r._job.result(timeout=10)
        self.assertEqual(state,b.state())
        np.testing.assert_array_equal(q,b.d.qpos)
        np.testing.assert_array_equal(velocity,b.d.qvel)
        np.testing.assert_array_equal(targets,b.bam.q_target)
        self.assertNotEqual(r.reason,'settled')
        b.close()

    def test_no_early_success(self):
        b=make_plant('physics','roll')
        r=FineReturn(b)
        for _ in range(199):
            s=r.step()
            self.assertFalse(r.done)
        s=r.step()
        self.assertAlmostEqual(s['t'],4.)
        self.assertTrue(r.success)
        self.assertLess(r.after_mm,5.)
        r.close()
        b.close()

    def test_full_mission_files(self):
        for engine in ('physics','ft'):
            for form in ('walk','roll'):
                stem=engine+'_'+form
                summary=json.loads((HERE/(stem+'.json')).read_text('utf8'))
                inputs=json.loads((HERE/(stem+'_input.json')).read_text('utf8'))
                self.assertEqual([s[0] for s in inputs['states']],
                                 ['lap','pivot','approach','inspect','return','settle','idle'])
                with (HERE/(stem+'.csv')).open(encoding='utf8') as file:
                    rows=list(csv.DictReader(file))
                self.assertEqual(len(rows),summary['ticks']+1)
                for k in ('x','y'):
                    self.assertAlmostEqual(float(rows[0][k+'_m']),inputs['end'][k])
                times=np.array([float(s['time_s']) for s in rows])
                np.testing.assert_allclose(np.diff(times),.020,rtol=0.,atol=1.e-9)
                self.assertTrue(all(s['fallen']=='False' for s in rows))
                errors=[1000*math.hypot(float(s['x_m']),float(s['y_m'])) for s in rows]
                self.assertGreater(errors[0],5.)
                self.assertTrue(summary['success'])
                self.assertLessEqual(max(errors[-201:]),5.)
                self.assertAlmostEqual(errors[-101],summary['stop_mm'])
                self.assertAlmostEqual(errors[-1],summary['plus2_mm'])
                self.assertTrue(all(r['phase']=='validate' for r in rows[-200:]))


    def test_continuous(self):
        for form in ('walk','roll'):
            key='ft_'+form+'_stream'
            summary=json.loads((HERE/(key+'.json')).read_text('utf8'))
            with (HERE/(key+'.csv')).open(encoding='utf8') as f:
                rows=list(csv.DictReader(f))
            self.assertTrue(summary['success'])
            self.assertGreater(summary['planning_ticks'],0)
            self.assertEqual(len(rows),summary['ticks'])
            self.assertAlmostEqual(.02*len(rows),summary['state_time_s'])
            np.testing.assert_allclose(np.diff([float(s['time_s']) for s in rows]),.02,rtol=0.,atol=1e-9)
            self.assertLessEqual(max(1000*math.hypot(float(s['x_m']),float(s['y_m']))
                                     for s in rows[-201:]),5.)

    def test_challenges(self):
        def read(name):
            return json.loads((HERE/(name+'.json')).read_text('utf8'))
        self.assertFalse(read('ft_roll_left')['success'])
        corrected=read('ft_roll_left_recovery')
        self.assertTrue(corrected['success'])
        self.assertLessEqual(corrected['plus2_mm'],5.)
        for form in ('walk','roll'):
            r=read('ft_'+form+'_bias')
            self.assertFalse(r['success'])
            self.assertGreater(r['plus2_mm'],5.)

    def test_cli_records(self):
        for form in ('walk','roll'):
            with (HERE/'pilot_runs'/('ft_'+form+'.json')).open(encoding='utf8') as f:
                summary=json.load(f)
            self.assertEqual(summary['laps'],1)
            self.assertGreater(summary['heartbeats'],0)
            self.assertTrue(summary['success'])
            self.assertLessEqual(summary['max_mm'],5.)
        for key in ('ft_walk_stop','ft_roll_drop'):
            result=json.loads((HERE/'pilot_runs'/(key+'.json')).read_text('utf8'))
            self.assertFalse(result['success'])
            self.assertEqual(result['laps'],0)


if __name__=='__main__':
    unittest.main()
