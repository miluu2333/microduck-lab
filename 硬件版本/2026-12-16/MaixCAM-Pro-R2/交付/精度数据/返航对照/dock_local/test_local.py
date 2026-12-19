"""Low-memory checks. No simulator, policy inference, hardware, network, or GUI."""
import sys
sys.dont_write_bytecode=True
from bootstrap import configure
if __name__=='__main__':
    configure()
import math, unittest
from copy import copy
from types import SimpleNamespace
import numpy as np
from local_home import Home, Fix, LocalDock, MeasuredFT
from sensor import setup, PositionSource
from truth import assess

def sequence(x=1.1,y=-2.2):
    return [Fix((i-100)*.02,x,y) for i in range(100)]

class Stub:
    def __init__(self,x=2.1,y=.3):
        self.d=SimpleNamespace(qpos=np.array([x,y]),time=0.)
        self.form='walk'
        self.m=SimpleNamespace()
        self.base=0
        self.bam=object()

    def state(self):
        return dict(x=float(self.d.qpos[0]),y=float(self.d.qpos[1]),vx=0.,
                    yaw=.13,contact=False,fallen=False,t=self.d.time)

    def step(self,*args):
        self.d.qpos[0]+=.0008
        self.d.qpos[1]-=.0004
        self.d.time+=.02
        return self.state()

class TestLocalHome(unittest.TestCase):
    def test_stationarity_and_completeness(self):
        before=sequence()
        self.assertAlmostEqual(Home.acquire(before).x,1.1)
        with self.assertRaises(ValueError):
            Home.acquire(before[1:])
        for bad in (Fix(-.1,1.1,-2.2),Fix(-.02,math.inf,-2.2),Fix(-.02,1.5,-2.2)):
            with self.assertRaises(ValueError):
                Home.acquire(before[:-1]+[bad])
        with self.assertRaises(ValueError):
            Home.acquire(before[:50]+sequence(1.1015)[50:])

    def test_measurement_staleness(self):
        port=MeasuredFT(Stub(),lambda:Fix(-1.,.04,.09))
        with self.assertRaises(ValueError):
            port.state()

    def test_synthetic_frame_and_model_motion(self):
        actual=Stub()
        times=[]
        def read():
            times.append(actual.d.time)
            return Fix(actual.d.time,-9.1,5.5,.36,.028)
        port=MeasuredFT(actual,read)
        b=LocalDock(port,Home.acquire(sequence(-9.15,5.44)))
        self.assertAlmostEqual(b.estimate()[0],-9.15)
        self.assertAlmostEqual(b.estimate()[1],5.44)
        self.assertEqual(port.state()['x'],-9.1)
        self.assertEqual(port.state()['yaw'],.36)
        self.assertEqual(port.state()['vx'],.028)
        prediction=copy(port)
        prediction.d=SimpleNamespace(qpos=actual.d.qpos.copy(),time=0.)
        self.assertEqual(prediction.state()['y'],5.5)
        s=prediction.step(0.,0.,0.)
        self.assertAlmostEqual(s['yaw'],.36)
        self.assertAlmostEqual(s['x'],-9.1+.0008)
        self.assertAlmostEqual(s['y'],5.5-.0004)
        self.assertEqual(port.state()['x'],-9.1)
        self.assertEqual(times,[0.])
        self.assertEqual(actual.d.time,0.)
        self.assertEqual(actual.d.qpos.tolist(),[2.1,.3])
        with self.assertRaises(AttributeError):
            port.d=None
        b.close()

    def test_paired_translation(self):
        for form in ('walk','roll'):
            robot=Stub()
            a=PositionSource(setup('fixed',form))
            b=PositionSource(setup('zero',form))
            ha,hb=[Home.acquire(s.collect_before_release(robot)) for s in (a,b)]
            for _ in range(100):
                robot.step()
                pa,pb=a.read(robot),b.read(robot)
                self.assertAlmostEqual(pa.x-ha.x,pb.x-hb.x,places=13)
                self.assertAlmostEqual(pa.y-ha.y,pb.y-hb.y,places=13)

    def test_drift_cannot_cancel(self):
        for form in ('walk','roll'):
            robot=Stub()
            a=PositionSource(setup('fixed',form))
            b=PositionSource(setup('drift',form))
            ha,hb=[Home.acquire(s.collect_before_release(robot)) for s in (a,b)]
            self.assertEqual(ha,hb)
            robot.d.time=100.
            pa,pb=a.read(robot),b.read(robot)
            self.assertAlmostEqual(1000*(pb.x-pa.x),10.)
            self.assertAlmostEqual(1000*(pb.y-pa.y),-8.)

    def test_independent_score_rejects_hidden_peak(self):
        rows=[dict(index=i,time_s=.005*i,x_m=1.+(.0051 if i==125 else .001),
                   y_m=2.,forward_mm_s=0.,speed_mm_s=0.,yaw_rad=0.,
                   fallen=0,warning=0,virtual_contact=0) for i in range(801)]
        trace=[dict(time_s=.02*i,forward_mm_s=0.,yaw_rad=0.,phase='validate') for i in range(1,201)]
        prefix=dict(prefix_valid=True)
        end=dict(zero_ticks=200,accepted=True)
        result=assess((1.,2.),rows,trace,prefix,end)
        self.assertEqual(result['over_limit'],1)
        self.assertAlmostEqual(result['max_mm'],5.1)
        self.assertFalse(result['demonstrated'])
        with self.assertRaises(ValueError):
            assess((1.,2.),rows[:-1],trace,prefix,end)

    def test_truncated_window(self):
        rows=[dict(index=i,time_s=.005*i,x_m=.001,y_m=0.,forward_mm_s=0.,speed_mm_s=0.,
                   yaw_rad=0.,fallen=0,warning=0,virtual_contact=0) for i in range(797)]
        trace=[dict(time_s=.02*i,forward_mm_s=0.,yaw_rad=0.,phase='validate') for i in range(1,200)]
        result=assess((0.,0.),rows,trace,dict(prefix_valid=True),dict(zero_ticks=199,accepted=True))
        self.assertFalse(result['window_complete'])
        self.assertFalse(result['truth_pass'])

if __name__=='__main__':
    unittest.main(verbosity=2)

