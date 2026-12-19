"""Offline receiver and causality tests; no MuJoCo instance or controller search."""
import sys
sys.dont_write_bytecode=True
from paths import configure
if __name__=='__main__':
    configure()
from anchor import RelativeFix, Packet, MissingAnchor, Fix
from instrument import Instrument, condition
from local_home import Home
import unittest
from types import SimpleNamespace
import math

class CheckAnchor(unittest.TestCase):
    def test_delay_and_age(self):
        source=Instrument(condition('walk','tracked'))
        ids=[]
        for i in range(51):
            t=i*.02
            source.measurement(Fix(t,0.,0.))
            newest=source.filter.recent[-1]
            ids.append(newest.seq)
            self.assertLessEqual(newest.arrival_s,t+1e-8)
            self.assertGreaterEqual(t-newest.capture_s,.06-1e-8)
            self.assertLessEqual(t-newest.capture_s,.10+1e-8)
            self.assertAlmostEqual(newest.arrival_s-newest.capture_s,.06)
        self.assertEqual(ids[-1]-ids[0],20)

    def test_reordering_and_clock(self):
        r=RelativeFix()
        p=Packet(1,-.12,-.06,0.,1.)
        r.receive(p,0.)
        for bad in (p,Packet(2,.1,.16,0.,0.),Packet(3,-.1,-.2,0.,0.),
                    Packet(4,-.1,-.04,float('nan'),0.)):
            with self.assertRaises(MissingAnchor):
                r.receive(bad,0.)
        with self.assertRaisesRegex(MissingAnchor,'incomplete_anchor'):
            r.relative(Fix(0.,0.,0.))

    def test_timeout(self):
        r=RelativeFix()
        for i in range(8):
            t=(i-7)*.05
            r.receive(Packet(i,t,t+.06,.432,-.7),.14)
        measured=r.relative(Fix(.14,.512,-.9))
        self.assertAlmostEqual(measured.x,.08)
        self.assertAlmostEqual(measured.y,-.2)
        with self.assertRaisesRegex(MissingAnchor,'anchor_timeout'):
            r.relative(Fix(.1401,.512,-.9))

    def test_startup(self):
        robot=SimpleNamespace(state=lambda:dict(x=0.,y=0.,yaw=0.,vx=0.,t=0.))
        for form in ('walk','roll'):
            for case in ('tracked','uncorrected','occluded'):
                instrument=Instrument(condition(form,case))
                home=Home.acquire(instrument.calibration(robot))
                self.assertLess(home.halves_mm,1.)
                self.assertEqual(len(instrument.measurements),100)

    def test_timeout_no_output(self):
        fixture=Instrument(condition('walk','occluded'))
        fixture.begin_terminal(73.22)
        for i in range(47):
            fixture.measurement(Fix(73.22+.02*i,.1,.2))
        with self.assertRaisesRegex(MissingAnchor,'anchor_timeout'):
            fixture.measurement(Fix(74.16,.1,.2))
        self.assertEqual(fixture.measurements[-1]['x_m'],'')
        self.assertEqual(fixture.measurements[-1]['y_m'],'')
        self.assertAlmostEqual(fixture.measurements[-1]['age_ms'],160.)

    def test_measured_translation_equivariance(self):
        estimates=[]
        for ox,oy in ((0.,0.),(.123,-.237)):
            r=RelativeFix()
            for i in range(8):
                t=(i-7)*.05
                r.receive(Packet(i,t,t+.06,.1+ox,.2+oy),.07)
            estimates.append(r.relative(Fix(.07,.32+ox,-.5+oy)))
        self.assertAlmostEqual(estimates[0].x,estimates[1].x)
        self.assertAlmostEqual(estimates[0].y,estimates[1].y)

if __name__=='__main__':
    unittest.main(verbosity=2)

