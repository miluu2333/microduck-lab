"""Controller unit tests, separate from full FT rollouts. No simulator state edits."""
import unittest
from inspect import signature
from bench import plant, np
from precision_stop import Frame, MeasuredPolicy, PrecisionStop


class Isolation(unittest.TestCase):
    def test_no_scorer_input(self):
        self.assertEqual(list(signature(MeasuredPolicy.act).parameters),['self','f'])
        self.assertEqual(Frame._fields,
            ('clock','x','y','yaw','vx','vy','pitch','pitch_rate','latency'))
        p=MeasuredPolicy('roll',np.zeros(14),'standard')
        self.assertFalse(set(vars(p)) & {'bot','trace','lap_seconds','complete','success','score'})
        self.assertTrue(np.isfinite(p.act(Frame(0.,0.,0.,0.,0.,0.,0.,0.,0))).all())

    def test_initial_pose_and_observation_lag(self):
        b=plant.make_plant('ft','walk')
        try:
            c=PrecisionStop(b,bias_mm=(1.,.25),delay_steps=2)
            first=c.sensor.read(b.d)
            self.assertEqual((first.x,first.y),(.001,.00025))
            self.assertEqual((b.state()['x'],b.state()['y']),(0.,0.))
            self.assertEqual(c.trace[-1][4],0.)
            self.assertEqual(first.latency,0)
            c.step()
            self.assertAlmostEqual(c.seconds,.02)
            self.assertEqual(len(c.trace),5)
            self.assertEqual(len(c.sensor.queue),3)
            self.assertIsNone(c.control.brake_time)
            with self.assertRaises(ValueError):PrecisionStop(b)
        finally:b.close()

    def test_invalid_challenge(self):
        b=plant.make_plant('ft','roll')
        try:
            for kw in [dict(profile='bad'),dict(delay_steps=-1),dict(noise_mm=float('nan')),
                       dict(bias_mm=(.2,)),dict(speed_noise_mm_s=-1.)]:
                with self.assertRaises(ValueError):PrecisionStop(b,**kw)
        finally:b.close()


if __name__=='__main__':unittest.main()
