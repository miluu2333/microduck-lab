"""Small sensor-only checks, separate from dynamic lap evidence."""
import unittest,inspect
from common import *
from odometry import Vision
from pixels import locate,FrameError
from visual_run import VisionLap

class SensorTests(unittest.TestCase):
    def test_no_world_input(self):
        self.assertEqual(tuple(inspect.signature(Vision.read).parameters),
                         ('self','t','fresh_gyro','head','rgb'))
        self.assertEqual(tuple(inspect.signature(Vision.inertial_step).parameters),('self','gyro','accel'))
        for fn in (Vision.read,Vision.inertial_step,locate):
            self.assertFalse(set(fn.__code__.co_names)&{'qpos','qvel','sensor','state','trace','track_error','tof100','camera','progress_m','winding'})
        self.assertEqual(set(VisionLap._command.__code__.co_names)&{'qvel','trace','complete','progress_m'},set())

    def test_original_pixel_sign(self):
        yest=[]
        for y in [-.004,+.004]:
            (px,py,angle),stats=locate(arena.camera(0.,y,0.,0.,0.),0.,0.,(.005,-.003,.007))
            self.assertLess(abs(py-y),.0016)
            self.assertGreater(stats[0],100)
            self.assertGreater(stats[1],100)
            yest.append(py)
        self.assertGreater(yest[1]-yest[0],.005)

    def test_blank_initialization(self):
        with self.assertRaises(FrameError):
            locate(np.zeros((240,320,3),np.uint8),0.,0.,(0.,0.,0.))

    def test_same_inertial_different_image(self):
        # Fabricated constant sensor inputs isolate the causal effect of pixels
        # on commanded angles. This is not a simulation rollout.
        vals=[]
        for y in [-.002,+.002]:
            im=arena.camera(0.,y,0.,0.,0.)
            loc=Vision(np.zeros(4),np.zeros(3))
            cmd=MeasuredPolicy('walk',np.zeros(14),'standard')
            for n in range(128):
                obs=loc.read(n*.005,head=np.zeros(4),rgb=im if n%20==0 else None)
                act=cmd.act(obs)
                loc.inertial_step(np.zeros(3),np.array([0.,0.,9.81]))
            vals.append(act)
        self.assertGreater(np.linalg.norm(vals[0]-vals[1]),.01)

if __name__=='__main__':unittest.main()

