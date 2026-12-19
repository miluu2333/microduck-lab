"""Causality check. Counterfactual images only; never a lap or evidence of safety."""
from common import *
import queue_bridge as q
from odometry import Vision
from pixels import FrameError
import unittest
cv2.setNumThreads(1)
def feed(form,y):
    key='queue_'+('walkhip2' if form=='walk' else 'mean')+'_mix6_914_fusion_jpeg_'+form
    m=json.loads((HERE/(key+'.json')).read_text())
    with np.load(HERE/(key+'.npz')) as d:
        names=list(d['joint_names'])
    loc=Vision(np.zeros(4),np.zeros(3),**m['options'])
    c=q.Delayed(q.controller(form,np.zeros(14),names,q.PLANS[m['transport']['plan']]),'mix6',914)
    # The controller and estimator receive identical inertial inputs, joint readings,
    # clocks and initial priors between trials. Only the decoded pixel array changes.
    if y is None:img=np.zeros((240,320,3),np.uint8)
    else:
        a=arena.camera(0.,y,0.,0.,0.)
        img=cv2.imdecode(np.frombuffer(arena.jpg(a,quality=82),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1].copy()
    vec=[]
    for k in range(200):
        obs=loc.read(k*.005,fresh_gyro=np.zeros(3) if k%4==0 else None,
                     head=np.zeros(4),rgb=img if k%20==0 else None)
        vec.append(c.act(obs))
        loc.inertial_step(np.zeros(3),np.array([0.,0.,9.81]))
    return np.asarray(c.arrivals),np.array(vec)
class PixelQueue(unittest.TestCase):
    def test_image_effect(self):
        for form in ('walk','roll'):
            a,neg=feed(form,-.003)
            b,pos=feed(form,+.003)
            np.testing.assert_array_equal(a,b)
            change=np.flatnonzero(np.any(neg!=pos,axis=1))
            self.assertGreater(len(change),0)
            print(form,'different physical ticks',len(change),'of',len(neg),'first changed',int(change[0]))
    def test_blank(self):
        for form in ('walk','roll'):
            with self.assertRaises(FrameError):feed(form,None)
if __name__=='__main__':unittest.main()
