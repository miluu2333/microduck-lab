import json, math, unittest
from pathlib import Path
from dataclasses import fields
import torch
from rewards import Batch, terms, reward, twist, WEIGHTS


def sample(**kw):
    z = torch.zeros(4)
    d = {f.name:z.clone() for f in fields(Batch)}
    for key in ('brake','track','discontinuity','fallen'):
        d[key]=z.bool()
    d.update(up=z+1, vx=z+.25, speed_ref=z+.25, action_delta=torch.zeros(4,14))
    for key,value in kw.items():
        d[key]=torch.full_like(d[key],value)
    return Batch(**d)


class TestRoller(unittest.TestCase):
    def test_mix(self):
        c=json.loads(Path(__file__).with_name('course.json').read_text(encoding='utf8'))
        for i,s in enumerate(c['stages']):
            self.assertAlmostEqual(sum(s['mix']),1.)
            self.assertEqual(len(s['mix']),len(c['modes']))
            self.assertTrue(all(v>0 for v in s['mix'][:i+1]))
            self.assertFalse(any(s['mix'][i+1:]))
    def test_sign_clip_wrap(self):
        x=twist(torch.tensor([.9,-1.,.3]),torch.tensor([1.,-1.,2*math.pi+.1]))
        torch.testing.assert_close(x,torch.tensor([[.6,0,.5],[0.,0,-.5],[.3,0,.1]]))
    def test_direction(self):
        self.assertTrue((reward(sample())>reward(sample(vx=0.))).all())
        self.assertTrue((reward(sample(vx=0.))>reward(sample(vx=-.25))).all())
        self.assertTrue((reward(sample(speed_ref=0.,vx=0.))>reward(sample(speed_ref=0.))).all())
    def test_symmetry(self):
        torch.testing.assert_close(reward(sample(error=.2,prev_error=.3,yaw_rate=.8)),reward(sample(error=-.2,prev_error=-.3,yaw_rate=-.8)))
    def test_step_and_convergence(self):
        for key in ('closing','crossing'):
            self.assertTrue((terms(sample(error=-.02,prev_error=.1,yaw_rate=1.,discontinuity=True))[key]==0).all())
        self.assertTrue((terms(sample(error=.1,prev_error=.2))['closing']>0).all())
        self.assertTrue((terms(sample(error=.2,prev_error=.1))['closing']<0).all())
    def test_overshoot(self):
        self.assertTrue((reward(sample(error=-.01,prev_error=.01,yaw_rate=1.))<reward(sample(error=.01,prev_error=.01,yaw_rate=1.))).all())
        self.assertTrue((reward(sample(yaw_rate=1.))<reward(sample(yaw_rate=1.,yaw_ref_rate=1.))).all())
    def test_coast(self):
        def r(v,d): return reward(sample(vx=v,brake=True,speed_ref=0.,coast_budget=.15,coast_path=d))
        self.assertTrue((r(0.,.1)>r(-.1,.1)).all())
        self.assertTrue((r(0.,.1)>r(0.,.25)).all())
    def test_track(self):
        self.assertTrue((reward(sample(track=True))>reward(sample(track=True,offset=.08))).all())
        torch.testing.assert_close(reward(sample()),reward(sample(offset=2.)))
    def test_fall(self):
        b=sample(); b.fallen[2]=True
        for dt in [.02,.01]:
            v=reward(b,dt)
            self.assertAlmostEqual(float(v[2])*dt,-20.)
            self.assertTrue(v[0]>0)
    def test_batch(self):
        b=sample(); t=terms(b)
        self.assertEqual(set(t),set(WEIGHTS))
        for v in t.values():
            self.assertEqual(v.shape,(4,)); self.assertTrue(torch.isfinite(v).all())
        if torch.cuda.is_available():
            gpu=Batch(**{k:v.cuda() for k,v in vars(b).items()})
            torch.testing.assert_close(reward(gpu).cpu(),reward(b))

if __name__=='__main__': unittest.main()
