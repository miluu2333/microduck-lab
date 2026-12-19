"""Unit checks. No simulator, board or servo command is required for these."""
import inspect
import unittest
from bench_act import CAL, HeldControl, TICK, np, tomllib
from precision_stop import Frame, MeasuredPolicy
from precision_lap import R,H


def controller(hz=100, delay=0):
    names=[j['name'] for j in tomllib.loads(CAL.read_text(encoding='utf8'))['joints'] if j['name']!='mouth']
    return HeldControl(MeasuredPolicy('roll',np.zeros(14),'standard'),names,hz,'round',delay)


class Check(unittest.TestCase):
    def test_encoding(self):
        p=controller()
        self.assertEqual(p.ids,[20,21,22,23,24,30,31,32,33,10,11,12,13,14])
        self.assertTrue(np.all(p.zero==2048) and np.all(p.sign==-1))
        for angle,count in [(0.,2048),(.49*TICK,2048),(.51*TICK,2047),(-.51*TICK,2049),(1024*TICK,1024)]:
            q=p.quantize(np.full(14,angle))
            self.assertAlmostEqual(q[0],(2048-count)*TICK)
        self.assertLessEqual(p.max_tick_error,.5)
        with self.assertRaises(ValueError):p.quantize(np.full(14,-2048*TICK))

    def test_hold_and_queue(self):
        for hz in (50,75,100,200):
            p=controller(hz,1)
            p.policy.act=lambda f:np.full(14, f.clock*TICK)
            last=0
            for i in range(200):
                q=p.act(Frame(i,0.,0.,0.,0.,0.,0.,0.,0))
                self.assertAlmostEqual(q[0]/TICK,last)
                if i==0 or i*hz//200!=(i-1)*hz//200:last=i
            self.assertEqual(p.packets,hz)

    def test_brake_from_observation_only(self):
        p=controller()
        self.assertEqual(list(inspect.signature(p.act).parameters),['frame'])
        for obj in (p,p.policy):
            self.assertFalse(set(vars(obj))&{'bot','m','d','trace','complete','success','score'})
        # Feed a sensor-only sequence without constructing a simulator.
        # It clocks one entire oval, stops 10 mm short for two seconds, then crosses.
        def feed(x,y):
            p.act(Frame(.005*p.tick,x,y,0.,0.,0.,0.,0.,0))
        for x,y in ((0,0),(H,0),(H+R,R),(H,2*R),(-H,2*R),(-H-R,R),(-H,0)):
            feed(x,y)
        for _ in range(400):feed(-.01,0)
        self.assertIsNone(p.brake_time)
        for _ in range(60):feed(.001,0)
        self.assertIsNotNone(p.brake_time)
        self.assertEqual([e[0] for e in p.events],['slow','brake'])


if __name__=='__main__':unittest.main()
