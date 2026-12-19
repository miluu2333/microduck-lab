"""Isolation, equivalence, packet schedule and nonanticipation checks."""
import unittest
import inspect
from dataclasses import replace
from control import DT,Plan,WALK,Predict,controller,MeasuredPolicy,np
from bench_act import HeldControl,CAL,tomllib
from precision_stop import Frame
from protocol import HELD,VALIDATION,MODES
from delay import Delayed
from stop_test import SCENARIOS

NAMES=[j['name'] for j in tomllib.loads(CAL.read_text(encoding='utf8'))['joints'] if j['name']!='mouth']


def frames(n=800):
    for i in range(n):
        t=DT*i
        yield Frame(t,.02*t,-.001,.02,.02,-.001,.012,.025,min(i,2))


class Unit(unittest.TestCase):
    def test_no_holdout_overlap(self):
        self.assertEqual(len(set(VALIDATION)),40)
        self.assertFalse(set(s[0] for s in HELD.values())&set(s[0] for s in SCENARIOS.values()))

    def test_legacy_equivalence(self):
        for form,plan in [('roll',Plan()),('walk',WALK)]:
            for d in [1,2]:
                orig=HeldControl(MeasuredPolicy(form,np.zeros(14),'standard'),NAMES,75,'round',d,
                        {'smoothing':plan.window,'amp':plan.amp if form=='roll' else None})
                new=Delayed(controller(form,np.zeros(14),NAMES,plan),'d'+str(5*d),100)
                for f in frames():
                    self.assertTrue(np.array_equal(orig.act(f),new.act(f)))
                self.assertEqual(new.command.packets,300)

    def test_causal_stop_on_observed_lap(self):
        from candidates import PLANS
        from precision_lap import R,H
        for form,name in [('roll','mean'),('walk','walkhip2')]:
            h=controller(form,np.zeros(14),NAMES,PLANS[name])
            def feed(x,y,ticks):
                for _ in range(ticks):
                    h.act(Frame(.005*h.tick,x,y,0.,0.,0.,0.,0.,0))
            for x,y in ((0,0),(H,0),(H+R,R),(H,2*R),(-H,2*R),(-H-R,R),(-H,0)):
                feed(x,y,80)
            feed(-.01,0,400)
            self.assertIsNone(h.brake_time)
            feed(.002,0,120)
            self.assertIsNotNone(h.brake_time)
            self.assertEqual([e[0] for e in h.events],['slow','brake'])

    def test_transport_is_hidden(self):
        plan=replace(Plan(),align=True,pitch=1.,lead=1.,phase=1.)
        ref=None
        for mode in MODES:
            host=controller('roll',np.zeros(14),NAMES,plan)
            bus=Delayed(host,mode,1207)
            self.assertEqual(list(inspect.signature(host.policy.act).parameters),['f'])
            for obj in (host,host.policy):
                self.assertFalse(set(vars(obj)) & {'mode','arrivals','rng','bot','trace','complete','score','success'})
            commands=[]
            for f in frames():
                bus.act(f)
                commands.append(host.last.copy())
            if ref is not None:
                self.assertTrue(np.array_equal(ref,commands))
            else:ref=commands
            t=np.asarray(bus.arrivals)
            self.assertTrue(np.all(np.diff(t[:,1])>0))
            self.assertEqual(set(np.diff(t[:,0])),{2,3})
            self.assertLessEqual(host.max_tick_error,.5)
            self.assertTrue(set(t[:,1]-t[:,0])<={1,2})


if __name__=='__main__':unittest.main()

