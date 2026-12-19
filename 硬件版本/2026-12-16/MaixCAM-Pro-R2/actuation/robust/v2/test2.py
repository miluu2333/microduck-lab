"""Input isolation checks for the v2 host. No plant needed."""
import unittest
from holdout2 import HERE,VALIDATION2,V2
from feedback import host
from lock2 import old_failures
from control import controller
from options import OPTIONS
from test_robust import NAMES,frames,np
from protocol import MODES
from delay import Delayed
from validate_robust import verify,Plan
import json


class V2(unittest.TestCase):
    def test_seeds(self):
        from holdout2 import V2 as reserved
        assert len(set(VALIDATION2))==40 and len(old_failures())==6
        forbidden={s[0] for s in reserved.values()}
        for sub in ('../validation','../tune','screen','development'):
            for f in (HERE/sub).glob('*.json'):
                cfg=json.loads(f.read_text(encoding='utf8'))['conditions']
                self.assertNotIn(cfg['seed'],forbidden)

    def test_same_without_changes(self):
        original=verify()['plan']
        for form,label in [('walk','w0'),('roll','r0')]:
            one=controller(form,np.zeros(14),NAMES,Plan(**original[form]))
            two=host(form,np.zeros(14),NAMES,OPTIONS[label])
            for f in frames():
                self.assertTrue(np.array_equal(one.act(f),two.act(f)))

    def test_timing_is_outside_host(self):
        for label,p in OPTIONS.items():
            form='walk' if label.startswith('w') else 'roll'
            a=host(form,np.zeros(14),NAMES,p)
            b=host(form,np.zeros(14),NAMES,p)
            t1,t2=Delayed(a,'d5',130),Delayed(b,'mix75',924)
            for f in frames(120):
                t1.act(f)
                t2.act(f)
                self.assertTrue(np.array_equal(a.last,b.last))
            self.assertEqual(a.packets,45)
            self.assertTrue(a.max_tick_error<=.5)


if __name__=='__main__':unittest.main()
