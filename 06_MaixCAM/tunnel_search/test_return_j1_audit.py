import unittest

from return_j1_audit import ordered_departure


class DepartureTests(unittest.TestCase):
    def setUp(self):
        self.chain = [dict(event=name, tick=t, **fields) for name,t,fields in [
            ('endpoint',1,dict(code='B',status='visual_arrival')),
            ('target',2,dict(code='B',status='target_found')),
            ('return_begin',2,{}),('return_turn_stop',3,dict(result='held')),
            ('return_stop',4,dict(result='held')),('return_cruise_begin',4,dict(number=0))]]

    def test_ordered(self):
        self.assertTrue(ordered_departure(self.chain))

    def test_missing_target(self):
        self.assertFalse(ordered_departure(self.chain[:1]+self.chain[2:]))

    def test_early_cruise(self):
        self.assertFalse(ordered_departure([self.chain[-1]]+self.chain))

    def test_rewound_clock(self):
        self.chain[-1]['tick']=2
        self.assertFalse(ordered_departure(self.chain))
