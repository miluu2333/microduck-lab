import unittest
from unittest.mock import patch

from station_alignment import TURN_TICKS, turn


class FinalTurnTick(unittest.TestCase):
    def test_deadline_checks_angle_only_after_stability_gate(self):
        for last_heading, last_up, expected in [
                (.5, 1., 'aligned'), (.46, 1., 'timeout'), (.5, .89, 'unstable')]:
            with self.subTest(last_heading=last_heading, last_up=last_up):
                class Body:
                    ticks=0

                    def sample(self):
                        at_deadline=self.ticks==TURN_TICKS
                        return dict(heading=last_heading if at_deadline else 0.,
                                    up=last_up if at_deadline else 1., z=.12)

                    def tick(self, *args):
                        self.ticks+=1
                        return self.sample()

                body=Body()
                with patch('station_alignment.stop',return_value={'result':'held'}) as brake:
                    result=turn(body,.5)
                self.assertEqual(result['result'],expected)
                self.assertEqual(result['ticks'],TURN_TICKS)
                brake.assert_called_once_with(body,'baseline')

    def test_explicit_budget_and_trace_stop_at_the_same_limit(self):
        class Body:
            ticks=0

            def sample(self):
                return dict(heading=0.,up=1.,z=.12)

            def tick(self,*args):
                self.ticks+=1
                return self.sample()

        for limit,expected_ticks in ((5,5),(12,12)):
            with self.subTest(limit=limit):
                body=Body();trace=[]
                with patch('station_alignment.stop',return_value={'result':'held'}):
                    result=turn(body,.5,limit=limit,trace=trace)
                self.assertEqual(result['result'],'timeout')
                self.assertEqual(result['ticks'],expected_ticks)
                self.assertEqual(body.ticks,expected_ticks)
                self.assertEqual(len(trace),expected_ticks)
                self.assertTrue(all(sample[1]>0 for sample in trace))
