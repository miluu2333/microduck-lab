import tempfile
import unittest
from pathlib import Path
from contracts import Reading, parse_command
from demo import run
from search import Search
from sim_field import SimField

CMD = '探索并寻找红色标志'


class MissionTests(unittest.TestCase):
    def test_find_after_backtrack(self):
        with tempfile.TemporaryDirectory() as d:
            r = run('target', CMD, Path(d))
            self.assertEqual((r['status'],r['reason'],r['steps']),('found','B',49))
            self.assertEqual(r['checked'],['S','J1','A'])
            self.assertEqual([x['marker'] for x in r['events'] if x['event']=='backtracked'], ['J1'])
            self.assertTrue((Path(d)/'evidence.ppm').exists())
            self.assertTrue((Path(d)/'route.svg').exists())

    def test_absence_only_after_checking(self):
        r = run('absent', CMD)
        self.assertEqual((r['status'],r['steps']), ('not_found',72))
        self.assertEqual(set(r['checked']), {'S','J1','A','B'})
        self.assertAlmostEqual(r['route'][-1][0], 0)
        self.assertAlmostEqual(r['route'][-1][1], 0)

    def test_depth_halts(self):
        for case, reason in [('depth_lost','depth_unknown'),('depth_replayed','depth_replayed'),('blocked','depth_blocked')]:
            with self.subTest(case=case):
                r = run(case, CMD)
                self.assertEqual((r['status'],r['reason'],r['steps']), ('incomplete',reason,4))

    def test_backtrack_wrong_marker(self):
        r = run('bad_marker', CMD)
        self.assertEqual((r['status'],r['reason'],r['steps']), ('incomplete','marker_unverified',38))

    def test_dark_missing_or_transient_never_becomes_confirmed(self):
        for case in ('rgb_lost','dark_rgb','rgb_transient'):
            r = run(case, CMD)
            self.assertEqual((r['status'],r['reason']), ('incomplete','unresolved_observations'))
            self.assertNotIn('B',r['checked'])

    def test_cancel_and_budget(self):
        self.assertEqual(run('cancel', CMD)['steps'], 5)
        self.assertEqual(run('target','停止')['steps'], 0)
        r = Search(SimField(), step_limit=3).run()
        self.assertEqual((r['steps'], r['reason']), (3,'step_budget'))

    def test_mixed_script_not_permissive(self):
        self.assertEqual(parse_command('尋找紅色標誌。'), 'red_marker')
        for command in ('不要找紅色標誌', '提到尋找紅色標誌', ''):
            with self.assertRaises(ValueError):
                parse_command(command)

    def test_validity(self):
        self.assertEqual(Reading(1,.26,True,True,1.,1.).state(),'unknown')
        self.assertEqual(Reading(1,0.,True,True,float('nan'),1.).state(),'unknown')
        self.assertRaises(ValueError,parse_command,'不要找红色标志')


if __name__ == '__main__':
    unittest.main()
