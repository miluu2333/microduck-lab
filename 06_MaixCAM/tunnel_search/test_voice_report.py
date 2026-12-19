import unittest

from voice_noise_check import ALLOWED, summarize


def row(mode, expected, recognized, file='x.wav'):
    return dict(file=file, mode=mode, expected=expected, recognized=recognized)


class VoiceSummary(unittest.TestCase):
    def test_per_mode_counts_and_clean_decision(self):
        rows = [row('near', 'stop', 'stop'), row('near', 'reject', 'reject'),
                row('echo', 'stop', 'stop'), row('echo', 'reject', 'reject')]
        s = summarize(rows)
        self.assertEqual(s['per_mode']['near']['positive_ok'], 1)
        self.assertEqual(s['per_mode']['echo']['false_command'], 0)
        self.assertEqual(s['decision'], 'keep_whitelist')
        self.assertEqual(s['allowed_actions'], list(ALLOWED))
        self.assertEqual(s['misses'], [])

    def test_miss_keeps_the_whitelist_but_blocks_widening(self):
        s = summarize([row('noise12', 'stop', 'reject'), row('noise12', 'reject', 'reject')])
        self.assertEqual(len(s['misses']), 1)
        self.assertEqual(s['misses'][0]['mode'], 'noise12')
        self.assertEqual(s['decision'], 'keep_whitelist_no_widen')

    def test_false_dispatch_dominates_the_decision(self):
        s = summarize([row('echo', 'reject', 'red_marker')])
        self.assertEqual(s['per_mode']['echo']['false_command'], 1)
        self.assertEqual(s['decision'], 'do_not_dispatch')


if __name__ == '__main__':
    unittest.main()
