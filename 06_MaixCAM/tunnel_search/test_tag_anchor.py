import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from station_adjust import sequence


class StationHeadingAnchor(unittest.TestCase):
    def run_sequence(self, anchor):
        tag = dict(reason='ready', near_sign='A', sign='A', view='up_lock')
        floor = dict(view='down', reason='ready', clearance='clear')
        est = dict(code='A', forward=.05, left=0., error_px=.1, heading=.42)

        def scan(*args, on_view, **kwargs):
            on_view(tag, None)
            on_view(tag, None)
            return [tag, floor]

        body = Mock()
        body.sample.return_value = dict(x=0., y=0., heading=0., t=0.)
        with tempfile.TemporaryDirectory() as tmp, \
                patch('station_adjust.scan_live', side_effect=scan), \
                patch('station_adjust.localize', return_value=est):
            out = Path(tmp)
            sequence(out, Mock(), body, 'A', anchor=anchor)
            return json.loads((out / 'adjust.json').read_text(encoding='utf-8'))

    def test_one_anchor_per_station_from_a_localized_plate(self):
        seen = []
        log = self.run_sequence(seen.append)
        self.assertEqual(seen, [.42])
        anchors = [row for row in log if row['event'] == 'heading_anchor']
        self.assertEqual(len(anchors), 1)
        self.assertAlmostEqual(anchors[0]['heading'], .42, places=12)

    def test_no_anchor_when_disabled(self):
        log = self.run_sequence(None)
        self.assertEqual([row for row in log if row['event'] == 'heading_anchor'], [])


if __name__ == '__main__':
    unittest.main()
