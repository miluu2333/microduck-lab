import json
import tempfile
import unittest
from pathlib import Path

from matrix_page import fault_rows, matrix_rows, render, voice_rows

AUDIT = {'passed': 1, 'audited': 2, 'total': 2, 'variants': {
    'fixed': {'B': {'passed': True, 'state': 'audited', 'reason': 'found_B_home_confirmed', 'endpoint_rescans': []},
              'absent': {'passed': False, 'state': 'audited', 'reason': 'incomplete_return_mid_heading_guard'}}}}


class MatrixPage(unittest.TestCase):
    def test_matrix_rows_flatten_variants(self):
        rows = matrix_rows(AUDIT)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['variant'], 'fixed')
        self.assertTrue(rows[0]['passed'])
        self.assertFalse(rows[1]['passed'])
        self.assertEqual(rows[1]['reason'], 'incomplete_return_mid_heading_guard')

    def test_fault_rows_read_home_and_independent_audits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'home_audit.json').write_text(json.dumps(
                {'clear': {'passed': True, 'reason': 'B_return_S_confirmed'}}), encoding='utf-8')
            rows = fault_rows(root)
        self.assertEqual(rows, [dict(case='clear', passed=True, reason='B_return_S_confirmed')])

    def test_voice_rows_expose_per_mode_and_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.json'
            path.write_text(json.dumps({'decision': 'keep_whitelist_no_widen', 'per_mode': {
                'echo': {'mode': 'echo', 'positives': 3, 'positive_ok': 2, 'negatives': 4, 'false_command': 0}}}),
                encoding='utf-8')
            rows, decision = voice_rows(path)
        self.assertEqual(decision, 'keep_whitelist_no_widen')
        self.assertEqual(rows[0]['positive_ok'], 2)

    def test_render_contains_counts_and_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'matrix_audit.json').write_text(json.dumps(AUDIT), encoding='utf-8')
            html = render(root, [], root / 'missing-report.json', root / 'missing-decision.json')
        self.assertIn('扰动矩阵 1/2', html)
        self.assertIn('incomplete_return_mid_heading_guard', html)
        self.assertIn('缺少语音报告', html)
        self.assertIn('缺少姿态决策文件', html)


if __name__ == '__main__':
    unittest.main()
