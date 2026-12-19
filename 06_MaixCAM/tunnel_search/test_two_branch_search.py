import unittest
from two_branch_search import decide


class SearchDecisions(unittest.TestCase):
    def test_one_negative(self):
        self.assertEqual(decide({'B':'target_not_seen_here'}),'inspect_A')

    def test_complete_negative(self):
        self.assertEqual(decide(dict.fromkeys('AB','target_not_seen_here')),'not_seen_at_either')

    def test_unknown_is_not_negative(self):
        self.assertEqual(decide({'B':'target_not_seen_here','A':'target_unknown'}),'incomplete')

    def test_found(self):
        self.assertEqual(decide({'B':'target_not_seen_here','A':'target_found'}),'found_A')
