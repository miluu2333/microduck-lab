import unittest

from branch_center import REAIM_THRESHOLD, needs_reaim


class StandingReaimGate(unittest.TestCase):
    def test_only_before_first_step_when_head_is_ready_and_misaligned(self):
        self.assertTrue(needs_reaim(0, True, REAIM_THRESHOLD + .01, True))
        for walks, ready, err, enabled in [
                (1, True, .08, True),
                (0, False, .08, True),
                (0, True, REAIM_THRESHOLD - .01, True),
                (0, True, .08, False)]:
            with self.subTest(walks=walks, ready=ready, err=err, enabled=enabled):
                self.assertFalse(needs_reaim(walks, ready, err, enabled))


if __name__ == '__main__':
    unittest.main()
