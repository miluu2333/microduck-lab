import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from run_return_matrix import main


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)

    def test_untracked(self):
        (self.out/'old.txt').touch()
        with self.assertRaisesRegex(SystemExit, 'Untracked'):
            main(self.out)

    @patch('run_return_matrix.subprocess.run')
    def test_partial(self, run):
        run.return_value.returncode = 1
        with self.assertRaisesRegex(SystemExit, 'execution failed'):
            main(self.out)
        (self.out/'clear').mkdir()
        with self.assertRaisesRegex(SystemExit, 'Incomplete clear'):
            main(self.out)
        self.assertEqual(run.call_count, 1)

    @patch('run_return_matrix.subprocess.run')
    def test_resume_and_reaudit(self, run):
        run.return_value.returncode = 1
        with self.assertRaises(SystemExit):
            main(self.out)
        for case in ('clear','hidden','dropout'):
            dest = self.out/case
            (dest/'branch').mkdir(parents=True)
            for name in ('branch/events.json','result.json','trajectory.npz'):
                (dest/name).touch()
        run.reset_mock()
        run.return_value.returncode = 2
        self.assertEqual(main(self.out), 2)
        self.assertEqual(run.call_count, 1)
        self.assertIn('return_j1_audit.py', run.call_args.args[0])

    def test_changed_manifest(self):
        (self.out/'matrix_inputs.json').write_text('{}')
        with self.assertRaisesRegex(SystemExit, 'changed'):
            main(self.out)

    @patch('run_return_matrix.subprocess.run')
    def test_home_matrix_not_reused_for_junction(self,run):
        run.return_value.returncode=1
        with self.assertRaisesRegex(SystemExit,'execution failed'):
            main(self.out,home=True)
        self.assertIn('--return-home',run.call_args.args[0])
        with self.assertRaisesRegex(SystemExit,'changed'):
            main(self.out)
