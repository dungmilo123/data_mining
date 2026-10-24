import json
from pathlib import Path
import tempfile
import unittest

from reading_priority.finalization.config import load_config
from reading_priority.finalization.io import (append_evidence, command_receipt,
                                              copy_clean_snapshot, verify_receipts)
from reading_priority.finalization.reproduce import reproduce


class ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/finalization.json')

    def test_missing_falsified_and_valid_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / 'run'
            run.mkdir()
            output = run / 'out.json'
            output.write_text('{}')
            receipt = command_receipt(
                'prepare', ['finalize.py', 'prepare'], run, 0, 'ok', '',
                inputs=['experiments/finalization.json'], outputs=[output],
                seeds=self.config['seeds'])
            self.assertFalse(verify_receipts(run, ['prepare'], self.config)['passed'])
            append_evidence(run, receipt, self.config)
            self.assertTrue(verify_receipts(run, ['prepare'], self.config)['passed'])
            output.write_text('{"changed": true}')
            self.assertFalse(verify_receipts(run, ['prepare'], self.config)['passed'])

    def test_nonzero_exit_is_falsified(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / 'run'
            run.mkdir()
            receipt = command_receipt('prepare', ['finalize.py', 'prepare'], run, 1,
                                      '', 'error')
            append_evidence(run, receipt, self.config)
            result = verify_receipts(run, ['prepare'], self.config)
            self.assertFalse(result['passed'])
            self.assertTrue(result['failed'])

    def test_clean_snapshot_excludes_caches_and_git(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'clean'
            copy_clean_snapshot(target)
            self.assertTrue((target / 'src/reading_priority/finalization/config.py').is_file())
            self.assertTrue((target / 'datasets/train.csv').is_file())
            self.assertFalse((target / '.git').exists())
            self.assertFalse((target / 'artifacts/change07').exists())
            self.assertFalse((target / '.venv').exists())

    def test_reproduce_rejects_nonempty_workdir(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'run'
            run.mkdir()
            (run / 'decision.json').write_text(json.dumps({
                'decision': {'primary_tuple': {'required_encoders': []}}}))
            workdir = root / 'work'
            workdir.mkdir()
            (workdir / 'existing').write_text('x')
            with self.assertRaises(Exception):
                reproduce(self.config, run, workdir)
