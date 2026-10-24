import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from reading_priority.data import ROOT, sha256

SPEC = importlib.util.spec_from_file_location(
    'historical_acceptance_driver', ROOT / 'scripts/ensemble_acceptance.py')
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


class AcceptanceReceiptTests(unittest.TestCase):
    def journal(self, directory, exit_code=0):
        log = directory / 'execution' / '000-run.log'
        log.parent.mkdir(parents=True)
        log.write_text('ok\n')
        document = {'schema_version': 1, 'checks': {}, 'commands': [{
            'label': 'run', 'command': ['uv', 'run', 'python', 'scripts/ensemble.py'],
            'cwd': str(ROOT), 'exit_code': exit_code,
            'log_path': str(log), 'log_sha256': sha256(log)}]}
        (directory / 'execution-evidence.json').write_text(json.dumps(document))
        return log

    def test_genuine_receipt_is_certified(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.journal(directory)
            DRIVER.publish_check(directory, 'good', {'passed': True}, ['run'])
            journal = json.loads((directory / 'execution-evidence.json').read_text())
            self.assertTrue(journal['checks']['good']['passed'])
            self.assertEqual(journal['checks']['good']['command_indices'], [0])

    def test_failed_missing_or_unexecuted_checks_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.journal(directory)
            with self.assertRaises(RuntimeError):
                DRIVER.publish_check(directory, 'bad', {'passed': False}, ['run'])
            with self.assertRaises(RuntimeError):
                DRIVER.publish_check(directory, 'missing', {'passed': True}, ['absent'])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.journal(directory, exit_code=1)
            with self.assertRaises(RuntimeError):
                DRIVER.publish_check(directory, 'failed', {'passed': True}, ['run'])

    def test_source_fingerprint_is_stable(self):
        first = DRIVER.ensemble_source_fingerprint()
        second = DRIVER.ensemble_source_fingerprint()
        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)


if __name__ == '__main__':
    unittest.main()
