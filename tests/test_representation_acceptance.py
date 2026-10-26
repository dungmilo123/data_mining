from pathlib import Path
import tempfile
import unittest

from reading_priority.representation_inclusion.acceptance import COMMANDS, verify_checks
from reading_priority.representation_inclusion.config import RepresentationError
from reading_priority.representation_inclusion.io import write_json
from reading_priority.representation_inclusion.protocol import seal


class AcceptanceReceiptTests(unittest.TestCase):
    def test_missing_or_empty_receipts_do_not_count_as_executed_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'artifacts/change10/checks-fixture'
            with self.assertRaises(RepresentationError):
                verify_checks(run)
            write_json(run / 'checks/index.json', seal({'commands': {}}), run, root=root)
            with self.assertRaises(RepresentationError):
                verify_checks(run)

    def test_declared_success_with_missing_log_or_failed_exit_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'artifacts/change10/checks-fixture'
            commands = {name: {'argv': argv, 'exit_code': 0, 'log_path': 'missing.log', 'log_sha256': 'fake'}
                        for name, argv in COMMANDS.items()}
            write_json(run / 'checks/index.json', seal({'commands': commands}), run, root=root)
            with self.assertRaises(RepresentationError):
                verify_checks(run)
