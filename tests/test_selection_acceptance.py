"""Incomplete/fabricated proof documents cannot establish acceptance."""
import json
from pathlib import Path
import tempfile
import unittest

from reading_priority.selection_optimization.acceptance import proof_checks
from reading_priority.selection_optimization.checks import COMMANDS


class AcceptanceTests(unittest.TestCase):
    def test_missing_or_empty_claims_fail(self):
        source = {'fixture': True}
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            self.assertFalse(any(proof_checks(run, source).values()))
            (run / 'checks').mkdir()
            (run / 'checks/index.json').write_text(json.dumps({
                'passed': True, 'source': source, 'commands': []}))
            (run / 'clean-reproduction.json').write_text(json.dumps({
                'passed': True, 'source': source, 'checks': {}, 'commands': [],
                'new_final_evaluations': 0, 'integration_proofs': {'passed': True}}))
            self.assertFalse(any(proof_checks(run, source).values()))

    def test_nonzero_exits_or_missing_log_bytes_fail(self):
        source = {'fixture': True}
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'checks').mkdir()
            receipts = [{'argv': command, 'exit_code': 1, 'log_path': 'absent.log',
                         'log_sha256': '0' * 64} for command in COMMANDS]
            (run / 'checks/index.json').write_text(json.dumps({
                'passed': True, 'source': source, 'commands': receipts}))
            self.assertFalse(proof_checks(run, source)['checks/index.json'])

    def test_clean_flags_without_executed_command_receipts_fail(self):
        source = {'fixture': True}
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            document = {'passed': True, 'source': source, 'new_final_evaluations': 0,
                        'checks': {name: True for name in (
                            'candidate_versions', 'csv:incumbent-v1', 'deployment',
                            'fresh_extraction', 'fresh_two_heads', 'inner_choices',
                            'integration_proofs', 'paired_results', 'qualification',
                            'utilities', 'validation:incumbent-v1', 'vector_content')},
                        'integration_proofs': {'passed': True}, 'commands': []}
            (run / 'clean-reproduction.json').write_text(json.dumps(document))
            self.assertFalse(proof_checks(run, source)['clean-reproduction.json'])


if __name__ == '__main__':
    unittest.main()
