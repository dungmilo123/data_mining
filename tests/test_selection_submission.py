"""Deployment authorization and independent CSV rejection fixtures."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.test_selection_policies import fixture
from reading_priority.selection_optimization.config import REFERENCE_ID, SelectionError, protocol_defaults
from reading_priority.selection_optimization.policies import apply, policy
from reading_priority.selection_optimization.submission import generation_authorization, independent_csv_validation
from reading_priority.selection_optimization.submission import validate_submissions


class SubmissionTests(unittest.TestCase):
    def test_changed_manifest_hash_fails_before_any_csv_is_trusted(self):
        with patch('reading_priority.selection_optimization.submission.generation_authorization',
                   return_value=({'identity': 'p'}, {'identity': 'd'}, {})), \
             patch('reading_priority.selection_optimization.submission.read_json',
                   return_value={'identity': 'old', 'entries': [{'changed': True}]}):
            with self.assertRaisesRegex(SelectionError, 'stale submission manifest'):
                validate_submissions(protocol_defaults(), 'unused', Path('unused'))

    def test_generation_requires_policy_seal_before_full_data_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            with patch('reading_priority.selection_optimization.submission.require_replay', return_value=({}, {})), \
                 patch('reading_priority.selection_optimization.deployment.load_train_labels',
                       side_effect=AssertionError('must not access deployment truth')):
                with self.assertRaisesRegex(SelectionError, 'already sealed'):
                    generation_authorization(protocol_defaults(), 'unused', run)

    def test_fixed_and_adaptive_csv_validation_and_malformed_inputs(self):
        bundle = fixture()
        for policy_id in (REFERENCE_ID, 'adaptive:blend-0.75:1.00'):
            result = apply(bundle, policy_id)
            priorities = result['priority']
            payload = 'id,priority\n' + ''.join(f'{i},{priorities[i]}\n' for i in sorted(bundle.ids))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'submission.csv'
                path.write_text(payload)
                proof = independent_csv_validation(path, policy(policy_id), bundle, bundle.ids)
                self.assertTrue(proof['passed'])
                for altered in [payload.replace('id,priority', 'id,score'),
                                payload + 'unknown,0\n',
                                '\n'.join(payload.splitlines()[:-1]) + '\n',
                                payload + payload.splitlines()[1] + '\n',
                                payload.replace(',0\n', ',nan\n', 1),
                                payload.replace(',0\n', ',-1\n', 1),
                                payload.replace(',0\n', ',inf\n', 1),
                                payload.replace(',1\n', ',2\n', 1),
                                payload.replace(',3\n', ',1\n', 1),
                                payload.replace(',0\n', ',1\n', 1)]:
                    path.write_text(altered)
                    with self.subTest(policy=policy_id, payload=altered):
                        self.assertFalse(independent_csv_validation(path, policy(policy_id), bundle, bundle.ids)['passed'])
                path.write_text(payload)
                self.assertFalse(independent_csv_validation(path, policy(policy_id), bundle, bundle.ids,
                                                            expected_sha256='0' * 64)['passed'])


if __name__ == '__main__':
    unittest.main()
