import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reading_priority.finalization.submission import render_csv
from reading_priority.inclusion_head.config import CSV_SHA256, protocol_defaults
from reading_priority.inclusion_head.io import read_json
from reading_priority.inclusion_head.policy import apply
from reading_priority.inclusion_head.submission import (generate, independent_csv_validation,
                                                        validate_submissions)
from reading_priority.splits import fingerprint


POLICY_CANDIDATE = {'policy': {'family': 'top-blend', 'fraction': '0.70', 'alpha': 0.75}}


def fixture(rows=10):
    ids = tuple(str(index) for index in range(rows))
    gain = {identity: float(rows - index) / rows for index, identity in enumerate(ids)}
    probability = {identity: 1.0 - index / (rows + 1)
                   for index, identity in enumerate(ids)}
    return ids, gain, probability


def write_csv(path, ids, priorities):
    path.write_bytes(render_csv(POLICY_CANDIDATE, priorities, ids))


class IndependentValidationTests(unittest.TestCase):
    def test_exact_csv_passes_and_corruptions_fail(self):
        ids, gain, probability = fixture()
        result = apply(ids, gain, probability)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'submission.csv'
            write_csv(path, ids, result['priority'])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            passed = independent_csv_validation(path, ids, gain, probability,
                                                expected_sha256=digest)
            self.assertTrue(passed['passed'])
            self.assertEqual(passed['selected'], result['n_selected'])

            original = path.read_text()
            cases = {
                'header': original.replace('id,priority', 'id,p', 1),
                'missing': original.replace(f'\n{ids[-1]},', '\n', 1),
                'nonfinite': original.replace(f'\n{ids[0]},{result["priority"][ids[0]]}',
                                              f'\n{ids[0]},inf', 1),
                'negative': original.replace(f'\n{ids[0]},{result["priority"][ids[0]]}',
                                             f'\n{ids[0]},-1', 1),
            }
            for name, text in cases.items():
                with self.subTest(name=name):
                    path.write_text(text)
                    self.assertFalse(independent_csv_validation(
                        path, ids, gain, probability)['passed'])
            # Duplicate a real row rather than relying on a no-op replacement.
            lines = original.splitlines()
            lines.insert(1, lines[1])
            path.write_text('\n'.join(lines) + '\n')
            self.assertFalse(independent_csv_validation(
                path, ids, gain, probability)['passed'])
            # Tied positive priorities.
            positive = [identity for identity in ids if result['priority'][identity] > 0]
            tied = dict(result['priority'])
            tied[positive[1]] = tied[positive[0]]
            write_csv(path, ids, tied)
            self.assertFalse(independent_csv_validation(
                path, ids, gain, probability)['passed'])
            # Wrong checksum.
            write_csv(path, ids, result['priority'])
            self.assertFalse(independent_csv_validation(
                path, ids, gain, probability,
                expected_sha256='0' * 64)['passed'])

    def test_wrong_mask_and_order_fail(self):
        ids, gain, probability = fixture()
        result = apply(ids, gain, probability)
        positive = [identity for identity in ids if result['priority'][identity] > 0]
        negative = [identity for identity in ids if result['priority'][identity] == 0]
        swapped = dict(result['priority'])
        swapped[positive[0]], swapped[negative[0]] = 0, swapped[positive[0]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'submission.csv'
            write_csv(path, ids, swapped)
            self.assertFalse(independent_csv_validation(
                path, ids, gain, probability)['passed'])
            reversed_priority = dict(result['priority'])
            first, second = positive[0], positive[1]
            reversed_priority[first], reversed_priority[second] = (
                reversed_priority[second], reversed_priority[first])
            write_csv(path, ids, reversed_priority)
            self.assertFalse(independent_csv_validation(
                path, ids, gain, probability)['passed'])


class AuthorizationGateTests(unittest.TestCase):
    def decision(self, promotion=False, authorized=False):
        status = ('authorized' if authorized else
                  'refused-no-authorization' if promotion else 'retained-incumbent')
        return {
            'identity': 'decision-identity',
            'promotion_recommendation': promotion,
            'recommended_family': 'B' if promotion else 'A',
            'recommended_config': 'B:C1:r1' if promotion else 'A',
            'deployment_status': status,
            'qualifications': {'B': {'classification': 'promotion'}} if promotion else {},
        }

    def test_policy_only_authorization_refuses_before_fitting(self):
        config = protocol_defaults()
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'recommendation.json').write_text('{}')
            with patch('reading_priority.inclusion_head.submission.require_replay',
                       return_value=({'identity': 'protocol'}, {})), \
                 patch('reading_priority.inclusion_head.submission.recommend',
                       return_value=self.decision(promotion=True)), \
                 patch('reading_priority.inclusion_head.submission.verify_incumbent_bundle',
                       return_value=(None, None, {})), \
                 patch('reading_priority.inclusion_head.submission.sha256',
                       return_value=CSV_SHA256), \
                 patch('reading_priority.inclusion_head.submission.write_json',
                       return_value=None), \
                 patch('reading_priority.inclusion_head.deployment.generate_authorized',
                       side_effect=AssertionError('must not fit full data')):
                result = generate(config, 'checksum', run)
                self.assertEqual(result['status'], 'refused-no-publication')
                self.assertIn('separate explicit authorization', result['reason'])

    def test_no_qualifier_refusal(self):
        config = protocol_defaults()
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'recommendation.json').write_text('{}')
            with patch('reading_priority.inclusion_head.submission.require_replay',
                       return_value=({'identity': 'protocol'}, {})), \
                 patch('reading_priority.inclusion_head.submission.recommend',
                       return_value=self.decision(promotion=False)), \
                 patch('reading_priority.inclusion_head.submission.verify_incumbent_bundle',
                       return_value=(None, None, {})), \
                 patch('reading_priority.inclusion_head.submission.sha256',
                       return_value=CSV_SHA256), \
                 patch('reading_priority.inclusion_head.submission.write_json',
                       return_value=None):
                result = generate(config, 'checksum', run)
                self.assertEqual(result['status'], 'refused-no-publication')
                self.assertIn('no candidate passed', result['reason'])

    def test_authorized_gate_reaches_full_data_path_only_when_authorized(self):
        config = protocol_defaults()
        config['authorization']['changed_inclusion_head'] = True
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'recommendation.json').write_text('{}')
            with patch('reading_priority.inclusion_head.submission.require_replay',
                       return_value=({'identity': 'protocol'}, {})), \
                 patch('reading_priority.inclusion_head.submission.recommend',
                       return_value=self.decision(promotion=True, authorized=True)), \
                 patch('reading_priority.inclusion_head.submission.verify_incumbent_bundle',
                       return_value=(None, None, {})), \
                 patch('reading_priority.inclusion_head.deployment.generate_authorized',
                       return_value={'status': 'authorized'}) as authorized:
                result = generate(config, 'checksum', run)
                self.assertEqual(result, {'status': 'authorized'})
                authorized.assert_called_once()

    def test_validate_refusal_receipt(self):
        config = protocol_defaults()
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'recommendation.json').write_text('{}')
            decision = self.decision(promotion=False)
            content = {
                'schema_version': 1, 'status': 'refused-no-publication',
                'reason': 'no candidate', 'authorization': config['authorization'],
                'protocol_identity': 'protocol', 'recommendation_identity': decision['identity'],
                'promotion_recommendation': False, 'recommended_family': 'A',
                'recommended_config': 'A', 'deployment_status': 'retained-incumbent',
                'incumbent_csv_sha256': CSV_SHA256, 'incumbent_csv_unchanged': True,
                'new_final_evaluations': 0, 'kaggle_action': 'none', 'source': {},
            }
            content['identity'] = fingerprint(content)
            (run / 'submission-refusal.json').write_text(
                __import__('json').dumps(content, indent=2, sort_keys=True) + '\n')
            with patch('reading_priority.inclusion_head.submission.require_replay',
                       return_value=({'identity': 'protocol'}, {})), \
                 patch('reading_priority.inclusion_head.submission.recommend',
                       return_value=decision), \
                 patch('reading_priority.inclusion_head.submission.verify_incumbent_bundle',
                       return_value=(None, None, {})), \
                 patch('reading_priority.inclusion_head.submission.sha256',
                       return_value=CSV_SHA256):
                result = validate_submissions(config, 'checksum', run)
                self.assertTrue(result['passed'])
                self.assertEqual(result['mode'], 'refusal')


if __name__ == '__main__':
    unittest.main()
