from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from reading_priority.representation_inclusion.config import RepresentationError, protocol_defaults
from reading_priority.representation_inclusion.io import publish as real_publish, write_json as real_write
from reading_priority.representation_inclusion.publication import fit_full, publish_authorized
from tests.test_representation_authorization import authority, context


class AuthorizedRepresentationFixtureTests(unittest.TestCase):
    def test_one_authorized_fixed_fit_reuses_gain_and_publishes_only_recommended_fixture(self):
        value = context()
        value['procedure'].update({'head': protocol_defaults()['head'],
                                   'deployment_source_identity': 'fixture-source'})
        approval = authority(value)
        train_ids = tuple(f'train-{n}' for n in range(2494))
        test_ids = tuple(str(1000 + n) for n in range(596))
        labels = {i: 1 if n % 2 else 5 for n, i in enumerate(train_ids)}
        train, test = np.zeros((2494, 1024)), np.zeros((596, 1024))
        train[:, 0] = 1
        test[:, 0] = 1
        gains = {i: n / 596 for n, i in enumerate(test_ids)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'artifacts/change10/synthetic-authorized'
            def write(path, document, run):
                return real_write(path, document, run, root=root)
            def publish(path, payload, run):
                return real_publish(path, payload, run, root=root)
            with patch('reading_priority.representation_inclusion.publication.source_identity',
                       return_value={'identity': 'fixture-source'}), \
                    patch('reading_priority.representation_inclusion.publication.load_full_data',
                          return_value=(train_ids, test_ids, labels, [])) as load, \
                    patch('reading_priority.representation_inclusion.publication.extract_full_representation',
                          return_value=(train, test, {'content_identity': 'synthetic-vector-content'})) as extract, \
                    patch('reading_priority.representation_inclusion.publication.accepted_gains',
                          return_value=(gains, {'source': 'synthetic-accepted-gains'})), \
                    patch('reading_priority.representation_inclusion.publication.fit_full', wraps=fit_full) as fit, \
                    patch('sklearn.kernel_ridge.KernelRidge.fit', side_effect=AssertionError('gain refit')), \
                    patch('reading_priority.representation_inclusion.publication.write_json', write), \
                    patch('reading_priority.representation_inclusion.publication.publish', publish):
                manifest = publish_authorized(run, value, approval)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(extract.call_count, 1)
            self.assertEqual(fit.call_count, 1)
            self.assertEqual(len(list(run.rglob('submission.csv'))), 1)
            self.assertEqual(manifest['new_final_evaluations'], 0)
            self.assertEqual(manifest['state'], 'independently-validated-awaiting-authorized-clean-reproduction')

    def test_rejected_recommendation_cannot_reach_full_data_or_publish(self):
        value = context()
        value['qualification']['outcomes']['D']['outcome'] = 'Rejected'
        with patch('reading_priority.representation_inclusion.publication.load_full_data',
                   side_effect=AssertionError('unauthorized full-data access')):
            with self.assertRaises(RepresentationError):
                publish_authorized(Path('/unused'), value, authority(value))
