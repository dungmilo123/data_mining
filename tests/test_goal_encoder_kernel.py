"""Supervised cached vectors cannot silently cross validation folds."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from reading_priority.data import ROOT

SPEC = importlib.util.spec_from_file_location(
    'goal_encoder_kernel', ROOT / 'scripts/goal_encoder_kernel.py')
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


class SupervisedFeatureIdentityTests(unittest.TestCase):
    def setUp(self):
        self.source = {'source_sha256': 'source-a',
                       'spec': {'model': 'unit-encoder', 'revision': 'fixed'}, 'hyper': {}}
        self.metadata = {'source_sha256': 'source-a', 'fold_digest': 'fit-a',
                         'seed': 42, 'epoch': 1, 'model': 'unit-encoder',
                         'revision': 'fixed', 'hyper': {}}

    def test_rejects_vectors_trained_on_another_fitting_population(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'features.npz'
            np.savez(path, ids=['a', 'b'], vectors=np.eye(2, dtype=np.float32),
                     metadata=json.dumps({**self.metadata, 'fold_digest': 'another-fit'}))
            with self.assertRaisesRegex(ValueError, 'fold_digest mismatch'):
                DRIVER.load_features(path, ['a', 'b'], self.source, 'fit-a', 42, 1)

    def test_paper_identity_not_export_row_order_controls_similarity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'features.npz'
            np.savez(path, ids=['a', 'b'], vectors=np.eye(2, dtype=np.float32),
                     metadata=json.dumps(self.metadata))
            vectors = DRIVER.load_features(path, ['b', 'a'], self.source, 'fit-a', 42, 1)
            similarity_to_b = vectors @ np.array([0., 1.])
            np.testing.assert_array_equal(similarity_to_b, [1., 0.])


if __name__ == '__main__':
    unittest.main()
