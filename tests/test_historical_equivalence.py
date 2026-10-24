import os
import unittest
from unittest.mock import patch

import numpy as np

from reading_priority.historical_ensemble.config import check_reference, load_config
from reading_priority.historical_ensemble.features import HistoricalFeatures, view
from reading_priority.historical_ensemble.protocol import load_embedding_store
from reading_priority.historical_ensemble.verification import (cross_version_status,
                                                               real_development_parity,
                                                               synthetic_parity,
                                                               verify_equivalence)
from reading_priority.semantic import development_records, load_config as load_semantic_config, load_protocol


class HistoricalEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.checksum = load_config('experiments/ensemble.json')
        cls.semantic_config, _ = load_semantic_config(
            check_reference(cls.config['references']['semantic_config'], 'semantic_config'))
        cls.context = load_protocol(cls.semantic_config)
        cls.store, cls.index, cls.models, _, _ = load_embedding_store(
            cls.config, cls.checksum, cls.context, verify_models=False)

    def test_synthetic_parity_all_variants(self):
        result = synthetic_parity(self.config)
        self.assertTrue(result['passed'])
        self.assertEqual(set(result['variants']), {'full', 'no-authors', 'no-lexical'})
        for variant in result['variants'].values():
            self.assertTrue(variant['passed'])
            self.assertLessEqual(variant['max_abs_difference'],
                                 max(self.config['tolerances']['source_outputs']['atol'],
                                     self.config['tolerances']['features']['atol']))
        self.assertTrue(result['observed_max_abs']['decisions_exact'])

    def test_real_development_subset_parity_and_guarded_labels(self):
        result = real_development_parity(self.config, self.context, self.store)
        self.assertTrue(result['passed'])
        self.assertFalse(result['subset']['validation_labels_read'])
        self.assertFalse(result['subset']['protected_final_labels_read'])
        self.assertFalse(result['subset']['historical_outputs_read'])
        self.assertEqual(result['subset']['label_source'],
                         'current guarded development training subset')
        self.assertEqual(result['subset']['training_rows'], 64)
        self.assertEqual(result['subset']['prediction_rows'], 16)

    def test_full_equivalence_document(self):
        document = verify_equivalence(self.config, self.context, self.store)
        self.assertTrue(document['passed'])
        self.assertTrue(document['mandatory_same_environment_passed'])
        self.assertFalse(document['historical_outputs_read'])
        self.assertEqual(document['cross_version']['status'], 'not-attempted')
        self.assertIsNone(document['cross_version']['passed'])
        self.assertTrue(document['cross_version']['limitation'])

    def test_cross_version_receipt_is_not_marked_passed_when_absent(self):
        with patch.dict(os.environ, {'HISTORICAL_ENSEMBLE_CROSS_VERSION_RECEIPT': '/nonexistent'}):
            result = cross_version_status()
        self.assertNotEqual(result['status'], 'executed')
        self.assertIsNone(result['passed'])

    def test_accepted_embedding_titles_and_arrays_unchanged(self):
        outer = next(part for part in self.context.manifest['partitions']
                     if part['id'] == 'development-matched-0')
        train_ids = tuple(outer['train_ids'][:24])
        predict_ids = tuple(outer['validation_ids'][:8])
        train_papers = development_records(self.context, train_ids)
        predict_papers = development_records(self.context, predict_ids)
        before = {name: self.store.lookup(name, train_papers).copy()
                  for name in ('mpnet', 'bge')}
        before_titles = self.store.pool.fingerprints
        features = HistoricalFeatures(
            tuple(view(p) for p in train_papers),
            tuple(view(p) for p in predict_papers), self.store,
            training_papers=train_papers, prediction_papers=predict_papers)
        after = {name: self.store.lookup(name, train_papers) for name in ('mpnet', 'bge')}
        for name in before:
            self.assertTrue(np.array_equal(before[name], after[name]))
            self.assertEqual(after[name].dtype, np.float32)
        self.assertEqual(self.store.pool.fingerprints, before_titles)
        self.assertEqual([p.title for p in train_papers],
                         [self.store.pool.titles[self.store.pool.ids.index(p.id)][1]
                          for p in train_papers])
        self.assertIsNotNone(features.title_train)


if __name__ == '__main__':
    unittest.main()
