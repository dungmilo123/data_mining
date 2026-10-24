import unittest

import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import rbf_kernel

from reading_priority.historical_ensemble.config import load_config
from reading_priority.historical_ensemble.models import (ModelError,
                                                         fit_bge_mixed_krr,
                                                         fit_lexical_ridge,
                                                         fit_mpnet_inclusion_krr,
                                                         fit_mpnet_svr, mixed_kernels,
                                                         rbf, sparse_gram)
from reading_priority.historical_ensemble.pipeline import fit_all
from reading_priority.historical_ensemble.verification import synthetic_setup
from tests.fixtures.historical_ensemble import reference


class HistoricalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/ensemble.json')
        cls.setup = synthetic_setup()
        cls.fit = fit_all(cls.setup['train_views'], cls.setup['test_views'],
                          cls.setup['labels'], cls.setup['store'], cls.config)
        cls.features = cls.fit['features']
        cls.labels = [cls.setup['labels'][i] for i in cls.setup['train_ids']]
        cls.ref_mpnet = reference.pipeline(
            cls.setup['train_frame'], cls.setup['test_frame'],
            cls.setup['mpnet_train'], cls.setup['mpnet_test'], 'full')
        cls.ref_bge = reference.pipeline(
            cls.setup['train_frame'], cls.setup['test_frame'],
            cls.setup['bge_train'], cls.setup['bge_test'], 'full')

    def test_rbf_tiny_hand_calculation_and_symmetry(self):
        left = np.asarray([[1.0, 0.0], [0.0, 1.0]])
        expected = np.exp(-2.0 * np.asarray([[0.0, 2.0], [2.0, 0.0]]))
        self.assertTrue(np.allclose(rbf(left, left), expected))
        self.assertTrue(np.allclose(rbf(left, left), rbf(left, left).T))
        self.assertTrue(np.allclose(rbf(left, left), rbf_kernel(left, gamma=2)))
        with self.assertRaises(ModelError):
            rbf(left, left, gamma=0)
        with self.assertRaises(ModelError):
            rbf(np.zeros((1899, 2)), np.zeros((2, 2)))

    def test_mixed_kernel_coefficients_and_orientation(self):
        features = self.features
        blocks = features.kernel_blocks('full')
        train, test = features.semantic('bge', 'full')
        fit, pred, title_gram, author_gram = mixed_kernels(train, test, blocks)
        expected_fit = (rbf(train, train) + 0.15 * (features.title_train
                                                   @ features.title_train.T).toarray()
                        + 0.10 * (features.author_train
                                  @ features.author_train.T).toarray())
        expected_pred = (rbf(test, train) + 0.15 * (features.title_predict
                                                    @ features.title_train.T).toarray()
                         + 0.10 * (features.author_predict
                                   @ features.author_train.T).toarray())
        self.assertTrue(np.allclose(fit, expected_fit))
        self.assertTrue(np.allclose(pred, expected_pred))
        self.assertEqual(fit.shape, (len(self.setup['train_ids']),
                                     len(self.setup['train_ids'])))
        self.assertEqual(pred.shape, (len(self.setup['test_ids']),
                                      len(self.setup['train_ids'])))
        self.assertTrue(np.allclose(title_gram, title_gram.T))
        self.assertTrue(np.allclose(author_gram, author_gram.T))
        self.assertEqual(title_gram.shape, fit.shape)

    def test_sparse_gram_does_not_densify_vocabulary(self):
        left = sparse.csr_matrix(np.eye(4))
        right = sparse.csr_matrix(np.eye(4))
        gram = sparse_gram(left, right, 'fixture')
        self.assertEqual(gram.shape, (4, 4))
        self.assertTrue(np.array_equal(gram, np.eye(4)))

    def test_lexical_two_target_matches_four_target_reference(self):
        lexical = self.fit['heads']['full']['lexical']
        self.assertTrue(np.allclose(lexical.rating, self.ref_mpnet['lexical'][:, 0],
                                    atol=1e-8, rtol=1e-8))
        self.assertTrue(np.allclose(lexical.inclusion, self.ref_mpnet['lexical'][:, 1],
                                    atol=1e-8, rtol=1e-8))
        self.assertEqual(lexical.info['targets'], ['Label', '1[Label>1]'])
        self.assertEqual(lexical.info['postprocessing'],
                         'none (raw rating and regression inclusion score)')

    def test_svr_rating_only_and_source_settings(self):
        svr = self.fit['shared_heads']['svr']
        self.assertIsNone(svr.inclusion)
        self.assertEqual(svr.info['parameters'],
                         {'C': 4.0, 'gamma': 2.0, 'epsilon': 0.3})
        self.assertTrue(np.allclose(svr.rating, self.ref_mpnet['svr_rank'],
                                    atol=1e-8, rtol=1e-8))
        self.assertTrue(np.isfinite(np.asarray(svr.rating)).all())

    def test_inclusion_krr_unbounded_no_intercept(self):
        inclusion = self.fit['shared_heads']['inclusion']
        self.assertIsNone(inclusion.rating)
        self.assertFalse(inclusion.info['fit_intercept'])
        self.assertFalse(inclusion.info['centering'])
        self.assertTrue(np.allclose(inclusion.inclusion,
                                    self.ref_mpnet['inclusion'][:, 1],
                                    atol=1e-8, rtol=1e-8))
        values = np.asarray(inclusion.inclusion)
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(inclusion.info['postprocessing'],
                         'none (unbounded regression inclusion score)')

    def test_bge_mixed_krr_outputs_and_unbounded_semantics(self):
        bge = self.fit['heads']['full']['bge']
        self.assertTrue(np.allclose(bge.rating, self.ref_bge['bge'][:, 0],
                                    atol=1e-8, rtol=1e-8))
        self.assertTrue(np.allclose(bge.inclusion, self.ref_bge['bge'][:, 1],
                                    atol=1e-8, rtol=1e-8))
        self.assertFalse(bge.info['fit_intercept'])
        self.assertFalse(bge.info['centering'])
        self.assertEqual(bge.info['targets'], ['Label', '1[Label>1]'])
        self.assertTrue(np.isfinite(np.asarray(bge.rating)).all())
        self.assertTrue(np.isfinite(np.asarray(bge.inclusion)).all())

    def test_raw_extrapolation_and_original_label_targets(self):
        train = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        labels = [1, 5, 1, 5]
        predict = np.asarray([[4.0, 4.0], [-4.0, -4.0]])
        output = fit_mpnet_svr(train, labels, predict, ['a', 'b', 'c', 'd'],
                               ['x', 'y'], self.config['heads']['mpnet_svr']['settings'],
                               C=4, gamma=2, epsilon=0.3)
        self.assertTrue(np.isfinite(np.asarray(output.rating)).all())
        self.assertEqual(output.info['targets'], ['Label'])
        self.assertNotEqual(output.info['targets'], ['(Label-1)/4'])

    def test_failures_are_explicit(self):
        with self.assertRaises(ModelError):
            rbf(np.zeros((2, 2)), np.zeros((2, 3)))
        with self.assertRaises(ModelError):
            rbf(np.asarray([[np.nan, 0.0]]), np.asarray([[1.0, 0.0]]))
        with self.assertRaises(ModelError):
            fit_mpnet_svr(np.asarray([[0.0]]), [1, 2], np.asarray([[1.0]]),
                          ['a', 'a'], ['b'], self.config['heads']['mpnet_svr']['settings'])
        with self.assertRaises(ModelError):
            fit_lexical_ridge(sparse.csr_matrix(np.zeros((2, 1))), [1, 2],
                              sparse.csr_matrix(np.zeros((1, 1))), ['a', 'b'],
                              ['a'], self.config['heads']['lexical_ridge']['settings'])
        with self.assertRaises(ModelError):
            fit_bge_mixed_krr(np.zeros((2, 2)), [1, 2], np.zeros((1, 2)),
                              {'title_train': None,
                               'title_predict': sparse.csr_matrix(np.zeros((1, 1))),
                               'author_train': None, 'author_predict': None,
                               'title_coefficient': 0.15, 'author_coefficient': 0.1},
                              ['a', 'b'], ['c'],
                              self.config['heads']['bge_mixed_krr']['settings'])


if __name__ == '__main__':
    unittest.main()
