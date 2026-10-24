import math
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from reading_priority.models import ModelError
from reading_priority.semantic import protocol_defaults
from reading_priority.semantic_models import (bundle_predictions, fit_gain,
                                             fit_inclusion, gain_parameters, rbf_kernel)


class KernelTests(unittest.TestCase):
    def test_sparse_dense_orientation_symmetry_and_independent_calculation(self):
        train = np.array([[1., 0, 0], [0, 1, 0], [0.6, 0.8, 0]])
        validation = np.array([[0., 0., 1.], [1, 0, 0]])
        for left in (validation, sparse.csr_matrix(validation)):
            for right in (train, sparse.csr_matrix(train)):
                actual = rbf_kernel(left, right, 0.5)
                expected = np.array([[math.exp(-0.5 * sum((a-b)**2 for a, b in zip(x, y)))
                                      for y in train] for x in validation])
                self.assertEqual(actual.shape, (2, 3))
                np.testing.assert_allclose(actual, expected, atol=1e-15)
        gram = rbf_kernel(sparse.csr_matrix(train), sparse.csr_matrix(train), 2)
        np.testing.assert_array_equal(gram, gram.T)
        np.testing.assert_allclose(np.diag(gram), 1, atol=1e-15)

    def test_large_sparse_vocabulary_is_never_densified(self):
        matrix = sparse.csr_matrix(([1., 1.], ([0, 1], [1000, 99999])), shape=(2, 100000))
        original = sparse.csr_matrix.toarray
        def checked(instance, *args, **kwargs):
            self.assertLessEqual(instance.shape[1], 2)
            return original(instance, *args, **kwargs)
        with patch.object(sparse.csr_matrix, 'toarray', checked):
            gram = rbf_kernel(matrix, matrix, 2)
        self.assertEqual(gram.shape, (2, 2))

    def test_nonfinite_dimensions_automatic_gamma_and_unbounded_gram_fail(self):
        matrix = np.eye(2)
        for gamma in ('scale', float('nan'), 0, -1, True):
            with self.assertRaises(ModelError):
                rbf_kernel(matrix, matrix, gamma)
        for bad in (np.array([[float('inf'), 0]]), np.empty((0, 2)),
                    np.empty((1, 0)), np.zeros((1899, 2))):
            with self.assertRaises(ModelError):
                rbf_kernel(bad, matrix, 0.5)
        with self.assertRaises(ModelError):
            rbf_kernel(np.ones((1, 3)), matrix, 0.5)


class GainModelTests(unittest.TestCase):
    def fit(self, head='ridge', X=None, Y=None, ids=('c', 'd'), labels=(1, 2, 4, 5)):
        config = protocol_defaults()
        train = np.array([[1., 0], [0.9, 0.1], [0.1, 0.9], [0, 1.]]) if X is None else X
        predict = np.array([[0.8, 0.2], [0.2, 0.8]]) if Y is None else Y
        return fit_gain(head, train, labels, predict, ('a', 'b', 'e', 'f'), ids,
                        representation='mpnet', parameters=gain_parameters(config, head)[0], config=config)

    def test_all_grids_targets_and_same_profile_predictions(self):
        config = protocol_defaults()
        self.assertEqual([len(gain_parameters(config, h)) for h in config['heads']], [3, 4, 4])
        for head in config['heads']:
            first, second = self.fit(head), self.fit(head)
            self.assertEqual(first.ids, ('c', 'd'))
            np.testing.assert_allclose(first.expected_gain, second.expected_gain, atol=1e-12, rtol=1e-12)
            self.assertEqual(first.info['target'], '(Label-1)/4')
            self.assertLess(first.expected_gain[0], first.expected_gain[1])
            self.assertEqual(first.info['parameters'], gain_parameters(config, head)[0])
        with patch('reading_priority.semantic_models._fit_ridge') as fit:
            fit.return_value.predict.return_value = np.array([-0.2, 1.3])
            predicted = self.fit()
            np.testing.assert_array_equal(fit.call_args.args[1], [0, 0.25, 0.75, 1])
            self.assertEqual(predicted.expected_gain, (-0.2, 1.3))

    def test_invalid_ids_matrices_and_nonfinite_prediction_fail(self):
        for ids in (('c', 'c'), ('c',), ('a', 'd'), ('', 'd')):
            with self.subTest(ids=ids), self.assertRaises(ModelError):
                self.fit(ids=ids)
        with self.assertRaises(ModelError):
            self.fit(Y=np.ones((2, 3)))
        with self.assertRaises(ModelError):
            self.fit(labels=(1, 2, 3, 6))
        with patch('reading_priority.semantic_models._fit_ridge') as fit:
            fit.return_value.predict.return_value = np.array([float('nan'), 0.1])
            with self.assertRaises(ModelError):
                self.fit()

    def test_svr_nonconvergence_is_explicit(self):
        with patch('reading_priority.semantic_models.SVR') as estimator:
            estimator.return_value.fit_status_ = 1
            with self.assertRaisesRegex(ModelError, 'convergence failure'):
                self.fit('svr')
            kwargs = estimator.call_args.kwargs
            self.assertEqual(kwargs['kernel'], 'precomputed')
            self.assertEqual(kwargs['max_iter'], 100000)
            self.assertEqual(kwargs['epsilon'], 0.1)
            self.assertEqual(kwargs['cache_size'], 256)


class InclusionBundleTests(unittest.TestCase):
    def fixture(self):
        config = protocol_defaults()
        X = np.array([[1., 0], [0.9, 0.1], [0.1, 0.9], [0, 1.]])
        Y = np.array([[0.8, 0.2], [0.2, 0.8]])
        args = (X, (1, 2, 4, 5), Y, ('a', 'b', 'e', 'f'), ('c', 'd'))
        return config, args

    def test_genuine_binary_targets_and_single_fit_reused_for_all_gain_heads(self):
        from reading_priority.models import _fit_logistic
        config, args = self.fixture()
        with patch('reading_priority.models._fit_logistic', wraps=_fit_logistic) as fit:
            inclusion = fit_inclusion(*args, representation='mpnet', config=config)
            np.testing.assert_array_equal(fit.call_args.args[1], [0, 1, 1, 1])
            self.assertEqual(fit.call_count, 1)
            for head in config['heads']:
                gain = fit_gain(head, *args, representation='mpnet',
                                parameters=gain_parameters(config, head)[0], config=config)
                bundle = bundle_predictions(gain, inclusion)
                self.assertEqual(bundle.p_positive, inclusion.p_positive)
                self.assertEqual(bundle.expected_gain, gain.expected_gain)
                self.assertEqual(bundle.info['model_id'], f'semantic-{head}')
                self.assertTrue(all(0 <= p <= 1 for p in bundle.p_positive))
            self.assertEqual(fit.call_count, 1)

    def test_one_class_boundary_mismatch_missing_or_invalid_probabilities_fail(self):
        config, args = self.fixture()
        gain = fit_gain('ridge', *args, representation='mpnet', parameters={'alpha': 1}, config=config)
        inclusion = fit_inclusion(*args, representation='mpnet', config=config)
        for key, value in (('representation', 'bge'), ('training_fingerprint', 'changed'),
                           ('training_ids', ['changed']), ('head', 'unknown')):
            bad = replace(inclusion, info={**inclusion.info, key: value})
            with self.subTest(key=key), self.assertRaises(ModelError):
                bundle_predictions(gain, bad)
        for bad in (replace(inclusion, ids=('d', 'c')), replace(inclusion, p_positive=None),
                    replace(inclusion, p_positive=(float('nan'), 0.5)),
                    replace(inclusion, p_positive=(1.1, 0.5))):
            with self.assertRaises(ModelError):
                bundle_predictions(gain, bad)
        one_class = (args[0], (2, 3, 4, 5), *args[2:])
        with self.assertRaisesRegex(ModelError, 'one target class'):
            fit_inclusion(*one_class, representation='mpnet', config=config)

    def test_all_fifteen_family_combinations_on_fold_local_features(self):
        from tests.test_semantic_features import feature_fixture
        from reading_priority.semantic_features import SemanticFeatures
        papers, store = feature_fixture()
        features = SemanticFeatures(papers[:4], store)
        train, predict = features.transform(papers[:4]), features.transform(papers[4:])
        config = protocol_defaults()
        completed = []
        for representation in config['representations']:
            args = (train[representation], (1, 2, 4, 5), predict[representation],
                    tuple(p.id for p in papers[:4]), tuple(p.id for p in papers[4:]))
            inclusion = fit_inclusion(*args, representation=representation, config=config)
            for head in config['heads']:
                gain = fit_gain(head, *args, representation=representation,
                                parameters=gain_parameters(config, head)[0], config=config)
                bundle = bundle_predictions(gain, inclusion)
                self.assertEqual(bundle.info['representation'], representation)
                completed.append((representation, head))
        self.assertEqual(len(set(completed)), 15)


if __name__ == '__main__':
    unittest.main()
