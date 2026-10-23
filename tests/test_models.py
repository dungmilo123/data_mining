import unittest
import warnings
from unittest.mock import patch

import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning

from reading_priority.classical import load_config
from reading_priority.data import Paper
from reading_priority.features import FittedFeatures, resolve_feature_spec
from reading_priority.models import (ModelError, Prediction, fit_predict,
                                      prediction_from_payload)


class FakeLogistic:
    classes_ = np.array([0, 1])

    def __init__(self, **kwargs):
        self.n_iter_ = np.array([3])

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return np.column_stack([np.full(X.shape[0], 0.25),
                                np.full(X.shape[0], 0.75)])


class FakeFiniteLogistic(FakeLogistic):
    classes_ = np.array([0, 1])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/classical.json')
        cls.X = sparse.csr_matrix(np.asarray([[0.0], [1.0], [2.0], [3.0]]))

    def test_binary_probability_not_gain(self):
        prediction = fit_predict(
            'binary-logistic', self.X, [1, 2, 3, 5],
            sparse.csr_matrix(np.asarray([[0.5], [2.5]])), ['a', 'b'],
            hyperparameter=1.0, estimators=self.config['estimators'])
        self.assertIsNotNone(prediction.p_positive)
        self.assertIsNone(prediction.expected_gain)
        self.assertEqual(prediction.utilities().keys(), {'p_positive'})
        self.assertTrue(all(0 <= value <= 1 for value in prediction.p_positive))
        self.assertTrue(all(np.isfinite(value) for value in prediction.p_positive))

    def test_ridge_normalized_gain_and_raw_range(self):
        # A constant zero feature makes Ridge predict the training target mean.
        X = sparse.csr_matrix(np.zeros((4, 1)))
        prediction = fit_predict(
            'gain-ridge', X, [1, 1, 5, 5], sparse.csr_matrix(np.zeros((2, 1))),
            ['a', 'b'], hyperparameter=1.0, estimators=self.config['estimators'])
        self.assertIsNone(prediction.p_positive)
        np.testing.assert_allclose(prediction.expected_gain, [0.5, 0.5], atol=1e-8)
        # Extreme extrapolation is retained raw rather than clipped or called a probability.
        X = sparse.csr_matrix(np.asarray([[0.0], [1.0], [2.0]]))
        raw = fit_predict(
            'gain-ridge', X, [1, 5, 5], sparse.csr_matrix(np.asarray([[100.0]])),
            ['a'], hyperparameter=1.0, estimators=self.config['estimators'])
        self.assertGreater(raw.expected_gain[0], 1.0)
        self.assertIsNone(raw.p_positive)

    def test_multiclass_class_identity_alignment_and_hand_utilities(self):
        class Fake:
            classes_ = np.array([3, 1, 5, 2, 4])
            n_iter_ = np.array([4])

            def fit(self, X, y):
                return self

            def predict_proba(self, X):
                return np.asarray([[0.05, 0.10, 0.20, 0.25, 0.40],
                                   [0.20, 0.20, 0.20, 0.20, 0.20]])
        with patch('reading_priority.models._fit_logistic', return_value=Fake()):
            prediction = fit_predict(
                'multiclass-logistic', self.X, [1, 2, 3, 4],
                sparse.csr_matrix(np.asarray([[0.0], [1.0]])), ['a', 'b'],
                hyperparameter=1.0, estimators=self.config['estimators'])
        # Row one maps to P(1)=.10, P(2)=.25, P(3)=.05, P(4)=.40, P(5)=.20.
        self.assertAlmostEqual(prediction.p_positive[0], 0.90)
        self.assertAlmostEqual(prediction.expected_gain[0],
                               0.25 * 0.25 + 0.05 * 0.5 + 0.40 * 0.75 + 0.20 * 1.0)
        self.assertAlmostEqual(prediction.p_positive[1], 0.8)
        self.assertAlmostEqual(sum(prediction.class_probabilities[0]), 1.0)
        self.assertEqual(prediction.absent_classes, ())

    def test_missing_rating_has_zero_mass(self):
        class Fake:
            classes_ = np.array([1, 2, 3, 4])
            n_iter_ = np.array([2])

            def fit(self, X, y):
                return self

            def predict_proba(self, X):
                return np.asarray([[0.1, 0.2, 0.3, 0.4]])
        with patch('reading_priority.models._fit_logistic', return_value=Fake()):
            prediction = fit_predict(
                'multiclass-logistic', self.X, [1, 2, 3, 4],
                sparse.csr_matrix(np.asarray([[0.0]])), ['a'],
                hyperparameter=1.0, estimators=self.config['estimators'])
        self.assertEqual(prediction.absent_classes, (5,))
        self.assertEqual(prediction.class_probabilities[0][4], 0.0)
        self.assertAlmostEqual(prediction.p_positive[0], 0.9)
        self.assertAlmostEqual(prediction.expected_gain[0], 0.5)

    def test_insufficient_classes_and_invalid_utilities_fail(self):
        with self.assertRaisesRegex(ModelError, 'insufficient classes'):
            fit_predict('binary-logistic', self.X, [1, 1, 1, 1],
                        sparse.csr_matrix(np.asarray([[0.0]])), ['a'],
                        hyperparameter=1.0, estimators=self.config['estimators'])
        with self.assertRaisesRegex(ModelError, 'insufficient classes'):
            fit_predict('multiclass-logistic', self.X, [2, 2, 2, 2],
                        sparse.csr_matrix(np.asarray([[0.0]])), ['a'],
                        hyperparameter=1.0, estimators=self.config['estimators'])
        with self.assertRaisesRegex(ModelError, 'p_positive outside'):
            prediction_from_payload({'ids': ['a'], 'p_positive': [1.5],
                                     'expected_gain': None, 'class_probabilities': None,
                                     'absent_classes': [], 'info': {}})
        with self.assertRaisesRegex(ModelError, 'sum to one'):
            prediction_from_payload({'ids': ['a'], 'p_positive': [0.5],
                                     'expected_gain': [0.5],
                                     'class_probabilities': [[.1, .1, .1, .1, .1]],
                                     'absent_classes': [], 'info': {}})

    def test_convergence_failure_is_explicit(self):
        class WarningLogistic(FakeLogistic):
            def fit(self, X, y):
                warnings.warn('did not converge', ConvergenceWarning)
                return self
        with patch('reading_priority.models.LogisticRegression', WarningLogistic):
            with self.assertRaisesRegex(ModelError, 'convergence failure'):
                fit_predict('binary-logistic', self.X, [1, 2, 3, 4],
                            sparse.csr_matrix(np.asarray([[0.0]])), ['a'],
                            hyperparameter=1.0, estimators=self.config['estimators'])

        class RidgeNotConverged:
            n_iter_ = np.array([1000])

            def __init__(self, **kwargs):
                pass

            def fit(self, X, y):
                return self

            def predict(self, X):
                return np.zeros(X.shape[0])
        with patch('reading_priority.models.Ridge', RidgeNotConverged):
            with self.assertRaisesRegex(ModelError, 'ridge convergence failure'):
                fit_predict('gain-ridge', self.X, [1, 2, 3, 4],
                            sparse.csr_matrix(np.asarray([[0.0]])), ['a'],
                            hyperparameter=1.0, estimators=self.config['estimators'])

    def test_all_15_feature_model_combinations_fit(self):
        data = tuple(Paper(str(i), f'Learning paper {i} alpha beta', ['kr', 'cav'][i % 2],
                           2000 + i, '', '') for i in range(20))
        labels = [1 + (i % 5) for i in range(20)]
        for feature_id in ('word', 'char', 'word-char', 'metadata', 'char-metadata'):
            spec = resolve_feature_spec(feature_id, self.config['features'])
            pipeline = FittedFeatures(spec).fit(data[:14])
            X_train = pipeline.transform(data[:14])
            X_predict = pipeline.transform(data[14:])
            for model_id in ('binary-logistic', 'gain-ridge', 'multiclass-logistic'):
                hyperparameters = self.config['grids'][
                    self.config['models'][model_id]['grid']]
                with self.subTest(feature=feature_id, model=model_id):
                    prediction = fit_predict(
                        model_id, X_train, labels[:14], X_predict,
                        [paper.id for paper in data[14:]],
                        hyperparameter=hyperparameters[0],
                        estimators=self.config['estimators'])
                    self.assertEqual(len(prediction.ids), 6)
                    self.assertTrue(prediction.utilities())


if __name__ == '__main__':
    unittest.main()
