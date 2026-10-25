from types import SimpleNamespace
import unittest

import numpy as np

from reading_priority.inclusion_head.config import InclusionError, REGISTRY_BY_ID
from reading_priority.inclusion_head.diagnostics import roc_auc, average_precision
from reading_priority.inclusion_head.estimators import (build_estimator, calibration_folds,
                                                        candidate, fit_calibrated,
                                                        fit_platt, fit_scores,
                                                        platt_probability, tree_feasibility)


def synthetic(rows=60, features=5, seed=7):
    rng = np.random.default_rng(seed)
    y = np.asarray([index % 2 for index in range(rows)], dtype=np.int64)
    X = rng.normal(size=(rows, features))
    X[:, 0] += 2.0 * y
    ids = tuple(f'id{index:03d}' for index in range(rows))
    titles = {identity: f'title-{index // 2}' for index, identity in enumerate(ids)}
    return X, y, ids, titles


class CalibrationFoldTests(unittest.TestCase):
    def test_groups_stay_together_and_folds_are_deterministic(self):
        X, y, ids, titles = synthetic()
        labels = dict(zip(ids, y.tolist()))
        first = calibration_folds(ids, labels, titles)
        second = calibration_folds(ids, labels, titles)
        self.assertEqual(first, second)
        assignments = first['assignments']
        for index in range(0, len(ids), 2):
            self.assertEqual(assignments[ids[index]], assignments[ids[index + 1]])
        self.assertEqual(set(assignments), set(ids))
        self.assertTrue(all(fold['positive'] and fold['negative'] for fold in first['folds']))

    def test_class_sparse_fold_fails_explicitly(self):
        ids = tuple(f'id{index}' for index in range(30))
        titles = {identity: f't-{index // 3}' for index, identity in enumerate(ids)}
        with self.assertRaisesRegex(InclusionError, 'class-sparse'):
            calibration_folds(ids, {identity: 1 for identity in ids}, titles)

    def test_platt_is_monotone_and_preserves_rank_metrics(self):
        rng = np.random.default_rng(3)
        scores = rng.normal(size=200)
        labels = (scores + rng.normal(scale=0.5, size=200) > 0).astype(int)
        parameters = fit_platt(scores, labels)
        probabilities = platt_probability(scores, parameters)
        self.assertGreater(parameters['a'], 0)
        self.assertTrue(np.all((probabilities > 0) & (probabilities < 1)))
        self.assertAlmostEqual(roc_auc(labels, scores), roc_auc(labels, probabilities))
        self.assertAlmostEqual(average_precision(labels, scores),
                               average_precision(labels, probabilities))

    def test_class_weight_declaration_and_deterministic_calibrated_fit(self):
        row = REGISTRY_BY_ID['B:C1:r1']
        self.assertIsNone(build_estimator(row).class_weight)
        weighted = REGISTRY_BY_ID['B:C1:r5']
        self.assertEqual(build_estimator(weighted).class_weight, {0: 1, 1: 5})
        X, y, ids, titles = synthetic()
        labels = dict(zip(ids, y.tolist()))
        folds = calibration_folds(ids, labels, titles)
        first = fit_calibrated(row, X, y, X[:5], ids, folds)
        second = fit_calibrated(row, X, y, X[:5], ids, folds)
        self.assertEqual(first['raw_scores'], second['raw_scores'])
        self.assertEqual(first['p_positive'], second['p_positive'])
        self.assertEqual(first['fit_counts'], {'calibration_folds': 3, 'final_fits': 1,
                                               'platt_fits': 1, 'base_fits': 4})
        self.assertNotEqual(first['native_probability'], first['p_positive'])
        weighted_fit = fit_calibrated(weighted, X, y, X[:5], ids, folds)
        self.assertNotEqual(first['p_positive'], weighted_fit['p_positive'])

    def test_tree_feasibility_refusal_and_undeclared_candidate(self):
        X, y, ids, titles = synthetic(rows=10)
        with self.assertRaisesRegex(InclusionError, 'at least'):
            fit_scores(REGISTRY_BY_ID['E'], X, y, X[:2])
        with self.assertRaisesRegex(InclusionError, 'undeclared'):
            candidate('Z')
        self.assertFalse(tree_feasibility(10, REGISTRY_BY_ID['E'])['feasible'])


if __name__ == '__main__':
    unittest.main()
