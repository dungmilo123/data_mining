import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

from reading_priority.conditional_priority.models import component, fit_numeric, material_for
from reading_priority.conditional_priority.policy import ablations, apply
from reading_priority.validation_reliability.config import ReliabilityError
from reading_priority.validation_reliability.config import defaults
from reading_priority.validation_reliability.references import DevelopmentScope, ReferenceError
from reading_priority.data import Paper
from pathlib import Path


class ConditionalModelPolicyTests(unittest.TestCase):
    def test_fit_cap_stops_before_an_extra_predictive_fit(self):
        with patch('reading_priority.conditional_priority.models.material_for', return_value=({}, None, None, None)), \
                patch('reading_priority.conditional_priority.models.cache_read', return_value=None), \
                patch.object(Path, 'glob', return_value=iter(range(135))), \
                patch('reading_priority.conditional_priority.models.fit_numeric') as fit:
            with self.assertRaisesRegex(ReliabilityError, '135'):
                component(None, {'id': 'test-aware-0'}, 'c', {'alpha': 1, 'gamma': 2}, None, None,
                          Path('/unused'), fit_allowed=True)
            fit.assert_not_called()

    def test_cache_material_has_exact_boundary_and_ignores_reporting_truth(self):
        papers = tuple(Paper(str(i), f'Paper {i}', 'cav', 2020, '', '') for i in range(2196))
        papers = tuple(sorted(papers, key=lambda p: p.id))
        scope = DevelopmentScope(papers, frozenset({'reserved'}), frozenset({'reserved title'}))
        labels = {p.id: 1 + i % 5 for i, p in enumerate(papers)}
        def vectors(ids):
            scope.records(ids)
            return np.asarray([[1., .1 + int(i)/10000] for i in ids], dtype=np.float32)
        label_calls = []
        def truth(ids):
            scope.records(ids)
            label_calls.append(tuple(ids))
            return {i: labels[i] for i in ids}
        bundle = SimpleNamespace(scope=scope, labels_for=truth, vectors_for=vectors,
                                 development_store=SimpleNamespace(identity='exact-bge', payload_identity={'hash': 'exact'}))
        partition = {'id': 'test-aware-0', 'role': 'test-aware', 'train_ids': list(scope.ids[:1898]),
                     'validation_ids': list(scope.ids[1898:])}
        protocol = {'configuration': defaults(), 'identity': 'protocol', 'source': {'lock': 'locked'}}
        first = material_for(bundle, partition, 'c', {'alpha': 1, 'gamma': 2}, protocol, {'identity': 'freeze'})[0]
        self.assertTrue(all(labels[i] > 1 for i in first['fit_ids']))
        self.assertTrue(all(set(call).issubset(partition['train_ids']) for call in label_calls))
        for identity in partition['validation_ids']:
            labels[identity] = 5
        second = material_for(bundle, partition, 'c', {'alpha': 1, 'gamma': 2}, protocol, {'identity': 'freeze'})[0]
        self.assertEqual(first, second)
        with self.assertRaises(ReliabilityError):
            material_for(bundle, {**partition, 'role': 'inner'}, 'g', {'alpha': 1, 'gamma': 2}, protocol, {'identity': 'freeze'})
        before = len(label_calls)
        with self.assertRaises(ReferenceError):
            material_for(bundle, {**partition, 'validation_ids': ['reserved', *partition['validation_ids'][1:]]},
                         'c', {'alpha': 1, 'gamma': 2}, protocol, {'identity': 'freeze'})
        self.assertEqual(len(label_calls), before)

    def test_positive_only_training_membership_and_target(self):
        X = np.eye(4, dtype=float)
        with patch('reading_priority.conditional_priority.models.KernelRidge') as cls:
            cls.return_value.predict.return_value = np.asarray([.3, .4])
            values, ids = fit_numeric('c', X, [1, 2, 4, 1], X[:2], ['a', 'b', 'c', 'd'],
                                      parameters={'alpha': 1, 'gamma': 2})
            self.assertEqual(ids, ['b', 'c'])
            kernel, target = cls.return_value.fit.call_args.args
            self.assertEqual(kernel.shape, (2, 2))
            self.assertEqual(kernel.dtype, np.float64)
            np.testing.assert_array_equal(target, [.25, .75])
            cls.assert_called_once_with(alpha=1, kernel='precomputed')

    def test_insufficient_positives_undeclared_grid_and_weights_fail(self):
        for labels, parameters, weights in [([1, 1], {'alpha': 1, 'gamma': 2}, None),
                                            ([1, 2], {'alpha': 1, 'gamma': 2}, None),
                                            ([2, 3], {'alpha': 100, 'gamma': 2}, None),
                                            ([2, 3], {'alpha': 1, 'gamma': 2}, [1, 1])]:
            with self.assertRaises(ReliabilityError):
                fit_numeric('c', np.eye(2), labels, np.eye(2), ['a', 'b'],
                            parameters=parameters, weights=weights)

    def test_ablation_isolation_209_count_zero_exclusions_and_lexical_ties(self):
        rng = np.random.default_rng(33)
        ids = tuple(str(i) for i in range(298))
        result = ablations(ids, rng.normal(size=298), rng.random(298), rng.normal(size=298))
        self.assertEqual(set(result['A']['selected_ids']), set(result['B1']['selected_ids']))
        common = set(result['A']['selected_ids']) & set(result['B2']['selected_ids'])
        self.assertEqual([i for i in result['A']['selected_ids'] if i in common],
                         [i for i in result['B2']['selected_ids'] if i in common])
        for variant in result.values():
            self.assertEqual(variant['n_selected'], 209)
            self.assertEqual(sum(v == 0 for v in variant['priority'].values()), 89)
            self.assertEqual(sorted(v for v in variant['priority'].values() if v), list(range(1, 210)))
        tied = apply(['999', '1000', '20'], [1, 1, 1], [.5]*3)
        self.assertEqual(tied['selected_ids'], ['1000', '20', '999'])


if __name__ == '__main__':
    unittest.main()
