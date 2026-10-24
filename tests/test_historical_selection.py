import unittest

import numpy as np

from reading_priority.historical_ensemble.config import load_config
from reading_priority.historical_ensemble.selection import (SelectionError,
                                                           historical_fixed)
from reading_priority.historical_ensemble.verification import selection_boundary_checks
from reading_priority.selection import PolicyError, apply_policy


class HistoricalSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/ensemble.json')

    def test_empty_singleton_and_half_up(self):
        empty = historical_fixed([], [], [], keep=0.65)
        self.assertEqual(empty.selected_ids, ())
        self.assertEqual(empty.priority, {})
        singleton = historical_fixed(['a'], [3.0], [0.2], keep=0.65)
        self.assertEqual(singleton.priority, {'a': 10.0})
        two = historical_fixed(['1', '2'], [2.0, 4.0], [0.1, 0.9], keep=0.65)
        self.assertEqual(two.selected_ids, ('2',))
        self.assertEqual(two.n_selected, 1)

    def test_counts_298_and_596(self):
        rng = np.random.default_rng(7)
        for n, expected in ((298, 194), (596, 387)):
            ids = [str(10000 + index) for index in range(n)]
            selection = historical_fixed(ids, rng.normal(size=n), rng.normal(size=n),
                                         keep=0.65)
            self.assertEqual(selection.n_selected, expected)
            self.assertEqual(len(selection.selected_ids), expected)

    def test_lexical_string_id_tie(self):
        selection = historical_fixed(['999', '1000'], [3.0, 3.0], [0.5, 0.5],
                                     keep=0.65)
        self.assertEqual(selection.selected_ids, ('1000',))
        self.assertEqual(selection.priority, {'999': 0.0, '1000': 10.0})

    def test_reading_order_uses_raw_rating_not_gate(self):
        selection = historical_fixed(['a', 'b', 'c'], [1.0, 5.0, 3.0],
                                     [0.9, -4.0, 0.0], keep=1.0)
        self.assertEqual(selection.selected_ids, ('b', 'c', 'a'))
        self.assertEqual(selection.priority, {'a': 1.0, 'b': 10.0, 'c': 5.5})

    def test_unbounded_inclusion_and_invalid_inputs(self):
        selection = historical_fixed(['a', 'b'], [3.0, 2.0], [-3.0, 5.0], keep=0.65)
        self.assertTrue(all(np.isfinite(list(selection.priority.values()))))
        cases = [
            lambda: historical_fixed(['a', 'a'], [1.0, 2.0], [0.1, 0.2]),
            lambda: historical_fixed(['a'], [float('nan')], [0.1]),
            lambda: historical_fixed(['a'], [1.0], [float('inf')]),
            lambda: historical_fixed(['a'], [True], [0.1]),
            lambda: historical_fixed(['a'], [1.0, 2.0], [0.1, 0.2]),
            lambda: historical_fixed(['a'], [1.0], [0.1], keep=True),
            lambda: historical_fixed(['a'], [1.0], [0.1], gain_weight=1.2),
        ]
        for case in cases:
            with self.assertRaises(SelectionError):
                case()

    def test_source_priority_boundaries(self):
        proof = selection_boundary_checks(self.config)
        self.assertTrue(proof['passed'])
        self.assertEqual(proof['cases']['counts'], {'298': 194, '596': 387})

    def test_existing_ceiling_and_probability_contracts_unchanged(self):
        ids = ['1', '2', '3']
        utilities = {'expected_gain': {'1': 0.9, '2': 0.8, '3': 0.7},
                     'p_positive': {'1': 0.9, '2': 0.8, '3': 0.7}}
        result = apply_policy(ids, utilities, 'multiclass-logistic', 'top-gain',
                              fraction='0.50')
        self.assertEqual(result.selected_ids, ('1', '2'))
        self.assertEqual(result.selection_fraction, 2 / 3)
        threshold = apply_policy(ids, utilities, 'multiclass-logistic',
                                 'probability-threshold', threshold=0.8)
        self.assertEqual(set(threshold.selected_ids), {'1', '2'})
        with self.assertRaises(PolicyError):
            apply_policy(ids, {'p_positive': {'1': 1.2, '2': 0.5, '3': 0.4}},
                         'multiclass-logistic', 'top-probability', fraction='0.5')
        historical = historical_fixed(['1', '2'], [2.0, 4.0], [0.1, 0.9], keep=0.65)
        self.assertEqual(historical.n_selected, 1)
        self.assertEqual(apply_policy(['1', '2'], {'expected_gain': {'1': 2.0, '2': 4.0}},
                                      'gain-ridge', 'top-gain', fraction='0.65').selected_ids,
                         ('2', '1'))


if __name__ == '__main__':
    unittest.main()
