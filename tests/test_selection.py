import math
import unittest

from reading_priority.metric import evaluate
from reading_priority.selection import (PolicyError, apply_policy,
                                        encode_priorities, policy_configs)


class SelectionTests(unittest.TestCase):
    def test_top_k_boundaries_and_odd_size(self):
        ids = ['a', 'b', 'c']
        utilities = {'p_positive': {'a': 0.9, 'b': 0.8, 'c': 0.1}}
        for fraction, expected in (('0', 0), (0.50, 2), (1, 3)):
            with self.subTest(fraction=fraction):
                result = apply_policy(ids, utilities, 'binary-logistic',
                                      'top-probability', fraction=fraction)
                self.assertEqual(len(result.selected_ids), expected)
                self.assertEqual(result.selection_fraction, expected / 3)
                self.assertEqual(len([v for v in result.priority.values() if v > 0]),
                                 expected)

    def test_decimal_safe_grid_and_lexical_tie(self):
        ids = [str(index) for index in range(20)]
        utilities = {'expected_gain': {identity: 0.5 for identity in ids}}
        result = apply_policy(ids, utilities, 'gain-ridge', 'top-gain',
                              fraction='0.55')
        self.assertEqual(len(result.selected_ids), 11)
        self.assertEqual(result.selection_fraction, 11 / 20)
        # String ordering: 1000 precedes 999 at a top-k boundary.
        tied = {'expected_gain': {'999': 1.0, '1000': 1.0, '3': 0.0}}
        result = apply_policy(list(tied['expected_gain']), tied, 'gain-ridge',
                              'top-gain', fraction='0.50')
        self.assertEqual(len(result.selected_ids), 2)
        self.assertIn('1000', result.selected_ids)
        self.assertNotIn('3', result.selected_ids)

    def test_all_and_empty(self):
        result = apply_policy([], {}, 'binary-logistic', 'all')
        self.assertEqual(result.selected_ids, ())
        self.assertEqual(result.priority, {})
        self.assertEqual(result.selection_fraction, 0.0)
        utilities = {'p_positive': {'a': 0.2, 'b': 0.8}}
        result = apply_policy(['a', 'b'], utilities, 'binary-logistic', 'all')
        self.assertEqual(set(result.selected_ids), {'a', 'b'})
        self.assertEqual(sorted(result.priority.values()), [1, 2])

    def test_blend_endpoints_and_threshold_inclusive(self):
        ids = ['a', 'b', 'c']
        utilities = {'p_positive': {'a': 0.9, 'b': 0.5, 'c': 0.2},
                     'expected_gain': {'a': 0.1, 'b': 0.9, 'c': 0.4}}
        probability = apply_policy(ids, utilities, 'multiclass-logistic',
                                   'top-blend', fraction='0.50', alpha=0)
        gain = apply_policy(ids, utilities, 'multiclass-logistic',
                            'top-blend', fraction='0.50', alpha=1)
        plain_probability = apply_policy(ids, utilities, 'multiclass-logistic',
                                         'top-probability', fraction='0.50')
        plain_gain = apply_policy(ids, utilities, 'multiclass-logistic',
                                  'top-gain', fraction='0.50')
        self.assertEqual(set(probability.selected_ids), set(plain_probability.selected_ids))
        self.assertEqual(set(gain.selected_ids), set(plain_gain.selected_ids))
        threshold = apply_policy(ids, utilities, 'binary-logistic',
                                 'probability-threshold', threshold='0.5')
        self.assertEqual(set(threshold.selected_ids), {'a', 'b'})
        none = apply_policy(ids, {'p_positive': {'a': 0.1, 'b': 0.2, 'c': 0.3}},
                            'binary-logistic', 'probability-threshold', threshold=0.9)
        self.assertEqual(none.selected_ids, ())
        self.assertEqual(set(none.priority.values()), {0})

    def test_negative_and_tied_ridge_gains(self):
        ids = ['b', 'a', '1000', '999']
        utilities = {'expected_gain': {'b': -1.0, 'a': -1.0, '1000': -2.0, '999': -2.0}}
        result = apply_policy(ids, utilities, 'gain-ridge', 'top-gain', fraction=1)
        self.assertEqual(result.selected_ids, ('a', 'b', '1000', '999'))
        self.assertTrue(all(value >= 0 for value in result.priority.values()))
        self.assertEqual(sorted(result.priority.values()), [1, 2, 3, 4])
        # Canonical evaluation accepts the encoded priority and preserves lexical ties.
        truth = [(identity, 1) for identity in ids]
        metrics = evaluate(truth, list(result.priority.items()))
        self.assertEqual(metrics.n_selected, 4)

    def test_compatibility_and_input_validation(self):
        ids = ['a', 'b']
        utilities = {'expected_gain': {'a': 0.1, 'b': 0.2}}
        with self.assertRaisesRegex(PolicyError, 'not compatible'):
            apply_policy(ids, utilities, 'gain-ridge', 'top-probability', fraction=0.5)
        with self.assertRaisesRegex(PolicyError, 'requires p_positive'):
            apply_policy(ids, utilities, 'multiclass-logistic', 'top-blend',
                         fraction=0.5, alpha=0.5)
        with self.assertRaises(PolicyError):
            apply_policy(['a', 'a'], {'expected_gain': {'a': 0.1}}, 'gain-ridge',
                         'top-gain', fraction=0.5)
        with self.assertRaises(PolicyError):
            apply_policy(ids, {'expected_gain': {'a': 0.1}}, 'gain-ridge',
                         'top-gain', fraction=0.5)
        for value in [float('nan'), float('inf'), True]:
            with self.subTest(value=value), self.assertRaises(PolicyError):
                apply_policy(ids, {'expected_gain': {'a': value, 'b': 0.2}},
                             'gain-ridge', 'top-gain', fraction=0.5)
        for value in [-0.1, 0.5, 1.1]:
            probabilities = {'p_positive': {'a': value, 'b': 0.2}}
            if 0 <= value <= 1:
                continue
            with self.subTest(probability=value), self.assertRaises(PolicyError):
                apply_policy(ids, probabilities, 'binary-logistic',
                             'top-probability', fraction=0.5)
        for field, value in [('fraction', -0.1), ('fraction', 1.1), ('fraction', True)]:
            with self.subTest(field=field, value=value), self.assertRaises(PolicyError):
                apply_policy(ids, {'p_positive': {'a': 0.1, 'b': 0.2}},
                             'binary-logistic', 'top-probability', **{field: value})
        for value in [True, -0.1, 1.1, float('nan')]:
            with self.subTest(threshold=value), self.assertRaises(PolicyError):
                apply_policy(ids, {'p_positive': {'a': 0.1, 'b': 0.2}},
                             'binary-logistic', 'probability-threshold',
                             threshold=value)
        for value in [True, -0.1, 1.1, float('nan')]:
            with self.subTest(alpha=value), self.assertRaises(PolicyError):
                apply_policy(ids, {'p_positive': {'a': 0.1, 'b': 0.2},
                                   'expected_gain': {'a': 0.1, 'b': 0.2}},
                             'multiclass-logistic', 'top-blend', fraction=0.5,
                             alpha=value)

    def test_policy_grid_counts(self):
        grids = {'keep_fractions': [f'{value/100:.2f}' for value in range(50, 101, 5)],
                 'blend_alphas': [0, 0.25, 0.5, 0.75, 1],
                 'thresholds': [f'{value/100:.2f}' for value in range(0, 101, 5)]}
        self.assertEqual(len(policy_configs('multiclass-logistic', grids)), 99)
        self.assertEqual(len(policy_configs('binary-logistic', grids)), 33)
        self.assertEqual(len(policy_configs('gain-ridge', grids)), 12)

    def test_policies_do_not_fit(self):
        from unittest.mock import patch
        ids = ['a', 'b', 'c']
        utilities = {'p_positive': {'a': 0.9, 'b': 0.5, 'c': 0.2},
                     'expected_gain': {'a': 0.5, 'b': 0.1, 'c': 0.9}}
        with patch('reading_priority.models.fit_predict',
                   side_effect=AssertionError('must not fit')):
            for family in ('all', 'top-gain', 'top-probability', 'top-blend'):
                apply_policy(ids, utilities, 'multiclass-logistic', family,
                             fraction='0.50', alpha=0.5)
            apply_policy(ids, utilities, 'multiclass-logistic',
                         'probability-threshold', threshold=0.2)


if __name__ == '__main__':
    unittest.main()
