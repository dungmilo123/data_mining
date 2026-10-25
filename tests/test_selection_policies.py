"""Hand-derived selection and scorer integration fixtures, independent of fitting."""
from dataclasses import replace
import itertools
import math
import unittest
from unittest.mock import patch

from reading_priority.models import Prediction
from reading_priority.semantic_models import bundle_predictions
from reading_priority.selection_optimization.config import FRACTIONS, SelectionError
from reading_priority.selection_optimization.policies import (
    apply, controlled_sweep, diagnostics, policy, scores)


def fixture(ids=('999', '1000', 'a', 'z'), gains=(1.4, 1.1, .2, -.5), p=(.1, .9, .8, .7)):
    common = {'representation': 'bge', 'training_ids': ['train'], 'training_fingerprint': 'test'}
    return bundle_predictions(
        Prediction(tuple(ids), expected_gain=tuple(gains), info={**common, 'head': 'kernel-ridge'}),
        Prediction(tuple(ids), p_positive=tuple(p), info={**common, 'head': 'inclusion',
                   'estimator': 'LogisticRegression', 'target': '1[Label>1]'}))


class PurePolicyTests(unittest.TestCase):
    def test_fixed_counts_independent_ceiling_fixture(self):
        bundle = fixture(tuple(str(i) for i in range(50)), tuple(range(50)), (.5,) * 50)
        for fraction, count in zip(FRACTIONS, (29, 30, 31, 32, 33, 34, 35, 36, 37)):
            with self.subTest(fraction=fraction):
                self.assertEqual(apply(bundle, f'fixed:raw-gain:{fraction}')['n_selected'], count)
        two = fixture(('999', '1000'), (.5, .5), (.5, .5))
        self.assertEqual(apply(two, 'fixed:raw-gain:0.58')['selected_ids'], ['1000', '999'])

    def test_clipped_blends_raw_order_and_all_weights(self):
        bundle = fixture()
        for a in ('0.25', '0.50', '0.75'):
            definition = policy(f'fixed:blend-{a}:0.58')
            values = scores(bundle, definition)
            w = float(a)
            self.assertEqual(values['999'], w + (1 - w) * .1)
            self.assertEqual(values['z'], (1 - w) * .7)
        result = apply(bundle, 'fixed:blend-0.75:0.58')
        self.assertEqual(set(result['selected_ids']), {'999', '1000', 'a'})
        self.assertEqual(result['selected_ids'], ['999', '1000', 'a'])
        self.assertEqual(result['priority'], {'999': 3, '1000': 2, 'a': 1, 'z': 0})

    def test_every_input_permutation_preserves_decisions(self):
        original = fixture()
        expected = apply(original, 'adaptive:blend-0.75:1.10')
        for permutation in itertools.permutations(range(4)):
            bundle = fixture(tuple(original.ids[j] for j in permutation),
                             tuple(original.expected_gain[j] for j in permutation),
                             tuple(original.p_positive[j] for j in permutation))
            self.assertEqual(apply(bundle, 'adaptive:blend-0.75:1.10'), expected)

    def test_adaptive_empty_zero_full_boundary_and_ties(self):
        cases = [((), (), (), 0), (('x',), (.2,), (0.,), 0),
                 (('x', 'y'), (.2, .2), (1., 1.), 2),
                 (('x', 'y'), (.2, .2), (.5, .5), 1)]
        for ids, gains, p, count in cases:
            bundle = fixture(ids, gains, p)
            self.assertEqual(apply(bundle, 'adaptive:blend-0.75:1.00')['n_selected'], count)
        self.assertEqual(apply(fixture(('999', '1000'), (.2, .2), (.5, .5)),
                               'adaptive:blend-0.75:1.00')['selected_ids'], ['1000'])
        for multiplier, expected in [('0.90', 9), ('1.00', 10), ('1.10', 11)]:
            bundle = fixture(tuple(str(i) for i in range(20)), (.5,) * 20, (.5,) * 20)
            self.assertEqual(apply(bundle, f'adaptive:blend-0.75:{multiplier}')['n_selected'], expected)

    def test_invalid_inputs_and_parameters(self):
        for p in ((math.nan, .5), (math.inf, .5), (-.1, .5), (1.1, .5)):
            with self.assertRaises(ValueError):
                apply(fixture(('x', 'y'), (.2, .4), p), 'fixed:inclusion:0.70')
        for identity in ('fixed:raw-gain:0.65', 'adaptive:blend-0.75:1.20',
                         'probability-threshold:0.50', None):
            with self.assertRaises(SelectionError):
                apply(fixture(), identity)
        with self.assertRaises(ValueError):
            fixture(('x', 'x'), (.2, .4), (.5, .5))
        bundle = fixture()
        with self.assertRaises(ValueError):
            apply(replace(bundle, p_positive=None), 'adaptive:blend-0.75:1.00')
        gain = Prediction(bundle.ids, expected_gain=bundle.expected_gain, info=bundle.info['gain'])
        regression = Prediction(bundle.ids, p_positive=bundle.p_positive,
                                info={**bundle.info['inclusion'], 'target': '(Label-1)/4',
                                      'estimator': 'KernelRidge'})
        with self.assertRaisesRegex(SelectionError, 'regression is not probability'):
            apply(bundle_predictions(gain, regression), 'adaptive:blend-0.75:1.00')

    def test_sweep_uses_zero_fits_and_preserves_utilities(self):
        bundle = fixture()
        before = bundle.payload()
        with patch('reading_priority.semantic_models.fit_gain', side_effect=AssertionError('fit')), \
             patch('reading_priority.semantic_models.fit_inclusion', side_effect=AssertionError('fit')), \
             patch('reading_priority.embeddings.load_encoder', side_effect=AssertionError('encode')):
            rows = controlled_sweep(bundle, dict(zip(bundle.ids, (5, 1, 3, 2))))
        self.assertEqual(len(rows), 48)
        self.assertEqual(bundle.payload(), before)
        self.assertEqual(rows['fixed:blend-0.75:0.58']['equal_count_score_delta'],
                         {'q': 0.0, 'r': 0.0, 'score': 0.0})

    def test_scorer_restarts_ranks_and_preserves_full_recall_denominator(self):
        bundle = fixture(('x', 'y', 'z'), (.5, .4, .1), (.5, .5, 0))
        truth = {'x': 5, 'y': 1, 'z': 2}
        report = diagnostics(bundle, truth)
        self.assertFalse(report['eligible'])
        one = report['oracle']['prefixes'][1]['metrics']
        self.assertEqual(one['q'], 1.0)
        self.assertEqual(one['r'], .5)
        self.assertAlmostEqual(one['score'], 2 / 3)
        self.assertEqual(report['all_selected']['r'], 1.0)
        for identity in ('all-selected', 'conditional-best-prefix-oracle', 'oracle'):
            with self.assertRaises(SelectionError):
                apply(bundle, identity)


if __name__ == '__main__':
    unittest.main()
