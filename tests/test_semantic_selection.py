from dataclasses import replace
from fractions import Fraction
import math
import unittest
from unittest.mock import patch

from reading_priority.models import MODEL_IDS, ModelError, Prediction
from reading_priority.selection import PolicyError, apply_policy, policy_configs
from reading_priority.semantic import protocol_defaults
from reading_priority.semantic_models import apply_semantic_policy, bundle_predictions


def bundle_fixture(gains=(-0.2, 0.3, 1.2), probabilities=(0.9, 0.7, 0.8), ids=('10', '2', '3')):
    boundary = {'representation': 'mpnet', 'training_fingerprint': 'fixture',
                'training_ids': ['a', 'b']}
    gain = Prediction(tuple(ids), expected_gain=tuple(gains), info={**boundary, 'head': 'ridge'})
    inclusion = Prediction(tuple(ids), p_positive=tuple(probabilities), info={**boundary, 'head': 'inclusion'})
    return bundle_predictions(gain, inclusion)


class SemanticPolicyTests(unittest.TestCase):
    def test_registered_bundles_support_only_four_declared_policies(self):
        config = protocol_defaults()
        for name in ('semantic-ridge', 'semantic-kernel-ridge', 'semantic-svr'):
            candidates = policy_configs(name, config['policies'])
            self.assertEqual({p['policy_family'] for p in candidates},
                             {'all', 'top-gain', 'top-probability', 'top-blend'})
            self.assertEqual(len(candidates), 56)
        self.assertEqual(MODEL_IDS, ('binary-logistic', 'gain-ridge', 'multiclass-logistic'))
        prediction = bundle_fixture(gains=(0.1, 0.3, 0.8))
        for family, params in (('all', {}), ('top-gain', {'fraction': '0.70'}),
                               ('top-probability', {'fraction': '0.70'}),
                               ('top-blend', {'fraction': '0.70', 'alpha': 0.5})):
            self.assertTrue(apply_semantic_policy(prediction, family, **params).selected_ids)
        with self.assertRaises(PolicyError):
            apply_semantic_policy(prediction, 'probability-threshold', threshold=0.5)

    def test_missing_unknown_or_mismatched_bundle_fails(self):
        prediction = bundle_fixture()
        for bad in (replace(prediction, p_positive=None),
                    replace(prediction, info={}),
                    replace(prediction, info={**prediction.info, 'model_id': 'unknown'}),
                    replace(prediction, info={**prediction.info, 'training_fingerprint': 'changed'})):
            with self.assertRaises(ModelError):
                apply_semantic_policy(bad, 'all')
        for model_id in ('semantic-ridge', 'unknown'):
            with self.assertRaises(PolicyError):
                apply_policy(prediction.ids, {'expected_gain': prediction.utilities()['expected_gain']},
                             model_id, 'top-probability', fraction=0.7)

    def test_blend_only_clipping_interior_weights_and_raw_gain_order(self):
        prediction = bundle_fixture(gains=(9., 2., -2.), probabilities=(0.1, 1., 0.9))
        result = apply_semantic_policy(prediction, 'top-blend', fraction='0.50', alpha=0.5)
        # Blended inclusion picks ID 2 first, but final order remains raw gain.
        self.assertEqual(result.selected_ids, ('10', '2'))
        self.assertEqual(result.blend_gain_transform, 'clip(raw_gain,0,1)')
        one = apply_semantic_policy(prediction, 'top-blend', fraction='0.33', alpha=0.5)
        self.assertEqual(one.selected_ids, ('2',))
        self.assertEqual(prediction.expected_gain, (9., 2., -2.))
        for alpha in (0.25, 0.5, 0.75):
            result = apply_semantic_policy(prediction, 'top-blend', fraction='0.70', alpha=alpha)
            self.assertEqual(result.order_field, 'expected_gain')
        for alpha in (0, 1):
            with self.assertRaises(ModelError):
                apply_semantic_policy(prediction, 'top-blend', fraction='0.70', alpha=alpha)

    def test_optional_bounded_mapping_validates_id_finiteness_and_bounds(self):
        prediction = bundle_fixture()
        for bad in ({'10': 0.2}, {'10': 0.2, '2': 0.3, 'extra': 0.4},
                    {'10': -0.1, '2': 0.3, '3': 0.4},
                    {'10': 1.1, '2': 0.3, '3': 0.4},
                    {'10': float('nan'), '2': 0.3, '3': 0.4}):
            with self.assertRaises(PolicyError):
                apply_policy(prediction.ids, prediction.utilities(), 'semantic-ridge',
                             'top-blend', fraction='0.70', alpha=0.5, blend_gain=bad)

    def test_all_decimal_fractions_ties_unique_priorities_and_no_fitting_or_labels(self):
        ids = tuple(str(i) for i in range(298))
        prediction = bundle_fixture(gains=(-1.,) * 298, probabilities=(0.5,) * 298, ids=ids)
        saved = prediction.payload()
        with patch('reading_priority.semantic_models.fit_gain', side_effect=AssertionError('fit')), \
             patch('reading_priority.semantic_models.fit_inclusion', side_effect=AssertionError('fit')), \
             patch('reading_priority.classical.DevelopmentLabels.labels_for', side_effect=AssertionError('labels')):
            for fraction in protocol_defaults()['policies']['keep_fractions']:
                count = math.ceil(Fraction(fraction) * len(ids))
                for family, extra in (('top-gain', {}), ('top-probability', {}),
                                       ('top-blend', {'alpha': 0.5})):
                    result = apply_semantic_policy(prediction, family, fraction=fraction, **extra)
                    self.assertEqual(result.selected_ids, tuple(sorted(ids)[:count]))
                    self.assertEqual(len(result.selected_ids), count)
                    positives = [v for v in result.priority.values() if v > 0]
                    self.assertEqual(len(set(positives)), count)
                    self.assertTrue(all(v >= 0 for v in result.priority.values()))
        self.assertEqual(prediction.payload(), saved)

    def test_gain_and_inclusion_selection_share_raw_gain_reading_order(self):
        prediction = bundle_fixture()
        gain = apply_semantic_policy(prediction, 'top-gain', fraction='0.50')
        probability = apply_semantic_policy(prediction, 'top-probability', fraction='0.50')
        self.assertEqual(gain.selected_ids, ('3', '2'))
        self.assertEqual(probability.selected_ids, ('3', '10'))
        self.assertEqual(gain.order_field, probability.order_field)


if __name__ == '__main__':
    unittest.main()
