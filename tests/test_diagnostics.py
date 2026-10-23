import itertools
import math
import random
import unittest

from reading_priority.classical import load_config, load_context
from reading_priority.diagnostics import (analyze_errors, decompose, global_oracle,
                                          oracle_selection, validate_recommendation)
from reading_priority.metric import evaluate
from reading_priority.selection import apply_policy, encode_priorities


class OracleTests(unittest.TestCase):
    def brute_force(self, order, labels, ids):
        best = -1
        best_selection = None
        for mask in itertools.product([0, 1], repeat=len(order)):
            selected = [identity for identity, keep in zip(order, mask) if keep]
            priority = encode_priorities(ids, selected)
            metrics = evaluate([(identity, labels[identity]) for identity in ids],
                               list(priority.items()))
            if metrics.score > best:
                best = metrics.score
                best_selection = selected
        return best, best_selection

    def test_exact_against_exhaustive_small_cases(self):
        for n in range(0, 9):
            for trial in range(30):
                rng = random.Random(n * 1000 + trial)
                ids = [str(index) for index in range(n)]
                labels = {identity: rng.randint(1, 5) for identity in ids}
                order = list(ids)
                rng.shuffle(order)
                result = oracle_selection(order, labels, all_ids=ids)
                best, _ = self.brute_force(order, labels, ids)
                self.assertAlmostEqual(result['score'], best, places=12)
                self.assertEqual(result['selected_ids'],
                                 sorted(result['selected_ids'], key=lambda identity: order.index(identity)))
                self.assertEqual(len(result['selected_ids']), result['n_selected'])

    def test_empty_and_no_positives(self):
        empty = oracle_selection([], {}, all_ids=[])
        self.assertEqual(empty['score'], 0.0)
        self.assertEqual(empty['selected_ids'], [])
        ids = ['a', 'b']
        result = oracle_selection(ids, {'a': 1, 'b': 1}, all_ids=ids)
        self.assertEqual(result['score'], 0.0)
        self.assertEqual(result['n_selected'], 0)

    def test_oracle_order_and_selection_dominance(self):
        ids = [str(index) for index in range(30)]
        rng = random.Random(9)
        labels = {identity: rng.randint(1, 5) for identity in ids}
        order = list(ids)
        rng.shuffle(order)
        mask = order[:20]
        model_priority = encode_priorities(ids, mask)
        model_metrics = evaluate([(identity, labels[identity]) for identity in ids],
                                 list(model_priority.items()))
        oracle_order = sorted(mask, key=lambda identity: (-(labels[identity] - 1), identity))
        oracle_priority = encode_priorities(ids, oracle_order)
        oracle_metrics = evaluate([(identity, labels[identity]) for identity in ids],
                                  list(oracle_priority.items()))
        self.assertEqual(set(oracle_order), set(mask))
        self.assertEqual(oracle_metrics.r, model_metrics.r)
        self.assertGreaterEqual(oracle_metrics.score, model_metrics.score)
        selected = oracle_selection(order, labels, all_ids=ids)
        self.assertGreaterEqual(selected['score'], model_metrics.score - 1e-12)


class GlobalOracleTests(unittest.TestCase):
    def brute_force_all_orders(self, labels):
        ids = list(labels)
        truth = [(identity, labels[identity]) for identity in ids]
        best = 0.0
        for k in range(len(ids) + 1):
            for selected in itertools.permutations(ids, k):
                priority = encode_priorities(ids, selected)
                best = max(best, evaluate(truth, list(priority.items())).score)
        return best

    def test_global_oracle_matches_exhaustive_all_orders(self):
        for n in range(0, 6):
            for trial in range(12):
                rng = random.Random(n * 100 + trial)
                ids = [str(index) for index in range(n)]
                labels = {identity: rng.randint(1, 5) for identity in ids}
                result = global_oracle(labels)
                self.assertAlmostEqual(result['score'],
                                       self.brute_force_all_orders(labels),
                                       places=12)
                self.assertEqual(result['curve'][0]['score'], 0.0)
                self.assertEqual(result['score'],
                                 max(row['score'] for row in result['curve']))
                self.assertEqual(result['selected_ids'],
                                 sorted(labels, key=lambda identity:
                                        (-(labels[identity] - 1), identity))
                                 [:result['n_selected']])

    def test_tie_keeps_smallest_k_and_empty_oracle(self):
        self.assertEqual(global_oracle({})['n_selected'], 0)
        labels = {'a': 1, 'b': 1, 'c': 1}
        result = global_oracle(labels)
        self.assertEqual(result['score'], 0.0)
        self.assertEqual(result['n_selected'], 0)
        self.assertEqual(result['selected_ids'], [])

    def test_prefix_dominates_each_fixed_size(self):
        ids = [str(index) for index in range(20)]
        rng = random.Random(5)
        labels = {identity: rng.randint(1, 5) for identity in ids}
        result = global_oracle(labels)
        for row in result['curve']:
            selected = sorted(labels, key=lambda identity:
                              (-(labels[identity] - 1), identity))[:row['k']]
            priority = encode_priorities(ids, selected)
            metrics = evaluate([(identity, labels[identity]) for identity in ids],
                               list(priority.items()))
            self.assertAlmostEqual(row['score'], metrics.score, places=12)
            self.assertEqual(row['n_selected'], row['k'])


class DecomposeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/classical.json')
        cls.context = load_context('experiments/classical.json')

    def fake_results(self):
        rng = random.Random(123)
        outer_results = []
        for outer_id in self.config['outer_order']:
            outer = next(item for item in self.context.manifest['partitions']
                         if item['id'] == outer_id)
            ids = list(outer['validation_ids'])
            p_positive = {identity: rng.random() for identity in ids}
            expected_gain = {identity: rng.uniform(-0.2, 1.2) for identity in ids}
            utilities = {'p_positive': p_positive, 'expected_gain': expected_gain}
            policy = apply_policy(ids, utilities, 'multiclass-logistic',
                                  'top-gain', fraction='0.75')
            labels = self.context.guard.labels_for(ids)
            metrics = evaluate([(identity, labels[identity]) for identity in ids],
                               list(policy.priority.items()))
            outer_results.append({
                'outer_id': outer_id, 'role': outer['role'],
                'chosen_policy_family': 'top-gain', 'chosen_params': {'fraction': '0.75'},
                'primary_priorities': sorted(policy.priority.items()),
                'primary_metrics': metrics.__dict__.copy(),
                'predictions': {'ids': ids,
                                'p_positive': [p_positive[identity] for identity in ids],
                                'expected_gain': [expected_gain[identity] for identity in ids]},
            })
        family = {'family_id': 'multiclass-logistic/word', 'model_id': 'multiclass-logistic',
                  'feature_id': 'word', 'complete': True, 'outer_results': outer_results}
        return {'schema_version': 1, 'families': [family], 'diagnostic_only': False,
                'deployable': True}

    def test_five_conditions_and_determinism(self):
        results = self.fake_results()
        recommendation = {'schema_version': 1, 'kind': 'classical recommendation',
                          'deployable': True, 'diagnostic_only': False,
                          'family_id': 'multiclass-logistic/word'}
        first = decompose(results, recommendation, self.context)
        second = decompose(results, recommendation, self.context)
        self.assertEqual(first['per_split'], second['per_split'])
        self.assertEqual(first['aggregates'], second['aggregates'])
        self.assertTrue(first['diagnostic_only'])
        self.assertFalse(first['deployable'])
        for split in first['per_split']:
            conditions = split['conditions']
            self.assertEqual(conditions['random_order_model_selected']['n_seeds'], 10)
            self.assertEqual(conditions['random_order_model_selected']['same_mask'], True)
            self.assertEqual(conditions['oracle_order_model_selected']['n_selected'],
                             conditions['model_order_model_selected']['n_selected'])
            self.assertGreaterEqual(conditions['oracle_order_model_selected']['score'] + 1e-12,
                                    conditions['model_order_model_selected']['score'])
            self.assertGreaterEqual(conditions['oracle_selection_model_order']['score'] + 1e-12,
                                    conditions['model_order_model_selected']['score'])
            self.assertEqual(conditions['model_order_all_selected']['n_selected'], 298)
        self.assertIn('development-matched', first['aggregates'])
        self.assertGreater(first['resource']['random_seeds_per_split'], 0)

    def test_diagnostics_are_rejected_by_ordinary_readers(self):
        with self.assertRaisesRegex(Exception, 'nondeployable|diagnostic'):
            validate_recommendation({'kind': 'classical recommendation',
                                     'deployable': False, 'diagnostic_only': True,
                                     'family_id': 'multiclass-logistic/word'})


class ErrorAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/classical.json')
        cls.context = load_context('experiments/classical.json')

    def fake_results(self):
        rng = random.Random(7)
        families = {}
        for model_id in ('binary-logistic', 'gain-ridge', 'multiclass-logistic'):
            outer_results = []
            for outer_id in self.config['outer_order']:
                outer = next(item for item in self.context.manifest['partitions']
                             if item['id'] == outer_id)
                ids = list(outer['validation_ids'])
                p_positive = {identity: rng.random() for identity in ids}
                expected_gain = {identity: rng.uniform(-0.1, 1.1) for identity in ids}
                utilities = {'p_positive': p_positive, 'expected_gain': expected_gain}
                if model_id == 'binary-logistic':
                    family = 'top-probability'
                else:
                    family = 'top-gain'
                policy = apply_policy(ids, utilities, model_id, family, fraction='0.75')
                labels = self.context.guard.labels_for(ids)
                metrics = evaluate([(identity, labels[identity]) for identity in ids],
                                   list(policy.priority.items()))
                outer_results.append({
                    'outer_id': outer_id, 'role': outer['role'],
                    'chosen_policy_family': family, 'chosen_params': {'fraction': '0.75'},
                    'primary_priorities': sorted(policy.priority.items()),
                    'primary_metrics': metrics.__dict__.copy(),
                    'predictions': {'ids': ids,
                                    'p_positive': [p_positive[i] for i in ids],
                                    'expected_gain': [expected_gain[i] for i in ids]},
                })
            families[model_id] = {'family_id': f'{model_id}/word', 'model_id': model_id,
                                  'feature_id': 'word', 'complete': True,
                                  'outer_results': outer_results}
        return {'schema_version': 1, 'families': list(families.values()),
                'diagnostic_only': False, 'deployable': True}

    def test_error_strata_and_disagreements(self):
        results = self.fake_results()
        recommendation = {'schema_version': 1, 'kind': 'classical recommendation',
                          'deployable': True, 'diagnostic_only': False,
                          'family_id': 'binary-logistic/word'}
        document = analyze_errors(results, recommendation, self.context)
        self.assertTrue(document['diagnostic_only'])
        self.assertFalse(document['deployable'])
        self.assertEqual(len(document['per_split']), 10)
        self.assertEqual(document['aggregate']['appearances'], 2980)
        self.assertGreater(document['aggregate']['unique_ids'], 0)
        self.assertTrue(document['per_venue'])
        self.assertTrue(document['per_year'])
        self.assertTrue(document['per_decade'])
        for split in document['per_split']:
            self.assertIn('2', split['false_exclusions_by_label'])
            self.assertIsNotNone(split['false_inclusion_rate_rating_one'])
        self.assertEqual(document['binary_ridge_disagreement']['feature_id'], 'word')
        for split in document['binary_ridge_disagreement']['per_split'].values():
            self.assertIn('inclusion_disagreement_count', split)
            self.assertEqual(split['inclusion_disagreement_count'],
                             split['n_binary_selected'] + split['n_ridge_selected']
                             - 2 * split['common_selected'])
        self.assertTrue(document['multiclass_dual_utility']['per_split'])


if __name__ == '__main__':
    unittest.main()
