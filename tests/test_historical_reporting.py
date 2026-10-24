import json
import unittest
from types import SimpleNamespace

import numpy as np

from reading_priority.data import Paper
from reading_priority.historical_ensemble.config import load_config
from reading_priority.historical_ensemble.reporting import (PRIMARY_ORDER, ROLES,
                                                            analyze_errors, build_audit,
                                                            build_comparison,
                                                            build_recommendation,
                                                            render_audit_markdown,
                                                            render_comparison_markdown,
                                                            validate_results)
from reading_priority.historical_ensemble.selection import historical_fixed
from reading_priority.metric import evaluate
from reading_priority.splits import fingerprint


class _Guard:
    def __init__(self, labels):
        self.labels = labels

    def labels_for(self, ids):
        return {identity: self.labels[identity] for identity in ids}


def _fixture(config):
    papers, labels, partitions = [], {}, []
    index = 0
    for outer_id in config['outer_order']:
        role = ('development-matched' if outer_id.startswith('development-matched')
                else 'development-general')
        train_ids, validation_ids = [], []
        for offset in range(10):
            identity = f'{outer_id}-train-{offset}'
            label = (offset % 5) + 1
            venue = 'lics' if offset < 3 else ('cav' if offset < 7 else 'kr')
            papers.append(Paper(identity, f'Training title {index}', venue, 2010 + offset,
                                f'Author {offset % 3}, Shared Author', '10.1/x'))
            labels[identity] = label
            train_ids.append(identity)
            index += 1
        for offset in range(6):
            identity = f'{outer_id}-val-{offset}'
            label = (offset % 5) + 1
            venue = 'lics' if offset < 2 else ('cav' if offset < 5 else 'kr')
            papers.append(Paper(identity, f'Validation title {index}', venue, 2015 + offset,
                                'Validation Author, Shared Author', '10.1/y'))
            labels[identity] = label
            validation_ids.append(identity)
            index += 1
        partitions.append({'id': outer_id, 'role': role, 'train_ids': train_ids,
                           'validation_ids': validation_ids})
    context = SimpleNamespace(papers=tuple(papers), guard=_Guard(labels),
                              reserved=frozenset(),
                              manifest={'partitions': partitions})
    return context, labels, partitions


def _row(config_id, partition, labels, offset):
    ids = partition['validation_ids']
    y = np.asarray([labels[i] for i in ids], dtype=float)
    rating = y + 0.1 * offset + np.linspace(-0.2, 0.2, len(ids))
    inclusion = (y > 1).astype(float) + 0.05 * offset
    selection = historical_fixed(ids, rating, inclusion, keep=0.65, gain_weight=0.8)
    metrics = evaluate(((i, labels[i]) for i in ids), selection.priority.items()).__dict__.copy()
    return {
        'config_id': config_id, 'outer_id': partition['id'],
        'role': partition['role'], 'n_training': len(partition['train_ids']),
        'n_validation': len(ids),
        'configuration': {'id': config_id},
        'predictions': {'ids': ids, 'rating': [float(v) for v in rating],
                        'inclusion': [float(v) for v in inclusion],
                        'info': {'training_ids': partition['train_ids']}},
        'selection': {'policy_family': selection.policy_family,
                      'params': selection.params,
                      'selected_ids': list(selection.selected_ids),
                      'priority': selection.priority,
                      'n_selected': selection.n_selected,
                      'selection_fraction': selection.selection_fraction,
                      'order_field': selection.order_field},
        'metrics': metrics,
    }


def _reference_row(stream_id, partition, labels, offset):
    ids = partition['validation_ids']
    y = np.asarray([labels[i] for i in ids], dtype=float)
    gain = (y - 1) / 4
    rating = 1 + 4 * gain + 0.05 * offset
    inclusion = (y > 1).astype(float)
    selection = historical_fixed(ids, rating, inclusion, keep=0.7, gain_weight=0.5)
    metrics = evaluate(((i, labels[i]) for i in ids), selection.priority.items()).__dict__.copy()
    return {
        'stream_id': stream_id, 'family_id': 'fixture', 'outer_id': partition['id'],
        'role': partition['role'], 'n_training': len(partition['train_ids']),
        'n_validation': len(ids),
        'training_ids': partition['train_ids'],
        'training_fingerprint': fingerprint(partition['train_ids']),
        'predictions': {'ids': ids,
                        'expected_gain': [float(v) for v in gain],
                        'p_positive': [float(v) for v in inclusion]},
        'primary_priorities': [list(pair) for pair in sorted(selection.priority.items())],
        'primary_metrics': metrics,
        'choice': {'chosen_policy_id': 'fixture'},
        'preservation': 'fixture', 'qualification': 'fixture reference',
    }


def _results(config):
    context, labels, partitions = _fixture(config)
    primary = []
    for index, name in enumerate(PRIMARY_ORDER):
        primary.append({'config_id': name, 'outer_results': [
            _row(name, partition, labels, index) for partition in partitions]})
    references = []
    for index, name in enumerate(('accepted-classical', 'accepted-krr-bge')):
        references.append({'id': name, 'family_id': 'fixture',
                           'means': {'development-matched': 0.5,
                                     'development-general': 0.5},
                           'rows': [_reference_row(name, partition, labels, index)
                                    for partition in partitions],
                           'preservation': 'fixture', 'qualification': 'fixture'})
    results = {
        'schema_version': 1, 'kind': 'fixture', 'complete': True,
        'configuration_checksum': 'fixture', 'configuration': config,
        'identity': {'embedding_identity': 'fixture', 'embedding_payload': {},
                     'preservation': {'files': {}},
                     'new_source': [], 'wrappers': []},
        'primary_configurations': primary, 'reference_streams': references,
        'fit_accounting': {'totals': {'actual_model_fits': 80,
                                      'loaded_model_units': 0}},
        'runtime': {'actual_executed_fits': 80},
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
        'public_feedback': 'none used',
    }
    return results, context


class HistoricalReportingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/ensemble.json')
        cls.results, cls.context = _results(cls.config)

    def test_validation_and_six_by_ten_coverage(self):
        validate_results(self.results, self.config, self.context)
        comparison = build_comparison(self.results, self.config, self.context)
        for role in ROLES:
            self.assertEqual(len(comparison['tables'][role]['fixed_policy_rows']), 6)
            self.assertEqual(len(comparison['tables'][role]['reference_streams']), 2)
            self.assertEqual(len(comparison['tables'][role]
                                 ['paired_vs_references']['ensemble-full']), 2)
        self.assertNotIn('pooled_score', comparison)

    def test_paired_deltas_and_ablation_contrasts(self):
        comparison = build_comparison(self.results, self.config, self.context)
        table = comparison['tables']['development-matched']
        self.assertIn('ensemble-no-authors', table['feature_ablation_minus_full'])
        self.assertIn('bge-only-minus-mpnet-only', table['component_contrasts'])
        self.assertEqual(table['same_policy_classical_control']['right'],
                         'accepted-classical')
        self.assertTrue(table['paired_vs_references']['ensemble-full']
                        ['accepted-classical']['policy_confounded'])
        self.assertFalse(table['same_policy_classical_control']['policy_confounded'])

    def test_errors_denominators_lics_and_ordering(self):
        errors = analyze_errors(self.results, self.config, self.context)
        for role in ROLES:
            geometry = errors['errors']['ensemble-full']['by_geometry'][role]
            self.assertIn('rating1_inclusions', geometry)
            self.assertIn('lics', geometry)
            self.assertIn('venues', geometry)
            self.assertIn('selection_effect',
                          errors['ordering']['ensemble-full']['by_geometry'][role])
        per_split = errors['ordering']['ensemble-full']['per_split'][0]
        self.assertEqual(len(per_split['random_orders']), 10)
        self.assertEqual(per_split['random_orders'][0]['seed'], 400000)
        self.assertEqual(per_split['model_metrics'], per_split['model_metrics'])

    def test_audit_and_recommendation(self):
        comparison = build_comparison(self.results, self.config, self.context)
        recommendation = build_recommendation(comparison, self.results, self.config)
        self.assertIn(recommendation['recommended_action'],
                      ('advance-replicated-ensemble',
                       'retain-classical-with-ensemble-challenger',
                       'retain-krr-bge-challenger', 'retain-accepted-classical'))
        self.assertEqual(recommendation['final_performance'], 'unmeasured')
        self.assertIn('reused_development_bias', recommendation['uncertainty'])
        audit = build_audit(self.config, None, None, self.results, comparison)
        self.assertEqual(len(audit['mapping_rows']), 18)
        self.assertEqual(len(audit['discrepancies']), 9)
        self.assertTrue(audit['unresolved_items'])
        self.assertIn('user_reported_public_score', audit['offline_gap_investigation'])
        self.assertTrue(render_audit_markdown(audit).startswith('# Change 04'))
        self.assertIn('Advisory action', render_comparison_markdown(comparison,
                                                                    recommendation))

    def test_json_round_trip_preserves_full_precision(self):
        comparison = build_comparison(self.results, self.config, self.context)
        text = json.dumps(comparison, sort_keys=True)
        self.assertEqual(json.loads(text), comparison)


if __name__ == '__main__':
    unittest.main()
