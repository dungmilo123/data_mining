from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from reading_priority.conditional_priority.diagnostics import calibration, pairwise_accuracy, rate, spearman
from reading_priority.conditional_priority.qualification import decide, qualification_document
from reading_priority.conditional_priority.runner import choose, winner
from reading_priority.conditional_priority.models import configuration_id
from reading_priority.validation_reliability.config import GRID, HISTORICAL, OUTERS, ReliabilityError
from reading_priority.validation_reliability.statistics import paired_bootstrap, summary, summarize_rows


def comparison_fixture():
    ids = [str(i) for i in range(298)]
    error = {'worthwhile_recall': {'value': .9}, 'high_value_false_exclusion': {'value': .1}}
    rows = []
    for identity in OUTERS + HISTORICAL:
        priority = {identity: 209-index if index < 209 else 0 for index, identity in enumerate(ids)}
        variants = {v: {'priority': dict(priority), 'selected_ids': ids[:209],
                        'metrics': {'score': .5 if v == 'A' else .51},
                        'errors': deepcopy(error),
                        'strata': {'venue': {venue: deepcopy(error) for venue in ('cav', 'lics', 'kr', 'lpnmr', 'iclp')}}}
                    for v in ('A', 'B1', 'B2', 'B3')}
        rows.append({'id': identity, 'ids': ids, 'variants': variants})
    return {'partitions': rows}


class ConditionalAnalysisTests(unittest.TestCase):
    def test_paired_summary_requires_complete_aligned_folds_and_reports_dispersion(self):
        fixture = comparison_fixture()
        for row in fixture['partitions']:
            for variant in row['variants'].values():
                variant['metrics'].update(q=.4, r=.8, n_selected=209,
                                           selection_fraction=209/298, n_worthwhile_recovered=150)
        result = summarize_rows(fixture['partitions'], OUTERS + HISTORICAL, ('A', 'B1', 'B2', 'B3'))
        self.assertAlmostEqual(result['families']['test-aware']['B3']['paired_delta']['score']['mean'], .01)
        self.assertEqual(result['ranking_consistency']['mode_count'], 15)
        self.assertAlmostEqual(result['ranking_consistency']['mean_kendall_tau'], 1)
        with self.assertRaises(ReliabilityError):
            summarize_rows(fixture['partitions'][:-1], OUTERS + HISTORICAL, ('A', 'B1', 'B2', 'B3'))
        changed = deepcopy(fixture)
        changed['partitions'][0]['variants']['B3']['priority'].pop('0')
        with self.assertRaises(ReliabilityError):
            summarize_rows(changed['partitions'], OUTERS + HISTORICAL, ('A', 'B1', 'B2', 'B3'))
        with self.assertRaises(ReliabilityError):
            summary([])
        self.assertIsNone(summary([1.])['sample_sd'])

    def test_inner_only_tie_preferences_and_complete_deployment_mode(self):
        scores = {configuration_id(p): 1. for p in GRID}
        self.assertEqual(winner(scores), {'alpha': 1, 'gamma': 2})
        scores['a1-g2'] = 0.
        self.assertEqual(winner(scores), {'alpha': 10, 'gamma': 2})
        rows = [{'id': f'{o}-inner-{j}', 'scores': scores} for o in OUTERS for j in range(3)]
        self.assertEqual(choose(rows)['deployment'], {'alpha': 10, 'gamma': 2})
        with self.assertRaises(ReliabilityError):
            choose(rows[:-1])

    def test_hand_computed_ordering_calibration_and_nulls(self):
        self.assertAlmostEqual(spearman([1, 2, 2], [1, 3, 5])['value'], np.sqrt(.75))
        self.assertAlmostEqual(pairwise_accuracy([0, 1, 1], [1, 2, 3])['value'], 2.5/3)
        pair = pairwise_accuracy([0, 1, 2], [1, 1, 2])
        self.assertEqual(pair['distinct_label_pairs'], 2)
        self.assertEqual(pair['excluded_label_ties'], 1)
        self.assertIsNone(rate(0, 0)['value'])
        self.assertTrue(rate(0, 0)['reason'])
        calibrated = calibration([0., 1.], [.25, .75], ['a', 'b'])
        self.assertAlmostEqual(calibrated['line']['slope'], .5)
        self.assertAlmostEqual(calibrated['line']['intercept'], .25)

    def test_paired_bootstrap_same_sets_deduplicated_and_nonqualifying(self):
        ids = ['a', 'b', 'c', 'd']
        truth = dict(zip(ids, [1, 2, 4, 5]))
        priority = dict(zip(ids, [0, 1, 2, 3]))
        result = paired_bootstrap(ids, ['Joint title', 'Joint title!', 'Other', 'Third'], truth,
                                  {'A': priority, 'B1': priority}, replicates=30)
        self.assertEqual(result, paired_bootstrap(ids, ['Joint title', 'Joint title!', 'Other', 'Third'], truth,
                                                {'A': priority, 'B1': priority}, replicates=30))
        self.assertEqual(result['normalized_title_groups'], 3)
        self.assertLess(result['mean_resampled_n'], 4)
        self.assertEqual(result['intervals']['B1']['delta_percentiles'], [0., 0.])
        self.assertFalse(result['qualifying'])

    def test_gate_completeness_nulls_reproducibility_and_no_diagnostic_promotion(self):
        fixture = comparison_fixture()
        document = qualification_document(fixture, clean_replay_verified=True)
        self.assertEqual(document['recommendation']['variant'], 'B3')
        self.assertTrue(all(q['qualified'] for q in document['variants'].values()))
        self.assertFalse(qualification_document(fixture, clean_replay_verified=False)['variants']['B3']['qualified'])
        fixture['partitions'][0]['variants']['B3']['strata']['venue']['cav']['worthwhile_recall']['value'] = None
        self.assertFalse(qualification_document(fixture, clean_replay_verified=True)['variants']['B3']['qualified'])
        fixture['partitions'].pop()
        self.assertEqual(qualification_document(fixture, clean_replay_verified=True)['recommendation']['outcome'], 'retain-incumbent')
        self.assertEqual(qualification_document({'bootstrap': {'score': 1}}, clean_replay_verified=True)['recommendation']['outcome'], 'retain-incumbent')

    def test_each_score_gate_and_error_safeguard_can_reject(self):
        for family, values, failed in [
            ('test-aware', [.007]*5, 'test_aware_mean'),
            ('test-aware', [.03, .03, .03, -.001, -.001], 'test_aware_positive'),
            ('test-aware', [.05, .05, -.001, -.001, -.001], 'test_aware_median'),
            ('test-aware', [.001, .001, .001, .001, .1], 'mean_at_least_sample_sd'),
            ('matched', [-.004]*5, 'matched_mean'), ('general', [-.004]*5, 'general_mean'),
            ('general', [-.006, .01, .01, .01, .01], 'worst_any_geometry')]:
            fixture = comparison_fixture()
            population = [r for r in fixture['partitions'] if
                          (r['id'].startswith('test-aware') if family == 'test-aware' else f'-{family}-' in r['id'])]
            for row, delta in zip(population, values):
                row['variants']['B3']['metrics']['score'] = .5 + delta
            result = qualification_document(fixture, clean_replay_verified=True)['variants']['B3']
            self.assertIn(failed, result['failed'])
        for field, value, suffix in [('worthwhile_recall', .86, 'worthwhile_recall'),
                                     ('high_value_false_exclusion', .121, 'high_value_false_exclusion')]:
            fixture = comparison_fixture()
            for row in fixture['partitions'][:5]:
                row['variants']['B3']['strata']['venue']['cav'][field]['value'] = value
            self.assertIn(f'test-aware:cav:{suffix}',
                          qualification_document(fixture, clean_replay_verified=True)['variants']['B3']['failed'])

    def test_precedence_and_complexity_tie(self):
        def evidence(eligible, left=.01, right=.01):
            return {v: {'qualified': v in eligible, 'complete': True,
                         'test_aware_mean': left if v == 'B1' else right} for v in ('B1', 'B2', 'B3')}
        self.assertEqual(decide(evidence(['B3', 'B1', 'B2']))['variant'], 'B3')
        self.assertEqual(decide(evidence(['B1']))['variant'], 'B1')
        self.assertEqual(decide(evidence(['B2']))['variant'], 'B2')
        self.assertEqual(decide(evidence(['B1', 'B2'], .01, .0105))['variant'], 'B1')
        self.assertEqual(decide(evidence(['B1', 'B2'], .01, .012))['variant'], 'B2')
        self.assertEqual(decide(evidence([]))['variant'], 'A')
        incomplete = evidence(['B3'])
        incomplete['B1']['complete'] = False
        self.assertEqual(decide(incomplete)['variant'], 'A')
        self.assertIn('inconclusive', decide(incomplete)['reason'])

    def test_primary_numeric_gate_boundaries_are_inclusive_or_strict_as_declared(self):
        fixture = comparison_fixture()
        def test_scores(values):
            for row, delta in zip(fixture['partitions'][:5], values):
                row['variants']['A']['metrics']['score'] = 0.
                row['variants']['B3']['metrics']['score'] = delta
            return qualification_document(fixture, clean_replay_verified=True)['variants']['B3']['gates']
        self.assertTrue(test_scores([.008]*5)['test_aware_mean']['passed'])
        self.assertFalse(test_scores([np.nextafter(.008, 0.)]*5)['test_aware_mean']['passed'])
        self.assertTrue(test_scores([.01]*4 + [0.])['test_aware_positive']['passed'])
        self.assertFalse(test_scores([.01]*3 + [0., 0.])['test_aware_positive']['passed'])
        self.assertFalse(test_scores([1e-12]*5)['test_aware_median']['passed'])
        self.assertTrue(test_scores([np.nextafter(1e-12, np.inf)]*5)['test_aware_median']['passed'])
        # Control the already-tested summary boundary to isolate the SD safeguard.
        for sd, expected in [(.01, True), (np.nextafter(.01, np.inf), False)]:
            aggregate = {'mean': .01, 'median': .01, 'positive': 5, 'sample_sd': sd}
            with patch('reading_priority.conditional_priority.qualification.summary', return_value=aggregate):
                gates = qualification_document(comparison_fixture(), clean_replay_verified=True)['variants']['B3']['gates']
                self.assertEqual(gates['mean_at_least_sample_sd']['passed'], expected)

    def test_historical_and_worst_score_gate_boundaries(self):
        for family in ('matched', 'general'):
            for loss, expected in [(.003, True), (np.nextafter(.003, np.inf), False)]:
                fixture = comparison_fixture()
                for row in fixture['partitions']:
                    if f'-{family}-' in row['id']:
                        row['variants']['A']['metrics']['score'] = loss
                        row['variants']['B3']['metrics']['score'] = 0.
                gates = qualification_document(fixture, clean_replay_verified=True)['variants']['B3']['gates']
                self.assertEqual(gates[f'{family}_mean']['passed'], expected)
        for loss, expected in [(.005, True), (np.nextafter(.005, np.inf), False)]:
            fixture = comparison_fixture()
            fixture['partitions'][-1]['variants']['A']['metrics']['score'] = loss
            fixture['partitions'][-1]['variants']['B3']['metrics']['score'] = 0.
            gates = qualification_document(fixture, clean_replay_verified=True)['variants']['B3']['gates']
            self.assertEqual(gates['worst_any_geometry']['passed'], expected)

    def test_every_recall_and_high_value_safeguard_boundary_and_null(self):
        for family in ('test-aware', 'matched', 'general'):
            venues = ['cav', 'lics', 'kr', 'lpnmr'] + (['iclp'] if family == 'general' else [])
            for venue in (None, *venues):
                for increase, expected in [(.02, True), (np.nextafter(.02, np.inf), False), (None, False)]:
                    fixture = comparison_fixture()
                    for row in fixture['partitions']:
                        if (row['id'].startswith('test-aware') if family == 'test-aware' else f'-{family}-' in row['id']):
                            for variant, value in [('A', 0.), ('B3', increase)]:
                                entry = row['variants'][variant]
                                error = entry['errors'] if venue is None else entry['strata']['venue'][venue]
                                error['high_value_false_exclusion']['value'] = value
                    gates = qualification_document(fixture, clean_replay_verified=True)['variants']['B3']['gates']
                    self.assertEqual(gates[f'{family}:{venue or "overall"}:high_value_false_exclusion']['passed'], expected)
            for venue in ('cav', 'lics'):
                for loss, expected in [(.03, True), (np.nextafter(.03, np.inf), False), (None, False)]:
                    fixture = comparison_fixture()
                    for row in fixture['partitions']:
                        if (row['id'].startswith('test-aware') if family == 'test-aware' else f'-{family}-' in row['id']):
                            row['variants']['A']['strata']['venue'][venue]['worthwhile_recall']['value'] = loss
                            row['variants']['B3']['strata']['venue'][venue]['worthwhile_recall']['value'] = 0.
                    gates = qualification_document(fixture, clean_replay_verified=True)['variants']['B3']['gates']
                    self.assertEqual(gates[f'{family}:{venue}:worthwhile_recall']['passed'], expected)


if __name__ == '__main__':
    unittest.main()
