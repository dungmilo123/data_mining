"""Independent paired/reporting fixtures and exact D6 boundary checks."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from reading_priority.selection_optimization.comparison import aggregate, distribution, errors
from reading_priority.selection_optimization.config import REFERENCE_ID, SelectionError
from reading_priority.selection_optimization.recommendation import build, prefer, qualify


def stream(delta=.003, jaccard=.97):
    paired = {}
    for role in ('development-matched', 'development-general'):
        paired[role] = {'score': distribution([delta] * 5),
                        'jaccard': distribution([jaccard] * 5),
                        'venues': {v: {f: distribution([0.] * 5) for f in
                                      ('recall', 'high_value_exclusion_rate')} for v in ('cav', 'lics')}}
    return {'paired': paired,
            'summary': {'development-matched': {'score': distribution([.6 + delta] * 5)}},
            'rows': [{'role': 'development-matched', 'metrics': {'score': .6 + delta}} for _ in range(5)]}


class PairedReportingTests(unittest.TestCase):
    def test_distribution_and_fold_alignment(self):
        reference, rows = [], []
        for j in range(10):
            row = {'outer_id': str(j), 'role': 'development-matched' if j < 5 else 'development-general',
                   'ids': ['same', str(j)],
                   'metrics': {'q': .5, 'r': .8, 'score': .6, 'n_selected': 2,
                               'selection_fraction': 1., 'n_worthwhile_recovered': 2},
                   'errors': {'error_ids': {'rating1_included': ['same']}, 'overlap': {'jaccard': .9}, 'venues': {
                       v: {'recall': .8, 'high_value_exclusion_rate': .1} for v in ('cav', 'lics')}}}
            reference.append(row)
            changed = deepcopy(row)
            changed['metrics']['score'] += .01
            rows.append(changed)
        result = aggregate(rows, reference)
        self.assertAlmostEqual(result['paired']['development-matched']['score']['mean'], .01)
        self.assertEqual(result['paired']['development-matched']['score']['positive'], 5)
        self.assertEqual(result['summary']['development-matched']['score']['sample_sd'], 0)
        self.assertEqual(result['appearances'], 20)
        self.assertEqual(result['unique_papers'], 11)
        self.assertEqual(result['error_counts']['development-matched']['rating1_included'],
                         {'appearances': 5, 'unique': 1})
        with self.assertRaises(SelectionError):
            aggregate(rows[:-1], reference)
        with self.assertRaises(SelectionError):
            aggregate(rows[::-1], reference)
        self.assertEqual(distribution([])['mean'], None)

    def test_venue_contributions_denominators_overlap_and_examples(self):
        ids = ('x', 'y', 'z')
        truth = {'x': 5, 'y': 1, 'z': 2}
        records = {'x': SimpleNamespace(venue='cav', title='X'),
                   'y': SimpleNamespace(venue='lics', title='Y'),
                   'z': SimpleNamespace(venue='cav', title='Z')}
        output = errors(ids, {'selected_ids': ['x', 'y']}, truth, records,
                        {'selected_ids': ['x', 'z']})
        self.assertEqual(output['overlap']['jaccard'], 1 / 3)
        self.assertEqual(output['venues']['cav']['recall'], .5)
        self.assertIsNone(output['venues']['lics']['recall'])
        self.assertIsNone(output['venues']['lics']['high_value_exclusion_rate'])
        self.assertEqual(output['false_exclusions']['2'], 1)
        self.assertEqual(output['examples']['false_additions'][0]['id'], 'y')
        self.assertAlmostEqual(output['venues']['cav']['global_q_contribution'],
                               1 / (1 + 1 / __import__('math').log2(3)))


class QualificationTests(unittest.TestCase):
    def test_materiality_and_consistency_exact_boundaries(self):
        self.assertEqual(qualify(stream(), stream())['classification'], 'promotion')
        below = stream(.002999)
        self.assertEqual(qualify(below, below)['classification'], 'exploratory')
        tied = stream(.001, .99)
        self.assertEqual(qualify(tied, tied)['classification'], 'rejected')
        inconsistent = stream()
        inconsistent['paired']['development-matched']['score'] = distribution([.01, .01, .01, 0, 0])
        self.assertEqual(qualify(inconsistent, inconsistent)['classification'], 'exploratory')

    def test_shared_guards_and_both_evidence_layers(self):
        for category in ('worst', 'general', 'venue-recall', 'venue-high', 'missing'):
            changed = stream()
            matched = changed['paired']['development-matched']
            if category == 'worst':
                matched['score'] = distribution([.02, .02, .02, .02, -.005001])
            elif category == 'general':
                changed['paired']['development-general']['score'] = distribution([-.003001] * 5)
            elif category == 'venue-recall':
                matched['venues']['cav']['recall'] = distribution([-.030001] * 5)
            elif category == 'venue-high':
                matched['venues']['lics']['high_value_exclusion_rate'] = distribution([.020001] * 5)
            else:
                matched['venues']['lics']['recall'] = distribution([])
            with self.subTest(category=category):
                self.assertEqual(qualify(stream(), changed)['classification'], 'rejected')

    def test_complexity_tiny_adaptive_gain_duplicate_and_no_qualifier(self):
        candidates = [{'family': f, 'policy_id': f'policy-{f}', 'classification': 'promotion'} for f in ('F', 'A')]
        streams = {'nested:F': stream(.004), 'nested:A': stream(.0055)}
        self.assertEqual(prefer(candidates, streams)['family'], 'F')
        streams['nested:A'] = stream(.008)
        self.assertEqual(prefer(candidates, streams)['family'], 'A')
        comparison = {'streams': {f'{layer}:{family}': stream() for layer in ('nested', 'deployment') for family in ('F', 'S', 'A')}}
        choices = {'deployment': {f: {'policy_id': 'fixed:blend-0.75:0.64' if f != 'A' else
                                     'adaptive:blend-0.75:1.10'} for f in ('F', 'S', 'A')}}
        result = build(comparison, choices)
        self.assertLessEqual(len(result['candidates']), 2)
        self.assertNotIn('S', [c['family'] for c in result['candidates']])
        comparison['streams'] = {k: stream(-.01) for k in comparison['streams']}
        result = build(comparison, choices)
        self.assertEqual(result['candidates'], [])
        self.assertEqual(result['recommended_policy'], REFERENCE_ID)


if __name__ == '__main__':
    unittest.main()
