from copy import deepcopy
import unittest

from reading_priority.inclusion_head.comparison import aggregate, distribution, render
from reading_priority.inclusion_head.config import InclusionError


def row(outer, role, score=.6, jaccard=.9, ids=('a', 'b')):
    return {
        'outer_id': outer, 'role': role, 'ids': list(ids),
        'metrics': {'q': .5, 'r': .8, 'score': score, 'n_selected': 2,
                    'selection_fraction': 1.0, 'n_worthwhile_recovered': 2},
        'selection': {
            'overlap': {'jaccard': jaccard},
            'high_value_exclusion_rate': .1,
            'venues': {venue: {'recall': .8, 'high_value_exclusion_rate': .1}
                       for venue in ('cav', 'lics')},
            'error_ids': {'rating1_included': ['a']},
        },
    }


def rows():
    result = []
    for index in range(10):
        role = 'development-matched' if index < 5 else 'development-general'
        result.append(row(f'outer-{index}', role))
    return result


class AggregateTests(unittest.TestCase):
    def test_paired_summary_and_appearance_counts(self):
        reference = rows()
        changed = deepcopy(reference)
        for item in changed[:5]:
            item['metrics']['score'] += .01
        result = aggregate(changed, reference)
        self.assertAlmostEqual(result['paired']['development-matched']['score']['mean'], .01)
        self.assertEqual(result['paired']['development-matched']['score']['positive'], 5)
        self.assertEqual(result['summary']['development-general']['score']['sample_sd'], 0)
        self.assertEqual(result['appearances'], 20)
        self.assertEqual(result['unique_papers'], 2)
        self.assertEqual(result['error_counts']['development-matched']['rating1_included'],
                         {'appearances': 5, 'unique': 1})
        self.assertEqual(distribution([1, -1, 0])['positive'], 1)
        self.assertEqual(distribution([1, -1, 0])['negative'], 1)
        self.assertEqual(distribution([1, -1, 0])['tied'], 1)
        self.assertIsNone(distribution([])['mean'])

    def test_missing_reordered_and_misaligned_partitions_are_refused(self):
        reference = rows()
        with self.assertRaisesRegex(InclusionError, 'exact aligned'):
            aggregate(reference[:-1], reference)
        with self.assertRaisesRegex(InclusionError, 'exact aligned'):
            aggregate(reference[::-1], reference)
        changed = deepcopy(reference)
        changed[0]['ids'] = ['a', 'c']
        with self.assertRaisesRegex(InclusionError, 'aligned folds'):
            aggregate(changed, reference)
        changed = deepcopy(reference)
        changed[0]['role'] = 'development-general'
        with self.assertRaisesRegex(InclusionError, 'aligned folds'):
            aggregate(changed, reference)

    def test_render_names_nested_and_deployment_streams(self):
        document = {'streams': {
            'incumbent': {**aggregate(rows(), rows()),
                          'evidence': 'incumbent'},
            'nested:B': {**aggregate(rows(), rows()),
                         'evidence': 'nested inner-selected procedure'},
            'deployment:B': {**aggregate(rows(), rows()),
                             'evidence': 'descriptive fixed deployment replay'},
        }}
        text = render(document)
        self.assertIn('nested:B', text)
        self.assertIn('deployment:B', text)
        self.assertIn('Private performance is unknown', text)


if __name__ == '__main__':
    unittest.main()
