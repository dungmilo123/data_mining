import unittest

from reading_priority.data import Paper
from reading_priority.finalization.comparison import (_diagnostics,
                                                       assert_modal_tuples,
                                                       paired_differences,
                                                       render_comparison)
from reading_priority.finalization.config import load_config
from reading_priority.finalization.references import load_verified_references


class ComparisonFixtureTests(unittest.TestCase):
    def test_diagnostics_denominators_venues_and_examples(self):
        records = {
            'a': Paper('a', 'Alpha', 'lics', 2020, '', ''),
            'b': Paper('b', 'Beta', 'lics', 2020, '', ''),
            'c': Paper('c', 'Gamma', 'cav', 2020, '', ''),
            'd': Paper('d', 'Delta', 'kr', 2020, '', ''),
        }
        truth = {'a': 4, 'b': 1, 'c': 1, 'd': 2}
        output = type('Output', (), {
            'predict_ids': ('a', 'b', 'c', 'd'),
            'selection': {'priority': [['a', 3], ['b', 2], ['c', 0], ['d', 0]]},
            'info': {},
        })()
        diagnostic = _diagnostics(output, truth, records)
        self.assertEqual(diagnostic['rating1_included'], 1)
        self.assertEqual(diagnostic['rating1_inclusion_rate'], 0.5)
        self.assertEqual(diagnostic['false_exclusions'], {'2': 1, '3': 0, '4': 0, '5': 0})
        self.assertIsNone(diagnostic['rating5_false_exclusion_rate'])
        self.assertEqual(diagnostic['rating45_denominator'], 1)
        self.assertEqual(diagnostic['venues']['lics']['rating5_excluded'], 0)
        self.assertEqual(diagnostic['examples']['lics_high_value_false_excluded'], [])
        self.assertEqual(diagnostic['examples']['rating1_included'], ['b'])

    def test_paired_differences_align_identical_split_ids(self):
        names = ('classical-char', 'semantic-krr-bge')
        rows = {
            names[0]: [
                {'outer_id': f'development-matched-{index}',
                 'role': 'development-matched',
                 'frozen_metrics': {'score': 0.5 + index * 0.01}}
                for index in range(5)],
            names[1]: [
                {'outer_id': f'development-matched-{index}',
                 'role': 'development-matched',
                 'frozen_metrics': {'score': 0.51 + index * 0.01}}
                for index in range(5)],
        }
        paired = paired_differences(rows)
        item = paired['classical-char-minus-semantic-krr-bge']
        self.assertAlmostEqual(item['development-matched']['mean'], -0.01)
        self.assertEqual(item['development-matched']['positive'], 0)
        self.assertEqual(item['development-matched']['negative'], 5)
        self.assertEqual(item['development-matched']['sample_sd'], 0.0)

    def test_report_regeneration_is_byte_stable(self):
        summary = {metric: {'n': 5, 'mean': 0.5, 'sample_sd': 0.01,
                            'min': 0.49, 'max': 0.51}
                   for metric in ('q', 'r', 'score', 'n_selected',
                                  'selection_fraction', 'n_worthwhile_recovered')}
        diagnostic = {
            'rating4_false_exclusion_rate': {'mean': 0.1},
            'rating5_false_exclusion_rate': {'mean': 0.1},
            'rating45_false_exclusion_rate': {'mean': 0.1},
            'rating1_inclusion_rate': {'mean': 0.1},
        }
        candidates = {
            identity: {'frozen': {'development-matched': summary,
                                   'development-general': summary},
                       'original': {'development-matched': summary,
                                    'development-general': summary},
                       'diagnostics': {'development-matched': diagnostic}}
            for identity in ('classical-char', 'semantic-krr-bge',
                             'historical-bge', 'historical-full')}
        comparison = {
            'candidates': candidates,
            'paired': {'a-minus-b': {
                'development-matched': {'mean': 0.01, 'sample_sd': 0.001,
                                        'positive': 5, 'negative': 0, 'zero': 0},
                'development-general': {'mean': 0.01, 'sample_sd': 0.001,
                                        'positive': 5, 'negative': 0, 'zero': 0}}},
        }
        first = render_comparison(comparison)
        second = render_comparison(comparison)
        self.assertEqual(first, second)
        self.assertIn('Frozen deployment tuples (matched)', first)


class AcceptedReferenceReplayTests(unittest.TestCase):
    def test_real_references_and_modal_tuples(self):
        config, _ = load_config('experiments/finalization.json')
        accepted = load_verified_references(config)
        self.assertEqual(accepted['protocol_checks']['outer_count'], 10)
        self.assertEqual(accepted['protocol_checks']['inner_count'], 30)
        self.assertEqual(accepted['protocol_checks']['development_size'], 2196)
        self.assertTrue(accepted['protocol_checks']['final_excluded'])
        self.assertEqual(len(accepted['embedding_store'].pool.ids), 2196)
        modal = assert_modal_tuples(config, accepted)
        self.assertEqual(modal['classical-char']['frequency'], 3)
        self.assertEqual(modal['semantic-krr-bge']['frequency'], 2)
