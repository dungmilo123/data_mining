from copy import deepcopy
import unittest

from reading_priority.representation_inclusion.qualification import qualify_stream, recommend


class RepresentationQualificationTests(unittest.TestCase):
    def summary(self):
        return {geometry: {'fold_order': list(range(5)),
                           'paired_deltas': {'score': {'n': 5, 'mean': .004, 'median': .004,
                                                       'min': .001, 'positive_folds': 5}},
                           'rate_deltas': {venue: {'recall': {'n': 5, 'mean': 0.0},
                                                   'high_value_exclusion_rate': {'n': 5, 'mean': 0.0}}
                                           for venue in ('overall', 'cav', 'lics')}}
                for geometry in ('matched', 'general')}

    def test_all_numeric_score_boundaries_and_strict_general_nonnegative_rule(self):
        base = self.summary()
        self.assertEqual(qualify_stream('D', base, engineering=True)['outcome'], 'Qualified')
        failures = [('matched', 'mean', .002999), ('matched', 'median', 1e-12),
                    ('matched', 'positive_folds', 3), ('matched', 'min', -.005001),
                    ('general', 'mean', -1e-15), ('general', 'median', -1.1e-12),
                    ('general', 'positive_folds', 2), ('general', 'min', -.005001)]
        for geometry, key, value in failures:
            changed = deepcopy(base)
            changed[geometry]['paired_deltas']['score'][key] = value
            with self.subTest(geometry=geometry, key=key):
                self.assertEqual(qualify_stream('D', changed, engineering=True)['outcome'], 'Rejected')
        boundaries = [('matched', 'mean', .003), ('matched', 'positive_folds', 4), ('matched', 'min', -.005),
                      ('general', 'mean', 0.0), ('general', 'median', -1e-12),
                      ('general', 'positive_folds', 3), ('general', 'min', -.005)]
        for geometry, key, value in boundaries:
            changed = deepcopy(base)
            changed[geometry]['paired_deltas']['score'][key] = value
            self.assertEqual(qualify_stream('D', changed, engineering=True)['outcome'], 'Qualified')

    def test_each_venue_and_high_value_gate_and_missing_denominator(self):
        for geometry in ('matched', 'general'):
            for venue in ('cav', 'lics'):
                changed = self.summary()
                changed[geometry]['rate_deltas'][venue]['recall']['mean'] = -.030001
                self.assertEqual(qualify_stream('D', changed, engineering=True)['outcome'], 'Rejected')
                changed[geometry]['rate_deltas'][venue]['recall']['mean'] = -.03
                self.assertEqual(qualify_stream('D', changed, engineering=True)['outcome'], 'Qualified')
            for venue in ('overall', 'cav', 'lics'):
                changed = self.summary()
                changed[geometry]['rate_deltas'][venue]['high_value_exclusion_rate']['mean'] = .020001
                self.assertEqual(qualify_stream('D', changed, engineering=True)['outcome'], 'Rejected')
                changed[geometry]['rate_deltas'][venue]['high_value_exclusion_rate']['mean'] = .02
                self.assertEqual(qualify_stream('D', changed, engineering=True)['outcome'], 'Qualified')
        changed = self.summary()
        changed['general']['rate_deltas']['lics']['recall']['mean'] = None
        self.assertEqual(qualify_stream('D', changed, engineering=True)['outcome'], 'Inconclusive')
        self.assertEqual(qualify_stream('D', self.summary(), engineering=False)['outcome'], 'Inconclusive')

    def test_outcome_precedence_reference_only_and_inner_preference_selector_gate(self):
        outcomes = {c: qualify_stream(c, self.summary(), engineering=True) for c in 'ABCD'}
        outcomes['nested-selector'] = qualify_stream('nested-selector', self.summary(), engineering=True)
        self.assertTrue(outcomes['A']['reference_only'])
        self.assertEqual(recommend(outcomes, ['C', 'B', 'D', 'A'])['recommended_representation'], 'C')
        outcomes['nested-selector']['outcome'] = 'Rejected'
        self.assertEqual(recommend(outcomes, ['C', 'B', 'D', 'A'])['action'], 'retain-A')
        self.assertEqual(qualify_stream('C', None, engineering=False, infeasible_evidence='measured limit')[
            'outcome'], 'Infeasible')
