import unittest

from reading_priority.inclusion_head.comparison import distribution
from reading_priority.inclusion_head.recommendation import (build, prefer, qualify,
                                                            qualify_layer)


def stream(delta=.003, jaccard=.97, scores=None):
    if scores is None:
        scores = [delta] * 5
    paired = {}
    for role in ('development-matched', 'development-general'):
        paired[role] = {
            'score': distribution(scores),
            'jaccard': distribution([jaccard] * 5),
            'high_value_exclusion_rate': distribution([0.0] * 5),
            'venues': {venue: {
                'recall': distribution([0.0] * 5),
                'high_value_exclusion_rate': distribution([0.0] * 5)}
                for venue in ('cav', 'lics')},
        }
    summary = {role: {'score': distribution([0.6 + value for value in scores])}
               for role in ('development-matched', 'development-general')}
    rows = [{'role': 'development-matched',
             'metrics': {'score': 0.6 + value}} for value in scores]
    return {'paired': paired, 'summary': summary, 'rows': rows}


def candidate(family, classification='promotion'):
    return {'family': family, 'config_id': f'{family}:config',
            'classification': classification}


class QualificationTests(unittest.TestCase):
    def test_materiality_consistency_and_boundaries(self):
        self.assertEqual(qualify(stream(), stream())['classification'], 'promotion')
        self.assertEqual(qualify(stream(.002999), stream(.002999))['classification'],
                         'exploratory')
        self.assertEqual(qualify(stream(.001, .99), stream(.001, .99))['classification'],
                         'rejected')
        self.assertEqual(qualify(stream(.003), stream(.003))['classification'], 'promotion')
        self.assertEqual(qualify(stream(.003), stream(.003, .98))['classification'],
                         'promotion')

    def test_positive_count_and_worst_loss_boundaries(self):
        four = stream(scores=[.01, .01, .01, .01, 0.0])
        self.assertEqual(qualify(four, four)['classification'], 'promotion')
        three = stream(scores=[.01, .01, .01, 0.0, 0.0])
        self.assertEqual(qualify(three, three)['classification'], 'exploratory')
        worst = stream(scores=[.02, .02, .02, .02, -.005001])
        self.assertEqual(qualify(worst, worst)['classification'], 'rejected')
        exact = stream(scores=[.02, .02, .02, .02, -.005])
        self.assertEqual(qualify(exact, exact)['classification'], 'promotion')

    def test_general_venue_high_value_and_missing_safeguards(self):
        general = stream()
        general['paired']['development-general']['score'] = distribution([-.003001] * 5)
        self.assertEqual(qualify(stream(), general)['classification'], 'rejected')
        exact_general = stream()
        exact_general['paired']['development-general']['score'] = distribution([-.003] * 5)
        self.assertEqual(qualify(stream(), exact_general)['classification'], 'promotion')
        for venue in ('cav', 'lics'):
            changed = stream()
            changed['paired']['development-matched']['venues'][venue]['recall'] = distribution(
                [-.030001] * 5)
            self.assertEqual(qualify(stream(), changed)['classification'], 'rejected')
            exact = stream()
            exact['paired']['development-matched']['venues'][venue]['recall'] = distribution(
                [-.03] * 5)
            self.assertEqual(qualify(stream(), exact)['classification'], 'promotion')
        high = stream()
        high['paired']['development-matched']['high_value_exclusion_rate'] = distribution(
            [.020001] * 5)
        self.assertEqual(qualify(stream(), high)['classification'], 'rejected')
        exact_high = stream()
        exact_high['paired']['development-matched']['high_value_exclusion_rate'] = distribution(
            [.02] * 5)
        self.assertEqual(qualify(stream(), exact_high)['classification'], 'promotion')
        missing = stream()
        missing['paired']['development-matched']['venues']['lics']['recall'] = distribution([])
        result = qualify(stream(), missing)
        self.assertEqual(result['classification'], 'rejected')
        self.assertIn('lics:recall', result['deployment']['unresolved'])

    def test_both_layers_required(self):
        self.assertEqual(qualify(stream(), stream(-.01))['classification'], 'rejected')


class ComplexityAndBuildTests(unittest.TestCase):
    def test_preference_and_supersession(self):
        streams = {f'nested:{family}': stream(value) for family, value in
                   (('A', 0.0), ('B', 0.0), ('C', 0.0), ('D', 0.0), ('E', 0.0))}
        candidates = [candidate(family) for family in ('A', 'B', 'C', 'D', 'E')]
        self.assertEqual(prefer(candidates, streams)['family'], 'A')
        streams['nested:C'] = stream(0.002)
        self.assertEqual(prefer(candidates, streams)['family'], 'A')
        streams['nested:C'] = stream(0.003)
        self.assertEqual(prefer(candidates, streams)['family'], 'C')
        streams['nested:C'] = stream(-0.01)
        streams['nested:B'] = stream(0.004)
        self.assertEqual(prefer(candidates, streams)['family'], 'B')
        streams['nested:E'] = stream(0.007)
        self.assertEqual(prefer(candidates, streams)['family'], 'E')
        self.assertIsNone(prefer([], streams))

    def test_build_retains_or_recommends_one_candidate(self):
        comparison = {'streams': {f'{layer}:{family}': stream()
                                  for layer in ('nested', 'deployment')
                                  for family in ('A', 'B', 'C', 'D', 'E')}}
        choices = {'deployment': {family: {'config_id': f'{family}:config'}
                                  for family in ('A', 'B', 'C', 'D', 'E')}}
        authorization = {'changed_inclusion_head': False}
        result = build(comparison, choices, authorization)
        self.assertTrue(result['promotion_recommendation'])
        self.assertEqual(result['deployment_status'], 'refused-no-authorization')
        self.assertLessEqual(len([c for c in result['candidates']
                                  if c['classification'] == 'promotion']), 5)
        for family in ('B', 'C', 'D', 'E'):
            comparison['streams'][f'nested:{family}'] = stream(-.01)
            comparison['streams'][f'deployment:{family}'] = stream(-.01)
        result = build(comparison, choices, authorization)
        self.assertFalse(result['promotion_recommendation'])
        self.assertEqual(result['recommended_config'], 'A')
        self.assertEqual(result['deployment_status'], 'retained-incumbent')
        self.assertEqual(result['candidates'], [])


if __name__ == '__main__':
    unittest.main()
