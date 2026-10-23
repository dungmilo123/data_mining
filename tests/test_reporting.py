import unittest

from reading_priority.classical import load_config
from reading_priority.reporting import (build_comparison, build_recommendation,
                                       render_markdown)


METRICS = ('q', 'r', 'score', 'n_selected', 'selection_fraction',
           'n_worthwhile_recovered')


def metrics(score, selection_fraction=0.75):
    return {'q': score * 0.8, 'r': 0.8, 'score': score, 'n_selected': 224,
            'selection_fraction': selection_fraction, 'n_worthwhile_recovered': 170}


class ReportingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/classical.json')

    def fake_results(self):
        outer_order = self.config['outer_order']
        families = []
        score_base = {}
        for model_index, model_id in enumerate(('binary-logistic', 'gain-ridge',
                                                'multiclass-logistic')):
            for feature_index, feature_id in enumerate(
                    ('word', 'char', 'word-char', 'metadata', 'char-metadata')):
                family_id = f'{model_id}/{feature_id}'
                base = 0.50 + 0.01 * model_index + 0.02 * feature_index
                score_base[family_id] = base
                rows = []
                for index, outer_id in enumerate(outer_order):
                    primary = metrics(base + 0.001 * index)
                    compatible = {}
                    for policy, config_id in (('all', 'all'),
                                              ('top-gain', 'top-gain-f0.75')
                                              if model_id != 'binary-logistic' else
                                              ('all', 'all')):
                        if policy == 'all':
                            compatible['all'] = {'config_id': 'all',
                                                 'metrics': metrics(base - 0.02, 1.0)}
                    if model_id in ('gain-ridge', 'multiclass-logistic'):
                        compatible['top-gain'] = {'config_id': 'top-gain-f0.75',
                                                  'metrics': metrics(base)}
                    if model_id in ('binary-logistic', 'multiclass-logistic'):
                        compatible['top-probability'] = {
                            'config_id': 'top-probability-f0.75',
                            'metrics': metrics(base - 0.005)}
                        compatible['probability-threshold'] = {
                            'config_id': 'probability-threshold-t0.25',
                            'metrics': metrics(base - 0.01)}
                    if model_id == 'multiclass-logistic':
                        compatible['top-blend'] = {
                            'config_id': 'top-blend-f0.75-a0.50',
                            'metrics': metrics(base + 0.001)}
                    rows.append({
                        'outer_id': outer_id, 'outer_index': index,
                        'role': ('development-matched' if index < 5
                                 else 'development-general'),
                        'chosen_hyperparameter': 1.0,
                        'chosen_hyperparameter_key': '1',
                        'chosen_policy_id': 'all' if model_id == 'binary-logistic'
                        else 'top-gain-f0.75',
                        'chosen_policy_family': 'all' if model_id == 'binary-logistic'
                        else 'top-gain',
                        'chosen_params': {},
                        'inner_mean_score': base,
                        'inner_mean_selection_fraction': 0.75,
                        'primary_metrics': primary,
                        'policy_results': compatible,
                    })
                families.append({'family_id': family_id, 'model_id': model_id,
                                 'feature_id': feature_id, 'complete': True,
                                 'outer_results': rows})
        nested = []
        for index, outer_id in enumerate(outer_order):
            nested.append({'outer_id': outer_id,
                           'role': 'development-matched' if index < 5 else 'development-general',
                           'family_id': 'multiclass-logistic/char',
                           'metrics': metrics(0.60)})
        ablation_rows = []
        for model_id in ('binary-logistic', 'gain-ridge', 'multiclass-logistic'):
            for feature_id in ('metadata', 'char-metadata'):
                summary = {}
                for role in ('development-matched', 'development-general'):
                    summary[role] = {
                        'n_splits': 5,
                        'delta_selected': {metric: {'mean': -0.005, 'sample_sd': 0.001,
                                                    'min': -0.01, 'max': 0.0, 'n': 5}
                                           for metric in METRICS},
                        'delta_all': {metric: {'mean': -0.002, 'sample_sd': 0.001,
                                               'min': -0.004, 'max': 0.0, 'n': 5}
                                      for metric in METRICS},
                        'changed_inclusion_count_selected': {'mean': 10.0, 'sample_sd': 2.0,
                                                             'min': 8, 'max': 12, 'n': 5},
                    }
                ablation_rows.append({'control_id': f'{model_id}/{feature_id}-no-title-length',
                                      'parent_family_id': f'{model_id}/{feature_id}',
                                      'model_id': model_id, 'feature_id': feature_id,
                                      'removed_metadata_fields': ['title_length'],
                                      'summary': summary})
        return {
            'schema_version': 1, 'diagnostic_only': False, 'deployable': True,
            'families': families, 'nested_winner': {'outer_results': nested},
            'ablations': ablation_rows,
            'foundation_venue_mean': {outer_id: metrics(0.48)
                                      for outer_id in outer_order},
            'fits': {'expected': {}, 'actual': {}},
            'checks': {}, 'provenance': {},
        }

    def test_tables_paired_and_recommendation(self):
        results = self.fake_results()
        comparison = build_comparison(results, self.config)
        self.assertEqual(len(comparison['tables']['development-matched']['family_rows']), 15)
        self.assertEqual(len(comparison['tables']['development-general']['family_rows']), 15)
        nested = comparison['tables']['development-matched']['nested_winner_row']
        self.assertEqual(nested['family_id'], 'nested-winner')
        for row in comparison['tables']['development-matched']['family_rows']:
            self.assertEqual(set(row['metrics']), set(METRICS))
            self.assertIn('sample_sd', row['metrics']['score'])
        self.assertNotIn('pooled', comparison)
        self.assertTrue(comparison['tables']['development-matched']['paired_vs_all_selected'])
        self.assertTrue(comparison['tables']['development-matched']
                        ['paired_vs_foundation_venue_mean'])
        self.assertTrue(comparison['tables']['development-matched']
                        ['within_feature_comparisons'])
        recommendation = build_recommendation(comparison, results, self.config)
        self.assertTrue(recommendation['deployable'])
        self.assertEqual(recommendation['family_id'], 'multiclass-logistic/char-metadata')
        self.assertEqual(recommendation['development_basis']['matched']['metrics']
                         ['score']['mean'], 0.602)
        self.assertIn('nested_winner_distinction', recommendation)
        self.assertEqual(recommendation['limitations']['final_performance'], 'unmeasured')
        text = render_markdown(comparison, recommendation)
        self.assertIn('Matched geometry', text)
        self.assertIn('No-title-length controls', text)
        self.assertIn('multiclass-logistic/char-metadata', text)

    def test_close_candidates_use_declared_tie_rule(self):
        results = self.fake_results()
        # Make two families tie at the highest matched score, one with an
        # all-selected chosen policy and one with a top-k policy.
        for family in results['families']:
            for row in family['outer_results']:
                if row['role'] == 'development-matched':
                    row['primary_metrics'] = metrics(0.60)
        comparison = build_comparison(results, self.config)
        recommendation = build_recommendation(comparison, results, self.config)
        self.assertIn(recommendation['family_id'],
                      ('binary-logistic/word', 'binary-logistic/char',
                       'binary-logistic/word-char', 'binary-logistic/metadata',
                       'binary-logistic/char-metadata'))
        self.assertIn('within 1e-12', recommendation['rule'])


if __name__ == '__main__':
    unittest.main()
