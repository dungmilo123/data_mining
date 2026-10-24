from types import SimpleNamespace
import unittest

from reading_priority.enriched_pilot.analysis import (
    _aggregate_group, _classify, _split_analysis)
from reading_priority.enriched_pilot.config import load_config
from reading_priority.metric import evaluate


class EnrichedAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.config, _ = load_config('experiments/enriched_pilot.json')
        self.labels = {
            'a': 1, 'b': 2, 'c': 3, 'd': 4, 'e': 5,
            'f': 1, 'g': 2, 'h': 3, 'i': 4, 'j': 5}
        self.papers = {
            identity: SimpleNamespace(
                id=identity, title=f'Paper {identity}', usable_abstract=index < 5,
                venue=('lics' if index < 5 else 'cav'))
            for index, identity in enumerate(self.labels)}
        self.context = SimpleNamespace(guard=SimpleNamespace(
            labels_for=lambda ids: {identity: self.labels[identity]
                                    for identity in ids}))
        self.pool = SimpleNamespace(by_id=lambda: self.papers)

    def _entry(self, selected):
        ids = list(self.labels)
        priority = {identity: (len(selected) - selected.index(identity)
                               if identity in selected else 0)
                    for identity in ids}
        ordered = sorted((identity for identity in ids if priority[identity] > 0),
                         key=lambda identity: (-priority[identity], identity))
        metrics = evaluate(self.labels.items(), priority.items()).__dict__.copy()
        return {
            'prediction': {'ids': ids},
            'policy': {
                'priority': [list(pair) for pair in sorted(priority.items())],
                'selected_ids': ordered,
            },
            'metrics': metrics,
        }

    def test_split_analysis_retains_whole_split_metric_and_groups(self):
        title = self._entry(['a', 'b', 'c', 'd', 'e'])
        enriched = self._entry(['b', 'c', 'd', 'e', 'f'])
        row = {
            'outer_id': 'development-matched-0',
            'role': 'development-matched',
            'configs': {'title_bge': title, 'enriched_bge': enriched,
                        'enriched_tfidf_ridge': title},
        }
        result = _split_analysis(self.context, self.pool, row, 'enriched_bge')
        self.assertEqual(result['metrics']['n_selected'], 5)
        self.assertAlmostEqual(result['metrics']['score'], result['score'])
        self.assertEqual(result['groups']['abstract_usable']['n'], 5)
        self.assertEqual(result['groups']['abstract_fallback']['n'], 5)
        self.assertEqual(result['groups']['venue_lics']['n'], 5)
        self.assertEqual(result['groups']['venue_cav']['n'], 5)
        self.assertEqual(result['groups']['abstract_usable']['n_worthwhile_selected'], 4)
        self.assertEqual(result['groups']['abstract_fallback']['n_label1'], 1)

    def test_group_aggregation_uses_counts_not_average_rates(self):
        rows = [
            {'n': 2, 'n_selected': 1, 'n_worthwhile': 1, 'n_worthwhile_selected': 1,
             'n_label1': 1, 'n_label1_selected': 1, 'n_label2': 1, 'n_label2_excluded': 0,
             'n_label3': 0, 'n_label3_excluded': 0, 'n_label23': 1,
             'n_label23_excluded': 0, 'n_label4': 0, 'n_label4_selected': 0,
             'n_label5': 0, 'n_label5_selected': 0, 'n_label45': 0,
             'n_label45_selected': 0, 'selected_gain_sum': 1.0,
             'q_contribution': 0.5, 'q_share': 0.5},
            {'n': 2, 'n_selected': 0, 'n_worthwhile': 1, 'n_worthwhile_selected': 0,
             'n_label1': 0, 'n_label1_selected': 0, 'n_label2': 1, 'n_label2_excluded': 1,
             'n_label3': 0, 'n_label3_excluded': 0, 'n_label23': 1,
             'n_label23_excluded': 1, 'n_label4': 0, 'n_label4_selected': 0,
             'n_label5': 0, 'n_label5_selected': 0, 'n_label45': 0,
             'n_label45_selected': 0, 'selected_gain_sum': 0.0,
             'q_contribution': 0.0, 'q_share': 0.0},
        ]
        result = _aggregate_group(rows)
        self.assertEqual(result['n'], 4)
        self.assertEqual(result['n_selected'], 1)
        self.assertAlmostEqual(result['selection_rate'], 0.25)
        self.assertAlmostEqual(result['worthwhile_recall'], 0.5)
        self.assertAlmostEqual(result['label1_inclusion_rate'], 1.0)
        self.assertAlmostEqual(result['label2_exclusion_rate'], 0.5)
        self.assertAlmostEqual(result['q_contribution_mean'], 0.25)

    def test_classification_thresholds_are_predeclared(self):
        rules = self.config['decision_rules']

        def stats(mean, positive, negative=0):
            return {
                'score': {'mean': mean, 'positive_folds': positive,
                          'negative_folds': negative},
                'q': {'mean': 0.01}, 'r': {'mean': 0.0},
            }
        promising = _classify({'matched': stats(0.02, 4),
                               'general': stats(0.0, 3)}, rules)
        self.assertEqual(promising['classification'], 'promising')
        inconclusive = _classify({'matched': stats(0.005, 3),
                                  'general': stats(0.0, 3)}, rules)
        self.assertEqual(inconclusive['classification'], 'inconclusive')
        negative = _classify({'matched': stats(-0.01, 0, 4),
                              'general': stats(0.0, 3)}, rules)
        self.assertEqual(negative['classification'], 'negative')
