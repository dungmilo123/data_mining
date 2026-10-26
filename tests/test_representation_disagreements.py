from copy import deepcopy
from types import SimpleNamespace
import unittest

from reading_priority.inclusion_head.policy import apply
from reading_priority.metric import evaluate
from reading_priority.representation_inclusion.classification import classify
from reading_priority.representation_inclusion.config import RepresentationError
from reading_priority.representation_inclusion.disagreements import appearance_summary, disagreement


class RepresentationDisagreementTests(unittest.TestCase):
    def fixture(self):
        ids = list('abcdef')
        truth = dict(zip(ids, [5, 5, 1, 1, 1, 2]))
        gains = [.9, .8, .7, .6, .4, .39]
        probability_a, probability_b = [.1, .2, .8, .7, .1, .9], [.9, .9, .1, .1, .6, .4]
        papers = {i: SimpleNamespace(title='Title ' + i, venue='lics') for i in ids}
        def row(candidate, probability):
            selection = apply(ids, gains, probability)
            return {'candidate': candidate, 'outer_id': 'development-matched-0',
                    'role': 'development-matched', 'ids': ids, 'gain_values_sha256': 'same',
                    'selection': selection,
                    'metrics': evaluate(truth.items(), selection['priority'].items()).__dict__}
        a, b = row('A', probability_a), row('B', probability_b)
        diagnostic_a, diagnostic_b = classify(ids, truth, probability_a), classify(ids, truth, probability_b)
        document = disagreement(b, a, truth, papers, probability_b, gains, diagnostic_b, diagnostic_a)
        return document, (b, a, truth, papers, probability_b, gains, diagnostic_b, diagnostic_a)

    def test_better_auc_and_f1_can_lose_canonical_score_and_worthwhile_recall(self):
        result, _ = self.fixture()
        self.assertTrue(result['classification_score_translation']['classification_improves_but_score_decreases'])
        self.assertEqual(result['categories']['lost_worthwhile'], ['f'])
        self.assertEqual(result['categories']['rating1_added'], ['e'])
        self.assertTrue(result['common_selected_order_invariant'])

    def test_appearance_counts_are_not_unique_paper_counts_and_order_mutation_fails(self):
        result, args = self.fixture()
        summary = appearance_summary([result, deepcopy(result)])
        self.assertEqual(summary['matched']['lost_worthwhile']['appearances'], 2)
        self.assertEqual(summary['matched']['lost_worthwhile']['unique_papers'], 1)
        changed = deepcopy(args[0])
        changed['selection']['selected_ids'].reverse()
        with self.assertRaises(RepresentationError):
            disagreement(changed, *args[1:])
