from copy import deepcopy
from types import SimpleNamespace
import unittest

from reading_priority.representation_inclusion.comparison import score_fold, summarize_stream
from reading_priority.representation_inclusion.config import RepresentationError, protocol_defaults
from tests.reference_metric import reference


class CanonicalRepresentationComparisonTests(unittest.TestCase):
    def fixture(self):
        ids = [str(i) for i in range(298)]
        truth = {i: 1 + n % 5 for n, i in enumerate(ids)}
        papers = {i: SimpleNamespace(venue='cav' if n % 2 else 'lics') for n, i in enumerate(ids)}
        payload = {'ids': ids, 'p_positive': [0.5] * 298}
        gain = [n / 298 for n in range(298)]
        rows = []
        for outer in protocol_defaults()['outer_order']:
            partition = {'id': outer, 'role': 'development-matched' if 'matched' in outer else 'development-general',
                         'validation_ids': ids}
            rows.append(score_fold('A', partition, payload, gain, truth, papers))
        return rows, truth

    def test_canonical_reference_full_denominator_count_and_common_order(self):
        rows, truth = self.fixture()
        row = rows[0]
        expected = reference(list(truth.items()), list(row['selection']['priority'].items()))
        self.assertEqual(row['metrics']['n_selected'], 209)
        for field in ('q', 'r', 'score'):
            self.assertAlmostEqual(row['metrics'][field], expected[field], places=12)
        self.assertEqual(row['rates']['overall']['worthwhile'], sum(v > 1 for v in truth.values()))
        self.assertTrue(summarize_stream(rows, rows)['matched']['common_selected_order_invariant'])

    def test_incomplete_alignment_gain_and_order_mutations_fail(self):
        rows, _ = self.fixture()
        with self.assertRaises(RepresentationError):
            summarize_stream(rows[:-1], rows)
        for mutation in ('gain', 'ids', 'order'):
            changed = deepcopy(rows)
            if mutation == 'gain':
                changed[0]['gain_values_sha256'] = 'changed'
            elif mutation == 'ids':
                changed[0]['ids'].reverse()
            else:
                changed[0]['selection']['selected_ids'].reverse()
            with self.assertRaises(RepresentationError):
                summarize_stream(changed, rows)
