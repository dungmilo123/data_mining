from copy import deepcopy
import unittest

from reading_priority.representation_inclusion.config import RepresentationError, protocol_defaults
from reading_priority.representation_inclusion.selection import build_choices, preference


class RepresentationChoiceTests(unittest.TestCase):
    def fixture(self):
        inners = {outer: [f'{outer}-inner-{i}' for i in range(3)]
                  for outer in protocol_defaults()['outer_order']}
        rows = [{'candidate': c, 'partition_id': inner, 'metrics': {'score': 0.6 + d}}
                for outer in inners for inner in inners[outer]
                for c, d in [('A', 0), ('B', 0.0009), ('C', 0.004)]]
        return rows, inners

    def test_near_ties_simplicity_and_full_iterated_preference(self):
        self.assertEqual(preference({'A': 0.6, 'B': 0.6009}), ['A', 'B'])
        self.assertEqual(preference({'A': 0.6, 'B': 0.6009, 'C': 0.604}), ['C', 'A', 'B'])
        rows, inners = self.fixture()
        choices = build_choices('science', rows, inners, ['A', 'B', 'C'])
        self.assertEqual(set(choices['outer_winners'].values()), {'C'})
        self.assertEqual(choices['deployment_preference'], ['C', 'A', 'B'])

    def test_missing_inner_cannot_silently_make_a_candidate_infeasible(self):
        rows, inners = self.fixture()
        with self.assertRaisesRegex(RepresentationError, 'missing'):
            build_choices('science', rows[:-1], inners, ['A', 'B', 'C'])
        feasible_rows = [r for r in rows if r['candidate'] != 'C']
        self.assertEqual(build_choices('science', feasible_rows, inners, ['A', 'B'])[
            'deployment_preference'], ['A', 'B'])

    def test_each_outer_choice_depends_only_on_its_own_three_inner_results(self):
        rows, inners = self.fixture()
        first = build_choices('science', rows, inners, ['A', 'B', 'C'])
        own_outer = protocol_defaults()['outer_order'][0]
        own_inners = set(inners[own_outer])
        changed = deepcopy(rows)
        # Other development folds may overlap this outer's reporting population;
        # their changed evidence may affect deployment preference, not its own
        # choice when the three allowed inner results are held fixed.
        for row in changed:
            if row['partition_id'] not in own_inners:
                row['metrics']['score'] = 0.9 if row['candidate'] == 'A' else 0.1
        second = build_choices('science', changed, inners, ['A', 'B', 'C'])
        self.assertEqual(first['outer_winners'][own_outer], second['outer_winners'][own_outer])
        self.assertEqual(first['outer_inner_means'][own_outer], second['outer_inner_means'][own_outer])
        self.assertNotEqual(first['deployment_preference'], second['deployment_preference'])
