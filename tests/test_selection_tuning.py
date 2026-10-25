"""Inner-only deterministic selection and deployment derivation contracts."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reading_priority.selection_optimization.config import REFERENCE_ID, SelectionError, protocol_defaults
from reading_priority.selection_optimization.tuning import choose, derive_deployment, tune, verified_choices
from reading_priority.splits import fingerprint


F = 'fixed:blend-0.75:0.68'
S = 'fixed:raw-gain:0.68'
A = 'adaptive:blend-0.75:1.00'


def stats(ids=(REFERENCE_ID, F, S, A)):
    return {i: {'mean_score': .5, 'mean_fraction': .7} for i in ids}


class InnerChoiceTests(unittest.TestCase):
    def test_score_tolerance_reference_complexity_fraction_and_id(self):
        values = stats()
        values[S]['mean_score'] += 5e-13
        self.assertEqual(choose(values, 'global'), REFERENCE_ID)
        values[S]['mean_score'] += 2e-12
        self.assertEqual(choose(values, 'global'), S)
        values = stats((F, S, A))
        self.assertEqual(choose(values, 'global'), F)
        values = stats(('fixed:blend-0.75:0.68', 'fixed:blend-0.75:0.72'))
        values['fixed:blend-0.75:0.72']['mean_fraction'] = .72
        self.assertEqual(choose(values, 'F'), 'fixed:blend-0.75:0.72')

    def test_modal_tie_uses_all_matched_inner_scores_not_reporting(self):
        choices = []
        for j, winner in enumerate((F, F, REFERENCE_ID, REFERENCE_ID, S)):
            values = stats()
            values[F]['mean_score'] = .6
            choices.append({'outer_id': f'm{j}', 'role': 'development-matched',
                            'stats': values, 'winners': {'F': winner if winner != S else F,
                                                        'S': winner, 'A': A, 'global': winner}})
        deployment = derive_deployment(choices)
        self.assertEqual(deployment['S']['policy_id'], F)
        general = {'outer_id': 'g', 'role': 'development-general',
                   'stats': {A: {'mean_score': 999}}, 'outer_metrics': {'score': 1000}}
        changed = deepcopy(choices)
        for row in changed:
            row['outer_metrics'] = {'score': -999}
            row['public_score'] = 1
            row['final_score'] = 1
        self.assertEqual(derive_deployment(changed + [general]), deployment)
        with self.assertRaises(SelectionError):
            derive_deployment(choices[:-1])

    def test_choices_cannot_follow_outer_comparison_and_altered_seal_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'comparison.json').write_text('{}')
            with patch('reading_priority.selection_optimization.tuning.require_replay',
                       return_value=({}, {})), \
                 patch('reading_priority.selection_optimization.tuning.development_context',
                       side_effect=AssertionError('must gate before truth')):
                with self.assertRaisesRegex(SelectionError, 'after outer comparison'):
                    tune(protocol_defaults(), 'unused', run)
        document = {'protocol_identity': 'p', 'prediction_identity': 'u', 'choices': []}
        document['identity'] = fingerprint(document)
        document['choices'].append({'changed': True})
        with patch('reading_priority.selection_optimization.tuning.read_json', return_value=document):
            with self.assertRaisesRegex(SelectionError, 'seal'):
                verified_choices(Path('unused'), {'identity': 'p'}, {'identity': 'u'})


if __name__ == '__main__':
    unittest.main()
