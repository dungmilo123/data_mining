from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from reading_priority.inclusion_head.config import (FAMILIES, InclusionError,
                                                    REGISTRY_BY_ID, protocol_defaults)
from reading_priority.inclusion_head.tuning import (choose, derive_deployment,
                                                    inner_choices, tune, verified_choices)
from reading_priority.splits import fingerprint


DEFAULTS = {'A': 'A', 'C': 'C:C0.01', 'D': 'D:C0.1:g1', 'E': 'E'}


def stats(ids):
    return {identity: {'mean_score': 0.5, 'mean_fraction': 0.7} for identity in ids}


def deployment_stats(ids):
    result = stats(ids)
    for identity in DEFAULTS.values():
        result.setdefault(identity, {'mean_score': 0.5, 'mean_fraction': 0.7})
    return result


def winners_for(family, winner):
    return winner if family == 'B' else DEFAULTS[family]


class InnerChoiceTests(unittest.TestCase):
    def test_tie_preferences(self):
        ids = ['B:C1:r1', 'B:C1:r5']
        values = stats(ids)
        self.assertEqual(choose(values, 'B'), 'B:C1:r1')
        values = stats(['B:C0.1:r1', 'B:C1:r1'])
        self.assertEqual(choose(values, 'B'), 'B:C0.1:r1')
        values = stats(['D:C1:g1', 'D:C1:g2'])
        self.assertEqual(choose(values, 'D'), 'D:C1:g1')
        values = stats(['D:C1:g1', 'D:C10:g1'])
        self.assertEqual(choose(values, 'D'), 'D:C1:g1')
        values = stats(['C:C0.1', 'C:C0.01'])
        self.assertEqual(choose(values, 'C'), 'C:C0.01')
        with self.assertRaises(InclusionError):
            choose({}, 'B')

    def test_modal_deployment_ignores_outer_fields(self):
        ids = ['B:C0.1:r1', 'B:C1:r1']
        choices = []
        for index, winner in enumerate((ids[0], ids[0], ids[0], ids[1], ids[1])):
            values = deployment_stats(ids)
            values[ids[0]]['mean_score'] = 0.6
            values[ids[1]]['mean_score'] = 0.61
            choices.append({
                'outer_id': f'm{index}', 'role': 'development-matched',
                'stats': values,
                'winners': {family: winners_for(family, winner)
                            for family in FAMILIES},
            })
        deployment = derive_deployment(choices)
        self.assertEqual(deployment['B']['config_id'], ids[0])
        changed = deepcopy(choices)
        for row in changed:
            row['outer_metrics'] = {'score': -999}
            row['public_score'] = 1
            row['final_score'] = 1
        self.assertEqual(derive_deployment(changed), deployment)
        with self.assertRaises(InclusionError):
            derive_deployment(choices[:-1])

    def test_inner_choices_never_request_outer_labels(self):
        requested = []
        outer_ids = {'outer-1', 'outer-2'}
        papers = tuple(SimpleNamespace(id=identity, title=f'title-{identity}')
                       for identity in ('a', 'b', 'c', 'd', 'e', 'f'))
        guard = SimpleNamespace(labels_for=lambda ids: (
            requested.extend(ids) or {identity: 2 for identity in ids}))
        inner = [{'id': f'inner-{index}', 'parent_outer_id': 'outer',
                  'train_ids': ['a', 'b'], 'validation_ids': ['c', 'd']}
                 for index in range(3)]
        outer = {'id': 'outer', 'role': 'development-matched',
                 'validation_ids': sorted(outer_ids)}
        context = SimpleNamespace(inner={'partitions': inner},
                                  manifest={'partitions': [outer]},
                                  papers=papers, guard=guard)
        gain_units = {partition['id']: {'gain_identity': 'gain'} for partition in inner}
        def fake_scores(run, index, protocol, partition_id, gain_unit, context):
            context.guard.labels_for(['c', 'd'])
            return {identity: {'metrics': {'score': 0.5, 'selection_fraction': 0.7},
                               'selected_ids': []}
                    for identity in REGISTRY_BY_ID}
        with patch('reading_priority.inclusion_head.tuning._inclusion_scores',
                   side_effect=fake_scores):
            result = inner_choices(Path('run'), {}, {}, context, gain_units, outer)
        self.assertEqual(len(result['winners']), 5)
        self.assertFalse(set(requested) & outer_ids)

    def test_choices_cannot_follow_outer_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'comparison.json').write_text('{}')
            with patch('reading_priority.inclusion_head.tuning.require_replay',
                       return_value=({}, {})), \
                 patch('reading_priority.inclusion_head.tuning.development_context',
                       side_effect=AssertionError('must gate before truth')):
                with self.assertRaisesRegex(InclusionError, 'after outer comparison'):
                    tune(protocol_defaults(), 'unused', run)

    def test_seal_tampering_is_rejected(self):
        ids = ['B:C0.1:r1', 'B:C1:r1']
        choices = []
        for index, winner in enumerate((ids[0], ids[0], ids[0], ids[1], ids[1])):
            values = deployment_stats(ids)
            values[ids[0]]['mean_score'] = 0.6
            values[ids[1]]['mean_score'] = 0.61
            choices.append({'outer_id': f'm{index}', 'role': 'development-matched',
                            'stats': values,
                            'winners': {family: winners_for(family, winner)
                                        for family in FAMILIES}})
        document = {'protocol_identity': 'p', 'inclusion_index_identity': 'u',
                    'choices': choices, 'deployment': derive_deployment(choices),
                    'outer_labels_read': False}
        document['identity'] = fingerprint(document)
        changed = deepcopy(document)
        changed['outer_labels_read'] = True
        with patch('reading_priority.inclusion_head.tuning.read_json',
                   return_value=changed):
            with self.assertRaisesRegex(InclusionError, 'seal'):
                verified_choices(Path('run'), {'identity': 'p'}, {'identity': 'u'})


if __name__ == '__main__':
    unittest.main()
