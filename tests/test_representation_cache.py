from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reading_priority.representation_inclusion.cache import (
    orchestrate_units, supervised_material, validate_probability_payload)
from reading_priority.representation_inclusion.config import RepresentationError
from reading_priority.representation_inclusion.io import write_json as real_write
from reading_priority.splits import fingerprint


class PredictiveMaterialTests(unittest.TestCase):
    def material(self):
        return supervised_material(
            'B', {'id': 'inner', 'train_ids': ['a', 'b'], 'validation_ids': ['c']},
            {'a': 1, 'b': 4},
            {'content': 'vectors', 'adapter': 'classification', 'profile': 'cls'},
            {'gain_identity': 'gain', 'utility_identity': 'accepted'},
            {'identity': 'execution', 'scientific_protocol': {'identity': 'science'}},
            {'files': {'uv.lock': 'main', 'runtimes/specter2/uv.lock': 'isolated'},
             'identity': 'source'})

    def test_every_predictive_dependency_invalidates_exact_material(self):
        original = self.material()
        changed = []
        for field in ('content', 'adapter', 'profile'):
            row = deepcopy(original)
            row['vectors'][field] = 'changed'
            changed.append(row)
        for key in ('main_lock_sha256', 'worker_lock_sha256', 'gain_identity', 'membership_identity'):
            row = deepcopy(original)
            row[key] = 'changed'
            changed.append(row)
        row = deepcopy(original); row['source']['identity'] = 'changed'; changed.append(row)
        row = deepcopy(original); row['training_labels'][0][1] = 5; changed.append(row)
        for row in changed:
            self.assertNotEqual(fingerprint(row), fingerprint(original))
        self.assertNotIn('reporting_labels', original)
        with self.assertRaises(RepresentationError):
            supervised_material('B', {'id': 'p', 'train_ids': ['a'], 'validation_ids': ['b']},
                                {'a': 1, 'b': 5}, {}, {}, {}, {})

    def test_payload_cannot_change_ids_probabilities_or_fit_budget(self):
        material = self.material()
        payload = {'ids': ['c'], 'p_positive': [0.4], 'fits': 1, 'import_identity': None}
        validate_probability_payload(payload, material)
        for key, value in [('ids', ['other']), ('p_positive', [float('nan')]),
                           ('p_positive', [1.1]), ('fits', 2), ('import_identity', 'forged')]:
            with self.assertRaises(RepresentationError):
                validate_probability_payload({**payload, key: value}, material)

    def test_interruption_reuses_only_verified_units_and_changed_source_fails(self):
        material = self.material()
        second = {**material, 'partition_id': 'inner-2'}
        payload = {'ids': ['c'], 'p_positive': [0.4], 'fits': 1, 'import_identity': None}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'artifacts/change10/run-v1'
            def write(path, document, run):
                return real_write(path, document, run, root=root)
            with patch('reading_priority.representation_inclusion.cache.write_json', write):
                stopped = orchestrate_units(run, [material, second], lambda _: payload, stop_after=1)
                self.assertEqual(stopped['fresh_fits'], 1)
                first = (run / 'predictions/B/inner.json').read_bytes()
                calls = []
                def compute(row):
                    calls.append(row['partition_id'])
                    return payload
                completed = orchestrate_units(run, [material, second], compute)
                self.assertEqual(calls, ['inner-2'])
                self.assertEqual(completed['fresh_fits'], 1)
                self.assertEqual((run / 'predictions/B/inner.json').read_bytes(), first)
                replay = orchestrate_units(run, [material, second], lambda _: self.fail('unexpected fit'))
                self.assertEqual(replay['identity'], completed['identity'])
                changed = deepcopy(material)
                changed['source']['identity'] = 'changed'
                with self.assertRaises(RepresentationError):
                    orchestrate_units(run, [changed], lambda _: self.fail('stale cache must fail before fitting'))

    def test_declared_120_fit_budget_is_checked_before_any_unit_work(self):
        material = self.material()
        for candidate, count in [('B', 121), ('A', 41)]:
            materials = [{**material, 'candidate': candidate, 'partition_id': f'unit-{i}'}
                         for i in range(count)]
            with self.assertRaisesRegex(RepresentationError, 'budget'):
                orchestrate_units(Path('/unused'), materials, lambda _: self.fail('budget must fail before fitting'))
