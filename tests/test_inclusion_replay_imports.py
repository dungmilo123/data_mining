from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from reading_priority.inclusion_head.config import InclusionError, MODEL
from reading_priority.inclusion_head.imports import load_unit, validate_unit
from reading_priority.inclusion_head.predictions import (cached_unit, imported_payload,
                                                         unit_material)
from reading_priority.inclusion_head.replay import (INCUMBENT_RUN, exact_saved_replay,
                                                    saved_bundle)
from reading_priority.splits import fingerprint


class IncumbentReplayTests(unittest.TestCase):
    def test_saved_utility_replay_matches_accepted_bytes(self):
        predictions = __import__('json').loads(
            (INCUMBENT_RUN / 'submission/predictions.json').read_text())
        payload, document = exact_saved_replay(
            predictions, (INCUMBENT_RUN / 'submission/submission.csv').read_bytes())
        self.assertTrue(document['passed'])
        self.assertEqual(document['selected_ids'].__len__(), 418)
        self.assertEqual(document['csv_sha256'],
                         '85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec')
        self.assertEqual(payload, (INCUMBENT_RUN / 'submission/submission.csv').read_bytes())

    def test_tampered_gain_probability_and_mask_fail(self):
        predictions = __import__('json').loads(
            (INCUMBENT_RUN / 'submission/predictions.json').read_text())
        csv_bytes = (INCUMBENT_RUN / 'submission/submission.csv').read_bytes()
        identity = fingerprint(predictions['utilities'])
        tampered = deepcopy(predictions)
        first = tampered['prediction_ids'][0]
        tampered['utilities']['expected_gain'][first] += 1e-6
        with self.assertRaisesRegex(InclusionError, 'discrepancy'):
            exact_saved_replay(tampered, csv_bytes,
                               expected_utilities_identity=identity)
        tampered = deepcopy(predictions)
        tampered['utilities']['p_positive'][first] = 1.0 - tampered['utilities']['p_positive'][first]
        with self.assertRaisesRegex(InclusionError, 'discrepancy'):
            exact_saved_replay(tampered, csv_bytes,
                               expected_utilities_identity=identity)
        tampered = deepcopy(predictions)
        tampered['selected_ids'] = tampered['selected_ids'][:-1]
        with self.assertRaisesRegex(InclusionError, 'discrepancy'):
            exact_saved_replay(tampered, csv_bytes,
                               expected_utilities_identity=identity)

    def test_saved_bundle_rejects_wrong_ids(self):
        predictions = __import__('json').loads(
            (INCUMBENT_RUN / 'submission/predictions.json').read_text())
        tampered = deepcopy(predictions)
        tampered['prediction_ids'] = tampered['prediction_ids'][:-1]
        with self.assertRaises(InclusionError):
            saved_bundle(tampered)


class Change08ImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from reading_priority.inclusion_head.config import load_config
        from reading_priority.inclusion_head.references import verify_incumbent_bundle
        config, _ = load_config(Path('experiments/inclusion.json'))
        cls.config = config
        cls.accepted, _, _ = verify_incumbent_bundle(config)
        cls.context = cls.accepted['context']
        cls.partition = next(p for p in cls.context.inner['partitions']
                             if p['id'] == 'development-matched-0-inner-0')
        cls.labels = cls.context.guard.labels_for(cls.partition['train_ids'])
        index = __import__('json').loads(Path(
            'artifacts/change08/main-v2/predictions/index.json').read_text())
        cls.unit = next(u for u in index['units']
                        if u['partition_id'] == cls.partition['id'])
        cls.document = __import__('json').loads(Path(
            'artifacts/change08/main-v2', cls.unit['path']).read_text())

    def test_exact_import_and_candidate_a_native_probabilities(self):
        loaded = load_unit(self.unit, self.accepted)
        self.assertEqual(tuple(loaded['ids']), tuple(self.partition['validation_ids']))
        payload = imported_payload(loaded, {'family': 'A'})
        self.assertEqual(payload['p_positive'], payload['native_probability'])
        self.assertIsNone(payload['calibration'])
        self.assertEqual(payload['fit_counts']['base_fits'], 0)
        self.assertEqual(payload['import_identity'], loaded['inclusion_identity'])

    def test_reserved_final_ids_are_rejected_before_lookup(self):
        from reading_priority.semantic import SemanticError, development_records
        reserved = sorted(self.context.reserved)[0]
        with self.assertRaises(SemanticError):
            development_records(self.context, [reserved])

    def test_changed_training_labels_gain_and_settings_are_rejected(self):
        changed = deepcopy(self.document)
        changed['material']['training_labels'][0][1] = 5
        changed['material_sha256'] = fingerprint(changed['material'])
        with self.assertRaisesRegex(InclusionError, 'training labels'):
            validate_unit(changed, self.partition, self.labels)
        changed = deepcopy(self.document)
        changed['prediction']['info']['gain']['parameters']['alpha'] = 2
        changed['payload_sha256'] = fingerprint(changed['prediction'])
        with self.assertRaisesRegex(InclusionError, 'gain tuple'):
            validate_unit(changed, self.partition, self.labels)
        changed = deepcopy(self.document)
        changed['prediction']['info']['inclusion']['C'] = 2
        changed['payload_sha256'] = fingerprint(changed['prediction'])
        with self.assertRaisesRegex(InclusionError, 'native inclusion'):
            validate_unit(changed, self.partition, self.labels)


class ReferenceHashTests(unittest.TestCase):
    def test_tampered_reference_and_split_hashes_fail_before_fitting(self):
        from reading_priority.data import ROOT
        from reading_priority.inclusion_head.config import protocol_defaults
        from reading_priority.inclusion_head.references import (check_hash,
                                                                verify_change08_index)
        config = deepcopy(protocol_defaults())
        config['references']['change08_utility_index']['sha256'] = '0' * 64
        with self.assertRaisesRegex(InclusionError, 'checksum drift'):
            verify_change08_index(config)
        with self.assertRaisesRegex(InclusionError, 'checksum drift'):
            check_hash(ROOT / 'artifacts/change01/splits.json', '0' * 64)


class MaterialInvalidationTests(unittest.TestCase):
    def material(self):
        from types import SimpleNamespace
        protocol = {'identity': 'protocol'}
        row = {'id': 'B:C1:r1', 'family': 'B', 'parameters': {'C': 1},
               'calibration': 'platt-grouped-3fold'}
        partition = {'id': 'p', 'train_ids': ['a'], 'validation_ids': ['b']}
        labels = {'a': 2}
        store = SimpleNamespace(identity='vector', payload_identity={
            'encoders': [{'encoder': 'bge', 'payload_sha256': 'a' * 64}]})
        gain_unit = {'path': 'gain.json', 'sha256': '1' * 64,
                     'utility_identity': 'u', 'gain_identity': 'g',
                     'inclusion_identity': 'i'}
        folds = {'identity': 'folds', 'folds': []}
        source = {'source_fingerprint': 's', 'lock_sha256': 'l'}
        return unit_material(protocol, row, partition, labels, store, gain_unit,
                             folds, source)

    def test_every_dependency_changes_the_material_identity(self):
        base = self.material()
        identity = fingerprint(base)
        mutations = []
        changed = deepcopy(base); changed['vectors']['payload']['encoders'][0]['payload_sha256'] = 'b' * 64
        mutations.append(changed)
        changed = deepcopy(base); changed['training_labels'][0][1] = 3
        mutations.append(changed)
        changed = deepcopy(base); changed['gain_unit']['gain_identity'] = 'other'
        mutations.append(changed)
        changed = deepcopy(base); changed['candidate']['parameters']['C'] = 2
        mutations.append(changed)
        changed = deepcopy(base); changed['calibration_folds']['identity'] = 'other'
        mutations.append(changed)
        changed = deepcopy(base); changed['source']['source_fingerprint'] = 'other'
        mutations.append(changed)
        changed = deepcopy(base); changed['source']['lock_sha256'] = 'other'
        mutations.append(changed)
        for changed in mutations:
            self.assertNotEqual(fingerprint(changed), identity)

    def test_incompatible_cache_unit_is_rejected(self):
        base = self.material()
        document = {'material': base, 'material_sha256': fingerprint(base),
                    'payload': {'ids': ['b'], 'p_positive': [0.5], 'raw_scores': [0.5],
                                'fit_counts': {'base_fits': 4}},
                    'payload_sha256': fingerprint({'ids': ['b'], 'p_positive': [0.5],
                                                   'raw_scores': [0.5],
                                                   'fit_counts': {'base_fits': 4}}),
                    'protocol_identity': 'protocol'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'unit.json'
            path.write_text(__import__('json').dumps(document))
            self.assertIsNotNone(cached_unit(path, base))
            changed = deepcopy(base)
            changed['source']['lock_sha256'] = 'other'
            with self.assertRaisesRegex(InclusionError, 'incompatible'):
                cached_unit(path, changed)


if __name__ == '__main__':
    unittest.main()
