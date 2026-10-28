from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from reading_priority.data import Paper, sha256
from reading_priority.splits import fingerprint
from reading_priority.validation_reliability.references import (
    DEVELOPMENT_IDENTITY, SUBMISSION_IDENTITY, DevelopmentScope, ReferenceError,
    check_hash, compare_overlap, portable_bridge, verify_references, verify_unit_population)


class ReliabilityReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = verify_references()

    def test_complete_read_only_bridge_and_authoritative_phase_sources(self):
        receipt = self.bundle.receipt
        self.assertTrue(receipt['passed'])
        self.assertEqual(len(self.bundle.scope.ids), 2196)
        self.assertEqual(len(self.bundle.scope.reserved_ids), 298)
        self.assertEqual(len(self.bundle.test), 596)
        self.assertEqual(len(self.bundle.historical_units), 40)
        self.assertEqual(receipt['development_bge_identity'], DEVELOPMENT_IDENTITY)
        self.assertEqual(receipt['submission_bge']['identity'], SUBMISSION_IDENTITY)
        self.assertEqual(receipt['overlap']['rows'], 2196)
        self.assertLessEqual(receipt['overlap']['max_absolute_difference'], 1e-6)
        self.assertEqual(receipt['overlap']['authoritative_supervised_source'], 'development cache only')
        self.assertEqual(receipt['model_fits'], 0)
        self.assertEqual(receipt['encodes'], 0)
        self.assertEqual(receipt['new_final_evaluations'], 0)
        material = {k: v for k, v in receipt.items() if k != 'identity'}
        self.assertEqual(receipt['identity'], fingerprint(material))
        self.assertEqual(receipt, json.loads(json.dumps(receipt, allow_nan=False)))
        self.assertFalse(self.bundle.test_vectors.flags.writeable)
        ids = self.bundle.scope.ids[:2]
        expected = self.bundle.development_store.lookup('bge', self.bundle.scope.records(ids))
        np.testing.assert_array_equal(self.bundle.vectors_for(ids), expected)
        bridge = receipt['accepted_bridge']
        self.assertEqual(bridge['identity'], fingerprint({k: v for k, v in bridge.items() if k != 'identity'}))

    def test_relocation_canonicalizes_before_hashing_without_changing_asset_identities(self):
        portable, local = [], []
        for root in (Path('/checkout/original'), Path('/relocated/clean')):
            legacy = {'path': str(root / 'artifacts/accepted/index.json'),
                      'nested': [{'path': str(root / 'datasets/train.csv'), 'sha256': 'asset-content'}],
                      'gain_identity': 'exact-gain-content', 'ids': ['1000', '999'],
                      'title_fingerprints': [('1000', 'exact-title-content')]}
            legacy['identity'] = fingerprint(legacy)
            local.append(legacy['identity'])
            with patch('reading_priority.inclusion_head.references.ROOT', root):
                portable.append(portable_bridge(legacy))
            self.assertEqual(legacy['path'], str(root / 'artifacts/accepted/index.json'))
            self.assertIsInstance(legacy['title_fingerprints'][0], tuple)
        self.assertNotEqual(local[0], local[1])
        self.assertEqual(portable[0], portable[1])
        self.assertEqual(portable[0]['gain_identity'], 'exact-gain-content')
        self.assertEqual(portable[0]['nested'][0]['sha256'], 'asset-content')
        self.assertEqual(portable[0]['path'], 'artifacts/accepted/index.json')
        self.assertEqual(portable[0], json.loads(json.dumps(portable[0])))
        changed = deepcopy(legacy)
        changed['nested'][0]['sha256'] = 'tampered'
        with self.assertRaisesRegex(ReferenceError, 'before canonicalization'):
            portable_bridge(changed)

    def test_missing_modified_and_wrong_registered_hash_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reference.json'
            path.write_bytes(b'accepted\n')
            digest = sha256(path)
            check_hash(path, digest)
            for changed in (b'changed\n', b'accepted\r\n'):
                path.write_bytes(changed)
                with self.assertRaisesRegex(ReferenceError, 'checksum'):
                    check_hash(path, digest)
            path.unlink()
            with self.assertRaisesRegex(ReferenceError, 'missing'):
                check_hash(path, digest)
        with patch('reading_priority.validation_reliability.references.REFERENCE_HASHES', {
                'artifacts/change01/splits.json': '0' * 64}):
            with self.assertRaisesRegex(ReferenceError, 'checksum'):
                verify_references()

    def test_missing_extra_and_misaligned_units_fail(self):
        units = self.bundle.historical_units
        outer = [u['partition'] for u in units.values() if '-inner-' not in u['partition']['id']]
        inner = [u['partition'] for u in units.values() if '-inner-' in u['partition']['id']]
        context = Mock(manifest={'partitions': outer}, inner={'partitions': inner})
        verify_unit_population(context, units)
        missing = dict(units)
        missing.pop(next(iter(missing)))
        extra = {**units, 'unknown': next(iter(units.values()))}
        changed = deepcopy(units)
        first = next(iter(changed.values()))
        first['ids'] = tuple(reversed(first['ids']))
        for bad in (missing, extra, changed):
            with self.assertRaises(ReferenceError):
                verify_unit_population(context, bad)

    def test_tolerance_check_never_collapses_exact_payload_identities(self):
        left = np.zeros((2, 768), dtype=np.float32)
        right = left.copy()
        right[0, 0] = 1e-7
        receipt = compare_overlap(left, right, ('a', 'b'))
        self.assertNotEqual(receipt['development_payload_sha256'], receipt['submission_payload_sha256'])
        right[0, 0] = 1e-3
        with self.assertRaisesRegex(ReferenceError, 'overlap'):
            compare_overlap(left, right, ('a', 'b'))
        for bad in (right[:1], np.full_like(left, np.nan)):
            with self.assertRaises(ReferenceError):
                compare_overlap(left, bad, ('a', 'b'))

    def test_reserved_and_test_requests_stop_before_sentinel_lookup(self):
        guard, store = Mock(), Mock()
        for identity in (next(iter(self.bundle.scope.reserved_ids)), self.bundle.test[0].id, 'unknown'):
            ids = [self.bundle.scope.ids[0], identity]
            with self.assertRaises(ReferenceError):
                self.bundle.scope.labels_for(ids, guard)
            with self.assertRaises(ReferenceError):
                self.bundle.scope.vectors_for(ids, store)
        guard.labels_for.assert_not_called()
        store.lookup.assert_not_called()

    def test_reserved_title_alias_and_duplicate_identity_fail(self):
        paper = Paper('a', 'Allowed paper', 'cav', 2020, '', '')
        for papers in ((replace(paper, title='RESERVED, Title!'),),
                       (replace(paper, id='reserved'),), (paper, paper)):
            with self.assertRaises(ReferenceError):
                DevelopmentScope(papers, frozenset({'reserved'}), frozenset({'reserved title'}))


if __name__ == '__main__':
    unittest.main()
