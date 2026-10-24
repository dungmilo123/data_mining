import tempfile
from pathlib import Path
import unittest

import numpy as np

from reading_priority.embeddings import vector_payload_sha256, validate_vectors
from reading_priority.finalization.config import FinalizationError
from reading_priority.finalization.vectors import (PhasePool,
                                                   extract_finalization_vectors,
                                                   load_finalization_vectors)


class FakeEncoder:
    def __init__(self, fail_second=False):
        self.calls = 0
        self.fail_second = fail_second

    def encode(self, titles, ids):
        self.calls += 1
        if self.fail_second and self.calls == 2:
            raise RuntimeError('simulated interruption')
        rows = []
        for title in titles:
            seed = sum(ord(character) for character in title) + len(title)
            values = np.random.default_rng(seed).normal(size=768).astype(np.float32)
            values /= np.linalg.norm(values)
            rows.append(values)
        matrix = np.stack(rows).astype(np.float32)
        return validate_vectors(matrix, ids)


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.titles = tuple(sorted(((str(index), f'Title {index}')
                                    for index in range(300)), key=lambda pair: pair[0]))
        self.fit_ids = frozenset(identity for identity, _ in self.titles[:250])
        self.predict_ids = frozenset(identity for identity, _ in self.titles[250:])
        self.pool = PhasePool('confirmation', self.titles, 'decision-seal',
                              self.fit_ids, self.predict_ids)
        self.material = {'phase': 'confirmation', 'gate_identity': 'decision-seal',
                         'population': self.pool.population_fingerprint,
                         'encoders': ['bge']}

    def test_extract_resume_and_interruption(self):
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory) / 'index.json'
            failing = FakeEncoder(fail_second=True)
            with self.assertRaises(RuntimeError):
                extract_finalization_vectors(self.pool, self.material, index,
                                             lambda name: failing, ['bge'])
            self.assertFalse(index.exists())
            first = Path(directory) / 'confirmation-bge-000.npz'
            self.assertTrue(first.exists())
            before = first.read_bytes()
            encoder = FakeEncoder()
            document, counts = extract_finalization_vectors(
                self.pool, self.material, index, lambda name: encoder, ['bge'])
            self.assertEqual(counts['reused_shards'], 1)
            self.assertEqual(counts['encoded_shards'], 1)
            self.assertEqual(first.read_bytes(), before)
            store = load_finalization_vectors(index, self.pool, self.material, ['bge'])
            self.assertEqual(store.identity, document['identity'])
            self.assertTrue(store.has_encoder('bge'))
            with self.assertRaises(FinalizationError):
                store.lookup('mpnet', list(self.titles)[:1])

    def test_gate_and_encoder_subset_are_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory) / 'index.json'
            extract_finalization_vectors(self.pool, self.material, index,
                                         lambda name: FakeEncoder(), ['bge'])
            wrong = dict(self.material, gate_identity='different')
            with self.assertRaises(FinalizationError):
                load_finalization_vectors(index, self.pool, wrong, ['bge'])
            with self.assertRaises(FinalizationError):
                load_finalization_vectors(index, self.pool, self.material, ['mpnet'])

    def test_content_identity_rejects_minute_payload_change(self):
        rng = np.random.default_rng(0)
        matrix = rng.normal(size=(20, 768)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        ids = [str(index) for index in range(20)]
        changed = matrix.copy()
        changed[0, 0] += np.float32(1e-7)
        self.assertNotEqual(vector_payload_sha256(matrix, ids),
                            vector_payload_sha256(changed, ids))


if __name__ == '__main__':
    unittest.main()
