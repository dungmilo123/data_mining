from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.preprocessing import normalize

from reading_priority.representation_inclusion.config import RepresentationError
from reading_priority.representation_inclusion.io import publish as real_publish, write_json as real_write
from reading_priority.representation_inclusion.vectors import (
    descriptor, extraction_material, extract_shards, load_shard, load_vectors,
    shard_bytes, shard_metadata, supervised_features, validate_vectors)
from reading_priority.splits import fingerprint


class VectorTests(unittest.TestCase):
    def setUp(self):
        self.matrix = np.random.default_rng(1).normal(size=(130, 768)).astype(np.float32)
        self.rows = [{'id': str(i), 'title': f'Title {i}', 'input_sha256': str(i)} for i in range(130)]
        self.material = extraction_material('B', self.rows, population_identity='development',
                                            models_identity='models', runtime={'lock': 'one'},
                                            source={'code': 'one'}, protocol_identity='protocol')

    def test_exact_identity_mutation_alignment_and_supervised_parity(self):
        original = descriptor(self.material, self.matrix)
        changed = self.matrix.copy()
        changed[0, 0] += np.float32(1e-7)
        self.assertNotEqual(original, descriptor(self.material, changed))
        np.testing.assert_array_equal(supervised_features(self.matrix), normalize(self.matrix.astype(np.float64)))
        changed_material = deepcopy(self.material)
        changed_material['rows'].reverse()
        self.assertNotEqual(original, descriptor(changed_material, self.matrix))
        changed_material = deepcopy(self.material)
        changed_material['rows'][0]['title'] = 'Changed'
        self.assertNotEqual(original, descriptor(changed_material, self.matrix))
        for matrix in (np.zeros_like(self.matrix), np.ones_like(self.matrix), self.matrix[:, :5]):
            with self.assertRaises(RepresentationError):
                validate_vectors(matrix, [r['id'] for r in self.rows], 'B')

    def test_committed_shard_resume_missing_corruption_and_phase_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'artifacts/change10/run-v1'
            target = run / 'embeddings/B'
            def encode(rows):
                return self.matrix[[int(r['id']) for r in rows]]
            def publish(path, value, run):
                return real_publish(path, value, run, root=root)
            def write(path, value, run):
                return real_write(path, value, run, root=root)
            with patch('reading_priority.representation_inclusion.vectors.publish', publish), \
                    patch('reading_priority.representation_inclusion.vectors.write_json', write):
                partial = extract_shards(self.material, target, run, encode, stop_after=1)
                self.assertEqual(partial['fresh'], 1)
                shard = target / 'shard-00000-00128.npz'
                original_bytes = shard.read_bytes()
                complete = extract_shards(self.material, target, run, encode)
                self.assertEqual(shard.read_bytes(), original_bytes)
                with patch('builtins.print'):
                    replay = extract_shards(self.material, target, run,
                                             lambda _: self.fail('resume encoded completed rows'))
                self.assertEqual(replay, complete)
            loaded, _ = load_vectors(target / 'index.json', self.material)
            np.testing.assert_array_equal(loaded, self.matrix)
            changed = deepcopy(self.material)
            changed['phase'] = 'submission'
            with self.assertRaises(RepresentationError):
                load_vectors(target / 'index.json', changed)
            changed = deepcopy(self.material)
            changed['rows'][0]['title'] = 'Changed title'
            with self.assertRaises(RepresentationError):
                load_vectors(target / 'index.json', changed)
            shard.write_bytes(b'partial')
            with self.assertRaises(RepresentationError):
                load_vectors(target / 'index.json', self.material)
            with self.assertRaises(RepresentationError):
                load_shard(shard, shard_metadata(self.material, 0, 128))
            shard.unlink()
            with self.assertRaises(RepresentationError):
                load_vectors(target / 'index.json', self.material)


if __name__ == '__main__':
    unittest.main()
