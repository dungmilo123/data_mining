"""Export-cache identity and membership guards for the binary encoder driver."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from reading_priority.goal import binary_encoder


class EmbeddingExportCacheTests(unittest.TestCase):
    def setUp(self):
        self.fold = binary_encoder.Fold(42, ('a',), ('b',), ('c',), {'a': 2},
                                        'fold-digest')
        self.exporting = binary_encoder.BinaryEncoder(
            'export-check', export_embeddings=True)
        self.disabled = binary_encoder.BinaryEncoder('export-check')

    def _write(self, directory, *, ids=('a', 'b', 'c'), vectors=None,
               metadata=None, reference='embedding-42-epoch-1.npz',
               include_reference=True):
        directory = Path(directory)
        ids = list(ids)
        if vectors is None:
            vectors = np.eye(len(ids), 3, dtype=np.float32)
        info = {'source_sha256': binary_encoder.source_sha256(),
                'fold_digest': self.fold.digest, 'seed': self.fold.seed,
                'epoch': 1, 'model': self.exporting.model,
                'revision': self.exporting.revision,
                'hyper': self.exporting.hyper()}
        info.update(metadata or {})
        if reference is not None:
            with open(directory / reference, 'wb') as handle:
                np.savez(handle, ids=np.asarray(ids, dtype=str),
                         vectors=np.asarray(vectors),
                         metadata=np.asarray(json.dumps(info)))
        row = {'epoch': 1,
               'inner': {'ids': ['b'], 'gain': [0.0], 'prob': [0.0]},
               'outer': {'ids': ['c'], 'gain': [0.0], 'prob': [0.0]}}
        if include_reference:
            row['embedding_path'] = reference
        binary_encoder._write_json_atomic(directory / 'fold-42.json', {
            'digest': self.fold.digest, 'seed': self.fold.seed,
            'source': binary_encoder.source_sha256(), 'epochs': [row]})


    def test_valid_export_is_reused_and_invalid_exports_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp)
            self.assertIsNotNone(
                binary_encoder._cached_fold(tmp, self.fold,
                                            encoder=self.exporting))
            self.assertIsNotNone(
                binary_encoder._cached_fold(tmp, self.fold,
                                            encoder=self.disabled))
        cases = {
            'fold digest': {'metadata': {'fold_digest': 'other'}},
            'hyper identity': {'metadata': {'hyper': {'epochs': 1}}},
            'membership': {'ids': ('a', 'b')},
            'dtype': {'vectors': np.eye(3, dtype=np.float64)},
            'finite': {'vectors': np.full((3, 3), np.nan, dtype=np.float32)},
            'reference': {'reference': None, 'include_reference': False},
        }
        for name, kwargs in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                self._write(tmp, **kwargs)
                self.assertIsNone(
                    binary_encoder._cached_fold(tmp, self.fold,
                                                encoder=self.exporting))
                self.assertIsNotNone(
                    binary_encoder._cached_fold(tmp, self.fold,
                                                encoder=self.disabled))
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp)
            (Path(tmp) / 'embedding-42-epoch-1.npz').unlink()
            self.assertIsNone(
                binary_encoder._cached_fold(tmp, self.fold,
                                            encoder=self.exporting))


if __name__ == '__main__':
    unittest.main()
