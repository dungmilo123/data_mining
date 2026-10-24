import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reading_priority.data import INPUTS, ROOT, sha256
from reading_priority.embeddings import (EmbeddingError, cache_material, development_pool,
                                        load_cache, vector_payload_sha256)
from reading_priority.historical_ensemble.cache import HistoricalCache
from reading_priority.historical_ensemble.config import check_reference, load_config
from reading_priority.historical_ensemble.io import atomic_write, check_destination
from reading_priority.historical_ensemble.models import HeadOutput, boundary
from reading_priority.semantic import load_config as load_semantic_config, load_protocol, read_json
from reading_priority.splits import fingerprint


class EmbeddingCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.checksum = load_config('experiments/ensemble.json')
        cls.semantic_config, cls.semantic_checksum = load_semantic_config(
            check_reference(cls.config['references']['semantic_config'], 'semantic_config'))
        cls.context = load_protocol(cls.semantic_config)
        cls.index_path = check_reference(cls.config['references']['semantic_embeddings'],
                                         'semantic_embeddings')
        cls.pool = development_pool(cls.context)
        cls.index = read_json(cls.index_path)
        cls.material = cache_material(cls.semantic_config, cls.semantic_checksum,
                                      {'encoders': cls.index['material']['encoders']},
                                      cls.pool, verify_model_files=False)
        cls.store = load_cache(cls.index_path, cls.pool, cls.material)

    def copy_cache(self, directory):
        shutil.copy2(self.index_path, directory / 'index.json')
        for shard in self.index['shards']:
            shutil.copy2(self.index_path.parent / shard['path'], directory / shard['path'])
        return directory / 'index.json'

    def test_schema_two_identity_and_payload_chain(self):
        self.assertEqual(self.index['schema_version'], 2)
        self.assertEqual(self.store.identity, self.index['identity'])
        self.assertEqual(self.store.payload_identity, self.index['payload_identity'])
        self.assertEqual(fingerprint(self.store.payload_identity), self.store.identity)
        self.assertEqual(len(self.store.pool.ids), 2196)

    def test_stale_legacy_corrupt_changed_title_and_id_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.copy_cache(Path(tmp))
            index = read_json(path)
            index['schema_version'] = 1
            path.write_text(json.dumps(index))
            with self.assertRaises(EmbeddingError):
                load_cache(path, self.pool, self.material)
        with tempfile.TemporaryDirectory() as tmp:
            path = self.copy_cache(Path(tmp))
            index = read_json(path)
            index['title_fingerprints'][0][1] = '0' * 64
            path.write_text(json.dumps(index))
            with self.assertRaises(EmbeddingError):
                load_cache(path, self.pool, self.material)
        with tempfile.TemporaryDirectory() as tmp:
            path = self.copy_cache(Path(tmp))
            index = read_json(path)
            index['ids'][0] = 'different'
            path.write_text(json.dumps(index))
            with self.assertRaises(EmbeddingError):
                load_cache(path, self.pool, self.material)
        with tempfile.TemporaryDirectory() as tmp:
            path = self.copy_cache(Path(tmp))
            shard = path.parent / self.index['shards'][0]['path']
            shard.write_bytes(shard.read_bytes()[:-16])
            with self.assertRaises(Exception):
                load_cache(path, self.pool, self.material)
        with tempfile.TemporaryDirectory() as tmp:
            path = self.copy_cache(Path(tmp))
            (path.parent / self.index['shards'][0]['path']).unlink()
            with self.assertRaises(EmbeddingError):
                load_cache(path, self.pool, self.material)

    def test_no_encode_fallback(self):
        with patch('reading_priority.embeddings.FrozenEncoder.encode',
                   side_effect=AssertionError('encode must not be called')):
            store = load_cache(self.index_path, self.pool, self.material)
        self.assertEqual(store.identity, self.store.identity)


class HistoricalCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/ensemble.json')

    def identity(self, payload):
        return {'embedding_identity': fingerprint(payload),
                'embedding_payload': payload,
                'source_manifest_fingerprint': 'source',
                'configuration_checksum': 'config'}

    def payload(self, epsilon=0.0):
        matrix = np.zeros((2, 768), dtype=np.float32)
        matrix[:, 0] = 1.0
        matrix[0, 1] = epsilon
        ids = ('a', 'b')
        return {'format': 'fixture', 'encoders': [
            {'encoder': 'mpnet', 'payload_sha256': vector_payload_sha256(matrix, ids)},
            {'encoder': 'bge', 'payload_sha256': vector_payload_sha256(matrix, ids)}]}

    def unit(self):
        labels = {'a': 1, 'b': 5}
        train_ids = ['a', 'b']
        predict_ids = ['c', 'd']
        info = {
            'head': 'lexical-ridge', 'training_ids': train_ids,
            'prediction_ids': predict_ids,
            'training_fingerprint': boundary(train_ids, [1, 5]),
        }
        output = HeadOutput((1.0, 2.0), (0.2, 0.8), info)
        outer = {'id': 'outer', 'role': 'development-matched',
                 'train_ids': train_ids, 'validation_ids': predict_ids}
        return outer, output, labels

    def test_numerically_close_payloads_invalidate_roots_and_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = self.identity(self.payload(0.0))
            close = self.identity(self.payload(1e-7))
            self.assertNotEqual(first['embedding_identity'], close['embedding_identity'])
            cache = HistoricalCache(Path(tmp) / 'first', first, self.config)
            with self.assertRaises(Exception):
                HistoricalCache(Path(tmp) / 'first', close, self.config)
            class Store:
                identity = close['embedding_identity']
                payload_identity = close['embedding_payload']
            with self.assertRaises(Exception):
                cache.check_store(Store())

    def test_descriptor_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            identity = self.identity(self.payload())
            root = Path(tmp) / 'root'
            HistoricalCache(root, identity, self.config)
            document = read_json(root / 'identity.json')
            document['embedding_payload']['format'] = 'tampered'
            (root / 'identity.json').write_text(json.dumps(document))
            with self.assertRaises(Exception):
                HistoricalCache(root, identity, self.config)

    def test_component_metadata_label_and_parameter_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            identity = self.identity(self.payload())
            cache = HistoricalCache(Path(tmp) / 'root', identity, self.config)
            outer, output, labels = self.unit()
            provenance = {'training_view_fingerprint': 'v', 'prediction_view_fingerprint': 'p'}
            params = {'alpha': 1.0}
            cache.save(outer, 'full', 'lexical-ridge', params, labels, provenance,
                       ['c', 'd'], output)
            loaded = cache.load(outer, 'full', 'lexical-ridge', params, labels,
                                provenance, ['c', 'd'])
            self.assertEqual(loaded.rating, output.rating)
            with self.assertRaises(Exception):
                cache.load(outer, 'full', 'lexical-ridge', params,
                           {'a': 1, 'b': 4}, provenance, ['c', 'd'])
            with self.assertRaises(Exception):
                cache.load(outer, 'full', 'lexical-ridge', params, labels,
                           {**provenance, 'training_view_fingerprint': 'changed'},
                           ['c', 'd'])
            with self.assertRaises(Exception):
                cache.save(outer, 'full', 'lexical-ridge', params, labels,
                           provenance, ['c', 'd'], output)

    def test_malformed_unit_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            identity = self.identity(self.payload())
            cache = HistoricalCache(Path(tmp) / 'root', identity, self.config)
            outer, output, labels = self.unit()
            provenance = {'training_view_fingerprint': 'v'}
            params = {'alpha': 1.0}
            cache.save(outer, 'full', 'lexical-ridge', params, labels, provenance,
                       ['c', 'd'], output)
            path = next((Path(tmp) / 'root').glob('*lexical-ridge*.json'))
            path.write_text('{"schema_version": 2, "material": {}}')
            with self.assertRaises(Exception):
                cache.load(outer, 'full', 'lexical-ridge', params, labels,
                           provenance, ['c', 'd'])


class OutputProtectionTests(unittest.TestCase):
    def test_symlink_hardlink_ancestor_and_historical_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            symlink = tmp / 'link.json'
            symlink.symlink_to(ROOT / 'README.md')
            with self.assertRaises(Exception):
                check_destination(symlink)
            hardlink = tmp / 'hard.json'
            os.link(INPUTS['train.csv'], hardlink)
            with self.assertRaises(Exception):
                check_destination(hardlink)
            with self.assertRaises(Exception):
                check_destination(ROOT / 'artifacts/change03/new.json')
            with self.assertRaises(Exception):
                check_destination(ROOT / 'experiments/change03.md')
            with self.assertRaises(Exception):
                check_destination(Path('/home/milo/workspace/project/262_DM_Assignment/new.json'))
            allowed = tmp / 'allowed.json'
            check_destination(allowed)

    def test_failed_publication_preserves_old_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'value.json'
            atomic_write(path, b'old')
            with patch('reading_priority.historical_ensemble.io.os.replace',
                       side_effect=OSError('publication failed')):
                with self.assertRaises(OSError):
                    atomic_write(path, b'new')
            self.assertEqual(path.read_bytes(), b'old')


if __name__ == '__main__':
    unittest.main()
