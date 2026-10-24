from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from reading_priority.embeddings import (EmbeddingError, FrozenEncoder, _asset_entry,
                                        EmbeddingStore, TitlePool, development_pool,
                                        extract_cache, load_cache,
                                        load_encoder, validate_profile, validate_vectors,
                                        vector_payload_sha256, verify_assets)
from reading_priority.semantic import ENCODERS, protocol_defaults


class FakeEncoder(torch.nn.Module):
    def __init__(self, encoder_id='mpnet'):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.profile = ENCODERS[encoder_id]
        self.max_seq_length = self.profile['max_tokens']
        name = 'MPNetTokenizerFast' if encoder_id == 'mpnet' else 'BertTokenizerFast'
        self.tokenizer = type(name, (), {'truncation_side': 'right'})()
        self.calls = []

    def get_embedding_dimension(self):
        return 768

    def __getitem__(self, index):
        return SimpleNamespace(get_config_dict=lambda: {
            'embedding_dimension': 768, 'pooling_mode': self.profile['pooling'],
            'include_prompt': True})

    def encode(self, titles, **kwargs):
        self.calls.append((titles, kwargs))
        assert not self.training and not torch.is_grad_enabled()
        assert torch.is_inference_mode_enabled() and not self.weight.requires_grad
        result = np.zeros((len(titles), 768), dtype=np.float32)
        result[:, 0] = 1.0
        return result


class FrozenProfileTests(unittest.TestCase):
    def test_both_profiles_native_pooling_and_frozen_no_prompt_inference(self):
        inference = protocol_defaults()['inference']
        for name in ENCODERS:
            with self.subTest(name=name):
                model = FakeEncoder(name)
                encoder = FrozenEncoder(model, name, ENCODERS[name], inference)
                values = encoder.encode(['Original Title', 'Ünicode title'], ['10', '2'])
                self.assertEqual(values.shape, (2, 768))
                self.assertEqual(values.dtype, np.float32)
                titles, kwargs = model.calls[0]
                self.assertEqual(titles, ['Original Title', 'Ünicode title'])
                self.assertEqual(kwargs['prompt'], '')
                self.assertEqual(kwargs['device'], 'cpu')
                self.assertEqual(kwargs['batch_size'], 32)
                self.assertTrue(kwargs['normalize_embeddings'])
                self.assertIsNone(kwargs['truncate_dim'])
                self.assertEqual(model.prompts, {})
                self.assertFalse(model.weight.requires_grad)
                self.assertEqual(encoder.identity['threads'], 1)

    def test_unsupported_profile_and_native_asset_settings_fail(self):
        inference = protocol_defaults()['inference']
        for field, value in (('revision', 'main'), ('dimension', 384),
                             ('pooling', 'cls'), ('max_tokens', 512)):
            profile = dict(ENCODERS['mpnet'], **{field: value})
            with self.subTest(field=field), self.assertRaises(EmbeddingError):
                validate_profile('mpnet', profile, inference)
        for field, value in (('device', 'cuda'), ('prompt', 'query:'), ('dtype', 'float16')):
            bad = dict(inference, **{field: value})
            with self.assertRaises(EmbeddingError):
                validate_profile('mpnet', ENCODERS['mpnet'], bad)
        for mutation in ('tokens', 'tokenizer', 'pooling', 'dimension'):
            model = FakeEncoder()
            if mutation == 'tokens':
                model.max_seq_length = 512
            elif mutation == 'tokenizer':
                model.tokenizer = object()
            elif mutation == 'pooling':
                model.profile = ENCODERS['bge']
            else:
                model.get_embedding_dimension = lambda: 384
            with self.subTest(mutation=mutation), self.assertRaises(EmbeddingError):
                FrozenEncoder(model, 'mpnet', ENCODERS['mpnet'], inference)


class AssetTests(unittest.TestCase):
    def fixture(self, directory, encoder_id):
        profile = ENCODERS[encoder_id]
        payloads = {
            'config.json': '{}', 'modules.json': '[]',
            '1_Pooling/config.json': json.dumps({
                'word_embedding_dimension': 768,
                'pooling_mode_mean_tokens': encoder_id == 'mpnet',
                'pooling_mode_cls_token': encoder_id == 'bge'}),
            'sentence_bert_config.json': json.dumps({'max_seq_length': profile['max_tokens']}),
            'tokenizer_config.json': '{}', 'tokenizer.json': '{}',
            'README.md': f"---\nlicense: {profile['license'].lower()}\n---\nUpstream model card.\n",
            'model.safetensors': 'fake fixture weights',
        }
        if encoder_id == 'mpnet':
            payloads['LICENSE'] = 'Apache-2.0 fixture'
        upstream = {}
        for name, text in payloads.items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            data = text.encode()
            path.write_bytes(data)
            upstream[name] = {
                'size': len(data),
                'blob_id': hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest(),
                'lfs_sha256': hashlib.sha256(data).hexdigest() if name.endswith('.safetensors') else None}
        return _asset_entry(directory, encoder_id, profile, upstream)

    def test_fingerprints_license_and_missing_corrupt_assets(self):
        for name in ENCODERS:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                entry = self.fixture(directory, name)
                self.assertEqual(verify_assets(directory, entry, name, ENCODERS[name]), entry)
                self.assertEqual(entry['provenance']['license'], ENCODERS[name]['license'])
                self.assertEqual(bool(entry['provenance']['standalone_license_files']), name == 'mpnet')
                bad = deepcopy(entry)
                bad['profile']['revision'] = 'main'
                with self.assertRaisesRegex(EmbeddingError, 'profile/revision'):
                    verify_assets(directory, bad, name, ENCODERS[name])
                weight = directory / 'model.safetensors'
                weight.write_text('corrupt')
                with self.assertRaisesRegex(EmbeddingError, 'checksum/size'):
                    verify_assets(directory, entry, name, ENCODERS[name])
                weight.unlink()
                with self.assertRaisesRegex(EmbeddingError, 'missing pinned assets'):
                    verify_assets(directory, entry, name, ENCODERS[name])

    def test_offline_loader_forces_local_only_and_verifies_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'mpnet'
            directory.mkdir()
            entry = self.fixture(directory, 'mpnet')
            models = {'model_dir': tmp, 'encoders': {'mpnet': entry}}
            with patch('sentence_transformers.SentenceTransformer', return_value=FakeEncoder()) as loader:
                load_encoder(models, 'mpnet', protocol_defaults())
                self.assertTrue(loader.call_args.kwargs['local_files_only'])
                self.assertFalse(loader.call_args.kwargs['trust_remote_code'])
                (directory / 'tokenizer.json').write_text('changed')
                loader.reset_mock()
                with self.assertRaises(EmbeddingError):
                    load_encoder(models, 'mpnet', protocol_defaults())
                loader.assert_not_called()


class AlignmentTests(unittest.TestCase):
    def pool(self):
        return TitlePool((('10', 'Logic reasoning'), ('2', 'Model checking')),
                         frozenset({'final'}), frozenset({'reserved title'}))

    def test_requested_order_exact_titles_and_boundaries(self):
        pool = self.pool()
        matrix = np.zeros((2, 768), dtype=np.float32)
        matrix[0, 0] = matrix[1, 1] = 1
        store = EmbeddingStore(pool, {'mpnet': matrix.copy(), 'bge': matrix.copy()},
                               pool.ids, pool.fingerprints, 'fixture')
        papers = [SimpleNamespace(id=i, title=t) for i, t in pool.titles]
        np.testing.assert_array_equal(store.lookup('mpnet', papers[::-1]), matrix[::-1])
        requests = ([papers[0], papers[0]], [SimpleNamespace(id='test', title='Unseen')],
                    [SimpleNamespace(id='10', title='Changed')],
                    [SimpleNamespace(id='final', title='Final title')],
                    [SimpleNamespace(id='10', title='Reserved Title')])
        for request in requests:
            with self.assertRaises(EmbeddingError):
                store.lookup('mpnet', request)
        for ids in (('10',), ('10', '2', 'extra'), ('2', '10'), ('10', '10')):
            with self.assertRaises(EmbeddingError):
                EmbeddingStore(pool, {'mpnet': matrix, 'bge': matrix}, ids,
                               pool.fingerprints, 'fixture')
        with self.assertRaises(EmbeddingError):
            EmbeddingStore(pool, {'mpnet': matrix, 'bge': matrix}, pool.ids,
                           (('10', 'changed'), pool.fingerprints[1]), 'fixture')

    def test_invalid_vectors_and_pool_rejected(self):
        base = np.zeros((2, 768), dtype=np.float32)
        base[:, 0] = 1
        for mode in ('nan', 'inf', 'zero', 'norm', 'dimension', 'dtype', 'rows'):
            matrix = base.copy()
            if mode in ('nan', 'inf'):
                matrix[0, 0] = float(mode)
            elif mode == 'zero':
                matrix[0] = 0
            elif mode == 'norm':
                matrix[0, 0] = 1.001
            elif mode == 'dimension':
                matrix = matrix[:, :767]
            elif mode == 'dtype':
                matrix = matrix.astype(np.float64)
            else:
                matrix = matrix[:1]
            with self.subTest(mode=mode), self.assertRaises(EmbeddingError):
                validate_vectors(matrix, ('10', '2'))
        for titles in ((('final', 'Some title'),), (('10', 'Reserved Title'),),
                       (('10', 'Title'), ('10', 'Again'))):
            with self.assertRaises(EmbeddingError):
                TitlePool(titles, frozenset({'final'}), frozenset({'reserved title'}))

    def test_real_development_pool_never_reads_labels(self):
        from reading_priority.semantic import load_config, load_protocol
        config, _ = load_config(Path(__file__).resolve().parents[1] / 'experiments/semantic.json')
        context = load_protocol(config)
        from dataclasses import replace
        class RaisingGuard:
            def __getattribute__(self, name):
                raise AssertionError('label access during extraction')
        pool = development_pool(replace(context, guard=RaisingGuard()))
        self.assertEqual(len(pool.ids), 2196)
        self.assertFalse(set(pool.ids) & context.reserved)


class ShardTests(unittest.TestCase):
    def fixture(self):
        pool = TitlePool(tuple((str(i), f'Title {i}') for i in sorted(range(257), key=str)))
        return pool, {'fixture': 'source-model-tokenizer-settings-software-v1'}

    def test_interrupt_resume_preserves_completed_bytes_and_cache_only_replay(self):
        pool, material = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'index.json'
            encoder = FakeEncoder()
            wrapped = FrozenEncoder(encoder, 'mpnet', ENCODERS['mpnet'], protocol_defaults()['inference'])
            real = wrapped.encode
            calls = []
            def fail_second(titles, ids):
                calls.append(ids)
                if len(calls) == 2:
                    raise RuntimeError('interrupted')
                return real(titles, ids)
            with patch.object(wrapped, 'encode', side_effect=fail_second):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    extract_cache(pool, material, out, lambda _: wrapped)
            first = Path(tmp) / 'mpnet-000.npz'
            saved = first.read_bytes()
            self.assertFalse(out.exists())
            (Path(tmp) / '.unfinished.tmp').write_bytes(b'partial')
            index, counters = extract_cache(pool, material, out, lambda _: wrapped)
            self.assertEqual(counters, {'encoded_shards': 3, 'reused_shards': 1, 'encoded_records': 258})
            self.assertEqual(first.read_bytes(), saved)
            self.assertEqual(len(index['shards']), 4)
            saved_index = out.read_bytes()
            _, replay = extract_cache(pool, material, out, lambda _: self.fail('unnecessary encoding'))
            self.assertEqual(replay['encoded_shards'], 0)
            self.assertEqual(out.read_bytes(), saved_index)
            store = load_cache(out, pool, material)
            self.assertEqual(store.identity, index['identity'])
            with self.assertRaisesRegex(EmbeddingError, 'new cache destination'):
                extract_cache(pool, material, out, lambda _: wrapped, fresh=True)

    def test_drift_corruption_missing_and_failed_publication(self):
        pool, material = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'index.json'
            encoder = FrozenEncoder(FakeEncoder(), 'mpnet', ENCODERS['mpnet'], protocol_defaults()['inference'])
            extract_cache(pool, material, out, lambda _: encoder)
            for field in ('source', 'model', 'tokenizer', 'settings', 'software'):
                bad = {**material, field: 'changed'}
                with self.subTest(field=field), self.assertRaises(EmbeddingError):
                    load_cache(out, pool, bad)
                with self.assertRaises(EmbeddingError):
                    extract_cache(pool, bad, out, lambda _: self.fail('drift encoded'))
            shard = Path(tmp) / 'mpnet-000.npz'
            original = shard.read_bytes()
            shard.write_bytes(b'corrupt')
            with self.assertRaises(EmbeddingError):
                load_cache(out, pool, material)
            with self.assertRaises(EmbeddingError):
                extract_cache(pool, material, out, lambda _: self.fail('corruption encoded'))
            shard.unlink()
            with self.assertRaises(EmbeddingError):
                load_cache(out, pool, material)
            shard.write_bytes(original)
            index_saved = out.read_bytes()
            missing = Path(tmp) / 'bge-001.npz'
            missing.unlink()
            with patch('reading_priority.semantic_io.os.replace', side_effect=OSError('publication failed')):
                with self.assertRaises(OSError):
                    extract_cache(pool, material, out, lambda _: encoder)
            self.assertEqual(shard.read_bytes(), original)
            self.assertEqual(out.read_bytes(), index_saved)


class ContentIdentityTests(unittest.TestCase):
    def test_canonical_serialization_exact_bits_dtype_shape_order_and_layout(self):
        matrix = np.arange(12, dtype=np.float32).reshape(3, 4)
        ids = ('10', '2', '3')
        original = vector_payload_sha256(matrix, ids)
        self.assertEqual(len(original), 64)
        self.assertEqual(original, vector_payload_sha256(matrix.copy(), ids))
        self.assertEqual(original, vector_payload_sha256(np.asfortranarray(matrix), ids))
        self.assertEqual(original, vector_payload_sha256(matrix.astype('>f4'), ids))
        self.assertNotEqual(original, vector_payload_sha256(matrix.astype(np.float64), ids))
        self.assertNotEqual(original, vector_payload_sha256(matrix.reshape(2, 6), ids[:2]))
        order = np.array([2, 0, 1])
        reordered = matrix[order]
        reordered_ids = tuple(ids[i] for i in order)
        self.assertNotEqual(original, vector_payload_sha256(reordered, reordered_ids))
        restore = np.argsort(order)
        self.assertEqual(original, vector_payload_sha256(reordered[restore], tuple(reordered_ids[i] for i in restore)))
        self.assertNotEqual(original, vector_payload_sha256(matrix, ('a', 'b', 'c')))
        for bad in (matrix.astype(np.int32), matrix.reshape(-1), np.array([['object']], dtype=object)):
            with self.assertRaises(EmbeddingError):
                vector_payload_sha256(bad, ids)

    def test_existing_1e7_blocker_and_identical_payload_replay(self):
        pool = TitlePool((('a', 'Logic reasoning'), ('b', 'Model checking')))
        material = {'fixture': 'same source/model/tokenizer/settings/software'}
        papers = [SimpleNamespace(id=i, title=t) for i, t in pool.titles]
        class Encoder:
            def __init__(self, epsilon):
                self.epsilon = epsilon
            def encode(self, titles, ids):
                values = np.zeros((len(ids), 768), dtype=np.float32)
                values[:, 0] = 1
                values[0, 1] = self.epsilon
                return values
        with tempfile.TemporaryDirectory() as tmp:
            stores, indices = [], []
            for name, epsilon in (('first', 0.), ('second', 1e-7), ('identical', 0.)):
                out = Path(tmp) / name / 'index.json'
                index, _ = extract_cache(pool, material, out, lambda _: Encoder(epsilon), fresh=True)
                indices.append(index)
                stores.append(load_cache(out, pool, material))
            first, second, identical = stores
            left, right = first.lookup('mpnet', papers), second.lookup('mpnet', papers)
            self.assertTrue(np.allclose(left, right, atol=1e-6, rtol=1e-6))
            self.assertFalse(np.array_equal(left, right))
            self.assertNotEqual(first.identity, second.identity)
            self.assertNotEqual(first.payload_identity['encoders'], second.payload_identity['encoders'])
            self.assertEqual(first.identity, identical.identity)
            self.assertEqual(first.identity, indices[0]['identity'])
            with patch('reading_priority.embeddings.FrozenEncoder.encode', side_effect=AssertionError('encoding')):
                replay = load_cache(Path(tmp) / 'first/index.json', pool, material)
            self.assertEqual(replay.identity, first.identity)

    def test_store_copies_payload_into_immutable_storage_and_detaches_descriptor(self):
        pool = TitlePool((('a', 'Logic reasoning'), ('b', 'Model checking')))
        matrix = np.zeros((2, 768), dtype=np.float32)
        matrix[:, 0] = 1
        store = EmbeddingStore(pool, {'mpnet': matrix, 'bge': matrix}, pool.ids, pool.fingerprints, 'fixture')
        original = store.identity
        matrix[:, 1] = 1e-7
        self.assertEqual(store.identity, original)
        self.assertTrue((store._matrices['mpnet'][:, 1] == 0).all())
        with self.assertRaises(ValueError):
            store._matrices['mpnet'].setflags(write=True)
        descriptor = store.payload_identity
        descriptor['encoders'][0]['payload_sha256'] = 'changed'
        self.assertNotEqual(descriptor, store.payload_identity)

    def test_stale_or_falsified_content_manifest_fails_without_repair(self):
        pool, material = ShardTests().fixture()
        encoder = FrozenEncoder(FakeEncoder(), 'mpnet', ENCODERS['mpnet'], protocol_defaults()['inference'])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'index.json'
            index, _ = extract_cache(pool, material, out, lambda _: encoder)
            for mode in ('legacy', 'identity', 'payload'):
                changed = deepcopy(index)
                if mode == 'legacy':
                    changed['schema_version'] = 1
                elif mode == 'identity':
                    changed['identity'] = '0' * 64
                else:
                    changed['payload_identity']['encoders'][0]['payload_sha256'] = '0' * 64
                out.write_text(json.dumps(changed))
                saved = out.read_bytes()
                with self.subTest(mode=mode), self.assertRaises(EmbeddingError):
                    load_cache(out, pool, material)
                with self.assertRaises(EmbeddingError):
                    extract_cache(pool, material, out, lambda _: self.fail('invalid cache re-encoded'))
                self.assertEqual(out.read_bytes(), saved)

    def test_tiny_payload_change_invalidates_shard_and_aggregate_dependency(self):
        from reading_priority.data import sha256
        pool, material = ShardTests().fixture()
        encoder = FrozenEncoder(FakeEncoder(), 'mpnet', ENCODERS['mpnet'], protocol_defaults()['inference'])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'index.json'
            index, _ = extract_cache(pool, material, out, lambda _: encoder)
            shard = out.parent / index['shards'][0]['path']
            with np.load(shard, allow_pickle=False) as bundle:
                matrix = bundle['vectors'].copy()
                metadata = json.loads(bundle['metadata'].tobytes().decode())
            matrix[0, 1] = np.float32(1e-7)
            for refresh_inner_digest in (False, True):
                if refresh_inner_digest:
                    metadata['vectors_sha256'] = vector_payload_sha256(matrix, metadata['ids'])
                np.savez_compressed(shard, vectors=matrix,
                    metadata=np.frombuffer(json.dumps(metadata, sort_keys=True).encode(), dtype=np.uint8))
                index['shards'][0]['sha256'] = sha256(shard)
                out.write_text(json.dumps(index))
                # Updating archive hashes (and even the per-shard digest) cannot
                # silently retain an aggregate identity for the old exact bytes.
                with self.subTest(refresh_inner_digest=refresh_inner_digest), self.assertRaises(EmbeddingError):
                    load_cache(out, pool, material)


if __name__ == '__main__':
    unittest.main()
