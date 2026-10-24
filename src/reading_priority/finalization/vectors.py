"""Phase-scoped finalization vectors with exact content identity.

Development caches remain immutable and are never relabelled.  Confirmation
admits the 2,494 training titles after decision sealing; submission admits all
3,090 train+test titles only after a successful final audit.  Only the
candidate-required encoder subset is extracted or loaded.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from ..data import ROOT, sha256
from ..embeddings import (FrozenEncoder, validate_vectors, vector_payload_sha256,
                          load_encoder)
from ..semantic_io import atomic_write, check_destination, write_json
from ..splits import fingerprint, normalize_title
from .config import FinalizationError
from .io import read_json, source_fingerprint


FINALIZATION_VECTOR_VERSION = 1
FINALIZATION_PAYLOAD_FORMAT = 'reading-priority-finalization-vectors-v1'


@dataclass(frozen=True)
class PhasePool:
    phase: str
    titles: tuple[tuple[str, str], ...]
    gate_identity: str
    fit_ids: frozenset
    predict_ids: frozenset

    def __post_init__(self):
        if self.phase not in ('confirmation', 'submission'):
            raise FinalizationError(f'unknown finalization phase {self.phase!r}')
        if not self.gate_identity:
            raise FinalizationError('finalization pool requires a gate identity')
        identities = []
        for identity, title in self.titles:
            if not isinstance(identity, str) or not identity.strip():
                raise FinalizationError('finalization pool IDs must be nonempty strings')
            if not isinstance(title, str) or not title.strip():
                raise FinalizationError('finalization pool titles must be nonempty strings')
            identities.append(identity)
        if not identities or len(set(identities)) != len(identities):
            raise FinalizationError('finalization pool IDs must be unique')
        if tuple(identities) != tuple(sorted(identities)):
            raise FinalizationError('finalization pool must use canonical string-ID order')
        if not self.fit_ids.isdisjoint(self.predict_ids):
            raise FinalizationError('finalization fit/predict IDs overlap')
        if not (self.fit_ids | self.predict_ids).issubset(set(identities)):
            raise FinalizationError('finalization pool misses a declared ID')

    @property
    def ids(self):
        return tuple(identity for identity, _ in self.titles)

    @property
    def fingerprints(self):
        import hashlib
        return tuple((identity, hashlib.sha256(title.encode('utf-8')).hexdigest())
                     for identity, title in self.titles)

    @property
    def population_fingerprint(self):
        return fingerprint({'phase': self.phase, 'titles': self.fingerprints,
                            'fit_ids': sorted(self.fit_ids),
                            'predict_ids': sorted(self.predict_ids)})

    def request(self, papers):
        lookup = dict(self.titles)
        ids = tuple(paper.id for paper in papers)
        if len(ids) != len(set(ids)):
            raise FinalizationError('duplicate requested finalization embedding IDs')
        for paper in papers:
            if paper.id not in lookup:
                raise FinalizationError(
                    f'{self.phase}: out-of-population embedding ID {paper.id!r}')
            if paper.title != lookup[paper.id]:
                raise FinalizationError(
                    f'{self.phase}: changed title for embedding ID {paper.id!r}')
        return ids


class FinalizationVectorStore:
    def __init__(self, pool, matrices, matrix_ids, title_fingerprints, identity,
                 payload_identity, gate_identity):
        if tuple(matrix_ids) != pool.ids:
            raise FinalizationError('finalization cache IDs/order mismatch')
        if tuple(tuple(pair) for pair in title_fingerprints) != pool.fingerprints:
            raise FinalizationError('finalization cache title fingerprints differ')
        if not matrices or not set(matrices).issubset({'mpnet', 'bge'}):
            raise FinalizationError('finalization cache requires a declared encoder subset')
        if gate_identity != pool.gate_identity:
            raise FinalizationError('finalization cache gate identity drift')
        self.pool = pool
        self.gate_identity = gate_identity
        self._index = {identity: index for index, identity in enumerate(pool.ids)}
        self._matrices = {}
        for name, matrix in matrices.items():
            validated = validate_vectors(matrix, pool.ids)
            self._matrices[name] = np.frombuffer(validated.tobytes(order='C'),
                                                dtype=np.float32).reshape(validated.shape)
        self._payload_identity = payload_identity
        self._identity = identity
        if fingerprint(self._payload_identity) != self._identity:
            raise FinalizationError('finalization payload identity checksum mismatch')

    @property
    def identity(self):
        return self._identity

    @property
    def payload_identity(self):
        return json.loads(json.dumps(self._payload_identity))

    def lookup(self, encoder_id, papers):
        if encoder_id not in self._matrices:
            raise FinalizationError(
                f'{self.pool.phase}: encoder {encoder_id!r} is not in the required subset')
        papers = tuple(papers)
        ids = self.pool.request(papers)
        return self._matrices[encoder_id][[self._index[i] for i in ids]].copy()

    def has_encoder(self, encoder_id):
        return encoder_id in self._matrices


def _software():
    return {name: version(name) for name in (
        'sentence-transformers', 'torch', 'transformers', 'tokenizers',
        'huggingface-hub', 'safetensors', 'numpy')}


def phase_material(config, semantic_config, semantic_checksum, models, pool, encoders):
    encoders = tuple(sorted(encoders))
    if not encoders:
        return {'phase': pool.phase, 'population': pool.population_fingerprint,
                'gate_identity': pool.gate_identity, 'encoders': [],
                'source_sha256': sha256(ROOT / 'datasets/train.csv'),
                'source_title_fingerprint': fingerprint(pool.fingerprints),
                'lock_sha256': sha256(ROOT / 'uv.lock'),
                'source_implementation_fingerprint': source_fingerprint()}
    for name in encoders:
        if name not in ('mpnet', 'bge') or name not in semantic_config['encoders']:
            raise FinalizationError(f'unsupported finalization encoder {name!r}')
        if models['encoders'][name]['profile'] != semantic_config['encoders'][name]:
            raise FinalizationError(f'{name}: asset profile differs from the pinned encoder')
    return {
        'phase': pool.phase,
        'population': pool.population_fingerprint,
        'gate_identity': pool.gate_identity,
        'encoders': [models['encoders'][name] for name in encoders],
        'inference': semantic_config['inference'],
        'software': _software(),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'source_sha256': sha256(ROOT / 'datasets/train.csv'),
        'source_title_fingerprint': fingerprint(pool.fingerprints),
        'lock_sha256': sha256(ROOT / 'uv.lock'),
        'source_implementation_fingerprint': source_fingerprint(),
    }


def _shard_metadata(pool, material, encoder_id, start, stop):
    return {
        'schema_version': FINALIZATION_VECTOR_VERSION,
        'material_fingerprint': fingerprint(material),
        'phase': pool.phase,
        'population': pool.population_fingerprint,
        'gate_identity': pool.gate_identity,
        'encoder_id': encoder_id,
        'start': start, 'stop': stop,
        'ids': list(pool.ids[start:stop]),
        'titles': [list(pair) for pair in pool.fingerprints[start:stop]],
    }


def _read_shard(path, expected):
    try:
        with np.load(path, allow_pickle=False) as bundle:
            if set(bundle.files) != {'vectors', 'metadata'}:
                raise FinalizationError(f'invalid finalization shard members: {path}')
            matrix = bundle['vectors']
            metadata = json.loads(bundle['metadata'].tobytes().decode('utf-8'))
    except (OSError, ValueError, KeyError, UnicodeDecodeError) as exc:
        raise FinalizationError(f'missing/corrupt finalization shard {path}: {exc}') from exc
    digest = metadata.pop('vectors_sha256', None)
    if metadata != expected:
        raise FinalizationError(f'finalization shard fingerprint mismatch: {path}')
    if vector_payload_sha256(matrix, expected['ids']) != digest:
        raise FinalizationError(f'finalization vector payload checksum mismatch: {path}')
    return validate_vectors(matrix, expected['ids'])


def _payload(pool, material, matrices, encoders):
    return {
        'format': FINALIZATION_PAYLOAD_FORMAT,
        'material_sha256': fingerprint(material),
        'phase': pool.phase,
        'population': pool.population_fingerprint,
        'gate_identity': pool.gate_identity,
        'source_title_sha256': fingerprint(pool.fingerprints),
        'encoders': [
            {'encoder': name,
             'payload_sha256': vector_payload_sha256(matrices[name], pool.ids)}
            for name in encoders],
    }


def extract_finalization_vectors(pool, material, out, encoder_factory, encoders, *,
                                 fresh=False, protected=()):
    encoders = tuple(sorted(encoders))
    if not encoders:
        raise FinalizationError('finalization extraction requires a nonempty encoder subset')
    out = Path(out)
    check_destination(out, protected)
    if fresh and (out.exists() or any(out.parent.glob('*-*.npz'))):
        raise FinalizationError('fresh finalization extraction requires a new destination')
    if out.exists():
        index = read_json(out)
        if (index.get('schema_version') != FINALIZATION_VECTOR_VERSION
                or index.get('material') != material
                or index.get('material_fingerprint') != fingerprint(material)):
            raise FinalizationError(
                'finalization index identity drift; use a fresh destination')
    started, cpu_started = time.perf_counter(), time.process_time()
    matrices, shards = {}, []
    counts = {'encoded_shards': 0, 'reused_shards': 0, 'encoded_records': 0}
    for encoder_id in encoders:
        encoder = None
        parts = []
        for number, start in enumerate(range(0, len(pool.ids), config_shard_size())):
            stop = min(start + config_shard_size(), len(pool.ids))
            path = out.parent / f'{pool.phase}-{encoder_id}-{number:03d}.npz'
            check_destination(path, [*protected, out])
            expected = _shard_metadata(pool, material, encoder_id, start, stop)
            if path.exists():
                matrix = _read_shard(path, expected)
                counts['reused_shards'] += 1
            else:
                if encoder is None:
                    encoder = encoder_factory(encoder_id)
                pairs = pool.titles[start:stop]
                matrix = encoder.encode([title for _, title in pairs],
                                        [identity for identity, _ in pairs])
                validate_vectors(matrix, expected['ids'])
                metadata = {**expected,
                            'vectors_sha256': vector_payload_sha256(matrix, expected['ids'])}
                stream = io.BytesIO()
                np.savez_compressed(
                    stream, vectors=matrix,
                    metadata=np.frombuffer(json.dumps(metadata, sort_keys=True).encode(),
                                           dtype=np.uint8))
                atomic_write(path, stream.getvalue(), [*protected, out])
                matrix = _read_shard(path, expected)
                counts['encoded_shards'] += 1
                counts['encoded_records'] += stop - start
            parts.append(matrix)
            shards.append({'path': path.name, 'sha256': sha256(path), **expected})
        matrices[encoder_id] = np.concatenate(parts)
        del encoder
    payload_identity = _payload(pool, material, matrices, encoders)
    identity = fingerprint(payload_identity)
    document = {
        'schema_version': FINALIZATION_VECTOR_VERSION,
        'kind': 'phase-scoped finalization title embeddings',
        'material': material, 'material_fingerprint': fingerprint(material),
        'phase': pool.phase, 'population': pool.population_fingerprint,
        'gate_identity': pool.gate_identity,
        'payload_identity': payload_identity, 'identity': identity,
        'shards': shards, 'ids': list(pool.ids),
        'title_fingerprints': [list(pair) for pair in pool.fingerprints],
        'encoders': list(encoders),
        'runtime': {
            **counts,
            'wall_seconds': time.perf_counter() - started,
            'cpu_seconds': time.process_time() - cpu_started,
            'host_peak_rss_kib':
                __import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss,
            'memory_method': 'Linux getrusage RUSAGE_SELF ru_maxrss (KiB)',
            'device': 'cpu', 'accelerator_memory': 'not applicable',
        },
    }
    if out.exists():
        old = read_json(out)
        if (old.get('shards') != shards or old.get('identity') != identity
                or old.get('payload_identity') != payload_identity
                or old.get('material_fingerprint') != fingerprint(material)):
            raise FinalizationError('complete finalization index payload checksums drifted')
        return old, counts
    write_json(out, document, protected)
    return document, counts


def config_shard_size():
    return 256


def ensure_finalization_vectors(index_path, pool, material, encoders, factory, *,
                               protected=(), fresh=False):
    index_path = Path(index_path)
    if index_path.exists() and not fresh:
        document = read_json(index_path)
        store = load_finalization_vectors(index_path, pool, material, encoders)
        return store, document, {'reused_index': True, 'encoded_shards': 0}
    document, counts = extract_finalization_vectors(
        pool, material, index_path, factory, encoders, fresh=fresh,
        protected=protected)
    store = load_finalization_vectors(index_path, pool, material, encoders)
    return store, read_json(index_path), counts


def load_finalization_vectors(out, pool, material, encoders):
    encoders = tuple(sorted(encoders))
    out = Path(out)
    index = read_json(out)
    if (index.get('schema_version') != FINALIZATION_VECTOR_VERSION
            or index.get('material') != material
            or index.get('material_fingerprint') != fingerprint(material)
            or index.get('phase') != pool.phase
            or index.get('population') != pool.population_fingerprint
            or index.get('gate_identity') != pool.gate_identity
            or tuple(index.get('encoders', ())) != encoders):
        raise FinalizationError('finalization index phase/population/gate identity drift')
    expected_shards, matrices = [], {}
    for encoder_id in encoders:
        parts = []
        for number, start in enumerate(range(0, len(pool.ids), config_shard_size())):
            stop = min(start + config_shard_size(), len(pool.ids))
            name = f'{pool.phase}-{encoder_id}-{number:03d}.npz'
            metadata = _shard_metadata(pool, material, encoder_id, start, stop)
            path = out.parent / name
            matrix = _read_shard(path, metadata)
            expected_shards.append({'path': name, 'sha256': sha256(path), **metadata})
            parts.append(matrix)
        matrices[encoder_id] = np.concatenate(parts)
    if index.get('shards') != expected_shards:
        raise FinalizationError('finalization index shard/payload checksums differ')
    payload_identity = _payload(pool, material, matrices, encoders)
    identity = fingerprint(payload_identity)
    if index.get('payload_identity') != payload_identity or index.get('identity') != identity:
        raise FinalizationError('finalization content identity/payload checksum mismatch')
    return FinalizationVectorStore(pool, matrices, index['ids'],
                                   index['title_fingerprints'], identity,
                                   payload_identity, pool.gate_identity)


def encoder_factory(models, semantic_config):
    def factory(name):
        return load_encoder(models, name, semantic_config)
    return factory


def all_training_titles(papers):
    return tuple(sorted((paper.id, paper.title) for paper in papers))


def all_train_test_titles(train_papers, test_papers):
    values = [(paper.id, paper.title) for paper in train_papers]
    values += [(paper.id, paper.title) for paper in test_papers]
    return tuple(sorted(values))
