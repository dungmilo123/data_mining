"""Content-addressed BGE vectors for frozen title+abstract development text."""
from __future__ import annotations

from dataclasses import dataclass
import io
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import time

import numpy as np

from ..data import ROOT, sha256
from ..embeddings import load_encoder, validate_vectors, vector_payload_sha256
from ..semantic import ENCODERS
from ..splits import fingerprint
from .config import (PilotError, frozen_model_document, load_semantic,
                     reference_path)
from .io import check_destination, read_json, write_json

SCHEMA_VERSION = 2
CONTENT_FORMAT = 'enriched-bge-content-v1'


def pilot_source_fingerprint():
    files = sorted([*(ROOT / 'src/reading_priority/enriched_pilot').glob('*.py'),
                    ROOT / 'scripts/enriched_pilot.py'])
    return fingerprint([{'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)}
                        for path in files if path.is_file()])


def embedding_source_fingerprint():
    names = ('config.py', 'snapshot.py', 'embeddings.py', 'io.py')
    files = [ROOT / 'src/reading_priority/enriched_pilot' / name for name in names]
    files.append(ROOT / 'scripts/enriched_pilot.py')
    return fingerprint([{'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)}
                        for path in files if path.is_file()])


def software_versions():
    return {name: version(name) for name in (
        'numpy', 'scipy', 'scikit-learn', 'torch', 'sentence-transformers',
        'transformers', 'tokenizers', 'huggingface-hub', 'safetensors')}


def embedding_material(config, config_checksum, pool, semantic_config, models):
    profile = semantic_config['encoders'][config['enriched_bge']['encoder']]
    if profile != ENCODERS[config['enriched_bge']['encoder']]:
        raise PilotError('enriched BGE profile differs from the accepted encoder pin')
    return {
        'schema_version': SCHEMA_VERSION,
        'kind': 'enriched BGE development text embeddings',
        'protocol_version': config['protocol_version'],
        'configuration_checksum': config_checksum,
        'feature_input_identity': pool.feature_input_identity,
        'snapshot_provenance_identity': pool.snapshot_provenance_identity,
        'snapshot_index_sha256': pool.snapshot_index_sha256,
        'snapshot_papers_sha256': pool.snapshot_papers_sha256,
        'serializer': config['enriched_text']['serializer'],
        'ordered_ids': list(pool.ids),
        'text_fingerprints': [list(pair) for pair in pool.text_fingerprints],
        'metadata_fingerprints': [list(pair) for pair in pool.metadata_fingerprints],
        'encoder': profile,
        'encoder_assets_sha256': fingerprint(models['encoders'][config['enriched_bge']['encoder']]),
        'inference': config['inference'],
        'lock_sha256': sha256(ROOT / 'uv.lock'),
        'source_implementation_fingerprint': embedding_source_fingerprint(),
        'software': software_versions(),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'machine': platform.machine(),
        'processor': platform.processor(),
    }


def _shard_metadata(pool, material_fingerprint, start, stop):
    return {
        'schema_version': SCHEMA_VERSION,
        'material_fingerprint': material_fingerprint,
        'encoder_id': 'bge',
        'start': start, 'stop': stop,
        'ids': list(pool.ids[start:stop]),
        'text_fingerprints': [list(pair) for pair in pool.text_fingerprints[start:stop]],
    }


def _read_shard(path, expected):
    try:
        with np.load(path, allow_pickle=False) as bundle:
            if set(bundle.files) != {'vectors', 'metadata'}:
                raise PilotError(f'invalid enriched BGE shard members: {path}')
            matrix = bundle['vectors']
            metadata = json.loads(bundle['metadata'].tobytes().decode('utf-8'))
    except (OSError, ValueError, KeyError, UnicodeDecodeError) as exc:
        raise PilotError(f'missing/corrupt enriched BGE shard {path}: {exc}') from exc
    digest = metadata.pop('vectors_sha256', None)
    if metadata != expected:
        raise PilotError(f'enriched BGE shard fingerprint mismatch: {path}')
    if vector_payload_sha256(matrix, expected['ids']) != digest:
        raise PilotError(f'enriched BGE vector payload checksum mismatch: {path}')
    return validate_vectors(matrix, expected['ids'])


def _content_descriptor(pool, matrix, material):
    return {
        'format': CONTENT_FORMAT,
        'material_sha256': fingerprint(material),
        'feature_input_identity': pool.feature_input_identity,
        'text_fingerprints': [list(pair) for pair in pool.text_fingerprints],
        'encoder': 'bge',
        'vector_payload_sha256': vector_payload_sha256(matrix, pool.ids),
    }


def _token_stats(encoder, texts):
    tokenizer = encoder.model.tokenizer
    encoded = tokenizer(list(texts), add_special_tokens=True, truncation=False,
                        padding=False, return_length=True)
    lengths = encoded['length']
    if isinstance(lengths, int):
        lengths = [lengths]
    lengths = [int(value) for value in lengths]
    if len(lengths) != len(texts):
        raise PilotError('tokenizer length output is misaligned')
    maximum = encoder.profile['max_tokens']
    truncated = [index for index, value in enumerate(lengths) if value > maximum]
    return lengths, truncated, maximum


@dataclass(frozen=True)
class EnrichedBgeStore:
    pool: object
    matrix: np.ndarray
    identity: str
    payload_identity: dict
    token_counts: tuple[int, ...] | None
    truncated_ids: frozenset[str]

    def __post_init__(self):
        if self.matrix.shape != (len(self.pool.ids), 768):
            raise PilotError('enriched BGE matrix shape differs')
        if self.token_counts is not None and len(self.token_counts) != len(self.pool.ids):
            raise PilotError('enriched BGE token counts differ')
        if not self.truncated_ids.issubset(set(self.pool.ids)):
            raise PilotError('enriched BGE truncated IDs differ')

    def lookup_ids(self, ids):
        ids = tuple(ids)
        index = {identity: position for position, identity in enumerate(self.pool.ids)}
        if len(ids) != len(set(ids)) or any(identity not in index for identity in ids):
            raise PilotError('enriched BGE lookup contains missing/duplicate IDs')
        return self.matrix[[index[identity] for identity in ids]].copy()

    def lookup_papers(self, papers):
        return self.lookup_ids(tuple(paper.id for paper in papers))


def extract_enriched_bge(config, config_checksum, pool, out, *, fresh=False,
                         protected=()):
    out = Path(out)
    check_destination(out, config, protected)
    if fresh and (out.exists() or any(out.parent.glob('bge-*.npz'))):
        raise PilotError('fresh enriched extraction requires a new destination')
    semantic_config, _ = load_semantic(config)
    models = frozen_model_document(config)
    material = embedding_material(config, config_checksum, pool, semantic_config, models)
    material_fingerprint = fingerprint(material)
    if out.exists():
        index = read_json(out)
        if index.get('material') != material:
            raise PilotError('enriched BGE index material differs; use a new destination')
        store = load_enriched_bge(out, pool, material)
        return index, {'encoded_shards': 0, 'reused_shards': len(index['shards']),
                       'encoded_records': 0, 'reused_records': len(pool.ids)}

    shard_paths = [out.parent / f'bge-{number:03d}.npz'
                   for number, _ in enumerate(range(0, len(pool.ids),
                                                    config['inference']['shard_size']))]
    if any(path.exists() for path in shard_paths):
        raise PilotError('partial enriched BGE shards exist without a complete index')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    started, cpu_started = time.perf_counter(), time.process_time()
    encoder = load_encoder(models, config['enriched_bge']['encoder'],
                           {'encoders': semantic_config['encoders'],
                            'inference': config['inference']})
    sample = pool.papers[:3]
    first = encoder.encode([paper.text for paper in sample],
                           [paper.id for paper in sample])
    repeat = encoder.encode([paper.text for paper in sample],
                            [paper.id for paper in sample])
    if not np.allclose(first, repeat, atol=config['inference']['repeat_atol'],
                       rtol=config['inference']['repeat_rtol']):
        raise PilotError('enriched BGE repeat inference differs')
    encoder_verification = {
        'ids': [paper.id for paper in sample],
        'text_fingerprints': [list(pair) for pair in pool.text_fingerprints[:3]],
        'identity': encoder.identity,
        'shape': list(first.shape),
        'max_abs_repeat_difference': float(np.max(np.abs(first - repeat))),
        'max_norm_error': float(np.max(np.abs(np.linalg.norm(first, axis=1) - 1))),
        'atol': config['inference']['repeat_atol'],
        'rtol': config['inference']['repeat_rtol'],
    }
    shards, matrices, token_counts, truncated_ids = [], [], [], []
    encoded_records = 0
    for number, start in enumerate(range(0, len(pool.ids),
                                          config['inference']['shard_size'])):
        stop = min(start + config['inference']['shard_size'], len(pool.ids))
        path = out.parent / f'bge-{number:03d}.npz'
        check_destination(path, config, [*protected, out])
        expected = _shard_metadata(pool, material_fingerprint, start, stop)
        matrix = encoder.encode([paper.text for paper in pool.papers[start:stop]],
                                [paper.id for paper in pool.papers[start:stop]])
        lengths, truncated, maximum = _token_stats(
            encoder, [paper.text for paper in pool.papers[start:stop]])
        metadata = {**expected,
                    'vectors_sha256': vector_payload_sha256(matrix, expected['ids'])}
        stream = io.BytesIO()
        np.savez_compressed(
            stream, vectors=matrix,
            metadata=np.frombuffer(json.dumps(metadata, sort_keys=True).encode(),
                                   dtype=np.uint8))
        from ..abstract_enrichment.io import atomic_write
        atomic_write(path, stream.getvalue(), None,
                     [*protected, out, *(_protected_extra(config))])
        matrix = _read_shard(path, expected)
        matrices.append(matrix)
        token_counts.extend(lengths)
        truncated_ids.extend(pool.ids[start + index] for index in truncated)
        shards.append({'path': path.name, 'sha256': sha256(path), **expected})
        encoded_records += stop - start
    combined = np.concatenate(matrices)
    payload_identity = _content_descriptor(pool, combined, material)
    document = {
        'schema_version': SCHEMA_VERSION,
        'kind': 'complete enriched BGE development embeddings',
        'material': material,
        'material_fingerprint': material_fingerprint,
        'payload_identity': payload_identity,
        'identity': fingerprint(payload_identity),
        'shards': shards,
        'ids': list(pool.ids),
        'text_fingerprints': [list(pair) for pair in pool.text_fingerprints],
        'encoder_verification': encoder_verification,
        'text_stats': {
            'max_tokens': semantic_config['encoders'][config['enriched_bge']['encoder']]['max_tokens'],
            'token_counts': token_counts,
            'truncated_ids': sorted(truncated_ids),
            'n_truncated': len(truncated_ids),
            'max_token_count': max(token_counts),
        },
        'runtime': {
            'encoded_shards': len(shards), 'reused_shards': 0,
            'encoded_records': encoded_records,
            'wall_seconds': time.perf_counter() - started,
            'cpu_seconds': time.process_time() - cpu_started,
            'host_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'memory_method': 'Linux getrusage RUSAGE_SELF ru_maxrss (KiB)',
            'device': 'cpu', 'accelerator_memory': 'not applicable',
            'payload_bytes': sum((out.parent / shard['path']).stat().st_size
                                 for shard in shards),
        },
    }
    write_json(out, document, config, [*protected, *(_protected_extra(config))])
    load_enriched_bge(out, pool, material)
    return document, {'encoded_shards': len(shards), 'reused_shards': 0,
                      'encoded_records': encoded_records, 'reused_records': 0}


def _protected_extra(config):
    return [reference_path(reference) for reference in config['references'].values()]


def load_enriched_bge(out, pool, material):
    out = Path(out)
    index = read_json(out)
    if (index.get('schema_version') != SCHEMA_VERSION
            or index.get('kind') != 'complete enriched BGE development embeddings'
            or index.get('material') != material
            or index.get('material_fingerprint') != fingerprint(material)):
        raise PilotError('enriched BGE index identity/source/model/settings drift')
    matrices, shards = [], []
    shard_size = material['inference']['shard_size']
    for number, start in enumerate(range(0, len(pool.ids), shard_size)):
        stop = min(start + shard_size, len(pool.ids))
        name = f'bge-{number:03d}.npz'
        expected = _shard_metadata(pool, fingerprint(material), start, stop)
        path = out.parent / name
        matrix = _read_shard(path, expected)
        matrices.append(matrix)
        shards.append({'path': name, 'sha256': sha256(path), **expected})
    if index.get('shards') != shards:
        raise PilotError('enriched BGE index shard/payload checksums differ')
    combined = np.concatenate(matrices)
    payload_identity = _content_descriptor(pool, combined, material)
    if (index.get('payload_identity') != payload_identity
            or index.get('identity') != fingerprint(payload_identity)
            or index.get('ids') != list(pool.ids)
            or index.get('text_fingerprints') != [list(pair) for pair in pool.text_fingerprints]):
        raise PilotError('enriched BGE content identity/payload checksum mismatch')
    stats = index.get('text_stats')
    if not isinstance(stats, dict):
        raise PilotError('enriched BGE text statistics are missing')
    counts = stats.get('token_counts')
    truncated = stats.get('truncated_ids')
    if (not isinstance(counts, list) or len(counts) != len(pool.ids)
            or any(type(value) is not int or value < 1 for value in counts)
            or not isinstance(truncated, list)):
        raise PilotError('enriched BGE text statistics are invalid')
    store = EnrichedBgeStore(
        pool=pool, matrix=combined, identity=index['identity'],
        payload_identity=payload_identity, token_counts=tuple(counts),
        truncated_ids=frozenset(truncated))
    return store
