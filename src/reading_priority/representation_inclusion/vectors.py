"""Schema-2 registry-aware native vectors and separate supervised identities."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

from ..data import sha256
from ..embeddings import vector_payload_sha256
from ..splits import fingerprint
from .config import REGISTRY, RepresentationError, profiles, read_json
from .io import publish, write_json
from .protocol import seal, verify_seal


def validate_vectors(matrix, ids, candidate, *, nondegenerate=True):
    ids = tuple(ids)
    if candidate not in REGISTRY:
        raise RepresentationError('unregistered vector candidate')
    if (not isinstance(matrix, np.ndarray) or matrix.dtype != np.dtype('float32')
            or matrix.shape != (len(ids), REGISTRY[candidate]['dimension'])
            or not ids or len(set(ids)) != len(ids)
            or any(not isinstance(i, str) or not i for i in ids)
            or not np.isfinite(matrix).all()):
        raise RepresentationError('vector dtype/dimension/finite/ID alignment failure')
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    if np.any(norms == 0):
        raise RepresentationError('zero native vector')
    if candidate in ('A', 'D') and np.any(np.abs(norms - 1) > 1e-5):
        raise RepresentationError('native normalization mismatch')
    if nondegenerate and len(ids) > 1 and (np.unique(matrix, axis=0).shape[0] < 2
                                          or not np.any(np.var(matrix.astype(np.float64), axis=0) > 0)):
        raise RepresentationError('constant/degenerate native vectors')
    return matrix


def supervised_features(matrix):
    # Exactly the accepted transformation, including its arithmetic conventions.
    from sklearn.preprocessing import normalize
    return normalize(matrix.astype(np.float64), norm='l2', copy=True)


def extraction_material(candidate, rows, *, population_identity, models_identity,
                        runtime, source, protocol_identity, phase='development'):
    if candidate not in ('B', 'C', 'D') or phase != 'development':
        raise RepresentationError('new vectors require B/C/D development identity')
    return {'schema_version': 2, 'format': 'change10-representation-native-v2',
            'candidate': candidate, 'registry': REGISTRY[candidate],
            'profile': profiles()[candidate], 'phase': phase,
            'population_identity': population_identity, 'rows': rows,
            'models_identity': models_identity, 'runtime': runtime, 'source': source,
            'protocol_identity': protocol_identity}


def shard_metadata(material, start, stop):
    return {'schema_version': 2, 'material_identity': fingerprint(material),
            'candidate': material['candidate'], 'start': start, 'stop': stop,
            'rows': material['rows'][start:stop]}


def shard_bytes(matrix, metadata):
    ids = [r['id'] for r in metadata['rows']]
    metadata = {**metadata, 'native_payload_sha256': vector_payload_sha256(matrix, ids)}
    stream = io.BytesIO()
    np.savez_compressed(stream, vectors=matrix,
                        metadata=np.array(json.dumps(metadata, sort_keys=True, allow_nan=False)))
    return stream.getvalue()


def load_shard(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise RepresentationError('missing/aliased vector shard')
    try:
        with np.load(path, allow_pickle=False) as document:
            if set(document.files) != {'vectors', 'metadata'}:
                raise RepresentationError('partial vector shard schema')
            matrix = document['vectors']
            metadata = json.loads(str(document['metadata'].item()))
        digest = metadata.pop('native_payload_sha256', None)
        if metadata != expected:
            raise RepresentationError('incompatible shard dependency/row/title alignment')
        ids = [r['id'] for r in expected['rows']]
        validate_vectors(matrix, ids, expected['candidate'])
        if vector_payload_sha256(matrix, ids) != digest:
            raise RepresentationError('vector payload corruption')
        return matrix
    except (OSError, ValueError, KeyError) as exc:
        raise RepresentationError(f'invalid/corrupt/partial vector shard: {path}: {exc}') from exc


def descriptor(material, matrix):
    ids = [r['id'] for r in material['rows']]
    return {'format': 'change10-representation-content-v2', 'schema_version': 2,
            'material_identity': fingerprint(material), 'candidate': material['candidate'],
            'native_payload_sha256': vector_payload_sha256(matrix, ids),
            'supervised_normalization': 'float64-l2',
            'feature_payload_sha256': vector_payload_sha256(supervised_features(matrix), ids)}


def extract_shards(material, directory, run, encode, *, stop_after=None):
    """Commit complete shards only. Callback cannot receive labels or metadata."""
    directory, run = Path(directory), Path(run)
    rows = material['rows']
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise RepresentationError('extraction requires aligned unique rows')
    if material['profile'] != profiles()[material['candidate']]:
        raise RepresentationError('unsealed extraction profile')
    matrices, shards = [], []
    fresh = reused = 0
    for start in range(0, len(rows), 128):
        stop = min(start + 128, len(rows))
        metadata = shard_metadata(material, start, stop)
        path = directory / f'shard-{start:05d}-{stop:05d}.npz'
        if path.exists():
            matrix = load_shard(path, metadata)
            reused += 1
        else:
            matrix = encode(rows[start:stop])
            validate_vectors(matrix, [r['id'] for r in rows[start:stop]], material['candidate'])
            publish(path, shard_bytes(matrix, metadata), run)
            fresh += 1
        matrices.append(matrix)
        shards.append({'path': path.name, 'sha256': sha256(path), 'start': start, 'stop': stop})
        if stop_after is not None and fresh >= stop_after:
            return {'state': 'interrupted-after-complete-shard', 'fresh': fresh, 'reused': reused}
    matrix = np.concatenate(matrices, axis=0)
    validate_vectors(matrix, [r['id'] for r in rows], material['candidate'])
    content = descriptor(material, matrix)
    document = seal({'schema_version': 2, 'material': material, 'content': content,
                     'content_identity': fingerprint(content), 'shards': shards,
                     'state': 'embeddings-complete'})
    index_path = directory / 'index.json'
    if index_path.exists():
        if read_json(index_path) != document:
            raise RepresentationError('incompatible completed vector index')
    else:
        write_json(index_path, document, run)
    return document


def load_vectors(index_path, material):
    index_path = Path(index_path)
    document = read_json(index_path)
    verify_seal(document)
    if document.get('material') != material or document.get('state') != 'embeddings-complete':
        raise RepresentationError('incompatible vector index/material/phase')
    expected_ranges = [(start, min(start + 128, len(material['rows'])))
                       for start in range(0, len(material['rows']), 128)]
    if [(s['start'], s['stop']) for s in document['shards']] != expected_ranges:
        raise RepresentationError('missing/reordered vector shards')
    matrices = []
    for entry in document['shards']:
        expected_name = f'shard-{entry["start"]:05d}-{entry["stop"]:05d}.npz'
        if entry['path'] != expected_name:
            raise RepresentationError('invalid vector shard path')
        path = index_path.parent / expected_name
        if not path.is_file() or sha256(path) != entry['sha256']:
            raise RepresentationError('missing/corrupt vector shard bytes')
        matrices.append(load_shard(path, shard_metadata(material, entry['start'], entry['stop'])))
    matrix = np.concatenate(matrices, axis=0)
    content = descriptor(material, matrix)
    if document['content'] != content or document['content_identity'] != fingerprint(content):
        raise RepresentationError('native/feature content identity drift')
    return np.frombuffer(matrix.tobytes(), dtype='<f4').reshape(matrix.shape), document
