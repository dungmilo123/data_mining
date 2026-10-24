"""Pinned, frozen title inference with a canonical CPU execution profile.

Sentence Transformers 6.2.0's native saved transformer/pooling modules are used.
No assignment-data fit, prompt, gradient, quantization or dimension truncation is
permitted. MPNet uses masked mean pooling; BGE uses CLS. Asset acquisition is a
separate explicit network stage from local-only inference.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
import io
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import tempfile
import time

import numpy as np

from .data import sha256
from .semantic import ENCODERS, SemanticError, protocol_defaults, read_json
from .semantic_io import atomic_write, check_destination, write_json
from .splits import fingerprint, normalize_title

EMBEDDING_CACHE_VERSION = 2
PAYLOAD_FORMAT = 'reading-priority-vector-payload-v1'
CONTENT_FORMAT = 'reading-priority-embedding-content-v2'


class EmbeddingError(SemanticError):
    """Invalid asset identity, extraction profile, source alignment or vectors."""


def vector_payload_sha256(matrix, ids):
    """Hash exact values and alignment, independently of numerical tolerances.

    Serialization is domain UTF-8 + NUL, unsigned 8-byte big-endian header
    length, compact sorted-key UTF-8 JSON header, then C-order little-endian
    IEEE float bytes. The header binds format, dtype (<f4 or <f8), 2-D shape,
    C layout and the exact ordered string IDs. Endianness/memory layout alone
    are canonicalized; precision, row order and every value bit are retained.
    No rounding, normalization, approximate equality or tolerance is used.
    """
    ids = tuple(ids)
    if (not isinstance(matrix, np.ndarray) or matrix.ndim != 2
            or matrix.dtype.kind != 'f' or matrix.dtype.itemsize not in (4, 8)):
        raise EmbeddingError('payload hashing requires a 2-D float32/float64 matrix')
    if (matrix.shape[0] != len(ids) or len(ids) != len(set(ids))
            or any(not isinstance(i, str) or not i.strip() for i in ids)):
        raise EmbeddingError('payload hashing requires unique row-aligned string IDs')
    if not np.isfinite(matrix).all():
        raise EmbeddingError('payload hashing rejects nonfinite vectors')
    dtype = matrix.dtype.newbyteorder('<')
    header = json.dumps({'format': PAYLOAD_FORMAT, 'dtype': dtype.str,
                         'shape': list(matrix.shape), 'order': 'C', 'ids': list(ids)},
                        sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                        allow_nan=False).encode('utf-8')
    digest = hashlib.sha256(PAYLOAD_FORMAT.encode('utf-8') + b'\0')
    digest.update(len(header).to_bytes(8, 'big'))
    digest.update(header)
    digest.update(np.ascontiguousarray(matrix, dtype=dtype).tobytes(order='C'))
    return digest.hexdigest()


def content_descriptor(pool, matrices, material_identity):
    return {'format': CONTENT_FORMAT, 'material_sha256': material_identity,
            'source_title_sha256': fingerprint(pool.fingerprints),
            'encoders': [{'encoder': name, 'payload_sha256': vector_payload_sha256(matrices[name], pool.ids)}
                         for name in ('mpnet', 'bge')]}


def validate_profile(encoder_id, profile, inference):
    if encoder_id not in ENCODERS or profile != ENCODERS[encoder_id]:
        raise EmbeddingError('unsupported encoder/revision/pooling/dimension profile')
    if inference != protocol_defaults()['inference']:
        raise EmbeddingError('unsupported inference profile; canonical CPU settings required')


def validate_vectors(matrix, ids, dimension=768, tolerance=1e-5):
    ids = tuple(ids)
    if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i for i in ids):
        raise EmbeddingError('vector IDs must be unique nonempty strings')
    if not isinstance(matrix, np.ndarray) or matrix.dtype != np.float32:
        raise EmbeddingError('vectors must be a float32 NumPy array')
    if matrix.shape != (len(ids), dimension):
        raise EmbeddingError(f'vector shape {matrix.shape} != {(len(ids), dimension)}')
    if not np.isfinite(matrix).all():
        raise EmbeddingError('vectors contain nonfinite values')
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    invalid = np.flatnonzero((norms == 0) | (np.abs(norms - 1.0) > tolerance))
    if invalid.size:
        raise EmbeddingError(f'nonunit/zero vectors for IDs {[ids[i] for i in invalid[:10]]}')
    return matrix


def configure_runtime(inference):
    import torch
    if inference != protocol_defaults()['inference']:
        raise EmbeddingError('unsupported inference profile')
    torch.set_num_threads(1)
    # Interop may only be set once, so verify before trying to change it.
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.manual_seed(inference['seed'])
    np.random.seed(inference['seed'])
    torch.use_deterministic_algorithms(True)


class FrozenEncoder:
    def __init__(self, model, encoder_id, profile, inference):
        import torch
        validate_profile(encoder_id, profile, inference)
        configure_runtime(inference)
        if model.get_embedding_dimension() != profile['dimension']:
            raise EmbeddingError('loaded encoder dimension differs from pinned profile')
        if model.max_seq_length != profile['max_tokens']:
            raise EmbeddingError('loaded truncation differs from pinned profile')
        pooling = model[1].get_config_dict()
        if pooling.get('pooling_mode') != profile['pooling']:
            raise EmbeddingError('loaded pooling differs from native pinned profile')
        tokenizer = model.tokenizer
        expected_class = 'MPNetTokenizer' if encoder_id == 'mpnet' else 'BertTokenizer'
        tokenizer_class = type(tokenizer).__name__
        if tokenizer_class not in (expected_class, expected_class + 'Fast'):
            raise EmbeddingError(f'unexpected tokenizer class: {tokenizer_class}')
        if getattr(tokenizer, 'truncation_side', None) != 'right':
            raise EmbeddingError('tokenizer must use native right truncation')
        model.to(device='cpu', dtype=torch.float32)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
            if parameter.dtype != torch.float32 or parameter.device.type != 'cpu':
                raise EmbeddingError('model parameters must be float32 CPU')
        model.prompts = {}
        model.default_prompt_name = None
        model.truncate_dim = None
        self.model, self.profile, self.inference = model, dict(profile), dict(inference)
        self.identity = {
            'encoder_id': encoder_id, 'profile': dict(profile),
            'tokenizer_class': tokenizer_class, 'pooling': pooling,
            'max_tokens': model.max_seq_length, 'dtype': 'float32', 'device': 'cpu',
            'prompt': '', 'threads': torch.get_num_threads(),
            'interop_threads': torch.get_num_interop_threads(),
        }

    def encode(self, titles, ids):
        import torch
        titles, ids = tuple(titles), tuple(ids)
        if len(titles) != len(ids) or not titles:
            raise EmbeddingError('encoding requires aligned nonempty titles and IDs')
        if any(not isinstance(title, str) or not title.strip() for title in titles):
            raise EmbeddingError('encoding requires original nonempty titles')
        if len(set(ids)) != len(ids):
            raise EmbeddingError('duplicate encoding IDs')
        with torch.inference_mode():
            matrix = self.model.encode(
                list(titles), prompt='', prompt_name=None,
                batch_size=self.inference['batch_size'], show_progress_bar=False,
                output_value='sentence_embedding', precision='float32',
                convert_to_numpy=True, convert_to_tensor=False, device='cpu',
                normalize_embeddings=True, truncate_dim=None)
        return validate_vectors(matrix, ids, self.profile['dimension'],
                                self.inference['norm_tolerance'])


def _git_blob(path):
    size = path.stat().st_size
    digest = hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _payload_files(directory):
    return {str(p.relative_to(directory)): p for p in directory.rglob('*')
            if p.is_file() and '.cache' not in p.relative_to(directory).parts
            and p.name != 'asset-manifest.json'}


def _asset_entry(directory, encoder_id, profile, upstream):
    """Bind downloaded bytes to the pinned revision's git/LFS metadata."""
    files = _payload_files(directory)
    required = {'config.json', 'modules.json', '1_Pooling/config.json',
                'sentence_bert_config.json', 'tokenizer_config.json',
                'tokenizer.json', 'README.md', 'model.safetensors'}
    missing = required - files.keys()
    if missing:
        raise EmbeddingError(f'{encoder_id}: missing pinned assets: {sorted(missing)}')
    if set(files) != set(upstream):
        raise EmbeddingError(f'{encoder_id}: downloaded asset listing differs from pinned revision')
    assets = {}
    for name, path in sorted(files.items()):
        identity = upstream[name]
        if path.is_symlink():
            raise EmbeddingError(f'asset must be a self-contained file: {name}')
        digest = sha256(path)
        if identity.get('lfs_sha256'):
            matches = digest == identity['lfs_sha256']
        else:
            matches = _git_blob(path) == identity.get('blob_id')
        if not matches or path.stat().st_size != identity['size']:
            raise EmbeddingError(f'{encoder_id}: upstream asset checksum/size mismatch: {name}')
        assets[name] = {'sha256': digest, 'size': path.stat().st_size, **identity}
    import yaml
    card = files['README.md'].read_text(encoding='utf-8')
    pieces = card.split('---', 2)
    metadata = yaml.safe_load(pieces[1]) if len(pieces) == 3 and not pieces[0].strip() else {}
    if not isinstance(metadata, dict) or str(metadata.get('license', '')).lower() != profile['license'].lower():
        raise EmbeddingError(f'{encoder_id}: pinned card license metadata mismatch')
    pool = read_json(files['1_Pooling/config.json'])
    key = 'pooling_mode_mean_tokens' if profile['pooling'] == 'mean' else 'pooling_mode_cls_token'
    if pool.get('word_embedding_dimension') != 768 or pool.get(key) is not True:
        raise EmbeddingError(f'{encoder_id}: native pooling asset differs from profile')
    if read_json(files['sentence_bert_config.json']).get('max_seq_length') != profile['max_tokens']:
        raise EmbeddingError(f'{encoder_id}: native truncation asset differs from profile')
    return {
        'encoder_id': encoder_id, 'profile': dict(profile), 'assets': assets,
        'provenance': {
            'source': f"https://huggingface.co/{profile['model']}/tree/{profile['revision']}",
            'card': f"https://huggingface.co/{profile['model']}/blob/{profile['revision']}/README.md",
            'license': profile['license'],
            'standalone_license_files': [name for name in files if name.upper().startswith('LICENSE')],
            'license_attribution': 'Pinned model-card metadata; no standalone BGE LICENSE is required or claimed.',
            'training_provenance': 'Upstream general-purpose pretrained encoder; see fingerprinted model card. No assignment-paper abstracts acquired.',
        },
        'asset_bytes': sum(item['size'] for item in assets.values()),
    }


def verify_assets(directory, entry, encoder_id, profile):
    if entry.get('encoder_id') != encoder_id or entry.get('profile') != profile:
        raise EmbeddingError(f'{encoder_id}: asset profile/revision mismatch')
    directory = Path(directory)
    if not directory.is_dir():
        raise EmbeddingError(f'missing assets for {encoder_id}: restore with acquire-models')
    upstream = {name: {key: record[key] for key in ('blob_id', 'lfs_sha256', 'size')}
                for name, record in entry['assets'].items()}
    actual = _asset_entry(directory, encoder_id, profile, upstream)
    if actual != entry:
        raise EmbeddingError(f'{encoder_id}: local asset manifest drift')
    return entry


def acquire_models(config, model_dir, out):
    """Only this stage calls the Hub; publish each encoder atomically."""
    from huggingface_hub import HfApi, snapshot_download
    model_dir, out = Path(model_dir), Path(out)
    check_destination(model_dir, [out])
    check_destination(out, [model_dir])
    started, cpu_started = time.perf_counter(), time.process_time()
    model_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for encoder_id, profile in config['encoders'].items():
        destination = model_dir / encoder_id
        check_destination(destination)
        if destination.exists():
            entry = read_json(destination / 'asset-manifest.json')
            verify_assets(destination, entry, encoder_id, profile)
            entries[encoder_id] = entry
            continue
        info = HfApi().model_info(profile['model'], revision=profile['revision'], files_metadata=True)
        if info.sha != profile['revision']:
            raise EmbeddingError(f'{encoder_id}: Hub resolved a different revision')
        upstream = {}
        for sibling in info.siblings:
            name = sibling.rfilename
            # Native text modules only; no alternative runtimes or duplicate weights.
            if name.startswith(('onnx/', 'openvino/')):
                continue
            if (name.endswith(('.json', '.txt', '.model')) or name in
                    ('README.md', 'LICENSE', 'LICENSE.txt', 'model.safetensors')):
                upstream[name] = {
                    'blob_id': sibling.blob_id, 'size': sibling.size,
                    'lfs_sha256': sibling.lfs.sha256 if sibling.lfs else None}
        with tempfile.TemporaryDirectory(prefix=f'.{encoder_id}-', dir=model_dir) as tmp:
            temporary = Path(tmp) / 'model'
            snapshot_download(profile['model'], revision=profile['revision'],
                              local_dir=temporary, allow_patterns=list(upstream),
                              max_workers=1)
            entry = _asset_entry(temporary, encoder_id, profile, upstream)
            write_json(temporary / 'asset-manifest.json', entry)
            os.replace(temporary, destination)
        entries[encoder_id] = entry
    document = {
        'schema_version': 1, 'kind': 'pinned semantic model assets',
        'model_dir': str(model_dir.resolve()), 'encoders': entries,
        'runtime': {'wall_seconds': time.perf_counter() - started,
                    'cpu_seconds': time.process_time() - cpu_started,
                    'host_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    'memory_method': 'Linux getrusage RUSAGE_SELF ru_maxrss (KiB)',
                    'asset_bytes': sum(e['asset_bytes'] for e in entries.values()),
                    'platform': platform.platform(), 'device': 'cpu'},
    }
    write_json(out, document, [model_dir])
    return document


def load_encoder(models, encoder_id, config):
    """Verified local-only loader; no opportunistic downloads are allowed."""
    from sentence_transformers import SentenceTransformer
    entry = models['encoders'][encoder_id]
    directory = Path(models['model_dir']) / encoder_id
    profile = config['encoders'][encoder_id]
    verify_assets(directory, entry, encoder_id, profile)
    model = SentenceTransformer(str(directory), device='cpu', local_files_only=True,
                                trust_remote_code=False, prompts={},
                                default_prompt_name=None, truncate_dim=None,
                                model_kwargs={'dtype': 'float32', 'attn_implementation': 'eager'})
    return FrozenEncoder(model, encoder_id, profile, config['inference'])


@dataclass(frozen=True)
class TitlePool:
    """Only exact unlabelled development identities/titles reach extraction."""
    titles: tuple[tuple[str, str], ...]
    reserved_ids: frozenset = frozenset()
    reserved_groups: frozenset = frozenset()

    def __post_init__(self):
        identities = []
        for identity, title in self.titles:
            if not isinstance(identity, str) or not identity.strip():
                raise EmbeddingError('title pool IDs must be nonempty strings')
            if not isinstance(title, str) or not title.strip():
                raise EmbeddingError('title pool titles must be nonempty strings')
            if identity in self.reserved_ids or normalize_title(title) in self.reserved_groups:
                raise EmbeddingError(f'reserved-final identity/title group in extraction: {identity}')
            identities.append(identity)
        if not identities or len(set(identities)) != len(identities):
            raise EmbeddingError('title pool must contain unique development IDs')
        if identities != sorted(identities):
            raise EmbeddingError('title pool must use canonical string-ID order')

    @property
    def ids(self):
        return tuple(identity for identity, _ in self.titles)

    @property
    def fingerprints(self):
        return tuple((identity, hashlib.sha256(title.encode('utf-8')).hexdigest())
                     for identity, title in self.titles)

    def request(self, papers):
        lookup = dict(self.titles)
        ids = tuple(p.id for p in papers)
        if len(ids) != len(set(ids)):
            raise EmbeddingError('duplicate requested embedding IDs')
        for paper in papers:
            if paper.id in self.reserved_ids or normalize_title(paper.title) in self.reserved_groups:
                raise EmbeddingError(f'reserved-final embedding request: {paper.id}')
            if paper.id not in lookup:
                raise EmbeddingError(f'missing/non-development embedding ID: {paper.id}')
            if paper.title != lookup[paper.id]:
                raise EmbeddingError(f'changed title for embedding ID: {paper.id}')
        return ids


def development_pool(context):
    """Read final membership/title groups only to exclude them, never labels."""
    records = {paper.id: paper for paper in context.papers}
    if len(records) != len(context.papers):
        raise EmbeddingError('duplicate source paper IDs')
    reserved_groups = frozenset(normalize_title(records[i].title) for i in context.reserved)
    titles = tuple(sorted((p.id, p.title) for p in context.papers if p.id not in context.reserved))
    if len(titles) != 2196:
        raise EmbeddingError('extraction requires the exact 2,196-paper development pool')
    return TitlePool(titles, context.reserved, reserved_groups)


class EmbeddingStore:
    """Validated matrices with explicit exact-ID/title lookup and request order."""
    def __init__(self, pool, matrices, matrix_ids, title_fingerprints, identity):
        if tuple(matrix_ids) != pool.ids:
            raise EmbeddingError('embedding cache IDs/order missing, extra or mismatched')
        if tuple(tuple(pair) for pair in title_fingerprints) != pool.fingerprints:
            raise EmbeddingError('embedding cache exact-title fingerprints differ')
        if set(matrices) != {'mpnet', 'bge'}:
            raise EmbeddingError('embedding cache requires both declared encoders')
        self.pool = pool
        self._index = {identity: index for index, identity in enumerate(pool.ids)}
        self._matrices = {}
        for name, matrix in matrices.items():
            validated = validate_vectors(matrix, pool.ids)
            # Immutable bytes prevent mutation through the caller's original
            # array (or setflags) after the content identity has been computed.
            self._matrices[name] = np.frombuffer(validated.tobytes(order='C'),
                                                dtype=np.float32).reshape(validated.shape)
        self._payload_identity = content_descriptor(pool, self._matrices, identity)
        self._identity = fingerprint(self._payload_identity)

    @property
    def identity(self):
        return self._identity

    @property
    def payload_identity(self):
        # Return a detached descriptor, so cache dependencies cannot be mutated.
        return json.loads(json.dumps(self._payload_identity))

    def lookup(self, encoder_id, papers):
        if encoder_id not in self._matrices:
            raise EmbeddingError(f'unknown encoder lookup {encoder_id}')
        papers = tuple(papers)
        ids = self.pool.request(papers)
        return self._matrices[encoder_id][[self._index[i] for i in ids]].copy()


def cache_material(config, config_checksum, models, pool, *, verify_model_files=True):
    from .semantic import semantic_source_fingerprint
    from .data import INPUTS, ROOT
    for name, profile in config['encoders'].items():
        if models['encoders'][name]['profile'] != profile:
            raise EmbeddingError('cached model profile differs from configured revision')
        if verify_model_files:
            verify_assets(Path(models['model_dir']) / name, models['encoders'][name], name, profile)
    return {
        'schema_version': EMBEDDING_CACHE_VERSION, 'configuration_checksum': config_checksum,
        'source_sha256': sha256(INPUTS['train.csv']),
        'titles': [list(pair) for pair in pool.fingerprints],
        'source_title_fingerprint': fingerprint(pool.fingerprints),
        'encoders': models['encoders'], 'inference': config['inference'],
        'software': {name: version(name) for name in (
            'sentence-transformers', 'torch', 'transformers', 'tokenizers',
            'huggingface-hub', 'safetensors', 'numpy')},
        'python': platform.python_version(), 'platform': platform.platform(),
        'machine': platform.machine(), 'processor': platform.processor(),
        'lock_sha256': sha256(ROOT / 'uv.lock'),
        'source_implementation_fingerprint': semantic_source_fingerprint(),
    }


def _shard_metadata(pool, material, encoder_id, start, stop):
    return {'schema_version': EMBEDDING_CACHE_VERSION, 'material_fingerprint': fingerprint(material),
            'encoder_id': encoder_id, 'start': start, 'stop': stop,
            'ids': list(pool.ids[start:stop]),
            'titles': [list(pair) for pair in pool.fingerprints[start:stop]]}


def _read_shard(path, expected):
    try:
        with np.load(path, allow_pickle=False) as bundle:
            if set(bundle.files) != {'vectors', 'metadata'}:
                raise EmbeddingError(f'invalid shard members: {path}')
            matrix = bundle['vectors']
            metadata = json.loads(bundle['metadata'].tobytes().decode('utf-8'))
    except (OSError, ValueError, KeyError, UnicodeDecodeError) as exc:
        raise EmbeddingError(f'missing/corrupt embedding shard {path}: {exc}') from exc
    digest = metadata.pop('vectors_sha256', None)
    if metadata != expected:
        raise EmbeddingError(f'embedding shard fingerprint mismatch: {path}')
    if vector_payload_sha256(matrix, expected['ids']) != digest:
        raise EmbeddingError(f'embedding vector payload checksum mismatch: {path}')
    return validate_vectors(matrix, expected['ids'])


def extract_cache(pool, material, out, encoder_factory, *, fresh=False, protected=()):
    """Extract/resume explicit 256-record units; never repair corrupt units."""
    out = Path(out)
    check_destination(out, protected)
    if fresh and (out.exists() or any(out.parent.glob('*-*.npz'))):
        raise EmbeddingError('fresh extraction requires a new cache destination')
    if out.exists():
        index = read_json(out)
        if index.get('schema_version') != EMBEDDING_CACHE_VERSION:
            raise EmbeddingError('stale embedding cache schema; use a fresh destination')
        if index.get('material') != material:
            raise EmbeddingError('embedding index fingerprint drift; use a fresh destination')
    started, cpu_started = time.perf_counter(), time.process_time()
    shards, encoder_checks = [], {}
    matrices = {'mpnet': [], 'bge': []}
    counts = {'encoded_shards': 0, 'reused_shards': 0, 'encoded_records': 0}
    for encoder_id in ('mpnet', 'bge'):
        encoder = None
        for number, start in enumerate(range(0, len(pool.ids), 256)):
            stop = min(start + 256, len(pool.ids))
            path = out.parent / f'{encoder_id}-{number:03d}.npz'
            check_destination(path, [*protected, out])
            expected = _shard_metadata(pool, material, encoder_id, start, stop)
            if path.exists():
                matrix = _read_shard(path, expected)
                counts['reused_shards'] += 1
            else:
                if encoder is None:
                    encoder = encoder_factory(encoder_id)
                    encoder_checks[encoder_id] = getattr(encoder, 'verification', {})
                pairs = pool.titles[start:stop]
                matrix = encoder.encode([title for _, title in pairs], [i for i, _ in pairs])
                validate_vectors(matrix, expected['ids'])
                metadata = {**expected, 'vectors_sha256': vector_payload_sha256(matrix, expected['ids'])}
                stream = io.BytesIO()
                np.savez_compressed(stream, vectors=matrix,
                                    metadata=np.frombuffer(json.dumps(metadata, sort_keys=True).encode(), dtype=np.uint8))
                atomic_write(path, stream.getvalue(), [*protected, out])
                matrix = _read_shard(path, expected)
                counts['encoded_shards'] += 1
                counts['encoded_records'] += stop - start
            shards.append({'path': path.name, 'sha256': sha256(path), **expected})
            matrices[encoder_id].append(matrix)
        del encoder
    payload_identity = content_descriptor(pool, {name: np.concatenate(parts) for name, parts in matrices.items()},
                                           fingerprint(material))
    document = {
        'schema_version': EMBEDDING_CACHE_VERSION, 'kind': 'complete development title embeddings',
        'material': material, 'material_fingerprint': fingerprint(material),
        'payload_identity': payload_identity, 'identity': fingerprint(payload_identity), 'shards': shards,
        'ids': list(pool.ids), 'title_fingerprints': [list(pair) for pair in pool.fingerprints],
        'encoder_verification': encoder_checks,
        'runtime': {
            **counts, 'wall_seconds': time.perf_counter() - started,
            'cpu_seconds': time.process_time() - cpu_started,
            'host_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'memory_method': 'Linux getrusage RUSAGE_SELF ru_maxrss (KiB)',
            'device': 'cpu', 'accelerator_memory': 'not applicable',
            'payload_bytes': sum((out.parent / s['path']).stat().st_size for s in shards),
        },
    }
    seconds = document['runtime']['wall_seconds']
    document['runtime']['encoded_records_per_second'] = counts['encoded_records'] / seconds if seconds else None
    # Verify before publishing an index. A compatible replay preserves its bytes.
    if out.exists():
        old = read_json(out)
        if (old['shards'] != shards or old.get('identity') != document['identity']
                or old.get('payload_identity') != payload_identity
                or old.get('material_fingerprint') != fingerprint(material)):
            raise EmbeddingError('complete embedding index payload checksums drifted')
        return old, counts
    write_json(out, document, protected)
    return document, counts


def load_cache(out, pool, material):
    """Cache-only: all shards are required and no encoder can be called here."""
    out = Path(out)
    index = read_json(out)
    if (index.get('schema_version') != EMBEDDING_CACHE_VERSION or index.get('material') != material
            or index.get('material_fingerprint') != fingerprint(material)):
        raise EmbeddingError('embedding index identity/source/model/settings/software drift')
    expected_shards, matrices = [], {'mpnet': [], 'bge': []}
    for encoder_id in matrices:
        for number, start in enumerate(range(0, len(pool.ids), 256)):
            stop = min(start + 256, len(pool.ids))
            name = f'{encoder_id}-{number:03d}.npz'
            metadata = _shard_metadata(pool, material, encoder_id, start, stop)
            path = out.parent / name
            matrix = _read_shard(path, metadata)
            expected_shards.append({'path': name, 'sha256': sha256(path), **metadata})
            matrices[encoder_id].append(matrix)
    if index.get('shards') != expected_shards:
        raise EmbeddingError('embedding index shard/payload checksums differ')
    store = EmbeddingStore(pool, {name: np.concatenate(parts) for name, parts in matrices.items()},
                           index['ids'], index['title_fingerprints'], fingerprint(material))
    if index.get('identity') != store.identity or index.get('payload_identity') != store.payload_identity:
        raise EmbeddingError('embedding content identity/payload checksum mismatch')
    return store


def encode_development(config, checksum, models, out, *, fresh=False, protected=()):
    """Run native offline inference; RSS is process-lifetime peak in Linux KiB.

    Smoke titles are the first three canonical development IDs. Repeat inference
    is compared at the predeclared 1e-6 absolute/relative tolerance. It is an
    encoder check, not a supervised performance result.
    """
    from .semantic import load_protocol
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    pool = development_pool(load_protocol(config))
    material = cache_material(config, checksum, models, pool)
    def factory(name):
        started = time.perf_counter()
        encoder = load_encoder(models, name, config)
        pairs = pool.titles[:3]
        ids, titles = [i for i, _ in pairs], [t for _, t in pairs]
        first, repeat = encoder.encode(titles, ids), encoder.encode(titles, ids)
        inference = config['inference']
        if not np.allclose(first, repeat, atol=inference['repeat_atol'], rtol=inference['repeat_rtol']):
            raise EmbeddingError(f'{name}: same-profile real encoder repeat tolerance failed')
        encoder.verification = {
            'ids': ids, 'title_fingerprints': list(pool.fingerprints[:3]),
            'identity': encoder.identity, 'shape': list(first.shape),
            'max_abs_repeat_difference': float(np.max(np.abs(first - repeat))),
            'max_norm_error': float(np.max(np.abs(np.linalg.norm(first, axis=1) - 1))),
            'atol': inference['repeat_atol'], 'rtol': inference['repeat_rtol'],
            'wall_seconds': time.perf_counter() - started,
        }
        return encoder
    return extract_cache(pool, material, out, factory, fresh=fresh, protected=protected)
