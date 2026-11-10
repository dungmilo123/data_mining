"""Local instruction-model rating teacher: label-safe dispatcher.

This is the only component of the local-teacher slice that holds the original
rating labels.  It builds the fixed selection folds with the frozen BGE title
retrieval index, sends one serial worker request per fold/stage, chooses one
selection/ordering policy from inner rows only, freezes that choice, and only
then builds the full-outer-fit requests and scores the outer rows.

The worker owns the quantized instruction model, prompt rendering, one-forward
classification and all per-query caches.  It never receives an original train
CSV, query labels, gains, venue/year metadata or external enrichment.  Before
any scored request this dispatcher verifies every local model-manifest file
hash once (streamed, never loading a shard into RAM) and binds the exact
source/model/input identities into each request, the cache identity and the
receipt.  There is no partial-query scoring, network/model-download fallback,
CPU fallback, upload or source-data mutation in this module; the parent cgroup
launch is the resource authority and the parent-owned runtime/manifest are
inputs here.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np

from reading_priority import data, metric, splits
from reading_priority.goal import (binary_encoder, finetune, policy, protocol,
                                   retrieval_data, runner)
from reading_priority.goal.binary_encoder import _file_sha256, _write_json_atomic

PYTHON = ROOT / 'runtimes' / 'local_teacher' / '.venv' / 'bin' / 'python'
WORKER = ROOT / 'runtimes' / 'local_teacher' / 'teacher_worker.py'
DOWNLOADER = ROOT / 'scripts' / 'goal_local_teacher_download.py'
RUNTIME_PYPROJECT = ROOT / 'runtimes' / 'local_teacher' / 'pyproject.toml'
RUNTIME_LOCK = ROOT / 'runtimes' / 'local_teacher' / 'uv.lock'
ROOT_LOCK = ROOT / 'uv.lock'
TITLE_VECTORS = ROOT / 'artifacts' / 'goal' / 'embeddings' / 'bge-titles.npz'
CACHE_ROOT = ROOT / 'artifacts' / 'goal' / 'local-teacher'

ARCHITECTURE = 'local-instruction-model-title-reference-rating'
MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
LICENSE = 'Apache-2.0'
LICENSE_URL = f'https://huggingface.co/{MODEL}/raw/{REVISION}/LICENSE'
PROTOCOL_DIGEST = 'b72343caae17201b465c01c23cb08d40080a8dc7d364526ca533fc12a02b281a'
INNER_SIZE = 298
REFERENCE_COUNT = 12
MAX_LENGTH = 2048
MEMORY_FRACTION = .6
MODEL_SEED = 20261030
STAGES = ('inner', 'full')
MODES = ('rated', 'neutral')
FRACTIONS = (.4, .5, .6, .66, .7, .75, .8, .9, 1.0)
BLEND_WEIGHTS = (0, .5, .75, 1)
ORDER = 'blend'
# BGE retrieval provenance copied from the existing frozen title cache, not a
# new model acquisition: the same pinned vectors used by the goal search.
RETRIEVAL_MODEL = 'BAAI/bge-base-en-v1.5'
RETRIEVAL_REVISION = 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'
RETRIEVAL_LICENSE = 'MIT'

REQUEST_KEYS = ('schema_version', 'kind', 'source_sha256', 'protocol_digest',
                'fold_seed', 'stage', 'mode', 'model_manifest',
                'model_manifest_sha256', 'fit', 'queries', 'hyper')
FIT_KEYS = ('id', 'title', 'group', 'label')
QUERY_KEYS = ('id', 'title', 'group', 'references')
HYPER_KEYS = ('references', 'max_length', 'memory_fraction', 'seed')
AGGREGATE_KEYS = ('schema_version', 'kind', 'request_sha256', 'source_sha256',
                  'model_manifest_sha256', 'fold_seed', 'stage', 'mode', 'rows',
                  'resources')
ROW_KEYS = ('id', 'references', 'class_logits', 'class_probs', 'digit_mass',
            'tokens')
MODEL_MANIFEST_KEYS = ('schema_version', 'kind', 'model', 'revision', 'license',
                       'license_url', 'snapshot_path', 'files')
HEX = frozenset('0123456789abcdef')


def digest(value):
    """Canonical JSON SHA256, matching ``worker.digest``."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('ascii')).hexdigest()


def display_path(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _sha256_hex(value, name):
    if (not isinstance(value, str) or len(value) != 64
            or any(character not in HEX for character in value)):
        raise ValueError(f'{name} must be a lowercase hex SHA256')
    return value


def _nonempty_string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a nonempty string')
    return value


def _int(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{name} must be an integer')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    if maximum is not None and value > maximum:
        raise ValueError(f'{name} must be <= {maximum}')
    return value


def _float(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _stream_sha256(path):
    """One bounded-memory hash pass; never reads a model shard into RAM."""
    path = Path(path)
    size = path.stat().st_size
    hasher = hashlib.sha256()
    observed = 0
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            hasher.update(chunk)
            observed += len(chunk)
    if observed != size or path.stat().st_size != size:
        raise ValueError(f'file changed while hashing: {path}')
    return hasher.hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key {key!r}')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f'non-finite JSON constant {value!r}')


@functools.lru_cache(maxsize=1)
def worker_module():
    """Import the worker's pure helpers; heavy imports stay inside the worker CLI."""
    if not WORKER.is_file():
        raise FileNotFoundError(
            f'missing local-teacher worker {display_path(WORKER)}; the parent '
            'owns runtime creation and model acquisition')
    spec = importlib.util.spec_from_file_location('goal_local_teacher_worker', WORKER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot import worker helpers from {WORKER}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def request_digest(request):
    """Digest of the whole request; the request has no digest field."""
    return digest(request)


def source_provenance():
    """Hash this dispatcher, the worker, both runtime locks and reused helpers.

    The parent-owned downloader and runtime lock are included only when they
    exist; the parent may create them before the first scored job.
    """
    paths = [Path(__file__).resolve(), WORKER, RUNTIME_PYPROJECT, ROOT_LOCK,
             Path(protocol.__file__), Path(retrieval_data.__file__),
             Path(finetune.__file__), Path(policy.__file__),
             Path(runner.__file__), Path(metric.__file__), Path(splits.__file__),
             Path(data.__file__), Path(binary_encoder.__file__)]
    for optional in (DOWNLOADER, RUNTIME_LOCK):
        if optional.is_file():
            paths.append(optional)
    missing = [display_path(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'missing source provenance files: {missing}')
    return {display_path(path): _file_sha256(path) for path in paths}


def verify_model_manifest(path):
    """Verify every manifest file byte/hash exactly once per job.

    Returns the verified identity used by request/cache/receipt binding.  The
    worker re-checks identity, path, existence and sizes before loading, but it
    never has to re-hash the full snapshot for every query.
    """
    path = Path(path)
    if not path.is_absolute():
        raise ValueError('model manifest path must be absolute')
    if not path.is_file():
        raise FileNotFoundError(f'missing model manifest: {display_path(path)}')
    raw = path.read_bytes()
    manifest_sha256 = hashlib.sha256(raw).hexdigest()
    try:
        payload = json.loads(raw.decode('utf-8'),
                             object_pairs_hook=_unique_object,
                             parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f'invalid model manifest JSON: {display_path(path)}') from error
    if not isinstance(payload, dict):
        raise ValueError('model manifest must be a JSON object')
    missing = [key for key in MODEL_MANIFEST_KEYS if key not in payload]
    if missing:
        raise ValueError(f'model manifest is missing fields {missing}')
    if payload['schema_version'] != 1 or type(payload['schema_version']) is not int:
        raise ValueError('model manifest schema_version must be integer 1')
    if payload['kind'] != 'local-teacher-model-manifest':
        raise ValueError('model manifest kind is not local-teacher-model-manifest')
    if payload['model'] != MODEL or payload['revision'] != REVISION:
        raise ValueError(f'model manifest must pin {MODEL} at {REVISION}')
    if payload['license'] != LICENSE:
        raise ValueError(f'model manifest license must be {LICENSE}')
    license_url = payload['license_url']
    expected_prefix = f'https://huggingface.co/{MODEL}/raw/{REVISION}/'
    if (not isinstance(license_url, str) or not license_url.startswith(expected_prefix)
            or not license_url.endswith('/LICENSE')):
        raise ValueError(f'model manifest license_url must be a pinned raw LICENSE URL '
                         f'under {expected_prefix}')
    snapshot = payload['snapshot_path']
    if not isinstance(snapshot, str) or not Path(snapshot).is_absolute():
        raise ValueError('model manifest snapshot_path must be an absolute directory')
    snapshot_path = Path(snapshot)
    if not snapshot_path.is_dir():
        raise ValueError(f'model manifest snapshot_path is not a directory: {snapshot}')
    files = payload['files']
    if not isinstance(files, dict) or not files:
        raise ValueError('model manifest files must be a nonempty object')
    verified = {}
    seen = set()
    for name, entry in files.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f'invalid model manifest file name {name!r}')
        if '\\' in name:
            raise ValueError(f'model manifest file name must use forward slashes: {name!r}')
        relative = PurePosixPath(name)
        if (relative.is_absolute() or any(part in ('', '.', '..') for part in relative.parts)
                or str(relative) != name):
            raise ValueError(f'model manifest file name is not a normalized relative '
                             f'path: {name!r}')
        if not isinstance(entry, dict) or 'sha256' not in entry or 'bytes' not in entry:
            raise ValueError(f'model manifest files[{name!r}] needs sha256 and bytes')
        expected_sha = _sha256_hex(entry['sha256'], f'files[{name!r}].sha256')
        expected_bytes = _int(entry['bytes'], f'files[{name!r}].bytes', minimum=0)
        # Hugging Face snapshot files are normally symlinks into the cache's
        # blob directory, so hash the resolved bytes without requiring the
        # target to live under snapshot_path.  The filename itself is still
        # confined to a normalized relative path.
        target = snapshot_path / name
        if not target.is_file():
            raise ValueError(f'model manifest file is missing: {name!r}')
        actual_bytes = target.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(f'model manifest size mismatch for {name!r}: '
                             f'{actual_bytes} != {expected_bytes}')
        actual_sha = _stream_sha256(target)
        if actual_sha != expected_sha:
            raise ValueError(f'model manifest hash mismatch for {name!r}')
        if name in seen:
            raise ValueError(f'model manifest lists one file twice: {name!r}')
        seen.add(name)
        verified[name] = {'sha256': actual_sha, 'bytes': actual_bytes}

    names = set(verified)
    required_names = ('config.json', 'model.safetensors.index.json',
                      'tokenizer.json', 'tokenizer_config.json', 'LICENSE',
                      'README.md')
    missing = [name for name in required_names if name not in names]
    if missing:
        raise ValueError(f'model manifest is missing required files: {missing}')
    shards = [name for name in names
              if name.endswith('.safetensors') and not name.endswith('.index.json')]
    if len(shards) != 3:
        raise ValueError(f'model manifest must include exactly 3 safetensors shards, '
                         f'found {len(shards)}')
    return {
        'manifest_path': str(path.resolve()),
        'manifest_sha256': manifest_sha256,
        'model': payload['model'],
        'revision': payload['revision'],
        'license': payload['license'],
        'license_url': license_url,
        'snapshot_path': str(snapshot_path),
        'files': verified,
        'files_digest': digest(verified),
        'total_bytes': sum(entry['bytes'] for entry in verified.values()),
    }


def parse_seeds(value):
    """Accept ``full`` or a comma list restricted to the fixed selection seeds."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError('seeds must be "full" or a comma-separated list')
    if value.strip() == 'full':
        return tuple(protocol.SEEDS)
    parts = [part.strip() for part in value.split(',')]
    if any(not part for part in parts):
        raise ValueError(f'invalid seed list {value!r}')
    seeds = []
    for part in parts:
        try:
            seed = int(part)
        except ValueError as error:
            raise ValueError(f'invalid seed {part!r}') from error
        if seed not in protocol.SEEDS:
            raise ValueError('only the fixed selection seeds 42..61 may be requested')
        seeds.append(seed)
    if len(set(seeds)) != len(seeds):
        raise ValueError('seeds must not repeat')
    return tuple(sorted(seeds))


def load_split_manifest(dataset):
    """Load and verify the frozen 20-split selection manifest exactly once."""
    path = protocol.manifest_path('selection')
    if not path.is_file():
        raise FileNotFoundError(
            f'missing fixed selection manifest {display_path(path)}; this dispatcher '
            'does not create or repair protocol manifests')
    built = protocol.load_manifest(dataset, path)
    manifest = protocol.manifest_digest(built)
    if manifest != PROTOCOL_DIGEST:
        raise RuntimeError(f'selection manifest digest {manifest} is not the fixed '
                           f'protocol {PROTOCOL_DIGEST}')
    if tuple(split.seed for split in built) != tuple(protocol.SEEDS):
        raise RuntimeError('selection manifest does not contain the fixed 20 seeds')
    return built, manifest


def load_title_vectors(path, ids):
    """Decode the frozen BGE title vectors once and enforce row alignment."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f'missing frozen BGE title vectors {display_path(path)}; no download '
            'and no re-encode fallback is permitted')
    with np.load(path, allow_pickle=False) as cached:
        if set(cached.files) != {'ids', 'vectors'}:
            raise ValueError(f'{display_path(path)}: unexpected cache schema {cached.files}')
        cached_ids = [str(paper_id) for paper_id in cached['ids']]
        vectors = np.asarray(cached['vectors'])
    if cached_ids != list(ids):
        raise ValueError(f'{display_path(path)}: stale row order versus training ids')
    if vectors.ndim != 2 or vectors.shape[0] != len(ids) or vectors.shape[1] < 1:
        raise ValueError(f'{display_path(path)}: vector shape {vectors.shape} does not '
                         f'match {len(ids)} rows')
    if not np.issubdtype(vectors.dtype, np.floating) or not np.isfinite(vectors).all():
        raise ValueError(f'{display_path(path)}: vectors must be finite floating point')
    return vectors


def vector_provenance(path, vectors):
    return {'path': display_path(path),
            'sha256': _file_sha256(path),
            'rows': int(vectors.shape[0]),
            'dimension': int(vectors.shape[1]),
            'dtype': str(vectors.dtype)}


def canonical_representatives(index, fit_ids):
    """One canonical min-lex fit ID per normalized-title group."""
    fit = list(fit_ids)
    if not fit:
        raise ValueError('fit ids must be nonempty')
    if len(set(fit)) != len(fit):
        raise ValueError('fit ids must be unique')
    groups = {}
    for paper_id in fit:
        if paper_id not in index.groups_by_id:
            raise ValueError(f'fit id absent from the retrieval index: {paper_id!r}')
        groups.setdefault(index.groups_by_id[paper_id], []).append(paper_id)
    return {group: min(members) for group, members in groups.items()}


def nearest_references(index, query_ids, fit_ids, count=REFERENCE_COUNT):
    """Label-blind cosine KNN over canonical fit-group representatives.

    The query's entire normalized-title group is excluded.  Support groups are
    deduplicated to their min-lex fit representative, exact score ties break on
    ascending string ID, and the ranking is deterministic.  Labels are neither
    accepted nor inspected.
    """
    count = _int(count, 'reference count', minimum=1)
    queries = list(query_ids)
    if not queries:
        raise ValueError('query ids must be nonempty')
    if len(set(queries)) != len(queries):
        raise ValueError('query ids must be unique')
    representatives = canonical_representatives(index, fit_ids)
    support_ids = sorted(representatives.values())
    if len(support_ids) < count:
        raise ValueError(f'only {len(support_ids)} fit title groups are available; '
                         f'{count} references are required')
    positions = {paper_id: position for position, paper_id in enumerate(index.ids)}
    missing = [paper_id for paper_id in queries if paper_id not in positions]
    if missing:
        raise ValueError(f'query ids absent from the retrieval index: {missing[:5]}')
    matrix = np.asarray(index.vectors, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError('retrieval vectors must have finite nonzero norms')
    normalized = matrix / norms[:, None]
    support_positions = np.asarray([positions[paper_id] for paper_id in support_ids],
                                   dtype=np.int64)
    support_groups = np.asarray([index.groups_by_id[paper_id] for paper_id in support_ids],
                                dtype=object)
    query_positions = np.asarray([positions[paper_id] for paper_id in queries],
                                 dtype=np.int64)
    query_groups = np.asarray([index.groups_by_id[paper_id] for paper_id in queries],
                              dtype=object)
    scores = normalized[query_positions] @ normalized[support_positions].T
    references = {}
    for row, paper_id in enumerate(queries):
        ranked = []
        for column, support_id in enumerate(support_ids):
            if support_groups[column] == query_groups[row]:
                continue
            ranked.append((-float(scores[row, column]), support_id))
        ranked.sort()
        if len(ranked) < count:
            raise ValueError(f'query {paper_id!r} has only {len(ranked)} eligible '
                             f'groups; {count} references are required')
        references[paper_id] = [support_id for _, support_id in ranked[:count]]
    return references


def build_fit_rows(dataset, titles, fit_ids, mode, labels=None):
    """Ordered fit rows; neutral mode replaces every rating with constant 3."""
    mode = _validate_mode(mode)
    fit = list(fit_ids)
    if not fit:
        raise ValueError('fit ids must be nonempty')
    if len(set(fit)) != len(fit):
        raise ValueError('fit ids must be unique')
    labels = dataset.labels if labels is None else labels
    if mode == 'rated' and labels is None:
        raise ValueError('training labels are unavailable')
    rows = []
    for paper_id in fit:
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError(f'invalid fit id {paper_id!r}')
        title = titles.get(paper_id)
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f'fit id {paper_id!r} has no nonempty title')
        group = splits.normalize_title(title)
        if mode == 'neutral':
            label = 3
        else:
            if paper_id not in labels:
                raise ValueError(f'missing fitting label for {paper_id!r}')
            label = _int(labels[paper_id], f'fitting label for {paper_id!r}',
                         minimum=1, maximum=5)
        rows.append({'id': paper_id, 'title': title, 'group': group,
                     'label': label})
    if mode == 'neutral' and any(row['label'] != 3 for row in rows):
        raise RuntimeError('neutral mode must replace every fit label with 3')
    return rows


def build_query_rows(titles, query_ids, references):
    """Ordered query rows containing titles and reference IDs only."""
    queries = list(query_ids)
    if not queries:
        raise ValueError('query ids must be nonempty')
    if len(set(queries)) != len(queries):
        raise ValueError('query ids must be unique')
    if not isinstance(references, dict):
        raise ValueError('references must map every query id to an ordered ID list')
    rows = []
    for paper_id in queries:
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError(f'invalid query id {paper_id!r}')
        title = titles.get(paper_id)
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f'query id {paper_id!r} has no nonempty title')
        if paper_id not in references:
            raise ValueError(f'missing references for query {paper_id!r}')
        values = references[paper_id]
        if not isinstance(values, (list, tuple)):
            raise ValueError(f'references for {paper_id!r} must be an ordered list')
        cleaned = []
        for reference in values:
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f'invalid reference id {reference!r} for {paper_id!r}')
            cleaned.append(reference)
        rows.append({'id': paper_id, 'title': title,
                     'group': splits.normalize_title(title),
                     'references': cleaned})
    return rows


def _validate_mode(mode):
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}, got {mode!r}')
    return mode


def _validate_stage(stage):
    if stage not in STAGES:
        raise ValueError(f'stage must be one of {STAGES}, got {stage!r}')
    return stage


def _validated_hyper(hyper):
    if not isinstance(hyper, dict) or set(hyper) != set(HYPER_KEYS):
        raise ValueError(f'hyper must contain exactly {HYPER_KEYS}')
    if _int(hyper['references'], 'hyper.references', minimum=1) != REFERENCE_COUNT:
        raise ValueError(f'hyper.references must be {REFERENCE_COUNT}')
    if _int(hyper['max_length'], 'hyper.max_length', minimum=1) != MAX_LENGTH:
        raise ValueError(f'hyper.max_length must be {MAX_LENGTH}')
    fraction = _float(hyper['memory_fraction'], 'hyper.memory_fraction')
    if not 0 < fraction <= .6 or fraction != MEMORY_FRACTION:
        raise ValueError(f'hyper.memory_fraction must be {MEMORY_FRACTION}')
    if _int(hyper['seed'], 'hyper.seed', minimum=0) != MODEL_SEED:
        raise ValueError(f'hyper.seed must be {MODEL_SEED}')
    return dict(hyper)


def default_hyper():
    return {'references': REFERENCE_COUNT, 'max_length': MAX_LENGTH,
            'memory_fraction': MEMORY_FRACTION, 'seed': MODEL_SEED}


def build_request(*, fold_seed, stage, mode, source_sha256, protocol_digest,
                  model_manifest, model_manifest_sha256, fit, queries,
                  hyper=None):
    """Assemble and validate one worker request at the label boundary."""
    _int(fold_seed, 'fold_seed')
    if fold_seed not in protocol.SEEDS:
        raise ValueError('fold_seed must be one of the fixed selection seeds 42..61')
    _validate_stage(stage)
    _validate_mode(mode)
    _sha256_hex(source_sha256, 'source_sha256')
    if protocol_digest != PROTOCOL_DIGEST:
        raise ValueError(f'protocol_digest must be the fixed {PROTOCOL_DIGEST}')
    _sha256_hex(model_manifest_sha256, 'model_manifest_sha256')
    if not isinstance(model_manifest, str) or not Path(model_manifest).is_absolute():
        raise ValueError('model_manifest must be an absolute path')
    hyper = _validated_hyper(default_hyper() if hyper is None else hyper)

    if not isinstance(fit, (list, tuple)) or not fit:
        raise ValueError('fit must be a nonempty ordered sequence')
    if not isinstance(queries, (list, tuple)) or not queries:
        raise ValueError('queries must be a nonempty ordered sequence')
    fit_rows = []
    fit_ids = set()
    fit_groups = set()
    group_members = {}
    fit_group_by_id = {}
    for position, row in enumerate(fit):
        where = f'fit[{position}]'
        if not isinstance(row, dict) or set(row) != set(FIT_KEYS):
            raise ValueError(f'{where} must contain exactly {FIT_KEYS}')
        paper_id = _nonempty_string(row['id'], f'{where}.id')
        if paper_id in fit_ids:
            raise ValueError(f'{where}.id is duplicated: {paper_id!r}')
        title = _nonempty_string(row['title'], f'{where}.title')
        group = _nonempty_string(row['group'], f'{where}.group')
        if group != splits.normalize_title(title):
            raise ValueError(f'{where}.group is not the canonical normalized title')
        label = _int(row['label'], f'{where}.label', minimum=1, maximum=5)
        if mode == 'neutral' and label != 3:
            raise ValueError('neutral mode requires every fit label to be 3')
        fit_ids.add(paper_id)
        fit_groups.add(group)
        group_members.setdefault(group, []).append(paper_id)
        fit_group_by_id[paper_id] = group
        fit_rows.append({'id': paper_id, 'title': title, 'group': group,
                         'label': label})

    query_rows = []
    query_ids = set()
    query_groups = set()
    for position, row in enumerate(queries):
        where = f'queries[{position}]'
        if not isinstance(row, dict) or set(row) != set(QUERY_KEYS):
            raise ValueError(f'{where} must contain exactly {QUERY_KEYS}')
        paper_id = _nonempty_string(row['id'], f'{where}.id')
        if paper_id in query_ids:
            raise ValueError(f'{where}.id is duplicated: {paper_id!r}')
        if paper_id in fit_ids:
            raise ValueError(f'{where}.id also appears in fit: {paper_id!r}')
        title = _nonempty_string(row['title'], f'{where}.title')
        group = _nonempty_string(row['group'], f'{where}.group')
        if group != splits.normalize_title(title):
            raise ValueError(f'{where}.group is not the canonical normalized title')
        if group in fit_groups:
            raise ValueError(f'{where}.group intersects a fitting title group')
        references = row['references']
        if not isinstance(references, (list, tuple)):
            raise ValueError(f'{where}.references must be an ordered list')
        if len(references) != hyper['references']:
            raise ValueError(f'{where}.references must contain exactly '
                             f'{hyper["references"]} ids')
        if len(set(references)) != len(references):
            raise ValueError(f'{where}.references contains duplicate ids')
        reference_groups = set()
        for reference in references:
            reference = _nonempty_string(reference, f'{where}.references id')
            if reference not in fit_ids:
                raise ValueError(f'{where}.references contains a non-fit id: '
                                 f'{reference!r}')
            reference_group = fit_group_by_id[reference]
            if reference_group in reference_groups:
                raise ValueError(f'{where}.references contains duplicate title groups')
            reference_groups.add(reference_group)
            canonical = min(group_members[reference_group])
            if reference != canonical:
                raise ValueError(f'{where}.references must use the canonical min-lex '
                                 f'fit representative {canonical!r} for its group')
        query_ids.add(paper_id)
        query_groups.add(group)
        query_rows.append({'id': paper_id, 'title': title, 'group': group,
                           'references': list(references)})

    if fit_ids & query_ids:
        raise ValueError('fit and query ids intersect')
    if fit_groups & query_groups:
        raise ValueError('fit and query normalized-title groups intersect')

    request = {
        'schema_version': 1,
        'kind': 'local-rating-teacher-request',
        'source_sha256': source_sha256,
        'protocol_digest': protocol_digest,
        'fold_seed': fold_seed,
        'stage': stage,
        'mode': mode,
        'model_manifest': model_manifest,
        'model_manifest_sha256': model_manifest_sha256,
        'fit': fit_rows,
        'queries': query_rows,
        'hyper': hyper,
    }
    if tuple(request) != REQUEST_KEYS:
        raise RuntimeError('request key order/content drifted from the frozen schema')
    return request


def validate_worker_request(request):
    """Use the shared worker request validator before any subprocess launch."""
    worker = worker_module()
    worker.validate_request(request)
    if worker.request_digest(request) != request_digest(request):
        raise RuntimeError('worker and dispatcher request digests disagree')
    return request


def _validate_probabilities(values, where):
    if not isinstance(values, (list, tuple)) or len(values) != 5:
        raise ValueError(f'{where} must contain exactly 5 class values')
    cleaned = []
    for position, value in enumerate(values):
        number = _float(value, f'{where}[{position}]')
        if not 0 <= number <= 1:
            raise ValueError(f'{where}[{position}] must be within [0, 1]')
        cleaned.append(number)
    if abs(math.fsum(cleaned) - 1.0) > 1e-6:
        raise ValueError(f'{where} must sum to 1')
    return cleaned


def probability_utility(rows):
    """Map class probabilities to ``gain=E[(grade-1)/4]`` and ``prob=1-P(1)``."""
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError('prediction rows must be nonempty')
    gain = {}
    prob = {}
    grades = tuple(position / 4 for position in range(5))
    for position, row in enumerate(rows):
        if not isinstance(row, dict) or 'id' not in row or 'class_probs' not in row:
            raise ValueError(f'prediction row {position} lacks id/class_probs')
        paper_id = _nonempty_string(row['id'], f'row {position} id')
        if paper_id in gain:
            raise ValueError(f'prediction rows contain duplicate id {paper_id!r}')
        probs = _validate_probabilities(row['class_probs'],
                                        f'row {position} class_probs')
        gain[paper_id] = math.fsum(weight * value
                                   for weight, value in zip(grades, probs))
        prob[paper_id] = 1.0 - probs[0]
    return {'gain': gain, 'prob': prob}


def policy_grid():
    """The fixed 9-fraction x 4-weight grid, in deterministic first-best order."""
    return [policy.Policy(blend=blend, fraction=fraction, order=ORDER)
            for fraction in FRACTIONS for blend in BLEND_WEIGHTS]


def choose_policy(inner_rows_by_seed, labels):
    """Select within exactly one outer fold; never pool overlapping folds."""
    if not isinstance(inner_rows_by_seed, dict) or len(inner_rows_by_seed) != 1:
        raise ValueError('policy selection requires exactly one outer fold')
    if not isinstance(labels, dict):
        raise ValueError('labels must be a mapping of this fold inner ids to ratings')
    (seed, rows), = inner_rows_by_seed.items()
    _int(seed, 'inner seed', minimum=0)
    values = probability_utility(rows)
    ids = list(values['gain'])
    if not set(ids) <= set(labels):
        raise ValueError('inner predictions lack corresponding inner labels')
    candidates = []
    chosen = None
    chosen_score = None
    for candidate in policy_grid():
        _, metrics = runner.score_rows('inner', values['gain'], values['prob'],
                                       ids, labels, candidate)
        score = float(metrics['score'])
        candidates.append({
            'blend': candidate.blend, 'fraction': candidate.fraction,
            'order': candidate.order, 'inner_mean': score,
            'inner_scores': {str(seed): score},
        })
        if chosen_score is None or score > chosen_score:
            chosen, chosen_score = candidate, score
    if chosen is None:
        raise RuntimeError('empty policy grid')
    return {'policy': vars(chosen), 'chosen': vars(chosen),
            'inner_mean': chosen_score, 'grid': {
                'fractions': list(FRACTIONS), 'weights': list(BLEND_WEIGHTS),
                'order': ORDER}, 'candidates': candidates}


def write_inner_choice(path, choice, requests):
    """Freeze the inner-only policy choice before any full refit/outer score."""
    path = Path(path)
    payload = {
        'schema_version': 1,
        'kind': 'local-teacher-inner-choice',
        'policy': choice['policy'],
        'grid': choice['grid'],
        'inner_mean': choice['inner_mean'],
        'candidates': choice['candidates'],
        'requests': {str(seed): request_digest(request)
                     for seed, request in requests.items()},
    }
    if path.exists():
        existing = json.loads(path.read_text(encoding='utf-8'))
        if existing != payload:
            raise RuntimeError(f'inner choice {display_path(path)} is stale or '
                               'tampered; refusing to overwrite')
        return payload
    _write_json_atomic(path, payload)
    return payload


def validate_aggregate_bindings(payload, request):
    """Validate every request/source/model/query binding before using a cache."""
    if not isinstance(payload, dict):
        raise ValueError('aggregate must be a JSON object')
    missing = [key for key in AGGREGATE_KEYS if key not in payload]
    if missing:
        raise ValueError(f'aggregate is missing fields {missing}')
    if payload['schema_version'] != 1 or type(payload['schema_version']) is not int:
        raise ValueError('aggregate schema_version must be integer 1')
    if payload['kind'] != 'local-rating-teacher-predictions':
        raise ValueError('aggregate kind is not local-rating-teacher-predictions')
    expected_request = request_digest(request)
    if payload['request_sha256'] != expected_request:
        raise ValueError('aggregate request_sha256 does not match the request')
    for field in ('source_sha256', 'model_manifest_sha256', 'fold_seed', 'stage',
                  'mode'):
        if payload[field] != request[field]:
            raise ValueError(f'aggregate {field} does not match the request')
    rows = payload['rows']
    queries = request['queries']
    if not isinstance(rows, list) or len(rows) != len(queries):
        raise ValueError(f'aggregate must contain exactly {len(queries)} rows')
    seen = set()
    for position, (row, query) in enumerate(zip(rows, queries)):
        where = f'rows[{position}]'
        if not isinstance(row, dict) or set(row) != set(ROW_KEYS):
            raise ValueError(f'{where} must contain exactly {ROW_KEYS}')
        if not isinstance(row['id'], str) or not row['id'].strip():
            raise ValueError(f'{where}.id must be a nonempty string')
        if row['id'] != query['id']:
            raise ValueError(f'{where}.id does not match request order')
        if row['id'] in seen:
            raise ValueError(f'{where}.id is duplicated')
        seen.add(row['id'])
        if not isinstance(row['references'], list):
            raise ValueError(f'{where}.references must be a list')
        if row['references'] != list(query['references']):
            raise ValueError(f'{where}.references do not match the request')
        logits = row['class_logits']
        if not isinstance(logits, (list, tuple)) or len(logits) != 5:
            raise ValueError(f'{where}.class_logits must contain exactly 5 values')
        logits = [_float(value, f'{where}.class_logits[{index}]')
                  for index, value in enumerate(logits)]
        probs = _validate_probabilities(row['class_probs'],
                                        f'{where}.class_probs')
        maximum = max(logits)
        exponentials = [math.exp(value - maximum) for value in logits]
        total = math.fsum(exponentials)
        expected = [value / total for value in exponentials]
        for index, (actual, wanted) in enumerate(zip(probs, expected)):
            if abs(actual - wanted) > 1e-5:
                raise ValueError(f'{where}.class_probs[{index}] is not the softmax '
                                 'of class_logits')
        digit_mass = _float(row['digit_mass'], f'{where}.digit_mass')
        if not 0 <= digit_mass <= 1:
            raise ValueError(f'{where}.digit_mass must be within [0, 1]')
        tokens = _int(row['tokens'], f'{where}.tokens', minimum=1,
                      maximum=request['hyper']['max_length'])
        if tokens < 1:
            raise ValueError(f'{where}.tokens must be positive')
    if not isinstance(payload['resources'], dict):
        raise ValueError('aggregate resources must be an object')
    return payload


def validate_cached_aggregate(payload, request, worker_validator=None):
    """Dispatcher bindings plus the worker's shared pure prediction validator."""
    validate_aggregate_bindings(payload, request)
    validator = worker_module().validate_predictions if worker_validator is None \
        else worker_validator
    validator(payload, request)
    return payload


def read_aggregate(path, request, worker_validator=None):
    """Read one existing aggregate; invalid caches are rejected, never replaced."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        return validate_cached_aggregate(payload, request,
                                         worker_validator=worker_validator)
    except (ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f'existing aggregate {display_path(path)} is stale or '
                           f'invalid; refusing to overwrite: {error}') from error


def worker_command(request_path, result_path, cache_dir):
    return [str(PYTHON), '-u', str(WORKER), '--request', str(Path(request_path)),
            '--out', str(Path(result_path)), '--cache-dir', str(Path(cache_dir))]


def _offline_environment():
    environment = dict(os.environ)
    environment.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                        'HF_HUB_DISABLE_TELEMETRY': '1'})
    return environment


def ensure_request_file(path, request):
    """Write the request atomically; a conflicting cached request is fatal."""
    path = Path(path)
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding='utf-8'))
        except json.JSONDecodeError as error:
            raise RuntimeError(f'request cache {display_path(path)} is not JSON; '
                               'refusing to overwrite') from error
        if existing != request:
            raise RuntimeError(f'request cache {display_path(path)} is bound to '
                               'different content; refusing to overwrite')
        return path
    _write_json_atomic(path, request)
    return path


def run_stage(stage_dir, seed, request, commands, worker_validator=None):
    """Run or reuse exactly one worker request for one seed/stage, serially."""
    _int(seed, 'seed')
    _validate_stage(request['stage'])
    if request['fold_seed'] != seed:
        raise ValueError('request fold_seed does not match the stage seed')
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    request_path = stage_dir / f'request-{seed}.json'
    result_path = stage_dir / f'result-{seed}.json'
    ensure_request_file(request_path, request)
    if result_path.exists():
        payload = read_aggregate(result_path, request,
                                 worker_validator=worker_validator)
        if payload is None:
            raise RuntimeError(f'existing aggregate path is not a file: '
                               f'{display_path(result_path)}')
        return payload
    if not PYTHON.is_file():
        raise FileNotFoundError(
            f'missing isolated local-teacher runtime {display_path(PYTHON)}; the '
            'parent owns runtime creation, no CPU/system-Python fallback exists')
    if not WORKER.is_file():
        raise FileNotFoundError(f'missing local-teacher worker {display_path(WORKER)}')
    command = worker_command(request_path.resolve(), result_path.resolve(),
                             stage_dir.resolve())
    commands.append(command)
    completion = subprocess.run(command, check=False, capture_output=True, text=True,
                                env=_offline_environment())
    if completion.returncode != 0:
        raise RuntimeError(f'local-teacher worker failed for seed {seed} stage '
                           f'{request["stage"]}: {completion.stderr[-4000:]}')
    if not result_path.is_file():
        raise RuntimeError(f'worker returned success without {display_path(result_path)}')
    return validate_cached_aggregate(json.loads(result_path.read_text(encoding='utf-8')),
                                     request, worker_validator=worker_validator)


def cache_identity(*, model_identity, mode, protocol_digest, source_sha256,
                   input_sha256, vectors, index, hyper):
    """Stable recipe identity; individual requests bind each fold/stage."""
    return {
        'architecture': ARCHITECTURE,
        'model': {'model': model_identity['model'],
                  'revision': model_identity['revision'],
                  'license': model_identity['license'],
                  'manifest_sha256': model_identity['manifest_sha256'],
                  'files_digest': model_identity['files_digest']},
        'mode': mode,
        'protocol_digest': protocol_digest,
        'inner_size': INNER_SIZE,
        'references': REFERENCE_COUNT,
        'hyper': _validated_hyper(hyper),
        'policy_grid': {'fractions': list(FRACTIONS),
                        'weights': list(BLEND_WEIGHTS), 'order': ORDER},
        'source_sha256': source_sha256,
        'input_sha256': dict(input_sha256),
        'vectors': {key: vectors[key] for key in ('sha256', 'rows', 'dimension')},
        'retrieval_index': index.fingerprint,
        'retrieval_fingerprints': dict(index.fingerprints),
    }


def cache_path(identity, cache_root=CACHE_ROOT):
    return Path(cache_root) / digest(identity)[:20]


def _training_titles(dataset):
    titles = {}
    for paper in dataset.papers:
        if paper.id in titles:
            raise ValueError(f'duplicate training id {paper.id!r}')
        titles[paper.id] = paper.title
    return titles


def _validate_utilities(rows, labels, where):
    values = probability_utility(rows)
    for paper_id in values['gain']:
        if paper_id not in labels:
            raise ValueError(f'{where} prediction {paper_id!r} has no fitting label')
    return values


def score_outer_rows(rows, evaluate_ids, labels, chosen):
    """Score one full-stage aggregate with the frozen policy and real labels."""
    values = _validate_utilities(rows, labels, 'outer')
    if set(values['gain']) != set(evaluate_ids):
        raise ValueError('outer predictions do not cover exactly the evaluation ids')
    priorities, metrics = runner.score_rows('outer', values['gain'], values['prob'],
                                            evaluate_ids, labels, chosen)
    if set(priorities) != set(evaluate_ids):
        raise RuntimeError('policy returned an incomplete priority map')
    diagnostic_rows = []
    errors = []
    for paper_id in evaluate_ids:
        truth = _int(labels[paper_id], f'outer label for {paper_id!r}',
                     minimum=1, maximum=5)
        truth_gain = (truth - 1) / 4
        diagnostic_rows.append({
            'id': paper_id,
            'class_probs': list(next(row['class_probs'] for row in rows
                                     if row['id'] == paper_id)),
            'gain': values['gain'][paper_id],
            'prob': values['prob'][paper_id],
            'priority': priorities[paper_id],
            'label': truth,
            'truth_gain': truth_gain,
        })
        errors.append({'id': paper_id,
                       'gain_absolute_error': abs(values['gain'][paper_id] - truth_gain),
                       'binary_probability_error': abs(values['prob'][paper_id]
                                                       - (1.0 if truth > 1 else 0.0))})
    selected = [paper_id for paper_id in evaluate_ids if priorities[paper_id] > 0]
    worthwhile = [paper_id for paper_id in evaluate_ids if labels[paper_id] > 1]
    recovered = [paper_id for paper_id in selected if labels[paper_id] > 1]
    false_inclusions = [paper_id for paper_id in selected if labels[paper_id] == 1]
    missed = [paper_id for paper_id in worthwhile if priorities[paper_id] == 0]
    diagnostics = {
        'selected_ids': selected,
        'worthwhile_ids': worthwhile,
        'recovered_ids': recovered,
        'false_inclusion_ids': false_inclusions,
        'missed_worthwhile_ids': missed,
        'selected_count': len(selected),
        'worthwhile_count': len(worthwhile),
        'recovered_count': len(recovered),
        'false_inclusion_count': len(false_inclusions),
        'missed_worthwhile_count': len(missed),
        'gain_mae': float(np.mean([row['gain_absolute_error'] for row in errors])),
        'binary_brier': float(np.mean([row['binary_probability_error'] ** 2
                                       for row in errors])),
    }
    return {'metrics': metrics, 'priorities': priorities,
            'rows': diagnostic_rows, 'errors': errors,
            'diagnostics': diagnostics}


def run(*, seeds, mode, model_manifest, out, cache_root=CACHE_ROOT,
        worker_validator=None):
    """Execute the label-safe inner/full teacher job and return its receipt.

    This function never runs in parallel: one worker subprocess per seed/stage.
    The parent cgroup service owns resource limits and execution.  The caller
    (``main``) owns receipt writing; ``run`` never mutates original sources.
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'refusing to overwrite an existing receipt: {out}')
    _validate_mode(mode)
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(protocol.SEEDS):
        raise ValueError('seeds must be a nonempty subset of the fixed 42..61')
    seeds = tuple(sorted(seeds))
    model_identity = verify_model_manifest(model_manifest)
    dataset = protocol.load_training()
    built, manifest = load_split_manifest(dataset)
    selected = [split for split in built if split.seed in set(seeds)]
    if [split.seed for split in selected] != list(seeds):
        raise RuntimeError('fixed selection splits do not match the requested seeds')
    titles = _training_titles(dataset)
    train_ids = [paper.id for paper in dataset.papers]
    vectors = load_title_vectors(TITLE_VECTORS, train_ids)
    index = retrieval_data.RetrievalIndex(
        train_ids, vectors, [titles[paper_id] for paper_id in train_ids])
    input_sha256 = {'train.csv': data.sha256(data.INPUTS['train.csv'])}
    source_files = source_provenance()
    source_sha256 = digest(source_files)
    vectors_identity = vector_provenance(TITLE_VECTORS, vectors)
    identity = cache_identity(
        model_identity=model_identity, mode=mode, protocol_digest=manifest,
        source_sha256=source_sha256, input_sha256=input_sha256,
        vectors=vectors_identity, index=index, hyper=default_hyper())
    cache = cache_path(identity, cache_root)
    cache.mkdir(parents=True, exist_ok=True)
    commands = []
    worker_validator = (worker_module().validate_predictions
                        if worker_validator is None else worker_validator)
    manifest_path = str(Path(model_manifest).resolve())

    # Inner stage: fitting labels are the inner-fit labels only; queries are
    # inner-evaluate ids with no labels.
    inner_requests = {}
    inner_rows = {}
    inner_receipt = {}
    for split in selected:
        inner_fit, inner_evaluate = finetune.inner_split(dataset, split, INNER_SIZE)
        references = nearest_references(index, inner_evaluate, inner_fit,
                                        REFERENCE_COUNT)
        request = build_request(
            fold_seed=split.seed, stage='inner', mode=mode,
            source_sha256=source_sha256, protocol_digest=manifest,
            model_manifest=manifest_path,
            model_manifest_sha256=model_identity['manifest_sha256'],
            fit=build_fit_rows(dataset, titles, inner_fit, mode),
            queries=build_query_rows(titles, inner_evaluate, references),
            hyper=default_hyper())
        validate_worker_request(request)
        inner_requests[split.seed] = request
        payload = run_stage(cache / 'inner', split.seed, request, commands,
                            worker_validator=worker_validator)
        inner_rows[split.seed] = payload['rows']
        values = _validate_utilities(payload['rows'], dataset.labels, 'inner')
        inner_receipt[str(split.seed)] = {
            'request_sha256': request_digest(request),
            'query_ids': list(inner_evaluate),
            'rows': [{'id': row['id'], 'class_probs': list(row['class_probs']),
                      'gain': values['gain'][row['id']],
                      'prob': values['prob'][row['id']],
                      'label': dataset.labels[row['id']]}
                     for row in payload['rows']],
            'tokens_max': max(row['tokens'] for row in payload['rows']),
            'resources': payload['resources'],
        }

    # Each outer fold freezes its own inner-only policy. A different fold's
    # inner labels may include this fold's outer truths, so pooling is invalid.
    choices = {}
    choice_paths = {}
    for split in selected:
        seed = split.seed
        inner_labels = {row['id']: dataset.labels[row['id']]
                        for row in inner_rows[seed]}
        choice = choose_policy({seed: inner_rows[seed]}, inner_labels)
        choice_path = cache / f'inner-choice-{seed}.json'
        choices[seed] = write_inner_choice(
            choice_path, choice, {seed: inner_requests[seed]})
        choice_paths[seed] = choice_path
        values = probability_utility(inner_rows[seed])
        _, inner_metrics = runner.score_rows(
            'inner', values['gain'], values['prob'],
            list(values['gain']), inner_labels, policy.Policy(**choice['policy']))
        inner_receipt[str(seed)]['chosen_metrics'] = inner_metrics

    # Full stage: outer fit labels only; outer query labels are absent.  Outer
    # scores are computed only after every full prediction has returned.
    full_receipt = {}
    for split in selected:
        chosen = policy.Policy(**choices[split.seed]['policy'])
        references = nearest_references(index, split.evaluate, split.fit,
                                        REFERENCE_COUNT)
        request = build_request(
            fold_seed=split.seed, stage='full', mode=mode,
            source_sha256=source_sha256, protocol_digest=manifest,
            model_manifest=manifest_path,
            model_manifest_sha256=model_identity['manifest_sha256'],
            fit=build_fit_rows(dataset, titles, split.fit, mode),
            queries=build_query_rows(titles, split.evaluate, references),
            hyper=default_hyper())
        validate_worker_request(request)
        payload = run_stage(cache / 'full', split.seed, request, commands,
                            worker_validator=worker_validator)
        scored = score_outer_rows(payload['rows'], split.evaluate,
                                  dataset.labels, chosen)
        full_receipt[str(split.seed)] = {
            'request_sha256': request_digest(request),
            'query_ids': list(split.evaluate),
            'metrics': scored['metrics'],
            'priorities': scored['priorities'],
            'rows': scored['rows'],
            'errors': scored['errors'],
            'diagnostics': scored['diagnostics'],
            'tokens_max': max(row['tokens'] for row in payload['rows']),
            'resources': payload['resources'],
        }
        print(json.dumps({'seed': split.seed, **scored['metrics']}), flush=True)

    rows = [{'seed': split.seed, **full_receipt[str(split.seed)]['metrics']}
            for split in selected]
    scores = [row['score'] for row in rows]
    summary = {
        'candidate': f'local-teacher-{mode}',
        'policy': {'per_seed': {str(seed): choices[seed]['policy'] for seed in seeds}},
        'repeats': len(rows),
        'mean': float(np.mean(scores)),
        'sd': float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        'q_mean': float(np.mean([row['q'] for row in rows])),
        'r_mean': float(np.mean([row['r'] for row in rows])),
        'selected_mean': float(np.mean([row['fraction'] for row in rows])),
        'min': min(scores), 'max': max(scores), 'rows': rows,
    }
    return {
        **summary,
        'architecture': ARCHITECTURE,
        'mode': mode,
        'evaluation_scope': ('selection20' if len(seeds) == len(protocol.SEEDS)
                             else 'pilot'),
        'protocol_digest': manifest,
        'split_identity': {
            'path': display_path(protocol.manifest_path('selection')),
            'sha256': _file_sha256(protocol.manifest_path('selection')),
            'digest': manifest,
            'seeds': list(seeds),
            'size': protocol.SIZE,
            'quotas': dict(protocol.QUOTAS),
        },
        'identity': identity,
        'cache': display_path(cache),
        'source_sha256': source_sha256,
        'source_provenance': source_files,
        'input_sha256': input_sha256,
        'model_manifest': manifest_path,
        'model_manifest_sha256': model_identity['manifest_sha256'],
        'command': [str(Path(sys.argv[0]).resolve()), *sys.argv[1:]],
        'worker_commands': commands,
        'model': model_identity,
        'retrieval': {
            'model': RETRIEVAL_MODEL,
            'revision': RETRIEVAL_REVISION,
            'license': RETRIEVAL_LICENSE,
            'text_mode': 'title',
            'references': REFERENCE_COUNT,
            'metric': 'cosine',
            'group_representative': 'canonical-min-lex-fit-id',
            'group_exclusion': 'query-normalized-title-group',
            'unique_groups': True,
            'tie_break': 'id-lex-ascending',
            'labels_used_for_retrieval': False,
            'vectors': vectors_identity,
            'index_fingerprint': index.fingerprint,
            'index_fingerprints': dict(index.fingerprints),
        },
        'hyper': default_hyper(),
        'policy_grid': {'fractions': list(FRACTIONS),
                        'weights': list(BLEND_WEIGHTS), 'order': ORDER},
        'policy_candidates': {str(seed): choices[seed]['candidates'] for seed in seeds},
        'chosen_policy': {str(seed): choices[seed]['policy'] for seed in seeds},
        'inner_choice': {
            str(seed): {
                'path': display_path(choice_paths[seed]),
                'sha256': _file_sha256(choice_paths[seed]),
                'inner_mean': choices[seed]['inner_mean'],
            } for seed in seeds
        },
        'inner': inner_receipt,
        'outer': full_receipt,
    }


def write_receipt(path, payload):
    """Create the receipt exclusively; an existing path is never replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, sort_keys=True, indent=1, allow_nan=False)
        stream.write('\n')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', default='42,43',
                        help='comma-separated pilot seeds; "full" selects all 20 fixed splits')
    parser.add_argument('--mode', choices=MODES, default='rated')
    parser.add_argument('--model-manifest', type=Path, required=True,
                        help='parent-created local-teacher-model-manifest JSON')
    parser.add_argument('--out', type=Path, required=True,
                        help='receipt path; existing files are refused')
    parser.add_argument('--cache-root', type=Path, default=CACHE_ROOT)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'refusing to overwrite an existing receipt: {args.out}')
    try:
        seeds = parse_seeds(args.seeds)
    except ValueError as error:
        parser.error(str(error))
    if not args.model_manifest.is_absolute():
        args.model_manifest = args.model_manifest.resolve()
    output = run(seeds=seeds, mode=args.mode, model_manifest=args.model_manifest,
                 out=args.out, cache_root=args.cache_root)
    write_receipt(args.out, output)
    print(json.dumps({key: output[key] for key in (
        'candidate', 'mode', 'evaluation_scope', 'mean', 'sd', 'q_mean',
        'r_mean', 'selected_mean', 'repeats')}))
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
