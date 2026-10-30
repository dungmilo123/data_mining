"""Inductive typed paper-graph worker for the isolated GPU runtime.

Architecture
------------
Every paper is one node. A folded (per-fold) NPZ supplies frozen content
features ``x``, up to ``K`` typed neighbour indices per relation and
normalised edge weights, for the fitting papers and for the inner/outer query
pools. The four relations are ``semantic``, ``authors``, ``aboutness`` and
``coupling``; neighbour indices always address the fitting rows.

A shared content projection ``Linear(input_dim, hidden)`` plus ``LayerNorm``
and a six-row ``nn.Embedding`` (row 0 = unknown, rows 1..5 = fitting ratings)
form the layer-0 state. The pilot uses hidden width 64 and two residual typed
message layers; the worker accepts the requested width and depth. Each layer
pre-normalises source states and aggregates fixed relation edges with
deterministic dense adjacency GEMM, applies separate relation transforms, then
combines messages through a learned gate conditioned on the target state.
Zero-weight padding rows
contribute exactly zero; a relation without a positive edge is masked out of
the gate and contributes no message. A final LayerNorm, dropout and linear head
produce five class logits. ``gain = sum(p * [0, .25, .5, .75, 1])`` and
``P(Label > 1) = 1 - p1`` are reported exactly like the other goal workers.

Strict inductive use
--------------------
Fitting hidden states are computed only from fitting features, fitting edges
and fitting ratings. A held-out (inner or outer) query starts from its own
features plus the unknown-rating embedding and, at every layer, reads the
*fitting* hidden states produced by the previous layer; its own state is never
written back, queries never exchange messages and no held-out rating enters the
worker. Batching queries therefore cannot change their scores.

Training never consumes precomputed full-label fitting states. Before every
minibatch's graph pass, remove all source nodes sharing any target's canonical
title group, renormalize the surviving relation edges, and mask those ratings
to unknown. References therefore never receive query-feature feedback, matching
inductive inference. Apply loss only to minibatch targets against their
unmasked ratings; no target rating enters any message layer.

The ``unrated-graph`` control keeps the identical module tree, initialisation
and training schedule but sets *every* context rating to unknown in both
training and inference, isolating the contribution of rating-conditioned
message passing.

Request contract
----------------
``--request`` is a JSON object with ``seed``, ``source_sha256``,
``memory_fraction``, ``groups`` (ID -> canonical normalised title),
``hyper`` (positive ``epochs``, ``batch_size``, ``hidden``, ``layers``,
``lr``, ``weight_decay``, ``dropout``, ``label_smoothing``, ``mode``)
and ``folds``. Each fold carries ``seed``, ``digest``, ordered ``fit``,
``inner_evaluate`` and ``evaluate`` ID lists, fit-only ``labels``, the
absolute ``arrays`` NPZ path and its ``array_sha256``; an optional fold
``epochs`` (<= ``hyper['epochs']``) requests a shorter fresh refit.

The NPZ is validated before use: the SHA-256 of the file bytes must match the
request, the archive must contain exactly the declared arrays, the metadata
must bind the exact ordered pool IDs and relation order, feature matrices must
be finite ``float32 [N, D]``, neighbour indices ``int64 [N, 4, K]`` into the
fitting rows, weights finite ``float32 [N, 4, K]`` summing to 0 or 1 per
relation, and ``fit_groups`` must reproduce the title-equality partition of the
fitting IDs exactly. Positive edges must be duplicate-free by ID and by title
group inside each (node, relation) and may never point at the node's own title
group. Any array named like a label is rejected. Every array is loaded once
per fold; no archive or global label cache is touched again in per-row loops.

Execution
---------
CUDA is required; CPU fallback, ``torch.compile``, downloads and network access
are absent. Threads are capped at two, deterministic algorithms are enabled
without warn-only, ``CUBLAS_WORKSPACE_CONFIG`` is fixed before CUDA
initialisation and GPU memory is capped at the request fraction (hard cap
0.6). A fresh model and AdamW optimiser are built per fold from the request
seed plus the fold seed with a constant learning rate and no schedule, so an
epoch override reproduces the unchanged prefix of the same trajectory and never
changes earlier training; gradients are clipped at norm 1.0. Every epoch
evaluates the inner and outer pools without truths and returns finite gains and
probabilities in request order; each completed fold is written atomically as
``fold-<seed>.json`` and the merged result last. Non-finite losses, hidden
states or predictions raise immediately. Logs are one bounded JSON line per
fold start, epoch and fold completion.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
import time
from pathlib import Path

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
# Deterministic cuBLAS needs a reserved workspace before CUDA initialisation;
# torch is imported lazily below so pure validation stays importable.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', '4096:8')

import numpy as np

MODES = ('rated-graph', 'unrated-graph')
RELATIONS = ('semantic', 'authors', 'aboutness', 'coupling')
MAX_THREADS = 2
MAX_MEMORY_FRACTION = 0.6
RATING_CLASSES = 6
UNKNOWN_RATING = 0
WEIGHT_TOLERANCE = 1e-4
CLASS_GAIN = (0.0, 0.25, 0.5, 0.75, 1.0)
HYPER_KEYS = (
    'epochs', 'batch_size', 'lr', 'weight_decay', 'hidden', 'layers',
    'dropout', 'label_smoothing', 'mode',
)
ARRAY_NAMES = (
    'fit_x', 'inner_x', 'outer_x',
    'fit_neighbors', 'inner_neighbors', 'outer_neighbors',
    'fit_weights', 'inner_weights', 'outer_weights',
    'fit_groups', 'metadata',
)


# --- request validation ----------------------------------------------------

def _string(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{name} must be a non-empty string, got {value!r}')
    return value


def _integer(value, name, minimum, maximum=None):
    if type(value) is not int:
        raise ValueError(f'{name} must be an integer, got {value!r}')
    if value < minimum or (maximum is not None and value > maximum):
        bound = f'>={minimum}' if maximum is None else f'in [{minimum}, {maximum}]'
        raise ValueError(f'{name} must be {bound}, got {value!r}')
    return value


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number, got {value!r}')
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f'{name} must be finite, got {value!r}')
    if minimum is not None and result < minimum:
        raise ValueError(f'{name} must be >= {minimum}, got {value!r}')
    if maximum is not None and result > maximum:
        raise ValueError(f'{name} must be <= {maximum}, got {value!r}')
    return result


def _digest(value, name):
    _string(value, name)
    if len(value) != 64 or any(
            character not in '0123456789abcdefABCDEF' for character in value):
        raise ValueError(
            f'{name} must be a 64-character hexadecimal SHA-256 digest, '
            f'got {value!r}')
    return value.lower()


def _id_list(value, name, allow_empty=False):
    if not isinstance(value, list):
        raise ValueError(f'{name} must be a list of string IDs, got {type(value)!r}')
    if not value and not allow_empty:
        raise ValueError(f'{name} must not be empty')
    seen = set()
    for pid in value:
        _string(pid, f'{name} entry')
        if pid in seen:
            raise ValueError(f'{name} contains duplicate ID {pid!r}')
        seen.add(pid)
    return list(value)


def validate_hyper(hyper):
    """Validate graph hyperparameters without locking the current pilot choices."""
    if not isinstance(hyper, dict):
        raise ValueError(f'hyper must be an object, got {type(hyper)!r}')
    missing = [key for key in HYPER_KEYS if key not in hyper]
    if missing:
        raise ValueError(f'hyper is missing required keys: {missing}')
    if hyper['mode'] not in MODES:
        raise ValueError(f"hyper.mode must be one of {MODES}, got {hyper['mode']!r}")
    epochs = _integer(hyper['epochs'], 'hyper.epochs', 1)
    batch_size = _integer(hyper['batch_size'], 'hyper.batch_size', 1)
    lr = _number(hyper['lr'], 'hyper.lr', minimum=0.0)
    if lr == 0.0:
        raise ValueError('hyper.lr must be positive')
    weight_decay = _number(hyper['weight_decay'], 'hyper.weight_decay', minimum=0.0)
    hidden = _integer(hyper['hidden'], 'hyper.hidden', 1)
    layers = _integer(hyper['layers'], 'hyper.layers', 1)
    dropout = _number(hyper['dropout'], 'hyper.dropout', minimum=0.0, maximum=1.0)
    if dropout >= 1.0:
        raise ValueError('hyper.dropout must be < 1')
    smoothing = _number(
        hyper['label_smoothing'], 'hyper.label_smoothing',
        minimum=0.0, maximum=1.0)
    if smoothing >= 1.0:
        raise ValueError('hyper.label_smoothing must be < 1')
    return {'epochs': epochs, 'batch_size': batch_size, 'lr': lr,
            'weight_decay': weight_decay, 'hidden': hidden, 'layers': layers,
            'dropout': dropout, 'label_smoothing': smoothing,
            'mode': hyper['mode']}


def validate_fold(fold, position, groups, hyper):
    """Validate one fold's labels, disjoint pools and declared array binding."""
    name = f'fold {position}'
    if not isinstance(fold, dict):
        raise ValueError(f'{name} must be an object, got {type(fold)!r}')
    for key in ('seed', 'digest', 'fit', 'inner_evaluate', 'evaluate',
                'labels', 'arrays', 'array_sha256'):
        if key not in fold:
            raise ValueError(f'{name} is missing required key {key!r}')
    _integer(fold['seed'], f'{name} seed', 0)
    _string(fold['digest'], f'{name} digest')
    fit = _id_list(fold['fit'], f'{name} fit', allow_empty=False)
    inner = _id_list(
        fold['inner_evaluate'], f'{name} inner_evaluate', allow_empty=True)
    evaluate = _id_list(fold['evaluate'], f'{name} evaluate', allow_empty=False)
    arrays = _string(fold['arrays'], f'{name} arrays')
    if not Path(arrays).is_absolute():
        raise ValueError(f'{name} arrays must be an absolute NPZ path, got {arrays!r}')
    _digest(fold['array_sha256'], f'{name} array_sha256')
    # An optional per-fold epoch override may be encoded as JSON null.
    if fold.get('epochs') is not None:
        _integer(fold['epochs'], f'{name} epochs', 1, hyper['epochs'])

    fit_set, inner_set, evaluate_set = set(fit), set(inner), set(evaluate)
    for left, left_name, right, right_name in (
            (fit_set, 'fit', inner_set, 'inner_evaluate'),
            (fit_set, 'fit', evaluate_set, 'evaluate'),
            (inner_set, 'inner_evaluate', evaluate_set, 'evaluate')):
        overlap = left & right
        if overlap:
            sample = sorted(overlap)[:3]
            raise ValueError(
                f'{name} {left_name} and {right_name} overlap: {sample}')

    labels = fold['labels']
    if not isinstance(labels, dict):
        raise ValueError(f'{name} labels must be an object, got {type(labels)!r}')
    label_ids = set(labels)
    if label_ids != fit_set:
        missing = sorted(fit_set - label_ids)[:3]
        extra = sorted(label_ids - fit_set)[:3]
        raise ValueError(
            f'{name} labels must cover exactly the fit IDs '
            f'(missing={missing}, extra={extra})')
    for pid, value in labels.items():
        if type(value) is not int or not 1 <= value <= 5:
            raise ValueError(f'{name} label for {pid!r} must be an integer in 1..5')

    for pid in fit + inner + evaluate:
        if pid not in groups:
            raise ValueError(f'{name} groups is missing paper ID {pid!r}')
    fit_titles = {groups[pid] for pid in fit}
    inner_titles = {groups[pid] for pid in inner}
    evaluate_titles = {groups[pid] for pid in evaluate}
    for left, left_name, right, right_name in (
            (fit_titles, 'fit', inner_titles, 'inner_evaluate'),
            (fit_titles, 'fit', evaluate_titles, 'evaluate'),
            (inner_titles, 'inner_evaluate', evaluate_titles, 'evaluate')):
        shared = left & right
        if shared:
            raise ValueError(
                f'{name} {left_name} and {right_name} share normalized title '
                f'groups: {sorted(shared)[:3]}')


def validate_request(request):
    """Validate the whole request without touching the NPZ archives or CUDA."""
    if not isinstance(request, dict):
        raise ValueError(f'request must be an object, got {type(request)!r}')
    for key in ('labels', 'label'):
        if key in request:
            raise ValueError(
                'population-level labels are forbidden; pass fit-only fold labels')
    groups = request.get('groups')
    if not isinstance(groups, dict) or not groups:
        raise ValueError('groups must be a non-empty object mapping ID -> title')
    for pid, title in groups.items():
        _string(pid, 'groups ID')
        if not isinstance(title, str) or not title:
            raise ValueError(
                f'groups[{pid!r}] must be a non-empty normalized title')
    _integer(request.get('seed'), 'seed', 0)
    _string(request.get('source_sha256'), 'source_sha256')
    fraction = _number(
        request.get('memory_fraction'), 'memory_fraction', minimum=0.0)
    if not 0.0 < fraction <= MAX_MEMORY_FRACTION:
        raise ValueError(
            f'memory_fraction must be in (0, {MAX_MEMORY_FRACTION}], '
            f'got {fraction}')
    hyper = validate_hyper(request.get('hyper'))
    folds = request.get('folds')
    if not isinstance(folds, list) or not folds:
        raise ValueError('folds must be a non-empty list')
    seeds = set()
    observed_labels = {}
    for position, fold in enumerate(folds):
        validate_fold(fold, position, groups, hyper)
        seed = fold['seed']
        if seed in seeds:
            raise ValueError(f'fold seeds must be unique; repeated {seed!r}')
        seeds.add(seed)
        for pid, value in fold['labels'].items():
            previous = observed_labels.setdefault(pid, value)
            if previous != value:
                raise ValueError(
                    f'label for {pid!r} differs across folds '
                    f'({previous!r} vs {value!r})')
    return hyper


# --- fold arrays -----------------------------------------------------------

class FoldArrays:
    """One fold's validated arrays, loaded from the NPZ exactly once."""

    def __init__(self, path, sha256, fit_x, inner_x, outer_x,
                 fit_neighbors, inner_neighbors, outer_neighbors,
                 fit_weights, inner_weights, outer_weights, fit_groups,
                 metadata):
        self.path = path
        self.sha256 = sha256
        self.fit_x = fit_x
        self.inner_x = inner_x
        self.outer_x = outer_x
        self.fit_neighbors = fit_neighbors
        self.inner_neighbors = inner_neighbors
        self.outer_neighbors = outer_neighbors
        self.fit_weights = fit_weights
        self.inner_weights = inner_weights
        self.outer_weights = outer_weights
        self.fit_groups = fit_groups
        self.metadata = metadata

    @property
    def feature_dim(self):
        return int(self.fit_x.shape[1])

    @property
    def neighbor_count(self):
        return int(self.fit_neighbors.shape[2])

    @property
    def rows(self):
        return {'fit': int(self.fit_x.shape[0]),
                'inner': int(self.inner_x.shape[0]),
                'outer': int(self.outer_x.shape[0])}


def _parse_metadata(raw):
    if isinstance(raw, np.ndarray):
        if raw.size != 1:
            raise ValueError('fold array metadata must be one JSON value')
        raw = raw.reshape(-1)[0]
    if isinstance(raw, np.bytes_):
        raw = bytes(raw)
    if isinstance(raw, bytes):
        raw = raw.decode('utf-8')
    if not isinstance(raw, str):
        raise ValueError('fold array metadata must be a JSON string')
    try:
        metadata = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f'fold array metadata is not valid JSON: {error}') from error
    if not isinstance(metadata, dict):
        raise ValueError('fold array metadata must be a JSON object')
    for key in metadata:
        if 'label' in str(key).lower():
            raise ValueError(
                f'fold array metadata must not contain {key!r}; query labels '
                'are forbidden in the worker inputs')
    return metadata


def _read_npz_once(path, expected_sha256):
    """Read the NPZ bytes once, verify the digest and materialize every array."""
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f'fold array {path} has SHA-256 {actual}, request declared '
            f'{expected_sha256}; stale fold NPZ')
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        files = set(archive.files)
        missing = sorted(set(ARRAY_NAMES) - files)
        if missing:
            raise ValueError(f'fold array {path} is missing arrays {missing}')
        for name in files:
            if 'label' in name.lower():
                raise ValueError(
                    f'fold array {path} must not contain label array {name!r}')
        extra = sorted(files - set(ARRAY_NAMES))
        if extra:
            raise ValueError(f'fold array {path} has unexpected arrays {extra}')
        values = {
            name: np.ascontiguousarray(archive[name]) for name in ARRAY_NAMES}
    return actual, values


def _validate_matrix(name, array, rows, dimension=None):
    if array.dtype != np.float32:
        raise ValueError(f'{name} must be float32, got {array.dtype}')
    if array.ndim != 2:
        raise ValueError(f'{name} must be two-dimensional, got {array.ndim}')
    if array.shape[0] != rows:
        raise ValueError(f'{name} must have {rows} rows, got {array.shape[0]}')
    if array.shape[1] < 1:
        raise ValueError(f'{name} must have at least one feature column')
    if dimension is not None and array.shape[1] != dimension:
        raise ValueError(
            f'{name} must have {dimension} feature columns, got {array.shape[1]}')
    if not bool(np.isfinite(array).all()):
        raise ValueError(f'{name} contains non-finite values')
    return int(array.shape[1])


def _validate_indices(name, array, rows, fit_rows):
    if array.dtype != np.int64:
        raise ValueError(f'{name} must be int64, got {array.dtype}')
    if array.ndim != 3:
        raise ValueError(f'{name} must be three-dimensional, got {array.ndim}')
    if array.shape[0] != rows or array.shape[1] != len(RELATIONS):
        raise ValueError(
            f'{name} must have shape [{rows}, {len(RELATIONS)}, K], '
            f'got {array.shape}')
    count = int(array.shape[2])
    if count < 1:
        raise ValueError(f'{name} must hold at least one neighbor slot, got {count}')
    if array.size and (int(array.min()) < 0 or int(array.max()) >= fit_rows):
        raise ValueError(
            f'{name} indices must address the {fit_rows} fitting rows, got '
            f'range [{int(array.min())}, {int(array.max())}]')
    return count


def _validate_weights(name, array, rows, neighbor_count):
    if array.dtype != np.float32:
        raise ValueError(f'{name} must be float32, got {array.dtype}')
    expected = (rows, len(RELATIONS), neighbor_count)
    if array.shape != expected:
        raise ValueError(
            f'{name} must have shape {list(expected)}, got {list(array.shape)}')
    if not bool(np.isfinite(array).all()):
        raise ValueError(f'{name} contains non-finite values')
    if bool((array < 0).any()):
        raise ValueError(f'{name} must contain non-negative weights')
    sums = array.sum(axis=2, dtype=np.float64)
    invalid = (np.abs(sums) > WEIGHT_TOLERANCE) & (
        np.abs(sums - 1.0) > WEIGHT_TOLERANCE)
    if bool(invalid.any()):
        bad_rows, bad_relations = np.nonzero(invalid)
        row, relation = int(bad_rows[0]), int(bad_relations[0])
        raise ValueError(
            f'{name} relation {RELATIONS[relation]!r} for '
            f'{name.split("_", 1)[0]} row {row} sums to '
            f'{float(sums[row, relation]):.6f}, not 0 or 1')


def _first_duplicate(keys):
    """Return the first repeated (row/relation, value) key, or None."""
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    ordered = keys[order]
    same = np.all(ordered[1:] == ordered[:-1], axis=1)
    if not bool(same.any()):
        return None
    return ordered[1:][same][0]


def _validate_edges(name, node_ids, neighbors, weights, neighbor_groups,
                    own_groups, own_known, fit_ids):
    positive = weights > 0
    rows, relation_rows, slots = np.nonzero(positive)
    if not rows.size:
        return
    pair = rows * len(RELATIONS) + relation_rows
    support = neighbors[rows, relation_rows, slots].astype(np.int64, copy=False)
    duplicate = _first_duplicate(np.stack([pair, support], axis=1))
    if duplicate is not None:
        row, relation = divmod(int(duplicate[0]), len(RELATIONS))
        raise ValueError(
            f'{name} node {node_ids[row]!r} relation {RELATIONS[relation]!r} '
            f'repeats fitting support {fit_ids[int(duplicate[1])]!r}')
    group = neighbor_groups[rows, relation_rows, slots]
    duplicate = _first_duplicate(np.stack([pair, group], axis=1))
    if duplicate is not None:
        row, relation = divmod(int(duplicate[0]), len(RELATIONS))
        raise ValueError(
            f'{name} node {node_ids[row]!r} relation {RELATIONS[relation]!r} '
            f'repeats title group {int(duplicate[1])!r}')
    own = positive & own_known[:, None, None] & (
        neighbor_groups == own_groups[:, None, None])
    if bool(own.any()):
        own_rows, own_relations = np.nonzero(own)[:2]
        row, relation = int(own_rows[0]), int(own_relations[0])
        raise ValueError(
            f'{name} node {node_ids[row]!r} relation {RELATIONS[relation]!r} '
            'points at its own title group; own-group leakage')


def _validate_pool(name, pool, rows, fit_rows, fit_groups, fit_ids,
                   dimension, own_groups, own_known):
    features = pool['x']
    neighbors = pool['neighbors']
    weights = pool['weights']
    if dimension is None:
        dimension = _validate_matrix(f'{name}_x', features, rows)
    else:
        _validate_matrix(f'{name}_x', features, rows, dimension)
    neighbor_count = _validate_indices(
        f'{name}_neighbors', neighbors, rows, fit_rows)
    _validate_weights(f'{name}_weights', weights, rows, neighbor_count)
    neighbor_groups = fit_groups[neighbors]
    _validate_edges(name, pool['ids'], neighbors, weights, neighbor_groups,
                    own_groups, own_known, fit_ids)
    return dimension, neighbor_count


def _fit_group_partition(fit_ids, fit_groups, groups):
    """Bind fit_groups to the canonical title partition; return title -> group."""
    if fit_groups.dtype != np.int64:
        raise ValueError(f'fit_groups must be int64, got {fit_groups.dtype}')
    if fit_groups.ndim != 1 or fit_groups.shape[0] != len(fit_ids):
        raise ValueError(
            f'fit_groups must have shape [{len(fit_ids)}], '
            f'got {list(fit_groups.shape)}')
    title_to_group = {}
    group_to_title = {}
    for pid, group in zip(fit_ids, fit_groups.tolist()):
        if pid not in groups:
            raise ValueError(f'groups is missing fitting ID {pid!r}')
        title = groups[pid]
        known_group = title_to_group.get(title)
        if known_group is not None and known_group != group:
            raise ValueError(
                f'fit_groups gives title {title!r} groups {known_group!r} and '
                f'{group!r}; the array must reproduce the title partition')
        known_title = group_to_title.get(group)
        if known_title is not None and known_title != title:
            raise ValueError(
                f'fit_groups assigns group {group!r} to titles {known_title!r} '
                f'and {title!r}; the array must reproduce the title partition')
        title_to_group[title] = group
        group_to_title[group] = title
    return title_to_group


def load_fold_arrays(fold, groups):
    """Load one fold's NPZ exactly once and validate every binding.

    This function needs only NumPy; it never imports torch and never touches the
    GPU so the pure regressions can exercise it directly.
    """
    if not isinstance(fold, dict):
        raise ValueError(f'fold must be an object, got {type(fold)!r}')
    for key in ('fit', 'inner_evaluate', 'evaluate', 'arrays', 'array_sha256'):
        if key not in fold:
            raise ValueError(f'fold is missing required key {key!r}')
    fit = _id_list(fold['fit'], 'fold fit', allow_empty=False)
    inner = _id_list(fold['inner_evaluate'], 'fold inner_evaluate',
                     allow_empty=True)
    evaluate = _id_list(fold['evaluate'], 'fold evaluate', allow_empty=False)
    path = _string(fold['arrays'], 'fold arrays')
    expected = _digest(fold['array_sha256'], 'fold array_sha256')
    sha256, raw = _read_npz_once(path, expected)

    metadata = _parse_metadata(raw['metadata'])
    for key, requested in (('fit', fit), ('inner_evaluate', inner),
                           ('evaluate', evaluate)):
        stored = metadata.get(key)
        if stored != requested:
            raise ValueError(
                f'fold array {path} metadata {key} does not match the request '
                'order')
    relations = metadata.get('relations')
    if relations != list(RELATIONS):
        raise ValueError(
            f'fold array {path} metadata relations must be {list(RELATIONS)}, '
            f'got {relations!r}')

    fit_rows = len(fit)
    title_to_group = _fit_group_partition(fit, raw['fit_groups'], groups)
    fit_ids = list(fit)
    fit_own = np.asarray(raw['fit_groups'], dtype=np.int64)
    fit_known = np.ones(fit_rows, dtype=bool)

    dimension = None
    neighbor_count = None
    pools = (
        ('fit', {'x': raw['fit_x'], 'neighbors': raw['fit_neighbors'],
                 'weights': raw['fit_weights'], 'ids': fit_ids},
         fit_own, fit_known),
        ('inner', {'x': raw['inner_x'], 'neighbors': raw['inner_neighbors'],
                   'weights': raw['inner_weights'], 'ids': inner},
         None, None),
        ('outer', {'x': raw['outer_x'], 'neighbors': raw['outer_neighbors'],
                   'weights': raw['outer_weights'], 'ids': evaluate},
         None, None),
    )
    for name, pool, own_groups, own_known in pools:
        ids = pool['ids']
        if name != 'fit':
            own_groups = np.zeros(len(ids), dtype=np.int64)
            own_known = np.zeros(len(ids), dtype=bool)
            for position, pid in enumerate(ids):
                if pid not in groups:
                    raise ValueError(f'groups is missing query ID {pid!r}')
                group = title_to_group.get(groups[pid])
                if group is not None:
                    own_groups[position] = group
                    own_known[position] = True
        rows = len(ids)
        dimension, observed = _validate_pool(
            name, pool, rows, fit_rows, fit_own, fit_ids, dimension,
            own_groups, own_known)
        if neighbor_count is None:
            neighbor_count = observed
        elif observed != neighbor_count:
            raise ValueError(
                f'{name}_neighbors must hold {neighbor_count} neighbours, '
                f'got {observed}')
    return FoldArrays(
        path=str(Path(path).resolve()), sha256=sha256,
        fit_x=raw['fit_x'], inner_x=raw['inner_x'], outer_x=raw['outer_x'],
        fit_neighbors=raw['fit_neighbors'],
        inner_neighbors=raw['inner_neighbors'],
        outer_neighbors=raw['outer_neighbors'],
        fit_weights=raw['fit_weights'], inner_weights=raw['inner_weights'],
        outer_weights=raw['outer_weights'],
        fit_groups=raw['fit_groups'], metadata=metadata)


# --- rating-context masking ------------------------------------------------

def _rating_array(labels):
    array = np.asarray(labels)
    if array.dtype != np.int64:
        raise ValueError(f'labels must be int64, got {array.dtype}')
    if array.ndim != 1:
        raise ValueError(f'labels must be one-dimensional, got {array.ndim}')
    return array


def episode_context(labels, fit_groups, target_rows, mode):
    """Return masked ratings and group-only eligible reference nodes."""
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}, got {mode!r}')
    labels = _rating_array(labels)
    groups = np.asarray(fit_groups)
    if groups.dtype != np.int64:
        raise ValueError(f'fit_groups must be int64, got {groups.dtype}')
    if groups.shape != labels.shape:
        raise ValueError('fit_groups must align with labels')
    rows = np.asarray(target_rows, dtype=np.int64)
    if rows.ndim != 1:
        raise ValueError('target_rows must be one-dimensional')
    if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= labels.shape[0]):
        raise ValueError('target_rows must address fitting rows')
    references = np.ones(labels.shape, dtype=bool)
    if rows.size:
        references[np.isin(groups, np.unique(groups[rows]))] = False
    ratings = labels.copy() if mode == 'rated-graph' else np.zeros_like(labels)
    ratings[~references] = UNKNOWN_RATING
    return ratings, references


# --- model and training (torch imported lazily) ---------------------------

def _torch_modules():
    """Import PyTorch lazily so validation stays importable without it."""
    try:
        import torch
        from torch import nn
    except ModuleNotFoundError as error:
        raise RuntimeError(
            'graph_worker training requires PyTorch in the isolated GPU '
            'runtime') from error
    return torch, nn


def build_model(input_dim, hyper, device):
    """Construct the requested inductive typed graph model."""
    torch, nn = _torch_modules()

    class TypedMessageLayer(nn.Module):
        """Pre-norm residual block with gated typed relation messages."""

        def __init__(self, hidden, relations, dropout):
            super().__init__()
            self.source_norm = nn.LayerNorm(hidden)
            self.transforms = nn.ModuleList(
                [nn.Linear(hidden, hidden) for _ in range(relations)])
            self.gate = nn.Linear(hidden, relations)
            self.update_norm = nn.LayerNorm(hidden)
            self.update = nn.Sequential(
                nn.Linear(hidden, hidden), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(hidden, hidden))
            self.dropout = nn.Dropout(dropout)

        def forward(self, source_states, target_states, adjacency, mass):
            # Dense GEMM avoids repeated deterministic indexed-gradient
            # reductions; at 2,494 fitting nodes the four matrices use 95 MiB.
            weighted = torch.matmul(adjacency, self.source_norm(source_states))
            messages = []
            for index, transform in enumerate(self.transforms):
                messages.append(weighted[index] @ transform.weight.T
                                + mass[:, index:index + 1] * transform.bias)
            stacked = torch.stack(messages, dim=1)
            present = mass > 0
            scores = torch.softmax(
                self.gate(target_states).masked_fill(~present, -1e9), dim=1)
            scores = scores * present.to(scores.dtype)
            aggregated = (scores.unsqueeze(-1) * stacked).sum(dim=1)
            updated = self.update_norm(target_states + aggregated)
            return target_states + self.dropout(self.update(updated))

    class InductiveTypedGraph(nn.Module):
        """Content projection, rating embedding, typed layers and class head."""

        def __init__(self, input_dim, hidden, layers, dropout, relations):
            super().__init__()
            self.content = nn.Linear(input_dim, hidden)
            self.content_norm = nn.LayerNorm(hidden)
            self.rating_embedding = nn.Embedding(RATING_CLASSES, hidden)
            self.layers = nn.ModuleList([
                TypedMessageLayer(hidden, relations, dropout)
                for _ in range(layers)])
            self.output_norm = nn.LayerNorm(hidden)
            self.head_dropout = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 5)

        def rating_states(self, ratings):
            return self.rating_embedding(ratings)

        def initial_states(self, features, ratings):
            return self.content_norm(self.content(features)) + self.rating_states(
                ratings)

        def propagate(self, states, adjacency, mass):
            """Return fitting states after every layer, starting from layer 0."""
            history = [states]
            for layer in self.layers:
                states = layer(states, states, adjacency, mass)
                if not bool(torch.isfinite(states).all()):
                    raise RuntimeError('graph fitting states became non-finite')
                history.append(states)
            return history

        def read(self, fit_history, states, adjacency, mass):
            """Advance query states using fitting states only."""
            if len(fit_history) != len(self.layers) + 1:
                raise ValueError(
                    'fit history must hold one state per graph layer plus the '
                    'layer-0 state')
            for layer, source in zip(self.layers, fit_history):
                states = layer(source, states, adjacency, mass)
                if not bool(torch.isfinite(states).all()):
                    raise RuntimeError('graph query states became non-finite')
            return states

        def logits(self, states):
            return self.head(self.head_dropout(self.output_norm(states)))

    return InductiveTypedGraph(
        input_dim, hyper['hidden'], hyper['layers'], hyper['dropout'],
        len(RELATIONS)).to(device)


def _dense_adjacency(neighbors, weights, fit_count):
    """Materialize fixed, label-independent relations once per fold pool."""
    count, relations, _ = neighbors.shape
    adjacency = np.zeros((relations, count, fit_count), dtype=np.float32)
    for relation in range(relations):
        rows, slots = np.nonzero(weights[:, relation] > 0)
        adjacency[relation, rows, neighbors[rows, relation, slots]] = (
            weights[rows, relation, slots])
    return adjacency, weights.sum(axis=2, dtype=np.float32)


def _stack_tensors(arrays, device, torch):
    tensors = {}
    for pool in ('fit', 'inner', 'outer'):
        tensors[f'{pool}_x'] = torch.from_numpy(
            getattr(arrays, f'{pool}_x')).to(device)
        adjacency, mass = _dense_adjacency(
            getattr(arrays, f'{pool}_neighbors'),
            getattr(arrays, f'{pool}_weights'), arrays.fit_x.shape[0])
        tensors[f'{pool}_adjacency'] = torch.from_numpy(adjacency).to(device)
        tensors[f'{pool}_mass'] = torch.from_numpy(mass).to(device)
    return tensors


def _episode_relations(adjacency, references):
    """Exclude query-group sources before every layer, without graph feedback."""
    graph = adjacency * references[None, None, :]
    totals = graph.sum(dim=2, keepdim=True)
    mass = (totals.squeeze(-1) > 0).to(graph.dtype).T
    totals.masked_fill_(totals == 0, 1)
    graph.div_(totals)
    return graph, mass


def predict_pool(model, tensors, fit_history, pool, ids, batch_size, device):
    """Predict one held-out pool in request order; empty pools stay empty."""
    torch, _ = _torch_modules()
    if not ids:
        return {'ids': [], 'gain': [], 'prob': []}
    features = tensors[f'{pool}_x']
    adjacency = tensors[f'{pool}_adjacency']
    mass = tensors[f'{pool}_mass']
    if features.shape[0] != len(ids) or adjacency.shape[1] != len(ids):
        raise ValueError(f'{pool} arrays must align with the request ID order')
    model.eval()
    gain_weights = torch.tensor(CLASS_GAIN, dtype=torch.float32, device=device)
    probabilities, gains = [], []
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            stop = min(batch_size, len(ids) - start)
            chunk = slice(start, start + stop)
            unknown = torch.zeros(stop, dtype=torch.long, device=device)
            states = model.initial_states(features[chunk], unknown)
            states = model.read(fit_history, states, adjacency[:, chunk],
                                mass[chunk])
            logits = model.logits(states)
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError('graph model produced non-finite logits')
            probability = torch.softmax(logits.float(), dim=-1)
            gain = (probability * gain_weights).sum(dim=1)
            if not bool(torch.isfinite(probability).all()):
                raise RuntimeError(
                    'graph model produced non-finite class probabilities')
            if not bool(torch.isfinite(gain).all()):
                raise RuntimeError('graph model produced non-finite gains')
            probabilities.append((1.0 - probability[:, 0]).float().cpu())
            gains.append(gain.float().cpu())
    return {'ids': list(ids),
            'gain': torch.cat(gains).numpy().astype(np.float64).tolist(),
            'prob': torch.cat(probabilities).numpy().astype(np.float64).tolist()}


def train_fold(request, fold, arrays, device):
    """Train one fresh model on one fold and return per-epoch predictions."""
    torch, nn = _torch_modules()
    hyper = validate_hyper(request['hyper'])
    mode = hyper['mode']
    fit_ids = list(fold['fit'])
    inner_ids = list(fold['inner_evaluate'])
    evaluate_ids = list(fold['evaluate'])
    labels = np.asarray(
        [fold['labels'][pid] for pid in fit_ids], dtype=np.int64)
    fit_groups = arrays.fit_groups
    fit_count = len(fit_ids)
    batch_size = hyper['batch_size']
    override = fold.get('epochs')
    epochs = hyper['epochs'] if override is None else int(override)

    tensors = _stack_tensors(arrays, device, torch)
    fold_seed = int(request['seed']) + int(fold['seed'])
    torch.manual_seed(fold_seed)
    model = build_model(arrays.feature_dim, hyper, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hyper['lr'],
        weight_decay=hyper['weight_decay'])
    order_generator = torch.Generator()
    order_generator.manual_seed(fold_seed)
    report = []
    try:
        for epoch in range(1, epochs + 1):
            epoch_started = time.time()
            model.train()
            order = torch.randperm(
                fit_count, generator=order_generator).tolist()
            total_loss = 0.0
            for start in range(0, fit_count, batch_size):
                rows = order[start:start + batch_size]
                context, references = episode_context(labels, fit_groups, rows, mode)
                ratings = torch.from_numpy(context).to(device)
                graph, mass = _episode_relations(
                    tensors['fit_adjacency'], torch.from_numpy(references).to(device))
                targets = torch.from_numpy(labels[rows] - 1).to(device)
                row_index = torch.from_numpy(
                    np.asarray(rows, dtype=np.int64)).to(device)
                states = model.initial_states(tensors['fit_x'], ratings)
                history = model.propagate(
                    states, graph, mass)
                logits = model.logits(history[-1][row_index])
                loss = nn.functional.cross_entropy(
                    logits, targets,
                    label_smoothing=hyper['label_smoothing'])
                if not bool(torch.isfinite(loss).all()):
                    raise RuntimeError(
                        f"fold {fold['seed']} epoch {epoch} produced a "
                        'non-finite loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.detach()) * len(rows)
                del states, history, logits, loss, targets, row_index
                del ratings, context, references, graph, mass
            model.eval()
            with torch.inference_mode():
                context, _ = episode_context(labels, fit_groups, [], mode)
                ratings = torch.from_numpy(context).to(device)
                initial = model.initial_states(tensors['fit_x'], ratings)
                fit_history = model.propagate(
                    initial, tensors['fit_adjacency'], tensors['fit_mass'])
                inner = predict_pool(model, tensors, fit_history, 'inner',
                                     inner_ids, batch_size, device)
                outer = predict_pool(model, tensors, fit_history, 'outer',
                                     evaluate_ids, batch_size, device)
            row = {'epoch': epoch,
                   'loss': round(total_loss / max(1, fit_count), 6),
                   'inner': inner,
                   'outer': outer}
            report.append(row)
            print(json.dumps({
                'fold': fold['seed'], 'epoch': epoch, 'loss': row['loss'],
                'inner_rows': len(inner_ids), 'outer_rows': len(evaluate_ids),
                'seconds': round(time.time() - epoch_started, 2)}), flush=True)
        return report
    finally:
        del optimizer, model
        gc.collect()
        torch.cuda.empty_cache()


# --- output ----------------------------------------------------------------

def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(payload), encoding='utf-8')
    os.replace(temporary, path)


def architecture_summary(hyper):
    return {
        'name': 'inductive-typed-paper-graph',
        'mode': hyper['mode'],
        'relations': list(RELATIONS),
        'width': hyper['hidden'],
        'layers': hyper['layers'],
        'rating_embedding': RATING_CLASSES,
        'unknown_rating': UNKNOWN_RATING,
        'aggregation': 'relation-gated normalized edge weights',
        'dropout': hyper['dropout'],
        'loss': 'cross-entropy',
        'label_smoothing': hyper['label_smoothing'],
        'optimizer': 'AdamW',
        'lr': hyper['lr'],
        'weight_decay': hyper['weight_decay'],
        'batch_size': hyper['batch_size'],
        'max_epochs': hyper['epochs'],
        'context_masking': (
            'mask every fitting label in the target title groups before any '
            'message passing'),
        'inference': (
            'held-out queries read fitting hidden states only; queries never '
            'update fitting states'),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--fold-dir', required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args(argv)
    threads = max(1, min(int(args.threads), MAX_THREADS))
    torch, _ = _torch_modules()
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Already fixed for this process; the intra-op cap above still applies.
        pass

    request = json.loads(Path(args.request).read_text(encoding='utf-8'))
    hyper = validate_request(request)
    if not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA is required for graph_worker; CPU fallback is disabled')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')
    fraction = float(request['memory_fraction'])
    torch.cuda.set_per_process_memory_fraction(fraction)

    fold_dir = Path(args.fold_dir)
    fold_dir.mkdir(parents=True, exist_ok=True)
    Path(args.result).parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    folds = []
    for fold in request['folds']:
        fold_started = time.time()
        arrays = load_fold_arrays(fold, request['groups'])
        print(json.dumps({
            'fold': fold['seed'], 'arrays': arrays.path,
            'array_sha256': arrays.sha256, 'mode': hyper['mode'],
            'fit_rows': arrays.rows['fit'],
            'inner_rows': arrays.rows['inner'],
            'outer_rows': arrays.rows['outer'],
            'dimension': arrays.feature_dim,
            'neighbors': arrays.neighbor_count,
            'relations': list(RELATIONS), 'source': request['source_sha256'],
        }), flush=True)
        rows = train_fold(request, fold, arrays, device)
        entry = {'seed': fold['seed'], 'digest': fold['digest'],
                 'source': request['source_sha256'], 'epochs': rows,
                 'wall_seconds': round(time.time() - fold_started, 2)}
        write_json_atomic(fold_dir / f"fold-{fold['seed']}.json", entry)
        folds.append(entry)
        print(json.dumps({'fold': fold['seed'], 'epochs': len(rows),
                          'wall': entry['wall_seconds'],
                          'device': str(device)}), flush=True)
        del arrays
        torch.cuda.empty_cache()
    payload = {'architecture': architecture_summary(hyper),
               'source': request['source_sha256'], 'seed': request['seed'],
               'hyper': request['hyper'], 'device': str(device),
               'gpu': torch.cuda.get_device_name(device),
               'memory_fraction': fraction, 'threads': threads,
               'wall_seconds': round(time.time() - started, 2),
               'folds': folds}
    write_json_atomic(Path(args.result), payload)
    print(json.dumps({'folds': len(folds), 'wall': payload['wall_seconds'],
                      'mode': hyper['mode'], 'device': str(device)}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
