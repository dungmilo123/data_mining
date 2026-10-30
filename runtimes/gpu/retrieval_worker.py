"""Rated-reference cross-attention worker for the isolated GPU runtime.

Architecture
------------
Frozen BGE-base token states (``[N, 64, 768]`` float16 plus an attention mask,
unique string IDs and no labels) are the only text representation. One shared
trainable projection maps token states to a 128-wide space followed by
LayerNorm. A query token sequence attends over itself (self-attention), then
over the flattened tokens of retrieved rated references (cross-attention).
Memory keys are content-derived projected tokens; memory values add a learned
five-level rating embedding, so a reference's rating changes the evidence the
query reads but never the query's own training target. Two pre-norm residual
blocks (four heads, dropout 0.2, GELU feed-forward width 2x) precede a final
LayerNorm and a five-class head read from the query CLS token (position 0).
``P(Label > 1) = 1 - p1`` and ``gain = sum(probs * (label - 1) / 4)`` are
reported exactly like the other goal workers.

References come from the request: ranked candidate lists per query that are
restricted to that fold's training IDs, exclude the query's entire normalized
title group and contain unique reference title groups. Training samples
``support_count`` references from the first 32 candidates with a deterministic
per-fold RNG; evaluation uses the fixed first ``support_count``. The query's
label is used only as the cross-entropy target; support ratings enter only via
the rating embedding, and a query is never its own reference. ``mode``
``'query-only'`` keeps the identical query projection, self-attention,
feed-forward blocks and head (same module tree, same initialization) and skips
the cross-attention contribution; memory tensors are not staged to the GPU in
that mode.

Request contract
----------------
``--request`` is a JSON object with ``token_cache``, ``groups`` (id ->
normalized title), ``seed``, ``hyper`` (``epochs``, ``batch_size``, ``lr``,
``weight_decay``, ``hidden``, ``heads``, ``layers``, ``dropout``,
``support_count``, ``label_smoothing``, ``mode``), ``source_sha256``,
``memory_fraction`` and ``folds``. A fold carries ``seed``, ``fit``,
``inner_evaluate``, ``evaluate``, fit-only ``labels``, per-query ``neighbors``
and a ``digest``; an optional fold ``epochs`` overrides ``hyper['epochs']``
for a full-outer refit.

Every fold is validated before any training: labels cover exactly the fit IDs;
fit, inner and outer ID sets are pairwise disjoint and title-group disjoint;
every support ID is a fit ID that is not the query and does not share the
query's normalized title group; support groups are unique; neighbor lists are
present for every query and have at least ``support_count`` entries. The
worker also rejects any token-cache array named like a label.

Execution
---------
The token NPZ is loaded once into CPU memory; only per-batch slices are staged
to the GPU. A fresh model and optimizer are trained per fold with constant
AdamW learning rate and no schedule, so a fold epoch override never changes
earlier training trajectories; gradients are clipped at norm 1.0. Every epoch
evaluates the inner and outer rows
in eval mode and returns probabilities and gains in request order; an empty
inner set is valid (full-outer refit). Each complete fold is written atomically
as ``fold-<seed>.json``; the merged result is written after all folds. Finite
losses and model outputs are enforced. CUDA is required (no CPU fallback or
fabricated output), threads are hard-capped at two and GPU memory at the
request fraction (hard cap 0.6); GPU state is released between folds. Logs are
one bounded JSON line per epoch and per fold.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')

import numpy as np

import torch
from torch import nn

MODES = ('retrieval', 'query-only')
MAX_THREADS = 2
MAX_MEMORY_FRACTION = 0.6
TOKEN_DIM = 768
TRAIN_CANDIDATES = 32
MAX_EPOCHS = 1000
SUPPORT_SEED_OFFSET = 1_000_003
HYPER_KEYS = (
    'epochs', 'batch_size', 'lr', 'weight_decay', 'hidden', 'heads', 'layers',
    'dropout', 'support_count', 'label_smoothing', 'mode',
)
CLASS_GAIN = torch.tensor((0.0, 0.25, 0.5, 0.75, 1.0), dtype=torch.float32)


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
    """Validate the fixed hyperparameters and return the normalized view."""
    if not isinstance(hyper, dict):
        raise ValueError(f'hyper must be an object, got {type(hyper)!r}')
    missing = [key for key in HYPER_KEYS if key not in hyper]
    if missing:
        raise ValueError(f'hyper is missing required keys: {missing}')
    if hyper['mode'] not in MODES:
        raise ValueError(f"hyper.mode must be one of {MODES}, got {hyper['mode']!r}")
    epochs = _integer(hyper['epochs'], 'hyper.epochs', 1, MAX_EPOCHS)
    batch_size = _integer(hyper['batch_size'], 'hyper.batch_size', 1)
    lr = _number(hyper['lr'], 'hyper.lr', minimum=0.0)
    if lr == 0.0:
        raise ValueError('hyper.lr must be positive')
    weight_decay = _number(hyper['weight_decay'], 'hyper.weight_decay', minimum=0.0)
    hidden = _integer(hyper['hidden'], 'hyper.hidden', 1)
    heads = _integer(hyper['heads'], 'hyper.heads', 1, hidden)
    if hidden % heads:
        raise ValueError(f'hyper.hidden {hidden} must be divisible by hyper.heads {heads}')
    layers = _integer(hyper['layers'], 'hyper.layers', 1)
    dropout = _number(hyper['dropout'], 'hyper.dropout', minimum=0.0, maximum=1.0)
    if dropout >= 1.0:
        raise ValueError('hyper.dropout must be < 1')
    support_count = _integer(
        hyper['support_count'], 'hyper.support_count', 1, TRAIN_CANDIDATES)
    smoothing = _number(
        hyper['label_smoothing'], 'hyper.label_smoothing', minimum=0.0, maximum=1.0)
    if smoothing >= 1.0:
        raise ValueError('hyper.label_smoothing must be < 1')
    return {'epochs': epochs, 'batch_size': batch_size, 'lr': lr,
            'weight_decay': weight_decay, 'hidden': hidden, 'heads': heads,
            'layers': layers, 'dropout': dropout,
            'support_count': support_count, 'label_smoothing': smoothing,
            'mode': hyper['mode']}


def validate_fold(fold, position, groups, hyper):
    """Validate one fold's labels, partitions, retrieval lists and digest."""
    name = f'fold {position}'
    if not isinstance(fold, dict):
        raise ValueError(f'{name} must be an object, got {type(fold)!r}')
    for key in ('seed', 'fit', 'inner_evaluate', 'evaluate', 'labels',
                'neighbors', 'digest'):
        if key not in fold:
            raise ValueError(f'{name} is missing required key {key!r}')
    _integer(fold['seed'], f'{name} seed', 0)
    _string(fold['digest'], f'{name} digest')
    # An optional per-fold epoch override may be encoded as JSON null.
    if fold.get('epochs') is not None:
        _integer(fold['epochs'], f'{name} epochs', 1, MAX_EPOCHS)
    fit = _id_list(fold['fit'], f'{name} fit', allow_empty=False)
    inner = _id_list(fold['inner_evaluate'], f'{name} inner_evaluate', allow_empty=True)
    evaluate = _id_list(fold['evaluate'], f'{name} evaluate', allow_empty=False)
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

    queries = fit + inner + evaluate
    for pid in queries:
        if pid not in groups:
            raise ValueError(f'{name} groups is missing query ID {pid!r}')
    fit_groups = {groups[pid] for pid in fit}
    held_groups = {groups[pid] for pid in inner + evaluate}
    shared = fit_groups & held_groups
    if shared:
        raise ValueError(
            f'{name} training and evaluation rows share normalized title groups: '
            f'{sorted(shared)[:3]}')

    neighbors = fold['neighbors']
    if not isinstance(neighbors, dict):
        raise ValueError(f'{name} neighbors must be an object, got {type(neighbors)!r}')
    query_set = set(queries)
    missing = sorted(query_set - set(neighbors))[:3]
    extra = sorted(set(neighbors) - query_set)[:3]
    if missing or extra:
        raise ValueError(
            f'{name} neighbors must cover exactly the query IDs '
            f'(missing={missing}, extra={extra})')
    support_count = hyper['support_count']
    for query in queries:
        query_group = groups[query]
        candidates = neighbors[query]
        if not isinstance(candidates, list):
            raise ValueError(f'{name} neighbors for {query!r} must be a list')
        seen_ids, seen_groups = set(), set()
        for candidate in candidates:
            _string(candidate, f'{name} reference for {query!r}')
            if candidate == query:
                raise ValueError(
                    f'{name} query {query!r} is its own reference; '
                    'the query label must not be a model input')
            if candidate in seen_ids:
                raise ValueError(
                    f'{name} query {query!r} repeats reference {candidate!r}')
            seen_ids.add(candidate)
            if candidate not in fit_set:
                raise ValueError(
                    f'{name} query {query!r} has non-fit support {candidate!r}; '
                    'held-out support leakage')
            if candidate not in groups:
                raise ValueError(
                    f'{name} groups is missing support ID {candidate!r}')
            group = groups[candidate]
            if group == query_group:
                raise ValueError(
                    f'{name} query {query!r} references same-title-group '
                    f'{candidate!r}; own-group leakage')
            if group in seen_groups:
                raise ValueError(
                    f'{name} query {query!r} repeats reference title group '
                    f'{group!r}')
            seen_groups.add(group)
        if len(candidates) < support_count:
            raise ValueError(
                f'{name} query {query!r} has {len(candidates)} candidates, '
                f'fewer than support_count {support_count}')


def validate_request(request):
    """Validate the whole request without touching the token cache or GPU."""
    if not isinstance(request, dict):
        raise ValueError(f'request must be an object, got {type(request)!r}')
    for key in ('labels', 'label'):
        if key in request:
            raise ValueError(
                'population-level labels are forbidden; pass fit-only fold labels')
    _string(request.get('token_cache'), 'token_cache')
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
    fraction = _number(request.get('memory_fraction'), 'memory_fraction', minimum=0.0)
    if not 0.0 < fraction <= MAX_MEMORY_FRACTION:
        raise ValueError(
            f'memory_fraction must be in (0, {MAX_MEMORY_FRACTION}], got {fraction}')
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


# --- token cache -----------------------------------------------------------

class TokenCache:
    """Read-only CPU cache of frozen token states, loaded exactly once."""

    def __init__(self, ids, states, mask, metadata, path):
        self.ids = ids
        self.states = states
        self.mask = mask
        self.metadata = metadata
        self.path = path
        self.index = {pid: row for row, pid in enumerate(ids)}

    def gather(self, ids):
        rows = np.fromiter((self.index[pid] for pid in ids), dtype=np.int64,
                           count=len(ids))
        return self.states[rows], self.mask[rows]

    def gather_references(self, support_lists):
        rows = np.asarray(
            [[self.index[pid] for pid in references] for references in support_lists],
            dtype=np.int64)
        return self.states[rows], self.mask[rows]


def _parse_ids(raw):
    if raw.ndim != 1:
        raise ValueError(f'token cache ids must be one-dimensional, got {raw.ndim}')
    kind = raw.dtype.kind
    if kind == 'U':
        ids = [str(value) for value in raw.tolist()]
    elif kind == 'S':
        ids = [value.decode('utf-8') for value in raw.tolist()]
    elif kind == 'O':
        ids = []
        for value in raw.tolist():
            if isinstance(value, bytes):
                value = value.decode('utf-8')
            if not isinstance(value, str):
                raise ValueError('token cache IDs must be strings')
            ids.append(value)
    else:
        raise ValueError(f'token cache ids must be strings, got dtype {raw.dtype}')
    if any(not pid for pid in ids):
        raise ValueError('token cache IDs must be non-empty strings')
    if len(set(ids)) != len(ids):
        raise ValueError('token cache IDs must be unique')
    return ids


def _parse_metadata(raw):
    if isinstance(raw, np.ndarray):
        if raw.size != 1:
            raise ValueError('token cache metadata must be one JSON value')
        raw = raw.reshape(-1)[0]
    if isinstance(raw, np.bytes_):
        raw = bytes(raw)
    if isinstance(raw, bytes):
        raw = raw.decode('utf-8')
    if not isinstance(raw, str):
        raise ValueError('token cache metadata must be a JSON string')
    try:
        metadata = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f'token cache metadata is not valid JSON: {error}') from error
    if not isinstance(metadata, dict):
        raise ValueError('token cache metadata must be a JSON object')
    return metadata


def load_token_cache(path):
    """Load the NPZ once; masks follow attention-mask semantics (True = valid)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'missing token cache {path}')
    with np.load(path, allow_pickle=False) as archive:
        names = set(archive.files)
        required = {'ids', 'states', 'mask', 'metadata'}
        missing = sorted(required - names)
        if missing:
            raise ValueError(f'token cache {path} is missing arrays {missing}')
        for name in names:
            if 'label' in name.lower():
                raise ValueError(
                    f'token cache {path} must not contain label array {name!r}')
        ids = _parse_ids(np.asarray(archive['ids']))
        states = np.ascontiguousarray(archive['states'])
        raw_mask = np.ascontiguousarray(archive['mask'])
        metadata = _parse_metadata(archive['metadata'])

    sequence = metadata.get('max_length')
    if type(sequence) is not int or not 1 <= sequence <= 512:
        raise ValueError('token cache max_length must be an integer within [1, 512]')
    if states.dtype != np.float16:
        raise ValueError(
            f'token cache states must be float16, got {states.dtype}')
    if states.ndim != 3 or states.shape[1:] != (sequence, TOKEN_DIM):
        raise ValueError(
            f'token cache states must have shape [N, {sequence}, {TOKEN_DIM}], '
            f'got {states.shape}')
    if states.shape[0] != len(ids):
        raise ValueError(
            f'token cache has {states.shape[0]} state rows but {len(ids)} IDs')
    if raw_mask.ndim != 2 or raw_mask.shape != (states.shape[0], sequence):
        raise ValueError(
            f'token cache mask must have shape [{states.shape[0]}, {sequence}], '
            f'got {raw_mask.shape}')
    if raw_mask.dtype == np.bool_:
        mask = raw_mask.astype(bool, copy=False)
    elif raw_mask.dtype.kind in ('i', 'u') and np.isin(raw_mask, (0, 1)).all():
        mask = raw_mask.astype(bool)
    else:
        raise ValueError(
            'token cache mask must be boolean (True marks a valid token)')
    if not bool(mask.any(axis=1).all()):
        raise ValueError('every token cache row must have at least one valid token')
    if not bool(mask[:, 0].all()):
        raise ValueError(
            'token cache position 0 (query CLS) must be valid for every row')
    if not bool(np.isfinite(states).all()):
        raise ValueError('token cache states contain non-finite values')
    cls_index = metadata.get('cls_index')
    if cls_index is not None and cls_index != 0:
        raise ValueError(
            f'token cache cls_index={cls_index!r} must be 0 for query CLS pooling')
    for key in ('row_count', 'rows'):
        rows = metadata.get(key)
        if rows is None:
            continue
        if (isinstance(rows, bool) or not isinstance(rows, (int, float))
                or not float(rows).is_integer()):
            raise ValueError(
                f'token cache metadata {key}={rows!r} is not an integer count')
        if int(rows) != len(ids):
            raise ValueError(
                f'token cache metadata {key}={rows!r} differs from {len(ids)}')
    return TokenCache(ids, states, mask, metadata, str(path))


def validate_cache_coverage(request, cache):
    """Every query and support ID used by any fold must exist in the cache."""
    needed = set()
    for fold in request['folds']:
        needed.update(fold['fit'])
        needed.update(fold['inner_evaluate'])
        needed.update(fold['evaluate'])
        for candidates in fold['neighbors'].values():
            needed.update(candidates)
    missing = sorted(needed - set(cache.index))
    if missing:
        raise ValueError(
            f'token cache {cache.path} is missing {len(missing)} required IDs, '
            f'e.g. {missing[:3]}')


# --- model -----------------------------------------------------------------

class AttentionBlock(nn.Module):
    """Pre-norm query self-attention, memory cross-attention and feed-forward."""

    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.self_norm = nn.LayerNorm(hidden)
        self.self_attention = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True)
        self.memory_norm = nn.LayerNorm(hidden)
        self.memory_attention = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, 2 * hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(2 * hidden, hidden))
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, query_mask, memory_key=None, memory_value=None,
                memory_mask=None, use_memory=False):
        residual = self.self_norm(query)
        attended, _ = self.self_attention(
            residual, residual, residual, key_padding_mask=~query_mask,
            need_weights=False)
        query = query + self.dropout(attended)
        if use_memory:
            residual = self.memory_norm(query)
            attended, _ = self.memory_attention(
                residual, memory_key, memory_value,
                key_padding_mask=~memory_mask, need_weights=False)
            query = query + self.dropout(attended)
        query = query + self.dropout(self.ffn(self.ffn_norm(query)))
        return query


class RatedReferenceModel(nn.Module):
    """Shared token projection plus query and rated-reference attention blocks."""

    def __init__(self, mode, hidden, heads, layers, dropout, input_dim):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'unknown mode {mode!r}')
        self.mode = mode
        self.token_projection = nn.Linear(input_dim, hidden)
        self.token_norm = nn.LayerNorm(hidden)
        self.rating_embedding = nn.Embedding(5, hidden)
        self.blocks = nn.ModuleList([
            AttentionBlock(hidden, heads, dropout) for _ in range(layers)])
        self.output_norm = nn.LayerNorm(hidden)
        self.head_dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 5)

    @property
    def uses_memory(self):
        return self.mode == 'retrieval'

    def encode_tokens(self, states):
        return self.token_norm(self.token_projection(states))

    def forward(self, query_states, query_mask, memory_states=None,
                memory_mask=None, memory_labels=None):
        query = self.encode_tokens(query_states)
        use_memory = self.uses_memory
        memory_key = memory_value = None
        if use_memory:
            if memory_states is None or memory_mask is None or memory_labels is None:
                raise ValueError(
                    'retrieval mode requires reference states, mask and labels')
            memory = self.encode_tokens(memory_states)
            references = int(memory_labels.shape[1])
            tokens = int(memory_states.shape[1])
            if references <= 0 or tokens % references:
                raise ValueError(
                    'reference labels do not divide the flattened memory tokens')
            sequence = tokens // references
            rating = self.rating_embedding(memory_labels - 1)
            memory_key = memory
            memory_value = memory + rating.repeat_interleave(sequence, dim=1)
        elif memory_states is not None:
            raise ValueError('query-only mode must not receive memory tensors')
        for block in self.blocks:
            query = block(query, query_mask, memory_key, memory_value,
                          memory_mask, use_memory)
        pooled = query[:, 0]
        return self.head(self.head_dropout(self.output_norm(pooled)))


# --- batched staging and inference ----------------------------------------

def _stage_states(cache, ids, device):
    states, mask = cache.gather(ids)
    tensor = torch.from_numpy(states).to(device=device, dtype=torch.float32)
    valid = torch.from_numpy(mask).to(device=device, dtype=torch.bool)
    return tensor, valid


def _stage_references(cache, support_lists, labels, device):
    states, mask = cache.gather_references(support_lists)
    batch, references, sequence, dim = states.shape
    labels_array = np.asarray(
        [[labels[pid] for pid in references_] for references_ in support_lists],
        dtype=np.int64)
    tensor = torch.from_numpy(
        states.reshape(batch, references * sequence, dim)).to(
            device=device, dtype=torch.float32)
    valid = torch.from_numpy(
        mask.reshape(batch, references * sequence)).to(
            device=device, dtype=torch.bool)
    ratings = torch.from_numpy(labels_array).to(device=device)
    return tensor, valid, ratings


def predict(model, cache, query_ids, support_lists, device, batch_size, labels):
    """Return P(Label>1) and expected gain for query IDs, in request order."""
    if not query_ids:
        return {'ids': [], 'gain': [], 'prob': []}
    if len(support_lists) != len(query_ids):
        raise ValueError('support lists must align one-to-one with query IDs')
    model.eval()
    probabilities, gains = [], []
    gain_weights = CLASS_GAIN.to(device)
    with torch.inference_mode():
        for start in range(0, len(query_ids), batch_size):
            chunk = query_ids[start:start + batch_size]
            query_states, query_mask = _stage_states(cache, chunk, device)
            if model.uses_memory:
                memory_states, memory_mask, memory_labels = _stage_references(
                    cache, support_lists[start:start + batch_size], labels, device)
                logits = model(query_states, query_mask, memory_states,
                               memory_mask, memory_labels)
            else:
                logits = model(query_states, query_mask)
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError('model produced non-finite logits')
            batch_probs = torch.softmax(logits.float(), dim=-1)
            batch_gain = (batch_probs * gain_weights).sum(dim=1)
            if not bool(torch.isfinite(batch_probs).all()):
                raise RuntimeError('model produced non-finite class probabilities')
            if not bool(torch.isfinite(batch_gain).all()):
                raise RuntimeError('model produced non-finite gains')
            probabilities.append((1.0 - batch_probs[:, 0]).float().cpu())
            gains.append(batch_gain.float().cpu())
    probability = torch.cat(probabilities).numpy().astype(np.float64)
    gain = torch.cat(gains).numpy().astype(np.float64)
    return {'ids': list(query_ids), 'gain': gain.tolist(),
            'prob': probability.tolist()}


# --- training --------------------------------------------------------------

def train_fold(request, fold, cache, device):
    """Train one fresh model on one fold and return per-epoch predictions."""
    hyper = validate_hyper(request['hyper'])
    mode = hyper['mode']
    labels = fold['labels']
    fit_ids = list(fold['fit'])
    inner_ids = list(fold['inner_evaluate'])
    evaluate_ids = list(fold['evaluate'])
    batch_size = hyper['batch_size']
    support_count = hyper['support_count']
    override = fold.get('epochs')
    epochs = hyper['epochs'] if override is None else int(override)
    candidates = {
        pid: list(fold['neighbors'][pid])[:TRAIN_CANDIDATES] for pid in fit_ids}
    inner_support = [
        list(fold['neighbors'][pid][:support_count]) for pid in inner_ids]
    outer_support = [
        list(fold['neighbors'][pid][:support_count]) for pid in evaluate_ids]

    fold_seed = int(request['seed']) + int(fold['seed'])
    torch.manual_seed(fold_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = RatedReferenceModel(
        mode=mode, hidden=hyper['hidden'], heads=hyper['heads'],
        layers=hyper['layers'], dropout=hyper['dropout'],
        input_dim=int(cache.states.shape[2])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hyper['lr'], weight_decay=hyper['weight_decay'])
    # Separate streams keep the epoch batch order independent of the support
    # draws, so the query-only control sees the same row order as retrieval.
    order_generator = torch.Generator()
    order_generator.manual_seed(fold_seed)
    support_generator = torch.Generator()
    support_generator.manual_seed(fold_seed + SUPPORT_SEED_OFFSET)
    report = []
    try:
        for epoch in range(1, epochs + 1):
            epoch_started = time.time()
            model.train()
            order = torch.randperm(len(fit_ids), generator=order_generator).tolist()
            total_loss = 0.0
            for start in range(0, len(order), batch_size):
                rows = order[start:start + batch_size]
                batch_ids = [fit_ids[row] for row in rows]
                targets = torch.tensor(
                    [labels[pid] - 1 for pid in batch_ids],
                    dtype=torch.long, device=device)
                query_states, query_mask = _stage_states(cache, batch_ids, device)
                if model.uses_memory:
                    chosen = []
                    for pid in batch_ids:
                        pool = candidates[pid]
                        picked = torch.randperm(
                            len(pool), generator=support_generator
                        )[:support_count].tolist()
                        chosen.append([pool[index] for index in picked])
                    memory_states, memory_mask, memory_labels = _stage_references(
                        cache, chosen, labels, device)
                    logits = model(query_states, query_mask, memory_states,
                                   memory_mask, memory_labels)
                else:
                    logits = model(query_states, query_mask)
                loss = nn.functional.cross_entropy(
                    logits, targets,
                    label_smoothing=hyper['label_smoothing'])
                if not bool(torch.isfinite(loss).all()):
                    raise RuntimeError(
                        f"fold {fold['seed']} epoch {epoch} produced a non-finite loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.detach()) * len(batch_ids)
                del query_states, query_mask, logits, loss, targets
                if model.uses_memory:
                    del memory_states, memory_mask, memory_labels
            inner = predict(model, cache, inner_ids, inner_support, device,
                            batch_size, labels)
            outer = predict(model, cache, evaluate_ids, outer_support, device,
                            batch_size, labels)
            row = {'epoch': epoch,
                   'loss': round(total_loss / max(1, len(fit_ids)), 6),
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
        'name': 'rated-reference-cross-attention',
        'text': 'frozen-bge-base-token-states',
        'mode': hyper['mode'],
        'width': hyper['hidden'],
        'heads': hyper['heads'],
        'layers': hyper['layers'],
        'ffn_width': 2 * hyper['hidden'],
        'dropout': hyper['dropout'],
        'support_count': hyper['support_count'],
        'training_candidates': TRAIN_CANDIDATES,
        'pooling': 'cls',
        'rating_embedding': True,
        'loss': 'cross-entropy',
        'label_smoothing': hyper['label_smoothing'],
        'optimizer': 'AdamW',
        'lr': hyper['lr'],
        'weight_decay': hyper['weight_decay'],
        'batch_size': hyper['batch_size'],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--fold-dir', required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args(argv)
    threads = max(1, min(int(args.threads), MAX_THREADS))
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
            'CUDA is required for retrieval_worker; CPU fallback is disabled')
    device = torch.device('cuda')
    fraction = float(request['memory_fraction'])
    torch.cuda.set_per_process_memory_fraction(fraction)
    cache = load_token_cache(request['token_cache'])
    validate_cache_coverage(request, cache)

    metadata = cache.metadata
    print(json.dumps({
        'start': True, 'device': str(device),
        'gpu': torch.cuda.get_device_name(device),
        'tokens': len(cache.ids), 'seq': int(cache.states.shape[1]),
        'dim': int(cache.states.shape[2]), 'mode': hyper['mode'],
        'folds': len(request['folds']), 'threads': threads,
        'memory_fraction': fraction, 'source': request['source_sha256'],
        'hyper': hyper, 'token_cache': cache.path,
        'token_metadata_keys': sorted(metadata),
        'token_model': metadata.get('model'),
        'token_revision': metadata.get('revision')}), flush=True)

    fold_dir = Path(args.fold_dir)
    fold_dir.mkdir(parents=True, exist_ok=True)
    Path(args.result).parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    folds = []
    for fold in request['folds']:
        fold_started = time.time()
        rows = train_fold(request, fold, cache, device)
        entry = {'seed': fold['seed'], 'digest': fold['digest'],
                 'source': request['source_sha256'], 'epochs': rows,
                 'wall_seconds': round(time.time() - fold_started, 2)}
        write_json_atomic(fold_dir / f"fold-{fold['seed']}.json", entry)
        folds.append(entry)
        print(json.dumps({'fold': fold['seed'], 'epochs': len(rows),
                          'wall': entry['wall_seconds'],
                          'device': str(device)}), flush=True)
        torch.cuda.empty_cache()
    payload = {'architecture': architecture_summary(hyper),
               'token_cache': cache.path, 'token_metadata': metadata,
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
