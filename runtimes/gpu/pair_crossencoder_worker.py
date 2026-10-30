"""Locally fine-tuned query/reference cross-encoder with a relative-rating head.

Architecture
------------
Every training example is a genuine Transformer text pair: ``[CLS] query
[SEP] reference [SEP]``.  The pinned local ``BAAI/bge-base-en-v1.5`` encoder
(original pretrained weights, never a previously fine-tuned copy) supplies the
pair CLS state.  A 32-wide reference-rating embedding concatenated to that CLS
state feeds ``Linear -> GELU -> Dropout(0.2) -> Linear`` and produces nine
relative-grade logits for deltas ``-4..4``.  For a reference rating anchor and
one of the five absolute query grades ``y=1..5`` the worker gathers the single
valid column ``y - anchor + 4``; only those five relative columns enter the
softmax/CE.  Invalid delta bins are never selected, so no probability mass is
clipped or fabricated.

``mode='rated'`` uses the known fitting reference rating both as the rating
embedding index and as the numeric decoding anchor.  ``mode='fixed-origin'``
keeps the same module tree and schedule but always uses embedding row 0 and a
constant anchor 3, so changing a reference rating cannot change any fixed-origin
logit or prediction; fitting-query labels still provide the CE targets.

Training samples ``train_references`` references per fitting query per epoch
uniformly without replacement (seed-deterministic and independent of rating
values) from the first 32 supplied candidates.  Evaluation uses the first
``eval_references`` candidates in their supplied order, converts every
reference independently to an absolute-grade probability vector, and averages
those vectors with equal paper-level weight before computing
``gain=dot(p, [0,.25,.5,.75,1])`` and ``P(Label>1)=1-p1``.

Request contract
----------------
``--request`` is a JSON object with ``seed``, ``source_sha256``,
``memory_fraction`` in ``(0, .6]``, an absolute ``corpus`` path, its
``corpus_sha256``, ordered label-free six-field ``metadata`` rows plus
``dataset`` (train-then-test), ``text_mode`` (``title`` or
``title-abstract``), ``groups`` (id -> canonical normalized title),
``hyper`` and ``folds``.  Hyper keys are exactly ``epochs``, ``batch_size``,
``encoder_lr``, ``head_lr``, ``weight_decay``, ``hidden``, ``rating_dim``,
``trainable_layers``, ``dropout``, ``label_smoothing``, ``max_length``,
``train_references``, ``eval_references`` and ``mode``.  A fold is the actual
``RetrievalIndex.make_fold`` object (``seed``, ``fit``, ``inner_evaluate``,
``evaluate``, ``labels``, ``neighbors``, ``digest``) plus an optional ``epochs``
override not exceeding ``hyper['epochs']``.

Corpus text is validated through ``encode_memory_tokens.load_corpus`` with
``request['metadata']`` as the expected rows.  The worker never imports
``load_source_papers``/``load_papers`` and never reads the original train CSV,
so held-out labels are not materialized.  Every fold is validated before CUDA
is touched: labels cover exactly the fit IDs, fit/inner/outer ID and title-group
pools are disjoint, references are fitting IDs, the query's own group and
duplicate reference groups are rejected, and held-out label keys are refused.

Execution
---------
Trailing imports keep this module importable without torch/transformers for
CPU-side validation/aggregation tests.  CUDA is required; there is no CPU
fallback.  The GPU memory fraction is capped at 0.6, threads at two, and
deterministic algorithms plus ``CUBLAS_WORKSPACE_CONFIG`` are enforced.  The
encoder embeddings, pooler and all but the final two encoder layers are frozen;
those layers train at ``encoder_lr`` and the head/rating embedding at
``head_lr``, with constant learning rates, AdamW, weight decay and gradient clip
1.0.  A fresh pretrained encoder and head are built for every fold and released
afterwards.  Each finished fold is written atomically as ``fold-<seed>.json``
in the shape consumed by ``scripts.goal_retrieval.cached_fold``; peak GPU
allocated/reserved bytes and bounded per-epoch timing are recorded for resource
verification.

License provenance: the pinned local cache model card records BGE-base-en-v1.5
as MIT-licensed (see runtimes/gpu/encode_memory_tokens.py and
``~/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5/snapshots/
a5beb1e3e68b9ab74eb54cfd186867f64f240e1a/README.md``).
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import random
import re
import sys
import time
from pathlib import Path

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from reading_priority.splits import normalize_title  # noqa: E402

MODEL = 'BAAI/bge-base-en-v1.5'
REVISION = 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'
LICENSE = 'MIT'
TEXT_MODES = ('title', 'title-abstract')
MODES = ('rated', 'fixed-origin')
MAX_THREADS = 2
MAX_MEMORY_FRACTION = 0.6
ENCODER_POSITION_LIMIT = 512
ENCODER_LAYERS = 12
GRADIENT_CLIP = 1.0
RATING_ROWS = 6
FIXED_ORIGIN_EMBEDDING = 0
FIXED_ORIGIN_ANCHOR = 3
GRADES = (1, 2, 3, 4, 5)
DELTAS = tuple(range(-4, 5))
NUM_RELATIVE_LOGITS = len(DELTAS)
GRADE_GAIN = np.asarray((0.0, 0.25, 0.5, 0.75, 1.0), dtype=np.float64)
SAMPLING_SEED_OFFSET = 1_000_003
PAIR_CHUNK = 32
HEX64 = re.compile(r'[0-9a-f]{64}')
METADATA_FIELDS = ('id', 'title', 'venue', 'year', 'authors', 'doi', 'dataset')
FORBIDDEN_REQUEST_KEYS = ('label', 'labels', 'rating', 'ratings', 'target', 'targets')
HYPER_KEYS = (
    'epochs', 'batch_size', 'encoder_lr', 'head_lr', 'weight_decay', 'hidden',
    'rating_dim', 'trainable_layers', 'dropout', 'label_smoothing', 'max_length',
    'train_references', 'eval_references', 'mode',
)
FOLD_KEYS = (
    'seed', 'fit', 'inner_evaluate', 'evaluate', 'labels', 'neighbors', 'digest',
)
REQUEST_KEYS = (
    'seed', 'source_sha256', 'memory_fraction', 'corpus', 'corpus_sha256',
    'metadata', 'text_mode', 'groups', 'hyper', 'folds',
)
_CORPUS_MODULE = None


# --- small validators ------------------------------------------------------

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


# --- request validation ----------------------------------------------------

def _corpus_module():
    """Import the pure corpus validator lazily (numpy/data only, no torch)."""
    global _CORPUS_MODULE
    if _CORPUS_MODULE is None:
        path = Path(__file__).with_name('encode_memory_tokens.py')
        spec = importlib.util.spec_from_file_location(
            '_pair_crossencoder_corpus', path)
        if spec is None or spec.loader is None:
            raise ImportError(f'cannot load corpus validator from {path}')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CORPUS_MODULE = module
    return _CORPUS_MODULE


def validate_metadata(metadata):
    """Validate ordered six-field rows plus dataset; reject label-like keys."""
    if not isinstance(metadata, list) or not metadata:
        raise ValueError('metadata must be a non-empty ordered list of rows')
    expected = set(METADATA_FIELDS)
    seen = set()
    for index, row in enumerate(metadata):
        where = f'metadata[{index}]'
        if not isinstance(row, dict):
            raise ValueError(f'{where} must be an object')
        keys = set(row)
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        if missing or extra:
            raise ValueError(
                f'{where} schema mismatch: missing={missing}, extra={extra}; '
                'metadata must not carry labels/ratings/targets')
        for field in ('id', 'title', 'venue', 'authors', 'doi'):
            if not isinstance(row[field], str):
                raise ValueError(f'{where}.{field} must be a string')
        if not row['id'].strip():
            raise ValueError(f'{where}.id must not be blank')
        if not row['title'].strip():
            raise ValueError(f'{where}.title must not be blank')
        if type(row['year']) is not int:
            raise ValueError(f'{where}.year must be an integer')
        if row['dataset'] not in ('train', 'test'):
            raise ValueError(f'{where}.dataset must be "train" or "test"')
        if row['id'] in seen:
            raise ValueError(f'{where}.id {row["id"]!r} is duplicated')
        seen.add(row['id'])
    return metadata


def validate_groups(groups, metadata):
    """Validate the canonical title-group mapping against the metadata titles."""
    if not isinstance(groups, dict) or not groups:
        raise ValueError('groups must be a non-empty object mapping ID -> title')
    title_by_id = {row['id']: row['title'] for row in metadata}
    unknown = sorted(set(groups) - set(title_by_id))
    if unknown:
        raise ValueError(f'groups references IDs absent from metadata: {unknown[:5]}')
    for pid, group in groups.items():
        _string(pid, 'groups ID')
        _string(group, f'groups[{pid!r}]')
        expected = normalize_title(title_by_id[pid])
        if group != expected:
            raise ValueError(
                f'groups[{pid!r}] is stale: {group!r} != {expected!r}')
    return groups


def validate_hyper(hyper):
    """Validate the exact pilot hyperparameter schema and normalize values."""
    if not isinstance(hyper, dict):
        raise ValueError(f'hyper must be an object, got {type(hyper)!r}')
    missing = [key for key in HYPER_KEYS if key not in hyper]
    extra = sorted(set(hyper) - set(HYPER_KEYS))
    if missing or extra:
        raise ValueError(f'hyper keys mismatch: missing={missing}, extra={extra}')
    if hyper['mode'] not in MODES:
        raise ValueError(f'hyper.mode must be one of {MODES}, got {hyper["mode"]!r}')
    epochs = _integer(hyper['epochs'], 'hyper.epochs', 1)
    batch_size = _integer(hyper['batch_size'], 'hyper.batch_size', 1)
    encoder_lr = _number(hyper['encoder_lr'], 'hyper.encoder_lr', minimum=0.0)
    if encoder_lr == 0.0:
        raise ValueError('hyper.encoder_lr must be positive')
    head_lr = _number(hyper['head_lr'], 'hyper.head_lr', minimum=0.0)
    if head_lr == 0.0:
        raise ValueError('hyper.head_lr must be positive')
    weight_decay = _number(hyper['weight_decay'], 'hyper.weight_decay', minimum=0.0)
    hidden = _integer(hyper['hidden'], 'hyper.hidden', 1)
    rating_dim = _integer(hyper['rating_dim'], 'hyper.rating_dim', 1)
    trainable_layers = _integer(
        hyper['trainable_layers'], 'hyper.trainable_layers', 1, ENCODER_LAYERS)
    dropout = _number(hyper['dropout'], 'hyper.dropout', minimum=0.0, maximum=1.0)
    if dropout >= 1.0:
        raise ValueError('hyper.dropout must be < 1')
    smoothing = _number(
        hyper['label_smoothing'], 'hyper.label_smoothing', minimum=0.0, maximum=1.0)
    if smoothing >= 1.0:
        raise ValueError('hyper.label_smoothing must be < 1')
    max_length = _integer(
        hyper['max_length'], 'hyper.max_length', 1, ENCODER_POSITION_LIMIT)
    train_references = _integer(
        hyper['train_references'], 'hyper.train_references', 1)
    eval_references = _integer(
        hyper['eval_references'], 'hyper.eval_references', 1)
    return {
        'epochs': epochs, 'batch_size': batch_size, 'encoder_lr': encoder_lr,
        'head_lr': head_lr, 'weight_decay': weight_decay, 'hidden': hidden,
        'rating_dim': rating_dim, 'trainable_layers': trainable_layers,
        'dropout': dropout, 'label_smoothing': smoothing, 'max_length': max_length,
        'train_references': train_references, 'eval_references': eval_references,
        'mode': hyper['mode'],
    }


def validate_fold(fold, position, groups, hyper):
    """Validate one fold's labels, pools, retrieval lists and digest."""
    name = f'fold {position}'
    if not isinstance(fold, dict):
        raise ValueError(f'{name} must be an object, got {type(fold)!r}')
    missing = [key for key in FOLD_KEYS if key not in fold]
    extra = sorted(set(fold) - set(FOLD_KEYS) - {'epochs'})
    if missing or extra:
        raise ValueError(
            f'{name} keys mismatch: missing={missing}, extra={extra}')
    _integer(fold['seed'], f'{name} seed', 0)
    _string(fold['digest'], f'{name} digest')
    # The optional per-fold reduction is a shorter fresh refit, never longer.
    if fold.get('epochs') is not None:
        _integer(fold['epochs'], f'{name} epochs', 1, hyper['epochs'])
    fit = _id_list(fold['fit'], f'{name} fit', allow_empty=False)
    inner = _id_list(
        fold['inner_evaluate'], f'{name} inner_evaluate', allow_empty=True)
    evaluate = _id_list(fold['evaluate'], f'{name} evaluate', allow_empty=False)
    fit_set, inner_set, evaluate_set = set(fit), set(inner), set(evaluate)
    for left, left_name, right, right_name in (
            (fit_set, 'fit', inner_set, 'inner_evaluate'),
            (fit_set, 'fit', evaluate_set, 'evaluate'),
            (inner_set, 'inner_evaluate', evaluate_set, 'evaluate')):
        overlap = left & right
        if overlap:
            raise ValueError(
                f'{name} {left_name} and {right_name} overlap: {sorted(overlap)[:3]}')

    labels = fold['labels']
    if not isinstance(labels, dict):
        raise ValueError(f'{name} labels must be an object, got {type(labels)!r}')
    label_ids = set(labels)
    for pid in label_ids:
        if not isinstance(pid, str):
            raise ValueError(f'{name} label keys must be string IDs')
    missing_labels = sorted(fit_set - label_ids)[:3]
    extra_labels = sorted(label_ids - fit_set)[:3]
    if missing_labels or extra_labels:
        held_out = sorted((label_ids - fit_set) & (inner_set | evaluate_set))[:3]
        if held_out:
            raise ValueError(
                f'{name} carries held-out evaluation labels: {held_out}')
        raise ValueError(
            f'{name} labels must cover exactly the fit IDs '
            f'(missing={missing_labels}, extra={extra_labels})')
    for pid, value in labels.items():
        if type(value) is not int or not 1 <= value <= 5:
            raise ValueError(
                f'{name} label for {pid!r} must be an integer in 1..5')

    groups_by_pool = {}
    for pool_name, pool in (('fit', fit), ('inner_evaluate', inner),
                            ('evaluate', evaluate)):
        keys = set()
        for pid in pool:
            if pid not in groups:
                raise ValueError(
                    f'{name} groups is missing {pool_name} ID {pid!r}')
            keys.add(groups[pid])
        groups_by_pool[pool_name] = keys
    for left_name, right_name in (('fit', 'inner_evaluate'), ('fit', 'evaluate'),
                                  ('inner_evaluate', 'evaluate')):
        shared = groups_by_pool[left_name] & groups_by_pool[right_name]
        if shared:
            raise ValueError(
                f'{name} {left_name} and {right_name} share normalized title '
                f'groups: {sorted(shared)[:3]}')

    neighbors = fold['neighbors']
    if not isinstance(neighbors, dict):
        raise ValueError(f'{name} neighbors must be an object, got {type(neighbors)!r}')
    query_ids = fit + inner + evaluate
    query_set = set(query_ids)
    missing_neighbors = sorted(query_set - set(neighbors))[:3]
    extra_neighbors = sorted(set(neighbors) - query_set)[:3]
    if missing_neighbors or extra_neighbors:
        raise ValueError(
            f'{name} neighbors must cover exactly the query IDs '
            f'(missing={missing_neighbors}, extra={extra_neighbors})')
    for query in query_ids:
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
                    'the fitting-query label must never be a reference input')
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
        minimum = hyper['train_references'] if query in fit_set else 1
        if len(candidates) < minimum:
            raise ValueError(
                f'{name} query {query!r} has {len(candidates)} candidates, '
                f'fewer than the required {minimum}')


def validate_request(request):
    """Validate the whole request and corpus before any CUDA/model work."""
    if not isinstance(request, dict):
        raise ValueError(f'request must be an object, got {type(request)!r}')
    for key in FORBIDDEN_REQUEST_KEYS:
        if key in request:
            raise ValueError(
                f'request-level {key!r} is forbidden; pass fit-only fold labels')
    missing = [key for key in REQUEST_KEYS if key not in request]
    extra = sorted(set(request) - set(REQUEST_KEYS))
    if missing or extra:
        raise ValueError(f'request keys mismatch: missing={missing}, extra={extra}')
    _integer(request['seed'], 'seed', 0)
    _string(request['source_sha256'], 'source_sha256')
    fraction = _number(request['memory_fraction'], 'memory_fraction', minimum=0.0)
    if not 0.0 < fraction <= MAX_MEMORY_FRACTION:
        raise ValueError(
            f'memory_fraction must be in (0, {MAX_MEMORY_FRACTION}], '
            f'got {fraction}')
    if request['text_mode'] not in TEXT_MODES:
        raise ValueError(
            f'text_mode must be one of {TEXT_MODES}, got {request["text_mode"]!r}')
    corpus_value = _string(request['corpus'], 'corpus')
    corpus_path = Path(corpus_value)
    if not corpus_path.is_absolute():
        raise ValueError(f'corpus must be an absolute path, got {corpus_value!r}')
    corpus_sha256 = _string(request['corpus_sha256'], 'corpus_sha256')
    if HEX64.fullmatch(corpus_sha256) is None:
        raise ValueError('corpus_sha256 must be a lowercase hex SHA256 digest')
    metadata = validate_metadata(request['metadata'])
    hyper = validate_hyper(request['hyper'])
    groups = validate_groups(request['groups'], metadata)
    folds = request['folds']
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
    module = _corpus_module()
    try:
        corpus = module.load_corpus(corpus_path, metadata)
    except module.CorpusError as error:
        raise ValueError(f'corpus: {error}') from error
    if corpus['file_sha256'] != corpus_sha256:
        raise ValueError(
            'stale corpus binding: request corpus_sha256 '
            f'{corpus_sha256!r} does not match corpus file '
            f'{corpus["file_sha256"]!r}')
    return {'corpus': corpus, 'hyper': hyper, 'metadata': metadata,
            'groups': groups, 'folds': folds}


# --- pure text / relative-grade helpers ------------------------------------

def pair_texts(corpus, text_mode):
    """Return the exact pair text per ID for one validated text mode."""
    papers = corpus['papers']
    if text_mode == 'title':
        return {paper['id']: paper['title'] for paper in papers}
    if text_mode == 'title-abstract':
        texts = corpus['texts']
        if len(texts) != len(papers):
            raise ValueError('corpus texts do not align with corpus papers')
        return {paper['id']: text for paper, text in zip(papers, texts)}
    raise ValueError(f'text_mode must be one of {TEXT_MODES}, got {text_mode!r}')


def absolute_column_indices(anchor):
    """Map absolute grades 1..5 to their valid relative-logit columns."""
    anchor = _integer(anchor, 'anchor', min(GRADES), max(GRADES))
    return tuple(grade - anchor + 4 for grade in GRADES)


def rating_context(mode, reference_label):
    """Return (rating-embedding index, decoding anchor) for one reference.

    ``fixed-origin`` deliberately ignores the actual support rating: embedding
    row 0 and anchor 3 are constants, so a changed rating cannot alter the
    fixed-origin forward pass or its numeric decoding.
    """
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}, got {mode!r}')
    if mode == 'fixed-origin':
        return FIXED_ORIGIN_EMBEDDING, FIXED_ORIGIN_ANCHOR
    label = _integer(reference_label, 'reference rating', min(GRADES), max(GRADES))
    return label, label


def gather_absolute_logits(relative_logits, anchor):
    """Gather the five valid absolute-grade logits for one anchor."""
    array = np.asarray(relative_logits, dtype=np.float64)
    if array.ndim == 1:
        if array.shape[0] != NUM_RELATIVE_LOGITS:
            raise ValueError(
                f'relative logits must have {NUM_RELATIVE_LOGITS} columns')
        axis = 0
    elif array.ndim == 2:
        if array.shape[1] != NUM_RELATIVE_LOGITS:
            raise ValueError(
                f'relative logits must have {NUM_RELATIVE_LOGITS} columns')
        axis = 1
    else:
        raise ValueError('relative logits must be one- or two-dimensional')
    if not np.isfinite(array).all():
        raise ValueError('relative logits contain a non-finite value')
    return np.take(array, absolute_column_indices(anchor), axis=axis)


def _softmax(values):
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    probabilities = exponentials / np.sum(exponentials, axis=-1, keepdims=True)
    if not np.isfinite(probabilities).all():
        raise ValueError('softmax produced a non-finite probability')
    return probabilities


def absolute_probabilities(relative_logits, anchor):
    """Five-class absolute-grade probabilities; invalid delta bins are absent."""
    return _softmax(gather_absolute_logits(relative_logits, anchor))


def aggregate_reference_probabilities(probabilities):
    """Equal-paper average of one five-class probability vector per reference."""
    matrix = np.asarray(probabilities, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] != len(GRADES):
        raise ValueError(
            'reference probabilities must be a non-empty [N, 5] array, '
            f'got {matrix.shape}')
    if not np.isfinite(matrix).all():
        raise ValueError('reference probabilities contain a non-finite value')
    if (matrix < 0.0).any() or (matrix > 1.0).any():
        raise ValueError('reference probabilities must lie in [0, 1]')
    return matrix.mean(axis=0)


def empty_prediction():
    """The exact empty-pool block used for a full-refit fold's inner set."""
    return {'ids': [], 'gain': [], 'prob': []}


def paper_predictions(ids, reference_probabilities):
    """Average per-reference vectors per paper, preserving request ID order."""
    ids = list(ids)
    blocks = list(reference_probabilities)
    if len(ids) != len(blocks):
        raise ValueError(
            f'{len(ids)} query IDs do not align with {len(blocks)} reference sets')
    if not ids:
        return empty_prediction()
    gains, positives = [], []
    for pid, block in zip(ids, blocks):
        _string(pid, 'query ID')
        vector = aggregate_reference_probabilities(block)
        total = float(vector.sum())
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError(f'query {pid!r} has an invalid probability mass')
        vector = vector / total
        gain = float(np.dot(vector, GRADE_GAIN))
        probability = float(1.0 - vector[0])
        if not (np.isfinite(gain) and np.isfinite(probability)):
            raise ValueError(f'query {pid!r} produced a non-finite prediction')
        gains.append(float(min(1.0, max(0.0, gain))))
        positives.append(float(min(1.0, max(0.0, probability))))
    return {'ids': ids, 'gain': gains, 'prob': positives}


def sample_training_references(candidates, count, rng):
    """Uniform without-replacement draw independent of any rating value."""
    if not isinstance(candidates, (list, tuple)):
        raise ValueError('candidate references must be an ordered sequence')
    count = _integer(count, 'train_references', 1)
    if len(candidates) < count:
        raise ValueError(
            f'{len(candidates)} candidates cannot supply {count} references')
    if len(set(candidates)) != len(candidates):
        raise ValueError('candidate references contain duplicates')
    return rng.sample(list(candidates), count)


# --- lazy GPU runtime ------------------------------------------------------

def load_gpu_libraries():
    import torch
    from transformers import AutoModel, AutoTokenizer
    return torch, AutoModel, AutoTokenizer


def configure_runtime(torch, threads):
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Already fixed for this process; the intra-op cap above still applies.
        pass
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def load_tokenizer(AutoTokenizer):
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True,
        trust_remote_code=False)
    tokenizer.padding_side = 'right'
    return tokenizer


def load_encoder(AutoModel, torch):
    """Load a fresh pinned original-pretrained encoder for one fold."""
    encoder = AutoModel.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True,
        trust_remote_code=False, dtype=torch.float32,
        attn_implementation='eager', add_pooling_layer=False)
    encoder.config.use_cache = False
    return encoder


def build_model(torch, encoder, hyper):
    from torch import nn

    class PairCrossEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.rating_embedding = nn.Embedding(RATING_ROWS, hyper['rating_dim'])
            self.head = nn.Sequential(
                nn.Linear(encoder.config.hidden_size + hyper['rating_dim'],
                          hyper['hidden']),
                nn.GELU(),
                nn.Dropout(hyper['dropout']),
                nn.Linear(hyper['hidden'], NUM_RELATIVE_LOGITS),
            )

        def forward(self, input_ids, attention_mask, token_type_ids,
                    rating_indices):
            kwargs = {'input_ids': input_ids,
                      'attention_mask': attention_mask}
            if token_type_ids is not None:
                kwargs['token_type_ids'] = token_type_ids
            state = self.encoder(**kwargs).last_hidden_state[:, 0]
            ratings = self.rating_embedding(rating_indices)
            return self.head(torch.cat((state, ratings), dim=1))

    return PairCrossEncoder()


def configure_trainable(model, trainable_layers):
    encoder = model.encoder
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    blocks = encoder.encoder.layer
    if int(encoder.config.num_hidden_layers) != len(blocks):
        raise RuntimeError('encoder layer count disagrees with its config')
    if trainable_layers > len(blocks):
        raise ValueError(
            f'trainable_layers {trainable_layers} exceeds {len(blocks)} layers')
    for block in blocks[-trainable_layers:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    for name, parameter in model.named_parameters():
        if not name.startswith('encoder.'):
            parameter.requires_grad = True
    return parameter_summary(model)


def parameter_summary(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters()
                    if parameter.requires_grad)
    return {'total': int(total), 'trainable': int(trainable),
            'frozen': int(total - trainable)}


def make_optimizer(torch, model, hyper):
    encoder_parameters = [parameter for name, parameter in model.named_parameters()
                          if name.startswith('encoder.') and parameter.requires_grad]
    head_parameters = [parameter for name, parameter in model.named_parameters()
                       if parameter.requires_grad and not name.startswith('encoder.')]
    if not encoder_parameters or not head_parameters:
        raise RuntimeError('optimizer needs both encoder and head parameters')
    return torch.optim.AdamW(
        [{'params': encoder_parameters, 'lr': hyper['encoder_lr']},
         {'params': head_parameters, 'lr': hyper['head_lr']}],
        weight_decay=hyper['weight_decay'])


def _encoded_inputs(tokenizer, queries, references, max_length, device):
    batch = tokenizer(queries, references, padding=True,
                      truncation='longest_first', max_length=max_length,
                      return_tensors='pt')
    return {key: value.to(device) for key, value in batch.items()
            if key in ('input_ids', 'attention_mask', 'token_type_ids')}


def _relative_logits(torch, model, inputs, rating_indices):
    logits = model(input_ids=inputs['input_ids'],
                   attention_mask=inputs['attention_mask'],
                   token_type_ids=inputs.get('token_type_ids'),
                   rating_indices=rating_indices)
    if not bool(torch.isfinite(logits).all()):
        raise RuntimeError('model produced non-finite relative logits')
    return logits


def _absolute_columns(torch, anchors, device):
    columns = [absolute_column_indices(anchor) for anchor in anchors]
    return torch.tensor(columns, dtype=torch.long, device=device)


# --- fold training / evaluation -------------------------------------------

def evaluate_pool(torch, model, tokenizer, texts, query_ids, supports, labels,
                  mode, hyper, device):
    """Equal-paper average of per-reference absolute-grade probabilities."""
    if not query_ids:
        return empty_prediction()
    model.eval()
    batch_size = hyper['batch_size']
    limit = hyper['eval_references']
    max_length = hyper['max_length']
    per_query = []
    with torch.inference_mode():
        for start in range(0, len(query_ids), batch_size):
            block = list(query_ids[start:start + batch_size])
            query_texts, reference_texts, embedding_indices, anchors = [], [], [], []
            counts = []
            for pid in block:
                references = list(supports[pid])[:limit]
                if not references:
                    raise ValueError(f'query {pid!r} has no evaluation references')
                counts.append(len(references))
                for reference in references:
                    query_texts.append(texts[pid])
                    reference_texts.append(texts[reference])
                    index, anchor = rating_context(mode, labels[reference])
                    embedding_indices.append(index)
                    anchors.append(anchor)
            blocks = []
            for pair_start in range(0, len(reference_texts), PAIR_CHUNK):
                pair_stop = min(pair_start + PAIR_CHUNK, len(reference_texts))
                inputs = _encoded_inputs(
                    tokenizer, query_texts[pair_start:pair_stop],
                    reference_texts[pair_start:pair_stop], max_length, device)
                rating_indices = torch.tensor(
                    embedding_indices[pair_start:pair_stop], dtype=torch.long,
                    device=device)
                logits = _relative_logits(torch, model, inputs, rating_indices)
                absolute = torch.gather(
                    logits, 1,
                    _absolute_columns(torch, anchors[pair_start:pair_stop], device))
                probabilities = torch.softmax(absolute, dim=-1)
                if not bool(torch.isfinite(probabilities).all()):
                    raise RuntimeError('model produced non-finite probabilities')
                blocks.append(
                    probabilities.to(dtype=torch.float64).cpu().numpy())
                del inputs, rating_indices, logits, absolute, probabilities
            matrix = np.concatenate(blocks, axis=0)
            offset = 0
            for count in counts:
                per_query.append(matrix[offset:offset + count])
                offset += count
            del blocks, matrix
    return paper_predictions(list(query_ids), per_query)


def train_fold(torch, AutoModel, tokenizer, corpus, request, fold, hyper, device):
    """Train one fresh model on one fold and return per-epoch predictions."""
    labels = fold['labels']
    fit_ids = list(fold['fit'])
    inner_ids = list(fold['inner_evaluate'])
    evaluate_ids = list(fold['evaluate'])
    texts = pair_texts(corpus, request['text_mode'])
    candidates = {pid: list(fold['neighbors'][pid]) for pid in fit_ids}
    inner_supports = {pid: list(fold['neighbors'][pid]) for pid in inner_ids}
    outer_supports = {pid: list(fold['neighbors'][pid]) for pid in evaluate_ids}
    epochs = hyper['epochs'] if fold.get('epochs') is None else int(fold['epochs'])
    fold_seed = int(request['seed']) + int(fold['seed'])
    torch.manual_seed(fold_seed)
    torch.cuda.manual_seed_all(fold_seed)
    batch_size = hyper['batch_size']
    train_references = hyper['train_references']
    max_length = hyper['max_length']
    mode = hyper['mode']

    encoder = load_encoder(AutoModel, torch)
    position_limit = int(getattr(
        encoder.config, 'max_position_embeddings', ENCODER_POSITION_LIMIT))
    if max_length > position_limit:
        raise ValueError(
            f'max_length {max_length} exceeds model position limit {position_limit}')
    model = build_model(torch, encoder, hyper)
    summary = configure_trainable(model, hyper['trainable_layers'])
    model.to(device)
    del encoder
    optimizer = make_optimizer(torch, model, hyper)
    order_generator = random.Random(fold_seed)
    sample_generator = random.Random(fold_seed + SAMPLING_SEED_OFFSET)
    report = []
    started = time.time()
    try:
        for epoch in range(1, epochs + 1):
            epoch_started = time.time()
            model.train()
            order = list(range(len(fit_ids)))
            order_generator.shuffle(order)
            total_loss = 0.0
            total_pairs = 0
            for start in range(0, len(order), batch_size):
                batch_ids = [fit_ids[row] for row in order[start:start + batch_size]]
                query_texts, reference_texts = [], []
                embedding_indices, anchors, targets = [], [], []
                for pid in batch_ids:
                    chosen = sample_training_references(
                        candidates[pid], train_references, sample_generator)
                    for reference in chosen:
                        query_texts.append(texts[pid])
                        reference_texts.append(texts[reference])
                        index, anchor = rating_context(mode, labels[reference])
                        embedding_indices.append(index)
                        anchors.append(anchor)
                        targets.append(labels[pid] - 1)
                pairs = len(targets)
                if pairs == 0:
                    raise RuntimeError(f'fold {fold["seed"]} epoch {epoch} has no pairs')
                optimizer.zero_grad(set_to_none=True)
                for pair_start in range(0, pairs, PAIR_CHUNK):
                    pair_stop = min(pair_start + PAIR_CHUNK, pairs)
                    inputs = _encoded_inputs(
                        tokenizer, query_texts[pair_start:pair_stop],
                        reference_texts[pair_start:pair_stop], max_length, device)
                    rating_indices = torch.tensor(
                        embedding_indices[pair_start:pair_stop], dtype=torch.long,
                        device=device)
                    logits = _relative_logits(torch, model, inputs, rating_indices)
                    absolute = torch.gather(
                        logits, 1,
                        _absolute_columns(torch, anchors[pair_start:pair_stop], device))
                    target = torch.tensor(
                        targets[pair_start:pair_stop], dtype=torch.long,
                        device=device)
                    loss = torch.nn.functional.cross_entropy(
                        absolute, target,
                        label_smoothing=hyper['label_smoothing'])
                    if not bool(torch.isfinite(loss).all()):
                        raise RuntimeError(
                            f'fold {fold["seed"]} epoch {epoch} produced a '
                            'non-finite loss')
                    chunk = pair_stop - pair_start
                    (loss * (chunk / pairs)).backward()
                    total_loss += float(loss.detach()) * chunk
                    total_pairs += chunk
                    del (inputs, rating_indices, logits, absolute, target, loss)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
                optimizer.step()
            inner = evaluate_pool(
                torch, model, tokenizer, texts, inner_ids, inner_supports, labels,
                mode, hyper, device)
            outer = evaluate_pool(
                torch, model, tokenizer, texts, evaluate_ids, outer_supports,
                labels, mode, hyper, device)
            row = {'epoch': epoch,
                   'loss': round(total_loss / max(1, total_pairs), 6),
                   'inner': inner, 'outer': outer,
                   'seconds': round(time.time() - epoch_started, 2)}
            report.append(row)
            print(json.dumps({
                'fold': fold['seed'], 'epoch': epoch, 'loss': row['loss'],
                'inner_rows': len(inner_ids), 'outer_rows': len(evaluate_ids),
                'seconds': row['seconds']}), flush=True)
        return report, summary, round(time.time() - started, 2)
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
        'name': 'relative-pair-crossencoder',
        'model': MODEL,
        'revision': REVISION,
        'license': LICENSE,
        'text': 'joint query/reference Transformer pair',
        'pair_format': '[CLS] query [SEP] reference [SEP]',
        'attention': 'eager',
        'max_length': hyper['max_length'],
        'pooling': 'pair-cls',
        'rating_embedding': {'rows': RATING_ROWS, 'dim': hyper['rating_dim']},
        'head': {'hidden': hyper['hidden'], 'dropout': hyper['dropout'],
                 'relative_logits': NUM_RELATIVE_LOGITS,
                 'deltas': list(DELTAS)},
        'trainable_layers': hyper['trainable_layers'],
        'optimizer': 'AdamW',
        'encoder_lr': hyper['encoder_lr'],
        'head_lr': hyper['head_lr'],
        'weight_decay': hyper['weight_decay'],
        'gradient_clip': GRADIENT_CLIP,
        'batch_size': hyper['batch_size'],
        'train_references': hyper['train_references'],
        'eval_references': hyper['eval_references'],
        'loss': 'cross-entropy over five absolute-grade logits',
        'label_smoothing': hyper['label_smoothing'],
        'mode': hyper['mode'],
        'aggregation': 'equal paper-level probability average',
    }


def corpus_identity(corpus):
    return _corpus_module().corpus_identity(corpus)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--fold-dir', required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args(argv)
    threads = max(1, min(int(args.threads), MAX_THREADS))

    request = json.loads(Path(args.request).read_text(encoding='utf-8'))
    validated = validate_request(request)
    corpus = validated['corpus']
    hyper = validated['hyper']

    torch, AutoModel, AutoTokenizer = load_gpu_libraries()
    configure_runtime(torch, threads)
    if not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA is required for pair_crossencoder_worker; CPU fallback is disabled')
    device = torch.device('cuda')
    fraction = float(request['memory_fraction'])
    torch.cuda.set_per_process_memory_fraction(fraction)
    tokenizer = load_tokenizer(AutoTokenizer)
    gpu_name = torch.cuda.get_device_name(device)

    identity = corpus_identity(corpus)
    summary = architecture_summary(hyper)
    print(json.dumps({
        'start': True, 'device': str(device), 'gpu': gpu_name,
        'model': MODEL, 'revision': REVISION, 'license': LICENSE,
        'text_mode': request['text_mode'], 'mode': hyper['mode'],
        'folds': len(request['folds']), 'threads': threads,
        'memory_fraction': fraction, 'source': request['source_sha256'],
        'corpus_sha256': request['corpus_sha256'],
        'corpus_file_sha256': identity['corpus_file_sha256'],
        'corpus_coverage': {
            'covered': corpus['abstract_covered'],
            'missing': corpus['abstract_missing'],
            'provenance_missing': corpus['abstract_provenance_missing']},
        'hyper': hyper}), flush=True)

    fold_dir = Path(args.fold_dir)
    fold_dir.mkdir(parents=True, exist_ok=True)
    Path(args.result).parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    folds = []
    peak_allocated = 0
    peak_reserved = 0
    for fold in request['folds']:
        fold_started = time.time()
        torch.cuda.reset_peak_memory_stats()
        rows, parameters, train_seconds = train_fold(
            torch, AutoModel, tokenizer, corpus, request, fold, hyper, device)
        allocated = int(torch.cuda.max_memory_allocated())
        reserved = int(torch.cuda.max_memory_reserved())
        peak_allocated = max(peak_allocated, allocated)
        peak_reserved = max(peak_reserved, reserved)
        entry = {
            'seed': fold['seed'],
            'digest': fold['digest'],
            'source': request['source_sha256'],
            'epochs': rows,
            'wall_seconds': round(time.time() - fold_started, 2),
            'training_seconds': train_seconds,
            'architecture': summary,
            'model': MODEL,
            'revision': REVISION,
            'license': LICENSE,
            'text_mode': request['text_mode'],
            'mode': hyper['mode'],
            'hyper': hyper,
            'corpus': identity,
            'coverage': {
                'covered': corpus['abstract_covered'],
                'missing': corpus['abstract_missing'],
                'provenance_missing': corpus['abstract_provenance_missing']},
            'parameters': parameters,
            'device': str(device),
            'gpu': gpu_name,
            'memory_fraction': fraction,
            'threads': threads,
            'gpu_peak': {'allocated_bytes': allocated,
                         'reserved_bytes': reserved},
        }
        write_json_atomic(fold_dir / f"fold-{fold['seed']}.json", entry)
        folds.append({
            'seed': fold['seed'], 'digest': fold['digest'],
            'source': request['source_sha256'],
            'epochs': len(rows), 'wall_seconds': entry['wall_seconds'],
            'gpu_peak': entry['gpu_peak']})
        print(json.dumps({
            'fold': fold['seed'], 'epochs': len(rows),
            'wall': entry['wall_seconds'], 'device': str(device),
            'gpu_peak_allocated_bytes': allocated,
            'gpu_peak_reserved_bytes': reserved}), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    payload = {
        'architecture': summary,
        'model': MODEL,
        'revision': REVISION,
        'license': LICENSE,
        'text_mode': request['text_mode'],
        'mode': hyper['mode'],
        'hyper': hyper,
        'corpus': identity,
        'coverage': {
            'covered': corpus['abstract_covered'],
            'missing': corpus['abstract_missing'],
            'provenance_missing': corpus['abstract_provenance_missing']},
        'source': request['source_sha256'],
        'seed': request['seed'],
        'device': str(device),
        'gpu': gpu_name,
        'memory_fraction': fraction,
        'threads': threads,
        'wall_seconds': round(time.time() - started, 2),
        'gpu_peak': {'allocated_bytes': peak_allocated,
                     'reserved_bytes': peak_reserved},
        'folds': folds,
    }
    write_json_atomic(Path(args.result), payload)
    print(json.dumps({
        'folds': len(folds), 'wall': payload['wall_seconds'],
        'mode': hyper['mode'], 'device': str(device),
        'gpu_peak_allocated_bytes': peak_allocated,
        'gpu_peak_reserved_bytes': peak_reserved}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
