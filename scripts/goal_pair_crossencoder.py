"""Joint query/reference cross-encoder dispatcher (third architecture pilot).

This dispatcher is the only component in the pair-cross-encoder slice that
holds query labels.  It builds the fixed selection folds with the frozen
BGE-title retrieval index, sends the GPU worker ordered metadata-only rows and
each fold's exact fitting-label map, chooses one epoch from inner validation
only, writes that choice, and only then launches fresh full-outer refits.
Outer labels are read after the refits have returned.

The worker owns corpus re-validation, pair texts, training and prediction.  It
never sees this process's original train CSV.  No download, model probe, CPU
fallback, automatic upload or unbounded background job exists in this module;
the parent cgroup launch is the resource authority.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
from sklearn.metrics import roc_auc_score

import goal_retrieval
from goal_retrieval import cached_fold, prediction
from reading_priority import data, metric, splits
from reading_priority.goal import (binary_encoder, finetune, policy, protocol,
                                   retrieval_data, runner)

PYTHON = ROOT / 'runtimes' / 'gpu' / '.venv' / 'bin' / 'python'
WORKER = ROOT / 'runtimes' / 'gpu' / 'pair_crossencoder_worker.py'
CORPUS_TOOLS = ROOT / 'runtimes' / 'gpu' / 'encode_memory_tokens.py'
TITLE_VECTORS = ROOT / 'artifacts' / 'goal' / 'embeddings' / 'bge-titles.npz'
CACHE_ROOT = ROOT / 'artifacts' / 'goal3' / 'pair-crossencoder'

ARCHITECTURE = 'joint-query-reference-cross-encoder-relative-rating'
MODEL = 'BAAI/bge-base-en-v1.5'
REVISION = 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'
LICENSE = 'MIT'
LICENSE_SOURCE = ('existing pinned encoder provenance in '
                  'runtimes/gpu/encode_memory_tokens.py and binary_encoder.py')
TEXT_MODES = ('title', 'title-abstract')
MODES = ('rated', 'fixed-origin')
FIXED_MANIFEST = 'b72343caae17201b465c01c23cb08d40080a8dc7d364526ca533fc12a02b281a'
INNER_SIZE = 298
MAX_LENGTH_LIMIT = 512
TRAINING_CANDIDATES = 32

METADATA_KEYS = ('id', 'title', 'venue', 'year', 'authors', 'doi', 'dataset')
FOLD_KEYS = ('seed', 'fit', 'inner_evaluate', 'evaluate', 'labels', 'neighbors',
             'digest')
CORPUS_IDENTITY_KEYS = (
    'file_sha256', 'document_sha256', 'schema_version', 'kind', 'paper_count',
    'abstract_covered', 'abstract_missing', 'abstract_provenance_missing',
    'provenance_sha256', 'coverage_sha256', 'texts_sha256',
    'abstract_texts_sha256', 'abstract_sha256', 'abstract_provenance_sha256',
)

DEFAULT_HYPER = {
    'epochs': 6,
    'batch_size': 8,
    'encoder_lr': 2e-5,
    'head_lr': 1e-3,
    'weight_decay': .01,
    'hidden': 128,
    'rating_dim': 32,
    'trainable_layers': 2,
    'dropout': .2,
    'label_smoothing': .05,
    'max_length': 384,
    'train_references': 2,
    'eval_references': 8,
    'mode': 'rated',
}
HYPER_KEYS = tuple(DEFAULT_HYPER)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def display_path(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


@functools.lru_cache(maxsize=1)
def corpus_tools():
    """Import only the pure corpus-validation helpers.

    ``encode_memory_tokens`` keeps its torch/transformers imports inside
    ``load_gpu_libraries``; loading the module here stays CPU-only and never
    touches the network or a source dataset.
    """
    spec = importlib.util.spec_from_file_location('goal_pair_corpus_tools', CORPUS_TOOLS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot import corpus helpers from {CORPUS_TOOLS}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_metadata_rows(rows):
    """Reject anything but the ordered six-field metadata plus dataset.

    The worker request must never carry a label, rating or target column.  A
    row object that happens to have one only survives this gate if the caller
    projected it onto exactly these fields.
    """
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError('metadata rows must be a non-empty ordered sequence')
    seen = set()
    expected = set(METADATA_KEYS)
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f'metadata[{position}] must be an object')
        keys = set(row)
        if keys != expected:
            missing = sorted(expected - keys)
            extra = sorted(keys - expected)
            raise ValueError(f'metadata[{position}] has missing fields {missing} '
                             f'and non-metadata fields {extra}')
        paper_id = row['id']
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError(f'metadata[{position}].id is invalid: {paper_id!r}')
        if paper_id in seen:
            raise ValueError(f'metadata[{position}].id is duplicated: {paper_id!r}')
        seen.add(paper_id)
        for field in ('title', 'venue', 'authors', 'doi'):
            if not isinstance(row[field], str):
                raise ValueError(f'metadata[{position}].{field} must be a string')
        if not row['title'].strip():
            raise ValueError(f'metadata[{position}].title must not be blank')
        if type(row['year']) is not int:
            raise ValueError(f'metadata[{position}].year must be an integer')
        if row['dataset'] not in ('train', 'test'):
            raise ValueError(f'metadata[{position}].dataset must be train or test')
    return rows


def request_metadata(train_papers, test_papers):
    """Project current papers onto the ordered train-then-test metadata rows."""
    rows = []
    seen = set()
    for dataset, papers in (('train', train_papers), ('test', test_papers)):
        for paper in papers:
            if paper.id in seen:
                raise ValueError(f'duplicate paper id across datasets: {paper.id!r}')
            seen.add(paper.id)
            rows.append({'id': paper.id, 'title': paper.title, 'venue': paper.venue,
                         'year': int(paper.year), 'authors': paper.authors,
                         'doi': paper.doi, 'dataset': dataset})
    return validate_metadata_rows(rows)


def load_validated_corpus(path, metadata_rows):
    """Validate a frozen corpus against the current ordered metadata rows."""
    validate_metadata_rows(metadata_rows)
    tools = corpus_tools()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'missing metadata corpus: {display_path(path)}')
    try:
        return tools.load_corpus(path, list(metadata_rows))
    except tools.CorpusError as error:
        raise ValueError(f'invalid metadata corpus: {error}') from error


def load_title_vectors(path, ids):
    """Decode the frozen title vectors once and enforce row alignment."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f'missing frozen BGE title vectors: {display_path(path)}; '
            'no download and no CPU re-encode are permitted')
    with np.load(path, allow_pickle=False) as cached:
        if set(cached.files) != {'ids', 'vectors'}:
            raise ValueError(f'{display_path(path)}: unexpected cache schema {cached.files}')
        cached_ids = [str(paper_id) for paper_id in cached['ids']]
        vectors = np.asarray(cached['vectors'])
    if cached_ids != list(ids):
        raise ValueError(f'{display_path(path)}: stale row order versus current '
                         'training ids')
    if vectors.ndim != 2 or vectors.shape[0] != len(ids):
        raise ValueError(f'{display_path(path)}: vector shape {vectors.shape} does '
                         f'not match {len(ids)} rows')
    return vectors


def fitting_label_map(labels, fit_ids):
    """Return exactly the fitting labels; every other entry is ignored."""
    fit = list(fit_ids)
    if len(set(fit)) != len(fit):
        raise ValueError('fitting ids must be unique')
    result = {}
    for paper_id in fit:
        if paper_id not in labels:
            raise ValueError(f'missing fitting label for {paper_id!r}')
        value = labels[paper_id]
        if isinstance(value, bool) or not isinstance(value, int) or value not in range(1, 6):
            raise ValueError(f'fitting label for {paper_id!r} outside integer [1,5]: '
                             f'{value!r}')
        result[paper_id] = value
    return result


def build_fold(index, seed, fit, inner_evaluate, evaluate, labels, *, epochs=None,
               candidate_count=retrieval_data.DEFAULT_CANDIDATE_COUNT):
    """Build one label-safe fold; only fit labels enter the request.

    ``labels`` may be the full training map: the held-out entries are dropped
    by ``fitting_label_map`` before ``RetrievalIndex.make_fold`` sees them.
    """
    fit = tuple(fit)
    inner = tuple(inner_evaluate)
    outer = tuple(evaluate)
    if epochs is not None and (type(epochs) is not int or epochs < 1):
        raise ValueError(f'epoch override must be a positive integer, got {epochs!r}')
    groups = index.groups_by_id
    pools = {'fit': fit, 'inner_evaluate': inner, 'evaluate': outer}
    keys = {}
    for name, pool in pools.items():
        missing = [paper_id for paper_id in pool if paper_id not in groups]
        if missing:
            raise ValueError(f'{name} ids absent from the retrieval index: {missing[:5]}')
        keys[name] = {groups[paper_id] for paper_id in pool}
    for left, right in (('fit', 'inner_evaluate'), ('fit', 'evaluate'),
                        ('inner_evaluate', 'evaluate')):
        shared = keys[left] & keys[right]
        if shared:
            raise ValueError(f'{left}/{right} share normalized-title groups: '
                             f'{sorted(shared)[:3]}')
    fold = index.make_fold(seed, fit, inner, outer, fitting_label_map(labels, fit),
                           candidate_count=candidate_count)
    if set(fold['labels']) != set(fit):
        raise RuntimeError('retrieval fold labels do not cover exactly the fit ids')
    if epochs is not None:
        fold['epochs'] = epochs
        fold['digest'] = digest({'fold': fold['digest'], 'epochs': epochs})
    return fold


def build_request(*, seed, source_sha256, memory_fraction, corpus_path,
                  corpus_sha256, metadata, text_mode, groups, hyper, folds):
    """Assemble and validate the worker request at the label boundary."""
    if type(seed) is not int or seed < 0:
        raise ValueError(f'seed must be a nonnegative integer, got {seed!r}')
    if not isinstance(source_sha256, str) or not source_sha256:
        raise ValueError('source_sha256 must be a non-empty string')
    corpus_path = Path(corpus_path)
    if not corpus_path.is_absolute():
        raise ValueError('corpus path in the worker request must be absolute')
    if (not isinstance(corpus_sha256, str) or len(corpus_sha256) != 64
            or any(character not in '0123456789abcdef' for character in corpus_sha256)):
        raise ValueError('corpus_sha256 must be a lowercase hex SHA256')
    if (isinstance(memory_fraction, bool) or not isinstance(memory_fraction, (int, float))
            or not np.isfinite(float(memory_fraction))
            or not 0 < float(memory_fraction) <= .6):
        raise ValueError('memory_fraction must be within (0, .6]')
    if text_mode not in TEXT_MODES:
        raise ValueError(f'text_mode must be one of {TEXT_MODES}, got {text_mode!r}')
    if not isinstance(hyper, dict) or set(hyper) != set(HYPER_KEYS):
        raise ValueError(f'hyper must contain exactly {HYPER_KEYS}')
    if hyper['mode'] not in MODES:
        raise ValueError(f"hyper.mode must be one of {MODES}, got {hyper['mode']!r}")
    for key in ('epochs', 'batch_size', 'hidden', 'rating_dim', 'train_references',
                'eval_references'):
        if type(hyper[key]) is not int or hyper[key] < 1:
            raise ValueError(f'hyper.{key} must be a positive integer')
    if type(hyper['trainable_layers']) is not int or not 1 <= hyper['trainable_layers'] <= 12:
        raise ValueError('hyper.trainable_layers must be within [1, 12]')
    if type(hyper['max_length']) is not int or not 1 <= hyper['max_length'] <= MAX_LENGTH_LIMIT:
        raise ValueError(f'hyper.max_length must be within [1, {MAX_LENGTH_LIMIT}]')
    for key in ('encoder_lr', 'head_lr'):
        if (isinstance(hyper[key], bool) or not isinstance(hyper[key], (int, float))
                or not np.isfinite(float(hyper[key])) or float(hyper[key]) <= 0):
            raise ValueError(f'hyper.{key} must be a positive finite number')
    if (isinstance(hyper['weight_decay'], bool)
            or not isinstance(hyper['weight_decay'], (int, float))
            or not np.isfinite(float(hyper['weight_decay']))
            or float(hyper['weight_decay']) < 0):
        raise ValueError('hyper.weight_decay must be nonnegative and finite')
    for key in ('dropout', 'label_smoothing'):
        if (isinstance(hyper[key], bool) or not isinstance(hyper[key], (int, float))
                or not np.isfinite(float(hyper[key]))
                or not 0 <= float(hyper[key]) < 1):
            raise ValueError(f'hyper.{key} must be within [0, 1)')

    validate_metadata_rows(metadata)
    metadata_ids = {row['id'] for row in metadata}
    if not isinstance(groups, dict) or not groups:
        raise ValueError('groups must be a non-empty id -> normalized title object')
    for paper_id, title in groups.items():
        if not isinstance(paper_id, str) or not paper_id:
            raise ValueError(f'invalid groups id {paper_id!r}')
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f'groups[{paper_id!r}] must be a normalized title')
    if not isinstance(folds, (list, tuple)) or not folds:
        raise ValueError('folds must be a non-empty ordered sequence')

    cleaned = []
    for position, fold in enumerate(folds):
        where = f'folds[{position}]'
        if not isinstance(fold, dict):
            raise ValueError(f'{where} must be an object')
        missing = sorted(set(FOLD_KEYS) - set(fold))
        extra = sorted(set(fold) - set(FOLD_KEYS) - {'epochs'})
        if missing or extra:
            raise ValueError(f'{where} has missing {missing} and unsupported {extra}')
        if type(fold['seed']) is not int or fold['seed'] < 0:
            raise ValueError(f'{where}.seed must be a nonnegative integer')
        if not isinstance(fold['digest'], str) or not fold['digest']:
            raise ValueError(f'{where}.digest must be a non-empty string')
        fit = list(fold['fit'])
        inner = list(fold['inner_evaluate'])
        outer = list(fold['evaluate'])
        if not fit or not outer:
            raise ValueError(f'{where} needs a non-empty fit and evaluate pool')
        for name, pool in (('fit', fit), ('inner_evaluate', inner), ('evaluate', outer)):
            if len(set(pool)) != len(pool):
                raise ValueError(f'{where}.{name} contains duplicate ids')
        if set(fit) & set(inner) or set(fit) & set(outer) or set(inner) & set(outer):
            raise ValueError(f'{where} pools overlap')
        if set(fold['labels']) != set(fit):
            raise ValueError(f'{where}.labels must cover exactly the fit ids')
        for paper_id, value in fold['labels'].items():
            if (isinstance(value, bool) or not isinstance(value, int)
                    or value not in range(1, 6)):
                raise ValueError(f'{where}.labels[{paper_id!r}] outside integer [1,5]')
        queries = set(fit) | set(inner) | set(outer)
        if set(fold['neighbors']) != queries:
            raise ValueError(f'{where}.neighbors must cover exactly every query id')
        fit_set = set(fit)
        for query, references in fold['neighbors'].items():
            if not isinstance(references, list):
                raise ValueError(f'{where}.neighbors[{query!r}] must be a list')
            if len(set(references)) != len(references):
                raise ValueError(f'{where}.neighbors[{query!r}] has duplicate references')
            held_out = [paper_id for paper_id in references if paper_id not in fit_set]
            if held_out:
                raise ValueError(f'{where}.neighbors[{query!r}] contains non-fit '
                                 f'references {held_out[:5]}')
        unknown = sorted(queries - metadata_ids)
        if unknown:
            raise ValueError(f'{where} ids absent from request metadata: {unknown[:5]}')
        if 'epochs' in fold:
            value = fold['epochs']
            if type(value) is not int or not 1 <= value <= hyper['epochs']:
                raise ValueError(f'{where}.epochs must be within [1, hyper.epochs]')
        cleaned.append(fold)

    return {
        'seed': seed,
        'source_sha256': source_sha256,
        'memory_fraction': float(memory_fraction),
        'corpus': str(corpus_path),
        'corpus_sha256': corpus_sha256,
        'metadata': list(metadata),
        'text_mode': text_mode,
        'groups': dict(groups),
        'hyper': dict(hyper),
        'folds': cleaned,
    }


def cache_identity(*, corpus, text_mode, vectors, index, hyper, mode, chosen,
                   manifest, training_seed, source, seeds, candidate_count):
    """Content identity for one freeze; the selected seed set is excluded.

    ``seeds`` is accepted only so callers state the shard request: sequential
    single-seed shards over the same frozen recipe must share a cache.  Each
    fold digest separately binds its split seed, neighbors, labels and epoch
    count.  Including the seed set here would fragment that shared cache.
    """
    del seeds
    return {
        'architecture': ARCHITECTURE,
        'model': MODEL,
        'revision': REVISION,
        'license': LICENSE,
        'text_mode': text_mode,
        'mode': mode,
        'hyper': dict(hyper),
        'policy': vars(chosen),
        'training_seed': training_seed,
        'manifest': manifest,
        'inner_size': INNER_SIZE,
        'retrieval_candidates': candidate_count,
        'source': source,
        'corpus': {key: corpus[key] for key in CORPUS_IDENTITY_KEYS},
        'vectors': dict(vectors),
        'retrieval_index': index.fingerprint,
        'retrieval_fingerprints': dict(index.fingerprints),
    }


def cache_path(identity):
    return CACHE_ROOT / digest(identity)[:20]


def run_stage(directory, folds, *, seed, source, memory_fraction, corpus_path,
              corpus_sha256, metadata, text_mode, groups, hyper):
    """Execute missing folds, then validate every fold cache before reuse."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    missing = [fold for fold in folds if cached_fold(
        directory, fold, source, fold.get('epochs', hyper['epochs'])) is None]
    if missing:
        request = build_request(seed=seed, source_sha256=source,
                                memory_fraction=memory_fraction,
                                corpus_path=corpus_path,
                                corpus_sha256=corpus_sha256,
                                metadata=metadata, text_mode=text_mode,
                                groups=groups, hyper=hyper, folds=missing)
        tag = digest([(fold['seed'], fold['digest'], fold.get('epochs'))
                      for fold in missing])[:16]
        request_path = directory / f'request-{tag}.json'
        result_path = directory / f'result-{tag}.json'
        binary_encoder._write_json_atomic(request_path, request)
        subprocess.run([str(PYTHON), '-u', str(WORKER), '--request', str(request_path),
                        '--result', str(result_path), '--fold-dir', str(directory),
                        '--threads', '2'], check=True)
    output = {}
    for fold in folds:
        value = cached_fold(directory, fold, source,
                            fold.get('epochs', hyper['epochs']))
        if value is None:
            raise RuntimeError(f'worker did not produce a valid fold for seed '
                               f'{fold["seed"]}')
        output[fold['seed']] = value
    return output


def choose_inner_epochs(epochs_by_seed, labels, chosen):
    """Earliest best inner epoch per fold; outer blocks are never inspected."""
    picks = {}
    inner_predictions = {}
    for seed, rows in epochs_by_seed.items():
        if not rows:
            raise ValueError(f'fold {seed} returned no epoch rows')
        best = None
        inner_predictions[str(seed)] = {}
        for row in rows:
            block = row['inner']
            values = prediction(block)
            _, measured = runner.score_rows('inner', values['gain'], values['prob'],
                                            block['ids'], labels, chosen)
            inner_predictions[str(seed)][str(row['epoch'])] = {
                'ids': block['ids'], **values}
            key = (measured['score'], -row['epoch'])
            if best is None or key > best[0]:
                best = (key, row['epoch'])
        picks[seed] = {'epoch': best[1], 'inner_score': best[0][0]}
    return picks, inner_predictions


def parse_seeds(value):
    """Accept ``full`` or a comma list restricted to the fixed selection seeds."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError('seeds must be "full" or a comma-separated list')
    if value.strip() == 'full':
        seeds = set(protocol.SEEDS)
    else:
        parts = [part.strip() for part in value.split(',')]
        if any(not part for part in parts):
            raise ValueError(f'invalid seed list {value!r}')
        seeds = {int(part) for part in parts}
    if not seeds or not seeds <= set(protocol.SEEDS):
        raise ValueError('only the fixed selection seeds 42..61 may be requested')
    return tuple(sorted(seeds))


def source_provenance():
    """Hash every reused project helper plus both runtime locks."""
    paths = [Path(__file__).resolve(), WORKER, CORPUS_TOOLS,
             ROOT / 'runtimes' / 'gpu' / 'uv.lock', ROOT / 'uv.lock',
             Path(goal_retrieval.__file__), Path(retrieval_data.__file__),
             Path(finetune.__file__), Path(protocol.__file__), Path(policy.__file__),
             Path(runner.__file__), Path(binary_encoder.__file__), Path(data.__file__),
             Path(metric.__file__), Path(splits.__file__)]
    return {display_path(path): binary_encoder._file_sha256(path) for path in paths}


def vector_provenance(path, vectors):
    return {'path': display_path(path),
            'sha256': binary_encoder._file_sha256(path),
            'rows': int(vectors.shape[0]),
            'dimension': int(vectors.shape[1]),
            'dtype': str(vectors.dtype)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True,
                        help='frozen reading-priority-metadata-corpus JSON')
    parser.add_argument('--text-mode', choices=TEXT_MODES, default='title')
    parser.add_argument('--mode', choices=MODES, default='rated')
    parser.add_argument('--seeds', default='42,43',
                        help='comma-separated pilot seeds; "full" selects all 20 fixed splits')
    parser.add_argument('--epochs', type=int, default=DEFAULT_HYPER['epochs'])
    parser.add_argument('--batch-size', type=int, default=DEFAULT_HYPER['batch_size'])
    parser.add_argument('--encoder-lr', type=float, default=DEFAULT_HYPER['encoder_lr'])
    parser.add_argument('--head-lr', type=float, default=DEFAULT_HYPER['head_lr'])
    parser.add_argument('--weight-decay', type=float, default=DEFAULT_HYPER['weight_decay'])
    parser.add_argument('--hidden', type=int, default=DEFAULT_HYPER['hidden'])
    parser.add_argument('--rating-dim', type=int, default=DEFAULT_HYPER['rating_dim'])
    parser.add_argument('--trainable-layers', type=int,
                        default=DEFAULT_HYPER['trainable_layers'])
    parser.add_argument('--dropout', type=float, default=DEFAULT_HYPER['dropout'])
    parser.add_argument('--label-smoothing', type=float,
                        default=DEFAULT_HYPER['label_smoothing'])
    parser.add_argument('--max-length', type=int, default=DEFAULT_HYPER['max_length'])
    parser.add_argument('--train-references', type=int,
                        default=DEFAULT_HYPER['train_references'])
    parser.add_argument('--eval-references', type=int,
                        default=DEFAULT_HYPER['eval_references'])
    parser.add_argument('--candidates', type=int, default=TRAINING_CANDIDATES)
    parser.add_argument('--blend', type=float, default=.75)
    parser.add_argument('--fraction', type=float, default=.66)
    parser.add_argument('--seed', type=int, default=20261030)
    parser.add_argument('--memory-fraction', type=float, default=.6)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    if args.out.exists():
        parser.error(f'refusing to overwrite an existing receipt: {args.out}')
    if not 0 < args.memory_fraction <= .6:
        parser.error('GPU memory fraction must be within (0, .6]')
    if args.seed < 0:
        parser.error('model seed must be nonnegative')
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epoch budget and batch size must be positive')
    if min(args.hidden, args.rating_dim, args.train_references,
           args.eval_references) < 1:
        parser.error('positive model/reference dimensions required')
    if not 1 <= args.trainable_layers <= 12:
        parser.error('trainable encoder layers must be within [1, 12]')
    if not 1 <= args.max_length <= MAX_LENGTH_LIMIT:
        parser.error(f'max length must be within [1, {MAX_LENGTH_LIMIT}]')
    if not 0 <= args.dropout < 1 or not 0 <= args.label_smoothing < 1:
        parser.error('dropout and label smoothing must be within [0, 1)')
    if args.encoder_lr <= 0 or args.head_lr <= 0 or args.weight_decay < 0:
        parser.error('positive encoder/head learning rates and nonnegative decay required')
    if args.candidates < args.train_references:
        parser.error('retrieval candidates must cover the training reference count')
    if not 0 <= args.blend <= 1 or not 0 < args.fraction <= 1:
        parser.error('policy blend/fraction outside their valid ranges')
    try:
        seeds = parse_seeds(args.seeds)
    except ValueError as error:
        parser.error(str(error))

    dataset = protocol.load_training()
    built = protocol.ensure_splits(dataset)
    manifest = protocol.manifest_digest(built)
    if manifest != FIXED_MANIFEST:
        raise RuntimeError(f'selection manifest digest {manifest} is not the fixed '
                           f'protocol {FIXED_MANIFEST}')
    selected = [split for split in built if split.seed in set(seeds)]
    if [split.seed for split in selected] != list(seeds):
        raise RuntimeError('fixed selection splits do not match the requested seeds')

    test = data.load_papers(data.INPUTS['test_formatted.csv'])
    input_sha256 = {'train.csv': data.sha256(data.INPUTS['train.csv']),
                    'test_formatted.csv': data.sha256(
                        data.INPUTS['test_formatted.csv'])}
    metadata_rows = request_metadata(dataset.papers, test.papers)
    corpus = load_validated_corpus(args.corpus, metadata_rows)
    corpus_titles = {row['id']: row['title'] for row in corpus['papers']}
    train_ids = [paper.id for paper in dataset.papers]
    missing_titles = [paper_id for paper_id in train_ids if paper_id not in corpus_titles]
    if missing_titles:
        raise RuntimeError(f'corpus is missing training titles: {missing_titles[:5]}')

    vectors = load_title_vectors(TITLE_VECTORS, train_ids)
    index = retrieval_data.RetrievalIndex(
        train_ids, vectors, [corpus_titles[paper_id] for paper_id in train_ids])

    hyper = {key: getattr(args, key) for key in HYPER_KEYS}
    chosen = policy.Policy(blend=args.blend, fraction=args.fraction)
    source_files = source_provenance()
    source = digest(source_files)
    vectors_identity = vector_provenance(TITLE_VECTORS, vectors)
    identity = cache_identity(
        corpus=corpus, text_mode=args.text_mode, vectors=vectors_identity, index=index,
        hyper=hyper, mode=args.mode, chosen=chosen, manifest=manifest,
        training_seed=args.seed, source=source, seeds=seeds,
        candidate_count=args.candidates)
    cache = cache_path(identity)

    corpus_path = str(args.corpus.resolve())
    corpus_sha256 = corpus['file_sha256']
    inner_folds = []
    for split in selected:
        inner_fit, inner_evaluate = finetune.inner_split(dataset, split, INNER_SIZE)
        inner_folds.append(build_fold(
            index, split.seed, inner_fit, inner_evaluate, split.evaluate,
            dataset.labels, candidate_count=args.candidates))
    inner_results = run_stage(
        cache / 'inner', inner_folds, seed=args.seed, source=source,
        memory_fraction=args.memory_fraction, corpus_path=corpus_path,
        corpus_sha256=corpus_sha256, metadata=metadata_rows,
        text_mode=args.text_mode, groups=index.groups_by_id, hyper=hyper)

    picks, inner_predictions = choose_inner_epochs(
        {split.seed: inner_results[split.seed]['epochs'] for split in selected},
        dataset.labels, chosen)
    # Freeze every inner-only choice before any fresh full refit or outer score.
    # The cache identity deliberately excludes the seed set, so sequential
    # shards share this directory; merge instead of dropping earlier shard
    # choices.  Overlapping seeds are recomputed identically from the same
    # identity-bound fold cache.
    choices_path = cache / 'inner-choices.json'
    stored_choices = {}
    if choices_path.exists():
        stored_choices = json.loads(choices_path.read_text(encoding='utf-8'))
        if not isinstance(stored_choices, dict):
            raise RuntimeError(f'{display_path(choices_path)} is not a choice object')
    stored_choices.update({str(seed): pick for seed, pick in picks.items()})
    binary_encoder._write_json_atomic(choices_path, stored_choices)

    full_folds = []
    for split in selected:
        full_folds.append(build_fold(
            index, split.seed, split.fit, (), split.evaluate, dataset.labels,
            epochs=picks[split.seed]['epoch'], candidate_count=args.candidates))
    full_results = run_stage(
        cache / 'full', full_folds, seed=args.seed, source=source,
        memory_fraction=args.memory_fraction, corpus_path=corpus_path,
        corpus_sha256=corpus_sha256, metadata=metadata_rows,
        text_mode=args.text_mode, groups=index.groups_by_id, hyper=hyper)

    rows = []
    outer_predictions = {}
    for split in selected:
        values = prediction(full_results[split.seed]['epochs'][-1]['outer'])
        _, measured = runner.score_rows('outer', values['gain'], values['prob'],
                                        split.evaluate, dataset.labels, chosen)
        measured['auc'] = roc_auc_score(
            [dataset.labels[paper_id] > 1 for paper_id in split.evaluate],
            [values['prob'][paper_id] for paper_id in split.evaluate])
        rows.append({'seed': split.seed, **measured})
        outer_predictions[str(split.seed)] = values
        print(json.dumps(rows[-1]), flush=True)

    candidate = f'pair-crossencoder-{args.text_mode}-{args.mode}'
    result = runner._result(candidate, rows, chosen)
    tools = corpus_tools()
    output = {
        **result.summary(),
        'auc_mean': float(np.mean([row['auc'] for row in rows])),
        'architecture': ARCHITECTURE,
        'mode': args.mode,
        'text_mode': args.text_mode,
        'evaluation_scope': ('selection20' if seeds == tuple(sorted(protocol.SEEDS))
                             else 'pilot'),
        'protocol_digest': manifest,
        'identity': identity,
        'cache': display_path(cache),
        'source_sha256': source,
        'source_provenance': source_files,
        'input_sha256': input_sha256,
        'model': {'name': MODEL, 'revision': REVISION, 'license': LICENSE,
                  'license_source': LICENSE_SOURCE,
                  'max_length_limit': MAX_LENGTH_LIMIT,
                  'text_mode': args.text_mode, 'mode': args.mode},
        'corpus_identity': tools.corpus_identity(corpus),
        'corpus_provenance': corpus['provenance'],
        'corpus_coverage': corpus['coverage'],
        'request_metadata_sha256': tools.sha256_json(metadata_rows),
        'vector_provenance': vectors_identity,
        'picks': picks,
        'inner': inner_predictions,
        'splits': outer_predictions,
    }
    binary_encoder._write_json_atomic(args.out, output)
    print(json.dumps({key: output[key] for key in (
        'candidate', 'evaluation_scope', 'mean', 'sd', 'q_mean', 'r_mean',
        'auc_mean')}))
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
