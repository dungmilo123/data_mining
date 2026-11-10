"""Autoregressive learned slate-decoder pilot (choose/order/STOP).

This dispatcher is the only component in the slate slice that holds labels.
It builds the frozen title-feature folds, sends the GPU worker each fold's exact
fitting-label map and metadata-only ID maps, scores the worker's inner slates
with the canonical metric to choose the earliest best epoch, persists those
choices, launches fresh full-fit refits, and only then scores the outer slates.
No outer target enters a worker request and no query ID reaches the decoder with
a label.

The worker owns the pointer/GRU model, oracle-imitation and self-critical
training, stochastic/greedy rollouts and per-fold atomic caches.  This module
never imports torch and never encodes features; it loads labels only through
``protocol.load_training`` for fold construction and scoring, while the worker
receives just the fitting-label map of each fold.

Rules enforced here:
* inner epoch choice reads inner labels and the exact canonical metric only;
* full refits are fresh models honouring a per-fold epoch override;
* results are actual ordered slates/rank priorities plus canonical
  mean/Q/R/fraction, never fabricated gain/probability/AUC forecasts;
* the receipt refuses to overwrite an existing path and records source,
  index, hyper and stage identity so resumed shards aggregate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from reading_priority import data, metric, splits  # noqa: E402
from reading_priority.abstract_enrichment import matching  # noqa: E402
from reading_priority.goal import (binary_encoder, features, finetune,  # noqa: E402
                                   graph_data, protocol, runner, slate)

PYTHON = ROOT / 'runtimes/gpu/.venv/bin/python'
WORKER = ROOT / 'runtimes/gpu/slate_worker.py'
ARCHITECTURE = 'autoregressive-slate-decoder'
INNER_SIZE = 298
THREADS = 2
CACHE_ROOT = ROOT / 'artifacts' / 'goal3' / 'slate'
DEFAULT_HYPER = {
    'epochs': 20,
    'hidden': 64,
    'dropout': .1,
    'lr': .001,
    'weight_decay': .01,
    'episodes': 8,
    'warmup_epochs': 5,
    'rl_weight': .1,
    'mode': 'self-critical',
    'episode_sizes': (298, 596),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def display_path(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def source_paths():
    """Every reused implementation plus both runtime locks."""
    return (
        Path(__file__).resolve(),
        WORKER,
        Path(slate.__file__),
        Path(graph_data.__file__),
        ROOT / 'runtimes' / 'gpu' / 'graph_worker.py',
        Path(features.__file__),
        Path(runner.__file__),
        Path(protocol.__file__),
        Path(finetune.__file__),
        Path(data.__file__),
        Path(splits.__file__),
        Path(metric.__file__),
        Path(binary_encoder.__file__),
        Path(matching.__file__),
        ROOT / 'runtimes' / 'gpu' / 'uv.lock',
        ROOT / 'uv.lock',
    )


def source_provenance():
    provenance = {}
    for path in source_paths():
        if not Path(path).is_file():
            raise FileNotFoundError(f'slate source provenance is missing {path}')
        provenance[display_path(path)] = binary_encoder._file_sha256(path)
    return provenance


def parse_seeds(value):
    """Accept ``full`` or a comma list restricted to the fixed selection seeds."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError('seeds must be "full" or a comma-separated list')
    if value.strip() == 'full':
        return tuple(protocol.SEEDS)
    parts = [part.strip() for part in value.split(',')]
    if any(not part for part in parts):
        raise ValueError(f'invalid seed list {value!r}')
    try:
        seeds = {int(part) for part in parts}
    except ValueError as error:
        raise ValueError(f'invalid seed list {value!r}') from error
    if not seeds or not seeds <= set(protocol.SEEDS):
        raise ValueError('only the fixed selection seeds 42..61 may be requested')
    return tuple(sorted(seeds))


def parse_episode_sizes(value):
    parts = [part.strip() for part in str(value).split(',')]
    if any(not part for part in parts):
        raise ValueError(f'invalid episode size list {value!r}')
    try:
        sizes = tuple(int(part) for part in parts)
    except ValueError as error:
        raise ValueError(f'invalid episode size list {value!r}') from error
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('episode sizes must be positive integers')
    return sizes


def candidate_name(mode):
    return f'{ARCHITECTURE}-factorized-stop-{mode}'


def cache_identity(hyper, neighbors, source, index_fingerprint, manifest,
                   model_seed, inner_size=INNER_SIZE):
    """Seed-set-independent identity for a resumable/shared fold cache."""
    return digest({
        'architecture': ARCHITECTURE,
        'hyper': hyper,
        'neighbors': neighbors,
        'source': source,
        'index': index_fingerprint,
        'manifest': manifest,
        'model_seed': model_seed,
        'inner_size': inner_size,
        'selection': 'inner-earliest-best-exact-canonical',
        'refit': 'fresh-full-fit',
    })


def build_request(*, seed, source, memory_fraction, groups, venues, hyper, folds):
    """Exact worker request: metadata ID maps, fit-only fold labels, no truths."""
    return {
        'seed': seed,
        'source_sha256': source,
        'memory_fraction': memory_fraction,
        'groups': groups,
        'venues': venues,
        'hyper': hyper,
        'folds': list(folds),
    }


def fit_labels(dataset, fit):
    missing = sorted(set(fit) - set(dataset.labels))
    if missing:
        raise ValueError(f'fitting pool lacks labels: {missing[:3]}')
    return {pid: dataset.labels[pid] for pid in fit}


def build_inner_folds(index, dataset, selected, arrays, neighbors):
    folds = []
    for split in selected:
        fit, held = finetune.inner_split(dataset, split, INNER_SIZE)
        folds.append(index.make_fold(
            split.seed, fit, held, split.evaluate, fit_labels(dataset, fit),
            arrays / f'inner-{split.seed}.npz', neighbors=neighbors))
    return folds


def build_full_folds(index, dataset, selected, arrays, neighbors, picks):
    folds = []
    for split in selected:
        choice = picks.get(split.seed)
        if not isinstance(choice, dict) or type(choice.get('epoch')) is not int:
            raise ValueError(f'missing inner epoch choice for seed {split.seed}')
        fold = index.make_fold(
            split.seed, split.fit, (), split.evaluate,
            fit_labels(dataset, split.fit),
            arrays / f'full-{split.seed}.npz', neighbors=neighbors)
        fold['epochs'] = choice['epoch']
        folds.append(fold)
    return folds


def pending_folds(directory, folds, source, hyper):
    return [fold for fold in folds
            if slate.load_cached(
                directory, fold, source,
                fold.get('epochs', hyper['epochs'])) is None]


def run_stage(directory, folds, *, seed, source, memory_fraction, groups,
              venues, hyper):
    """Execute only missing folds, then require every fold cache to validate."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    missing = pending_folds(directory, folds, source, hyper)
    if missing:
        request = build_request(
            seed=seed, source=source, memory_fraction=memory_fraction,
            groups=groups, venues=venues, hyper=hyper, folds=missing)
        # The worker refuses to overwrite any receipt.  Fold caches above are
        # already validated as absent/invalid, and this stage tag plus a unique
        # invocation suffix guarantees a fresh request/result path.
        tag = digest([(fold['seed'], fold['digest'], fold.get('epochs'))
                      for fold in missing])[:16]
        suffix = f'{time.time_ns()}-{os.getpid()}'
        request_path = directory / f'request-{tag}-{suffix}.json'
        result_path = directory / f'result-{tag}-{suffix}.json'
        binary_encoder._write_json_atomic(request_path, request)
        subprocess.run(
            [str(PYTHON), '-u', str(WORKER), '--request', str(request_path),
             '--result', str(result_path), '--fold-dir', str(directory),
             '--threads', str(THREADS)], check=True)
    results = {}
    for fold in folds:
        payload = slate.load_cached(
            directory, fold, source, fold.get('epochs', hyper['epochs']))
        if payload is None:
            raise RuntimeError(
                f'worker did not produce a valid slate fold for seed '
                f'{fold["seed"]}')
        results[fold['seed']] = payload
    return results


def choose_inner_epochs(results, labels):
    """Earliest best inner epoch per fold; outer blocks are never inspected."""
    picks, details = {}, {}
    for seed, payload in results.items():
        rows = payload.get('epochs')
        if not isinstance(rows, list) or not rows:
            raise ValueError(f'fold {seed} returned no epoch rows')
        best = None
        recorded = []
        for row in rows:
            block = row['inner']
            ids = list(block['ids'])
            evaluation = slate.canonical_evaluation(
                ids, {pid: labels[pid] for pid in ids}, block['slate'])
            recorded.append({
                'epoch': row['epoch'],
                'score': evaluation.score,
                'q': evaluation.q,
                'r': evaluation.r,
                'selected': evaluation.n_selected,
                'fraction': evaluation.selection_fraction,
            })
            key = (evaluation.score, -row['epoch'])
            if best is None or key > best[0]:
                best = (key, row['epoch'], evaluation.score)
        picks[int(seed)] = {'epoch': best[1], 'inner_score': best[2]}
        details[str(seed)] = recorded
    return picks, details


def score_full(results, selected, labels):
    """Score the final full-fit outer slate per split from actual priorities."""
    rows, priorities, slates = [], {}, {}
    for split in selected:
        payload = results[split.seed]
        if not payload.get('epochs'):
            raise ValueError(f'fold {split.seed} returned no refit epochs')
        block = payload['epochs'][-1]['outer']
        if list(block['ids']) != list(split.evaluate):
            raise ValueError(f'fold {split.seed} outer pool does not match the '
                             'selection split')
        ids = list(block['ids'])
        evaluation = slate.canonical_evaluation(
            ids, {pid: labels[pid] for pid in ids}, block['slate'])
        rows.append({'seed': split.seed, 'score': evaluation.score,
                     'q': evaluation.q, 'r': evaluation.r,
                     'selected': evaluation.n_selected,
                     'fraction': evaluation.selection_fraction})
        priorities[str(split.seed)] = slate.slate_priorities(ids, block['slate'])
        slates[str(split.seed)] = list(block['slate'])
    return rows, priorities, slates


def summary(rows, *, candidate, evaluation_scope, protocol_digest):
    scores = [row['score'] for row in rows]
    if not scores:
        raise ValueError('at least one scored split is required')
    mean = math.fsum(scores) / len(scores)
    spread = (math.sqrt(math.fsum((value - mean) ** 2 for value in scores)
                        / (len(scores) - 1)) if len(scores) > 1 else 0.0)
    return {
        'candidate': candidate,
        'repeats': len(rows),
        'mean': mean,
        'sd': spread,
        'q_mean': math.fsum(row['q'] for row in rows) / len(rows),
        'r_mean': math.fsum(row['r'] for row in rows) / len(rows),
        'selected_mean': math.fsum(row['selected'] for row in rows) / len(rows),
        'min': min(scores),
        'max': max(scores),
        'evaluation_scope': evaluation_scope,
        'protocol_digest': protocol_digest,
    }


def merge_choices(path, picks):
    """Merge this shard's inner choices without clobbering other seeds."""
    path = Path(path)
    existing = {}
    if path.is_file():
        existing = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(existing, dict):
            raise ValueError(f'{path} does not hold an inner-choice object')
    merged = {str(seed): dict(value) for seed, value in existing.items()}
    for seed, value in picks.items():
        key = str(seed)
        if key in merged and merged[key] != value:
            raise ValueError(
                f'inner choice for seed {key} conflicts with the existing '
                f'cache: {merged[key]!r} vs {value!r}')
        merged[key] = dict(value)
    binary_encoder._write_json_atomic(path, merged)
    return merged


def ensure_fresh_out(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'refusing to overwrite an existing receipt: {path}')
    return path


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', default='42,43',
                        help='comma-separated pilot seeds; "full" selects all 20 fixed splits')
    parser.add_argument('--mode', choices=('self-critical', 'imitation'),
                        default=DEFAULT_HYPER['mode'])
    parser.add_argument('--epochs', type=int, default=DEFAULT_HYPER['epochs'])
    parser.add_argument('--hidden', type=int, default=DEFAULT_HYPER['hidden'])
    parser.add_argument('--dropout', type=float, default=DEFAULT_HYPER['dropout'])
    parser.add_argument('--lr', type=float, default=DEFAULT_HYPER['lr'])
    parser.add_argument('--weight-decay', type=float,
                        default=DEFAULT_HYPER['weight_decay'])
    parser.add_argument('--episodes', type=int, default=DEFAULT_HYPER['episodes'])
    parser.add_argument('--warmup-epochs', type=int,
                        default=DEFAULT_HYPER['warmup_epochs'])
    parser.add_argument('--rl-weight', type=float, default=DEFAULT_HYPER['rl_weight'])
    parser.add_argument('--episode-sizes',
                        default=','.join(map(str, DEFAULT_HYPER['episode_sizes'])),
                        help='comma-separated alternating fitting episode sizes')
    parser.add_argument('--neighbors', type=int, default=1,
                        help='unused relation storage bound (relations are ignored)')
    parser.add_argument('--seed', type=int, default=20261030,
                        help='base model seed; each fold adds its split seed')
    parser.add_argument('--memory-fraction', type=float, default=.6)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(raw_argv)

    try:
        ensure_fresh_out(args.out)
    except FileExistsError as error:
        parser.error(str(error))
    if not 0 < args.memory_fraction <= .6:
        parser.error('GPU memory fraction must be within (0, .6]')
    if args.epochs < 1 or args.hidden < 1 or args.episodes < 1 \
            or args.neighbors < 1 or args.seed < 0:
        parser.error('positive epoch/hidden/episode/neighbor dimensions and '
                     'a nonnegative model seed are required')
    if not 0 <= args.dropout < 1:
        parser.error('dropout must be within [0, 1)')
    if args.lr <= 0 or args.weight_decay < 0 or args.warmup_epochs < 0 \
            or args.rl_weight < 0:
        parser.error('positive lr and nonnegative decay/warmup/rl weight required')
    try:
        episode_sizes = parse_episode_sizes(args.episode_sizes)
        seeds = parse_seeds(args.seeds)
    except ValueError as error:
        parser.error(str(error))

    dataset = protocol.load_training()
    built = protocol.ensure_splits(dataset)
    manifest = protocol.manifest_digest(built)
    if manifest != 'b72343caae17201b465c01c23cb08d40080a8dc7d364526ca533fc12a02b281a':
        raise RuntimeError(f'fixed selection manifest changed: {manifest}')
    selected = sorted((split for split in built if split.seed in set(seeds)),
                      key=lambda split: split.seed)
    if [split.seed for split in selected] != list(seeds):
        raise ValueError('requested seeds do not match the fixed selection '
                         'manifest exactly once')
    provenance = source_provenance()
    source = digest(provenance)
    index = graph_data.load_index()

    hyper = {
        'epochs': args.epochs,
        'hidden': args.hidden,
        'dropout': args.dropout,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'episodes': args.episodes,
        'warmup_epochs': args.warmup_epochs,
        'rl_weight': args.rl_weight,
        'mode': args.mode,
        'episode_sizes': list(episode_sizes),
    }
    identity = cache_identity(hyper, args.neighbors, source, index.fingerprint,
                              manifest, args.seed)
    cache = CACHE_ROOT / digest(identity)[:20]
    arrays = cache / 'arrays'
    cache.mkdir(parents=True, exist_ok=True)

    inner_folds = build_inner_folds(index, dataset, selected, arrays,
                                    args.neighbors)
    inner_results = run_stage(
        cache / 'inner', inner_folds, seed=args.seed, source=source,
        memory_fraction=args.memory_fraction, groups=index.groups_by_id,
        venues=index.venue, hyper=hyper)
    picks, inner_epochs = choose_inner_epochs(inner_results, dataset.labels)
    merge_choices(cache / 'inner-choices.json', picks)

    full_folds = build_full_folds(index, dataset, selected, arrays,
                                  args.neighbors, picks)
    full_results = run_stage(
        cache / 'full', full_folds, seed=args.seed, source=source,
        memory_fraction=args.memory_fraction, groups=index.groups_by_id,
        venues=index.venue, hyper=hyper)
    rows, priorities, slates = score_full(full_results, selected, dataset.labels)

    inner_by_seed = {fold['seed']: fold for fold in inner_folds}
    scope = 'selection20' if set(seeds) == set(protocol.SEEDS) else 'pilot'
    output = {
        **summary(rows, candidate=candidate_name(args.mode),
                  evaluation_scope=scope, protocol_digest=manifest),
        'rows': rows,
        'architecture': ARCHITECTURE,
        'mode': args.mode,
        'hyper': hyper,
        'identity': identity,
        'source_provenance': provenance,
        'index_provenance': index.provenance,
        'cache': display_path(cache),
        'picks': {str(seed): value for seed, value in picks.items()},
        'inner_epochs': inner_epochs,
        'priorities': priorities,
        'slates': slates,
        'splits': {
            str(split.seed): {
                'inner_fit': list(inner_by_seed[split.seed]['fit']),
                'inner_evaluate': list(
                    inner_by_seed[split.seed]['inner_evaluate']),
                'full_fit': list(split.fit),
                'evaluate': list(split.evaluate),
            } for split in selected},
        'episode_protocol': {
            'episodes': args.episodes,
            'sizes': list(episode_sizes),
            'mix_cycle': slate.MIX_CYCLE,
            'venue_quotas': {str(size): slate.venue_quotas(size)
                             for size in sorted(set(episode_sizes))},
        },
        'commands': {
            'argv': [display_path(Path(__file__)), *raw_argv],
            'cwd': str(Path.cwd()),
            'dispatcher_python': sys.executable,
            'worker_python': display_path(PYTHON),
            'worker': display_path(WORKER),
            'threads': THREADS,
        },
    }
    for row in rows:
        print(json.dumps(row), flush=True)
    binary_encoder._write_json_atomic(args.out, output)
    print(json.dumps({key: output[key] for key in (
        'candidate', 'evaluation_scope', 'mean', 'sd', 'q_mean', 'r_mean')}))
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
