"""Inductive typed-paper graph pilot with inner-only epoch selection and fresh refits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
from sklearn.metrics import roc_auc_score
from reading_priority.goal import finetune, graph_data, policy, protocol, runner
from reading_priority.goal.binary_encoder import _file_sha256, _write_json_atomic
from goal_retrieval import cached_fold, prediction

PYTHON = ROOT / 'runtimes/gpu/.venv/bin/python'
WORKER = ROOT / 'runtimes/gpu/graph_worker.py'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def run_stage(directory, folds, args, groups, hyper, source):
    directory.mkdir(parents=True, exist_ok=True)
    missing = [fold for fold in folds if cached_fold(
        directory, fold, source, fold.get('epochs', hyper['epochs'])) is None]
    if missing:
        request = {'seed': args.seed, 'source_sha256': source,
                   'memory_fraction': args.memory_fraction, 'groups': groups,
                   'hyper': hyper, 'folds': missing}
        suffix = digest([(fold['seed'], fold['digest'], fold.get('epochs'))
                         for fold in missing])[:16]
        request_path = directory / f'request-{suffix}.json'
        result_path = directory / f'result-{suffix}.json'
        _write_json_atomic(request_path, request)
        subprocess.run([str(PYTHON), '-u', str(WORKER), '--request', str(request_path),
                        '--result', str(result_path), '--fold-dir', str(directory),
                        '--threads', '2'], check=True)
    result = {}
    for fold in folds:
        value = cached_fold(directory, fold, source, fold.get('epochs', hyper['epochs']))
        if value is None:
            raise RuntimeError(f'worker did not produce a valid graph fold {fold["seed"]}')
        result[fold['seed']] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', default='42,43')
    parser.add_argument('--mode', choices=('rated-graph', 'unrated-graph'), default='rated-graph')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--neighbors', type=int, default=32)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=.2)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--weight-decay', type=float, default=.01)
    parser.add_argument('--label-smoothing', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=20261030)
    parser.add_argument('--memory-fraction', type=float, default=.6)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.memory_fraction <= .6:
        parser.error('GPU memory fraction must be within (0, .6]')
    if min(args.epochs, args.batch_size, args.neighbors, args.hidden, args.layers) < 1:
        parser.error('positive training/graph dimensions required')
    dataset = protocol.load_training()
    built = protocol.ensure_splits(dataset)
    manifest = protocol.manifest_digest(built)
    seeds = set(protocol.SEEDS) if args.seeds == 'full' else set(map(int, args.seeds.split(',')))
    selected = [split for split in built if split.seed in seeds]
    if not seeds or seeds != {split.seed for split in selected}:
        raise ValueError('only fixed selection seeds may be requested')
    index = graph_data.load_index()
    hyper = {key: getattr(args, key) for key in ('epochs', 'batch_size', 'lr',
             'weight_decay', 'hidden', 'layers', 'dropout', 'label_smoothing', 'mode')}
    source = digest({str(path.relative_to(ROOT)): _file_sha256(path) for path in
                     (Path(__file__), Path(graph_data.__file__), WORKER)})
    chosen = policy.Policy(blend=.75, fraction=.66)
    identity = {'architecture': 'inductive-typed-paper-rating-graph',
                'hyper': hyper, 'neighbors': args.neighbors, 'source': source,
                'index': index.fingerprint, 'seed': args.seed,
                'manifest': manifest, 'policy': vars(chosen)}
    cache = ROOT / 'artifacts/goal3/rated-graph' / digest(identity)[:20]
    arrays = cache / 'arrays'
    arrays.mkdir(parents=True, exist_ok=True)
    inner_folds = []
    for split in selected:
        fit, held = finetune.inner_split(dataset, split, 298)
        inner_folds.append(index.make_fold(
            split.seed, fit, held, split.evaluate,
            {pid: dataset.labels[pid] for pid in fit},
            arrays / f'inner-{split.seed}.npz', neighbors=args.neighbors))
    inner_results = run_stage(cache / 'inner', inner_folds, args,
                              index.groups_by_id, hyper, source)
    picks, inner_predictions = {}, {}
    for split in selected:
        best = None
        inner_predictions[str(split.seed)] = {}
        for epoch in inner_results[split.seed]['epochs']:
            block = epoch['inner']
            values = prediction(block)
            _, measured = runner.score_rows('inner', values['gain'], values['prob'],
                                            block['ids'], dataset.labels, chosen)
            inner_predictions[str(split.seed)][str(epoch['epoch'])] = {
                'ids': block['ids'], **values}
            key = (measured['score'], -epoch['epoch'])
            if best is None or key > best[0]:
                best = (key, epoch['epoch'])
        picks[split.seed] = {'epoch': best[1], 'inner_score': best[0][0]}
    _write_json_atomic(cache / 'inner-choices.json', picks)
    full_folds = []
    for split in selected:
        fold = index.make_fold(
            split.seed, split.fit, (), split.evaluate,
            {pid: dataset.labels[pid] for pid in split.fit},
            arrays / f'full-{split.seed}.npz', neighbors=args.neighbors)
        fold['epochs'] = picks[split.seed]['epoch']
        full_folds.append(fold)
    full_results = run_stage(cache / 'full', full_folds, args,
                             index.groups_by_id, hyper, source)
    rows, outer_predictions = [], {}
    for split in selected:
        values = prediction(full_results[split.seed]['epochs'][-1]['outer'])
        _, measured = runner.score_rows('outer', values['gain'], values['prob'],
                                        split.evaluate, dataset.labels, chosen)
        measured['auc'] = roc_auc_score([dataset.labels[pid] > 1 for pid in split.evaluate],
                                        [values['prob'][pid] for pid in split.evaluate])
        row = {'seed': split.seed, **measured}
        rows.append(row)
        outer_predictions[str(split.seed)] = values
        print(json.dumps(row), flush=True)
    result = runner._result('inductive-' + args.mode, rows, chosen)
    output = {**result.summary(), 'auc_mean': float(np.mean([row['auc'] for row in rows])),
              'architecture': identity['architecture'], 'mode': args.mode,
              'evaluation_scope': 'selection20' if seeds == set(protocol.SEEDS) else 'pilot',
              'protocol_digest': manifest, 'identity': identity,
              'index_provenance': index.provenance, 'cache': str(cache.relative_to(ROOT)),
              'picks': picks, 'inner': inner_predictions, 'splits': outer_predictions}
    _write_json_atomic(args.out, output)
    print(json.dumps({key: output[key] for key in ('candidate', 'evaluation_scope',
                      'mean', 'sd', 'q_mean', 'r_mean', 'auc_mean')}))
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
