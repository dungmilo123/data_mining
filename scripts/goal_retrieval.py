"""Rated-reference token cross-attention with honest inner choice/full refit.

The default is a two-split architecture pilot, not a goal qualification run.
No outer targets enter a worker request. Training episodes remove the query's
entire normalized-title group from the training-only reference memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
from sklearn.metrics import roc_auc_score
from reading_priority import data
from reading_priority.goal import finetune, policy, protocol, runner, retrieval_data
from reading_priority.goal.binary_encoder import _file_sha256, _write_json_atomic

PYTHON = ROOT / 'runtimes/gpu/.venv/bin/python'
WORKER = ROOT / 'runtimes/gpu/retrieval_worker.py'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def token_identity(path, papers):
    """Read small provenance arrays only; the GPU worker loads token states once."""
    with np.load(path, allow_pickle=False) as cached:
        if set(cached.files) != {'ids', 'states', 'mask', 'metadata'}:
            raise ValueError('token cache has an unexpected schema')
        ids = list(map(str, cached['ids']))
        metadata = json.loads(str(cached['metadata']))
    current = {paper.id: paper.title for paper in papers}
    recorded = {row['id']: row['title'] for row in metadata['papers']}
    if (len(ids) != len(set(ids)) or set(ids) != set(current) or recorded != current
            or [row['id'] for row in metadata['papers']] != ids):
        raise ValueError('stale token-cache paper identity')
    return {'sha256': _file_sha256(path), 'metadata': metadata}


def cached_fold(directory, fold, source, epochs):
    path = directory / f"fold-{fold['seed']}.json"
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if (value.get('seed') != fold['seed'] or value.get('digest') != fold['digest']
            or value.get('source') != source):
        return None
    rows = value.get('epochs', [])
    if [row.get('epoch') for row in rows] != list(range(1, epochs + 1)):
        return None
    for row in rows:
        for key, ids in [('inner', fold['inner_evaluate']), ('outer', fold['evaluate'])]:
            block = row.get(key, {})
            if block.get('ids') != ids:
                return None
            for target in ('gain', 'prob'):
                numbers = np.asarray(block.get(target, []), dtype=float)
                if numbers.shape != (len(ids),) or not np.isfinite(numbers).all():
                    return None
                if np.any((numbers < 0) | (numbers > 1)):
                    return None
    return value


def run_stage(directory, folds, args, groups, hyper, source):
    directory.mkdir(parents=True, exist_ok=True)
    missing = [fold for fold in folds if cached_fold(
        directory, fold, source, fold.get('epochs', hyper['epochs'])) is None]
    if missing:
        request = {'token_cache': str(args.token_cache.resolve()), 'groups': groups,
                   'seed': args.seed, 'hyper': hyper, 'source_sha256': source,
                   'memory_fraction': args.memory_fraction, 'folds': missing}
        tag = digest([fold['digest'] for fold in missing])[:12]
        path = directory / f'request-{tag}.json'
        _write_json_atomic(path, request)
        subprocess.run([str(PYTHON), str(WORKER), '--request', str(path),
                        '--result', str(directory / f'result-{tag}.json'),
                        '--fold-dir', str(directory), '--threads', '2'], check=True)
    output = {}
    for fold in folds:
        entry = cached_fold(directory, fold, source, fold.get('epochs', hyper['epochs']))
        if entry is None:
            raise RuntimeError(f"invalid worker result for seed {fold['seed']}")
        output[fold['seed']] = entry
    return output


def prediction(block):
    return {name: dict(zip(block['ids'], map(float, block[name]))) for name in ('gain', 'prob')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--token-cache', type=Path, default=ROOT / 'artifacts/goal3/memory-tokens.npz')
    parser.add_argument('--seeds', default='42,43', help='comma-separated pilot seeds; full selects all 20 fixed splits')
    parser.add_argument('--mode', choices=('retrieval', 'query-only'), default='retrieval')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--support-count', type=int, default=8)
    parser.add_argument('--candidates', type=int, default=32)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--heads', type=int, default=4)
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
    if args.candidates < args.support_count or args.support_count < 1:
        parser.error('reference candidate count must cover the requested context')
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('positive epoch/batch budgets required')
    dataset = protocol.load_training()
    built = protocol.ensure_splits(dataset)
    manifest = protocol.manifest_digest(built)
    seeds = set(protocol.SEEDS) if args.seeds == 'full' else set(map(int, args.seeds.split(',')))
    selected = [split for split in built if split.seed in seeds]
    if not seeds or seeds != {split.seed for split in selected}:
        raise ValueError('only the fixed selection seeds may be requested')
    test = data.load_papers(data.INPUTS['test_formatted.csv'])
    tokens = token_identity(args.token_cache, list(dataset.papers) + list(test.papers))
    bundle = runner.build_bundle(('bge',))
    index = retrieval_data.RetrievalIndex(
        bundle.ids, bundle.dense['bge'], [bundle.titles[pid] for pid in bundle.ids])
    hyper = {key: getattr(args, key) for key in ('epochs', 'batch_size', 'lr',
             'weight_decay', 'hidden', 'heads', 'layers', 'dropout',
             'support_count', 'label_smoothing', 'mode')}
    source = digest({str(path.relative_to(ROOT)): _file_sha256(path) for path in
                     (Path(__file__), Path(retrieval_data.__file__), WORKER)})
    chosen = policy.Policy(blend=.75, fraction=.66)
    identity = {'architecture': 'rated-reference-token-cross-attention', 'hyper': hyper,
                'candidates': args.candidates, 'source': source,
                'tokens': tokens['sha256'], 'retrieval_index': index.fingerprint,
                'seed': args.seed, 'manifest': manifest, 'policy': vars(chosen)}
    cache = ROOT / 'artifacts/goal3/rated-memory' / digest(identity)[:20]
    inner_folds = []
    for split in selected:
        fit, held = finetune.inner_split(dataset, split, 298)
        inner_folds.append(index.make_fold(
            split.seed, fit, held, split.evaluate,
            {pid: dataset.labels[pid] for pid in fit}, candidate_count=args.candidates))
    inner_results = run_stage(cache / 'inner', inner_folds, args, index.groups_by_id, hyper, source)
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
    # Every epoch is frozen before full refits or any outer truth is scored.
    _write_json_atomic(cache / 'inner-choices.json', picks)
    full_folds = []
    for split in selected:
        fold = index.make_fold(split.seed, split.fit, (), split.evaluate,
                               {pid: dataset.labels[pid] for pid in split.fit},
                               candidate_count=args.candidates)
        fold['epochs'] = picks[split.seed]['epoch']
        fold['digest'] = digest({'fold': fold['digest'], 'epochs': fold['epochs']})
        full_folds.append(fold)
    full_results = run_stage(cache / 'full', full_folds, args, index.groups_by_id, hyper, source)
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
    name = 'rated-memory-cross-attention' if args.mode == 'retrieval' else 'rated-memory-query-only-control'
    result = runner._result(name, rows, chosen)
    output = {**result.summary(), 'auc_mean': float(np.mean([row['auc'] for row in rows])),
              'architecture': identity['architecture'], 'mode': args.mode,
              'evaluation_scope': 'selection20' if seeds == set(protocol.SEEDS) else 'pilot',
              'protocol_digest': manifest, 'identity': identity, 'token_provenance': tokens,
              'cache': str(cache.relative_to(ROOT)), 'picks': picks,
              'inner': inner_predictions, 'splits': outer_predictions}
    _write_json_atomic(args.out, output)
    print(json.dumps({key: output[key] for key in ('candidate', 'evaluation_scope',
                      'mean', 'sd', 'q_mean', 'r_mean', 'auc_mean')}))
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
