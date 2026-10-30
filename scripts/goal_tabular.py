"""Fixed-protocol TabICLv2 challenger on fold-fitted semantic PCA views.

Run using the GPU runtime and pinned TabICL package (see experiment log).
The synthetic-pretrained model sees only the supplied fit labels.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'artifacts/goal3/vendor'))

import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from reading_priority.goal import protocol, runner, policy
from reading_priority.metric import evaluate

MODEL = 'jingang/TabICL'
REVISION = '4dcd344ece2c00be9e831fdd35bed57b5ad83e19'
CHECKPOINT = 'tabicl-classifier-v2-20260212.ckpt'


def feature_views(bundle, fit_ids, eval_ids, components):
    """Fit each PCA using fit titles only; no unsupervised held-out fitting."""
    where = bundle.index()
    fit_rows = [where[i] for i in fit_ids]
    eval_rows = [where[i] for i in eval_ids]
    fit_parts, eval_parts = [], []
    for name in ('bge', 'qwen', 'specter'):
        x = bundle.dense[name]
        pca = PCA(n_components=components, svd_solver='randomized', random_state=20261029)
        fit_parts.append(pca.fit_transform(x[fit_rows]))
        eval_parts.append(pca.transform(x[eval_rows]))
    venues = sorted({bundle.venue[i] for i in fit_ids})
    def metadata(ids):
        return np.asarray([[float(bundle.venue[i] == v) for v in venues] +
                           [float(bundle.year[i])] for i in ids], dtype=np.float32)
    fit_parts.append(metadata(fit_ids))
    eval_parts.append(metadata(eval_ids))
    return np.hstack(fit_parts), np.hstack(eval_parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', default=','.join(map(str, protocol.SEEDS)))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--components', type=int, default=24)
    parser.add_argument('--estimators', type=int, default=8)
    parser.add_argument('--binary', action='store_true')
    parser.add_argument('--memory-fraction', type=float, default=0.6)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.memory_fraction <= 1:
        parser.error('--memory-fraction must be in (0, 1]')
    import torch
    from huggingface_hub import hf_hub_download
    from tabicl import TabICLClassifier
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    checkpoint = hf_hub_download(MODEL, CHECKPOINT, revision=REVISION)
    spec = {'model': MODEL, 'revision': REVISION, 'checkpoint': CHECKPOINT,
            'checkpoint_sha256': hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            'tabicl': '2.2.0', 'components': args.components, 'estimators': args.estimators,
            'binary': args.binary, 'seed': 20261029, 'device': args.device,
            'threads': 2, 'memory_fraction': args.memory_fraction,
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    dataset = protocol.load_training()
    all_splits = protocol.ensure_splits(dataset)
    bundle = runner.build_bundle(('bge', 'qwen', 'specter'))
    input_digest = hashlib.sha256(json.dumps({
        'spec': spec, 'manifest': protocol.manifest_digest(all_splits),
        'labels': bundle.labels, 'titles': bundle.titles, 'venues': bundle.venue,
        'years': bundle.year,
        'dense': {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in bundle.dense.items()}
    }, sort_keys=True).encode()).hexdigest()
    cache = ROOT / 'artifacts/goal3/tabular-folds' / input_digest
    cache.mkdir(parents=True, exist_ok=True)
    seeds = set(map(int, args.seeds.split(',')))
    selected = [s for s in all_splits if s.seed in seeds]
    if seeds != {s.seed for s in selected}:
        raise ValueError('only fixed selection seeds supported')
    payload = {'candidate': 'tabicl-binary' if args.binary else 'tabicl-five',
               'spec': spec, 'protocol_digest': protocol.manifest_digest(all_splits),
               'input_digest': input_digest, 'splits': {}, 'rows': []}
    with threadpool_limits(limits=2):
        for split in selected:
            path = cache / f'{split.seed}.json'
            if path.exists():
                row = json.loads(path.read_text())
            else:
                started = time.monotonic()
                x_fit, x_eval = feature_views(bundle, split.fit, split.evaluate, args.components)
                labels = np.array([bundle.labels[i] for i in split.fit])
                y = (labels > 1).astype(int) if args.binary else labels
                clf = TabICLClassifier(n_estimators=args.estimators, batch_size=1,
                                       model_path=checkpoint, allow_auto_download=False,
                                       checkpoint_version=CHECKPOINT, device=args.device,
                                       random_state=20261029, n_jobs=2, use_fa3=False,
                                       verbose=False)
                probs = clf.fit(x_fit, y).predict_proba(x_eval)
                if args.binary:
                    prob = probs[:, list(clf.classes_).index(1)]
                    # Binary-only is an inclusion ablation; order by expected gain
                    # from the unchanged frozen multi-kernel head.
                    from reading_priority.goal.cli import CANDIDATES
                    gain_map, _ = runner.predict(CANDIDATES['multi-specter'], bundle, split)
                    gain = np.array([gain_map[i] for i in split.evaluate])
                else:
                    gain = probs @ ((np.asarray(clf.classes_) - 1) / 4)
                    prob = probs[:, np.asarray(clf.classes_) > 1].sum(axis=1)
                row = {'seed': split.seed,
                       'gain': dict(zip(split.evaluate, map(float, gain))),
                       'prob': dict(zip(split.evaluate, map(float, prob))),
                       'seconds': time.monotonic() - started}
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(row))
                os.replace(tmp, path)
                del clf
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            payload['splits'][str(split.seed)] = {'gain': row['gain'], 'prob': row['prob']}
            chosen = policy.Policy(fraction=0.66)
            priorities = policy.apply(split.evaluate, row['gain'], row['prob'], chosen)
            ev = evaluate([(i, bundle.labels[i]) for i in split.evaluate], list(priorities.items()))
            from sklearn.metrics import roc_auc_score
            report = {'seed': split.seed, 'score': ev.score, 'q': ev.q, 'r': ev.r,
                      'selected_fraction': ev.selection_fraction,
                      'auc': roc_auc_score([bundle.labels[i] > 1 for i in split.evaluate],
                                           [row['prob'][i] for i in split.evaluate]),
                      'seconds': row['seconds']}
            payload['rows'].append(report)
            print(json.dumps(report), flush=True)
    payload['mean'] = float(np.mean([r['score'] for r in payload['rows']]))
    payload['auc'] = float(np.mean([r['auc'] for r in payload['rows']]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps({'mean': payload['mean'], 'auc': payload['auc'], 'out': str(args.out)}))


if __name__ == '__main__':
    main()
