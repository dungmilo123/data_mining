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


def feature_views(bundle, fit_ids, eval_ids, components, year=True):
    """Fit each PCA using fit titles only; no unsupervised held-out fitting.

    ``year=False`` drops the raw numeric year (venue one-hot only), so the
    model cannot extrapolate a year trend onto older/newer query papers.
    """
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
                           ([float(bundle.year[i])] if year else []) for i in ids],
                          dtype=np.float32)
    fit_parts.append(metadata(fit_ids))
    eval_parts.append(metadata(eval_ids))
    return np.hstack(fit_parts), np.hstack(eval_parts)


TYPICALITY_KS = (5, 20, 50)


def typicality_features(bundle, fit_ids, eval_ids):
    """Label-free density/centroid features relative to fit titles only.

    Per BGE/Qwen/SPECTER2 view: mean cosine to the k nearest fit titles, cosine
    to the fit centroid and to the fit centroid of the paper's own venue; the
    three views are averaged. Every row excludes fit rows of its own normalized
    title group, so fit rows see the same geometry as group-disjoint held-out
    rows. No label and no held-out row enters the reference set.
    """
    from reading_priority.splits import normalize_title
    where = bundle.index()
    fit_rows = np.array([where[i] for i in fit_ids])
    key = {i: normalize_title(bundle.titles[i]) for i in (*fit_ids, *eval_ids)}
    fit_key = np.array([key[i] for i in fit_ids])
    fit_venue = np.array([bundle.venue[i] for i in fit_ids])

    def block(ids):
        rows = np.array([where[i] for i in ids])
        own = np.array([key[i] for i in ids])[:, None] == fit_key[None, :]
        venue = np.array([bundle.venue[i] for i in ids])[:, None] == fit_venue[None, :]
        views = []
        for name in ('bge', 'qwen', 'specter'):
            x = bundle.dense[name].astype(np.float64)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            fit, query = x[fit_rows], x[rows]
            sim = np.where(own, -np.inf, query @ fit.T)
            top = -np.sort(-sim, axis=1)
            cols = [top[:, :k].mean(axis=1) for k in TYPICALITY_KS]
            keep = (~own).astype(np.float64)
            for mask in (keep, keep * venue):
                centroid = mask @ fit
                centroid /= np.linalg.norm(centroid, axis=1, keepdims=True)
                cols.append(np.einsum('ij,ij->i', query, centroid))
            views.append(np.column_stack(cols))
        return np.mean(views, axis=0).astype(np.float32)

    return block(fit_ids), block(eval_ids)


def stack_features(dataset, bundle, split, folds=5):
    """Kernel gain/prob as features. Fit rows get grouped out-of-fold values from
    split.fit labels only; eval rows get the model fitted on all fit rows."""
    from reading_priority import splits as split_module
    from reading_priority.goal.cli import CANDIDATES
    kernel = CANDIDATES['multi-specter']
    fit_set = set(split.fit)
    groups = list(split_module.title_groups(
        [p for p in dataset.papers if p.id in fit_set]).values())
    order = np.random.default_rng(20261106 + split.seed).permutation(len(groups))
    parts = [[] for _ in range(folds)]
    for k, g in enumerate(order):
        parts[k % folds].extend(p.id for p in groups[g])
    oof = {}
    for k in range(folds):
        rest = tuple(i for j in range(folds) if j != k for i in parts[j])
        gain, prob = runner.predict_ids(kernel, bundle, rest, tuple(parts[k]))
        oof.update({i: (gain[i], prob[i]) for i in parts[k]})
    gain, prob = runner.predict_ids(kernel, bundle, split.fit, split.evaluate)
    s_fit = np.asarray([oof[i] for i in split.fit], dtype=np.float32)
    s_eval = np.asarray([(gain[i], prob[i]) for i in split.evaluate], dtype=np.float32)
    return s_fit, s_eval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', default=None)
    parser.add_argument('--protocol', choices=protocol.PROTOCOLS,
                        default='selection')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--components', type=int, default=24)
    parser.add_argument('--estimators', type=int, default=8)
    parser.add_argument('--binary', action='store_true')
    parser.add_argument('--inner', action='store_true',
                        help='predict each fold\'s grouped inner holdout from its inner '
                             'fit rows (finetune.inner_split, 298 rows); outer labels unused')
    parser.add_argument('--stack', action='store_true',
                        help='append multi-specter kernel gain/prob features: grouped '
                             '5-fold out-of-fold on fit rows, full fit-row model on eval rows')
    parser.add_argument('--typicality', action='store_true',
                        help='append label-free kNN-density and centroid-cosine features '
                             'computed against fit titles only')
    parser.add_argument('--no-year', action='store_true',
                        help='drop the raw numeric year feature (venue one-hot only)')
    parser.add_argument('--memory-fraction', type=float, default=0.6)
    parser.add_argument('--deploy', type=Path, default=None,
                        help='instead of scoring splits, fit every labelled row and '
                             'write the 596-row test gain/prob bundle here')
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    if not 0 < args.memory_fraction <= 1:
        parser.error('--memory-fraction must be in (0, 1]')
    if args.out is None and args.deploy is None:
        parser.error('--out is required unless --deploy is given')
    import torch
    from huggingface_hub import hf_hub_download
    from tabicl import TabICLClassifier
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    checkpoint = hf_hub_download(MODEL, CHECKPOINT, revision=REVISION)
    spec = {'model': MODEL, 'revision': REVISION, 'checkpoint': CHECKPOINT,
            'checkpoint_sha256': hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            'tabicl': '2.2.0', 'components': args.components, 'estimators': args.estimators,
            'binary': args.binary, 'inner': args.inner, 'stack': args.stack,
            'typicality': args.typicality, 'year': not args.no_year,
            'seed': 20261029, 'device': args.device,
            'threads': 2, 'memory_fraction': args.memory_fraction,
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.seeds is None:
        args.seeds = ','.join(map(str, protocol.seeds_for(args.protocol)))
    dataset = protocol.load_training()
    if args.deploy is not None:
        return deploy(args, spec, checkpoint, TabICLClassifier, threadpool_limits)
    all_splits = protocol.ensure_splits(dataset, args.protocol)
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
        raise ValueError('only the fixed protocol seeds are supported')
    payload = {'candidate': ('tabicl-binary' if args.binary else 'tabicl-five')
               + ('-stack' if args.stack else '') + ('-typ' if args.typicality else '')
               + ('-noyear' if args.no_year else '')
               + ('-inner' if args.inner else ''),
               'spec': spec, 'protocol': args.protocol,
               'protocol_digest': protocol.manifest_digest(all_splits),
               'input_digest': input_digest, 'splits': {}, 'rows': []}
    with threadpool_limits(limits=2):
        for outer in selected:
            if args.inner:
                from reading_priority.goal import finetune
                inner_fit, inner_evaluate = finetune.inner_split(dataset, outer, 298)
                split = protocol.Split(outer.seed, inner_fit, inner_evaluate)
            else:
                split = outer
            path = cache / f'{split.seed}.json'
            if path.exists():
                row = json.loads(path.read_text())
            else:
                started = time.monotonic()
                x_fit, x_eval = feature_views(bundle, split.fit, split.evaluate, args.components,
                                              year=not args.no_year)
                if args.stack:
                    s_fit, s_eval = stack_features(dataset, bundle, split)
                    x_fit, x_eval = np.hstack([x_fit, s_fit]), np.hstack([x_eval, s_eval])
                if args.typicality:
                    t_fit, t_eval = typicality_features(bundle, split.fit, split.evaluate)
                    x_fit, x_eval = np.hstack([x_fit, t_fit]), np.hstack([x_eval, t_eval])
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


def deploy(args, spec, checkpoint, TabICLClassifier, threadpool_limits):
    """Fit every labelled row, predict the visible 596 test rows, write the bundle.

    PCA and the metadata encoding are fit on labelled rows only; the test rows
    are transformed, never fitted. No test label exists or is consulted.
    """
    from reading_priority import data
    from reading_priority.goal.cli import CANDIDATES
    test = data.load_papers(data.INPUTS['test_formatted.csv'])
    test_ids = [p.id for p in test.papers]
    bundle = runner.build_bundle(('bge', 'qwen', 'specter'), include_test=True)
    fit_ids = list(bundle.train_ids)
    with threadpool_limits(limits=2):
        x_fit, x_eval = feature_views(bundle, fit_ids, test_ids, args.components,
                                      year=not args.no_year)
        if args.typicality:
            t_fit, t_eval = typicality_features(bundle, fit_ids, test_ids)
            x_fit, x_eval = np.hstack([x_fit, t_fit]), np.hstack([x_eval, t_eval])
        labels = np.array([bundle.labels[i] for i in fit_ids])
        y = (labels > 1).astype(int) if args.binary else labels
        clf = TabICLClassifier(n_estimators=args.estimators, batch_size=1,
                               model_path=checkpoint, allow_auto_download=False,
                               checkpoint_version=CHECKPOINT, device=args.device,
                               random_state=20261029, n_jobs=2, use_fa3=False,
                               verbose=False)
        probs = clf.fit(x_fit, y).predict_proba(x_eval)
        if args.binary:
            prob = probs[:, list(clf.classes_).index(1)]
            _, gain_map, _ = runner.deploy(CANDIDATES['multi-specter'], bundle, test_ids,
                                          policy.Policy(fraction=0.66))
            gain = np.array([gain_map[i] for i in test_ids])
        else:
            gain = probs @ ((np.asarray(clf.classes_) - 1) / 4)
            prob = probs[:, np.asarray(clf.classes_) > 1].sum(axis=1)
    payload = {
        'candidate': ('tabicl-binary' if args.binary else 'tabicl-five')
                     + ('-typ' if args.typicality else '') + ('-noyear' if args.no_year else ''),
        'spec': spec,
        'protocol_digest': protocol.manifest_digest(
            protocol.ensure_splits(protocol.load_training())),
        'fit_rows': len(fit_ids),
        'test_rows': len(test_ids),
        'gain': {i: float(v) for i, v in zip(test_ids, gain)},
        'prob': {i: float(v) for i, v in zip(test_ids, prob)},
    }
    args.deploy.parent.mkdir(parents=True, exist_ok=True)
    args.deploy.write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps({'deploy': str(args.deploy), 'fit_rows': len(fit_ids),
                      'test_rows': len(test_ids),
                      'mean_prob': float(np.mean(prob))}))
    return 0


if __name__ == '__main__':
    main()
