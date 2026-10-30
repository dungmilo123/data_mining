"""Evaluate fixed, label-free NLI concepts as a new supervised feature source."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from reading_priority.goal import protocol, runner, policy
from reading_priority.goal.cli import CANDIDATES
from reading_priority.metric import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--concepts', type=Path, default=ROOT / 'artifacts/goal3/concepts.npz')
    parser.add_argument('--mode', choices=('linear', 'kernel-sum'), default='kernel-sum')
    parser.add_argument('--seeds', default=','.join(map(str, protocol.SEEDS)))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    dataset = protocol.load_training()
    built = protocol.ensure_splits(dataset)
    seeds = set(map(int, args.seeds.split(',')))
    selected = [s for s in built if s.seed in seeds]
    if seeds != {s.seed for s in selected}:
        raise ValueError('unknown selection seed')
    bundle = runner.build_bundle(('bge', 'qwen', 'specter') if args.mode == 'kernel-sum' else ())
    with np.load(args.concepts, allow_pickle=False) as cached:
        ids = cached['ids'].astype(str).tolist()
        vectors = cached['vectors']
        metadata = json.loads(str(cached['metadata']))
    where = {pid: i for i, pid in enumerate(ids)}
    matrix = np.asarray([vectors[where[pid]] for pid in bundle.ids], dtype=np.float32)
    # These are pretrained probabilities, not a population-fitted transform.
    probabilities = expit(matrix)
    norm = np.linalg.norm(probabilities, axis=1, keepdims=True)
    bundle.dense['nli'] = probabilities / np.maximum(norm, 1e-12)
    candidate = runner.Candidate('multi-nli', CANDIDATES['multi-specter'].blocks +
                                 (runner.Block('nli', 1.0, 4.0),))
    payload = {'candidate': 'nli-' + args.mode, 'protocol_digest': protocol.manifest_digest(built),
               'feature_sha256': hashlib.sha256(args.concepts.read_bytes()).hexdigest(),
               'feature_metadata': metadata, 'rows': [], 'splits': {}}
    index = bundle.index()
    with threadpool_limits(2):
        for split in selected:
            if args.mode == 'kernel-sum':
                gain, prob = runner.predict(candidate, bundle, split)
            else:
                fit_rows = [index[pid] for pid in split.fit]
                eval_rows = [index[pid] for pid in split.evaluate]
                scaler = StandardScaler()
                x = scaler.fit_transform(matrix[fit_rows])
                z = scaler.transform(matrix[eval_rows])
                y = np.array([bundle.labels[i] for i in split.fit])
                gain_values = Ridge(alpha=10.0).fit(x, (y-1)/4).predict(z)
                prob_values = LogisticRegression(C=0.1, max_iter=1000).fit(x, y>1).predict_proba(z)[:, 1]
                gain = dict(zip(split.evaluate, map(float, gain_values)))
                prob = dict(zip(split.evaluate, map(float, prob_values)))
            priorities = policy.apply(split.evaluate, gain, prob, policy.Policy(fraction=.66))
            result = evaluate([(i,bundle.labels[i]) for i in split.evaluate], list(priorities.items()))
            row = {'seed': split.seed, 'score': result.score, 'q': result.q, 'r': result.r,
                   'fraction': result.selection_fraction,
                   'auc': roc_auc_score([bundle.labels[i]>1 for i in split.evaluate],
                                        [prob[i] for i in split.evaluate])}
            print(json.dumps(row), flush=True)
            payload['rows'].append(row)
            payload['splits'][str(split.seed)] = {'gain': gain, 'prob': prob}
    payload['mean'] = float(np.mean([r['score'] for r in payload['rows']]))
    payload['auc'] = float(np.mean([r['auc'] for r in payload['rows']]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1)+'\n')
    print(json.dumps({'mean': payload['mean'], 'auc': payload['auc'], 'out': str(args.out)}))


if __name__ == '__main__':
    main()
