"""Rank-average ensemble of fixed-protocol prediction bundles.

Every member's ``prob``/``gain`` map comes from its own honest fold-local fit;
this tool only combines already-scored bundles, so it never sees a held-out
label while producing a prediction.

Combination rule (pre-registered, no per-split choice):

1. Inside the query pool, replace each member's raw ``prob`` and ``gain`` with
   its within-pool rank in ``[0, 1]``. Members are trained with different heads
   (kernel ridge, calibrated SVM, in-context TabICL, fine-tuned encoder) whose
   raw scores are not on a common scale.
2. Average the members' rank columns with equal weight.
3. Apply the fixed control policy: select the top ``fraction`` of the pool by
   ``blend*clip(gain) + (1-blend)*prob`` and order the selection by the
   averaged gain.

The within-pool rank step is transductive but label-free: it uses only the
members' own scores over the visible query pool, exactly the pool whose
construction deployment repeats over the 596 test rows. It is disclosed rather
than silently applied; ``--mode raw`` runs the same recipe without it.

This is a candidate evaluation, not a gate result, and the member list is fixed
before scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from reading_priority import metric  # noqa: E402
from reading_priority.goal import policy, protocol  # noqa: E402

# One member per independently implemented model family. Fixed before scoring.
MEMBERS = {
    'frozen-kernel': 'artifacts/goal3/frozen-predictions.json',
    'tabicl-binary': 'artifacts/goal3/tabicl-binary.json',
    'tabicl-five': 'artifacts/goal3/tabicl-five.json',
    'svm-multiscale': 'artifacts/goal3/svm-multiscale-selection.json',
    'bge-binary-fullfit': 'artifacts/goal3/binary-fullfit-selection.json',
    'bge-finetune': 'artifacts/goal/predictions/ft-title.json',
}
# Same members scored on the confirmation manifest (seeds 62-81). These
# partitions have been viewed by earlier rounds and are not pristine holdouts.
CONFIRMATION_MEMBERS = {
    'frozen-kernel': 'artifacts/goal3/frozen-confirmation-predictions.json',
    'tabicl-binary': 'artifacts/goal3/tabicl-binary-confirmation.json',
    'tabicl-five': 'artifacts/goal3/tabicl-five-confirmation.json',
    'bge-finetune': 'artifacts/goal/predictions/ft-title-confirmation.json',
}
SELECTION_DIGEST = 'b72343caae17201b465c01c23cb08d40080a8dc7d364526ca533fc12a02b281a'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(members, protocol_name):
    """Load and validate member bundles; every member must share one seed set."""
    digest = protocol.manifest_digest(
        protocol.ensure_splits(protocol.load_training(), protocol_name))
    if protocol_name == 'selection' and digest != SELECTION_DIGEST:
        raise SystemExit(f'selection manifest digest changed: {digest}')
    bundles = {}
    for name, path in members.items():
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        if payload.get('protocol_digest') not in (None, digest):
            # ``ft-title`` was scored by the older CLI and carries no digest.
            raise SystemExit(f'{name}: manifest digest {payload["protocol_digest"]} != {digest}')
        bundles[name] = payload['splits']
    seeds = sorted(bundles[next(iter(bundles))])
    for name, splits in bundles.items():
        if sorted(splits) != seeds:
            raise SystemExit(f'{name}: seed set differs from the first member')
    ids = {name: {seed: sorted(splits[seed]['prob']) for seed in seeds}
           for name, splits in bundles.items()}
    reference = ids[next(iter(ids))]
    for name in ids:
        if ids[name] != reference:
            raise SystemExit(f'{name}: query pool differs from the first member')
    return bundles, seeds, digest


def rank_column(values):
    """Within-pool rank in [0, 1]; ties share their averaged position."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind='stable')
    rank = np.empty(len(values), dtype=np.float64)
    rank[order] = np.arange(len(values), dtype=np.float64)
    # average tied ranks so duplicate scores cannot encode an arbitrary order
    sorted_values = values[order]
    start = 0
    for index in range(1, len(order) + 1):
        if index == len(order) or sorted_values[index] != sorted_values[start]:
            if index - start > 1:
                rank[order[start:index]] = (start + index - 1) / 2.0
            start = index
    span = max(len(values) - 1, 1)
    return rank / span


def auc(scores, truth):
    scores = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(truth, dtype=bool)
    order = np.argsort(scores, kind='stable')
    rank = np.empty(len(scores), dtype=np.float64)
    rank[order] = np.arange(1, len(scores) + 1)
    positives = int(truth.sum())
    negatives = len(truth) - positives
    if positives == 0 or negatives == 0:
        return float('nan')
    return float((rank[truth].sum() - positives * (positives + 1) / 2)
                 / (positives * negatives))


def combine(bundles, seed, mode):
    names = sorted(bundles)
    pool = sorted(bundles[names[0]][seed]['prob'])
    gains, probs = [], []
    for name in names:
        raw_gain = np.array([bundles[name][seed]['gain'][i] for i in pool])
        raw_prob = np.array([bundles[name][seed]['prob'][i] for i in pool])
        if mode == 'rank':
            gains.append(rank_column(raw_gain))
            probs.append(rank_column(raw_prob))
        else:
            gains.append(raw_gain)
            probs.append(raw_prob)
    return pool, np.mean(gains, axis=0), np.mean(probs, axis=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--protocol', choices=('selection', 'confirmation'),
                        default='selection')
    parser.add_argument('--mode', choices=('rank', 'raw'), default='rank')
    parser.add_argument('--blend', type=float, default=0.75)
    parser.add_argument('--fraction', type=float, default=0.66)
    parser.add_argument('--members', default=None,
                        help='comma separated member subset of the fixed registry')
    parser.add_argument('--out', type=Path,
                        default=ROOT / 'artifacts' / 'goal3' / 'ensemble-selection.json')
    args = parser.parse_args(argv)

    registry = MEMBERS if args.protocol == 'selection' else CONFIRMATION_MEMBERS
    members = dict(registry)
    if args.members:
        wanted = [piece.strip() for piece in args.members.split(',') if piece.strip()]
        unknown = sorted(set(wanted) - set(registry))
        if unknown:
            raise SystemExit(f'unknown members {unknown}')
        members = {name: registry[name] for name in wanted}
    for path in members.values():
        if not Path(path).exists():
            raise SystemExit(f'missing member bundle {path}')

    bundles, seeds, digest = load(members, args.protocol)
    chosen = policy.Policy(blend=args.blend, fraction=args.fraction)
    labels = protocol.load_training().labels
    rows, aucs = [], []
    for seed in seeds:
        pool, gain, prob = combine(bundles, seed, args.mode)
        gain_map = {i: float(g) for i, g in zip(pool, gain)}
        prob_map = {i: float(p) for i, p in zip(pool, prob)}
        priorities = policy.apply(pool, gain_map, prob_map, chosen)
        result = metric.evaluate([(i, labels[i]) for i in pool],
                                 [(i, priorities[i]) for i in pool])
        aucs.append(auc(prob, [labels[i] > 1 for i in pool]))
        rows.append({'seed': seed, 'score': result.score, 'q': result.q,
                     'r': result.r, 'selected': result.n_selected,
                     'fraction': result.selection_fraction, 'auc': aucs[-1]})
    scores = [row['score'] for row in rows]
    payload = {
        'candidate': 'rank-ensemble' if args.mode == 'rank' else 'raw-ensemble',
        'members': sorted(members),
        'member_sha256': {name: sha256(path) for name, path in sorted(members.items())},
        'protocol': args.protocol,
        'protocol_digest': digest,
        'mode': args.mode,
        'policy': vars(chosen),
        'transductive_step': (
            'within-query-pool rank normalization of each member score; uses no '
            'label and repeats the deployment pool (596 visible test rows) locally'
            if args.mode == 'rank' else 'none'),
        'repeats': len(rows),
        'mean': float(np.mean(scores)),
        'sd': float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        'q_mean': float(np.mean([row['q'] for row in rows])),
        'r_mean': float(np.mean([row['r'] for row in rows])),
        'auc_mean': float(np.nanmean(aucs)),
        'selected_mean': float(np.mean([row['selected'] for row in rows])),
        'rows': rows,
    }
    print(json.dumps({k: v for k, v in payload.items() if k != 'rows'}, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + '\n', encoding='utf-8')
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
