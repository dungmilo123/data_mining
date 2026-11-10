"""Exact oracle bounds and scenario-specific curves for the >=0.66 gate.

Two independent measurements on the unchanged selection protocol:

1. **Oracle bound.** Perfect inclusion mask and perfect gain ordering inside
   each fixed 298-paper split, swept over the selection fraction. This is the
   maximum the exact metric can award for this label population, independent of
   any model.
2. **Scenario AUC.** Mix a measured prediction bundle with true labels/gains,
   then score the fixed control policy. The resulting score-vs-AUC curve is
   conditional on that bundle, calibration, gain changes and policy. It is
   not a necessary AUC requirement or an information/noise ceiling.

All truth-based outputs are non-deployable diagnostics. They never supply
model inputs, fit calibration, choose fold policies or change the fixed gate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from reading_priority import metric  # noqa: E402
from reading_priority.goal import policy, protocol  # noqa: E402


def auc(scores, truth):
    scores = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(truth, dtype=bool)
    positives = int(truth.sum())
    if positives == 0 or positives == len(truth):
        return float('nan')
    return float(roc_auc_score(truth, scores))


def canonical(split_ids, labels, gain, prob, chosen):
    priorities = policy.apply(split_ids, gain, prob, chosen)
    return metric.evaluate([(i, labels[i]) for i in split_ids],
                           [(i, priorities[i]) for i in split_ids])


def exact_oracle(splits, labels):
    """Best achievable mean over every possible selection count per split."""
    scores, counts = [], []
    for split in splits:
        ids = list(split.evaluate)
        truth = [(i, labels[i]) for i in ids]
        order = sorted(ids, key=lambda i: (-labels[i], i))
        best, best_k = -1.0, 0
        for count in range(1, len(order) + 1):
            priorities = {**{i: 0.0 for i in ids},
                          **{i: float(count - rank)
                             for rank, i in enumerate(order[:count])}}
            value = metric.evaluate(truth, [(i, priorities[i]) for i in ids]).score
            if value > best:
                best, best_k = value, count
        scores.append(best)
        counts.append(best_k)
    return {'mean': float(np.mean(scores)), 'sd': float(np.std(scores)),
            'mean_count': float(np.mean(counts)),
            'mean_fraction': float(np.mean(counts) / len(splits[0].evaluate)),
            'count_range': [int(min(counts)), int(max(counts))]}


def oracle_curve(splits, labels):
    rows = []
    for fraction in (0.50, 0.55, 0.60, 0.638, 0.66, 0.70, 0.75, 0.80, 0.90, 1.00):
        scores = []
        for split in splits:
            ids = list(split.evaluate)
            truth = {i: labels[i] for i in ids}
            # Perfect knowledge: gain is the true normalized label, ordering and
            # masking both use it. Non-deployable by construction.
            gain = {i: (labels[i] - 1) / 4.0 for i in ids}
            prob = {i: float(labels[i] > 1) for i in ids}
            chosen = policy.Policy(blend=1.0, fraction=fraction, order='gain')
            scores.append(canonical(ids, truth, gain, prob, chosen).score)
        rows.append({'fraction': fraction, 'score': float(np.mean(scores))})
    return rows


def oracle_mask_only(splits, labels, base):
    """Perfect inclusion mask, but the base bundle's own gain ordering."""
    scores = []
    for split in splits:
        ids = list(split.evaluate)
        positives = [i for i in ids if labels[i] > 1]
        order = sorted(positives,
                       key=lambda i: (-base[str(split.seed)]['gain'][i], i))
        count = len(order)
        priorities = {**{i: 0.0 for i in ids},
                      **{i: float(count - rank) for rank, i in enumerate(order)}}
        scores.append(metric.evaluate(
            [(i, labels[i]) for i in ids],
            [(i, priorities[i]) for i in ids]).score)
    return float(np.mean(scores))


def required_auc(splits, labels, base, blend, fraction, targets):
    """Fixed-policy truth-mixing scenario, not a necessary AUC bound."""
    out = []
    for target in targets:
        weight = 0.0
        if target > 0:
            low, high = 0.0, 1.0
            for _ in range(40):
                weight = (low + high) / 2
                measured = []
                for split in splits:
                    ids = list(split.evaluate)
                    prob = {i: (weight * float(labels[i] > 1)
                                + (1 - weight) * base[str(split.seed)]['prob'][i])
                            for i in ids}
                    measured.append(auc([prob[i] for i in ids],
                                        [labels[i] > 1 for i in ids]))
                if np.mean(measured) > target:
                    high = weight
                else:
                    low = weight
        scores, aucs = [], []
        for split in splits:
            ids = list(split.evaluate)
            truth = {i: labels[i] for i in ids}
            gain = {i: (weight * (labels[i] - 1) / 4.0
                        + (1 - weight) * base[str(split.seed)]['gain'][i]) for i in ids}
            prob = {i: (weight * float(labels[i] > 1)
                        + (1 - weight) * base[str(split.seed)]['prob'][i]) for i in ids}
            result = canonical(ids, truth, gain, prob,
                               policy.Policy(blend=blend, fraction=fraction))
            scores.append(result.score)
            aucs.append(auc([prob[i] for i in ids], [labels[i] > 1 for i in ids]))
        out.append({'target_auc': target, 'truth_weight': float(weight),
                    'measured_auc': float(np.mean(aucs)),
                    'score': float(np.mean(scores))})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--predictions', type=Path,
                        default=ROOT / 'artifacts/goal3/frozen-predictions.json')
    parser.add_argument('--out', type=Path,
                        default=ROOT / 'artifacts/goal3/ceiling-analysis.json')
    args = parser.parse_args(argv)

    dataset = protocol.load_training()
    splits = protocol.ensure_splits(dataset)
    digest = protocol.manifest_digest(splits)
    if digest != 'b72343caae17201b465c01c23cb08d40080a8dc7d364526ca533fc12a02b281a':
        raise SystemExit(f'selection manifest digest changed: {digest}')
    labels = dataset.labels
    base = json.loads(Path(args.predictions).read_text(encoding='utf-8'))['splits']

    baseline = []
    for split in splits:
        ids = list(split.evaluate)
        truth = {i: labels[i] for i in ids}
        gain = {i: base[str(split.seed)]['gain'][i] for i in ids}
        prob = {i: base[str(split.seed)]['prob'][i] for i in ids}
        baseline.append(canonical(ids, truth, gain, prob,
                                  policy.Policy(blend=0.75, fraction=0.66)).score)

    payload = {
        'protocol': 'selection', 'protocol_digest': digest,
        'predictions': str(args.predictions),
        'base_policy': {'blend': 0.75, 'fraction': 0.66, 'order': 'gain'},
        'base_score': float(np.mean(baseline)),
        'exact_oracle': exact_oracle(splits, labels),
        'oracle_fraction_curve': oracle_curve(splits, labels),
        'oracle_mask_with_base_ordering': oracle_mask_only(splits, labels, base),
        'required_auc': required_auc(splits, labels, base, 0.75, 0.66,
                                     [0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92]),
        'notes': [
            'exact_oracle sweeps every selection count per split with the true '
            'label for masking and ordering: the non-deployable maximum of this '
            'metric on this label population.',
            'oracle_fraction_curve uses one fixed fraction across splits as a '
            'control; deployable policies may choose counts without pool labels.',
            'required_auc mixes the true label indicator into a measured bundle at '
            'a calibrated share; it is a scenario for the gate, not a candidate.',
            'Both reuse the unchanged 20 fixed splits; they do not change the gate.',
        ],
    }
    print(json.dumps({k: v for k, v in payload.items() if k != 'notes'}, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + '\n', encoding='utf-8')
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
