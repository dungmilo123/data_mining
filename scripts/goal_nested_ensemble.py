"""Ensemble4 with a per-fold, inner-selected selection policy.

Members (fixed equal weights, the ensemble4 recipe): frozen multi-specter kernel,
TabICL binary inclusion (+ kernel gain), TabICL five-class, fine-tuned BGE title.
For every outer fold the policy (blend x fraction, order by gain) is chosen on
that fold's grouped inner holdout (``finetune.inner_split``), using member
predictions whose models were fitted on inner-fit labels only; the frozen choice
is then applied to the outer predictions. Outer labels only score.

The fine-tuned member uses, inside each fold, the epoch that fold's inner rows
chose (as in its outer bundle); policy selection reuses those inner rows, which
is inner-only but mildly optimistic, and is disclosed in the receipt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from reading_priority.goal import finetune, policy, protocol, runner  # noqa: E402
from reading_priority.goal.cli import CANDIDATES  # noqa: E402

FRACTIONS = tuple(round(0.50 + 0.02 * k, 2) for k in range(21))  # 0.50 .. 0.90
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
CONTROL = policy.Policy(blend=0.75, fraction=0.66, order='gain')
OUTER = {
    'kernel': 'artifacts/goal3/frozen-predictions.json',
    'tabicl-binary': 'artifacts/goal3/tabicl-binary.json',
    'tabicl-five': 'artifacts/goal3/tabicl-five.json',
}
INNER = {
    'tabicl-binary': 'artifacts/goal3/tabicl-binary-inner.json',
    'tabicl-five': 'artifacts/goal3/tabicl-five-inner.json',
}
FINETUNE = 'artifacts/goal/predictions/ft-title.json'
KERNEL_INNER = ROOT / 'artifacts/goal3/kernel-inner-predictions.json'


def splits_of(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))['splits']


def kernel_inner(dataset, built):
    """Multi-specter kernel fitted on each fold's inner-fit rows (cached)."""
    if KERNEL_INNER.exists():
        return json.loads(KERNEL_INNER.read_text(encoding='utf-8'))['splits']
    candidate = CANDIDATES['multi-specter']
    bundle = runner.build_bundle(use=runner.dense_blocks(candidate))
    out = {}
    with threadpool_limits(2):
        for split in built:
            fit, evaluate = finetune.inner_split(dataset, split, 298)
            gain, prob = runner.predict_ids(candidate, bundle, fit, evaluate)
            out[str(split.seed)] = {'gain': gain, 'prob': prob}
            print(json.dumps({'kernel_inner_seed': split.seed}), flush=True)
    KERNEL_INNER.write_text(json.dumps({'candidate': 'multi-specter-inner',
                                        'splits': out}) + '\n', encoding='utf-8')
    return out


def finetune_members(built):
    payload = json.loads((ROOT / FINETUNE).read_text(encoding='utf-8'))
    outer, inner, chosen = {}, {}, {}
    for split in built:
        seed = str(split.seed)
        target = payload['splits'][seed]
        epochs = [e for e, pred in payload['all_epochs'][seed].items()
                  if pred['prob'] == target['prob'] and pred['gain'] == target['gain']]
        if len(epochs) != 1:
            raise RuntimeError(f'seed {seed}: cannot identify the outer epoch {epochs}')
        epoch = epochs[0]
        row = payload['inner'][seed][epoch]
        if set(row['gain']) != set(row['ids']) or set(row['prob']) != set(row['ids']):
            raise RuntimeError(f'seed {seed}: fine-tune inner ids/predictions differ')
        inner[seed] = {'gain': row['gain'], 'prob': row['prob']}
        outer[seed] = target
        chosen[seed] = int(epoch)
    return outer, inner, chosen


def average(members, seed, ids):
    gain = {i: float(np.mean([m[seed]['gain'][i] for m in members])) for i in ids}
    prob = {i: float(np.mean([m[seed]['prob'][i] for m in members])) for i in ids}
    return gain, prob


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    dataset = protocol.load_training()
    built = protocol.ensure_splits(dataset)
    labels = dataset.labels
    ft_outer, ft_inner, ft_epochs = finetune_members(built)
    outer = {name: splits_of(path) for name, path in OUTER.items()}
    outer['finetune'] = ft_outer
    inner = {name: splits_of(path) for name, path in INNER.items()}
    inner['kernel'] = kernel_inner(dataset, built)
    inner['finetune'] = ft_inner
    # TabICL binary inclusion is ordered by the kernel gain head (its recipe).
    for seed in inner['kernel']:
        inner['tabicl-binary'][seed]['gain'] = inner['kernel'][seed]['gain']
    names = ('kernel', 'tabicl-binary', 'tabicl-five', 'finetune')
    grid = [policy.Policy(blend=b, fraction=f, order='gain')
            for f in FRACTIONS for b in BLENDS]

    rows, control_rows, choices = [], [], {}
    for split in built:
        seed = str(split.seed)
        _, inner_eval = finetune.inner_split(dataset, split, 298)
        for name in names:
            if set(inner[name][seed]['prob']) != set(inner_eval):
                raise RuntimeError(f'{name} seed {seed}: inner ids differ from inner_split')
            if set(outer[name][seed]['prob']) != set(split.evaluate):
                raise RuntimeError(f'{name} seed {seed}: outer ids differ from the manifest')
        gain_i, prob_i = average([inner[n] for n in names], seed, inner_eval)
        inner_labels = {i: labels[i] for i in inner_eval}  # inner-fit rows of this fold only
        scored = []
        for candidate in grid:
            _, metrics = runner.score_rows('inner', gain_i, prob_i, list(inner_eval),
                                           inner_labels, candidate)
            scored.append((metrics['score'], candidate))
        best = max(score for score, _ in scored)
        chosen = next(candidate for score, candidate in scored if score == best)
        choices[seed] = {'policy': vars(chosen), 'inner_score': best}
        gain_o, prob_o = average([outer[n] for n in names], seed, split.evaluate)
        priorities, metrics = runner.score_rows('outer', gain_o, prob_o, split.evaluate,
                                                labels, chosen)
        rows.append({'seed': split.seed, **metrics, 'priorities': priorities})
        _, control = runner.score_rows('control', gain_o, prob_o, split.evaluate,
                                       labels, CONTROL)
        control_rows.append({'seed': split.seed, **control})
        print(json.dumps({'seed': split.seed, 'policy': vars(chosen),
                          'score': metrics['score'], 'control': control['score']}),
              flush=True)

    result = runner._result('ensemble4-nested-policy', rows, CONTROL)
    payload = result.summary()
    payload['policy'] = {'per_seed': choices}
    control = runner._result('ensemble4-fixed-control', control_rows, CONTROL)
    payload.update({
        'protocol': 'selection',
        'protocol_digest': protocol.manifest_digest(built),
        'members': names, 'weights': 'equal',
        'finetune_epochs': ft_epochs,
        'grid': {'fractions': list(FRACTIONS), 'blends': list(BLENDS), 'order': 'gain',
                 'ties': 'first in fraction-major, blend-minor order'},
        'control': control.summary(),
        'paired_vs_control': runner.paired(control, result),
        'disclosure': ('Policy chosen per fold on inner rows only. The fine-tune member '
                       'epoch was also chosen on those inner rows (mild optimism).'),
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({'mean': payload['mean'], 'control_mean': control.mean,
                      'q': payload['q_mean'], 'r': payload['r_mean'],
                      'selected': payload['selected_mean']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
