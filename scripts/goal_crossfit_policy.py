"""Cross-fitted selection policy for the frozen multi-specter kernel.

Hypothesis: the earlier nested policy search lost (0.61560 vs fixed 0.61869)
because one 298-row inner holdout is too noisy to rank ~100 policies. Here,
inside every outer fold, five grouped folds over all of ``split.fit`` give
out-of-fold kernel predictions for the whole fitting pool (~2,196 rows). Each
policy (fraction x blend, order by gain) is scored on the same ``DRAWS``
venue-quota 298-row subsamples of that OOF pool, matching the outer set size
and composition; the best mean picks the fold's policy, which is then applied
to the unchanged outer predictions (``frozen-predictions.json``).

Outer labels only score. Fitting labels feed the OOF models and policy choice.
OOF models fit on ~80% of ``split.fit``; that size mismatch is disclosed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from reading_priority import metric, splits as split_module  # noqa: E402
from reading_priority.goal import policy, protocol, runner  # noqa: E402
from reading_priority.goal.cli import CANDIDATES  # noqa: E402

FOLDS = 5
DRAWS = 100
FRACTIONS = tuple(round(0.50 + 0.02 * k, 2) for k in range(21))  # 0.50 .. 0.90
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
CONTROL = policy.Policy(blend=0.75, fraction=0.66, order='gain')
OUTER = ROOT / 'artifacts/goal3/frozen-predictions.json'
CACHE = ROOT / 'artifacts/goal3/crossfit-oof'


def grouped_folds(dataset, split):
    """Whole normalized-title groups of split.fit dealt into FOLDS parts."""
    fit_set = set(split.fit)
    groups = list(split_module.title_groups(
        [p for p in dataset.papers if p.id in fit_set]).values())
    order = np.random.default_rng(20261106 + split.seed).permutation(len(groups))
    parts = [[] for _ in range(FOLDS)]
    for k, g in enumerate(order):
        parts[k % FOLDS].extend(p.id for p in groups[g])
    return parts


def oof_predictions(dataset, bundle, split, candidate):
    path = CACHE / f'{split.seed}.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    parts = grouped_folds(dataset, split)
    gain, prob = {}, {}
    for k in range(FOLDS):
        rest = tuple(i for j in range(FOLDS) if j != k for i in parts[j])
        g, p = runner.predict_ids(candidate, bundle, rest, tuple(parts[k]))
        gain.update(g)
        prob.update(p)
    if set(gain) != set(split.fit):
        raise RuntimeError(f'seed {split.seed}: OOF ids differ from split.fit')
    row = {'seed': split.seed, 'gain': gain, 'prob': prob}
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row), encoding='utf-8')
    os.replace(tmp, path)
    return row


def draws(bundle, fit_ids, seed):
    """Venue-quota 298-row subsamples of the fitting pool (same for every policy)."""
    rng = np.random.default_rng(20261107 + seed)
    by_venue = {}
    for i in sorted(fit_ids):
        by_venue.setdefault(bundle.venue[i], []).append(i)
    out = []
    for _ in range(DRAWS):
        sample = []
        for venue, quota in protocol.QUOTAS.items():
            if quota:
                sample.extend(rng.choice(by_venue[venue], size=quota, replace=False).tolist())
        out.append(sample)
    return out


def score(ids, gain, prob, labels, chosen):
    priorities = policy.apply(ids, gain, prob, chosen)
    return metric.evaluate([(i, labels[i]) for i in ids],
                           [(i, priorities[i]) for i in ids])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    dataset = protocol.load_training()
    built = protocol.ensure_splits(dataset)
    labels = dataset.labels
    candidate = CANDIDATES['multi-specter']
    bundle = runner.build_bundle(use=runner.dense_blocks(candidate))
    outer = json.loads(OUTER.read_text(encoding='utf-8'))['splits']
    grid = [policy.Policy(blend=b, fraction=f, order='gain')
            for f in FRACTIONS for b in BLENDS]
    rows, control_rows, choices = [], [], {}
    with threadpool_limits(2):
        for split in built:
            started = time.monotonic()
            oof = oof_predictions(dataset, bundle, split, candidate)
            samples = draws(bundle, split.fit, split.seed)
            means = []
            for chosen in grid:
                means.append(float(np.mean([score(s, oof['gain'], oof['prob'], labels,
                                                  chosen).score for s in samples])))
            best = int(np.argmax(means))  # first best in fraction-major order
            chosen = grid[best]
            control_index = grid.index(CONTROL)
            seed = str(split.seed)
            if set(outer[seed]['prob']) != set(split.evaluate):
                raise RuntimeError(f'seed {seed}: outer ids differ from the manifest')
            priorities, metrics = runner.score_rows('crossfit', outer[seed]['gain'],
                                                    outer[seed]['prob'], split.evaluate,
                                                    labels, chosen)
            rows.append({'seed': split.seed, **metrics, 'priorities': priorities})
            _, control = runner.score_rows('control', outer[seed]['gain'],
                                           outer[seed]['prob'], split.evaluate,
                                           labels, CONTROL)
            control_rows.append({'seed': split.seed, **control})
            choices[seed] = {'policy': vars(chosen), 'oof_score': means[best],
                             'oof_control_score': means[control_index],
                             'seconds': time.monotonic() - started}
            print(json.dumps({'seed': split.seed, 'policy': vars(chosen),
                              'oof': round(means[best], 5),
                              'oof_control': round(means[control_index], 5),
                              'score': round(metrics['score'], 5),
                              'control': round(control['score'], 5)}), flush=True)
    result = runner._result('multi-specter-crossfit-policy', rows, CONTROL)
    control = runner._result('multi-specter-fixed-control', control_rows, CONTROL)
    payload = result.summary()
    payload.update({
        'protocol': 'selection', 'protocol_digest': protocol.manifest_digest(built),
        'policy': {'per_seed': choices},
        'grid': {'fractions': list(FRACTIONS), 'blends': list(BLENDS), 'order': 'gain',
                 'ties': 'first in fraction-major, blend-minor order'},
        'oof': {'folds': FOLDS, 'draws': DRAWS, 'quotas': protocol.QUOTAS,
                'grouping': 'normalized-title groups, rng 20261106+seed',
                'draw_rng': '20261107+seed'},
        'source_sha256': __import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest(),
        'control': control.summary(),
        'paired_vs_control': runner.paired(control, result),
        'disclosure': ('Policy chosen per fold from out-of-fold predictions of models '
                       'fitted on ~80% of that fold\'s fitting rows; outer labels only score.'),
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({'mean': payload['mean'], 'control_mean': control.mean,
                      'q': payload['q_mean'], 'r': payload['r_mean'],
                      'selected': payload['selected_mean'],
                      'paired': payload['paired_vs_control']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
