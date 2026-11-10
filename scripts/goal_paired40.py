"""Paired 40-split comparison (selection seeds 42-61 + confirmation 62-81).

Every candidate is re-scored from its own saved fold-local prediction bundle with
one fixed policy (blend 0.75, fraction 0.66, order by gain), so the only thing
that differs between rows is the model. The confirmation partitions have been
viewed by earlier rounds; they are a second draw of the same paper population,
not an independent holdout, so the 40-split count is a robustness check and not
40 independent trials.

Nominal deployable recipes built from two bundles (the 0.75/0.25 fine-tune
blend) are composed here from the same fixed weight; no weight is refit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from reading_priority import metric  # noqa: E402
from reading_priority.goal import policy, protocol  # noqa: E402

CHOSEN = policy.Policy(blend=0.75, fraction=0.66, order='gain')
BUNDLES = {
    'incumbent': ('artifacts/goal3/incumbent-fixed66-selection.json',
                  'artifacts/goal3/incumbent-fixed66-confirmation.json'),
    'multi-specter': ('artifacts/goal3/frozen-predictions.json',
                      'artifacts/goal3/frozen-confirmation-predictions.json'),
    'tabicl-binary': ('artifacts/goal3/tabicl-binary.json',
                      'artifacts/goal3/tabicl-binary-confirmation.json'),
    'tabicl-five': ('artifacts/goal3/tabicl-five.json',
                    'artifacts/goal3/tabicl-five-confirmation.json'),
    'ft-title': ('artifacts/goal/predictions/ft-title.json',
                 'artifacts/goal/predictions/ft-title-confirmation.json'),
}
ENSEMBLES = {
    'ensemble4': ('artifacts/goal3/ensemble4-raw-selection.json',
                  'artifacts/goal3/ensemble4-raw-confirmation.json'),
}


def score_bundle(path, labels):
    splits = json.loads(Path(path).read_text(encoding='utf-8'))['splits']
    out = {}
    for seed, payload in splits.items():
        ids = sorted(payload['prob'])
        priorities = policy.apply(ids, payload['gain'], payload['prob'], CHOSEN)
        result = metric.evaluate([(i, labels[i]) for i in ids],
                                 [(i, priorities[i]) for i in ids])
        out[int(seed)] = {'score': result.score, 'q': result.q, 'r': result.r}
    return out


def score_run(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    return {int(row['seed']): {'score': row['score'], 'q': row['q'], 'r': row['r']}
            for row in payload['rows']}


def blend(first, second, weight, labels):
    """``weight`` on ``second``; both bundles must share a pool and seed set."""
    a = json.loads(Path(first).read_text(encoding='utf-8'))['splits']
    b = json.loads(Path(second).read_text(encoding='utf-8'))['splits']
    out = {}
    for seed in a:
        ids = sorted(a[seed]['prob'])
        gain = {i: weight * b[seed]['gain'][i] + (1 - weight) * a[seed]['gain'][i]
                for i in ids}
        prob = {i: weight * b[seed]['prob'][i] + (1 - weight) * a[seed]['prob'][i]
                for i in ids}
        priorities = policy.apply(ids, gain, prob, CHOSEN)
        result = metric.evaluate([(i, labels[i]) for i in ids],
                                 [(i, priorities[i]) for i in ids])
        out[int(seed)] = {'score': result.score, 'q': result.q, 'r': result.r}
    return out


def paired(table, base, challenger, seeds):
    delta = np.array([table[challenger][s]['score'] - table[base][s]['score']
                      for s in seeds])
    selection = delta[np.array(seeds) < 62]
    confirmation = delta[np.array(seeds) >= 62]
    t = delta.mean() / (delta.std(ddof=1) / np.sqrt(len(delta)))
    return {'base': base, 'challenger': challenger,
            'base_mean': float(np.mean([table[base][s]['score'] for s in seeds])),
            'challenger_mean': float(np.mean([table[challenger][s]['score'] for s in seeds])),
            'delta': float(delta.mean()), 'sd': float(delta.std(ddof=1)),
            't': float(t), 'wins': int((delta > 0).sum()), 'splits': len(delta),
            'selection_delta': float(selection.mean()),
            'selection_wins': int((selection > 0).sum()),
            'confirmation_delta': float(confirmation.mean()),
            'confirmation_wins': int((confirmation > 0).sum()),
            'worst': float(delta.min()), 'best': float(delta.max())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path,
                        default=ROOT / 'artifacts' / 'goal3' / 'paired40.json')
    args = parser.parse_args(argv)

    labels = protocol.load_training().labels
    table = {}
    for name, (selection, confirmation) in BUNDLES.items():
        table[name] = {**score_bundle(selection, labels),
                       **score_bundle(confirmation, labels)}
    for name, (selection, confirmation) in ENSEMBLES.items():
        table[name] = {**score_run(selection), **score_run(confirmation)}
    table['deployed-recipe'] = {
        **blend('artifacts/goal3/frozen-predictions.json',
                'artifacts/goal/predictions/ft-title.json', 0.75, labels),
        **blend('artifacts/goal3/frozen-confirmation-predictions.json',
                'artifacts/goal/predictions/ft-title-confirmation.json', 0.75, labels)}
    seeds = sorted(table['tabicl-binary'])
    for name, rows in table.items():
        if sorted(rows) != seeds:
            raise SystemExit(f'{name}: seed set differs')

    names = sorted(table)
    pairs = [paired(table, base, challenger, seeds)
             for base in names for challenger in names if base != challenger]
    payload = {
        'policy': vars(CHOSEN),
        'seeds': seeds,
        'selection_seeds': [s for s in seeds if s < 62],
        'confirmation_seeds': [s for s in seeds if s >= 62],
        'means': {name: float(np.mean([table[name][s]['score'] for s in seeds]))
                  for name in names},
        'pairs': pairs,
        'table': {name: {str(s): table[name][s] for s in seeds} for name in names},
        'notes': [
            'Confirmation partitions were viewed by earlier rounds; the 40 splits '
            'are two draws of one 2,494-paper population, not independent trials.',
            'Public leaderboard observations in the log: deployed-recipe 0.66989, '
            'ensemble4 0.65353 (user-reported). They are not a calibration '
            'measurement and are not used to fit or select here.',
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + '\n', encoding='utf-8')

    header = f'{"challenger":18s} {"base":18s} {"wins":>6s} {"delta":>9s} {"t":>7s}'
    print(header)
    for row in pairs:
        print(f'{row["challenger"]:18s} {row["base"]:18s} '
              f'{row["wins"]:>3d}/40 {row["delta"]:+9.5f} {row["t"]:+7.2f}')
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
