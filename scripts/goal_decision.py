"""Round-3 decision: paired comparison against the deployed recipe on two instruments.

Recipes are weighted averages of fold-local prediction bundles (gain/prob per
outer evaluation row), scored with the fixed blend 0.75 / fraction 0.66 / order
by gain. The registered rule (experiments/goal-round3.md) is evaluated
verbatim; the 0.66 gate on selection20 is reported separately and unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np  # noqa: E402

from reading_priority.goal import policy, protocol, runner  # noqa: E402

CONTROL = policy.Policy(blend=0.75, fraction=0.66, order='gain')
G3, G4 = 'artifacts/goal3', 'artifacts/goal4'
FT = {'selection': 'artifacts/goal/predictions/ft-title.json', 'shift': f'{G4}/ft-title-shift.json'}
KERNEL = {'selection': f'{G3}/frozen-predictions.json', 'shift': f'{G4}/multi-specter-shift.json'}


def deployed_with(kernel=None, ft=None):
    """The deployed 0.75 fine-tune + 0.25 kernel recipe with members swapped."""
    kernel, ft = kernel or KERNEL, ft or FT
    return {p: [(0.75, ft[p]), (0.25, kernel[p])] for p in ('selection', 'shift')}


# Registry of round-3 recipes: {protocol: [(weight, bundle), ...]}.
RECIPES = {
    'deployed': deployed_with(),
    'kernel': {p: [(1.0, KERNEL[p])] for p in KERNEL},
    'incumbent': {'selection': [(1.0, f'{G3}/incumbent-fixed66-selection.json')],
                  'shift': [(1.0, f'{G4}/incumbent-shift.json')]},
    'ensemble4': {'selection': [(0.25, KERNEL['selection']), (0.25, f'{G3}/tabicl-binary.json'),
                                (0.25, f'{G3}/tabicl-five.json'), (0.25, FT['selection'])],
                  'shift': [(0.25, KERNEL['shift']), (0.25, f'{G4}/tabicl-binary-shift.json'),
                            (0.25, f'{G4}/tabicl-five-shift.json'), (0.25, FT['shift'])]},
}
PROTOCOLS = ('selection', 'shift')


def per_protocol(stem):
    return {p: f'{G4}/{stem}-{p}.json' for p in PROTOCOLS}


# Registered round-3 challengers (experiments/goal-round3.md).
RECIPES.update({
    '2a-shiftweight': deployed_with(kernel=per_protocol('kernel-shiftweight')),
    '2b-ensemble4-noyear': {p: [(0.25, KERNEL[p]),
                                (0.25, per_protocol('tabicl-binary-noyear')[p]),
                                (0.25, per_protocol('tabicl-five-noyear')[p]),
                                (0.25, FT[p])] for p in PROTOCOLS},
    '3a-ft-bag3': {p: [(0.25, FT[p]), (0.25, per_protocol('ft-title-s29')[p]),
                       (0.25, per_protocol('ft-title-s30')[p]), (0.25, KERNEL[p])]
                   for p in PROTOCOLS},
    '3b-ft-large': deployed_with(ft=per_protocol('ft-large')),
    '4a-selftrain': deployed_with(kernel=per_protocol('kernel-selftrain')),
    '4b-dapt': deployed_with(ft=per_protocol('ft-dapt')),
    # Round 4 (experiments/goal-round4.md): Qwen3-Embedding-4B QLoRA member.
    '5a-qwen4': deployed_with(ft=per_protocol('qwen4-lora')),
    '5b-qwen4-bge': {p: [(0.375, FT[p]), (0.375, per_protocol('qwen4-lora')[p]),
                         (0.25, KERNEL[p])] for p in PROTOCOLS},
})


def load(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))['splits']


def combine(members, built):
    bundles = [(w, load(path)) for w, path in members]
    total = sum(w for w, _ in bundles)
    out = {}
    for split in built:
        seed = str(split.seed)
        for _, b in bundles:
            if set(b[seed]['prob']) != set(split.evaluate):
                raise ValueError(f'{seed}: bundle ids differ from the manifest')
        out[seed] = {k: {i: sum(w * b[seed][k][i] for w, b in bundles) / total
                         for i in split.evaluate} for k in ('gain', 'prob')}
    return out


def score(recipe, protocol_name, dataset):
    built = protocol.ensure_splits(dataset, protocol_name)
    preds = combine(recipe[protocol_name], built)
    rows = []
    for split in built:
        seed = str(split.seed)
        priorities, metrics = runner.score_rows('x', preds[seed]['gain'], preds[seed]['prob'],
                                                split.evaluate, dataset.labels, CONTROL)
        rows.append({'seed': split.seed, **metrics, 'priorities': priorities})
    return rows, protocol.manifest_digest(built)


def paired(base, chal):
    d = np.array([c['score'] - b['score'] for b, c in zip(base, chal)])
    return {'delta': float(d.mean()), 'sd': float(d.std(ddof=1)),
            'wins': int((d > 0).sum()), 'losses': int((d < 0).sum()),
            'worst': float(d.min()), 'best': float(d.max())}


def summary(rows):
    return {k: float(np.mean([r[key] for r in rows]))
            for k, key in (('mean', 'score'), ('q', 'q'), ('r', 'r'), ('selected', 'fraction'))}


def decide(challenger, baseline='deployed', protocols=('selection', 'shift')):
    dataset = protocol.load_training()
    out = {'challenger': challenger, 'baseline': baseline, 'protocols': {}}
    for name in protocols:
        base, digest = score(RECIPES[baseline], name, dataset)
        chal, _ = score(RECIPES[challenger], name, dataset)
        out['protocols'][name] = {'digest': digest, 'baseline': summary(base),
                                  'challenger': summary(chal), 'paired': paired(base, chal),
                                  'rows': [{k: v for k, v in r.items() if k != 'priorities'}
                                           for r in chal]}
        if name == 'selection':
            out['gate_receipt_rows'] = chal
    p = out['protocols']
    if set(protocols) == {'selection', 'shift'}:
        sel, sh = p['selection']['paired'], p['shift']['paired']
        out['rule'] = {
            'selection': sel['delta'] >= 0.010 and sel['wins'] >= 14,
            'shift': sh['delta'] >= 0.010 and sh['wins'] >= 14,
            'mean_delta': (sel['delta'] + sh['delta']) / 2,
        }
        out['rule']['combined'] = out['rule']['mean_delta'] >= 0.015
        out['rule']['accepted'] = all(out['rule'][k] for k in ('selection', 'shift', 'combined'))
    if 'selection' in p:
        out['gate'] = {'threshold': 0.66, 'selection_mean': p['selection']['challenger']['mean'],
                       'passed': p['selection']['challenger']['mean'] >= 0.66}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--challenger', required=True)
    parser.add_argument('--baseline', default='deployed')
    parser.add_argument('--protocols', default='selection,shift')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    result = decide(args.challenger, args.baseline, tuple(args.protocols.split(',')))
    rows = result.pop('gate_receipt_rows', None)
    printable = {k: v for k, v in result.items() if k != 'protocols'}
    printable['protocols'] = {k: {kk: vv for kk, vv in v.items() if kk != 'rows'}
                              for k, v in result['protocols'].items()}
    print(json.dumps(printable, indent=1))
    if args.out:
        if rows is not None:
            # gate-compatible receipt: per-fold priorities allow canonical re-scoring
            result['rows'] = rows
            result['mean'] = result['gate']['selection_mean']
            result['protocol_digest'] = result['protocols']['selection']['digest']
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
