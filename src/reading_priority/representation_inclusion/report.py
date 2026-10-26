"""Read-only measured development report, with guarded prediction replay."""
from __future__ import annotations

from pathlib import Path

from ..data import sha256
from .comparison import compare
from .config import read_json
from .guards import cache_only
from .io import publish, write_json
from .protocol import seal


def render(comparison):
    lines = ['# Change 10 frozen-head representation comparison', '',
             'Historically reused, overlapping development folds; Private performance unknown.',
             'Singleton fixed-head and fixed-deployment streams share the same predictions.',
             'The nested selector is a distinct inner-only procedure. These are not independent successes.', '']
    for geometry in ('matched', 'general'):
        lines += [f'## {geometry}', '',
                  '| Stream | Q mean | R mean | Score mean | Score median | SD | Range | Selected |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name, summary in comparison['summaries'].items():
            item = summary[geometry]
            score = item['metrics']['score']
            lines.append(f'| {name} | {item["metrics"]["q"]["mean"]:.9f} | '
                         f'{item["metrics"]["r"]["mean"]:.9f} | {score["mean"]:.9f} | '
                         f'{score["median"]:.9f} | {score["sd"]:.9f} | {score["range"]:.9f} | 209/298 |')
        lines += ['', '| Stream − A | Mean | Median | SD | Min | Max | Positive folds | Per-fold score deltas |',
                  '|---|---:|---:|---:|---:|---:|---:|---|']
        for name, summary in comparison['summaries'].items():
            d = summary[geometry]['paired_deltas']['score']
            values = ', '.join(f'{v:+.9f}' for v in d['values'])
            lines.append(f'| {name} | {d["mean"]:+.9f} | {d["median"]:+.9f} | {d["sd"]:.9f} | '
                         f'{d["min"]:+.9f} | {d["max"]:+.9f} | {d["positive_folds"]}/5 | {values} |')
        lines += ['', 'No pooled pseudo-official score or independent-sample significance test is used.', '']
    lines += ['## Interpretation', '',
              'Only inclusion membership changes; all candidates use identical frozen KRR gains and raw-gain order.',
              'Removing/adding members compresses subsequent ranks and changes Q without learning a new ordering model.',
              'Qualification and clean reproduction remain separate required gates; this table does not authorize publication.', '']
    return '\n'.join(lines)


def main(args):
    if not args.run:
        raise ValueError('report requires --run')
    run = Path(args.run)
    with cache_only():
        comparison = compare(run)
        text = render(comparison).encode('utf-8')
        path = run / 'comparison.md'
        if path.exists():
            if path.read_bytes() != text:
                raise ValueError('immutable comparison report drift')
        else:
            publish(path, text, run)
        proof = seal({'comparison_identity': comparison['identity'], 'report_sha256': sha256(path),
                      'predictive_fits': 0, 'encodes': 0, 'network_calls': 0,
                      'subprocesses': 0, 'guard': 'all protected entry points patched to raise',
                      'passed': True})
        proof_path = run / 'comparison-replay.json'
        if proof_path.exists():
            if read_json(proof_path) != proof:
                raise ValueError('immutable report replay receipt drift')
        else:
            write_json(proof_path, proof, run)
    print(f'report: {path}; guarded replay passed')
    return 0
