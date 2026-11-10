"""Merge per-seed QLoRA runs (one worker process per fold) into one bundle.

Refuses to merge unless every seed of the protocol is present exactly once and
all parts share the protocol digest, spec, hyper-parameters and source hash.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np  # noqa: E402

from reading_priority.goal import protocol  # noqa: E402

SHARED = ('candidate', 'spec', 'hyper', 'source_sha256', 'protocol', 'protocol_digest', 'policy')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', choices=protocol.PROTOCOLS, required=True)
    parser.add_argument('--parts', type=Path, default=ROOT / 'artifacts/goal4/qwen4-lora')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    seeds = protocol.seeds_for(args.protocol)
    parts = []
    for seed in seeds:
        path = args.parts / f'{args.protocol}-{seed}.json'
        if not path.exists():
            raise SystemExit(f'missing part {path}')
        part = json.loads(path.read_text(encoding='utf-8'))
        if part['seeds'] != [seed]:
            raise SystemExit(f'{path}: expected seed {seed}, got {part["seeds"]}')
        parts.append(part)
    first = parts[0]
    for part in parts[1:]:
        for key in SHARED:
            if part[key] != first[key]:
                raise SystemExit(f'parts disagree on {key}')
    merged = {key: first[key] for key in SHARED}
    merged.update({
        'seeds': list(seeds),
        'caches': {str(p['seeds'][0]): p['cache'] for p in parts},
        'fold_digests': {k: v for p in parts for k, v in p['fold_digests'].items()},
        'wall_seconds': round(sum(p['wall_seconds'] for p in parts), 2),
        'splits': {k: v for p in parts for k, v in p['splits'].items()},
        'inner': {k: v for p in parts for k, v in p['inner'].items()},
        'all_epochs': {k: v for p in parts for k, v in p['all_epochs'].items()},
        'epochs': [row for p in parts for row in p['epochs']],
        'rows': [row for p in parts for row in p['rows']],
    })
    scores = [row['score'] for row in merged['rows']]
    merged['mean'] = float(np.mean(scores))
    for key in ('q', 'r', 'outer_auc'):
        values = [row[key] for row in merged['rows'] if row.get(key) is not None]
        if values:
            merged[f'{key}_mean'] = float(np.mean(values))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged) + '\n', encoding='utf-8')
    print(json.dumps({'out': str(args.out), 'seeds': len(seeds), 'mean': merged['mean'],
                      'epochs': [row['epoch'] for row in merged['epochs']],
                      **{k: v for k, v in merged.items() if k.endswith('_mean')}}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
