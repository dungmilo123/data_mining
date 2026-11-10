"""Fixed offline evaluation protocol for goal-mode model search.

Twenty 298-paper holdouts with the observable test venue mix, grouped titles
kept intact, seed 42 base. Splits are built from public training metadata only;
labels never enter split construction. The canonical metric lives in
``reading_priority.metric`` and is verified against an independent reference by
the shared metric tests in ``tests/``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from reading_priority import data, splits

SIZE = 298
QUOTAS = {'cav': 109, 'lics': 94, 'kr': 76, 'lpnmr': 19, 'iclp': 0}
BASE_SEED = 42
REPEATS = 20
SEEDS = tuple(BASE_SEED + i for i in range(REPEATS))
CONFIRMATION_BASE = 62
CONFIRMATION_SEEDS = tuple(CONFIRMATION_BASE + i for i in range(REPEATS))
ROOT = data.ROOT
CACHE = ROOT / 'artifacts' / 'goal'
MODEL_DIR = Path(__file__).resolve().parents[1]


def venv_python(project):
    """Interpreter of a side runtime's virtualenv (POSIX or Windows layout)."""
    windows = project / '.venv' / 'Scripts' / 'python.exe'
    return windows if windows.exists() else project / '.venv' / 'bin' / 'python'


@dataclass(frozen=True)
class Split:
    seed: int
    fit: tuple[str, ...]
    evaluate: tuple[str, ...]


def load_training():
    dataset = data.load_papers(data.INPUTS['train.csv'], training=True)
    return dataset


def build_splits(dataset, seeds=SEEDS):
    assigned = []
    for seed in seeds:
        fit, evaluate = splits.assign(dataset.papers, SIZE, seed, quotas=QUOTAS)
        assigned.append(Split(seed, tuple(fit), tuple(evaluate)))
    return tuple(assigned)


def verify_splits(dataset, built):
    """Structural checks: quotas, group integrity, disjointness, full coverage."""
    groups = splits.title_groups(dataset.papers)
    owner = {p.id: key for key, group in groups.items() for p in group}
    venue = {p.id: p.venue for p in dataset.papers}
    all_ids = {p.id for p in dataset.papers}
    report = []
    for split in built:
        fit, evaluate = set(split.fit), set(split.evaluate)
        if fit & evaluate:
            raise ValueError(f'seed {split.seed}: fit/evaluate overlap')
        if fit | evaluate != all_ids:
            raise ValueError(f'seed {split.seed}: union is not the full population')
        if len(evaluate) != SIZE:
            raise ValueError(f'seed {split.seed}: evaluation size {len(evaluate)}')
        counts = {}
        for pid in evaluate:
            counts[venue[pid]] = counts.get(venue[pid], 0) + 1
        expected = {v: n for v, n in QUOTAS.items() if n}
        if counts != expected:
            raise ValueError(f'seed {split.seed}: venue counts {counts} != {expected}')
        leaked = {owner[pid] for pid in evaluate} & {owner[pid] for pid in fit}
        if leaked:
            raise ValueError(f'seed {split.seed}: title groups span both sides: {sorted(leaked)[:3]}')
        report.append({'seed': split.seed, 'size': len(evaluate), 'quotas': counts,
                       'group_count': len({owner[pid] for pid in evaluate})})
    return report


def manifest_digest(built):
    payload = [[s.seed, list(s.fit), list(s.evaluate)] for s in built]
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def manifest_path(protocol_name='selection'):
    if protocol_name == 'selection':
        return CACHE / 'splits.json'
    if protocol_name == 'confirmation':
        return CACHE / 'confirmation-splits.json'
    raise ValueError(f'unknown protocol {protocol_name!r}')


def save_manifest(built, path=None):
    path = Path(manifest_path() if path is None else path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'version': 1, 'size': SIZE, 'quotas': QUOTAS, 'seeds': list(SEEDS),
               'digest': manifest_digest(built),
               'splits': [{'seed': s.seed, 'fit': list(s.fit), 'evaluate': list(s.evaluate)}
                          for s in built]}
    path.write_text(json.dumps(payload, indent=1) + '\n', encoding='utf-8')
    return path


def load_manifest(dataset, path=None):
    path = Path(manifest_path() if path is None else path)
    payload = json.loads(path.read_text(encoding='utf-8'))
    built = tuple(Split(entry['seed'], tuple(entry['fit']), tuple(entry['evaluate']))
                  for entry in payload['splits'])
    if payload['digest'] != manifest_digest(built):
        raise ValueError('split manifest digest mismatch')
    verify_splits(dataset, built)
    return built


def ensure_splits(dataset, protocol_name='selection'):
    path = manifest_path(protocol_name)
    seeds = SEEDS if protocol_name == 'selection' else CONFIRMATION_SEEDS
    if path.exists():
        return load_manifest(dataset, path)
    built = build_splits(dataset, seeds=seeds)
    verify_splits(dataset, built)
    save_manifest(built, path)
    return built
