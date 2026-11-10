"""Fixed offline evaluation protocol for goal-mode model search.

Twenty 298-paper holdouts with the observable test venue mix, grouped titles
kept intact, seed 42 base. Splits are built from public training metadata only;
labels never enter split construction. The canonical metric lives in
``reading_priority.metric`` and is verified against an independent reference by
``scripts/foundation.py verify-evaluator``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .. import data, splits

SIZE = 298
QUOTAS = {'cav': 109, 'lics': 94, 'kr': 76, 'lpnmr': 19, 'iclp': 0}
BASE_SEED = 42
REPEATS = 20
SEEDS = tuple(BASE_SEED + i for i in range(REPEATS))
CONFIRMATION_BASE = 62
CONFIRMATION_SEEDS = tuple(CONFIRMATION_BASE + i for i in range(REPEATS))
# Test-like protocol: same venue totals, years drawn in proportion to the
# visible test metadata (no labels). Registered 2026-11-06 before any score.
SHIFT_BASE = 100
SHIFT_SEEDS = tuple(SHIFT_BASE + i for i in range(REPEATS))
PROTOCOLS = ('selection', 'confirmation', 'shift')
ROOT = data.ROOT
CACHE = ROOT / 'artifacts' / 'goal'


@dataclass(frozen=True)
class Split:
    seed: int
    fit: tuple[str, ...]
    evaluate: tuple[str, ...]


def load_training():
    dataset = data.load_papers(data.INPUTS['train.csv'], training=True)
    return dataset


def _cell(venue, year):
    return f'{venue}|{year}'


def shift_quotas():
    """Venue x year quotas proportional to the visible test pool's metadata.

    Each venue keeps its fixed ``QUOTAS`` total; its years share it by largest
    remainder (ties: earlier year first). Only test venue/year are read.
    """
    test = data.load_papers(data.INPUTS['test_formatted.csv'])
    counts = Counter((p.venue, p.year) for p in test.papers)
    quotas = {}
    for venue, total in sorted(QUOTAS.items()):
        if not total:
            continue
        cells = sorted((year, n) for (v, year), n in counts.items() if v == venue)
        mass = sum(n for _, n in cells)
        exact = {year: total * n / mass for year, n in cells}
        share = {year: int(x) for year, x in exact.items()}
        left = total - sum(share.values())
        for year in sorted(exact, key=lambda y: (-(exact[y] - share[y]), y))[:left]:
            share[year] += 1
        quotas.update({_cell(venue, year): n for year, n in share.items() if n})
    return quotas


def seeds_for(protocol_name):
    return {'selection': SEEDS, 'confirmation': CONFIRMATION_SEEDS,
            'shift': SHIFT_SEEDS}[protocol_name]


def build_splits(dataset, seeds=SEEDS, protocol_name='selection'):
    assigned = []
    if protocol_name == 'shift':
        # assign() stratifies on .venue; a venue|year proxy stratifies on cells.
        papers = tuple(dataclasses.replace(p, venue=_cell(p.venue, p.year))
                       for p in dataset.papers)
        quotas = shift_quotas()
    else:
        papers, quotas = dataset.papers, QUOTAS
    for seed in seeds:
        fit, evaluate = splits.assign(papers, SIZE, seed, quotas=quotas)
        assigned.append(Split(seed, tuple(fit), tuple(evaluate)))
    return tuple(assigned)


def verify_splits(dataset, built, protocol_name='selection'):
    """Structural checks: quotas, group integrity, disjointness, full coverage."""
    cells = shift_quotas() if protocol_name == 'shift' else None
    groups = splits.title_groups(dataset.papers)
    owner = {p.id: key for key, group in groups.items() for p in group}
    venue = {p.id: p.venue for p in dataset.papers}
    year = {p.id: p.year for p in dataset.papers}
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
        if cells is not None:
            observed = Counter(_cell(venue[pid], year[pid]) for pid in evaluate)
            if observed != Counter(cells):
                raise ValueError(f'seed {split.seed}: venue|year counts differ from shift quotas')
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
    if protocol_name == 'shift':
        return CACHE / 'shift-splits.json'
    raise ValueError(f'unknown protocol {protocol_name!r}')


def save_manifest(built, path=None, protocol_name='selection'):
    path = Path(manifest_path(protocol_name) if path is None else path)
    path.parent.mkdir(parents=True, exist_ok=True)
    quotas = shift_quotas() if protocol_name == 'shift' else QUOTAS
    payload = {'version': 1, 'protocol': protocol_name, 'size': SIZE, 'quotas': quotas,
               'seeds': [s.seed for s in built],
               'digest': manifest_digest(built),
               'splits': [{'seed': s.seed, 'fit': list(s.fit), 'evaluate': list(s.evaluate)}
                          for s in built]}
    path.write_text(json.dumps(payload, indent=1) + '\n', encoding='utf-8')
    return path


def load_manifest(dataset, path=None, protocol_name='selection'):
    path = Path(manifest_path(protocol_name) if path is None else path)
    payload = json.loads(path.read_text(encoding='utf-8'))
    built = tuple(Split(entry['seed'], tuple(entry['fit']), tuple(entry['evaluate']))
                  for entry in payload['splits'])
    if payload['digest'] != manifest_digest(built):
        raise ValueError('split manifest digest mismatch')
    verify_splits(dataset, built, protocol_name)
    return built


def ensure_splits(dataset, protocol_name='selection'):
    path = manifest_path(protocol_name)
    if path.exists():
        return load_manifest(dataset, path, protocol_name)
    built = build_splits(dataset, seeds=seeds_for(protocol_name), protocol_name=protocol_name)
    verify_splits(dataset, built, protocol_name)
    save_manifest(built, path, protocol_name)
    return built
