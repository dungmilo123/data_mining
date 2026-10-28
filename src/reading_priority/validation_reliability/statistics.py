"""Paired descriptive summaries; no inference from overlapping holdout counts."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import itertools
import statistics

import numpy as np
from scipy.stats import kendalltau

from ..metric import evaluate
from ..splits import normalize_title
from .config import ReliabilityError


def summary(values):
    values = list(values)
    if not values or any(not np.isfinite(v) for v in values):
        raise ReliabilityError('cannot summarize empty or nonfinite observations')
    return {'n': len(values), 'mean': statistics.mean(values), 'median': statistics.median(values),
            'sample_sd': statistics.stdev(values) if len(values) > 1 else None,
            'min': min(values), 'max': max(values), 'range': max(values) - min(values),
            'positive': sum(v > 1e-12 for v in values),
            'leave_one_partition_out': [statistics.mean(values[:i] + values[i+1:]) for i in range(len(values))]
            if len(values) > 1 else []}


def family_of(identity):
    return 'test-aware' if identity.startswith('test-aware-') else ('matched' if '-matched-' in identity else 'general')


def validate_rows(rows, expected, variants):
    if len(rows) != len(expected) or {r['id'] for r in rows} != set(expected):
        raise ReliabilityError('incomplete/missing/misaligned partition evidence')
    for row in rows:
        if (len(row['ids']) != 298 or len(set(row['ids'])) != 298 or set(row['variants']) != set(variants)
                or any(set(v['priority']) != set(row['ids']) for v in row['variants'].values())):
            raise ReliabilityError('incomplete or misaligned paired model evidence')


def ranking_consistency(rows):
    variants = sorted(rows[0]['variants'])
    if len(variants) < 2:
        return {'mean_kendall_tau': None, 'reason': 'only incumbent A in A-only study', 'rankings': []}
    rankings, vectors = [], []
    for row in rows:
        order = sorted(variants, key=lambda v: (-row['variants'][v]['metrics']['score'], v))
        rankings.append(order)
        vectors.append([order.index(v) for v in variants])
    taus = [float(kendalltau(a, b).statistic) for a, b in itertools.combinations(vectors, 2)]
    counts = Counter(tuple(order) for order in rankings)
    mode = sorted(counts, key=lambda order: (-counts[order], order))[0]
    return {'mean_kendall_tau': statistics.mean(taus) if taus else None,
            'mode_ranking': list(mode), 'mode_count': counts[mode], 'rankings': rankings,
            'interpretation': 'descriptive across overlapping partitions'}


def summarize_rows(rows, expected, variants):
    validate_rows(rows, expected, variants)
    result = {}
    for family in ('test-aware', 'matched', 'general'):
        population = [r for r in rows if family_of(r['id']) == family]
        if len(population) != 5:
            raise ReliabilityError('all five folds per geometry required')
        result[family] = {}
        for variant in variants:
            metrics = {field: summary([row['variants'][variant]['metrics'][field] for row in population])
                       for field in ('q', 'r', 'score', 'n_selected', 'selection_fraction', 'n_worthwhile_recovered')}
            delta = {field: summary([row['variants'][variant]['metrics'][field]
                                     - row['variants']['A']['metrics'][field] for row in population])
                     for field in ('q', 'r', 'score')}
            result[family][variant] = {'metrics': metrics, 'paired_delta': delta}
    return {'families': result, 'ranking_consistency': ranking_consistency(rows),
            'interpretation': 'overlapping sensitivity analyses; no pooled official score or independence claim'}


def paired_bootstrap(ids, titles, truth, priorities, *, seed=20261111, replicates=2000):
    groups = {}
    for identity, title in zip(ids, titles):
        groups.setdefault(normalize_title(title), []).append(identity)
    canonical = [groups[key] for key in sorted(groups)]
    rng = np.random.default_rng(seed)
    scores = {v: [] for v in priorities}
    counts = []
    for _ in range(replicates):
        draw = rng.integers(0, len(canonical), size=len(canonical))
        selected = sorted({identity for index in draw for identity in canonical[index]})
        counts.append(len(selected))
        labels = [(i, truth[i]) for i in selected]
        for variant, priority in priorities.items():
            scores[variant].append(evaluate(labels, [(i, priority[i]) for i in selected]).score)
    intervals = {}
    for variant in priorities:
        values = np.asarray(scores[variant])
        delta = values - np.asarray(scores['A'])
        intervals[variant] = {'score_percentiles': np.percentile(values, [2.5, 97.5]).tolist(),
                              'delta_percentiles': np.percentile(delta, [2.5, 97.5]).tolist(),
                              'delta_interval_width': float(np.diff(np.percentile(delta, [2.5, 97.5]))[0])}
    return {'replicates': replicates, 'seed': seed, 'mean_resampled_n': statistics.mean(counts),
            'normalized_title_groups': len(groups), 'intervals': intervals, 'qualifying': False,
            'unit': 'normalized-title-group; union of distinct resampled papers',
            'interpretation': 'non-independent within-partition composition diagnostic, not a Private confidence interval'}
