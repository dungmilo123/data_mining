"""Blocked within-space cosine diagnostics; no projection or probe fitting."""
from __future__ import annotations

import math

import numpy as np

from ..splits import normalize_title
from .config import RepresentationError


def check_features(matrix, ids):
    if (not isinstance(matrix, np.ndarray) or matrix.ndim != 2 or matrix.shape[0] != len(ids)
            or matrix.dtype != np.float64 or len(set(ids)) != len(ids)
            or not np.isfinite(matrix).all()
            or np.any(np.abs(np.linalg.norm(matrix, axis=1) - 1) > 1e-12)):
        raise RepresentationError('geometry requires aligned, normalized float64 features')


def class_similarity(matrix, ids, labels, titles, *, block_size=128):
    ids = tuple(ids)
    check_features(matrix, ids)
    if set(labels) != set(ids) or block_size < 1:
        raise RepresentationError('class geometry requires training-complement truth only')
    positive = np.array([labels[i] > 1 for i in ids])
    groups = np.array([normalize_title(titles[i]) for i in ids], dtype=object)
    totals = {name: [0, 0.0, 0.0] for name in ('positive_positive', 'negative_negative', 'between')}
    for start in range(0, len(ids), block_size):
        stop = min(start + block_size, len(ids))
        cosine = matrix[start:stop] @ matrix.T
        eligible = ((np.arange(start, stop)[:, None] < np.arange(len(ids))[None, :])
                    & (groups[start:stop, None] != groups[None, :]))
        pp = positive[start:stop, None] & positive[None, :]
        nn = ~positive[start:stop, None] & ~positive[None, :]
        for name, mask in [('positive_positive', pp), ('negative_negative', nn),
                           ('between', ~(pp | nn))]:
            values = cosine[eligible & mask]
            totals[name][0] += int(values.size)
            totals[name][1] += float(values.sum())
            totals[name][2] += float(np.square(values).sum())
    pairs = {}
    for name, (n, total, squares) in totals.items():
        mean = total / n if n else None
        pairs[name] = {'n_pairs': n, 'mean': mean,
                       'variance_population': max(0.0, squares / n - mean**2) if n else None,
                       'reason': None if n else 'no eligible distinct-title-group pairs'}
    if any(row['n_pairs'] == 0 for row in pairs.values()):
        within = separation = standardized = None
        reason = 'one or more required class-pair populations are absent'
    else:
        within = (pairs['positive_positive']['mean'] + pairs['negative_negative']['mean']) / 2
        separation = within - pairs['between']['mean']
        scale = math.sqrt(sum(row['variance_population'] for row in pairs.values()) / 3)
        standardized = separation / scale if scale > 0 else None
        reason = None if scale > 0 else 'zero mean pairwise variance'
    return {'pairs': pairs, 'within_equal_class_mean': within,
            'separation': separation, 'standardized_separation': standardized,
            'undefined_reason': reason, 'n_training_appearances': len(ids),
            'n_unique_title_groups': len(set(groups)), 'pair_definition':
            'unordered distinct paper pairs, excluding same normalized-title group; population variance'}


def neighborhood(train, query, train_ids, query_ids, training_truth, query_truth, titles, venues, *, k=10):
    train_ids, query_ids = tuple(train_ids), tuple(query_ids)
    check_features(train, train_ids)
    check_features(query, query_ids)
    if train.shape[1] != query.shape[1] or k != 10:
        raise RepresentationError('neighbors require the same representation and predeclared k=10')
    if set(training_truth) != set(train_ids) or set(query_truth) != set(query_ids):
        raise RepresentationError('neighbor truth populations must match their declared boundary')
    train_groups = np.array([normalize_title(titles[i]) for i in train_ids], dtype=object)
    lexical = np.array(train_ids)
    positive = np.array([training_truth[i] > 1 for i in train_ids])
    rows = []
    for start in range(0, len(query_ids), 64):
        cosine = query[start:start + 64] @ train.T
        for offset, identity in enumerate(query_ids[start:start + 64]):
            group = normalize_title(titles[identity])
            eligible = (train_groups != group) & (lexical != identity)
            positions = np.flatnonzero(eligible)
            order = np.lexsort((lexical[positions], -cosine[offset, positions]))
            selected = positions[order[:k]]
            n = len(selected)
            fraction = float(positive[selected].mean()) if n else None
            rows.append({'id': identity, 'venue': venues[identity], 'positive_query': query_truth[identity] > 1,
                         'neighbor_ids': [train_ids[p] for p in selected], 'n_neighbors': n,
                         'positive_neighbor_fraction': fraction,
                         'reason': None if n == k else 'fewer than k eligible training neighbors'})
    summaries = {}
    for venue in ['overall', *sorted({venues[i] for i in query_ids})]:
        members = [r for r in rows if r['positive_query'] and (venue == 'overall' or r['venue'] == venue)]
        valid = [r['positive_neighbor_fraction'] for r in members if r['n_neighbors']]
        summaries[venue] = {'n_positive_queries': len(members), 'n_valid_queries': len(valid),
                            'positive_query_purity': sum(valid) / len(valid) if valid else None,
                            'reason': None if valid else 'no positive queries with eligible neighbors'}
    return {'k': k, 'ties': 'string-id-ascending', 'same_title_group_excluded': True,
            'rows': rows, 'summaries': summaries}
