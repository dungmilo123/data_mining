"""Classification, calibration and selected-set diagnostics; reporting only."""
from __future__ import annotations

from collections import Counter
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from ..metric import evaluate
from .policy import apply


def _binary(ids, truth):
    return np.asarray([int(truth[identity] > 1) for identity in ids], dtype=np.int64)


def _checked(probabilities, labels):
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 1 or p.shape != y.shape or not len(p):
        raise ValueError('invalid probability/label arrays')
    if not np.isfinite(p).all() or not ((0.0 <= p) & (p <= 1.0)).all():
        raise ValueError('probabilities must be finite in [0,1]')
    if set(np.unique(y)) - {0, 1}:
        raise ValueError('labels must be binary')
    return p, y


def _rank_checked(scores, labels):
    p = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 1 or p.shape != y.shape or not len(p):
        raise ValueError('invalid score/label arrays')
    if not np.isfinite(p).all():
        raise ValueError('scores must be finite')
    if set(np.unique(y)) - {0, 1}:
        raise ValueError('labels must be binary')
    return p, y


def precision_recall_f1(labels, probabilities, threshold=0.5):
    _, y = _checked(probabilities, labels)
    p = np.asarray(probabilities, dtype=np.float64)
    predicted = p >= float(threshold)
    tp = int(((predicted == 1) & (y == 1)).sum())
    fp = int(((predicted == 1) & (y == 0)).sum())
    fn = int(((predicted == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'threshold': float(threshold), 'tp': tp, 'fp': fp, 'fn': fn,
            'precision': precision, 'recall': recall, 'f1': f1}


def roc_auc(labels, probabilities):
    p, y = _rank_checked(probabilities, labels)
    positives, negatives = int((y == 1).sum()), int((y == 0).sum())
    if not positives or not negatives:
        return None
    order = np.argsort(p, kind='mergesort')
    sorted_p = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    start = 0
    while start < len(p):
        end = start + 1
        while end < len(p) and sorted_p[end] == sorted_p[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    rank_sum = ranks[y == 1].sum()
    return float((rank_sum - positives * (positives + 1) / 2.0)
                 / (positives * negatives))


def average_precision(labels, probabilities):
    p, y = _rank_checked(probabilities, labels)
    positives = int((y == 1).sum())
    if not positives:
        return None
    order = np.argsort(-p, kind='mergesort')
    sorted_p, sorted_y = p[order], y[order]
    tp = fp = 0
    previous_recall = 0.0
    result = 0.0
    start = 0
    while start < len(sorted_p):
        end = start + 1
        while end < len(sorted_p) and sorted_p[end] == sorted_p[start]:
            end += 1
        tp += int(sorted_y[start:end].sum())
        fp += int((end - start) - sorted_y[start:end].sum())
        recall = tp / positives
        precision = tp / (tp + fp) if tp + fp else 0.0
        result += (recall - previous_recall) * precision
        previous_recall = recall
        start = end
    return float(result)


def log_loss(labels, probabilities):
    p, y = _checked(probabilities, labels)
    p = np.clip(p, 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_score(labels, probabilities):
    p, y = _checked(probabilities, labels)
    return float(np.mean((p - y) ** 2))


def calibration_line(labels, probabilities):
    """Diagnostic logistic recalibration of logit(p); never used for selection."""
    p, y = _checked(probabilities, labels)
    if set(np.unique(y)) != {0, 1}:
        return {'slope': None, 'intercept': None, 'reason': 'single-class labels'}
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    x = logit(p)
    if float(np.ptp(x)) == 0.0:
        return {'slope': None, 'intercept': None, 'reason': 'constant probabilities'}

    def objective(theta):
        a, b = theta
        z = a * x + b
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    result = minimize(objective, np.array([1.0, 0.0]), method='BFGS',
                      options={'maxiter': 10000, 'gtol': 1e-10})
    if not result.success or not np.isfinite(result.x).all():
        result = minimize(objective, np.array([1.0, 0.0]), method='L-BFGS-B',
                          bounds=[(-100.0, 100.0), (-100.0, 100.0)],
                          options={'maxiter': 10000, 'ftol': 1e-15, 'gtol': 1e-12})
    if not result.success or not np.isfinite(result.x).all():
        return {'slope': None, 'intercept': None, 'reason': str(result.message)}
    return {'slope': float(result.x[0]), 'intercept': float(result.x[1]),
            'reason': None}


def reliability(labels, probabilities, bins=10):
    p, y = _checked(probabilities, labels)
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    rows = []
    ece = 0.0
    for index in range(bins):
        members = indices == index
        n = int(members.sum())
        if not n:
            rows.append({'bin': index, 'lower': float(edges[index]),
                         'upper': float(edges[index + 1]), 'n': 0,
                         'mean_probability': None, 'observed_rate': None,
                         'gap': None})
            continue
        mean_p = float(p[members].mean())
        observed = float(y[members].mean())
        gap = abs(mean_p - observed)
        ece += n / len(p) * gap
        rows.append({'bin': index, 'lower': float(edges[index]),
                     'upper': float(edges[index + 1]), 'n': n,
                     'mean_probability': mean_p, 'observed_rate': observed,
                     'gap': gap})
    return {'bins': bins, 'rows': rows, 'ece': float(ece)}


def rank_equivalent(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape or len(left) < 2:
        return False
    left_order = np.argsort(-left, kind='mergesort')
    right_order = np.argsort(-right, kind='mergesort')
    return bool(np.array_equal(left_order, right_order))


def classification(ids, truth, probability, raw, raw_kind):
    y = _binary(ids, truth)
    p = np.asarray(probability, dtype=np.float64)
    r = np.asarray(raw, dtype=np.float64)
    line = calibration_line(y, p)
    reliability_document = reliability(y, p)
    return {
        'n': len(ids), 'positives': int(y.sum()), 'prevalence': float(y.mean()),
        'precision_recall_f1': precision_recall_f1(y, p),
        'roc_auc': roc_auc(y, p), 'pr_auc': average_precision(y, p),
        'log_loss': log_loss(y, p), 'brier': brier_score(y, p),
        'calibration_slope': line['slope'], 'calibration_intercept': line['intercept'],
        'calibration_reason': line['reason'],
        'ece': reliability_document['ece'], 'reliability': reliability_document,
        'raw_kind': raw_kind,
        'raw_roc_auc': roc_auc(y, r),
        'raw_pr_auc': average_precision(y, r),
        'raw_rank_equivalent': rank_equivalent(r, p),
        'raw_log_loss': log_loss(y, r) if raw_kind == 'probability' else None,
        'raw_brier': brier_score(y, r) if raw_kind == 'probability' else None,
    }


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def selection(ids, selected, incumbent_selected, truth, records):
    selected = list(selected)
    incumbent = list(incumbent_selected)
    selected_set, incumbent_set = set(selected), set(incumbent)
    by_rating = Counter(truth[identity] for identity in ids)
    included = Counter(truth[identity] for identity in selected)
    excluded = Counter(truth[identity] for identity in ids if identity not in selected_set)
    weights = {identity: 1.0 / math.log2(rank + 2)
               for rank, identity in enumerate(selected)}
    denominator = math.fsum(weights.values())
    venues = {}
    for venue in sorted({records[identity].venue for identity in ids}):
        members = [identity for identity in ids if records[identity].venue == venue]
        worthwhile = sum(truth[identity] > 1 for identity in members)
        recovered = sum(truth[identity] > 1 and identity in selected_set for identity in members)
        high = sum(truth[identity] in (4, 5) for identity in members)
        high_excluded = sum(truth[identity] in (4, 5) and identity not in selected_set
                            for identity in members)
        venues[venue] = {
            'n': len(members), 'worthwhile': worthwhile, 'recovered': recovered,
            'recall': _rate(recovered, worthwhile), 'high_value': high,
            'high_value_excluded': high_excluded,
            'high_value_exclusion_rate': _rate(high_excluded, high),
            'rating1_included': sum(truth[identity] == 1 and identity in selected_set
                                    for identity in members),
            'global_q_contribution': _rate(math.fsum(
                weights[identity] * (truth[identity] - 1) / 4
                for identity in members if identity in selected_set), denominator) or 0.0,
        }

    def examples(members, limit=10):
        ordered = sorted(members, key=lambda identity: (
            records[identity].venue not in ('cav', 'lics'), identity))[:limit]
        return [{'id': identity, 'title': records[identity].title,
                 'venue': records[identity].venue, 'label': truth[identity]}
                for identity in ordered]

    additions = sorted(selected_set - incumbent_set)
    removals = sorted(incumbent_set - selected_set)
    union = selected_set | incumbent_set
    return {
        'rating_counts': {str(key): value for key, value in sorted(by_rating.items())},
        'rating1_included': included[1],
        'rating1_inclusion_rate': _rate(included[1], by_rating[1]),
        'false_exclusions': {str(rating): excluded[rating] for rating in range(2, 6)},
        'false_exclusion_rates': {str(rating): _rate(excluded[rating], by_rating[rating])
                                  for rating in range(2, 6)},
        'high_value_exclusion_rate': _rate(excluded[4] + excluded[5],
                                           by_rating[4] + by_rating[5]),
        'overlap': {'intersection': len(selected_set & incumbent_set),
                    'union': len(union),
                    'jaccard': _rate(len(selected_set & incumbent_set), len(union))
                    or (1.0 if not union else 0.0),
                    'additions': additions, 'removals': removals,
                    'boundary_changes': len(additions) + len(removals)},
        'error_ids': {
            'rating1_included': sorted(identity for identity in selected_set
                                       if truth[identity] == 1),
            **{f'rating{rating}_excluded': sorted(
                identity for identity in ids
                if identity not in selected_set and truth[identity] == rating)
               for rating in range(2, 6)},
            'rating45_excluded': sorted(identity for identity in ids
                                        if identity not in selected_set
                                        and truth[identity] in (4, 5)),
        },
        'venues': venues,
        'examples': {
            'false_additions': examples(identity for identity in additions
                                        if truth[identity] == 1),
            'false_removals': examples(identity for identity in removals
                                       if truth[identity] > 1),
            'high_value_exclusions': examples(
                identity for identity in ids if identity not in selected_set
                and truth[identity] in (4, 5)),
        },
    }


def paper_effect(ids, gain, probability, truth, paper_id):
    """Local Q/R/score effect of toggling one paper in the fixed policy mask."""
    ids = tuple(ids)
    baseline = apply(ids, gain, probability)
    selected = list(baseline['selected_ids'])
    if paper_id in selected:
        changed = [identity for identity in selected if identity != paper_id]
        action = 'remove'
    else:
        changed = sorted([*selected, paper_id],
                         key=lambda identity: (-float(gain[identity]), identity))
        action = 'add'
    priorities = {identity: 0 for identity in ids}
    priorities.update({identity: len(changed) - rank
                       for rank, identity in enumerate(changed)})
    before = evaluate(truth.items(), baseline['priority'].items()).__dict__
    after = evaluate(truth.items(), priorities.items()).__dict__
    return {'action': action, 'q_effect': after['q'] - before['q'],
            'r_effect': after['r'] - before['r'],
            'score_effect': after['score'] - before['score']}


def example_details(ids, truth, gain, probability, raw, raw_kind, selected,
                    incumbent_selected, records, paper_id):
    selected_set = set(selected)
    return {
        'id': paper_id, 'title': records[paper_id].title,
        'venue': records[paper_id].venue, 'label': truth[paper_id],
        'gain': float(gain[paper_id]), 'raw_score': float(raw[paper_id]),
        'raw_kind': raw_kind, 'calibrated_probability': float(probability[paper_id]),
        'selected_by_incumbent': paper_id in set(incumbent_selected),
        'selected_by_candidate': paper_id in selected_set,
        **paper_effect(ids, gain, probability, truth, paper_id),
    }
