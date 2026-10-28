"""Reporting-only calibration, ordering, selection, strata and oracle bounds."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
from scipy.stats import rankdata

from ..diagnostics import oracle_selection
from ..inclusion_head.diagnostics import (brier_score, calibration_line, log_loss,
                                         precision_recall_f1, reliability, roc_auc)
from ..metric import evaluate
from ..validation_reliability.config import VENUES, ReliabilityError


def rate(numerator, denominator):
    return {'value': numerator / denominator if denominator else None,
            'numerator': int(numerator), 'denominator': int(denominator),
            'reason': None if denominator else 'zero qualifying denominator'}


def errors(ids, truth, priority):
    selected = {i for i in ids if priority[i] > 0}
    worthwhile = {i for i in ids if truth[i] > 1}
    high = {i for i in ids if truth[i] in (4, 5)}
    return {'n': len(ids), 'selected': len(selected),
            'worthwhile_recall': rate(len(selected & worthwhile), len(worthwhile)),
            'high_value_recall': rate(len(selected & high), len(high)),
            'high_value_false_exclusion': rate(len(high - selected), len(high)),
            'rating1_false_inclusions': sum(truth[i] == 1 for i in selected),
            'false_exclusions': {str(y): sum(truth[i] == y and i not in selected for i in ids)
                                 for y in range(2, 6)}}


def spearman(scores, gains):
    scores, gains = np.asarray(scores), np.asarray(gains)
    if len(scores) < 2 or np.ptp(scores) == 0 or np.ptp(gains) == 0:
        return {'value': None, 'n': len(scores), 'reason': 'fewer than two rows or constant scores/targets'}
    return {'value': float(np.corrcoef(rankdata(scores, method='average'),
                                      rankdata(gains, method='average'))[0, 1]),
            'n': len(scores), 'reason': None}


def pairwise_accuracy(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels)
    left, right = np.triu_indices(len(scores), k=1)
    different = labels[left] != labels[right]
    left, right = left[different], right[different]
    target = np.sign(labels[left] - labels[right])
    prediction = np.sign(scores[left] - scores[right])
    correct, ties = int((prediction == target).sum()), int((prediction == 0).sum())
    return {'value': (correct + .5 * ties) / len(left) if len(left) else None,
            'distinct_label_pairs': len(left), 'prediction_ties': ties,
            'excluded_label_ties': int(len(different) - different.sum()),
            'reason': None if len(left) else 'no distinct-label pair'}


def calibration(scores, observed, ids):
    scores, observed = np.asarray(scores, dtype=float), np.asarray(observed, dtype=float)
    if not len(scores):
        return {'n': 0, 'reason': 'empty calibration population', 'bins': []}
    order = sorted(range(len(scores)), key=lambda i: (scores[i], ids[i]))
    bins = []
    for index, members in enumerate(np.array_split(np.asarray(order, dtype=int), 10)):
        bins.append({'bin': index, 'n': len(members),
                     'mean_predicted': float(scores[members].mean()) if len(members) else None,
                     'mean_observed': float(observed[members].mean()) if len(members) else None})
    residual = observed - scores
    if len(scores) < 2 or np.ptp(scores) == 0:
        line = {'slope': None, 'intercept': None, 'reason': 'fewer than two rows or constant predictor'}
    else:
        slope, intercept = np.linalg.lstsq(np.column_stack([scores, np.ones(len(scores))]), observed, rcond=None)[0]
        line = {'slope': float(slope), 'intercept': float(intercept), 'reason': None}
    return {'n': len(scores), 'bins': bins, 'line': line, 'mae': float(np.abs(residual).mean()),
            'rmse': float(np.sqrt(np.square(residual).mean())), 'mean_residual': float(residual.mean()),
            'bin_rule': 'ten equal-count score/lexical-ID bins; score ties may span bins'}


def strata_for(ids, papers, shift):
    regions = dict(zip(shift['development_ids'] + shift['test_ids'], shift['semantic']['clusters']))
    cuts = np.quantile(list(shift['weights'].values()), [1 / 3, 2 / 3])
    support = {i: int(np.searchsorted(cuts, shift['weights'][i], side='right')) for i in ids}
    return {'venue': {v: [i for i in ids if papers[i].venue == v] for v in VENUES},
            'cluster': {str(k): [i for i in ids if regions[i] == k] for k in range(8)},
            'support_tercile': {str(k): [i for i in ids if support[i] == k] for k in range(3)}}


def evaluate_variant(ids, truth, result, papers, shift):
    return {**result, 'metrics': asdict(evaluate([(i, truth[i]) for i in ids], list(result['priority'].items()))),
            'errors': errors(ids, truth, result['priority']),
            'strata': {kind: {name: errors(members, truth, result['priority']) for name, members in groups.items()}
                       for kind, groups in strata_for(ids, papers, shift).items()}}


def diagnose_row(row):
    ids, truth = row['ids'], row['truth']
    labels = np.asarray([truth[i] for i in ids])
    gain = (labels - 1.0) / 4.0
    positive = labels > 1
    values = {key: np.asarray(row[key], dtype=float) for key in ('g', 'c', 'e')}
    p = np.asarray(row['p'])
    inclusion = {'roc_auc': roc_auc(positive.astype(int), p),
                 'roc_auc_reason': None if len(set(positive)) == 2 else 'single-class labels',
                 'log_loss': log_loss(positive.astype(int), p), 'brier': brier_score(positive.astype(int), p),
                 'reliability': reliability(positive.astype(int), p),
                 'line': calibration_line(positive.astype(int), p),
                 'threshold': precision_recall_f1(positive.astype(int), p, .5)}
    calibration_rows = {name: {'all': calibration(score, gain, ids),
                               'positive_only': calibration(score[positive], gain[positive],
                                                            [i for i, use in zip(ids, positive) if use]),
                               'primary_population': 'positive-only' if name == 'c' else 'all'}
                        for name, score in values.items()}
    ordering = {name: {'positive_only_spearman': spearman(score[positive], gain[positive]),
                      'pairwise_accuracy': pairwise_accuracy(score, labels)} for name, score in values.items()}
    a, b1, b2 = [row['variants'][v]['selected_ids'] for v in ('A', 'B1', 'B2')]
    selected_a, selected_b2 = set(a), set(b2)
    common = selected_a & selected_b2
    if selected_a != set(b1) or [i for i in a if i in common] != [i for i in b2 if i in common]:
        raise ReliabilityError('diagnostic found broken ablation isolation')
    rank_changes = [{'id': i, 'A_rank': a.index(i) + 1, 'B1_rank': b1.index(i) + 1,
                     'change': a.index(i) - b1.index(i)} for i in sorted(selected_a)]
    fixed_mask = {'rank_spearman': spearman([a.index(i) for i in a], [b1.index(i) for i in a]),
                  'rank_changes': rank_changes, 'mask_identical': True}
    fixed_order = {'added': sorted(selected_b2 - selected_a), 'removed': sorted(selected_a - selected_b2),
                   'jaccard': len(common) / len(selected_a | selected_b2), 'common_order_identical': True}
    oracle_order = {}
    for variant, result in row['variants'].items():
        selected = set(result['selected_ids'])
        order = sorted(selected, key=lambda i: (-truth[i], i))
        priority = {i: 0 for i in ids}
        priority.update({i: len(order) - r for r, i in enumerate(order)})
        oracle_order[variant] = asdict(evaluate(list(truth.items()), list(priority.items())))
    oracle_selection_rows = {}
    for name in ('g', 'e'):
        lookup = dict(zip(ids, values[name]))
        order = sorted(ids, key=lambda i: (-lookup[i], i))
        oracle = oracle_selection(order, truth, ids)
        oracle_selection_rows[name] = {k: v for k, v in oracle.items() if k != 'resource'}
    residual_strata = {}
    for kind, groups in row['variants']['A']['strata'].items():
        # Membership is reconstructed from the saved diagnostic strata IDs below.
        residual_strata[kind] = {}
        for group, error in groups.items():
            members = row['stratum_ids'][kind][group]
            indices = [ids.index(i) for i in members]
            residual_strata[kind][group] = {
                name: {'n': len(indices), 'mean_residual': float((gain[indices] - score[indices]).mean()) if indices else None,
                       'reason': None if indices else 'empty stratum'} for name, score in values.items()}
    examples = {}
    for variant, result in row['variants'].items():
        selected = set(result['selected_ids'])
        examples[variant] = {'false_inclusions': sorted(i for i in selected if truth[i] == 1)[:3],
                             'false_exclusions': sorted(i for i in ids if i not in selected and truth[i] > 1)[:3],
                             'high_value_exclusions': sorted(i for i in ids if i not in selected and truth[i] >= 4)[:3]}
    return {'id': row['id'], 'inclusion': inclusion, 'gain_calibration': calibration_rows,
            'ordering': ordering, 'fixed_mask_B1_vs_A': fixed_mask, 'fixed_order_B2_vs_A': fixed_order,
            'residual_strata': residual_strata, 'examples': examples,
            'oracles': {'deployable': False, 'qualifying': False, 'fixed_mask_order': oracle_order,
                        'fixed_order_selection': oracle_selection_rows},
            'qualifying': False, 'interpretation': 'diagnostics cannot promote or tune a model'}
