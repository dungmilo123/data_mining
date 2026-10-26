"""Declared diagnostic metrics; diagnostic recalibration never feeds prediction."""
from __future__ import annotations

import numpy as np

from ..inclusion_head.diagnostics import classification as accepted_classification
from ..splits import fingerprint
from .config import RepresentationError


def classify(ids, truth, probability):
    ids = tuple(ids)
    if len(ids) != len(set(ids)) or set(ids) != set(truth):
        raise RepresentationError('classification diagnostics require exact aligned reporting truth')
    before = fingerprint(list(probability))
    result = accepted_classification(ids, truth, probability, probability, 'probability')
    positive, negative = result['positives'], result['n'] - result['positives']
    result['undefined_reasons'] = {
        'roc_auc': None if positive and negative else 'single-class reporting labels',
        'pr_auc': None if positive else 'no positive reporting labels',
        'calibration': result['calibration_reason'],
    }
    confusion = result['precision_recall_f1']
    result['zero_division_conventions'] = {
        'precision': '0 when no predicted positives', 'recall': '0 when no actual positives',
        'f1': '0 when precision + recall is zero'}
    result['pr_auc_definition'] = 'average precision: sum of recall increments times tied-group precision'
    result['log_loss_clip'] = 1e-15
    result['calibration_role'] = 'reporting-only logit recalibration; never cached as candidate probabilities'
    values = np.asarray(probability, dtype=np.float64)
    result['probability_distribution'] = {
        'mean': float(values.mean()), 'sd_population': float(values.std()),
        'quantiles': {str(q): float(np.quantile(values, q)) for q in (0, .1, .25, .5, .75, .9, 1)}}
    if fingerprint(list(probability)) != before:
        raise RepresentationError('diagnostic calibration changed native probabilities')
    result['input_probability_identity'] = before
    return result
