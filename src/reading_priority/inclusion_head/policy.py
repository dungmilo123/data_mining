"""Exact frozen selection policy: .75*clip(gain,0,1)+.25*p, ceiling 70%, raw-gain order."""
from __future__ import annotations

from fractions import Fraction
import math

from ..metric import evaluate
from .config import POLICY, POLICY_ID, InclusionError


def _gain_map(ids, gain):
    if isinstance(gain, dict):
        values = {identity: float(gain[identity]) for identity in ids}
    else:
        values = dict(zip(ids, (float(value) for value in gain)))
    if set(values) != set(ids):
        raise InclusionError('gain IDs do not match prediction IDs')
    return values


def _probability_map(ids, probability):
    if isinstance(probability, dict):
        values = {identity: float(probability[identity]) for identity in ids}
    else:
        values = dict(zip(ids, (float(value) for value in probability)))
    if set(values) != set(ids):
        raise InclusionError('probability IDs do not match prediction IDs')
    for identity, value in values.items():
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise InclusionError(f'invalid inclusion probability for {identity!r}')
    return values


def scores(ids, gain, probability):
    ids = tuple(ids)
    gains = _gain_map(ids, gain)
    probabilities = _probability_map(ids, probability)
    alpha = float(POLICY['gain_weight'])
    return {identity: alpha * min(1.0, max(0.0, gains[identity]))
            + (1.0 - alpha) * probabilities[identity] for identity in ids}


def count(ids):
    n = len(ids)
    fraction = Fraction(POLICY['fraction'])
    return -(-(fraction.numerator * n) // fraction.denominator)


def apply(ids, gain, probability):
    ids = tuple(ids)
    if len(ids) != len(set(ids)):
        raise InclusionError('duplicate prediction IDs')
    gains = _gain_map(ids, gain)
    values = scores(ids, gain, probability)
    k = count(ids)
    chosen = set(sorted(ids, key=lambda identity: (-values[identity], identity))[:k])
    selected = sorted(chosen, key=lambda identity: (-gains[identity], identity))
    priority = {identity: 0 for identity in ids}
    priority.update({identity: len(selected) - rank for rank, identity in enumerate(selected)})
    return {
        'policy_id': POLICY_ID, 'policy': dict(POLICY),
        'selected_ids': selected, 'priority': priority,
        'n_selected': len(selected),
        'selection_fraction': len(selected) / len(ids) if ids else 0.0,
        'selection_scores': values,
    }


def metrics(ids, gain, probability, truth):
    result = apply(ids, gain, probability)
    return {'metrics': evaluate(truth.items(), result['priority'].items()).__dict__,
            'selected_ids': result['selected_ids'], 'priority': result['priority']}
