"""Isolated source-faithful historical selection and priority policy.

This is deliberately not an option on the existing ceiling/probability
selectors.  It preserves the source arithmetic order, half-up count rounding,
lexical string-ID ties, raw-rating reading order and linspace priorities.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


class SelectionError(ValueError):
    """Invalid historical rating/inclusion selection input."""


@dataclass(frozen=True)
class HistoricalSelection:
    policy_family: str
    params: dict
    selected_ids: tuple[str, ...]
    priority: dict[str, float]
    n_selected: int
    selection_fraction: float
    gate: dict[str, float]
    order_field: str = 'raw_rating'


def _ids(ids):
    if isinstance(ids, (str, bytes)) or not isinstance(ids, (list, tuple, np.ndarray)):
        raise SelectionError('IDs must be a sequence of strings')
    values = tuple(ids.tolist() if isinstance(ids, np.ndarray) else ids)
    if any(not isinstance(identity, str) or not identity.strip() for identity in values):
        raise SelectionError('IDs must be nonempty strings')
    if len(values) != len(set(values)):
        raise SelectionError('duplicate IDs are not allowed')
    return values


def _scores(values, name, rows):
    if isinstance(values, (str, bytes)) or not isinstance(
            values, (list, tuple, np.ndarray)):
        raise SelectionError(f'{name} must be a numeric sequence')
    array = np.asarray(values)
    if array.shape != (rows,):
        raise SelectionError(f'{name} length differs from IDs')
    if array.dtype == bool:
        raise SelectionError(f'{name} must not be boolean')
    try:
        array = array.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise SelectionError(f'{name} must be numeric') from exc
    if not np.isfinite(array).all():
        raise SelectionError(f'{name} must contain finite values')
    return array


def _count(n, keep):
    if isinstance(keep, bool) or not isinstance(keep, (int, float)) \
            or not math.isfinite(float(keep)) or not 0.0 <= float(keep) <= 1.0:
        raise SelectionError('keep fraction must be finite in [0,1]')
    return int(np.floor(n * float(keep) + 0.5))


def historical_fixed(ids, rating, inclusion, *, keep=0.65, gain_weight=0.8):
    """Exact source selection: unbounded gate score, half-up count, lexical ties."""
    ids = _ids(ids)
    rating = _scores(rating, 'rating', len(ids))
    inclusion = _scores(inclusion, 'inclusion', len(ids))
    if isinstance(gain_weight, bool) or not isinstance(gain_weight, (int, float)) \
            or not math.isfinite(float(gain_weight)) or not 0.0 <= float(gain_weight) <= 1.0:
        raise SelectionError('gain weight must be finite in [0,1]')
    gain_weight = float(gain_weight)
    n = len(ids)
    m = _count(n, keep)
    if n == 0:
        return HistoricalSelection(
            'historical-fixed',
            {'gain_weight': gain_weight, 'inclusion_weight': 1.0 - gain_weight,
             'keep': float(keep)},
            (), {}, 0, 0.0, {})
    # Source order: gain_weight*(rating-1)/4 + (1-gain_weight)*inclusion.
    gate = gain_weight * (rating - 1.0) / 4.0 + (1.0 - gain_weight) * inclusion
    id_array = np.asarray(ids, dtype=str)
    selected = np.lexsort((id_array, -gate))[:m]
    selected = selected[np.lexsort((id_array[selected], -rating[selected]))]
    priorities = np.zeros(n, dtype=np.float64)
    priorities[selected] = np.linspace(10.0, 1.0, m)
    ordered = tuple(ids[int(index)] for index in selected)
    return HistoricalSelection(
        'historical-fixed',
        {'gain_weight': gain_weight, 'inclusion_weight': 1.0 - gain_weight,
         'keep': float(keep)},
        ordered,
        {identity: float(value) for identity, value in zip(ids, priorities)},
        m, m / n, {identity: float(value) for identity, value in zip(ids, gate)})


def apply_historical_fixed(prediction, *, keep=0.65, gain_weight=0.8):
    """Validate a historical prediction record before selection arithmetic."""
    from .predictions import PredictionError
    try:
        prediction.validate()
    except PredictionError as exc:
        raise SelectionError(str(exc)) from exc
    return historical_fixed(prediction.ids, prediction.rating, prediction.inclusion,
                            keep=keep, gain_weight=gain_weight)


def policy_parameters(config):
    return {'keep': config['policy']['keep'],
            'gain_weight': config['policy']['gain_weight']}
