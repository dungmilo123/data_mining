"""Selection and ordering policy on top of predicted utility heads."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Policy:
    """Top-fraction mask on a blended score, ranking by predicted gain."""
    blend: float = 0.75
    fraction: float = 0.70
    order: str = 'gain'

    def __post_init__(self):
        if not 0.0 <= self.blend <= 1.0:
            raise ValueError('blend must be within [0, 1]')
        if not 0.0 < self.fraction <= 1.0:
            raise ValueError('fraction must be within (0, 1]')
        if self.order not in {'gain', 'blend'}:
            raise ValueError('order must be gain or blend')


def selection_score(gain, prob, blend):
    clipped = min(max(gain, 0.0), 1.0)
    return blend * clipped + (1.0 - blend) * prob


def apply(eval_ids, gain, prob, policy):
    """Return {id: priority}; selected rows get distinct ranks m..1, others 0."""
    ids = list(eval_ids)
    scores = {i: selection_score(gain[i], prob[i], policy.blend) for i in ids}
    ranked_mask = sorted(ids, key=lambda i: (-scores[i], i))
    count = max(1, int(round(policy.fraction * len(ids))))
    selected = ranked_mask[:count]
    if policy.order == 'gain':
        ordered = sorted(selected, key=lambda i: (-gain[i], i))
    else:
        ordered = sorted(selected, key=lambda i: (-scores[i], i))
    m = len(ordered)
    priorities = {pid: float(m - r) for r, pid in enumerate(ordered)}
    return {pid: priorities.get(pid, 0.0) for pid in ids}


def validate(priorities):
    values = list(priorities.values())
    positives = [v for v in values if v > 0]
    if len(set(positives)) != len(positives):
        raise ValueError('positive priorities are not unique')
    if not np.all(np.isfinite(values)):
        raise ValueError('priority values are not finite')
    if min(values) < 0:
        raise ValueError('negative priority value')
    return {'rows': len(values), 'selected': len(positives),
            'fraction': len(positives) / len(values)}
