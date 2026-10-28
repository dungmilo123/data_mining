"""A/B1/B2/B3 isolation with integer priorities and lexical ID ties."""
from __future__ import annotations

from decimal import Decimal, ROUND_CEILING

import numpy as np

from ..validation_reliability.config import ReliabilityError


def apply(ids, g, p, c=None, variant='A'):
    ids = tuple(ids)
    p = np.asarray(p, dtype=np.float64)
    if (not ids or len(set(ids)) != len(ids) or p.shape != (len(ids),)
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
            or any(not isinstance(i, str) or not i for i in ids)):
        raise ReliabilityError('policy requires unique text IDs and aligned finite probabilities')
    if variant not in ('A', 'B1', 'B2', 'B3'):
        raise ReliabilityError('undeclared policy variant')
    if g is not None:
        g = np.asarray(g, dtype=np.float64)
        if g.shape != p.shape or not np.isfinite(g).all():
            raise ReliabilityError('raw gain alignment/nonfinite policy input')
    if variant != 'B3' and g is None:
        raise ReliabilityError('A/B1/B2 require raw unconditional gain')
    e = None
    if variant != 'A':
        c = np.asarray(c, dtype=np.float64)
        if c.shape != p.shape or not np.isfinite(c).all():
            raise ReliabilityError('conditional gain alignment/nonfinite policy input')
        e = p * np.clip(c, 0.0, 1.0)
    selection_gain = g if variant in ('A', 'B1') else e
    ordering_gain = g if variant in ('A', 'B2') else e
    selection = .75 * np.clip(selection_gain, 0.0, 1.0) + .25 * p
    count = int((Decimal('0.70') * len(ids)).to_integral_value(rounding=ROUND_CEILING))
    selected = sorted(range(len(ids)), key=lambda i: (-float(selection[i]), ids[i]))[:count]
    order = sorted(selected, key=lambda i: (-float(ordering_gain[i]), ids[i]))
    priority = {identity: 0 for identity in ids}
    priority.update((ids[index], count - rank) for rank, index in enumerate(order))
    return {'selected_ids': [ids[i] for i in order], 'priority': priority,
            'n_selected': count, 'variant': variant}


def ablations(ids, g, p, c):
    outputs = {variant: apply(ids, g, p, c, variant) for variant in ('A', 'B1', 'B2', 'B3')}
    a, b1, b2, b3 = (outputs[v]['selected_ids'] for v in ('A', 'B1', 'B2', 'B3'))
    common = set(a) & set(b2)
    if (set(a) != set(b1) or set(b2) != set(b3)
            or [i for i in a if i in common] != [i for i in b2 if i in common]):
        raise ReliabilityError('hard ablation mask/order isolation invariant failed')
    return outputs
