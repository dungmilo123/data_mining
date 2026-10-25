"""Pure masks on genuine dual-head outputs; no fitting, encoding or truth lookup."""
from __future__ import annotations

from decimal import Decimal, ROUND_CEILING
import math

from ..metric import evaluate
from ..semantic_models import validate_bundle
from ..splits import fingerprint
from .config import REFERENCE_ID, SelectionError, policy_registry


REGISTRY = {p['id']: p for p in policy_registry()}


def policy(identity):
    try:
        return dict(REGISTRY[identity])
    except (KeyError, TypeError) as exc:
        raise SelectionError(f'undeclared policy {identity!r}') from exc


def scores(bundle, definition):
    validate_bundle(bundle)
    if bundle.expected_gain is None or bundle.p_positive is None:
        raise SelectionError('genuine dual-head gain/inclusion outputs required')
    if (bundle.info['inclusion'].get('estimator') != 'LogisticRegression'
            or bundle.info['inclusion'].get('target') != '1[Label>1]'
            or bundle.info.get('representation') != 'bge'):
        raise SelectionError('genuine BGE classifier probabilities required; regression is not probability')
    score = definition['score']
    if score == 'raw-gain':
        return dict(zip(bundle.ids, bundle.expected_gain))
    if score == 'inclusion':
        return dict(zip(bundle.ids, bundle.p_positive))
    a = float(definition['gain_weight'])
    return {i: a * min(1.0, max(0.0, g)) + (1 - a) * p
            for i, g, p in zip(bundle.ids, bundle.expected_gain, bundle.p_positive)}


def count(bundle, definition):
    n = len(bundle.ids)
    if definition['kind'] == 'fixed':
        return int((Decimal(definition['fraction']) * n).to_integral_value(rounding=ROUND_CEILING))
    probabilities = dict(zip(bundle.ids, bundle.p_positive))
    mass = math.fsum(probabilities[i] for i in sorted(bundle.ids))
    return min(n, max(0, math.ceil(float(definition['multiplier']) * mass)))


def select_count(bundle, values, k):
    if type(k) is not int or not 0 <= k <= len(bundle.ids):
        raise SelectionError('invalid selection count')
    chosen = set(sorted(bundle.ids, key=lambda i: (-values[i], i))[:k])
    gain = dict(zip(bundle.ids, bundle.expected_gain))
    selected = sorted(chosen, key=lambda i: (-gain[i], i))
    priorities = {i: 0 for i in bundle.ids}
    priorities.update({i: len(selected) - rank for rank, i in enumerate(selected)})
    return {'selected_ids': selected, 'priority': priorities, 'n_selected': k,
            'selection_fraction': k / len(bundle.ids) if bundle.ids else 0.0}


def apply(bundle, identity):
    definition = policy(identity)
    values = scores(bundle, definition)
    result = select_count(bundle, values, count(bundle, definition))
    result['policy'] = definition
    result['policy_identity'] = fingerprint(definition)
    return result


def diagnostics(bundle, truth):
    """Conditional best prefix fixes selection score and raw-gain reading order."""
    definition = policy(REFERENCE_ID)
    values = scores(bundle, definition)
    rows = []
    for k in range(len(bundle.ids) + 1):
        selected = select_count(bundle, values, k)
        metrics = evaluate(truth.items(), selected['priority'].items()).__dict__
        rows.append({'k': k, 'metrics': metrics})
    best = max(rows, key=lambda row: (row['metrics']['score'], row['k']))
    all_selected = select_count(bundle, values, len(bundle.ids))
    return {'eligible': False, 'oracle': {'qualification': 'conditional nondeployable cutoff oracle',
                                         'best': best, 'prefixes': rows},
            'all_selected': evaluate(truth.items(), all_selected['priority'].items()).__dict__}


def controlled_sweep(bundle, truth):
    """One deduplicated sweep with explicit F and equal-count S contrasts."""
    rows = {}
    for identity in REGISTRY:
        result = apply(bundle, identity)
        rows[identity] = {'policy': result['policy'],
                          'metrics': evaluate(truth.items(), result['priority'].items()).__dict__,
                          'selected_ids': result['selected_ids']}
    incumbent = rows[REFERENCE_ID]['metrics']
    for row in rows.values():
        definition = row['policy']
        row['delta_vs_incumbent'] = {m: row['metrics'][m] - incumbent[m] for m in ('q', 'r', 'score')}
        if definition['kind'] == 'fixed':
            baseline = rows[f'fixed:blend-0.75:{definition["fraction"]}']['metrics']
            row['equal_count_score_delta'] = {m: row['metrics'][m] - baseline[m] for m in ('q', 'r', 'score')}
    return rows
