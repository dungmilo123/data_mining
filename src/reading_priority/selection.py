"""Pure inclusion/ordering policies over ID-aligned saved utilities.

Nothing here fits a model or reads labels. Selection and reading order are
separate operations: the inclusion mask comes from the requested policy while
the default reading order is expected gain when available, otherwise
P(Label>1). Equal ordering utilities break by ascending string ID. Priorities
are encoded as distinct positive integers in reading order with zero for every
exclusion, so negative Ridge gains never become negative priorities.

Semantic Ridge/KRR/SVR dual-head IDs additionally support the first four
policies. An optional ID-aligned bounded blend_gain mapping affects blended
selection only; absent that input all classical behavior remains unchanged.
Semantic adapters declare clip(raw_gain,0,1) and only interior alphas .25/.5/.75;
the raw expected_gain field always determines their final reading order.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

UTILITY_FIELDS = ('p_positive', 'expected_gain')
POLICY_ORDER = ('all', 'top-gain', 'top-probability', 'top-blend',
                'probability-threshold')
POLICY_MODELS = {
    'all': frozenset({'binary-logistic', 'gain-ridge', 'multiclass-logistic'}),
    'top-gain': frozenset({'gain-ridge', 'multiclass-logistic'}),
    'top-probability': frozenset({'binary-logistic', 'multiclass-logistic'}),
    'top-blend': frozenset({'multiclass-logistic'}),
    'probability-threshold': frozenset({'binary-logistic', 'multiclass-logistic'}),
}
SEMANTIC_BUNDLES = frozenset({'semantic-ridge', 'semantic-kernel-ridge', 'semantic-svr'})
for _policy in ('all', 'top-gain', 'top-probability', 'top-blend'):
    POLICY_MODELS[_policy] = POLICY_MODELS[_policy] | SEMANTIC_BUNDLES


class PolicyError(ValueError):
    """Invalid, incompatible or ambiguous policy input."""


@dataclass(frozen=True)
class PolicyResult:
    policy_family: str
    config_id: str
    params: dict
    selected_ids: tuple[str, ...]
    priority: dict[str, int]
    selection_fraction: float
    order_field: str
    blend_gain_transform: str | None = None

    @property
    def selected_set(self):
        return frozenset(self.selected_ids)


def _fraction(value, name):
    if isinstance(value, bool) or value is None:
        raise PolicyError(f'{name} must be a number in [0,1]')
    if isinstance(value, Fraction):
        result = value
    elif isinstance(value, str):
        try:
            result = Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise PolicyError(f'invalid {name}: {value!r}') from exc
    elif isinstance(value, int):
        result = Fraction(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise PolicyError(f'{name} must be finite')
        result = Fraction(str(value))
    else:
        raise PolicyError(f'{name} must be a number in [0,1]')
    if result < 0 or result > 1:
        raise PolicyError(f'{name} outside [0,1]: {value!r}')
    return result


def _unit_number(value, name):
    return float(_fraction(value, name))


def _checked_ids(ids):
    if not isinstance(ids, (list, tuple)):
        raise PolicyError('ids must be a list or tuple')
    result = tuple(ids)
    for identity in result:
        if not isinstance(identity, str) or not identity.strip():
            raise PolicyError('ids must be nonempty strings')
    if len(result) != len(set(result)):
        duplicates = sorted(identity for identity in set(result)
                            if result.count(identity) > 1)
        raise PolicyError(f'duplicate ids: {duplicates[:10]}')
    return result


def _checked_utilities(utilities, ids):
    if not isinstance(utilities, dict):
        raise PolicyError('utilities must be a mapping of field -> id -> value')
    unknown = set(utilities) - set(UTILITY_FIELDS)
    if unknown:
        raise PolicyError(f'unknown utility fields: {sorted(unknown)}')
    identity_set = set(ids)
    result = {}
    for field, mapping in utilities.items():
        if not isinstance(mapping, dict):
            raise PolicyError(f'{field} utilities must be a mapping')
        if set(mapping) != identity_set:
            missing = sorted(identity_set - set(mapping))
            extra = sorted(set(mapping) - identity_set)
            raise PolicyError(f'{field} utility identities mismatch: '
                              f'missing={missing[:10]}, extra={extra[:10]}')
        checked = {}
        for identity, value in mapping.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise PolicyError(f'{field} value for {identity!r} is not numeric')
            value = float(value)
            if not math.isfinite(value):
                raise PolicyError(f'{field} value for {identity!r} is nonfinite')
            if field == 'p_positive' and not 0.0 <= value <= 1.0:
                raise PolicyError(f'p_positive for {identity!r} outside [0,1]')
            checked[identity] = value
        result[field] = checked
    if not result:
        raise PolicyError('no utilities supplied')
    return result


def default_order_field(utilities):
    if 'expected_gain' in utilities:
        return 'expected_gain'
    if 'p_positive' in utilities:
        return 'p_positive'
    raise PolicyError('no ordering utility available')


def _order_checked(ids, mapped, field):
    if field not in mapped:
        raise PolicyError(f'missing ordering utility {field!r}')
    for identity in ids:
        if identity not in mapped[field]:
            raise PolicyError(f'missing {field} utility for {identity!r}')
    return tuple(sorted(ids, key=lambda identity: (-mapped[field][identity], identity)))


def order_ids(ids, utilities, field=None):
    checked = _checked_ids(ids)
    mapped = _checked_utilities(utilities, checked)
    field = default_order_field(mapped) if field is None else field
    return _order_checked(checked, mapped, field)


def encode_priorities(ids, ordered_selected):
    checked = _checked_ids(ids)
    ordered = _checked_ids(ordered_selected)
    if not set(ordered).issubset(set(checked)):
        unknown = sorted(set(ordered) - set(checked))
        raise PolicyError(f'selected ids not supplied: {unknown[:10]}')
    priority = {identity: 0 for identity in checked}
    total = len(ordered)
    for index, identity in enumerate(ordered):
        priority[identity] = total - index
    if any(value < 0 or not isinstance(value, int) for value in priority.values()):
        raise PolicyError('invalid encoded priority')
    positive = [value for value in priority.values() if value > 0]
    if len(positive) != len(set(positive)):
        raise PolicyError('positive priorities are not unique')
    return priority


def _config_id(policy_family, params):
    if policy_family == 'all':
        return 'all'
    if policy_family in ('top-gain', 'top-probability'):
        return f"{policy_family}-f{float(params['fraction']):.2f}"
    if policy_family == 'top-blend':
        return (f"top-blend-f{float(params['fraction']):.2f}"
                f"-a{float(params['alpha']):.2f}")
    if policy_family == 'probability-threshold':
        return f"probability-threshold-t{float(params['threshold']):.2f}"
    raise PolicyError(f'unknown policy family {policy_family!r}')


def policy_configs(model_id, grids):
    """Deterministically enumerate every compatible policy configuration."""
    if model_id not in POLICY_MODELS['all']:
        raise PolicyError(f'unknown model {model_id!r}')
    result = []
    for family in POLICY_ORDER:
        if model_id not in POLICY_MODELS[family]:
            continue
        if family == 'all':
            result.append({'policy_family': 'all', 'params': {}, 'config_id': 'all'})
        elif family in ('top-gain', 'top-probability'):
            for value in grids['keep_fractions']:
                fraction = _fraction(value, 'fraction')
                params = {'fraction': str(value)}
                result.append({'policy_family': family, 'params': params,
                               'config_id': _config_id(family, {'fraction': fraction})})
        elif family == 'top-blend':
            for value in grids['keep_fractions']:
                fraction = _fraction(value, 'fraction')
                for alpha in grids['blend_alphas']:
                    alpha_value = _unit_number(alpha, 'alpha')
                    params = {'fraction': str(value), 'alpha': alpha_value}
                    result.append({'policy_family': family, 'params': params,
                                   'config_id': _config_id(
                                       family, {'fraction': fraction, 'alpha': alpha_value})})
        else:
            for value in grids['thresholds']:
                threshold = _unit_number(value, 'threshold')
                params = {'threshold': threshold}
                result.append({'policy_family': family, 'params': params,
                               'config_id': _config_id(family, params)})
    return result


def _require(utilities, field, policy):
    if field not in utilities:
        raise PolicyError(f'{policy} requires {field} utilities')


def apply_policy(ids, utilities, model_id, policy_family, *, fraction=None,
                  alpha=None, threshold=None, blend_gain=None):
    """Return an ordered selection and priority encoding; never fits a model."""
    checked_ids = _checked_ids(ids)
    if model_id not in POLICY_MODELS['all']:
        raise PolicyError(f'unknown model {model_id!r}')
    if policy_family not in POLICY_MODELS:
        raise PolicyError(f'unknown policy family {policy_family!r}')
    if model_id not in POLICY_MODELS[policy_family]:
        raise PolicyError(f'{policy_family} is not compatible with {model_id}')
    bounded_gain = None
    if blend_gain is not None:
        if policy_family != 'top-blend':
            raise PolicyError('bounded blend gain is only valid for top-blend selection')
        bounded_gain = _checked_utilities({'p_positive': blend_gain}, checked_ids)['p_positive']
    if not checked_ids:
        if policy_family == 'all':
            config_id, params = 'all', {}
        elif policy_family in ('top-gain', 'top-probability'):
            fraction_value = _fraction(fraction, 'fraction')
            config_id = _config_id(policy_family, {'fraction': fraction_value})
            params = {'fraction': str(fraction)}
        elif policy_family == 'top-blend':
            fraction_value = _fraction(fraction, 'fraction')
            alpha_value = _unit_number(alpha, 'alpha')
            config_id = _config_id(policy_family, {'fraction': fraction_value,
                                                   'alpha': alpha_value})
            params = {'fraction': str(fraction), 'alpha': alpha_value}
        else:
            threshold_value = _unit_number(threshold, 'threshold')
            config_id = _config_id(policy_family, {'threshold': threshold_value})
            params = {'threshold': threshold_value}
        return PolicyResult(policy_family=policy_family, config_id=config_id,
                            params=params, selected_ids=(), priority={},
                            selection_fraction=0.0, order_field='expected_gain')
    mapped = _checked_utilities(utilities, checked_ids)

    if model_id in SEMANTIC_BUNDLES:
        _require(mapped, 'expected_gain', 'semantic dual-head bundle')
        _require(mapped, 'p_positive', 'semantic dual-head bundle')

    params = {}
    if policy_family == 'all':
        selected = list(checked_ids)
        config_id = 'all'
    elif policy_family in ('top-gain', 'top-probability'):
        _require(mapped, 'expected_gain' if policy_family == 'top-gain' else 'p_positive',
                 policy_family)
        fraction_value = _fraction(fraction, 'fraction')
        field = 'expected_gain' if policy_family == 'top-gain' else 'p_positive'
        ordered_all = order_ids(checked_ids, mapped, field)
        count = math.ceil(fraction_value * len(checked_ids))
        selected = list(ordered_all[:count])
        config_id = _config_id(policy_family, {'fraction': fraction_value})
        params = {'fraction': str(fraction)}
    elif policy_family == 'top-blend':
        _require(mapped, 'expected_gain', policy_family)
        _require(mapped, 'p_positive', policy_family)
        fraction_value = _fraction(fraction, 'fraction')
        alpha_value = _unit_number(alpha, 'alpha')
        gain_values = mapped['expected_gain'] if bounded_gain is None else bounded_gain
        blend = {identity: alpha_value * gain_values[identity]
                 + (1.0 - alpha_value) * mapped['p_positive'][identity]
                 for identity in checked_ids}
        ordered_all = tuple(sorted(checked_ids, key=lambda identity: (-blend[identity], identity)))
        count = math.ceil(fraction_value * len(checked_ids))
        selected = list(ordered_all[:count])
        config_id = _config_id(policy_family, {'fraction': fraction_value, 'alpha': alpha_value})
        params = {'fraction': str(fraction), 'alpha': alpha_value}
    else:
        _require(mapped, 'p_positive', policy_family)
        threshold_value = _unit_number(threshold, 'threshold')
        selected = [identity for identity in checked_ids
                    if mapped['p_positive'][identity] >= threshold_value]
        config_id = _config_id(policy_family, {'threshold': threshold_value})
        params = {'threshold': threshold_value}

    order_field = default_order_field(mapped)
    ordered = _order_checked(selected, mapped, order_field)
    priority = encode_priorities(checked_ids, ordered)
    fraction_realized = len(ordered) / len(checked_ids) if checked_ids else 0.0
    return PolicyResult(policy_family=policy_family, config_id=config_id, params=params,
                        selected_ids=ordered, priority=priority,
                        selection_fraction=fraction_realized, order_field=order_field,
                        blend_gain_transform=None if bounded_gain is None else 'provided bounded ID mapping')


def rank_map(ids, utilities, field=None):
    ordered = order_ids(ids, utilities, field)
    return {identity: rank for rank, identity in enumerate(ordered, 1)}
