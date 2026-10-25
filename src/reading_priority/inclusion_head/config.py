"""Frozen Change 09 contract; configuration is a declaration, not a search API."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from ..data import sha256
from ..finalization.config import OUTER_ORDER, REFERENCE_HASHES, _exact


class InclusionError(ValueError):
    """An invalid candidate, calibration, boundary, reference or stage gate."""


STAGES = ('prepare', 'replay-incumbent', 'fit-inclusion', 'tune', 'compare',
          'recommend', 'generate', 'validate-submissions', 'reproduce', 'report', 'verify')
FAMILIES = ('A', 'B', 'C', 'D', 'E')
POLICY_ID = 'fixed:blend-0.75:0.70'
CSV_SHA256 = '85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec'
CHANGE08_INDEX_SHA256 = 'e8811369c9c60caf66cd4977424887d91403359881b6d09fe977518e6301cf10'
CHANGE08_INDEX_IDENTITY = '64483b1c4b80bb0337be399fdae964c6ef8195bb0d7eb572a6bd87251acb9a95'
CHANGE08_PROTOCOL_IDENTITY = '4ec2567bc9adef8ad43f513b720d0402f9b40bce8c73fe58491e5a12687afb1b'
CHANGE08_PROTOCOL_SHA256 = None  # resolved from the sealed Change 08 protocol at prepare

MODEL = {
    'id': 'semantic-krr-bge', 'representation': 'bge',
    'encoder': {'model': 'BAAI/bge-base-en-v1.5',
                'revision': 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a',
                'dimension': 768, 'pooling': 'cls', 'max_tokens': 512, 'license': 'MIT'},
    'inference': {'device': 'cpu', 'dtype': 'float32', 'normalize_embeddings': True,
                  'prompt': '', 'default_prompt_name': None, 'truncate_dim': None,
                  'batch_size': 32, 'seed': 20261024, 'threads': 1, 'shard_size': 256,
                  'norm_tolerance': 1e-5, 'repeat_atol': 1e-6, 'repeat_rtol': 1e-6},
    'text': 'exact validated original title', 'feature_normalization': 'float64-l2',
    'gain': {'head': 'kernel-ridge', 'alpha': 1, 'gamma': 2,
             'target': '(Label-1)/4', 'kernel': 'precomputed', 'fit_intercept': False},
    'inclusion': {'C': 1, 'solver': 'newton-cg', 'tol': 1e-6, 'max_iter': 1000,
                  'l1_ratio': 0.0, 'class_weight': None, 'fit_intercept': True,
                  'target': '1[Label>1]'},
}

POLICY = {
    'id': POLICY_ID, 'gain_weight': 0.75, 'inclusion_weight': 0.25,
    'gain_transform': 'clip(raw_gain,0,1)', 'fraction': '0.70',
    'rounding': 'ceiling', 'ordering': 'raw-gain-desc',
    'ties': 'string-id-ascending', 'priorities': 'm..1; zero exclusions',
}

CALIBRATION = {
    'method': 'platt-sigmoid', 'folds': 3, 'seed': 20261025,
    'grouping': 'normalized-title', 'stratification': 'binary-label',
    'implementation': 'scipy-bfgs-primary-lbfgsb-nelder-mead-fallback-target-smoothing',
    'bounds': [-100.0, 100.0], 'target_smoothing': True,
    'applies_to': ['B', 'C', 'D', 'E'],
    'incumbent': 'native-accepted-probability-no-recalibration',
    'failure': 'explicit; no silent uncalibrated fallback',
}

BUDGET = {
    'max_candidate_boundary_units': 1000, 'max_base_fits': 5000,
    'calibration_folds_per_unit': 3, 'final_fit_per_unit': 1,
    'platt_fits_per_unit': 1, 'incumbent_fits': 0,
    'non_incumbent_units': 920, 'total_units': 960,
    'planned_base_fits': 3680, 'planned_platt_fits': 920,
}

SELECTION = {
    'objective': 'mean inner canonical harmonic score',
    'tie_tolerance': 1e-12,
    'ties': ['unweighted-over-weighted', 'stronger-regularization-C-ascending',
             'gamma-1-over-2', 'canonical-configuration-id'],
    'families': list(FAMILIES),
}

DEPLOYMENT_DERIVATION = {
    'population': 'five matched inner-only winners',
    'ties': ['mode', 'aggregate-fifteen-inner-score',
             'selection-tie-preferences', 'canonical-configuration-id'],
    'seal_before': 'outer comparison',
}

RULES = {
    'kind': 'engineering criteria, not significance tests',
    'score_tolerance': 1e-12,
    'promotion': {
        'matched_mean_delta_min': 0.003,
        'matched_median_delta_gt': 1e-12,
        'matched_positive_min': 4,
        'worst_matched_delta_min': -0.005,
        'general_mean_delta_min': -0.003,
        'venue_recall_decline_max': 0.03,
        'high_value_exclusion_increase_max': 0.02,
        'venues': ['cav', 'lics'],
        'high_value_labels': [4, 5],
        'null_rates': 'unresolved',
        'required_layers': ['nested-family', 'fixed-deployment-replay'],
    },
    'exploratory': {
        'matched_mean_delta_min': 0.0,
        'matched_positive_min': 3,
        'mean_jaccard_max': 0.98,
        'same_safeguards': True,
    },
    'complexity': {
        'within_score': 0.001,
        'order': list(FAMILIES),
        'extra_mean_min': 0.003,
        'paired_median_gt': 0.0,
        'last_tie': 'canonical-configuration-id',
    },
    'default': 'retain-incumbent',
    'max_promotions': 1,
}

AUTHORIZATION = {
    'changed_inclusion_head': False,
    'scope': 'policy-only',
    'source': 'artifacts/change07/main-v3/submission/configuration.json',
    'note': 'The accepted audit covers the original predictive tuple; a changed '
            'inclusion head requires separate explicit authorization.',
}

REFERENCES = {
    'change07_incumbent_run': 'artifacts/change07/main-v3',
    'change07_final_config': {
        'path': 'experiments/finalization.json',
        'sha256': '0d31900a9214c1be8ee4708bcf8b51f31aedae17718afafff07dba5d2203b45f'},
    'change07_final_journal': {
        'path': 'artifacts/change07/final-consumption.json',
        'sha256': 'fa5514aa5c67f83056e163bf10095dd870071a16d04ca179f3deffe0eed601b7'},
    'change08_run': 'artifacts/change08/main-v2',
    'change08_utility_index': {
        'path': 'artifacts/change08/main-v2/predictions/index.json',
        'sha256': CHANGE08_INDEX_SHA256,
        'identity': CHANGE08_INDEX_IDENTITY,
        'protocol_identity': CHANGE08_PROTOCOL_IDENTITY},
    'change08_protocol': {
        'path': 'artifacts/change08/main-v2/protocol.json',
        'identity': CHANGE08_PROTOCOL_IDENTITY},
}


def _candidate(family, parameters, *, estimator, calibration, native, raw, note):
    return {'family': family, 'parameters': deepcopy(parameters), 'estimator': estimator,
            'calibration': calibration, 'native_probability': native,
            'raw_output': raw, 'note': note}


def candidate_registry():
    """Exactly the declared 24 configurations; A is the accepted incumbent."""
    rows = [_candidate('A', deepcopy(MODEL['inclusion']), estimator='LogisticRegression',
                       calibration='none', native=True, raw='probability',
                       note='exact accepted native C=1 newton-cg inclusion probability')]
    for C in (0.01, 0.1, 1, 10):
        for weight in (1, 2, 5):
            parameters = {'C': C, 'positive_weight': weight,
                          'class_weight': None if weight == 1 else {'0': 1, '1': weight},
                          'solver': 'newton-cg', 'tol': 1e-6, 'max_iter': 1000,
                          'l1_ratio': 0.0, 'fit_intercept': True}
            rows.append(_candidate(
                'B', parameters, estimator='LogisticRegression',
                calibration='platt-grouped-3fold', native=True, raw='probability',
                note='cost-sensitive logistic; native probability retained for diagnostics'))
    for C in (0.001, 0.01, 0.1, 1):
        rows.append(_candidate(
            'C', {'C': C, 'loss': 'squared_hinge', 'penalty': 'l2', 'dual': False,
                  'tol': 1e-6, 'max_iter': 10000, 'fit_intercept': True,
                  'intercept_scaling': 1.0, 'class_weight': None},
            estimator='LinearSVC', calibration='platt-grouped-3fold', native=False,
            raw='decision_score', note='regularized squared-hinge linear SVM'))
    for C in (0.1, 1, 10):
        for gamma in (1, 2):
            rows.append(_candidate(
                'D', {'C': C, 'gamma': gamma, 'kernel': 'rbf', 'tol': 1e-6,
                      'cache_size': 256, 'shrinking': True, 'max_iter': -1,
                      'class_weight': None},
                estimator='SVC', calibration='platt-grouped-3fold', native=False,
                raw='decision_score', note='bounded RBF SVM decision score'))
    rows.append(_candidate(
        'E', {'max_depth': 3, 'min_samples_leaf': 20, 'criterion': 'gini',
              'splitter': 'best', 'class_weight': 'balanced', 'random_state': 20261025},
        estimator='DecisionTreeClassifier', calibration='platt-grouped-3fold',
        native=True, raw='probability', note='single strongly regularized shallow tree'))
    for row in rows:
        row['id'] = _candidate_id(row)
    return rows


def _candidate_id(row):
    family, parameters = row['family'], row['parameters']
    if family == 'A':
        return 'A'
    if family == 'B':
        return f"B:C{parameters['C']:g}:r{parameters['positive_weight']}"
    if family == 'C':
        return f"C:C{parameters['C']:g}"
    if family == 'D':
        return f"D:C{parameters['C']:g}:g{parameters['gamma']:g}"
    if family == 'E':
        return 'E'
    raise InclusionError(f'undeclared candidate family {family!r}')


REGISTRY = candidate_registry()
REGISTRY_BY_ID = {row['id']: row for row in REGISTRY}
if len(REGISTRY) != 24 or len(REGISTRY_BY_ID) != 24:
    raise AssertionError('Change 09 candidate registry must contain 24 unique configurations')
NON_INCUMBENT_IDS = tuple(row['id'] for row in REGISTRY if row['family'] != 'A')


def protocol_defaults():
    return {
        'version': 1, 'protocol_version': 'change09-inclusion-head-v1',
        'model': deepcopy(MODEL), 'policy': deepcopy(POLICY),
        'candidates': deepcopy(REGISTRY), 'calibration': deepcopy(CALIBRATION),
        'registry': {
            'total_configurations': 24, 'non_incumbent_configurations': 23,
            'families': list(FAMILIES),
            'A': 'exact accepted native C=1 newton-cg logistic probability; zero fits',
            'B': 'cost-sensitive logistic over 4 C x 3 positive weights',
            'C': 'squared-hinge linear SVM over 4 C values',
            'D': 'RBF SVM over 3 C x 2 gamma values',
            'E': 'one shallow balanced decision tree; feasibility-gated',
            'ordering': list(NON_INCUMBENT_IDS),
        },
        'budget': deepcopy(BUDGET), 'selection': deepcopy(SELECTION),
        'deployment_derivation': deepcopy(DEPLOYMENT_DERIVATION),
        'qualification': deepcopy(RULES), 'authorization': deepcopy(AUTHORIZATION),
        'references': deepcopy(REFERENCES), 'outer_order': list(OUTER_ORDER),
        'memberships': {key: deepcopy(REFERENCE_HASHES[key])
                        for key in ('foundation_manifest', 'classical_inner')},
        'population': {
            'outer': 10, 'inner': 30, 'matched': 5, 'general': 5,
            'development': 2196, 'reserved_excluded': 298,
            'inner_fit': 1600, 'outer_fit': 1898, 'predict': 298,
            'matched_quotas': {'cav': 109, 'lics': 94, 'kr': 76, 'lpnmr': 19, 'iclp': 0},
            'deployment_fit': 2494, 'deployment_predict': 596,
            'retain_eligible_iclp': True,
        },
        'truth': {'development': 'reserved IDs/title groups inaccessible',
                  'deployment': 'full-data targets only after explicit changed-head authorization',
                  'new_final_evaluations': 0, 'public_feedback_input': False},
        'stages': list(STAGES), 'threads': 1,
        'omissions': {'thresholds': 'no threshold or cutoff search',
                      'ordering': 'raw-gain order is frozen',
                      'gain_model': 'no KRR refit is permitted'},
        'serialization': 'UTF-8; LF; final newline; lexical rows; integer priorities',
        'incumbent_csv_sha256': CSV_SHA256,
    }


def _validate_authorization(value):
    if not isinstance(value, dict) or set(value) != set(AUTHORIZATION):
        raise InclusionError('authorization must contain exactly the declared fields')
    if not isinstance(value['changed_inclusion_head'], bool):
        raise InclusionError('changed_inclusion_head must be boolean')
    expected_scope = ('changed-inclusion-head' if value['changed_inclusion_head']
                      else 'policy-only')
    if value['scope'] != expected_scope:
        raise InclusionError(f'authorization scope must be {expected_scope!r}')
    for key in ('source', 'note'):
        if not isinstance(value[key], str) or not value[key].strip():
            raise InclusionError(f'authorization {key} must be a nonempty string')
    return value


def validate_config(config):
    # Authorization is a deployment decision, not a scientific parameter. The
    # sealed registry, policy, calibration, budget, and qualification remain exact.
    actual = deepcopy(config)
    expected = protocol_defaults()
    actual_authorization = actual.pop('authorization', None)
    expected.pop('authorization')
    try:
        _exact(actual, expected, 'inclusion')
    except ValueError as exc:
        raise InclusionError(str(exc)) from exc
    _validate_authorization(actual_authorization)
    if [row['id'] for row in config['candidates']] != [row['id'] for row in REGISTRY]:
        raise InclusionError('candidate registry order or identity drift')
    return config


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InclusionError(f'duplicate JSON field {key!r}')
        result[key] = value
    return result


def load_config(path):
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique_fields)
    except (OSError, json.JSONDecodeError) as exc:
        raise InclusionError(f'cannot read inclusion configuration: {exc}') from exc
    return validate_config(value), sha256(path)
