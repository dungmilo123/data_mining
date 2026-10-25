"""Frozen scientific contract; configuration is a declaration, not a search API."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from ..data import ROOT, sha256
from ..finalization.config import OUTER_ORDER, REFERENCE_HASHES, _exact


class SelectionError(ValueError):
    """An invalid policy, boundary, reference or stage gate."""


STAGES = ('prepare', 'replay-incumbent', 'predict', 'tune', 'compare',
          'recommend', 'generate', 'validate-submissions', 'reproduce', 'report', 'verify')
FRACTIONS = ('0.58', '0.60', '0.62', '0.64', '0.66', '0.68', '0.70', '0.72', '0.74')
SCORES = ('raw-gain', 'inclusion', 'blend-0.25', 'blend-0.50', 'blend-0.75')
MULTIPLIERS = ('0.90', '1.00', '1.10')
REFERENCE_ID = 'fixed:blend-0.75:0.70'
CSV_SHA256 = '85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec'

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

RULES = {
    'kind': 'engineering criteria, not significance tests', 'score_tolerance': 1e-12,
    'promotion': {'matched_mean_delta_min': 0.003, 'matched_median_delta_gt': 1e-12,
                  'matched_positive_min': 4},
    'exploratory': {'matched_mean_delta_min': 0.0, 'matched_positive_min': 3,
                    'tuple_mean_jaccard_max': 0.98},
    'shared': {'matched_rows': 5, 'general_rows': 5, 'worst_matched_delta_min': -0.005,
               'general_mean_delta_min': -0.003, 'venue_recall_decline_max': 0.03,
               'venue_high_value_exclusion_increase_max': 0.02,
               'venues': ['cav', 'lics'], 'high_value_labels': [4, 5],
               'null_rates': 'omit; unresolved if no evaluable observations',
               'required_layers': ['nested-family', 'fixed-deployment-replay']},
    'complexity': {'within_score': 0.001, 'order': ['F', 'S', 'A'],
                   'adaptive_extra_mean_min': 0.003, 'adaptive_paired_median_gt': 0.0,
                   'last_tie': 'canonical-policy-id'},
    'slots': {'F': 1, 'S-or-A': 1, 'duplicates': 'omit identical function or test mask/order'},
    'default': 'retain-incumbent',
}


def policy_registry():
    common = {'ordering': 'raw-gain-desc', 'ties': 'string-id-ascending',
              'priorities': 'm..1; zero exclusions', 'rounding': 'ceiling'}
    rows = []
    for score in SCORES:
        for fraction in FRACTIONS:
            rows.append({**common, 'id': f'fixed:{score}:{fraction}', 'kind': 'fixed',
                         'analysis_families': ['F', 'S'] if score == 'blend-0.75' else ['S'],
                         'score': score, 'fraction': fraction,
                         'gain_transform': 'clip(raw_gain,0,1)' if score.startswith('blend') else 'none',
                         'gain_weight': score.removeprefix('blend-') if score.startswith('blend') else None,
                         'multiplier': None, 'summation': None})
    for multiplier in MULTIPLIERS:
        rows.append({**common, 'id': f'adaptive:blend-0.75:{multiplier}', 'kind': 'adaptive',
                     'analysis_families': ['A'], 'score': 'blend-0.75', 'fraction': None,
                     'gain_transform': 'clip(raw_gain,0,1)', 'gain_weight': '0.75',
                     'multiplier': multiplier, 'summation': 'math.fsum(p) in lexical ID order',
                     'bounds': '0..n', 'interpretation': 'model-implied heuristic'})
    return rows


def protocol_defaults():
    return {
        'version': 1, 'protocol_version': 'change08-bge-selection-v1',
        'model': deepcopy(MODEL), 'reference_policy': REFERENCE_ID,
        'fractions': list(FRACTIONS), 'scores': list(SCORES),
        'multipliers': list(MULTIPLIERS),
        'registry': {'unique_functions': 48, 'fixed': 45, 'adaptive': 3,
                     'F': 'incumbent-score at nine fractions; subset of S',
                     'S': 'five scores at nine fractions',
                     'A': 'incumbent-score at three inclusion-mass multipliers',
                     'ordering': 'raw-gain-desc', 'ties': 'string-id-ascending',
                     'priorities': 'm..1; zero exclusions', 'rounding': 'ceiling',
                     'blend_transform': 'clip(raw_gain,0,1)',
                     'adaptive_summation': 'math.fsum(p) in lexical ID order',
                     'adaptive_bounds': '0..n'},
        'diagnostics': {'eligible': False, 'controls': ['all-selected', 'count-only',
                        'equal-count-score-only', 'conditional-best-prefix-oracle'],
                        'oracle': 'nondeployable; fixed selection score and raw-gain order'},
        'selection': {'objective': 'mean inner canonical harmonic score',
                      'tie_tolerance': 1e-12,
                      'ties': ['reference', 'F', 'S', 'A', 'mean-selected-fraction-desc',
                               'canonical-policy-id'],
                      'families': ['F', 'S', 'A', 'global']},
        'deployment_derivation': {'population': 'five matched inner-only winners',
                                 'ties': ['mode', 'aggregate-fifteen-inner-score',
                                          'selection-tie-preferences'],
                                 'seal_before': 'outer comparison'},
        'qualification': deepcopy(RULES), 'outer_order': list(OUTER_ORDER),
        'memberships': {key: deepcopy(REFERENCE_HASHES[key])
                        for key in ('foundation_manifest', 'classical_inner')},
        'population': {'outer': 10, 'inner': 30, 'matched': 5, 'general': 5,
                       'development': 2196, 'reserved_excluded': 298,
                       'inner_fit': 1600, 'outer_fit': 1898, 'predict': 298,
                       'matched_quotas': {'cav': 109, 'lics': 94, 'kr': 76,
                                          'lpnmr': 19, 'iclp': 0},
                       'deployment_fit': 2494, 'deployment_predict': 596,
                       'max_development_head_fits': 80, 'retain_eligible_iclp': True},
        'truth': {'development': 'reserved IDs/title groups inaccessible',
                  'deployment': 'full-data targets only after original or new policy seal',
                  'new_final_evaluations': 0, 'public_feedback_input': False},
        'stages': list(STAGES), 'threads': 1,
        'omissions': {'thresholds': 'no validated nested training-only calibration',
                      'venue_cutoffs': 'outside closed registry'},
        'serialization': 'UTF-8; LF; final newline; lexical rows; integer priorities',
        'incumbent_csv_sha256': CSV_SHA256,
    }


def validate_config(config):
    try:
        _exact(config, protocol_defaults(), 'selection')
    except ValueError as exc:
        raise SelectionError(str(exc)) from exc
    return config


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SelectionError(f'duplicate JSON field {key!r}')
        result[key] = value
    return result


def load_config(path):
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique_fields)
    except (OSError, json.JSONDecodeError) as exc:
        raise SelectionError(f'cannot read selection configuration: {exc}') from exc
    return validate_config(value), sha256(path)
