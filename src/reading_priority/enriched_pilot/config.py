"""Strict, frozen configuration for the limited enriched-reading pilot."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from ..data import ROOT, sha256
from ..semantic import ENCODERS, load_config as load_semantic_config, protocol_defaults


class PilotError(ValueError):
    """Invalid pilot protocol, reference, identity, cache or execution."""


OUTER_ORDER = tuple([f'development-matched-{i}' for i in range(5)]
                    + [f'development-general-{i}' for i in range(100, 105)])
REFERENCES = (
    'snapshot_index', 'snapshot_manifest', 'snapshot_papers',
    'semantic_config', 'semantic_results', 'semantic_embeddings',
    'semantic_models', 'classical_config')
TITLE_BGE = {
    'family_id': 'kernel-ridge/bge',
    'encoder': 'bge',
    'estimator': 'kernel-ridge',
    'prediction_source': 'accepted_change03_saved_outer_predictions',
    'hyperparameter_source': 'accepted_change03_saved_inner_choice',
    'policy': {'family': 'top-gain', 'fraction': '0.70'},
}
ENRICHED_BGE = {
    'encoder': 'bge',
    'estimator': 'kernel-ridge',
    'hyperparameter_source': 'title_bge_accepted_saved_inner_choice',
    'policy': {'family': 'top-gain', 'fraction': '0.70'},
}
TFIDF = {
    'kind': 'tfidf', 'analyzer': 'word', 'ngram_range': [1, 2],
    'lowercase': True, 'min_df': 2, 'max_features': 30000,
    'norm': 'l2', 'sublinear_tf': False,
}
RIDGE = {
    'alpha': 1, 'solver': 'lsqr', 'tol': 1e-6, 'max_iter': 1000,
    'fit_intercept': True,
}
ENRICHED_RIDGE = {
    'feature': TFIDF, 'estimator': RIDGE,
    'policy': {'family': 'top-gain', 'fraction': '0.70'},
}
ENRICHED_TEXT = {
    'serializer': 'title-or-title-abstract-v1',
    'fallback': 'exact_original_title',
    'usable_definition': 'snapshot_usable_abstract_true',
    'truncation': 'title_first_right',
}
DECISION_RULES = {
    'primary_comparison': 'enriched_bge_minus_title_bge',
    'secondary_comparison': 'enriched_tfidf_ridge_minus_title_bge',
    'matched_folds': 5, 'general_folds': 5,
    'meaningful_matched_gain': 0.01,
    'negative_matched_loss': -0.005,
    'matched_direction_folds': 4,
    'general_noninferiority_loss': -0.005,
    'general_direction_folds': 3,
    'promising_requires_positive_q_or_r': True,
    'further_acquisition_rule': 'primary_promising_only',
}
CLAIM_LIMITS = {
    'final_performance': 'unmeasured',
    'private_performance': 'unknown',
    'public_feedback_used': False,
    'phase4_scope': 'limited_exploratory_pilot',
    'automatic_followup': False,
    'kaggle_action': False,
}
OUTPUT_SCHEMA = {
    'references': 1, 'embeddings': 2, 'results': 1, 'report': 1,
    'acceptance': 1,
}


def _exact(actual, expected, location):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise PilotError(f'{location} must contain exactly {sorted(expected)}')
        for key, value in expected.items():
            _exact(actual[key], value, f'{location}.{key}')
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise PilotError(f'{location} must equal {expected!r}')
        for index, value in enumerate(expected):
            _exact(actual[index], value, f'{location}[{index}]')
    elif type(actual) is not type(expected) or actual != expected:
        raise PilotError(f'{location} must equal {expected!r}')


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PilotError(f'{name} must be numeric')
    value = float(value)
    if not math.isfinite(value):
        raise PilotError(f'{name} must be finite')
    if minimum is not None and value < minimum:
        raise PilotError(f'{name} below {minimum}')
    if maximum is not None and value > maximum:
        raise PilotError(f'{name} above {maximum}')
    return value


def _hash(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(
            char not in '0123456789abcdef' for char in value):
        raise PilotError(f'{name} must be a lowercase SHA-256 digest')
    return value


def validate_config(config):
    expected_keys = {
        'version', 'protocol_version', 'references', 'model_dir',
        'expected_identities', 'outer_order', 'title_bge', 'enriched_bge',
        'enriched_tfidf_ridge', 'enriched_text', 'inference', 'threads',
        'decision_rules', 'test_supported_venues', 'diagnostic_venues',
        'claim_limits', 'output_schema', 'numeric_tolerance',
    }
    if not isinstance(config, dict) or config.keys() != expected_keys:
        raise PilotError(f'pilot configuration must contain exactly {sorted(expected_keys)}')
    if config['version'] != 1 or config['protocol_version'] != 'enriched-reading-pilot-v1':
        raise PilotError('unsupported pilot protocol version')
    references = config['references']
    if not isinstance(references, dict) or references.keys() != set(REFERENCES):
        raise PilotError(f'references must contain exactly {sorted(REFERENCES)}')
    for name, reference in references.items():
        if not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}:
            raise PilotError(f'references.{name} requires path and sha256')
        if not isinstance(reference['path'], str) or not reference['path'].strip():
            raise PilotError(f'references.{name}.path must be nonempty')
        _hash(reference['sha256'], f'references.{name}.sha256')
    if not isinstance(config['model_dir'], str) or not config['model_dir'].strip():
        raise PilotError('model_dir must be a nonempty path')
    identities = config['expected_identities']
    if not isinstance(identities, dict) or set(identities) != {
            'feature_input_identity', 'snapshot_provenance_identity'}:
        raise PilotError('expected_identities must contain both frozen identities')
    for name, value in identities.items():
        _hash(value, f'expected_identities.{name}')
    if config['outer_order'] != list(OUTER_ORDER):
        raise PilotError('outer_order must be the accepted ten development partitions')
    _exact(config['title_bge'], TITLE_BGE, 'title_bge')
    _exact(config['enriched_bge'], ENRICHED_BGE, 'enriched_bge')
    _exact(config['enriched_tfidf_ridge'], ENRICHED_RIDGE, 'enriched_tfidf_ridge')
    _exact(config['enriched_text'], ENRICHED_TEXT, 'enriched_text')
    inference = config['inference']
    _exact(inference, protocol_defaults()['inference'], 'inference')
    if config['threads'] != {'numeric': 1, 'blas': 1, 'openmp': 1}:
        raise PilotError('threads must be one numeric/BLAS/OpenMP thread')
    _exact(config['decision_rules'], DECISION_RULES, 'decision_rules')
    for name in ('test_supported_venues', 'diagnostic_venues'):
        values = config[name]
        if not isinstance(values, list) or not values or len(values) != len(set(values)):
            raise PilotError(f'{name} must be a nonempty unique list')
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise PilotError(f'{name} contains an invalid venue')
    _exact(config['claim_limits'], CLAIM_LIMITS, 'claim_limits')
    _exact(config['output_schema'], OUTPUT_SCHEMA, 'output_schema')
    if _number(config['numeric_tolerance'], 'numeric_tolerance', 0) != 1e-12:
        raise PilotError('numeric_tolerance must be 1e-12')
    if config['title_bge']['encoder'] not in ENCODERS:
        raise PilotError('title_bge encoder is not pinned')
    if config['enriched_bge']['encoder'] not in ENCODERS:
        raise PilotError('enriched_bge encoder is not pinned')
    return config


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PilotError(f'duplicate JSON field {key!r}')
        result[key] = value
    return result


def load_config(path):
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding='utf-8'),
                            object_pairs_hook=_reject_duplicates)
    except (OSError, json.JSONDecodeError) as exc:
        raise PilotError(f'cannot read pilot configuration {path}: {exc}') from exc
    return validate_config(config), sha256(path)


def reference_path(reference):
    path = Path(reference['path'])
    return path if path.is_absolute() else ROOT / path


def check_reference(reference, name):
    path = reference_path(reference)
    if not path.is_file():
        raise PilotError(f'missing pilot reference {name}: {path}')
    if sha256(path) != reference['sha256']:
        raise PilotError(f'pilot reference checksum drift: {name}: {path}')
    return path


def load_references(config):
    return {name: check_reference(reference, name)
            for name, reference in config['references'].items()}


def load_semantic(config):
    semantic, checksum = load_semantic_config(
        reference_path(config['references']['semantic_config']))
    return semantic, checksum


def frozen_model_document(config):
    path = reference_path(config['references']['semantic_models'])
    try:
        document = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise PilotError(f'cannot read pinned model document {path}: {exc}') from exc
    model_dir = Path(config['model_dir'])
    model_dir = model_dir if model_dir.is_absolute() else ROOT / model_dir
    document['model_dir'] = str(model_dir.resolve())
    return document


def copy_config(config):
    return deepcopy(config)
