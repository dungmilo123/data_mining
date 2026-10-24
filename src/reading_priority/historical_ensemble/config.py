"""Closed Change 04 protocol: frozen heads, features, policy and identities.

There are no grids, search dimensions, thresholds or weight candidates here.
Only read-only reference locations may vary for a clean checkout; every
scientific setting and every reference digest is exact.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from ..data import ROOT, sha256
from ..semantic import ENCODERS, OUTER_ORDER, REFERENCE_DEFAULTS


class EnsembleError(ValueError):
    """Invalid Change 04 configuration, reference, cache or execution."""


PROTOCOL_VERSION = 'historical-ensemble-fixed-v1'
CONFIGURATION_NAME = 'experiments/ensemble.json'

REFERENCE_HASHES = {
    **{name: deepcopy(value) for name, value in REFERENCE_DEFAULTS.items()},
    'semantic_config': {
        'path': 'experiments/semantic.json',
        'sha256': 'e8fc48346e2fd40ce4cb4b7ef5ddd09d0f679667b34e171ee81bf05ea6a008b7'},
    'semantic_results': {
        'path': 'artifacts/change03/cache-v2/results.json',
        'sha256': 'dd48e066505119b9957b0e1f19789c9a60ce4154256d099e5e88d746e2e8ad13'},
    'semantic_references': {
        'path': 'artifacts/change03/cache-v2/references.json',
        'sha256': '4889bf16050864f8a873ff4e013de95fbd85091b776155c1052549edac1170fb'},
    'semantic_models': {
        'path': 'artifacts/change03/cache-v2/models.json',
        'sha256': '3bba1435e7cacfc8e89b52ad3df781d955a0c9f9a73bafe59e3198d4a01527e2'},
    'semantic_embeddings': {
        'path': 'artifacts/change03/cache-v2/embeddings/index.json',
        'sha256': 'a06f8e1d8cb8d252400ee678e630e20aac0bf6448a5592417feec852b4f175c3'},
}

TITLE_VECTORIZER = {
    'kind': 'tfidf', 'input': 'content', 'encoding': 'utf-8',
    'decode_error': 'strict', 'strip_accents': None, 'lowercase': True,
    'preprocessor': None, 'tokenizer': None, 'analyzer': 'word',
    'stop_words': None, 'token_pattern': r'(?u)\b\w\w+\b',
    'ngram_range': [1, 2], 'max_df': 1.0, 'min_df': 1,
    'max_features': 24000, 'vocabulary': None, 'binary': False,
    'dtype': 'float64', 'norm': 'l2', 'use_idf': True, 'smooth_idf': True,
    'sublinear_tf': True,
}

AUTHOR_VECTORIZER = {
    'kind': 'tfidf', 'input': 'content', 'encoding': 'utf-8',
    'decode_error': 'strict', 'strip_accents': None, 'lowercase': True,
    'preprocessor': None, 'tokenizer': None, 'analyzer': 'callable:author_tokens',
    'stop_words': None, 'token_pattern': r'(?u)\b\w\w+\b',
    'ngram_range': [1, 1], 'max_df': 1.0, 'min_df': 2,
    'max_features': None, 'vocabulary': None, 'binary': False,
    'dtype': 'float64', 'norm': 'l2', 'use_idf': True, 'smooth_idf': True,
    'sublinear_tf': False,
}

FEATURE_VARIANTS = {
    'full': {
        'lexical_title': True, 'lexical_authors': True,
        'kernel_title': True, 'kernel_authors': True,
        'lexical_authors_scale': 0.4, 'lexical_metadata_scale': 0.3,
        'semantic_metadata_scale': 0.1,
        'kernel_title_coefficient': 0.15, 'kernel_author_coefficient': 0.1,
    },
    'no-authors': {
        'lexical_title': True, 'lexical_authors': False,
        'kernel_title': True, 'kernel_authors': False,
        'lexical_authors_scale': 0.4, 'lexical_metadata_scale': 0.3,
        'semantic_metadata_scale': 0.1,
        'kernel_title_coefficient': 0.15, 'kernel_author_coefficient': 0.1,
    },
    'no-lexical': {
        'lexical_title': False, 'lexical_authors': False,
        'kernel_title': False, 'kernel_authors': False,
        'lexical_authors_scale': 0.4, 'lexical_metadata_scale': 0.3,
        'semantic_metadata_scale': 0.1,
        'kernel_title_coefficient': 0.15, 'kernel_author_coefficient': 0.1,
    },
}

LEXICAL_RIDGE = {
    'alpha': 1.0,
    'settings': {
        'fit_intercept': True, 'copy_X': True, 'max_iter': None,
        'tol': 0.0001, 'solver': 'lsqr', 'positive': False,
        'random_state': None,
    },
    'targets': ['rating', 'inclusion'],
}

MPNET_SVR = {
    'C': 4.0, 'gamma': 2.0, 'epsilon': 0.3,
    'settings': {
        'kernel': 'rbf', 'degree': 3, 'coef0': 0.0, 'tol': 0.001,
        'shrinking': True, 'cache_size': 200, 'verbose': False, 'max_iter': -1,
    },
    'targets': ['rating'],
}

MPNET_INCLUSION_KRR = {
    'alpha': 0.1, 'gamma': 2.0,
    'settings': {'kernel': 'precomputed', 'degree': 3, 'coef0': 1.0},
    'targets': ['inclusion'],
}

BGE_MIXED_KRR = {
    'alpha': 1.0, 'gamma': 2.0,
    'settings': {'kernel': 'precomputed', 'degree': 3, 'coef0': 1.0},
    'targets': ['rating', 'inclusion'],
}

CONFIGURATIONS = (
    {'id': 'classical-historical-policy', 'kind': 'saved-classical-utilities',
     'predictors': 'saved frozen multiclass-logistic/char expected_gain and P(Label>1)',
     'variant': None, 'final_weights': None, 'policy': 'historical-fixed',
     'comparison': 'system-level anchored benchmark'},
    {'id': 'bge-only', 'kind': 'ensemble-component',
     'predictors': 'full BGE mixed KRR component', 'variant': 'full',
     'final_weights': {'mpnet': 0.0, 'bge': 1.0}, 'policy': 'historical-fixed',
     'comparison': 'component-weight contrast'},
    {'id': 'mpnet-only', 'kind': 'ensemble-component',
     'predictors': 'full MPNet SVR/KRR plus shared lexical component', 'variant': 'full',
     'final_weights': {'mpnet': 1.0, 'bge': 0.0}, 'policy': 'historical-fixed',
     'comparison': 'component-weight contrast'},
    {'id': 'ensemble-full', 'kind': 'ensemble',
     'predictors': 'full MPNet and BGE components', 'variant': 'full',
     'final_weights': {'mpnet': 0.25, 'bge': 0.75}, 'policy': 'historical-fixed',
     'comparison': 'reference fixed system'},
    {'id': 'ensemble-no-authors', 'kind': 'ensemble',
     'predictors': 'author TF-IDF and author Gram removed from both components',
     'variant': 'no-authors', 'final_weights': {'mpnet': 0.25, 'bge': 0.75},
     'policy': 'historical-fixed', 'comparison': 'feature ablation'},
    {'id': 'ensemble-no-lexical', 'kind': 'ensemble',
     'predictors': 'title/author TF-IDF removed; metadata-only Ridge and RBF-only BGE',
     'variant': 'no-lexical', 'final_weights': {'mpnet': 0.25, 'bge': 0.75},
     'policy': 'historical-fixed', 'comparison': 'feature ablation'},
)


def protocol_defaults():
    """Fresh JSON-compatible declaration of every frozen decision."""
    return {
        'version': 1,
        'protocol_version': PROTOCOL_VERSION,
        'references': deepcopy(REFERENCE_HASHES),
        'outer_order': list(OUTER_ORDER),
        'encoders': {name: deepcopy(ENCODERS[name]) for name in ('mpnet', 'bge')},
        'features': {
            'view': {
                'loader_html_unescape': ['title', 'venue', 'authors'],
                'cleaner_html_unescape_again': ['title', 'author_tokens'],
                'year_affine': {'center': 2021, 'scale': 5},
                'authors_missing_value': '',
                'title_length': None,
                'doi_id_predictors': False,
            },
            'title': deepcopy(TITLE_VECTORIZER),
            'authors': deepcopy(AUTHOR_VECTORIZER),
            'metadata': {
                'kind': 'venue-onehot-then-year-then-author-missing',
                'venue_encoder': {
                    'handle_unknown': 'ignore', 'sparse_output': False,
                    'dtype': 'float64', 'drop': None,
                    'min_frequency': None, 'max_categories': None,
                },
                'year_imputation': 'training-median',
                'year_affine': {'center': 2021, 'scale': 5},
                'author_missing_indicator': True,
                'standardization': None,
            },
            'variants': deepcopy(FEATURE_VARIANTS),
        },
        'heads': {
            'lexical_ridge': deepcopy(LEXICAL_RIDGE),
            'mpnet_svr': deepcopy(MPNET_SVR),
            'mpnet_inclusion_krr': deepcopy(MPNET_INCLUSION_KRR),
            'bge_mixed_krr': deepcopy(BGE_MIXED_KRR),
        },
        'targets': {
            'rating': 'Label (integer 1..5)',
            'inclusion': '1[Label>1] (integer 0/1)',
            'normalized_gain_used_as_target': False,
            'unused_targets': ['1[Label>=3]', '((Label-1)/4)^2'],
            'output_semantics': {
                'rating': 'raw unbounded regression estimate',
                'inclusion': 'raw unbounded binary-target regression score, not a probability',
            },
        },
        'combinations': {
            'mpnet_rating_subblend': {'svr': 0.5, 'lexical': 0.5},
            'mpnet_inclusion_subblend': {'krr': 0.5, 'lexical': 0.5},
            'final_weights': {'mpnet': 0.25, 'bge': 0.75},
            'arithmetic_order': ['mpnet', 'bge'],
            'component_level_filtering': False,
        },
        'policy': {
            'name': 'historical-fixed',
            'gain_weight': 0.8,
            'inclusion_weight': 0.2,
            'gain_normalization': '(raw_rating-1)/4',
            'keep': 0.65,
            'count': 'floor(n*keep+0.5)',
            'selection_order': 'gate_desc_id_lexical_ascending',
            'reading_order': 'raw_rating_desc_id_lexical_ascending',
            'priority': 'linspace(10,1,m)',
            'clipping': None,
            'probability_conversion': None,
        },
        'configurations': deepcopy(list(CONFIGURATIONS)),
        'reference_streams': [
            {'id': 'accepted-classical', 'family_id': 'multiclass-logistic/char',
             'source': 'artifacts/change02/results.json',
             'preservation': 'original saved decisions, policies and canonical metrics; never reapplied'},
            {'id': 'accepted-krr-bge', 'family_id': 'kernel-ridge/bge',
             'source': 'artifacts/change03/cache-v2/results.json',
             'preservation': 'original saved decisions, policies and canonical metrics; never reapplied'},
        ],
        'ablation_semantics': {
            'no-authors': 'Remove the named author TF-IDF block and .10 author Gram term '
                          'from both encoder components; retain venue/year and the '
                          'author-missingness indicator; never redistribute kernel weights.',
            'no-lexical': 'Remove title and author TF-IDF blocks from lexical and kernel '
                          'features; retain metadata-only Ridge at alpha=1 and the RBF '
                          'semantic kernel; never redistribute kernel weights.',
            'not-claimed': 'The historical source has no controlled ablations; these are '
                           'predeclared current controls, not historical behavior.',
        },
        'coverage': {
            'outer': 10,
            'matched': 5,
            'general': 5,
            'primary_configurations': 6,
            'primary_cells': 60,
            'reference_streams': 2,
            'reference_rows': 20,
            'unique_fits_per_outer': 8,
            'unique_fits_total': 80,
            'feature_fits_per_variant_per_outer': 2,
            'inner_boundaries_validated_read_only': 30,
            'outer_training_rows': 1898,
            'validation_rows': 298,
            'development_rows': 2196,
            'protected_final_rows': 298,
        },
        'seeds': {
            'numeric_threads': 1,
            'blas_threads': 1,
            'openmp_threads': 1,
            'protocol_seed': 20261024,
            'diagnostic_random_seed_base': 400000,
            'diagnostic_random_seed_step': 100,
            'diagnostic_random_orders': 10,
        },
        'tolerances': {
            'features': {'atol': 1e-10, 'rtol': 1e-10},
            'kernels': {'atol': 1e-10, 'rtol': 1e-10},
            'source_outputs': {'atol': 1e-8, 'rtol': 1e-8},
            'fresh_replay': {'atol': 1e-12, 'rtol': 1e-12},
            'fresh_vectors': {'atol': 1e-6, 'rtol': 1e-6},
        },
        'expected_reference_means': {
            'accepted-classical': {
                'development-matched': {
                    'score': 0.586131302208175,
                    'general_score': 0.640852239717853},
                'development-general': {
                    'score': 0.640852239717853}},
            'accepted-krr-bge': {
                'development-matched': {
                    'score': 0.595542032781113,
                    'general_score': 0.6551186111966798},
                'development-general': {
                    'score': 0.6551186111966798}},
        },
        'source': {
            'kind': 'read-only inspected provenance',
            'manifest_module': 'reading_priority.historical_ensemble.source',
            'excluded_payloads': ['predictions', 'estimators', 'embeddings', 'submissions'],
            'public_association': {
                'score': 0.65882,
                'status': 'user-provided external context only; never a target or selector',
            },
        },
        'diagnostics': {
            'rating1_inclusions': True,
            'false_exclusions_labels': [2, 3, 4, 5],
            'high_value_labels': [4, 5],
            'venue_strata': True,
            'lics_examples': True,
            'same_fit_all_selected': True,
            'random_same_mask_orders': 10,
            'fit_free_reports': True,
        },
        'output_schema': {
            'references': 1, 'equivalence': 1, 'prediction_cache': 2,
            'results': 1, 'comparison': 1, 'recommendation': 1,
            'errors': 1, 'audit': 1, 'acceptance': 1,
        },
        'claim_limits': {
            'final_performance': 'unmeasured',
            'private_performance': 'unknown',
            'public_feedback_used': False,
            'protected_final_or_test_predictions': False,
        },
    }


def _exact(actual, expected, location):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise EnsembleError(
                f'{location} must contain exactly {sorted(expected)}')
        for key, value in expected.items():
            _exact(actual[key], value, f'{location}.{key}')
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise EnsembleError(f'{location} must equal {expected!r}')
        for index, value in enumerate(expected):
            _exact(actual[index], value, f'{location}[{index}]')
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool) or actual != expected:
            raise EnsembleError(f'{location} must equal {expected!r}')
    elif type(actual) is not type(expected) or actual != expected:
        raise EnsembleError(f'{location} must equal {expected!r}')


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EnsembleError(f'{name} must be numeric')
    value = float(value)
    if not math.isfinite(value):
        raise EnsembleError(f'{name} must be finite')
    if minimum is not None and value < minimum:
        raise EnsembleError(f'{name} below {minimum}')
    if maximum is not None and value > maximum:
        raise EnsembleError(f'{name} above {maximum}')
    return value


def validate_config(config):
    expected = protocol_defaults()
    if not isinstance(config, dict) or config.keys() != expected.keys():
        raise EnsembleError(
            f'ensemble configuration must contain exactly {sorted(expected)}')
    if 'grids' in config or 'search' in config:
        raise EnsembleError('Change 04 configuration permits no parameter search')
    references = config['references']
    if not isinstance(references, dict) or references.keys() != REFERENCE_HASHES.keys():
        raise EnsembleError('references must name every frozen input')
    for name, reference in references.items():
        if not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}:
            raise EnsembleError(f'references.{name} requires path and sha256')
        if not isinstance(reference['path'], str) or not reference['path'].strip():
            raise EnsembleError(f'references.{name}.path must be nonempty')
        if reference['sha256'] != REFERENCE_HASHES[name]['sha256']:
            raise EnsembleError(
                f'references.{name}.sha256 differs from frozen evidence')
        expected['references'][name]['path'] = reference['path']
    if set(config['encoders']) != {'mpnet', 'bge'}:
        raise EnsembleError('only the two selected frozen encoders are supported')
    _exact(config['encoders'], expected['encoders'], 'encoders')
    if list(config['outer_order']) != list(OUTER_ORDER):
        raise EnsembleError('outer order differs from the accepted ten partitions')
    configuration_ids = [item.get('id') for item in config['configurations']]
    if configuration_ids != [item['id'] for item in CONFIGURATIONS]:
        raise EnsembleError('exactly the six declared configurations are required')
    heads = config['heads']
    if set(heads) != {'lexical_ridge', 'mpnet_svr', 'mpnet_inclusion_krr',
                      'bge_mixed_krr'}:
        raise EnsembleError('only the four selected historical heads are permitted')
    targets = config['targets']
    if targets['rating'] != 'Label (integer 1..5)':
        raise EnsembleError('rating target must be the original Label')
    if targets['inclusion'] != '1[Label>1] (integer 0/1)':
        raise EnsembleError('inclusion target must be 1[Label>1]')
    if targets['normalized_gain_used_as_target'] is not False:
        raise EnsembleError('selected historical heads do not use normalized-gain targets')
    _exact(config, expected, 'ensemble')
    _number(config['policy']['gain_weight'], 'policy.gain_weight', 0, 1)
    _number(config['policy']['inclusion_weight'], 'policy.inclusion_weight', 0, 1)
    if not math.isclose(config['policy']['gain_weight']
                        + config['policy']['inclusion_weight'], 1.0, abs_tol=0.0):
        raise EnsembleError('policy gain/inclusion weights must sum to one')
    if config['coverage']['primary_cells'] != (
            config['coverage']['primary_configurations']
            * config['coverage']['outer']):
        raise EnsembleError('declared primary cell coverage is inconsistent')
    if config['coverage']['reference_rows'] != (
            config['coverage']['reference_streams']
            * config['coverage']['outer']):
        raise EnsembleError('declared reference row coverage is inconsistent')
    if config['coverage']['unique_fits_total'] != (
            config['coverage']['unique_fits_per_outer']
            * config['coverage']['outer']):
        raise EnsembleError('declared fit accounting is inconsistent')
    return config


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise EnsembleError(f'duplicate JSON field {key!r}')
        result[key] = value
    return result


def load_config(path):
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding='utf-8'),
                            object_pairs_hook=_reject_duplicates)
    except (OSError, json.JSONDecodeError) as exc:
        raise EnsembleError(f'cannot read ensemble configuration {path}: {exc}') from exc
    return validate_config(config), sha256(path)


def reference_path(reference):
    path = Path(reference['path'])
    return path if path.is_absolute() else ROOT / path


def check_reference(reference, name):
    path = reference_path(reference)
    if not path.is_file():
        raise EnsembleError(f'missing frozen reference {name}: {path}')
    if sha256(path) != reference['sha256']:
        raise EnsembleError(f'frozen reference checksum drift: {name}: {path}')
    return path


def configuration_id(config, name):
    for item in config['configurations']:
        if item['id'] == name:
            return item
    raise EnsembleError(f'unknown configuration {name!r}')


def policy_parameters(config):
    return {
        'gain_weight': config['policy']['gain_weight'],
        'inclusion_weight': config['policy']['inclusion_weight'],
        'keep': config['policy']['keep'],
        'priority_start': 10.0,
        'priority_end': 1.0,
    }
