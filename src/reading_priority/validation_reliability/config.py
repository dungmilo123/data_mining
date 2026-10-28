"""Closed Change 11 scientific decisions, independent of mutable run outputs."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from ..data import sha256
from ..semantic import _exact


class ReliabilityError(ValueError):
    """Invalid protocol, protected request, incomplete evidence or stale cache."""


STAGES = ('prepare', 'audit-shift', 'build-partitions', 'audit-partitions',
          'freeze-partitions', 'fit-conditional', 'tune-conditional', 'reliability',
          'compare', 'diagnose', 'qualify', 'report', 'reproduce', 'verify')
VENUES = ('cav', 'lics', 'kr', 'lpnmr', 'iclp')
OUTERS = tuple(f'test-aware-{i}' for i in range(5))
HISTORICAL = tuple([f'development-matched-{i}' for i in range(5)]
                   + [f'development-general-{i}' for i in range(100, 105)])
GRID = tuple({'alpha': alpha, 'gamma': gamma} for alpha in (0.1, 1, 10) for gamma in (1, 2))


def defaults():
    return {
        'version': 1, 'protocol_version': 'change11-reliability-conditional-v1',
        'features': ['venue', 'year', 'year_bucket', 'title_length', 'author_missing',
                     'doi_missing', 'author_token_overlap', 'bge-pca32', 'bge-kmeans8', 'nearest-support'],
        'domain': {'C': 0.1, 'sensitivity_C': [0.01, 1], 'class_weight': 'balanced',
                   'solver': 'lbfgs', 'max_iter': 2000, 'tol': 0.0001, 'folds': 5,
                   'seed': 20261101, 'variants': ['venue', 'metadata', 'metadata-bge'],
                   'pca_components': 32, 'pca_solver': 'full', 'clusters': 8,
                   'kmeans_n_init': 10, 'density_clip_quantile': 0.99,
                   'density_normalization': 'development-mean-one', 'training_weights': False},
        'partitions': {'development': 2196, 'test': 596, 'reserved': 298,
                       'outer_train': 1898, 'inner_train': 1600, 'validation': 298,
                       'outer_seeds': [20261101, 20261102, 20261103, 20261104, 20261105],
                       'inner_seeds': [[20261110 + 10*i + j for j in range(3)] for i in range(5)],
                       'year_buckets': [[2016, 2018], [2019, 2021], [2022, 2026]],
                       'venue_quotas': {'cav': 109, 'lics': 94, 'kr': 76, 'lpnmr': 19, 'iclp': 0},
                       'year_targets': {'cav': [30, 41, 38], 'lics': [34, 25, 35],
                                        'kr': [32, 33, 11], 'lpnmr': [5, 3, 11], 'iclp': [0, 0, 0]},
                       'merge_order': [[0, 1], [0, 1, 2]], 'search_budget': 1000000,
                       'normalization': 'nfkc-casefold-wordspace-v1',
                       'algorithm': 'weighted-group-residual-singletons-v1',
                       'matching_bands': [0.60, 0.70]},
        'models': {'normalization': 'float64-l2', 'g': {'alpha': 1, 'gamma': 2},
                   'p': {'C': 1, 'solver': 'newton-cg', 'tol': 1e-6, 'max_iter': 1000,
                         'l1_ratio': 0.0, 'class_weight': None, 'fit_intercept': True},
                   'c_grid': deepcopy(list(GRID)), 'minimum_positives': 2,
                   'kernel': 'precomputed-rbf', 'fit_intercept': False,
                   'target': '(Label-1)/4', 'inner_heads': ['p', 'c'],
                   'max_predictive_fits': 135},
        'policy': {'fraction': '0.70', 'blend': 0.75, 'count': 'ceiling',
                   'ties': 'string-id-ascending', 'priorities': 'm..1; zero exclusions',
                   'variants': ['A', 'B1', 'B2', 'B3']},
        'tuning': {'objective': 'mean-inner-B3-canonical-score', 'tolerance': 1e-12,
                   'ties': ['alpha1-gamma2', 'larger-alpha', 'gamma2', 'canonical-id'],
                   'deployment': ['mode', 'mean-all-fifteen', 'configuration-ties'],
                   'seal_before': 'every-new-outer-score'},
        'bootstrap': {'seed': 20261111, 'replicates': 2000, 'percentiles': [2.5, 97.5],
                      'unit': 'normalized-title-group', 'deduplication': 'union-distinct-papers',
                      'qualifying': False},
        'diagnostics': {'bins': 10, 'threshold': 0.5, 'minimum_denominator': 1,
                        'support': 'density-weight-terciles', 'examples_per_category': 3,
                        'oracle_qualifying': False},
        'qualification': {'test_aware_mean_min': 0.008, 'positive_min': 4,
                          'median_gt': 1e-12, 'mean_sd_ratio_min': 1,
                          'matched_mean_min': -0.003, 'general_mean_min': -0.003,
                          'worst_min': -0.005, 'venue_recall_min': -0.03,
                          'high_value_exclusion_max': 0.02, 'recall_venues': ['cav', 'lics'],
                          'high_value_labels': [4, 5], 'required_folds': 5,
                          'high_value_per_venue': True, 'null_gate': 'fail-with-reason',
                          'precedence': ['B3', 'higher-test-aware-mean-B1-B2'],
                          'B1_tie_within': 0.001, 'clean_replay_required': True},
        'metrics': ['canonical-Q', 'canonical-R', 'canonical-harmonic-score'],
        'threads': 1, 'stages': list(STAGES), 'new_final_evaluations': 0,
        'public_feedback_input': False, 'deployment': False,
    }


def validate_config(config):
    try:
        _exact(config, defaults(), 'reliability')
    except ValueError as exc:
        raise ReliabilityError(str(exc)) from exc
    return config


def unique_fields(pairs):
    document = {}
    for key, value in pairs:
        if key in document:
            raise ReliabilityError(f'duplicate JSON field: {key}')
        document[key] = value
    return document


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique_fields,
                          parse_constant=lambda value: (_ for _ in ()).throw(
                              ReliabilityError(f'nonfinite JSON constant: {value}')))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReliabilityError(f'cannot read {path}: {exc}') from exc


def load_config(path):
    return validate_config(read_json(path)), sha256(path)
