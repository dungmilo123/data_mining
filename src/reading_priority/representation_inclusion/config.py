"""Closed Change 10 scientific declaration, not a model-search interface."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from ..data import sha256
from ..inclusion_head.config import MODEL, POLICY, protocol_defaults as accepted_defaults
from ..semantic import SemanticError, _exact


class RepresentationError(ValueError):
    """Invalid representation, dependency, phase, or evidence."""


BASE = {'model': 'allenai/specter2_base',
        'revision': '3447645e1def9117997203454fa4495937bfbd83'}
REGISTRY = {
    'A': {'model': MODEL['encoder']['model'], 'revision': MODEL['encoder']['revision'],
          'dimension': 768, 'adapter': None, 'runtime': 'accepted-cache',
          'license': 'MIT', 'license_source': 'accepted-provenance'},
    'B': {**BASE, 'dimension': 768, 'runtime': 'specter2',
          'adapter': {'model': 'allenai/specter2_classification',
                      'revision': 'd843816b414a856d9a5268d5865f188bb589e6e1'},
          'license': 'Apache-2.0', 'license_source': 'pinned-card'},
    'C': {**BASE, 'dimension': 768, 'runtime': 'specter2',
          'adapter': {'model': 'allenai/specter2',
                      'revision': '2081559630a80fc5851d8f798a05ba81e9468089'},
          'license': 'Apache-2.0', 'license_source': 'pinned-card-body-not-metadata'},
    'D': {'model': 'Qwen/Qwen3-Embedding-0.6B',
          'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
          'dimension': 1024, 'adapter': None, 'runtime': 'main',
          'license': 'Apache-2.0', 'license_source': 'pinned-card'},
}


def profiles():
    common = {'device': 'cpu', 'dtype': 'float32', 'max_tokens': 512,
              'prompt': '', 'instruction': '', 'chat_template': None,
              'add_special_tokens': True, 'padding': True, 'truncation': True,
              'truncation_side': 'right', 'seed': 20261026,
              'threads': 1, 'interop_threads': 1, 'deterministic_algorithms': True,
              'eval': True, 'frozen_parameters': True, 'local_files_only': True,
              'shard_size': 128, 'repeat_atol': 1e-6, 'repeat_rtol': 1e-6,
              'norm_tolerance': 1e-5, 'supervised_normalization': 'float64-l2'}
    scientific = {**common, 'input': 'title+tokenizer.sep_token+empty-abstract',
                  'pooling': 'cls', 'native_normalization': 'none',
                  'padding_side': 'right', 'batch_size': 16}
    return {'A': deepcopy(MODEL['inference']), 'B': deepcopy(scientific),
            'C': deepcopy(scientific),
            'D': {**common, 'input': 'exact-title', 'pooling': 'last-valid-token',
                  'native_normalization': 'float32-l2', 'padding_side': 'left',
                  'batch_size': 4, 'attn_implementation': 'eager'}}


def protocol_defaults():
    accepted = accepted_defaults()
    return {
        'version': 1, 'protocol_version': 'change10-representation-inclusion-v1',
        'registry': deepcopy(REGISTRY), 'profiles': profiles(),
        'head': deepcopy(MODEL['inclusion']), 'gain': deepcopy(MODEL['gain']),
        'policy': deepcopy(POLICY), 'memberships': accepted['memberships'],
        'references': accepted['references'],
        'incumbent_csv_sha256': accepted['incumbent_csv_sha256'],
        'outer_order': accepted['outer_order'], 'population': accepted['population'],
        'budget': {'max_worker_rss_bytes': 8 * 1024**3,
                   'max_new_storage_bytes': 8 * 1024**3,
                   'max_bulk_seconds_per_candidate': 7200, 'max_bulk_seconds_per_pass': 21600,
                   'max_deployment_seconds_per_pass': 7200,
                   'smoke_distinct_titles': 16, 'smoke_rows_per_candidate': 48,
                   'main_passes': 1, 'clean_passes': 1, 'max_processes': 1,
                   'max_new_inclusion_fits_per_pass': 120, 'imported_A_units': 40,
                   'gain_fits': 0, 'predictive_calibration_fits': 0,
                   'max_authorized_deployment_fits_per_pass': 1},
        'selection': {'objective': 'mean-inner-canonical-score', 'near_tie': 0.001,
                      'simplicity_order': ['A', 'B', 'C', 'D'],
                      'last_tie': 'canonical-id', 'inner_per_outer': 3,
                      'deployment_inners': 15, 'deployment_geometry': 'matched',
                      'seal_before': 'outer-scoring'},
        'qualification': {
            'matched_mean_min': 0.003, 'matched_median_gt': 1e-12,
            'matched_positive_min': 4, 'matched_worst_min': -0.005,
            'general_mean_min': 0.0, 'general_median_min': -1e-12,
            'general_positive_min': 3, 'general_worst_min': -0.005,
            'positive_gt': 1e-12, 'venue_recall_delta_min': -0.03,
            'high_value_exclusion_delta_max': 0.02, 'high_value_labels': [4, 5],
            'venues': ['cav', 'lics'], 'valid_folds_per_geometry': 5,
            'undefined': 'unresolved', 'require_reproduction': True,
            'require_nested_selector': True, 'max_challengers': 1,
            'default': 'retain-A', 'kind': 'engineering-not-significance'},
        'diagnostics': {'threshold': 0.5, 'pr_auc': 'average-precision',
                        'log_loss_clip': 1e-15, 'reliability_bins': 10,
                        'neighbors': 10, 'neighbor_ties': 'string-id-ascending',
                        'exclude_same_title_group': True, 'cutoff_in': 10, 'cutoff_out': 10,
                        'cosine_pairs': 'all-distinct-normalized-title-groups',
                        'variance': 'population', 'predictive_calibration': False},
        'authorization': {'changed_representation': False, 'new_final_evaluations': 0,
                          'scope': 'development-only', 'test_extraction': False},
        'serialization': 'UTF-8; LF; final newline; lexical rows; integer priorities',
    }


def validate_config(config):
    try:
        _exact(config, protocol_defaults(), 'representations')
    except SemanticError as exc:
        raise RepresentationError(str(exc)) from exc
    return config


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RepresentationError(f'duplicate JSON field: {key}')
        result[key] = value
    return result


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'),
                          object_pairs_hook=unique_fields)
    except (OSError, json.JSONDecodeError) as exc:
        raise RepresentationError(f'cannot read {path}: {exc}') from exc


def load_config(path):
    return validate_config(read_json(path)), sha256(Path(path))
