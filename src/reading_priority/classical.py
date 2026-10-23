"""Strict classical configuration, nested development execution and prediction cache.

The foundation manifest, configuration, evaluator and memberships are reused
unchanged. Only the ten development partitions enter this module. Reserved-final
IDs are excluded before a guarded label view is built, and every analytical
label lookup goes through that guard. All learned transforms and models are
fitted inside the current inner or outer training complement.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shlex
import statistics
import subprocess
import tempfile
import time
import unicodedata

from .data import INPUTS, ROOT, load_papers, sha256
from .features import FeatureError, FittedFeatures, resolve_feature_spec
from .metric import evaluate
from .models import MODEL_IDS, ModelError, fit_predict, prediction_from_payload
from .selection import (POLICY_MODELS, POLICY_ORDER, PolicyError, apply_policy,
                        policy_configs)
from .splits import (NORMALIZATION, Infeasible, SearchExhausted, assign,
                     fingerprint, generate_manifest, metadata_fingerprint,
                     normalize_title, replay_manifest, title_groups,
                     validate_config as validate_foundation_config)


class ClassicalError(ValueError):
    """Invalid protocol, incompatible artifact or incomplete execution."""


class FinalLabelAccessError(RuntimeError):
    """An analytical stage attempted to read a reserved-final label."""


METRICS = ('q', 'r', 'score', 'n_selected', 'selection_fraction',
           'n_worthwhile_recovered')
MODEL_ORDER = ('binary-logistic', 'gain-ridge', 'multiclass-logistic')
FEATURE_ORDER = ('word', 'char', 'word-char', 'metadata', 'char-metadata')
DEVELOPMENT_ROLES = ('development-matched', 'development-general')


def _keys(mapping, expected, name):
    if not isinstance(mapping, dict) or set(mapping) != set(expected):
        raise ClassicalError(f'{name} must contain exactly {sorted(expected)}')
    return mapping


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ClassicalError(f'{name} must be an integer >= {minimum}')
    return value


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ClassicalError(f'{name} must be numeric')
    value = float(value)
    if not math.isfinite(value):
        raise ClassicalError(f'{name} must be finite')
    if minimum is not None and value < minimum:
        raise ClassicalError(f'{name} below {minimum}')
    if maximum is not None and value > maximum:
        raise ClassicalError(f'{name} above {maximum}')
    return value


def _bool(value, name):
    if type(value) is not bool:
        raise ClassicalError(f'{name} must be boolean')
    return value


def _hash_text(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(
            character not in '0123456789abcdef' for character in value):
        raise ClassicalError(f'{name} must be a lowercase SHA-256 hex digest')
    return value


def _validate_feature_definitions(features):
    _keys(features, FEATURE_ORDER, 'features')
    word = _keys(features['word'],
                 {'kind', 'analyzer', 'ngram_range', 'lowercase', 'min_df',
                  'max_features', 'norm', 'sublinear_tf'}, 'feature word')
    if (word['kind'] != 'tfidf' or word['analyzer'] != 'word'
            or word['ngram_range'] != [1, 2] or word['lowercase'] is not True
            or word['min_df'] != 2 or word['max_features'] != 30000
            or word['norm'] != 'l2' or word['sublinear_tf'] is not False):
        raise ClassicalError('word feature defaults do not match D3')
    char = _keys(features['char'],
                 {'kind', 'analyzer', 'ngram_range', 'lowercase', 'min_df',
                  'max_features', 'norm', 'sublinear_tf'}, 'feature char')
    if (char['kind'] != 'tfidf' or char['analyzer'] != 'char_wb'
            or char['ngram_range'] != [2, 5] or char['lowercase'] is not True
            or char['min_df'] != 2 or char['max_features'] != 50000
            or char['norm'] != 'l2' or char['sublinear_tf'] is not False):
        raise ClassicalError('char feature defaults do not match D3')
    metadata = _keys(features['metadata'], {'kind', 'fields'}, 'feature metadata')
    if metadata['kind'] != 'metadata' or metadata['fields'] != ['venue', 'year', 'title_length']:
        raise ClassicalError('metadata feature must contain venue/year/title_length')
    for name, children in (('word-char', ['word', 'char']),
                           ('char-metadata', ['char', 'metadata'])):
        block = _keys(features[name], {'kind', 'blocks'}, f'feature {name}')
        if block['kind'] != 'concat' or not isinstance(block['blocks'], list) or len(block['blocks']) != 2:
            raise ClassicalError(f'{name} must concatenate exactly two blocks')
        for child, expected in zip(block['blocks'], children):
            child = _keys(child, {'feature', 'weight'}, f'{name} block')
            if child['feature'] != expected:
                raise ClassicalError(f'{name} block order must be {children}')
            if _number(child['weight'], f'{name} weight', minimum=0) != 1.0:
                raise ClassicalError(f'{name} blocks must have equal fixed weight 1.0')


def validate_classical_config(config):
    """Reject anything outside the frozen Change 02 protocol."""
    _keys(config, {'version', 'protocol_version', 'foundation', 'outer_order',
                   'inner', 'random', 'threads', 'estimators', 'features', 'models',
                   'policies', 'grids', 'tie', 'ablations', 'output_schema',
                   'search_budget', 'probability_sum_tolerance',
                   'numeric_tolerance'}, 'classical configuration')
    _integer(config['version'], 'version', 1)
    if config['version'] != 1 or config['protocol_version'] != 'classical-nested-v1':
        raise ClassicalError('unsupported classical protocol version')
    foundation = _keys(config['foundation'],
                       {'config', 'config_sha256', 'manifest', 'manifest_sha256',
                        'baselines', 'baselines_sha256'}, 'foundation')
    for key in ('config', 'manifest', 'baselines'):
        if not isinstance(foundation[key], str) or not foundation[key]:
            raise ClassicalError(f'foundation {key} path must be a nonempty string')
    for key in ('config_sha256', 'manifest_sha256', 'baselines_sha256'):
        _hash_text(foundation[key], f'foundation {key}')
    expected_order = ([f'development-matched-{i}' for i in range(5)]
                      + [f'development-general-{i}' for i in range(100, 105)])
    if config['outer_order'] != expected_order:
        raise ClassicalError('outer_order must be the five matched then five general IDs')
    inner = _keys(config['inner'], {'count', 'size', 'seed_base', 'seed_step', 'quotas'},
                  'inner')
    if inner['count'] != 3 or inner['size'] != 298 or inner['seed_base'] != 300000 \
            or inner['seed_step'] != 100:
        raise ClassicalError('inner protocol must be 3 x 298 at 300000 + 100*outer_index + j')
    quotas = _keys(inner['quotas'], DEVELOPMENT_ROLES, 'inner quotas')
    matched = _keys(quotas['development-matched'],
                    {'cav', 'lics', 'kr', 'lpnmr', 'iclp'}, 'matched quotas')
    for venue, value in matched.items():
        _integer(value, f'matched quota {venue}', 0)
    if sum(matched.values()) != 298 or matched['iclp'] != 0:
        raise ClassicalError('matched inner quotas must sum to 298 with iclp=0')
    if quotas['development-general'] is not None:
        raise ClassicalError('general inner partitions must not use quotas')
    random_config = _keys(config['random'], {'count', 'seed_base', 'seed_step'}, 'random')
    if random_config['count'] != 10 or random_config['seed_base'] != 400000 \
            or random_config['seed_step'] != 100:
        raise ClassicalError('random protocol must be 10 seeds at 400000 + 100*outer_index + j')
    threads = _keys(config['threads'], {'numeric', 'blas', 'openmp'}, 'threads')
    for name, value in threads.items():
        _integer(value, f'thread {name}', 1)
    estimators = _keys(config['estimators'], {'logistic', 'ridge'}, 'estimators')
    logistic = _keys(estimators['logistic'],
                     {'solver', 'tol', 'max_iter', 'l1_ratio', 'class_weight',
                      'fit_intercept'}, 'logistic settings')
    if logistic['solver'] not in ('lbfgs', 'newton-cg', 'newton-cholesky'):
        raise ClassicalError('unsupported deterministic logistic solver')
    _number(logistic['tol'], 'logistic tol', minimum=0)
    _integer(logistic['max_iter'], 'logistic max_iter', 1)
    if _number(logistic['l1_ratio'], 'l1_ratio', 0, 1) != 0.0:
        raise ClassicalError('initial matrix fixes L2 logistic (l1_ratio=0)')
    if logistic['class_weight'] is not None:
        raise ClassicalError('class weighting is outside the initial matrix')
    _bool(logistic['fit_intercept'], 'logistic fit_intercept')
    ridge = _keys(estimators['ridge'], {'solver', 'tol', 'max_iter', 'fit_intercept'},
                  'ridge settings')
    if ridge['solver'] not in ('lsqr', 'sparse_cg'):
        raise ClassicalError('unsupported sparse ridge solver')
    _number(ridge['tol'], 'ridge tol', minimum=0)
    _integer(ridge['max_iter'], 'ridge max_iter', 1)
    _bool(ridge['fit_intercept'], 'ridge fit_intercept')
    _validate_feature_definitions(config['features'])
    models = _keys(config['models'], MODEL_IDS, 'models')
    expected_models = {
        'binary-logistic': ('binary', 'logistic', 'label_gt_1', 'logistic_c'),
        'gain-ridge': ('regression', 'ridge', 'normalized_gain', 'ridge_alpha'),
        'multiclass-logistic': ('multiclass', 'logistic', 'label_1_to_5', 'logistic_c'),
    }
    for model_id, values in expected_models.items():
        model = _keys(models[model_id], {'task', 'estimator', 'target', 'grid'},
                      f'model {model_id}')
        if tuple(model[key] for key in ('task', 'estimator', 'target', 'grid')) != values:
            raise ClassicalError(f'model {model_id} does not match D3')
    policies = _keys(config['policies'], POLICY_ORDER, 'policies')
    expected_compatibility = {
        'all': ['binary-logistic', 'gain-ridge', 'multiclass-logistic'],
        'top-gain': ['gain-ridge', 'multiclass-logistic'],
        'top-probability': ['binary-logistic', 'multiclass-logistic'],
        'top-blend': ['multiclass-logistic'],
        'probability-threshold': ['binary-logistic', 'multiclass-logistic'],
    }
    for policy, model_ids in expected_compatibility.items():
        if policies[policy] != model_ids:
            raise ClassicalError(f'policy compatibility for {policy} does not match D4')
    grids = _keys(config['grids'], {'logistic_c', 'ridge_alpha', 'keep_fractions',
                                    'blend_alphas', 'thresholds'}, 'grids')
    if grids['logistic_c'] != [0.1, 1, 10]:
        raise ClassicalError('logistic C grid must be [0.1, 1, 10]')
    if grids['ridge_alpha'] != [1, 10, 100]:
        raise ClassicalError('ridge alpha grid must be [1, 10, 100]')
    expected_fractions = [f'{value/100:.2f}' for value in range(50, 101, 5)]
    if grids['keep_fractions'] != expected_fractions:
        raise ClassicalError('keep fractions must be 0.50 through 1.00 in 0.05 steps')
    if grids['blend_alphas'] != [0, 0.25, 0.5, 0.75, 1]:
        raise ClassicalError('blend alphas must be [0, 0.25, 0.50, 0.75, 1]')
    expected_thresholds = [f'{value/100:.2f}' for value in range(0, 101, 5)]
    if grids['thresholds'] != expected_thresholds:
        raise ClassicalError('threshold grid must be 0.00 through 1.00 in 0.05 steps')
    tie = _keys(config['tie'], {'absolute_tolerance', 'prefer_order'}, 'tie')
    if _number(tie['absolute_tolerance'], 'tie tolerance', minimum=0) != 1e-12:
        raise ClassicalError('tie tolerance must be 1e-12')
    if tie['prefer_order'] != ['all', 'selection_fraction_desc', 'config_id_lexical']:
        raise ClassicalError('unsupported tie rule')
    ablations = _keys(config['ablations'], {'features', 'remove_metadata_fields'},
                      'ablations')
    if ablations['features'] != ['metadata', 'char-metadata'] \
            or ablations['remove_metadata_fields'] != ['title_length']:
        raise ClassicalError('ablations must remove title length from metadata and char-metadata')
    schema = _keys(config['output_schema'],
                   {'inner_manifest_version', 'results_version', 'comparison_version',
                    'recommendation_version', 'decomposition_version',
                    'errors_version', 'acceptance_version',
                    'prediction_cache_version'}, 'output schema')
    for name, value in schema.items():
        _integer(value, f'output schema {name}', 1)
    _integer(config['search_budget'], 'search_budget', 1)
    probability_tolerance = _number(config['probability_sum_tolerance'],
                                    'probability_sum_tolerance', minimum=0)
    if probability_tolerance <= 0:
        raise ClassicalError('probability_sum_tolerance must be positive')
    if _number(config['numeric_tolerance'], 'numeric_tolerance', minimum=0) != 1e-12:
        raise ClassicalError('numeric_tolerance must be 1e-12')
    return config


def load_config(path):
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ClassicalError(f'cannot read classical configuration {path}: {exc}') from exc
    validate_classical_config(config)
    return config, sha256(path)


@dataclass(frozen=True)
class DevelopmentLabels:
    """Only non-reserved labels exist here; reserved lookups raise."""

    _labels: dict = field(repr=False)
    reserved_ids: frozenset
    reserved_title_groups: frozenset = frozenset()

    @classmethod
    def from_mapping(cls, labels, reserved_ids, reserved_title_groups=()):
        if not isinstance(labels, Mapping):
            raise ClassicalError('labels must be a mapping')
        reserved = frozenset(reserved_ids)
        # Only non-reserved values are ever materialized.
        available = {identity: labels[identity] for identity in labels
                     if identity not in reserved}
        return cls(available, reserved, frozenset(reserved_title_groups))

    def labels_for(self, ids):
        result = {}
        for identity in ids:
            if identity in self.reserved_ids:
                raise FinalLabelAccessError(
                    f'reserved-final label requested for {identity!r}')
            if identity not in self._labels:
                raise FinalLabelAccessError(
                    f'label unavailable for non-development id {identity!r}')
            result[identity] = self._labels[identity]
        return result

    def subset(self, ids):
        return self.labels_for(ids)

    def __contains__(self, identity):
        return identity in self._labels


@dataclass(frozen=True)
class Context:
    config: dict
    config_checksum: str
    foundation_config: dict
    foundation_config_checksum: str
    manifest: dict
    manifest_checksum: str
    baselines: dict
    baselines_checksum: str
    papers: tuple
    guard: DevelopmentLabels
    reserved: frozenset
    inner: dict | None = None
    inner_checksum: str | None = None


def _resolve(path_text):
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def load_foundation(config):
    foundation = config['foundation']
    paths = {name: _resolve(foundation[name]) for name in ('config', 'manifest', 'baselines')}
    checksums = {}
    for name, path in paths.items():
        if not path.is_file():
            raise ClassicalError(f'foundation {name} is missing: {path}')
        actual = sha256(path)
        expected = foundation[f'{name}_sha256']
        if actual != expected:
            raise ClassicalError(f'foundation {name} checksum changed: '
                                 f'expected {expected}, observed {actual}')
        checksums[name] = actual
    try:
        foundation_config = json.loads(paths['config'].read_text(encoding='utf-8'))
        manifest = json.loads(paths['manifest'].read_text(encoding='utf-8'))
        baselines = json.loads(paths['baselines'].read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise ClassicalError(f'invalid foundation JSON: {exc}') from exc
    validate_foundation_config(foundation_config)
    return foundation_config, manifest, baselines, checksums, paths


def check_manifest(manifest, foundation_config, config):
    partitions = manifest.get('partitions')
    if not isinstance(partitions, list):
        raise ClassicalError('foundation manifest has no partitions')
    roles = Counter(partition.get('role') for partition in partitions)
    if roles['reserved-final'] != 1:
        raise ClassicalError('foundation manifest must contain exactly one reserved-final role')
    if roles['development-matched'] != 5 or roles['development-general'] != 5:
        raise ClassicalError('foundation manifest must contain five matched and five general roles')
    if set(roles) - {'reserved-final', 'development-matched', 'development-general'}:
        raise ClassicalError(f'unknown manifest roles: {sorted(set(roles) - {"reserved-final", "development-matched", "development-general"})}')
    if foundation_config['size'] != config['inner']['size']:
        raise ClassicalError('inner size does not match foundation size')
    final = next(partition for partition in partitions
                 if partition['role'] == 'reserved-final')
    reserved = set(final['validation_ids'])
    if len(reserved) != foundation_config['size']:
        raise ClassicalError('reserved-final size mismatch')
    for partition in partitions:
        train, validation = set(partition['train_ids']), set(partition['validation_ids'])
        if train & validation:
            raise ClassicalError(f'{partition["id"]}: training/validation overlap')
        if partition['role'] != 'reserved-final':
            if len(validation) != foundation_config['size']:
                raise ClassicalError(f'{partition["id"]}: validation size mismatch')
            if reserved & (train | validation):
                raise ClassicalError(f'{partition["id"]}: reserved-final overlap')
    dynamic = [partition for partition in partitions if partition['role'] != 'reserved-final']
    by_id = {partition['id']: partition for partition in dynamic}
    if len(by_id) != len(dynamic):
        raise ClassicalError('duplicate development partition ids')
    if set(by_id) != set(config['outer_order']):
        raise ClassicalError('outer_order does not match development partitions')
    if config['outer_order'] != [partition['id'] for partition in dynamic]:
        # The configured outer order is required, not only set equality.
        raise ClassicalError('development partition order does not match outer_order')
    return reserved


def validate_manifest_partitions(manifest, papers, foundation_config, config):
    """Validate roles, sizes, exact complements and title-group separation."""
    reserved = check_manifest(manifest, foundation_config, config)
    records = {paper.id: paper for paper in papers}
    expected_ids = set(records)
    if not reserved.issubset(expected_ids):
        raise ClassicalError('reserved-final ids are absent from training metadata')
    final_groups = {normalize_title(records[identity].title) for identity in reserved}
    for partition in manifest['partitions']:
        train = set(partition['train_ids'])
        validation = set(partition['validation_ids'])
        if not (train | validation).issubset(expected_ids):
            raise ClassicalError(f'{partition["id"]}: unknown training metadata id')
        if partition['role'] == 'reserved-final':
            continue
        if train & reserved or validation & reserved:
            raise ClassicalError(f'{partition["id"]}: reserved-final record present')
        used_titles = {normalize_title(records[identity].title)
                       for identity in train | validation}
        if used_titles & final_groups:
            raise ClassicalError(f'{partition["id"]}: reserved-final title group present')
        if {normalize_title(records[identity].title) for identity in train} & \
                {normalize_title(records[identity].title) for identity in validation}:
            raise ClassicalError(f'{partition["id"]}: title group divided across split')
        if train | validation != expected_ids - reserved:
            raise ClassicalError(f'{partition["id"]}: development complement is not full')
    return reserved


def load_context(config_path, inner_path=None, papers_override=None, labels_override=None):
    config, config_checksum = load_config(config_path)
    foundation_config, manifest, baselines, checksums, paths = load_foundation(config)
    if papers_override is None:
        dataset = load_papers(INPUTS['train.csv'], True)
        papers, labels = dataset.papers, dataset.labels
    else:
        if not isinstance(papers_override, tuple) or labels_override is None:
            raise ClassicalError('override metadata requires an explicit label mapping')
        papers, labels = papers_override, labels_override
    foundation_manifest_checksum = checksums['manifest']
    try:
        replay_manifest(manifest, papers, foundation_config,
                        {name: sha256(path) for name, path in INPUTS.items()},
                        checksums['config'])
    except ValueError as exc:
        raise ClassicalError(f'foundation manifest replay failed: {exc}') from exc
    reserved = validate_manifest_partitions(manifest, papers, foundation_config, config)
    guard = DevelopmentLabels.from_mapping(labels, reserved)
    inner_document = None
    inner_checksum = None
    context = Context(config, config_checksum, foundation_config, checksums['config'],
                      manifest, foundation_manifest_checksum, baselines,
                      checksums['baselines'], tuple(papers), guard, frozenset(reserved))
    if inner_path is not None:
        inner_document, inner_checksum = load_inner_manifest(inner_path, context)
        context = Context(**{**context.__dict__, 'inner': inner_document,
                             'inner_checksum': inner_checksum})
    return context


def _partition(context, outer_id):
    for partition in context.manifest['partitions']:
        if partition['id'] == outer_id:
            if partition['role'] not in DEVELOPMENT_ROLES:
                raise ClassicalError(f'reserved-final/unknown role cannot be used: {outer_id}')
            return partition
    raise ClassicalError(f'unknown outer partition {outer_id!r}')


def _records(papers):
    return {paper.id: paper for paper in papers}


def inner_seed(config, outer_index, index):
    return config['inner']['seed_base'] + config['inner']['seed_step'] * outer_index + index


def random_seed(config, outer_index, index):
    return config['random']['seed_base'] + config['random']['seed_step'] * outer_index + index


def prepare_protocol(context):
    """Create the 30 shared inner partitions from metadata-only assignment."""
    config = context.config
    records = _records(context.papers)
    groups = title_groups(context.papers)
    partitions = []
    for outer_index, outer_id in enumerate(config['outer_order']):
        outer = _partition(context, outer_id)
        role = outer['role']
        quotas = config['inner']['quotas'][role]
        outer_training = tuple(records[identity] for identity in outer['train_ids'])
        for index in range(config['inner']['count']):
            seed = inner_seed(config, outer_index, index)
            try:
                training_ids, validation_ids = assign(
                    outer_training, config['inner']['size'], seed, quotas,
                    config['search_budget'])
            except (Infeasible, SearchExhausted) as exc:
                raise ClassicalError(f'{outer_id} inner {index}: {exc}') from exc
            if len(validation_ids) != config['inner']['size']:
                raise ClassicalError(f'{outer_id} inner {index}: wrong validation size')
            if len(training_ids) + len(validation_ids) != len(outer_training):
                raise ClassicalError(f'{outer_id} inner {index}: incomplete complement')
            if set(training_ids) & set(validation_ids):
                raise ClassicalError(f'{outer_id} inner {index}: training/validation overlap')
            if set(validation_ids) & set(outer['validation_ids']):
                raise ClassicalError(f'{outer_id} inner {index}: outer report overlap')
            if set(training_ids + validation_ids) & context.reserved:
                raise ClassicalError(f'{outer_id} inner {index}: reserved-final overlap')
            if any({paper.id for paper in group} & set(training_ids) and
                   {paper.id for paper in group} & set(validation_ids)
                   for group in groups.values()):
                raise ClassicalError(f'{outer_id} inner {index}: divided title group')
            partitions.append({
                'id': f'{outer_id}-inner-{index}',
                'parent_outer_id': outer_id, 'parent_outer_index': outer_index,
                'parent_role': role, 'parent_outer_seed': outer['seed'],
                'index': index, 'seed': seed,
                'normalization': NORMALIZATION,
                'quotas': None if quotas is None else dict(quotas),
                'train_ids': list(training_ids),
                'validation_ids': list(validation_ids),
                'n_training': len(training_ids),
                'n_validation': len(validation_ids),
                'outer_training_size': len(outer_training),
                'train_venues': dict(sorted(Counter(records[i].venue for i in training_ids).items())),
                'validation_venues': dict(sorted(Counter(records[i].venue for i in validation_ids).items())),
                'retained_iclp_training_rows': sum(records[i].venue == 'iclp' for i in training_ids),
            })
    overlaps = []
    for left_index, left in enumerate(partitions):
        for right in partitions[left_index+1:]:
            overlaps.append({'left': left['id'], 'right': right['id'],
                             'validation_id_overlap': len(set(left['validation_ids'])
                                                          & set(right['validation_ids']))})
    checks = {
        'inner_partition_count': len(partitions),
        'validation_sizes': sorted({partition['n_validation'] for partition in partitions}),
        'training_sizes': sorted({partition['n_training'] for partition in partitions}),
        'full_complements': all(partition['n_training'] + partition['n_validation']
                                == partition['outer_training_size']
                                for partition in partitions),
        'groups_intact': all(
            not ({paper.id for paper in group} & set(partition['train_ids'])
                 and {paper.id for paper in group} & set(partition['validation_ids']))
            for partition in partitions for group in groups.values()),
        'zero_parent_outer_report_overlap': all(
            not (set(partition['validation_ids'])
                 & set(_partition(context, partition['parent_outer_id'])['validation_ids']))
            for partition in partitions),
        'zero_final_overlap': all(
            not ((set(partition['train_ids']) | set(partition['validation_ids']))
                 & context.reserved) for partition in partitions),
        'retained_iclp_training_rows': {
            partition['id']: partition['retained_iclp_training_rows']
            for partition in partitions},
    }
    return {
        'schema_version': config['output_schema']['inner_manifest_version'],
        'kind': 'classical shared inner partitions',
        'protocol_version': config['protocol_version'],
        'normalization': NORMALIZATION,
        'unicode_version': unicodedata.unidata_version,
        'metadata_fingerprint': metadata_fingerprint(context.papers),
        'foundation_config_sha256': context.foundation_config_checksum,
        'foundation_manifest_sha256': context.manifest_checksum,
        'configuration_checksum': context.config_checksum,
        'input_checksums': {name: sha256(path) for name, path in INPUTS.items()},
        'outer_order': list(config['outer_order']),
        'inner_protocol': dict(config['inner']),
        'partitions': partitions,
        'overlaps': overlaps,
        'checks': checks,
    }


def validate_inner_manifest(document, context):
    expected = prepare_protocol(context)
    if document != expected:
        raise ClassicalError('inner-splits replay failed: changed metadata, '
                             'configuration, seeds, quotas or memberships')
    return document


def load_inner_manifest(path, context):
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ClassicalError(f'cannot read inner-splits manifest {path}: {exc}') from exc
    validate_inner_manifest(document, context)
    return document, sha256(path)


@dataclass
class PredictionCache:
    directory: Path
    config: dict
    config_checksum: str
    foundation_config_checksum: str
    manifest_checksum: str
    input_checksums: dict
    lock_checksum: str
    source_hash: str
    saved: int = 0
    loaded: int = 0

    def _key(self, model_id, feature_id, outer_index, outer, inner_parts,
             variant=None):
        material = {
            'schema_version': self.config['output_schema']['prediction_cache_version'],
            'protocol_version': self.config['protocol_version'],
            'model_id': model_id, 'feature_id': feature_id,
            'outer_id': outer['id'], 'outer_index': outer_index,
            'outer_train_sha256': fingerprint(list(outer['train_ids'])),
            'outer_validation_sha256': fingerprint(list(outer['validation_ids'])),
            'inner': [{'index': part['index'], 'seed': part['seed'],
                       'train_sha256': fingerprint(list(part['train_ids'])),
                       'validation_sha256': fingerprint(list(part['validation_ids']))}
                      for part in inner_parts],
            'variant': variant,
            'input_checksums': self.input_checksums,
            'foundation_config_sha256': self.foundation_config_checksum,
            'foundation_manifest_sha256': self.manifest_checksum,
            'configuration_checksum': self.config_checksum,
            'lock_checksum': self.lock_checksum,
            'source_implementation_fingerprint': self.source_hash,
            'feature_definition': self.config['features'][feature_id],
            'model_definition': self.config['models'][model_id],
            'estimators': self.config['estimators'],
        }
        return fingerprint(material)

    def path(self, model_id, feature_id, outer_id):
        return self.directory / f'{model_id}__{feature_id}__{outer_id}.json.gz'

    def load(self, path, key):
        if not path.exists():
            return None
        try:
            with gzip.open(path, 'rt', encoding='utf-8') as handle:
                document = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ClassicalError(f'corrupt prediction cache {path}: {exc}') from exc
        if not isinstance(document, dict) or document.get('key') != key:
            raise ClassicalError(f'prediction cache fingerprint mismatch: {path}')
        if document.get('schema_version') != \
                self.config['output_schema']['prediction_cache_version']:
            raise ClassicalError(f'prediction cache schema mismatch: {path}')
        self.loaded += 1
        return document

    def save(self, path, document):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(document, sort_keys=True, allow_nan=False,
                             separators=(',', ':')).encode('utf-8')
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(gzip.compress(payload, compresslevel=6))
            os.replace(temporary, path)
            self.saved += 1
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def implementation_fingerprint():
    files = sorted((ROOT / 'src' / 'reading_priority').glob('*.py'))
    material = [{'name': path.name, 'sha256': sha256(path)} for path in files]
    return fingerprint(material)


def source_implementation_fingerprint():
    return implementation_fingerprint()


def _hkey(value):
    return f'{float(value):g}'


def _summarise(values):
    return {
        'mean': statistics.mean(values),
        'sample_sd': statistics.stdev(values) if len(values) > 1 else 0.0,
        'min': min(values),
        'max': max(values),
        'n': len(values),
    }


def _metric_summary(metrics_rows):
    return {metric: _summarise([row[metric] for row in metrics_rows]) for metric in METRICS}


def _prediction_utilities(payload):
    ids = tuple(payload['ids'])
    utilities = {}
    for field in ('p_positive', 'expected_gain'):
        values = payload.get(field)
        if values is not None:
            utilities[field] = dict(zip(ids, (float(value) for value in values)))
    return ids, utilities


def _evaluate_priority(guard, ids, priority):
    labels = guard.labels_for(ids)
    truth = [(identity, labels[identity]) for identity in ids]
    return evaluate(truth, list(priority.items()))


def _apply_and_score(guard, ids, utilities, model_id, policy_family, params):
    result = apply_policy(ids, utilities, model_id, policy_family, **params)
    metrics = _evaluate_priority(guard, ids, result.priority)
    return result, metrics


def _choose(candidates, tolerance):
    if not candidates:
        raise ClassicalError('no candidate can be chosen')
    best = max(candidate['mean_score'] for candidate in candidates)
    close = [candidate for candidate in candidates
             if best - candidate['mean_score'] <= tolerance]
    close.sort(key=lambda candidate: (
        0 if candidate['policy_family'] == 'all' else 1,
        -candidate['mean_selection_fraction'],
        candidate['config_id']))
    return close[0]


def _tune_family(config, model_id, inner_entries, guard):
    grid = config['grids'][config['models'][model_id]['grid']]
    configurations = policy_configs(model_id, config['grids'])
    tolerance = config['tie']['absolute_tolerance']
    surface = {}
    candidates = []
    for hyperparameter in grid:
        key = _hkey(hyperparameter)
        surface[key] = {}
        for configuration in configurations:
            scores, fractions = [], []
            for entry in inner_entries:
                payload = entry['fits'][key]
                ids, utilities = _prediction_utilities(payload)
                result, metrics = _apply_and_score(
                    guard, ids, utilities, model_id,
                    configuration['policy_family'], configuration['params'])
                scores.append(metrics.score)
                fractions.append(result.selection_fraction)
            mean_score = math.fsum(scores) / len(scores)
            mean_fraction = math.fsum(fractions) / len(fractions)
            surface[key][configuration['config_id']] = {
                'policy_family': configuration['policy_family'],
                'params': dict(configuration['params']),
                'per_inner_scores': scores,
                'per_inner_selection_fractions': fractions,
                'mean_score': mean_score,
                'mean_selection_fraction': mean_fraction,
            }
            candidates.append({
                'hyperparameter': float(hyperparameter),
                'hyperparameter_key': key,
                'policy_family': configuration['policy_family'],
                'policy_id': configuration['config_id'],
                'params': dict(configuration['params']),
                'mean_score': mean_score,
                'mean_selection_fraction': mean_fraction,
                'config_id': f"{configuration['config_id']}@h={key}",
            })
    chosen = _choose(candidates, tolerance)
    policy_rows = {}
    for family in POLICY_ORDER:
        family_candidates = [candidate for candidate in candidates
                             if candidate['hyperparameter_key'] == chosen['hyperparameter_key']
                             and candidate['policy_family'] == family]
        if family_candidates:
            policy_rows[family] = _choose(family_candidates, tolerance)
    return surface, chosen, policy_rows


def _inner_prediction_entries(config, model_id, feature_id, inner_parts, records,
                              guard, feature_extra_fields):
    spec = resolve_feature_spec(feature_id, config['features'], feature_extra_fields)
    grid = config['grids'][config['models'][model_id]['grid']]
    entries = []
    counts = {'feature_inner': 0, 'model_inner': 0}
    n_features = None
    for part in inner_parts:
        train_papers = tuple(records[identity] for identity in part['train_ids'])
        validation_papers = tuple(records[identity] for identity in part['validation_ids'])
        pipeline = FittedFeatures(spec).fit(train_papers)
        counts['feature_inner'] += 1
        train_matrix = pipeline.transform(train_papers)
        validation_matrix = pipeline.transform(validation_papers)
        n_features = train_matrix.shape[1]
        labels = guard.labels_for(part['train_ids'])
        fits = {}
        for hyperparameter in grid:
            prediction = fit_predict(
                model_id, train_matrix, [labels[identity] for identity in part['train_ids']],
                validation_matrix, part['validation_ids'],
                hyperparameter=hyperparameter, estimators=config['estimators'],
                probability_tolerance=config['probability_sum_tolerance'])
            counts['model_inner'] += 1
            fits[_hkey(hyperparameter)] = prediction.payload()
        entries.append({'index': part['index'], 'seed': part['seed'],
                        'train_sha256': fingerprint(list(part['train_ids'])),
                        'validation_sha256': fingerprint(list(part['validation_ids'])),
                        'train_ids': list(part['train_ids']),
                        'validation_ids': list(part['validation_ids']),
                        'fits': fits})
    return entries, counts, n_features


def _outer_prediction(config, model_id, feature_id, hyperparameter_key, outer,
                      records, guard, feature_extra_fields):
    spec = resolve_feature_spec(feature_id, config['features'], feature_extra_fields)
    train_papers = tuple(records[identity] for identity in outer['train_ids'])
    validation_papers = tuple(records[identity] for identity in outer['validation_ids'])
    pipeline = FittedFeatures(spec).fit(train_papers)
    train_matrix = pipeline.transform(train_papers)
    validation_matrix = pipeline.transform(validation_papers)
    labels = guard.labels_for(outer['train_ids'])
    grid = config['grids'][config['models'][model_id]['grid']]
    matching = [value for value in grid if _hkey(value) == hyperparameter_key]
    if len(matching) != 1:
        raise ClassicalError(f'unknown hyperparameter key {hyperparameter_key!r}')
    prediction = fit_predict(
        model_id, train_matrix, [labels[identity] for identity in outer['train_ids']],
        validation_matrix, outer['validation_ids'],
        hyperparameter=matching[0], estimators=config['estimators'],
        probability_tolerance=config['probability_sum_tolerance'])
    return prediction, {'feature_outer': 1, 'model_outer': 1}, train_matrix.shape[1]


def _validate_cached_inner(document, inner_parts):
    entries = document.get('inner')
    if not isinstance(entries, list) or len(entries) != len(inner_parts):
        raise ClassicalError('prediction cache inner entry count mismatch')
    for entry, part in zip(entries, inner_parts):
        if entry.get('index') != part['index'] or entry.get('seed') != part['seed']:
            raise ClassicalError('prediction cache inner seed/index mismatch')
        if entry.get('validation_ids') != list(part['validation_ids']) \
                or entry.get('train_ids') != list(part['train_ids']):
            raise ClassicalError('prediction cache inner membership mismatch')
        fits = entry.get('fits')
        if not isinstance(fits, dict):
            raise ClassicalError('prediction cache inner fits are missing')
        for payload in fits.values():
            prediction = prediction_from_payload(payload)
            if tuple(prediction.ids) != tuple(part['validation_ids']):
                raise ClassicalError('prediction cache inner id mismatch')
    return entries


def _validate_cached_outer(document, outer):
    cached = document.get('outer')
    if cached is None:
        return None
    if cached.get('validation_ids') != list(outer['validation_ids']):
        raise ClassicalError('prediction cache outer membership mismatch')
    prediction_from_payload(cached['prediction'])
    return cached


def _policy_results_for_outer(config, model_id, policy_rows, ids, utilities, guard):
    results = {}
    for family, chosen in policy_rows.items():
        result, metrics = _apply_and_score(guard, ids, utilities, model_id,
                                           family, chosen['params'])
        results[family] = {
            'policy_family': family,
            'config_id': chosen['policy_id'],
            'params': dict(chosen['params']),
            'inner_mean_score': chosen['mean_score'],
            'inner_mean_selection_fraction': chosen['mean_selection_fraction'],
            'metrics': metrics.__dict__.copy(),
            'n_selected': len(result.selected_ids),
        }
    return results


def _family_summary(outer_results):
    summary = {}
    for role in DEVELOPMENT_ROLES:
        rows = [row for row in outer_results if row['role'] == role]
        if not rows:
            continue
        policy_rows = {}
        for family in POLICY_ORDER:
            metrics = [row['policy_results'][family]['metrics'] for row in rows
                       if family in row['policy_results']]
            if metrics:
                policy_rows[family] = _metric_summary(metrics)
        summary[role] = {
            'n_splits': len(rows),
            'primary': _metric_summary([row['primary_metrics'] for row in rows]),
            'policies': policy_rows,
            'chosen_hyperparameters': dict(sorted(Counter(
                row['chosen_hyperparameter_key'] for row in rows).items())),
            'chosen_policy_ids': dict(sorted(Counter(
                row['chosen_policy_id'] for row in rows).items())),
            'chosen_policy_families': dict(sorted(Counter(
                row['chosen_policy_family'] for row in rows).items())),
        }
    return summary


def _expected_fits_simple(config):
    families = len(MODEL_ORDER) * len(FEATURE_ORDER)
    outers = len(config['outer_order'])
    folds = config['inner']['count']
    hyperparameters = sum(len(config['grids'][config['models'][model_id]['grid']])
                         for model_id in MODEL_ORDER)
    return {
        'model_inner': outers * folds * len(FEATURE_ORDER) * hyperparameters,
        'model_outer': families * outers,
        'feature_inner': families * outers * folds,
        'feature_outer': families * outers,
        'ablation_model': len(config['ablations']['features']) * len(MODEL_ORDER) * outers,
        'ablation_feature': len(config['ablations']['features']) * len(MODEL_ORDER) * outers,
    }


def _run_ablations(context, families, cache, resume=True):
    config = context.config
    records = _records(context.papers)
    removed = tuple(config['ablations']['remove_metadata_fields'])
    output = []
    for model_id in MODEL_ORDER:
        for feature_id in config['ablations']['features']:
            parent = families[f'{model_id}/{feature_id}']
            control_id = f'{model_id}/{feature_id}-no-title-length'
            outer_rows = []
            counts = {'feature_outer': 0, 'model_outer': 0}
            for outer_result in parent['outer_results']:
                outer = _partition(context, outer_result['outer_id'])
                variant = {'removed_metadata_fields': list(removed)}
                cache_path = cache.path(model_id, feature_id + '-no-title-length',
                                        outer_result['outer_id'])
                key = cache._key(model_id, feature_id, outer_result['outer_index'],
                                 outer, [], variant=variant)
                document = cache.load(cache_path, key) if resume else None
                if document is not None:
                    if document.get('validation_ids') != list(outer['validation_ids']):
                        raise ClassicalError(f'{control_id}: cache outer membership mismatch')
                    prediction = prediction_from_payload(document['prediction'])
                    n_features = document['n_features']
                else:
                    prediction, fit_counts, n_features = _outer_prediction(
                        config, model_id, feature_id,
                        outer_result['chosen_hyperparameter_key'], outer, records,
                        context.guard, removed)
                    counts['feature_outer'] += fit_counts['feature_outer']
                    counts['model_outer'] += fit_counts['model_outer']
                    cache.save(cache_path, {
                        'schema_version': config['output_schema']['prediction_cache_version'],
                        'key': key, 'family_id': control_id, 'model_id': model_id,
                        'feature_id': feature_id,
                        'outer_id': outer_result['outer_id'],
                        'outer_index': outer_result['outer_index'],
                        'validation_ids': list(outer['validation_ids']),
                        'prediction': prediction.payload(),
                        'n_features': n_features,
                        'removed_metadata_fields': list(removed),
                    })
                ids, utilities = _prediction_utilities(prediction.payload())
                parent_utilities = outer_result['predictions']
                parent_ids = tuple(parent_utilities['ids'])
                if parent_ids != ids:
                    raise ClassicalError(f'{control_id}: parent/control id mismatch')
                parent_utils = {field: dict(zip(parent_ids, values))
                                for field, values in parent_utilities.items()
                                if field in ('p_positive', 'expected_gain') and values is not None}
                control_policy, control_metrics = _apply_and_score(
                    context.guard, ids, utilities, model_id,
                    outer_result['chosen_policy_family'], outer_result['chosen_params'])
                parent_policy, parent_metrics = _apply_and_score(
                    context.guard, parent_ids, parent_utils, model_id,
                    outer_result['chosen_policy_family'], outer_result['chosen_params'])
                control_all, control_all_metrics = _apply_and_score(
                    context.guard, ids, utilities, model_id, 'all', {})
                parent_all, parent_all_metrics = _apply_and_score(
                    context.guard, parent_ids, parent_utils, model_id, 'all', {})
                control_mask = set(control_policy.selected_ids)
                parent_mask = set(parent_policy.selected_ids)
                outer_rows.append({
                    'outer_id': outer_result['outer_id'],
                    'role': outer_result['role'],
                    'chosen_hyperparameter': outer_result['chosen_hyperparameter'],
                    'chosen_policy_id': outer_result['chosen_policy_id'],
                    'control_metrics_selected': control_metrics.__dict__.copy(),
                    'parent_metrics_selected': parent_metrics.__dict__.copy(),
                    'delta_selected': {metric: getattr(control_metrics, metric)
                                       - getattr(parent_metrics, metric) for metric in METRICS},
                    'control_metrics_all': control_all_metrics.__dict__.copy(),
                    'parent_metrics_all': parent_all_metrics.__dict__.copy(),
                    'delta_all': {metric: getattr(control_all_metrics, metric)
                                  - getattr(parent_all_metrics, metric) for metric in METRICS},
                    'changed_inclusion_count_selected': len(control_mask ^ parent_mask),
                    'changed_inclusion_count_all': len(set(control_all.selected_ids)
                                                       ^ set(parent_all.selected_ids)),
                    'n_features': n_features,
                })
            summary = {}
            for role in DEVELOPMENT_ROLES:
                rows = [row for row in outer_rows if row['role'] == role]
                if rows:
                    summary[role] = {
                        'n_splits': len(rows),
                        'delta_selected': {metric: _summarise(
                            [row['delta_selected'][metric] for row in rows]) for metric in METRICS},
                        'delta_all': {metric: _summarise(
                            [row['delta_all'][metric] for row in rows]) for metric in METRICS},
                        'changed_inclusion_count_selected': _summarise(
                            [row['changed_inclusion_count_selected'] for row in rows]),
                    }
            output.append({
                'control_id': control_id, 'model_id': model_id,
                'feature_id': feature_id, 'parent_family_id': parent['family_id'],
                'removed_metadata_fields': list(config['ablations']['remove_metadata_fields']),
                'in_candidate_search': False,
                'fits': counts,
                'outer_results': outer_rows,
                'summary': summary,
            })
    return output


def _foundation_venue_mean(context):
    split_results = context.baselines.get('results', {}).get('per_split')
    if not isinstance(split_results, list):
        raise ClassicalError('foundation baselines lack per-split results')
    output = {}
    for split in split_results:
        metrics = next((policy['metrics'] for policy in split.get('policies', [])
                        if policy.get('policy') == 'venue-mean'), None)
        if metrics is None:
            raise ClassicalError(f'foundation baselines lack venue-mean for {split.get("split_id")}')
        output[split['split_id']] = metrics
    for outer_id in context.config['outer_order']:
        if outer_id not in output:
            raise ClassicalError(f'foundation baselines lack outer split {outer_id}')
    return output


def run_nested(context, inner_document, cache_directory=None, *, resume=True,
               provenance=None, progress=None):
    """Execute the frozen 15-family nested matrix; all labels flow through guard."""
    config = context.config
    started = time.perf_counter()
    validate_inner_manifest(inner_document, context)
    records = _records(context.papers)
    cache_directory = Path(cache_directory) if cache_directory else \
        ROOT / 'artifacts/change02/predictions'
    cache = PredictionCache(
        cache_directory, config, context.config_checksum,
        context.foundation_config_checksum, context.manifest_checksum,
        {name: sha256(path) for name, path in INPUTS.items()},
        sha256(ROOT / 'uv.lock'), source_implementation_fingerprint())
    inner_by_outer = {}
    for partition in inner_document['partitions']:
        inner_by_outer.setdefault(partition['parent_outer_id'], []).append(partition)
    for value in inner_by_outer.values():
        value.sort(key=lambda part: part['index'])
    tolerance = config['tie']['absolute_tolerance']
    families = {}
    fit_totals = {'feature_inner': 0, 'model_inner': 0, 'feature_outer': 0,
                  'model_outer': 0, 'ablation_feature': 0, 'ablation_model': 0}
    for model_id in MODEL_ORDER:
        for feature_id in FEATURE_ORDER:
            family_id = f'{model_id}/{feature_id}'
            if progress:
                progress(f'family {family_id}')
            outer_results = []
            for outer_index, outer_id in enumerate(config['outer_order']):
                outer = _partition(context, outer_id)
                inner_parts = inner_by_outer[outer_id]
                cache_path = cache.path(model_id, feature_id, outer_id)
                key = cache._key(model_id, feature_id, outer_index, outer, inner_parts)
                if resume:
                    document = cache.load(cache_path, key)
                else:
                    # Explicit refit: replace even an incompatible cache document.
                    document = None
                family_fits = {'feature_inner': 0, 'model_inner': 0,
                               'feature_outer': 0, 'model_outer': 0}
                if document is None:
                    entries, counts, n_features = _inner_prediction_entries(
                        config, model_id, feature_id, inner_parts, records,
                        context.guard, ())
                    family_fits['feature_inner'] += counts['feature_inner']
                    family_fits['model_inner'] += counts['model_inner']
                    document = {
                        'schema_version': config['output_schema']['prediction_cache_version'],
                        'key': key, 'family_id': family_id, 'model_id': model_id,
                        'feature_id': feature_id, 'outer_id': outer_id,
                        'outer_index': outer_index, 'inner': entries,
                        'outer': None, 'n_features': n_features,
                        'diagnostic_only': False, 'deployable': True,
                    }
                    cache.save(cache_path, document)
                else:
                    entries = _validate_cached_inner(document, inner_parts)
                    n_features = document.get('n_features')
                surface, chosen, policy_rows = _tune_family(
                    config, model_id, entries, context.guard)
                cached_outer = _validate_cached_outer(document, outer)
                if cached_outer is None:
                    prediction, counts, outer_features = _outer_prediction(
                        config, model_id, feature_id, chosen['hyperparameter_key'],
                        outer, records, context.guard, ())
                    family_fits['feature_outer'] += counts['feature_outer']
                    family_fits['model_outer'] += counts['model_outer']
                    document['outer'] = {
                        'hyperparameter': chosen['hyperparameter'],
                        'hyperparameter_key': chosen['hyperparameter_key'],
                        'validation_ids': list(outer['validation_ids']),
                        'prediction': prediction.payload(),
                    }
                    document['n_features'] = outer_features
                    cache.save(cache_path, document)
                    outer_n_features = outer_features
                else:
                    if cached_outer.get('hyperparameter_key') != chosen['hyperparameter_key']:
                        raise ClassicalError(
                            f'{family_id} {outer_id}: cached outer hyperparameter '
                            f'{cached_outer.get("hyperparameter_key")} does not match '
                            f'inner-selected {chosen["hyperparameter_key"]}')
                    prediction = prediction_from_payload(cached_outer['prediction'])
                    outer_n_features = document.get('n_features')
                    if not isinstance(outer_n_features, int) or outer_n_features < 1:
                        raise ClassicalError('cached output feature count is invalid')
                ids, utilities = _prediction_utilities(prediction.payload())
                if tuple(ids) != tuple(outer['validation_ids']):
                    raise ClassicalError(f'{family_id} {outer_id}: prediction id mismatch')
                policy_results = _policy_results_for_outer(
                    config, model_id, policy_rows, ids, utilities, context.guard)
                chosen_family = chosen['policy_family']
                if chosen_family not in policy_results:
                    raise ClassicalError(f'{family_id} {outer_id}: missing chosen policy result')
                primary_result, primary_metrics = _apply_and_score(
                    context.guard, ids, utilities, model_id,
                    chosen_family, chosen['params'])
                for name, value in family_fits.items():
                    fit_totals[name] += value
                outer_results.append({
                    'outer_id': outer_id, 'outer_index': outer_index,
                    'role': outer['role'], 'outer_seed': outer['seed'],
                    'n_training': len(outer['train_ids']),
                    'n_validation': len(outer['validation_ids']),
                    'chosen_hyperparameter': chosen['hyperparameter'],
                    'chosen_hyperparameter_key': chosen['hyperparameter_key'],
                    'chosen_policy_id': chosen['policy_id'],
                    'chosen_policy_family': chosen_family,
                    'chosen_params': dict(chosen['params']),
                    'inner_mean_score': chosen['mean_score'],
                    'inner_mean_selection_fraction': chosen['mean_selection_fraction'],
                    'policy_results': policy_results,
                    'primary_metrics': primary_metrics.__dict__.copy(),
                    'primary_priorities': sorted(primary_result.priority.items()),
                    'predictions': {
                        'ids': list(ids),
                        'p_positive': None if 'p_positive' not in utilities else
                        [utilities['p_positive'][identity] for identity in ids],
                        'expected_gain': None if 'expected_gain' not in utilities else
                        [utilities['expected_gain'][identity] for identity in ids],
                    },
                    'tuning': surface,
                    'fits': family_fits,
                    'n_features': outer_n_features,
                })
            families[family_id] = {
                'family_id': family_id, 'model_id': model_id,
                'feature_id': feature_id,
                'feature_definition': resolve_feature_spec(
                    feature_id, config['features'], ()).definition(),
                'complete': len(outer_results) == len(config['outer_order']),
                'outer_results': outer_results,
                'summary': _family_summary(outer_results),
            }
    complete = [family for family in families.values() if family['complete']]
    if len(families) != len(MODEL_ORDER) * len(FEATURE_ORDER) or \
            len(complete) != len(MODEL_ORDER) * len(FEATURE_ORDER):
        raise ClassicalError('incomplete classical family matrix')
    nested_rows = []
    for outer_index, outer_id in enumerate(config['outer_order']):
        candidates = []
        for family in complete:
            row = next(row for row in family['outer_results']
                       if row['outer_id'] == outer_id)
            candidates.append({
                'family_id': family['family_id'], 'model_id': family['model_id'],
                'feature_id': family['feature_id'],
                'policy_family': row['chosen_policy_family'],
                'mean_score': row['inner_mean_score'],
                'mean_selection_fraction': row['inner_mean_selection_fraction'],
                'config_id': f"{family['family_id']}|{row['chosen_policy_id']}",
                'outer_row': row,
            })
        chosen = _choose(candidates, tolerance)
        row = chosen['outer_row']
        nested_rows.append({
            'outer_id': outer_id, 'role': row['role'],
            'family_id': chosen['family_id'], 'model_id': chosen['model_id'],
            'feature_id': chosen['feature_id'],
            'chosen_policy_id': row['chosen_policy_id'],
            'inner_mean_score': row['inner_mean_score'],
            'metrics': row['primary_metrics'],
        })
    nested_summary = {}
    for role in DEVELOPMENT_ROLES:
        rows = [row for row in nested_rows if row['role'] == role]
        if rows:
            nested_summary[role] = {
                'n_splits': len(rows),
                'primary': _metric_summary([row['metrics'] for row in rows]),
                'chosen_families': dict(sorted(Counter(
                    row['family_id'] for row in rows).items())),
            }
    ablations = _run_ablations(context, families, cache, resume=resume)
    for ablation in ablations:
        fit_totals['ablation_feature'] += ablation['fits']['feature_outer']
        fit_totals['ablation_model'] += ablation['fits']['model_outer']
    expected = _expected_fits_simple(config)
    elapsed = time.perf_counter() - started
    result = {
        'schema_version': config['output_schema']['results_version'],
        'kind': 'classical nested development comparison',
        'protocol_version': config['protocol_version'],
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
        'public_feedback': 'none used',
        'development_selection_optimism':
            'The family recommendation and its matched/general means are selected from '
            'these same development comparisons; they are not independent final estimates.',
        'uncertainty':
            'The ten development holdouts overlap. Variability is descriptive, not an '
            'independent-observation inference; no naive t-test or confidence claim is made.',
        'protocol': config,
        'foundation': {
            'config_sha256': context.foundation_config_checksum,
            'manifest_sha256': context.manifest_checksum,
            'baselines_sha256': context.baselines_checksum,
            'n_development_partitions': len(config['outer_order']),
            'final_partition': 'reserved and unmeasured',
        },
        'inner_manifest': {
            'schema_version': inner_document['schema_version'],
            'n_partitions': len(inner_document['partitions']),
            'metadata_fingerprint': inner_document['metadata_fingerprint'],
            'configuration_checksum': inner_document['configuration_checksum'],
        },
        'families': [families[f"{model_id}/{feature_id}"]
                     for model_id in MODEL_ORDER for feature_id in FEATURE_ORDER],
        'nested_winner': {'outer_results': nested_rows, 'summary': nested_summary},
        'ablations': ablations,
        'foundation_venue_mean': _foundation_venue_mean(context),
        'prediction_cache': {'directory': str(cache_directory),
                             'loaded_documents': cache.loaded,
                             'saved_documents': cache.saved},
        'fits': {'expected': expected, 'actual': fit_totals},
        'checks': {
            'required_families': len(MODEL_ORDER) * len(FEATURE_ORDER),
            'complete_families': len(complete),
            'outer_splits': len(config['outer_order']),
            'family_outer_evaluations': sum(len(family['outer_results'])
                                            for family in complete),
            'ablation_controls': len(ablations),
            'final_labels_accessed': False,
            'final_performance_measured': False,
            'test_predictions_created': False,
            'submission_created': False,
        },
        'provenance': provenance or {},
        'runtime': {'started_utc': datetime.now(timezone.utc).isoformat(),
                    'elapsed_seconds': elapsed},
    }
    return result
