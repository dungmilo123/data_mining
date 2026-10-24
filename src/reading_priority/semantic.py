"""Frozen Change 03 protocol, separate from the closed classical runner.

Only reference locations may vary within protocol v1; scientific settings are
closed and checked recursively. Changing the experiment requires a visible
protocol revision, rather than an unnoticed extra search dimension.
"""
from __future__ import annotations

from copy import deepcopy
import statistics
import time
import resource
import json
from pathlib import Path

from .data import ROOT, sha256


class SemanticError(ValueError):
    """Invalid semantic protocol, reference, cache or incomplete execution."""


REPRESENTATIONS = ('char', 'mpnet', 'bge', 'mpnet-char', 'bge-char')
HEADS = ('ridge', 'kernel-ridge', 'svr')
POLICIES = ('all', 'top-gain', 'top-probability', 'top-blend')
OUTER_ORDER = tuple([f'development-matched-{i}' for i in range(5)]
                    + [f'development-general-{i}' for i in range(100, 105)])
ENCODERS = {
    'mpnet': {
        'model': 'sentence-transformers/all-mpnet-base-v2',
        'revision': 'e8c3b32edf5434bc2275fc9bab85f82640a19130',
        'dimension': 768, 'pooling': 'mean', 'max_tokens': 384,
        'license': 'Apache-2.0',
    },
    'bge': {
        'model': 'BAAI/bge-base-en-v1.5',
        'revision': 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a',
        'dimension': 768, 'pooling': 'cls', 'max_tokens': 512,
        'license': 'MIT',
    },
}
CHAR = {'kind': 'tfidf', 'analyzer': 'char_wb', 'ngram_range': [2, 5],
        'lowercase': True, 'min_df': 2, 'max_features': 50000,
        'norm': 'l2', 'sublinear_tf': False}

# The reference digests identify the original saved evidence, not a new fit.
REFERENCE_DEFAULTS = {
    'classical_config': {
        'path': 'experiments/classical.json',
        'sha256': '57306bc585d0afc53c3d063ca50dc9aafe6ae1aa0c654eb36aadf8129bbce5e1'},
    'inner_manifest': {
        'path': 'artifacts/change02/inner-splits.json',
        'sha256': '2bdb3cb9d0b6b5d91cf55b26e7e784a3fc5925318504d9889ccf3f85436f9ef7'},
    'classical_results': {
        'path': 'artifacts/change02/results.json',
        'sha256': '0715b29d6affbd04cb6a94d9928b54b7b96902dd1c1c4ad9e2fbd61289598afa'},
    'classical_recommendation': {
        'path': 'artifacts/change02/recommendation.json',
        'sha256': '4b0404061abae397b55a2eacd96997daa6ec2f4658976b200c4f09e8da6c1db8'},
}


def protocol_defaults():
    """Return a fresh JSON-compatible declaration of all bounded decisions."""
    return {
        'version': 1, 'protocol_version': 'semantic-nested-v1',
        'references': deepcopy(REFERENCE_DEFAULTS),
        'outer_order': list(OUTER_ORDER),
        'representations': list(REPRESENTATIONS), 'heads': list(HEADS),
        'char': deepcopy(CHAR),
        'hybrid': {'block_weights': [1.0, 1.0], 'row_normalization': 'l2'},
        'encoders': deepcopy(ENCODERS),
        'inference': {
            'device': 'cpu', 'dtype': 'float32', 'normalize_embeddings': True,
            'prompt': '', 'default_prompt_name': None, 'truncate_dim': None,
            'batch_size': 32, 'seed': 20261024, 'threads': 1,
            'shard_size': 256, 'norm_tolerance': 1e-5,
            'repeat_atol': 1e-6, 'repeat_rtol': 1e-6,
        },
        'threads': {'numeric': 1, 'blas': 1, 'openmp': 1},
        'estimators': {
            'ridge': {'solver': 'lsqr', 'tol': 1e-6, 'max_iter': 1000,
                      'fit_intercept': True},
            'kernel-ridge': {'kernel': 'precomputed', 'fit_intercept': False},
            'svr': {'kernel': 'precomputed', 'epsilon': 0.1, 'tol': 1e-6,
                    'max_iter': 100000, 'cache_size': 256, 'shrinking': True},
            'inclusion': {'C': 1, 'solver': 'newton-cg', 'tol': 1e-6,
                          'max_iter': 1000, 'l1_ratio': 0.0,
                          'class_weight': None, 'fit_intercept': True},
        },
        'grids': {
            'ridge': {'alpha': [1, 10, 100]},
            'kernel-ridge': {'alpha': [0.1, 1], 'gamma': [0.5, 2]},
            'svr': {'C': [1, 10], 'gamma': [0.5, 2]},
        },
        'policies': {
            'order': list(POLICIES),
            'keep_fractions': [f'{value/100:.2f}' for value in range(50, 101, 5)],
            'blend_alphas': [0.25, 0.5, 0.75],
            'blend_gain': 'clip(raw_gain,0,1)', 'ordering': 'raw_gain_desc_id_lexical',
        },
        'tie': {'absolute_tolerance': 1e-12,
                'prefer_order': ['all', 'selection_fraction_desc', 'config_id_lexical'],
                'leader_heads': list(HEADS),
                'leader_representations': list(REPRESENTATIONS)},
        'control': {'head': 'ridge', 'alpha': 10, 'inclusion_C': 1,
                    'policy': 'top-gain', 'fraction': '0.70',
                    'same_fit_all': True},
        'random': {'count': 10, 'seed_base': 400000, 'seed_step': 100},
        'coverage': {'outer': 10, 'inner': 30, 'families': 15,
                     'tuned_cells': 150, 'control_cells': 50,
                     'max_logical_fits': 2050},
        'output_schema': {name: 2 if name in ('embeddings', 'prediction_cache') else 1 for name in (
            'references', 'models', 'embeddings', 'prediction_cache', 'results',
            'comparison', 'recommendation', 'errors', 'acceptance')},
        'numeric_tolerance': 1e-12,
    }


def _exact(actual, expected, location):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise SemanticError(f'{location} must contain exactly {sorted(expected)}')
        for key, value in expected.items():
            _exact(actual[key], value, f'{location}.{key}')
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise SemanticError(f'{location} must equal {expected!r}')
        for index, value in enumerate(expected):
            _exact(actual[index], value, f'{location}[{index}]')
    elif type(actual) is not type(expected) or actual != expected:
        raise SemanticError(f'{location} must equal {expected!r}')


def validate_semantic_config(config):
    expected = protocol_defaults()
    if not isinstance(config, dict) or config.keys() != expected.keys():
        raise SemanticError(f'semantic configuration must contain exactly {sorted(expected)}')
    references = config['references']
    if not isinstance(references, dict) or references.keys() != REFERENCE_DEFAULTS.keys():
        raise SemanticError('references must name the four frozen classical inputs')
    for name, reference in references.items():
        if not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}:
            raise SemanticError(f'references.{name} requires path and sha256')
        if not isinstance(reference['path'], str) or not reference['path'].strip():
            raise SemanticError(f'references.{name}.path must be nonempty')
        # Locations can change for a clean checkout; identities cannot.
        if reference['sha256'] != REFERENCE_DEFAULTS[name]['sha256']:
            raise SemanticError(f'references.{name}.sha256 differs from frozen evidence')
        expected['references'][name]['path'] = reference['path']
    _exact(config, expected, 'semantic')
    return config


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SemanticError(f'duplicate JSON field {key!r}')
        result[key] = value
    return result


def load_config(path):
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding='utf-8'),
                            object_pairs_hook=_reject_duplicates)
    except (OSError, json.JSONDecodeError) as exc:
        raise SemanticError(f'cannot read semantic configuration {path}: {exc}') from exc
    return validate_semantic_config(config), sha256(path)


def families(config):
    return tuple(f'{head}/{representation}' for head in config['heads']
                 for representation in config['representations'])


def control_cells(config):
    return tuple((outer, representation) for outer in config['outer_order']
                 for representation in config['representations'])


def reference_path(reference):
    path = Path(reference['path'])
    return path if path.is_absolute() else ROOT / path


def check_reference(reference, name):
    path = reference_path(reference)
    if not path.is_file():
        raise SemanticError(f'missing frozen reference {name}: {path}')
    if sha256(path) != reference['sha256']:
        raise SemanticError(f'frozen reference checksum drift: {name}: {path}')
    return path


def load_protocol(config):
    """Replay saved manifests using their original configuration, read-only.

    The classical replay computes expected memberships in memory to compare
    against the existing bytes. It never writes or replaces a partition.
    """
    from .classical import ClassicalError, load_context
    validate_semantic_config(config)
    references = config['references']
    original = check_reference(references['classical_config'], 'classical_config')
    inner = check_reference(references['inner_manifest'], 'inner_manifest')
    try:
        context = load_context(original, inner_path=inner)
        validate_protocol(context, config)
    except ClassicalError as exc:
        raise SemanticError(f'original protocol replay failed: {exc}') from exc
    return context


def validate_protocol(context, config):
    """Check all roles, groups and complements, including declared coverage."""
    from .classical import (ClassicalError, validate_inner_manifest,
                            validate_manifest_partitions)
    try:
        reserved = validate_manifest_partitions(
            context.manifest, context.papers, context.foundation_config, context.config)
        validate_inner_manifest(context.inner, context)
    except ClassicalError as exc:
        raise SemanticError(f'protocol boundary mismatch: {exc}') from exc
    if list(context.config['outer_order']) != config['outer_order']:
        raise SemanticError('semantic outer order differs from original protocol')
    outer = [p for p in context.manifest['partitions'] if p['role'] != 'reserved-final']
    inner = context.inner['partitions']
    if len(outer) != 10 or len(inner) != 30 or len(reserved) != 298:
        raise SemanticError('original ten/thirty/298 protocol coverage differs')
    if len(context.papers) - len(reserved) != 2196:
        raise SemanticError('development pool must contain exactly 2,196 papers')
    records = {paper.id: paper for paper in context.papers}
    for partition in outer + inner:
        if len(partition['validation_ids']) != 298:
            raise SemanticError(f'{partition["id"]}: wrong validation size')
        expected = 1600 if 'parent_outer_id' in partition else 1898
        if len(partition['train_ids']) != expected:
            raise SemanticError(f'{partition["id"]}: wrong training size')
        if not any(records[i].venue == 'iclp' for i in partition['train_ids']):
            raise SemanticError(f'{partition["id"]}: ICLP training rows were discarded')
    return {
        'outer_ids': [p['id'] for p in outer], 'inner_ids': [p['id'] for p in inner],
        'outer_count': 10, 'inner_count': 30, 'development_size': 2196,
        'outer_training_size': 1898, 'inner_training_size': 1600,
        'validation_size': 298, 'groups_intact': True, 'final_excluded': True,
        'retained_iclp_training_rows': {
            p['id']: sum(records[i].venue == 'iclp' for i in p['train_ids'])
            for p in outer + inner},
    }


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'),
                          object_pairs_hook=_reject_duplicates)
    except (OSError, json.JSONDecodeError) as exc:
        raise SemanticError(f'cannot read JSON {path}: {exc}') from exc


def freeze_classical(results, recommendation, context):
    """Validate saved deployable decisions, without fitting historical models."""
    from .classical import METRICS, _choose
    from .metric import evaluate
    from .models import Prediction, _validate_prediction
    from .reporting import _validate_results
    from .selection import apply_policy
    _validate_results(results, context.config)
    if results.get('protocol') != context.config:
        raise SemanticError('saved classical protocol differs from original config')
    if recommendation.get('family_id') != 'multiclass-logistic/char':
        raise SemanticError('frozen comparator must be multiclass-logistic/char')
    by_family = {family['family_id']: family for family in results['families']}
    partitions = {p['id']: p for p in context.manifest['partitions']
                  if p['role'] != 'reserved-final'}

    def checked_row(row, model_id):
        outer = partitions.get(row.get('outer_id'))
        if outer is None or row.get('role') != outer['role']:
            raise SemanticError('classical reference outer role/identity mismatch')
        ids = tuple(row['predictions']['ids'])
        if ids != tuple(outer['validation_ids']):
            raise SemanticError('classical reference prediction membership/order mismatch')
        if row['n_training'] != len(outer['train_ids']) or row['n_validation'] != len(ids):
            raise SemanticError('classical reference training boundary mismatch')
        payload = row['predictions']
        prediction = Prediction(
            ids=ids,
            p_positive=None if payload['p_positive'] is None else tuple(payload['p_positive']),
            expected_gain=None if payload['expected_gain'] is None else tuple(payload['expected_gain']))
        _validate_prediction(prediction)
        if row['chosen_hyperparameter'] not in context.config['grids'][
                context.config['models'][model_id]['grid']]:
            raise SemanticError('classical reference hyperparameter mismatch')
        policy = apply_policy(ids, prediction.utilities(), model_id,
                              row['chosen_policy_family'], **row['chosen_params'])
        if policy.config_id != row['chosen_policy_id']:
            raise SemanticError('classical frozen policy identity mismatch')
        if [list(pair) for pair in sorted(policy.priority.items())] != row['primary_priorities']:
            raise SemanticError('classical frozen priorities differ from saved policy')
        truth = context.guard.labels_for(ids)
        metrics = evaluate(truth.items(), policy.priority.items()).__dict__.copy()
        if metrics != row['primary_metrics']:
            raise SemanticError('classical frozen canonical metrics mismatch')
        for family, saved in row['policy_results'].items():
            reapplied = apply_policy(ids, prediction.utilities(), model_id, family, **saved['params'])
            actual = evaluate(truth.items(), reapplied.priority.items()).__dict__.copy()
            if reapplied.config_id != saved['config_id'] or actual != saved['metrics']:
                raise SemanticError('classical same-fit policy replay mismatch')
        return deepcopy({key: row[key] for key in (
            'outer_id', 'role', 'n_training', 'n_validation',
            'chosen_hyperparameter', 'chosen_hyperparameter_key', 'chosen_policy_id',
            'chosen_policy_family', 'chosen_params', 'inner_mean_score',
            'inner_mean_selection_fraction', 'primary_metrics', 'primary_priorities',
            'predictions', 'policy_results')})

    comparator = by_family['multiclass-logistic/char']
    if [row['outer_id'] for row in comparator['outer_results']] != context.config['outer_order']:
        raise SemanticError('classical comparator lacks exact ten outer partitions')
    primary_rows = [checked_row(row, comparator['model_id'])
                    for row in comparator['outer_results']]
    nested_rows = results['nested_winner']['outer_results']
    if [row['outer_id'] for row in nested_rows] != context.config['outer_order']:
        raise SemanticError('classical nested-winner lacks exact ten outer partitions')
    procedure_rows = []
    for nested in nested_rows:
        candidates = []
        for family in by_family.values():
            rows = [r for r in family['outer_results'] if r['outer_id'] == nested['outer_id']]
            if len(rows) != 1:
                raise SemanticError('classical family split alignment mismatch')
            row = rows[0]
            candidates.append({
                'family_id': family['family_id'], 'row': row,
                'policy_family': row['chosen_policy_family'],
                'mean_score': row['inner_mean_score'],
                'mean_selection_fraction': row['inner_mean_selection_fraction'],
                'config_id': f"{family['family_id']}|{row['chosen_policy_id']}",
            })
        chosen = _choose(candidates, context.config['tie']['absolute_tolerance'])
        row = chosen['row']
        if (nested['family_id'] != chosen['family_id']
                or nested['chosen_policy_id'] != row['chosen_policy_id']
                or nested['metrics'] != row['primary_metrics']
                or nested['inner_mean_score'] != row['inner_mean_score']):
            raise SemanticError('classical nested-winner is not the saved inner-only procedure')
        checked = checked_row(row, by_family[chosen['family_id']]['model_id'])
        procedure_rows.append({'family_id': chosen['family_id'], **checked})

    def summary(rows):
        return {role: {metric: statistics.mean(row['primary_metrics'][metric]
                                              for row in rows if row['role'] == role)
                       for metric in METRICS}
                for role in ('development-matched', 'development-general')}
    primary_summary, nested_summary = summary(primary_rows), summary(procedure_rows)
    if round(primary_summary['development-matched']['score'], 6) != 0.586131:
        raise SemanticError('classical comparator identity score differs')
    if round(nested_summary['development-matched']['score'], 6) != 0.575704:
        raise SemanticError('classical procedure identity score differs')
    for role, key in (('development-matched', 'matched'), ('development-general', 'general')):
        for metric in METRICS:
            if primary_summary[role][metric] != recommendation['development_basis'][key]['metrics'][metric]['mean']:
                raise SemanticError('classical recommendation summary mismatch')
    return {
        'comparator': {'family_id': 'multiclass-logistic/char',
                       'outer_results': primary_rows, 'means': primary_summary,
                       'qualification': 'Post-outer-comparison development-selected; selection bias applies.'},
        'classical_nested_winner': {'family_id': 'classical-nested-winner',
                                    'outer_results': procedure_rows, 'means': nested_summary,
                                    'qualification': 'Inner-only family-selection procedure; distinct from comparator.'},
        'historical_public': {'score': 0.65882, 'status': 'external historical context only; never a tuning criterion'},
    }


def load_classical_references(config, context):
    references = config['references']
    paths = {name: check_reference(references[name], name) for name in
             ('classical_results', 'classical_recommendation')}
    try:
        return freeze_classical(read_json(paths['classical_results']),
                                read_json(paths['classical_recommendation']), context)
    except (ValueError, KeyError, TypeError, StopIteration) as exc:
        raise SemanticError(f'invalid frozen classical evidence: {exc}') from exc


def historical_inventory(config):
    """Hash every saved evidence file, including historical prediction caches."""
    from .data import INPUTS
    paths = set(Path(path).resolve() for path in INPUTS.values())
    for directory in ('artifacts/change01', 'artifacts/change02'):
        paths.update(path.resolve() for path in (ROOT / directory).rglob('*') if path.is_file())
    paths.update(ROOT / name for name in (
        'experiments/foundation.json', 'experiments/classical.json',
        'experiments/change01.md', 'experiments/change02.md'))
    paths.update(reference_path(ref).resolve() for ref in config['references'].values())
    return {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): sha256(path)
            for path in sorted(paths)}


def prepare_references(config, config_checksum):
    """Only reference metadata is produced; historical evidence is never refitted.

    Repeated outer development comparisons overlap and have family-selection
    bias. The saved comparator (0.586131) is distinct from the classical
    nested-winner procedure (0.575704); 0.65882 Public remains external context.
    """
    before = historical_inventory(config)
    context = load_protocol(config)
    evidence = load_classical_references(config, context)
    checks = validate_protocol(context, config)
    after = historical_inventory(config)
    if before != after:
        raise SemanticError('protected historical evidence changed during reference preparation')
    return {
        'schema_version': config['output_schema']['references'],
        'kind': 'semantic immutable historical references',
        'protocol_version': config['protocol_version'],
        'configuration_checksum': config_checksum,
        'configuration': deepcopy(config), 'historical_hashes': before,
        'original_protocol_hashes': {
            'foundation_config': context.foundation_config_checksum,
            'outer_manifest': context.manifest_checksum,
            'inner_manifest': context.inner_checksum,
            'classical_config': context.config_checksum},
        'checks': checks, **evidence,
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
        'overlap': 'Development holdouts overlap; descriptive paired comparisons only.',
    }


def parameter_key(parameters):
    return json.dumps(parameters, sort_keys=True, separators=(',', ':'), allow_nan=False)


def choose_inner(candidates, tolerance=1e-12):
    if not candidates:
        raise SemanticError('no complete inner candidates')
    best = max(row['mean_score'] for row in candidates)
    close = [row for row in candidates if best - row['mean_score'] <= tolerance]
    return min(close, key=lambda row: (
        0 if row['policy_family'] == 'all' else 1,
        -row['mean_selection_fraction'], row['config_id']))


def development_records(context, ids):
    """The common boundary for fitting, reporting and diagnostic example joins."""
    from .splits import normalize_title
    ids = tuple(ids)
    if len(ids) != len(set(ids)):
        raise SemanticError('duplicate development request IDs')
    records = {p.id: p for p in context.papers}
    if len(records) != len(context.papers):
        raise SemanticError('duplicate source metadata IDs')
    groups = {normalize_title(records[i].title) for i in context.reserved}
    for identity in ids:
        if identity in context.reserved or identity not in records:
            raise SemanticError(f'non-development/protected record requested: {identity}')
        if normalize_title(records[identity].title) in groups:
            raise SemanticError(f'protected final title group requested: {identity}')
    return tuple(records[i] for i in ids)


class SupervisedCache:
    """Atomic component predictions; incompatible roots/units never overwrite."""
    def __init__(self, directory, identity, protected=()):
        from .semantic_io import check_destination, write_json
        self.directory, self.identity = Path(directory), deepcopy(identity)
        if 'embedding_payload' in identity:
            from .splits import fingerprint
            if fingerprint(identity['embedding_payload']) != identity.get('embedding_identity'):
                raise SemanticError('supervised embedding payload dependency checksum mismatch')
        self.protected = tuple(protected)
        self.loaded, self.saved = 0, 0
        self.root = self.directory / 'identity.json'
        check_destination(self.root, protected)
        if self.root.exists():
            if read_json(self.root) != identity:
                raise SemanticError('supervised cache root identity drift; use a fresh destination')
        else:
            if self.directory.exists() and any(self.directory.glob('*.json')):
                raise SemanticError('partial supervised cache has no identity')
            write_json(self.root, identity, protected)

    def _unit(self, partition, representation, head, parameters, labels):
        from .splits import fingerprint
        import re
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', partition['id']):
            raise SemanticError('unsafe partition cache identity')
        if representation not in REPRESENTATIONS or head not in (*HEADS, 'inclusion'):
            raise SemanticError('unknown supervised cache component identity')
        material = {
            'schema_version': 2, 'identity': self.identity,
            'partition_id': partition['id'], 'representation': representation,
            'head': head, 'parameters': parameters,
            'train_ids': list(partition['train_ids']),
            'training_labels': [[i, labels[i]] for i in partition['train_ids']],
            'predict_ids': list(partition['validation_ids']),
            'char_definition': CHAR,
        }
        name = f"{partition['id']}__{representation}__{head}__{fingerprint(parameters)[:16]}.json"
        return self.directory / name, material

    def load(self, partition, representation, head, parameters, labels):
        from .models import prediction_from_payload
        from .splits import fingerprint
        path, material = self._unit(partition, representation, head, parameters, labels)
        if not path.exists():
            return None
        document = read_json(path)
        if (document.get('schema_version') != 2 or document.get('material') != material
                or document.get('payload_sha256') != fingerprint(document.get('prediction'))):
            raise SemanticError(f'incompatible/partial supervised cache unit: {path}')
        prediction = prediction_from_payload(document['prediction'])
        boundary = fingerprint({'train_ids': tuple(partition['train_ids']),
                                'labels': [labels[i] for i in partition['train_ids']]})
        if (list(prediction.ids) != partition['validation_ids']
                or prediction.info.get('representation') != representation
                or prediction.info.get('head') != head
                or prediction.info.get('training_fingerprint') != boundary):
            raise SemanticError(f'supervised prediction boundary mismatch: {path}')
        self.loaded += 1
        return prediction

    def save(self, partition, representation, head, parameters, labels, prediction):
        from .semantic_io import write_json
        from .splits import fingerprint
        path, material = self._unit(partition, representation, head, parameters, labels)
        if path.exists():
            raise SemanticError('refusing to replace a completed supervised cache unit')
        payload = prediction.payload()
        write_json(path, {'schema_version': 2, 'material': material,
                          'payload_sha256': fingerprint(payload), 'prediction': payload}, self.protected)
        self.saved += 1

    def freeze_choices(self, outer_id, frozen):
        from .semantic_io import write_json
        path = self.directory / f'{outer_id}__choices.json'
        if path.exists():
            if read_json(path) != frozen:
                raise SemanticError('frozen inner choices drifted during resume')
        else:
            write_json(path, frozen, self.protected)


def prediction_identity(config, checksum, references, store):
    from importlib.metadata import version
    from .data import ROOT
    from .splits import fingerprint
    return {
        'schema_version': 2, 'configuration_checksum': checksum,
        'configuration': config, 'protocol': references['original_protocol_hashes'],
        'reference_fingerprint': fingerprint(references),
        'embedding_identity': store.identity, 'lock_sha256': sha256(ROOT / 'uv.lock'),
        'embedding_payload': store.payload_identity,
        'source_implementation_fingerprint': semantic_source_fingerprint(),
        'software': {name: version(name) for name in (
            'numpy', 'scipy', 'scikit-learn', 'pandas', 'threadpoolctl',
            'sentence-transformers', 'torch', 'transformers', 'tokenizers')},
    }


def semantic_source_fingerprint():
    from .splits import fingerprint
    files = sorted([*(ROOT / 'src/reading_priority').glob('*.py'),
                    ROOT / 'scripts/semantic.py'])
    return fingerprint([{'path': str(p.relative_to(ROOT)), 'sha256': sha256(p)} for p in files])


def fit_boundary(context, partition, store, config, parameters_by_head, cache=None):
    """Share one lexical fit and five inclusion heads at this exact boundary."""
    from .semantic_features import SemanticFeatures
    from .semantic_models import bundle_predictions, fit_gain, fit_inclusion
    train_ids, predict_ids = tuple(partition['train_ids']), tuple(partition['validation_ids'])
    if set(train_ids) & set(predict_ids) or (set(train_ids) | set(predict_ids)) & context.reserved:
        raise SemanticError('invalid/protected training or prediction boundary')
    train = development_records(context, train_ids)
    predict = development_records(context, predict_ids)
    store.pool.request(train)
    store.pool.request(predict)
    # Identity/title validation happens before any analytical label lookup.
    labels = context.guard.labels_for(train_ids)
    if cache is not None and cache.identity['embedding_identity'] != store.identity:
        raise SemanticError('supervised cache uses a different embedding identity')
    matrices = None
    output = {}
    counts = {'lexical': 0, 'inclusion': 0, 'gain': 0}
    def inputs(representation):
        nonlocal matrices
        if matrices is None:
            features = SemanticFeatures(train, store)
            matrices = features.transform(train), features.transform(predict)
            counts['lexical'] += 1
        training, prediction = matrices
        return (training[representation], [labels[i] for i in train_ids],
                prediction[representation], train_ids, predict_ids)
    for representation in REPRESENTATIONS:
        inclusion_parameters = config['estimators']['inclusion']
        inclusion = cache.load(partition, representation, 'inclusion', inclusion_parameters, labels) if cache else None
        if inclusion is None:
            inclusion = fit_inclusion(*inputs(representation), representation=representation, config=config)
            counts['inclusion'] += 1
            if cache:
                cache.save(partition, representation, 'inclusion', inclusion_parameters, labels, inclusion)
        for head in HEADS:
            family_id = f'{head}/{representation}'
            tuples = parameters_by_head.get(family_id, parameters_by_head.get(head, ()))
            output[family_id] = {}
            for parameters in tuples:
                gain = cache.load(partition, representation, head, parameters, labels) if cache else None
                if gain is None:
                    gain = fit_gain(head, *inputs(representation), representation=representation,
                                    parameters=parameters, config=config)
                    counts['gain'] += 1
                    if cache:
                        cache.save(partition, representation, head, parameters, labels, gain)
                output[family_id][parameter_key(parameters)] = bundle_predictions(gain, inclusion).payload()
    return output, counts


def fit_inner(context, inner_parts, store, config, cache=None):
    from .semantic_models import gain_parameters
    if len(inner_parts) != 3 or len({p['id'] for p in inner_parts}) != 3:
        raise SemanticError('exactly three distinct saved inner partitions are required')
    entries, totals = [], {'lexical': 0, 'inclusion': 0, 'gain': 0}
    for partition in inner_parts:
        predictions, counts = fit_boundary(context, partition, store, config,
                                            {h: gain_parameters(config, h) for h in HEADS}, cache)
        for key, value in counts.items():
            totals[key] += value
        entries.append({'split_id': partition['id'],
                        'train_ids': list(partition['train_ids']),
                        'validation_ids': list(partition['validation_ids']),
                        'predictions': predictions})
    if cache is None and totals != {'lexical': 3, 'inclusion': 15, 'gain': 165}:
        raise SemanticError('inner fitting exceeded or missed the declared fit matrix')
    return entries, totals


def tune_inner(context, inner_parts, entries, config):
    """Canonical-score surfaces; held-out outer labels are never requested."""
    from .metric import evaluate
    from .models import prediction_from_payload
    from .selection import policy_configs
    from .semantic_models import apply_semantic_policy, gain_parameters
    if len(entries) != 3 or len(inner_parts) != 3:
        raise SemanticError('inner surfaces require all three saved partitions')
    for entry, part in zip(entries, inner_parts):
        development_records(context, part['train_ids'])
        development_records(context, part['validation_ids'])
        if (entry['split_id'] != part['id'] or entry['train_ids'] != part['train_ids']
                or entry['validation_ids'] != part['validation_ids']):
            raise SemanticError('inner predictions do not match saved memberships')
    decisions = {}
    for head in HEADS:
        policies = policy_configs(f'semantic-{head}', config['policies'])
        for representation in REPRESENTATIONS:
            family_id = f'{head}/{representation}'
            surface = []
            for parameters in gain_parameters(config, head):
                key = parameter_key(parameters)
                bundles = [prediction_from_payload(e['predictions'][family_id][key]) for e in entries]
                for bundle, part in zip(bundles, inner_parts):
                    if list(bundle.ids) != part['validation_ids']:
                        raise SemanticError('inner bundle prediction identities differ')
                for policy in policies:
                    metrics = []
                    for bundle in bundles:
                        result = apply_semantic_policy(bundle, policy['policy_family'], **policy['params'])
                        truth = context.guard.labels_for(bundle.ids)
                        metrics.append(evaluate(truth.items(), result.priority.items()).__dict__.copy())
                    surface.append({
                        'family_id': family_id, 'parameters': dict(parameters),
                        'parameter_key': key, 'policy_family': policy['policy_family'],
                        'policy_id': policy['config_id'], 'params': dict(policy['params']),
                        'config_id': f"{family_id}|{key}|{policy['config_id']}",
                        'mean_score': statistics.mean(m['score'] for m in metrics),
                        'mean_selection_fraction': statistics.mean(m['selection_fraction'] for m in metrics),
                        'per_inner_metrics': [{'split_id': part['id'], **m}
                                              for part, m in zip(inner_parts, metrics)],
                    })
            chosen = choose_inner(surface, config['tie']['absolute_tolerance'])
            # Each policy comparison reuses the globally chosen gain fit.
            policy_choices = {family: choose_inner([
                row for row in surface if row['policy_family'] == family
                and row['parameter_key'] == chosen['parameter_key']],
                config['tie']['absolute_tolerance']) for family in POLICIES}
            decisions[family_id] = {'choice': chosen, 'policies': policy_choices, 'surface': surface}
    winner = choose_inner([d['choice'] for d in decisions.values()], config['tie']['absolute_tolerance'])
    return decisions, winner['family_id']


def report_prediction(context, outer, prediction, decision):
    """Labels are joined only after immutable utilities and policy choices exist."""
    from .metric import evaluate
    from .semantic_models import apply_semantic_policy
    development_records(context, prediction.ids)
    development_records(context, outer['train_ids'])
    if tuple(prediction.ids) != tuple(outer['validation_ids']):
        raise SemanticError('outer reporting prediction membership mismatch')
    policies = {}
    # Masks/priorities are constructed before reporting truth is requested.
    for name, choice in decision['policies'].items():
        applied = apply_semantic_policy(prediction, name, **choice['params'])
        policies[name] = {
            'config_id': applied.config_id, 'params': applied.params,
            'priority': [list(p) for p in sorted(applied.priority.items())],
            'selected_ids': list(applied.selected_ids),
            'blend_gain_transform': applied.blend_gain_transform,
        }
    truth = context.guard.labels_for(prediction.ids)
    for policy in policies.values():
        policy['metrics'] = evaluate(truth.items(), policy['priority']).__dict__.copy()
    choice = decision['choice']
    primary = policies[choice['policy_family']]
    return {
        'outer_id': outer['id'], 'role': outer['role'],
        'n_training': len(outer['train_ids']), 'n_validation': len(prediction.ids),
        'choice': deepcopy(choice), 'predictions': prediction.payload(),
        'policy_results': policies, 'primary_metrics': primary['metrics'],
        'primary_priorities': primary['priority'], 'selected_ids': primary['selected_ids'],
        'tuning': deepcopy(decision['surface']),
    }


def run_outer(context, outer, inner_parts, store, config, *, on_choices=None, cache=None, controls=False):
    """One outer procedure; all fifteen choices/winner precede outer fitting."""
    from .models import prediction_from_payload
    from .splits import fingerprint
    if len({p['id'] for p in inner_parts}) != 3:
        raise SemanticError('outer procedure requires three distinct inner partitions')
    outer_training, outer_reporting = set(outer['train_ids']), set(outer['validation_ids'])
    for part in inner_parts:
        if set(part['train_ids']) | set(part['validation_ids']) != outer_training:
            raise SemanticError('inner boundary is not the full outer training complement')
        if (set(part['train_ids']) | set(part['validation_ids'])) & outer_reporting:
            raise SemanticError('outer reporting IDs entered inner fitting/tuning')
    entries, inner_counts = fit_inner(context, inner_parts, store, config, cache)
    decisions, winner = tune_inner(context, inner_parts, entries, config)
    frozen = deepcopy({'decisions': decisions, 'nested_winner': winner})
    frozen_fingerprint = fingerprint(frozen)
    if cache:
        cache.freeze_choices(outer['id'], frozen)
    if on_choices is not None:
        on_choices(deepcopy(frozen))
    parameters = {family: (decision['choice']['parameters'],)
                  for family, decision in frozen['decisions'].items()}
    if controls:
        for representation in REPRESENTATIONS:
            name = f'ridge/{representation}'
            if {'alpha': 10} not in parameters[name]:
                parameters[name] += ({'alpha': 10},)
    predictions, outer_counts = fit_boundary(context, outer, store, config, parameters, cache)
    if fingerprint(frozen) != frozen_fingerprint:
        raise SemanticError('frozen inner choices mutated during outer fitting')
    rows = {}
    for family, decision in frozen['decisions'].items():
        key = decision['choice']['parameter_key']
        prediction = prediction_from_payload(predictions[family][key])
        rows[family] = report_prediction(context, outer, prediction, decision)
    control_rows = {}
    if controls:
        for representation in REPRESENTATIONS:
            key = parameter_key({'alpha': 10})
            choice = {'family_id': f'control/{representation}', 'parameters': {'alpha': 10},
                      'parameter_key': key, 'policy_family': 'top-gain',
                      'policy_id': 'top-gain-f0.70', 'params': {'fraction': '0.70'}}
            decision = {'choice': choice, 'surface': [], 'policies': {
                'top-gain': choice, 'all': {'params': {}}}}
            prediction = prediction_from_payload(predictions[f'ridge/{representation}'][key])
            row = report_prediction(context, outer, prediction, decision)
            row['in_candidate_search'] = False
            row['reuse_identity'] = {'representation': representation, 'parameters': {'alpha': 10},
                                     'training_fingerprint': prediction.info['training_fingerprint'],
                                     'prediction_fingerprint': fingerprint(prediction.payload()),
                                     'embedding_identity': store.identity,
                                     'ridge_settings': config['estimators']['ridge'],
                                     'inclusion_settings': config['estimators']['inclusion']}
            control_rows[representation] = row
    return {
        'outer_id': outer['id'], 'role': outer['role'], 'families': rows,
        'nested_winner': {'family_id': winner, 'outer_id': outer['id'],
                          'role': outer['role'], 'metrics': rows[winner]['primary_metrics']},
        'frozen_choices_fingerprint': frozen_fingerprint,
        'controls': control_rows,
        'fits': {'inner': inner_counts, 'outer': outer_counts},
    }


def load_execution_context(config, checksum, references_path, embeddings_path):
    """Original protocol/reference replay and cache-only vector loading."""
    from .embeddings import cache_material, development_pool, load_cache
    references = read_json(references_path)
    if (references.get('configuration_checksum') != checksum
            or references.get('configuration') != config
            or references.get('historical_hashes') != historical_inventory(config)):
        raise SemanticError('supplied historical reference/configuration hashes drifted')
    context = load_protocol(config)
    evidence = load_classical_references(config, context)
    for key, value in evidence.items():
        if references.get(key) != value:
            raise SemanticError(f'supplied frozen reference differs: {key}')
    pool = development_pool(context)
    index = read_json(embeddings_path)
    material = cache_material(config, checksum, {'encoders': index['material']['encoders']},
                              pool, verify_model_files=False)
    store = load_cache(embeddings_path, pool, material)
    return context, store, references


def run_semantic(context, store, references, config, checksum, cache_directory, *,
                 protected=(), fresh=False, progress=None):
    """Run only cached frozen vectors, with shared boundary fits and resume.

    Volatile execution counts/timing are isolated in runtime. Stable outputs
    include frozen choices, all utilities, policy priorities and canonical scores.
    """
    if fresh and Path(cache_directory).exists():
        raise SemanticError('fresh supervised execution requires a new cache destination')
    started, cpu_started = time.perf_counter(), time.process_time()
    identity = prediction_identity(config, checksum, references, store)
    cache = SupervisedCache(cache_directory, identity, protected)
    outers = {p['id']: p for p in context.manifest['partitions'] if p['role'] != 'reserved-final'}
    if set(outers) != set(config['outer_order']):
        raise SemanticError('runner outer partitions differ from frozen order')
    families_out = {family: {'family_id': family, 'complete': False, 'outer_results': []}
                    for family in families(config)}
    controls_out = {r: {'family_id': f'control/{r}', 'in_candidate_search': False,
                         'outer_results': []} for r in REPRESENTATIONS}
    nested, totals = [], {'inner': {'lexical': 0, 'inclusion': 0, 'gain': 0},
                          'outer': {'lexical': 0, 'inclusion': 0, 'gain': 0}}
    for outer_id in config['outer_order']:
        if progress:
            progress(f'outer {outer_id}')
        parts = [p for p in context.inner['partitions'] if p['parent_outer_id'] == outer_id]
        result = run_outer(context, outers[outer_id], parts, store, config,
                           cache=cache, controls=True)
        for family, row in result['families'].items():
            families_out[family]['outer_results'].append(row)
        for representation, row in result['controls'].items():
            controls_out[representation]['outer_results'].append(row)
        nested.append(result['nested_winner'])
        for stage in totals:
            for key, count in result['fits'][stage].items():
                totals[stage][key] += count
    for family in families_out.values():
        family['complete'] = len(family['outer_results']) == 10
    return {
        'schema_version': 1, 'kind': 'semantic nested development comparison',
        'complete': all(f['complete'] for f in families_out.values()),
        'configuration_checksum': checksum, 'configuration': config,
        'identity': identity, 'references': references,
        'families': list(families_out.values()), 'controls': list(controls_out.values()),
        'nested_winner': {'family_id': 'semantic-nested-winner', 'outer_results': nested},
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
        'public_feedback': 'none used',
        'runtime': {
            'fits': totals, 'logical_maximum_fits': 2050,
            'actual_executed_fits': sum(v['gain'] + v['inclusion'] for v in totals.values()),
            'loaded_components': cache.loaded, 'saved_components': cache.saved,
            'wall_seconds': time.perf_counter() - started,
            'cpu_seconds': time.process_time() - cpu_started,
            'host_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'memory_method': 'Linux getrusage RUSAGE_SELF ru_maxrss (KiB)',
            'encoding_calls': 0, 'accelerator_memory': 'not applicable',
        },
    }
