"""Original-protocol replay, immutable reference registration and cache-only IO."""
from __future__ import annotations

from copy import deepcopy
from importlib.metadata import version
import math
from pathlib import Path
import platform
import statistics

from ..data import INPUTS, ROOT, sha256
from ..metric import evaluate
from ..models import prediction_from_payload
from ..embeddings import development_pool
from ..semantic import (SemanticError, freeze_classical,
                        load_config as load_semantic_config, load_protocol,
                        read_json, validate_protocol)
from ..semantic_models import apply_semantic_policy
from ..splits import fingerprint
from .config import (EnsembleError, check_reference as check_ensemble_reference,
                     reference_path)
from .io import check_source_hashes, preservation_inventory, verify_inventory
from .source import portable_manifest

FIXTURE_DIR = ROOT / 'tests/fixtures/historical_ensemble'


def _mean(values):
    values = list(values)
    if not values:
        raise EnsembleError('cannot average empty reference evidence')
    return statistics.mean(values)


def _check_mean(observed, expected, name):
    if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-12):
        raise EnsembleError(f'{name} reference mean drift: {observed!r} != {expected!r}')


def fixture_manifest():
    files = sorted(path for path in FIXTURE_DIR.rglob('*') if path.is_file()
                   and '__pycache__' not in path.parts and path.suffix not in ('.pyc',))
    if not files:
        raise EnsembleError('local attributed reference fixtures are missing')
    return {
        'directory': str(FIXTURE_DIR.relative_to(ROOT)),
        'files': [{'path': str(path.relative_to(FIXTURE_DIR)),
                   'sha256': sha256(path)} for path in files],
        'source_provenance': portable_manifest(),
        'license': 'No historical license declaration was found; fragments are attributed '
                   'research material, not a redistribution claim.',
    }


def _validate_krr_row(row, context, semantic_config):
    from .cache import validate_reference_row
    outer = validate_reference_row(row, context, 'accepted-krr-bge')
    choice = row.get('choice')
    if not isinstance(choice, dict):
        raise EnsembleError('accepted KRR/BGE row lacks a fold-specific choice')
    parameters = choice.get('parameters')
    if parameters not in tuple(
            {'alpha': alpha, 'gamma': gamma}
            for alpha in semantic_config['grids']['kernel-ridge']['alpha']
            for gamma in semantic_config['grids']['kernel-ridge']['gamma']):
        raise EnsembleError('accepted KRR/BGE parameters are outside the frozen grid')
    bundle = prediction_from_payload(row['predictions'])
    applied = apply_semantic_policy(bundle, choice['policy_family'], **choice['params'])
    if applied.config_id != choice['policy_id']:
        raise EnsembleError('accepted KRR/BGE policy identity drift')
    if [list(pair) for pair in sorted(applied.priority.items())] != row['primary_priorities']:
        raise EnsembleError('accepted KRR/BGE policy priorities drift')
    truth = context.guard.labels_for(bundle.ids)
    if evaluate(truth.items(), applied.priority.items()).__dict__ != row['primary_metrics']:
        raise EnsembleError('accepted KRR/BGE policy metrics drift')
    return outer


def build_reference_streams(config, context, classical_evidence, semantic_results,
                            semantic_config):
    streams = []
    classical_rows = classical_evidence['comparator']['outer_results']
    if [row['outer_id'] for row in classical_rows] != config['outer_order']:
        raise EnsembleError('accepted classical reference lacks exact ten partitions')
    checked_classical = []
    records = {paper.id: paper for paper in context.papers}
    for row in classical_rows:
        outer = next(p for p in context.manifest['partitions']
                     if p['id'] == row['outer_id'])
        labels = context.guard.labels_for(outer['train_ids'])
        augmented = deepcopy(row)
        augmented['training_ids'] = list(outer['train_ids'])
        augmented['training_fingerprint'] = fingerprint({
            'train_ids': tuple(outer['train_ids']),
            'labels': [labels[i] for i in outer['train_ids']],
            'source': 'accepted-classical'})
        checked_classical.append(augmented)
    classical_means = {
        role: _mean(row['primary_metrics']['score'] for row in checked_classical
                    if row['role'] == role)
        for role in ('development-matched', 'development-general')}
    expected = config['expected_reference_means']['accepted-classical']
    _check_mean(classical_means['development-matched'],
                expected['development-matched']['score'],
                'accepted classical matched')
    _check_mean(classical_means['development-general'],
                expected['development-general']['score'],
                'accepted classical general')
    streams.append({
        'id': 'accepted-classical', 'family_id': 'multiclass-logistic/char',
        'rows': checked_classical, 'means': classical_means,
        'preservation': 'Original saved decisions, probabilities, expected gains, '
                        'priorities and canonical metrics; no policy reapplied.',
        'source_sha256': config['references']['classical_results']['sha256'],
        'qualification': 'Post-outer-comparison development-selected system reference; '
                         'policy identities differ from the fixed historical policy.'})

    family = next((item for item in semantic_results.get('families', [])
                   if item.get('family_id') == 'kernel-ridge/bge'), None)
    if family is None:
        raise EnsembleError('accepted cache-v2 KRR/BGE family is missing')
    rows = family.get('outer_results', [])
    if [row['outer_id'] for row in rows] != config['outer_order'] or len(rows) != 10:
        raise EnsembleError('accepted KRR/BGE reference lacks exact ten partitions')
    checked_krr = []
    for row in rows:
        outer = _validate_krr_row(row, context, semantic_config)
        labels = context.guard.labels_for(outer['train_ids'])
        augmented = deepcopy(row)
        augmented['training_ids'] = list(outer['train_ids'])
        augmented['training_fingerprint'] = fingerprint({
            'train_ids': tuple(outer['train_ids']),
            'labels': [labels[i] for i in outer['train_ids']],
            'source': 'accepted-krr-bge'})
        checked_krr.append(augmented)
    krr_means = {
        role: _mean(row['primary_metrics']['score'] for row in checked_krr
                    if row['role'] == role)
        for role in ('development-matched', 'development-general')}
    expected = config['expected_reference_means']['accepted-krr-bge']
    _check_mean(krr_means['development-matched'],
                expected['development-matched']['score'],
                'accepted KRR/BGE matched')
    _check_mean(krr_means['development-general'],
                expected['development-general']['score'],
                'accepted KRR/BGE general')
    streams.append({
        'id': 'accepted-krr-bge', 'family_id': 'kernel-ridge/bge',
        'rows': checked_krr, 'means': krr_means,
        'preservation': 'Original cache-v2 fold-specific choices, predictions, '
                        'priorities and canonical metrics; no policy reapplied.',
        'source_sha256': config['references']['semantic_results']['sha256'],
        'qualification': 'Reused-development challenger with individually selected '
                         'fold policies; system-level reference, not a fixed-policy control.'})
    return streams


def load_embedding_store(config, checksum, context, *, verify_models=True):
    """Cache-only schema-2 loader using the original Change 03 material."""
    from ..embeddings import (cache_material, load_cache, verify_assets)
    semantic_path = check_ensemble_reference(config['references']['semantic_config'],
                                             'semantic_config')
    semantic_config, semantic_checksum = load_semantic_config(semantic_path)
    embeddings_path = check_ensemble_reference(config['references']['semantic_embeddings'],
                                               'semantic_embeddings')
    models_path = check_ensemble_reference(config['references']['semantic_models'],
                                           'semantic_models')
    index = read_json(embeddings_path)
    models = read_json(models_path)
    if models.get('encoders') != index.get('material', {}).get('encoders'):
        raise EnsembleError('model references differ from embedding material')
    if verify_models:
        for name, profile in semantic_config['encoders'].items():
            verify_assets(Path(models['model_dir']) / name, models['encoders'][name],
                          name, profile)
    pool = development_pool(context)
    material = cache_material(semantic_config, semantic_checksum,
                              {'encoders': index['material']['encoders']}, pool,
                              verify_model_files=False)
    store = load_cache(embeddings_path, pool, material)
    if store.identity != index.get('identity') or store.payload_identity != index.get('payload_identity'):
        raise EnsembleError('embedding content identity differs from accepted index')
    return store, index, models, semantic_config, semantic_checksum


def prepare_references(config, checksum):
    """Replay accepted evidence read-only; never refit or regenerate manifests."""
    before = preservation_inventory(config)
    source_checks = check_source_hashes()
    semantic_path = check_ensemble_reference(config['references']['semantic_config'],
                                             'semantic_config')
    semantic_config, semantic_checksum = load_semantic_config(semantic_path)
    try:
        context = load_protocol(semantic_config)
        checks = validate_protocol(context, semantic_config)
        classical_evidence = freeze_classical(
            read_json(reference_path(config['references']['classical_results'])),
            read_json(reference_path(config['references']['classical_recommendation'])),
            context)
    except SemanticError as exc:
        raise EnsembleError(f'original protocol/reference replay failed: {exc}') from exc
    semantic_results_path = check_ensemble_reference(
        config['references']['semantic_results'], 'semantic_results')
    semantic_results = read_json(semantic_results_path)
    if (semantic_results.get('schema_version') != 1
            or semantic_results.get('complete') is not True
            or semantic_results.get('configuration_checksum') != semantic_checksum
            or semantic_results.get('configuration') != semantic_config):
        raise EnsembleError('accepted cache-v2 semantic results identity drift')
    semantic_references = read_json(check_ensemble_reference(
        config['references']['semantic_references'], 'semantic_references'))
    if semantic_references.get('configuration_checksum') != semantic_checksum:
        raise EnsembleError('accepted semantic references configuration drift')
    for key in ('comparator', 'classical_nested_winner'):
        if semantic_references.get(key) != semantic_results['references'][key]:
            raise EnsembleError(f'accepted semantic reference stream drift: {key}')
    streams = build_reference_streams(config, context, classical_evidence,
                                       semantic_results, semantic_config)
    store, index, models, _, _ = load_embedding_store(config, checksum, context)
    fixtures = fixture_manifest()
    after = preservation_inventory(config)
    if before != after:
        raise EnsembleError('protected evidence changed during reference preparation')
    software = {name: version(name) for name in (
        'numpy', 'scipy', 'scikit-learn', 'pandas', 'threadpoolctl',
        'sentence-transformers', 'torch', 'transformers', 'tokenizers')}
    document = {
        'schema_version': config['output_schema']['references'],
        'kind': 'historical ensemble immutable references',
        'protocol_version': config['protocol_version'],
        'configuration_checksum': checksum,
        'configuration': deepcopy(config),
        'source': portable_manifest(),
        'source_checks': source_checks,
        'protocol_checks': checks,
        'original_protocol_hashes': {
            'foundation_config': context.foundation_config_checksum,
            'outer_manifest': context.manifest_checksum,
            'inner_manifest': context.inner_checksum,
            'classical_config': context.config_checksum,
            'semantic_config': semantic_checksum,
        },
        'reference_streams': streams,
        'classical_evidence': deepcopy(classical_evidence),
        'krr_bge_family_id': 'kernel-ridge/bge',
        'embeddings': {
            'path': str(reference_path(config['references']['semantic_embeddings'])),
            'sha256': sha256(reference_path(config['references']['semantic_embeddings'])),
            'identity': store.identity, 'payload_identity': store.payload_identity,
            'material_fingerprint': index.get('material_fingerprint'),
            'records': len(store.pool.ids), 'encoders': sorted(index['material']['encoders']),
        },
        'models': {
            'path': str(reference_path(config['references']['semantic_models'])),
            'sha256': sha256(reference_path(config['references']['semantic_models'])),
            'encoders': {name: models['encoders'][name]['profile']
                         for name in sorted(models['encoders'])},
            'asset_bytes': sum(entry['asset_bytes'] for entry in models['encoders'].values()),
        },
        'fixtures': fixtures,
        'preservation': before,
        'software': software,
        'python': platform.python_version(), 'platform': platform.platform(),
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
        'public_context': '0.65882 is user-provided external context only; never a target.',
        'overlap': 'Development holdouts overlap; paired descriptive evidence only.',
    }
    if not verify_inventory(before, config)['passed']:
        raise EnsembleError('prepared preservation inventory does not verify')
    return document


def load_execution_context(config, checksum, references_path):
    """Replay references and load verified vectors without any encode fallback."""
    references = read_json(references_path)
    if (references.get('schema_version') != config['output_schema']['references']
            or references.get('configuration_checksum') != checksum
            or references.get('configuration') != config):
        raise EnsembleError('supplied reference/configuration identity drift')
    if references.get('source') != portable_manifest():
        raise EnsembleError('supplied historical source provenance drift')
    if references.get('source_checks', {}).get('available'):
        current = check_source_hashes()
        if current != references['source_checks']:
            raise EnsembleError('historical source bytes changed after preparation')
    semantic_config, semantic_checksum = load_semantic_config(
        check_ensemble_reference(config['references']['semantic_config'], 'semantic_config'))
    try:
        context = load_protocol(semantic_config)
        checks = validate_protocol(context, semantic_config)
        classical_evidence = freeze_classical(
            read_json(reference_path(config['references']['classical_results'])),
            read_json(reference_path(config['references']['classical_recommendation'])),
            context)
    except SemanticError as exc:
        raise EnsembleError(f'original protocol replay failed: {exc}') from exc
    if checks != references['protocol_checks']:
        raise EnsembleError('original protocol checks drift')
    semantic_results = read_json(check_ensemble_reference(
        config['references']['semantic_results'], 'semantic_results'))
    streams = build_reference_streams(config, context, classical_evidence,
                                       semantic_results, semantic_config)
    if streams != references['reference_streams']:
        raise EnsembleError('accepted reference rows drift')
    store, index, models, _, _ = load_embedding_store(
        config, checksum, context, verify_models=False)
    if (store.identity != references['embeddings']['identity']
            or store.payload_identity != references['embeddings']['payload_identity']):
        raise EnsembleError('supplied embedding identity drift')
    if references.get('fixtures') != fixture_manifest():
        raise EnsembleError('local attributed fixture bytes drift')
    preservation = references.get('preservation')
    if not isinstance(preservation, dict) or not preservation.get('files'):
        raise EnsembleError('supplied preservation inventory is missing')
    return context, store, references, semantic_config, semantic_checksum
