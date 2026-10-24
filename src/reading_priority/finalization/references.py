"""Read-only verification of accepted Change 01-06 evidence.

Nothing in this module fits, encodes, tunes or rewrites an accepted artifact.
A tampered reference, changed membership or failed acceptance identity stops
finalization before a comparison or decision is produced.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path

from ..data import sha256
from ..embeddings import cache_material, development_pool, load_cache
from ..metric import evaluate
from ..models import prediction_from_payload
from ..semantic import (freeze_classical, load_config as load_semantic_config,
                        load_protocol, read_json, semantic_source_fingerprint,
                        validate_protocol)
from ..historical_ensemble.config import load_config as load_ensemble_config
from ..historical_ensemble.selection import historical_fixed
from .config import (FinalizationError, check_reference, reference_path)
from .io import read_json as final_read_json


def verify_reference_files(config):
    checked = {}
    for name, reference in config['references'].items():
        path = check_reference(reference, name)
        checked[name] = {'path': str(path), 'sha256': sha256(path)}
    return checked


def _mean(values):
    values = list(values)
    if not values:
        raise FinalizationError('cannot average empty accepted evidence')
    return sum(values) / len(values)


def _close(observed, expected, name):
    if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-12):
        raise FinalizationError(f'{name} accepted mean drift: {observed!r} != {expected!r}')


def _role_means(rows):
    return {role: _mean(row['primary_metrics']['score'] if 'primary_metrics' in row
                        else row['metrics']['score']
                        for row in rows if row['role'] == role)
            for role in ('development-matched', 'development-general')}


def load_accepted_context(config):
    semantic_path = check_reference(config['references']['semantic_config'], 'semantic_config')
    semantic_config, semantic_checksum = load_semantic_config(semantic_path)
    expected_semantic = config['accepted_identities']['semantic_configuration_checksum']
    if semantic_checksum != expected_semantic:
        raise FinalizationError('semantic configuration checksum differs from accepted identity')
    context = load_protocol(semantic_config)
    checks = validate_protocol(context, semantic_config)
    if context.manifest_checksum != config['references']['foundation_manifest']['sha256']:
        raise FinalizationError('foundation manifest checksum differs from accepted identity')
    return context, semantic_config, semantic_checksum, checks


def _check_validation_row(row, outer, phase):
    if row.get('outer_id') != outer['id'] or row.get('role') != outer['role']:
        raise FinalizationError(f'{phase}: outer identity/role mismatch')
    ids = tuple(row['predictions']['ids'])
    if ids != tuple(outer['validation_ids']):
        raise FinalizationError(f'{phase}: prediction membership/order mismatch')
    if row.get('n_training') != len(outer['train_ids']):
        raise FinalizationError(f'{phase}: training boundary mismatch')
    if row.get('n_validation') != len(ids):
        raise FinalizationError(f'{phase}: validation count mismatch')
    return ids


def load_classical_evidence(config, context):
    results = read_json(check_reference(config['references']['classical_results'],
                                        'classical_results'))
    recommendation = read_json(check_reference(
        config['references']['classical_recommendation'], 'classical_recommendation'))
    evidence = freeze_classical(results, recommendation, context)
    comparator = evidence['comparator']
    if comparator['family_id'] != 'multiclass-logistic/char':
        raise FinalizationError('accepted classical comparator family drift')
    if [row['outer_id'] for row in comparator['outer_results']] != config['outer_order']:
        raise FinalizationError('accepted classical comparator lacks exact ten partitions')
    partitions = {part['id']: part for part in context.manifest['partitions']
                  if part['role'] != 'reserved-final'}
    accepted = []
    for row in comparator['outer_results']:
        outer = partitions.get(row['outer_id'])
        if outer is None:
            raise FinalizationError('accepted classical outer is missing')
        ids = _check_validation_row(row, outer, 'classical')
        truth = context.guard.labels_for(ids)
        metrics = evaluate(truth.items(), [(identity, priority)
                                           for identity, priority in row['primary_priorities']])
        if metrics.__dict__ != row['primary_metrics']:
            raise FinalizationError('accepted classical metrics do not replay')
        augmented = deepcopy(row)
        augmented['training_ids'] = list(outer['train_ids'])
        augmented['training_fingerprint'] = __import__(
            'reading_priority.splits', fromlist=['fingerprint']).fingerprint({
                'train_ids': tuple(outer['train_ids']),
                'labels': [context.guard.labels_for(outer['train_ids'])[i]
                           for i in outer['train_ids']],
                'source': 'accepted-classical'})
        accepted.append(augmented)
    means = _role_means(accepted)
    _close(means['development-matched'],
           config['accepted_identities']['classical_comparator_matched_mean'],
           'classical matched')
    _close(means['development-general'],
           config['accepted_identities']['classical_comparator_general_mean'],
           'classical general')
    return {'comparator': {'family_id': 'multiclass-logistic/char',
                           'outer_results': accepted, 'means': means,
                           'qualification': 'fold-selected accepted procedure; '
                                            'not the frozen deployment tuple'},
            'recommendation': recommendation,
            'source_sha256': config['references']['classical_results']['sha256']}


def load_semantic_evidence(config, context, semantic_config):
    results = read_json(check_reference(config['references']['semantic_results'],
                                        'semantic_results'))
    if (results.get('schema_version') != 1 or results.get('complete') is not True
            or results.get('configuration_checksum')
            != config['accepted_identities']['semantic_configuration_checksum']):
        raise FinalizationError('accepted semantic results identity drift')
    family = next((item for item in results.get('families', [])
                   if item.get('family_id') == 'kernel-ridge/bge'), None)
    if family is None:
        raise FinalizationError('accepted KRR/BGE family is missing')
    rows = family.get('outer_results', [])
    if [row['outer_id'] for row in rows] != config['outer_order'] or len(rows) != 10:
        raise FinalizationError('accepted KRR/BGE reference lacks exact ten partitions')
    partitions = {part['id']: part for part in context.manifest['partitions']
                  if part['role'] != 'reserved-final'}
    accepted = []
    for row in rows:
        outer = partitions.get(row['outer_id'])
        if outer is None:
            raise FinalizationError('accepted semantic outer is missing')
        ids = _check_validation_row(row, outer, 'semantic')
        choice = row.get('choice')
        if not isinstance(choice, dict):
            raise FinalizationError('accepted semantic row lacks a fold choice')
        parameters = choice.get('parameters')
        if parameters not in tuple(
                {'alpha': alpha, 'gamma': gamma}
                for alpha in semantic_config['grids']['kernel-ridge']['alpha']
                for gamma in semantic_config['grids']['kernel-ridge']['gamma']):
            raise FinalizationError('accepted semantic parameters are outside the frozen grid')
        bundle = prediction_from_payload(row['predictions'])
        from ..semantic_models import apply_semantic_policy
        applied = apply_semantic_policy(bundle, choice['policy_family'], **choice['params'])
        if applied.config_id != choice['policy_id']:
            raise FinalizationError('accepted semantic policy identity drift')
        if [list(pair) for pair in sorted(applied.priority.items())] != row['primary_priorities']:
            raise FinalizationError('accepted semantic priorities drift')
        truth = context.guard.labels_for(ids)
        if evaluate(truth.items(), applied.priority.items()).__dict__ != row['primary_metrics']:
            raise FinalizationError('accepted semantic metrics do not replay')
        augmented = deepcopy(row)
        augmented['training_ids'] = list(outer['train_ids'])
        augmented['training_fingerprint'] = __import__(
            'reading_priority.splits', fromlist=['fingerprint']).fingerprint({
                'train_ids': tuple(outer['train_ids']),
                'labels': [context.guard.labels_for(outer['train_ids'])[i]
                           for i in outer['train_ids']],
                'source': 'accepted-krr-bge'})
        accepted.append(augmented)
    means = _role_means(accepted)
    _close(means['development-matched'],
           config['accepted_identities']['semantic_krr_bge_matched_mean'],
           'semantic matched')
    _close(means['development-general'],
           config['accepted_identities']['semantic_krr_bge_general_mean'],
           'semantic general')
    return {'family_id': 'kernel-ridge/bge', 'outer_results': accepted,
            'means': means,
            'qualification': 'fold-adaptive accepted procedure; not the frozen '
                             'deployment tuple',
            'source_sha256': config['references']['semantic_results']['sha256']}


def load_historical_evidence(config, context):
    ensemble_config, ensemble_checksum = load_ensemble_config(
        check_reference(config['references']['ensemble_config'], 'ensemble_config'))
    if ensemble_checksum != config['accepted_identities']['ensemble_configuration_checksum']:
        raise FinalizationError('ensemble configuration checksum differs from accepted identity')
    results = read_json(check_reference(config['references']['ensemble_results'],
                                        'ensemble_results'))
    if results.get('complete') is not True:
        raise FinalizationError('accepted historical results are incomplete')
    if results.get('configuration_checksum') != ensemble_checksum:
        raise FinalizationError('accepted historical results configuration drift')
    partitions = {part['id']: part for part in context.manifest['partitions']
                  if part['role'] != 'reserved-final'}
    primary = {item['config_id']: item for item in results['primary_configurations']}
    streams = {}
    for config_id in ('bge-only', 'ensemble-full'):
        item = primary.get(config_id)
        if item is None:
            raise FinalizationError(f'accepted historical stream {config_id!r} is missing')
        rows = item['outer_results']
        if [row['outer_id'] for row in rows] != config['outer_order'] or len(rows) != 10:
            raise FinalizationError(f'accepted {config_id} stream lacks ten partitions')
        checked = []
        for row in rows:
            outer = partitions.get(row['outer_id'])
            if outer is None:
                raise FinalizationError('accepted historical outer is missing')
            ids = _check_validation_row(row, outer, config_id)
            payload = row['predictions']
            selection = historical_fixed(
                tuple(payload['ids']), tuple(payload['rating']),
                tuple(payload['inclusion']), keep=ensemble_config['policy']['keep'],
                gain_weight=ensemble_config['policy']['gain_weight'])
            truth = context.guard.labels_for(ids)
            metrics = evaluate(truth.items(), selection.priority.items()).__dict__
            if metrics != row['metrics']:
                raise FinalizationError(f'accepted {config_id} metrics do not replay')
            if list(selection.selected_ids) != row['selection']['selected_ids']:
                raise FinalizationError(f'accepted {config_id} selected order drift')
            augmented = deepcopy(row)
            augmented['training_ids'] = list(outer['train_ids'])
            augmented['training_fingerprint'] = __import__(
                'reading_priority.splits', fromlist=['fingerprint']).fingerprint({
                    'train_ids': tuple(outer['train_ids']),
                    'labels': [context.guard.labels_for(outer['train_ids'])[i]
                               for i in outer['train_ids']],
                    'source': config_id})
            checked.append(augmented)
        means = _role_means(checked)
        key = 'historical_bge' if config_id == 'bge-only' else 'historical_full'
        _close(means['development-matched'],
               config['accepted_identities'][f'{key}_matched_mean'], f'{config_id} matched')
        _close(means['development-general'],
               config['accepted_identities'][f'{key}_general_mean'], f'{config_id} general')
        streams[config_id] = {'config_id': config_id, 'outer_results': checked,
                              'means': means,
                              'configuration': primary[config_id]['configuration']
                              if 'configuration' in primary[config_id] else next(
                                  item for item in ensemble_config['configurations']
                                  if item['id'] == config_id)}
    return {'config': ensemble_config, 'checksum': ensemble_checksum,
            'results': results, 'streams': streams}


def load_acceptance_identities(config):
    semantic_acceptance = read_json(check_reference(
        config['references']['semantic_acceptance'], 'semantic_acceptance'))
    if semantic_acceptance.get('complete') is not True:
        raise FinalizationError('accepted Change 03 acceptance is incomplete')
    if (semantic_acceptance.get('configuration_checksum')
            != config['accepted_identities']['semantic_configuration_checksum']):
        raise FinalizationError('accepted Change 03 acceptance configuration drift')
    ensemble_acceptance = read_json(check_reference(
        config['references']['ensemble_acceptance'], 'ensemble_acceptance'))
    if ensemble_acceptance.get('complete') is not True:
        raise FinalizationError('accepted Change 04 acceptance is incomplete')
    if (ensemble_acceptance.get('configuration_checksum')
            != config['accepted_identities']['ensemble_configuration_checksum']):
        raise FinalizationError('accepted Change 04 acceptance configuration drift')
    abstracts = read_json(check_reference(config['references']['abstracts_acceptance'],
                                          'abstracts_acceptance'))
    if abstracts.get('complete') is not True:
        raise FinalizationError('accepted Change 05 acceptance is incomplete')
    if (abstracts.get('feature_input_identity')
            != config['accepted_identities']['abstracts_feature_input_identity']):
        raise FinalizationError('accepted Change 05 feature identity drift')
    enriched = read_json(check_reference(config['references']['enriched_acceptance'],
                                         'enriched_acceptance'))
    if enriched.get('complete') is not True:
        raise FinalizationError('accepted Change 06 acceptance is incomplete')
    if (enriched.get('configuration_checksum')
            != config['accepted_identities']['enriched_configuration_checksum']):
        raise FinalizationError('accepted Change 06 configuration drift')
    identities = enriched.get('identities', {})
    if (identities.get('accepted_semantic_configuration_checksum')
            != config['accepted_identities']['semantic_configuration_checksum']
            or identities.get('accepted_semantic_embedding_identity')
            != config['accepted_identities']['semantic_embedding_identity']):
        raise FinalizationError('accepted Change 06 semantic identity drift')
    analysis = read_json(check_reference(config['references']['enriched_analysis'],
                                         'enriched_analysis'))
    decision = analysis.get('decision', {})
    if (decision.get('overall_outcome')
            != config['accepted_identities']['enriched_primary_outcome']
            or decision.get('primary', {}).get('classification')
            != config['accepted_identities']['enriched_primary_outcome']
            or decision.get('secondary', {}).get('classification')
            != config['accepted_identities']['enriched_secondary_outcome']):
        raise FinalizationError('accepted enriched pilot is not the declared negative evidence')
    replay = read_json(check_reference(config['references']['enriched_replay'],
                                       'enriched_replay'))
    if replay.get('schema_version') != 1:
        raise FinalizationError('accepted Change 06 replay proof identity drift')
    return {'semantic_acceptance': semantic_acceptance,
            'ensemble_acceptance': ensemble_acceptance,
            'abstracts_acceptance': abstracts, 'enriched_acceptance': enriched,
            'enriched_analysis': analysis, 'enriched_replay': replay}


def accepted_embedding_store(config, context, semantic_config, semantic_checksum):
    index_path = check_reference(config['references']['semantic_embeddings'],
                                 'semantic_embeddings')
    models_path = check_reference(config['references']['semantic_models'],
                                  'semantic_models')
    index = read_json(index_path)
    models = read_json(models_path)
    override = __import__('os').environ.get('READING_PRIORITY_MODEL_DIR')
    if override:
        models = dict(models)
        models['model_dir'] = str(Path(override).resolve())
    if models.get('encoders') != index.get('material', {}).get('encoders'):
        raise FinalizationError('accepted model references differ from embedding material')
    pool = development_pool(context)
    material = cache_material(semantic_config, semantic_checksum,
                              {'encoders': index['material']['encoders']}, pool,
                              verify_model_files=False)
    store = load_cache(index_path, pool, material)
    if (store.identity != index.get('identity')
            or store.payload_identity != index.get('payload_identity')):
        raise FinalizationError('accepted embedding content identity drift')
    if store.identity != config['accepted_identities']['semantic_embedding_identity']:
        raise FinalizationError('accepted embedding identity differs from frozen identity')
    if store.payload_identity != config['accepted_identities'][
            'semantic_embedding_payload_identity']:
        raise FinalizationError('accepted embedding payload identity drift')
    return store, index, models


def load_verified_references(config):
    """Full read-only replay of accepted evidence used by Change 07."""
    checked_files = verify_reference_files(config)
    context, semantic_config, semantic_checksum, protocol_checks = load_accepted_context(config)
    classical = load_classical_evidence(config, context)
    semantic = load_semantic_evidence(config, context, semantic_config)
    historical = load_historical_evidence(config, context)
    acceptance = load_acceptance_identities(config)
    store, index, models = accepted_embedding_store(
        config, context, semantic_config, semantic_checksum)
    return {
        'reference_files': checked_files,
        'context': context,
        'semantic_config': semantic_config,
        'semantic_config_checksum': semantic_checksum,
        'protocol_checks': protocol_checks,
        'classical': classical,
        'semantic': semantic,
        'historical': historical,
        'acceptance': acceptance,
        'embedding_store': store,
        'embedding_index': index,
        'embedding_models': models,
    }
