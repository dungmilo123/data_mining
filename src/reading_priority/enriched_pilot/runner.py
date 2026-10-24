"""Fold-local BGE/TF-IDF pilot fits and paired outer evaluation."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import resource
import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from ..classical import load_context
from ..data import ROOT, sha256
from ..metric import evaluate
from ..models import Prediction, fit_predict
from ..semantic_models import fit_gain
from ..selection import apply_policy
from ..splits import fingerprint
from .accepted import fixed_prediction, load_title_bge
from .config import (OUTER_ORDER, PilotError, frozen_model_document,
                     load_semantic, reference_path)
from .embeddings import embedding_material, load_enriched_bge, pilot_source_fingerprint
from .snapshot import build_development_pool


def _partitions(context):
    result = {}
    for part in context.manifest['partitions']:
        if part['role'] != 'reserved-final':
            result[part['id']] = part
    if set(result) != set(OUTER_ORDER):
        raise PilotError('context does not expose the accepted ten outer partitions')
    return result


def _fixed_policy(prediction, policy):
    if prediction.expected_gain is None:
        raise PilotError('pilot prediction lacks normalized-gain utilities')
    result = apply_policy(prediction.ids, prediction.utilities(), 'gain-ridge',
                          policy['family'], fraction=policy['fraction'])
    return {
        'policy_family': result.policy_family,
        'config_id': result.config_id,
        'params': dict(result.params),
        'priority': [list(pair) for pair in sorted(result.priority.items())],
        'selected_ids': list(result.selected_ids),
        'selection_fraction': result.selection_fraction,
        'order_field': result.order_field,
    }


def _prediction_payload(prediction, *, feature_input_identity,
                        snapshot_provenance_identity, source):
    info = dict(prediction.info)
    info.update({
        'feature_input_identity': feature_input_identity,
        'snapshot_provenance_identity': snapshot_provenance_identity,
        'pilot_source': source,
    })
    return Prediction(ids=prediction.ids,
                      p_positive=prediction.p_positive,
                      expected_gain=prediction.expected_gain,
                      class_probabilities=prediction.class_probabilities,
                      absent_classes=prediction.absent_classes,
                      info=info).payload()


def _tfidf_ridge(config, pool, outer, labels):
    feature = config['enriched_tfidf_ridge']['feature']
    vectorizer = TfidfVectorizer(
        analyzer=feature['analyzer'], ngram_range=tuple(feature['ngram_range']),
        lowercase=feature['lowercase'], min_df=feature['min_df'],
        max_features=feature['max_features'], norm=feature['norm'],
        sublinear_tf=feature['sublinear_tf'], use_idf=True, smooth_idf=True,
        dtype=np.float64)
    by_id = pool.by_id()
    train_ids = tuple(outer['train_ids'])
    predict_ids = tuple(outer['validation_ids'])
    training = vectorizer.fit_transform([by_id[identity].text for identity in train_ids])
    prediction = vectorizer.transform([by_id[identity].text for identity in predict_ids])
    if training.shape[1] == 0 or prediction.shape[1] != training.shape[1]:
        raise PilotError('enriched TF-IDF produced an empty or inconsistent matrix')
    training = sparse.csr_matrix(training, dtype=np.float64)
    prediction = sparse.csr_matrix(prediction, dtype=np.float64)
    if not np.isfinite(training.data).all() or not np.isfinite(prediction.data).all():
        raise PilotError('enriched TF-IDF produced nonfinite values')
    estimator = config['enriched_tfidf_ridge']['estimator']
    output = fit_predict(
        'gain-ridge', training, [labels[identity] for identity in train_ids],
        prediction, predict_ids, hyperparameter=estimator['alpha'],
        estimators={'ridge': {key: value for key, value in estimator.items()
                              if key != 'alpha'}})
    info = dict(output.info)
    info.update({
        'feature': dict(feature), 'n_features': int(training.shape[1]),
        'fit_boundary': fingerprint({'train_ids': list(train_ids),
                                     'labels': [labels[i] for i in train_ids]}),
    })
    return Prediction(ids=output.ids, expected_gain=output.expected_gain,
                      info=info)


def build_outer_predictions(config, semantic_config, context, pool, store,
                            accepted):
    partitions = _partitions(context)
    if set(pool.ids) != set(paper.id for paper in context.papers
                            if paper.id not in context.reserved):
        raise PilotError('development pool differs from non-reserved train IDs')
    accepted_rows = {row['outer_id']: row for row in accepted['rows']}
    if set(accepted_rows) != set(OUTER_ORDER):
        raise PilotError('accepted title-only rows do not cover the pilot outers')
    output = []
    fit_counts = {'title_bge': 0, 'enriched_bge': 0, 'enriched_tfidf_ridge': 0}
    for outer_id in OUTER_ORDER:
        outer = partitions[outer_id]
        train_ids = tuple(outer['train_ids'])
        validation_ids = tuple(outer['validation_ids'])
        if len(train_ids) != 1898 or len(validation_ids) != 298:
            raise PilotError(f'{outer_id}: unexpected outer boundary sizes')
        if set(train_ids) & set(validation_ids):
            raise PilotError(f'{outer_id}: outer boundary overlaps')
        if set(train_ids) | set(validation_ids) != set(pool.ids):
            raise PilotError(f'{outer_id}: outer boundary is not the full development pool')
        accepted_row = accepted_rows[outer_id]
        if tuple(accepted_row['prediction']['ids']) != validation_ids:
            raise PilotError(f'{outer_id}: accepted prediction IDs differ')
        title_prediction = fixed_prediction(accepted_row)
        title_policy = _fixed_policy(title_prediction, config['title_bge']['policy'])
        parameters = accepted_row['parameters']
        enriched_vectors = store.lookup_ids(train_ids)
        validation_vectors = store.lookup_ids(validation_ids)
        labels = context.guard.labels_for(train_ids)
        enriched_gain = fit_gain(
            'kernel-ridge', enriched_vectors,
            [labels[identity] for identity in train_ids], validation_vectors,
            train_ids, validation_ids, representation='bge',
            parameters=parameters, config=semantic_config)
        fit_counts['enriched_bge'] += 1
        ridge_prediction = _tfidf_ridge(config, pool, outer, labels)
        fit_counts['enriched_tfidf_ridge'] += 1
        rows = {
            'title_bge': {
                'prediction': _prediction_payload(
                    title_prediction,
                    feature_input_identity=pool.feature_input_identity,
                    snapshot_provenance_identity=pool.snapshot_provenance_identity,
                    source='accepted_change03_saved_outer_predictions'),
                'policy': title_policy,
                'parameters': dict(parameters),
                'uses_abstract': False,
            },
            'enriched_bge': {
                'prediction': _prediction_payload(
                    enriched_gain,
                    feature_input_identity=pool.feature_input_identity,
                    snapshot_provenance_identity=pool.snapshot_provenance_identity,
                    source='enriched_bge_kernel_ridge_fold_fit'),
                'policy': _fixed_policy(enriched_gain, config['enriched_bge']['policy']),
                'parameters': dict(parameters),
                'uses_abstract': True,
            },
            'enriched_tfidf_ridge': {
                'prediction': _prediction_payload(
                    ridge_prediction,
                    feature_input_identity=pool.feature_input_identity,
                    snapshot_provenance_identity=pool.snapshot_provenance_identity,
                    source='enriched_tfidf_ridge_fold_fit'),
                'policy': _fixed_policy(
                    ridge_prediction, config['enriched_tfidf_ridge']['policy']),
                'parameters': {'alpha': config['enriched_tfidf_ridge']['estimator']['alpha']},
                'uses_abstract': True,
            },
        }
        output.append({
            'outer_id': outer_id, 'role': outer['role'],
            'n_training': len(train_ids), 'n_validation': len(validation_ids),
            'configs': rows,
            'accepted_reference': {
                'family_id': accepted['family_id'],
                'parameters': dict(parameters),
                'original_policy': deepcopy(accepted_row['original_policy']),
                'accepted_matched_score': accepted['accepted_matched_score'],
            },
        })
    if fit_counts != {'title_bge': 0, 'enriched_bge': 10,
                      'enriched_tfidf_ridge': 10}:
        raise PilotError(f'unexpected pilot fit counts: {fit_counts}')
    return output, fit_counts


def _evaluate_rows(context, rows):
    evaluated = []
    for row in rows:
        validation_ids = tuple(row['configs']['title_bge']['prediction']['ids'])
        truth = context.guard.labels_for(validation_ids)
        configs = {}
        for name, entry in row['configs'].items():
            priority = {identity: value for identity, value in entry['policy']['priority']}
            if set(priority) != set(validation_ids):
                raise PilotError(f'{row["outer_id"]}/{name}: priority IDs differ')
            metrics = evaluate(truth.items(), priority.items()).__dict__.copy()
            configs[name] = {**entry, 'metrics': metrics}
        evaluated.append({**row, 'configs': configs})
    return evaluated


def _runtime(started, cpu_started, fit_counts):
    return {
        'fit_counts': dict(fit_counts),
        'wall_seconds': time.perf_counter() - started,
        'cpu_seconds': time.process_time() - cpu_started,
        'host_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'memory_method': 'Linux getrusage RUSAGE_SELF ru_maxrss (KiB)',
        'device': 'cpu', 'accelerator_memory': 'not applicable',
        'encoding_calls': 0,
    }


def prepare_references(config, config_checksum):
    context = load_context(reference_path(config['references']['classical_config']))
    pool = build_development_pool(config, context)
    semantic_config, semantic_checksum = load_semantic(config)
    if semantic_checksum != config['references']['semantic_config']['sha256']:
        raise PilotError('semantic configuration checksum differs')
    accepted = load_title_bge(config, semantic_config, context)
    if accepted['configuration_checksum'] != semantic_checksum:
        raise PilotError('accepted semantic result configuration differs')
    return {
        'schema_version': 1,
        'kind': 'enriched-reading-pilot frozen references',
        'protocol_version': config['protocol_version'],
        'configuration_checksum': config_checksum,
        'configuration': deepcopy(config),
        'snapshot': {
            'feature_input_identity': pool.feature_input_identity,
            'snapshot_provenance_identity': pool.snapshot_provenance_identity,
            'snapshot_index_sha256': pool.snapshot_index_sha256,
            'snapshot_papers_sha256': pool.snapshot_papers_sha256,
            'development_papers': len(pool.ids),
            'usable_abstracts': len(pool.usable_ids),
            'title_only_fallbacks': len(pool.fallback_ids),
            'reserved_final_excluded': True,
            'test_excluded': True,
        },
        'text_pool': {
            'ids': list(pool.ids),
            'text_fingerprints': [list(pair) for pair in pool.text_fingerprints],
            'metadata_fingerprints': [list(pair) for pair in pool.metadata_fingerprints],
            'front': {
                'serializer': config['enriched_text']['serializer'],
                'usable_definition': config['enriched_text']['usable_definition'],
                'truncation': config['enriched_text']['truncation'],
            },
        },
        'accepted_title_bge': accepted,
        'checks': {
            'outer_count': len(OUTER_ORDER),
            'development_size': len(pool.ids),
            'usable_abstracts': len(pool.usable_ids),
            'fallback_papers': len(pool.fallback_ids),
            'final_rows_excluded': len(context.reserved),
            'test_rows_excluded': 596,
            'accepted_matched_score': accepted['accepted_matched_score'],
            'title_policy': deepcopy(config['title_bge']['policy']),
            'enriched_policy': deepcopy(config['enriched_bge']['policy']),
            'ridge_policy': deepcopy(config['enriched_tfidf_ridge']['policy']),
        },
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
        'public_feedback': 'none used',
    }


def run_pilot(config, config_checksum, references, embeddings_path):
    if references.get('configuration_checksum') != config_checksum:
        raise PilotError('references configuration checksum differs')
    if references.get('configuration') != config:
        raise PilotError('references configuration body differs')
    context = load_context(reference_path(config['references']['classical_config']))
    pool = build_development_pool(config, context)
    if references.get('text_pool', {}).get('text_fingerprints') != [
            list(pair) for pair in pool.text_fingerprints]:
        raise PilotError('references text fingerprints differ from the frozen snapshot')
    if references['snapshot']['feature_input_identity'] != pool.feature_input_identity:
        raise PilotError('references feature identity differs')
    if references['snapshot']['snapshot_provenance_identity'] != pool.snapshot_provenance_identity:
        raise PilotError('references provenance identity differs')
    semantic_config, semantic_checksum = load_semantic(config)
    accepted = load_title_bge(config, semantic_config, context)
    if accepted != references.get('accepted_title_bge'):
        raise PilotError('accepted title-only reference drifted')
    models = frozen_model_document(config)
    material = embedding_material(config, config_checksum, pool,
                                  semantic_config, models)
    store = load_enriched_bge(embeddings_path, pool, material)
    started, cpu_started = time.perf_counter(), time.process_time()
    rows, fit_counts = build_outer_predictions(
        config, semantic_config, context, pool, store, accepted)
    built_seconds = time.perf_counter() - started
    evaluated = _evaluate_rows(context, rows)
    identities = {
        'feature_input_identity': pool.feature_input_identity,
        'snapshot_provenance_identity': pool.snapshot_provenance_identity,
        'snapshot_index_sha256': pool.snapshot_index_sha256,
        'snapshot_papers_sha256': pool.snapshot_papers_sha256,
        'text_fingerprint': fingerprint([list(pair) for pair in pool.text_fingerprints]),
        'embedding_identity': store.identity,
        'embedding_payload_identity': store.payload_identity,
        'accepted_semantic_embedding_identity': accepted['embedding_identity'],
        'accepted_semantic_embedding_payload_identity': accepted['embedding_payload_identity'],
        'accepted_semantic_configuration_checksum': semantic_checksum,
        'pilot_source_fingerprint': pilot_source_fingerprint(),
        'lock_sha256': sha256(ROOT / 'uv.lock'),
    }
    runtime = _runtime(started, cpu_started, fit_counts)
    runtime['prediction_build_seconds'] = built_seconds
    runtime['evaluation_seconds'] = runtime['wall_seconds'] - built_seconds
    return {
        'schema_version': 1,
        'kind': 'limited enriched-reading Phase 4 pilot',
        'complete': len(evaluated) == 10 and all(
            set(row['configs']) == {'title_bge', 'enriched_bge',
                                    'enriched_tfidf_ridge'} for row in evaluated),
        'protocol_version': config['protocol_version'],
        'configuration_checksum': config_checksum,
        'configuration': deepcopy(config),
        'identities': identities,
        'references': {
            'path': str(Path(references.get('path', '')).resolve())
            if references.get('path') else None,
            'sha256': fingerprint(references),
        },
        'inputs': {
            'snapshot_index': config['references']['snapshot_index'],
            'snapshot_papers': config['references']['snapshot_papers'],
            'semantic_config': config['references']['semantic_config'],
            'semantic_results': config['references']['semantic_results'],
            'semantic_embeddings': config['references']['semantic_embeddings'],
            'semantic_models': config['references']['semantic_models'],
            'model_dir': config['model_dir'],
            'embeddings': {'path': str(embeddings_path),
                           'sha256': sha256(embeddings_path),
                           'identity': store.identity},
        },
        'coverage': {
            'development_papers': len(pool.ids),
            'usable_abstracts': len(pool.usable_ids),
            'title_only_fallbacks': len(pool.fallback_ids),
            'usable_fraction': len(pool.usable_ids) / len(pool.ids),
            'truncated_bge_inputs': len(store.truncated_ids),
            'max_bge_tokens': max(store.token_counts) if store.token_counts else None,
        },
        'outer_results': evaluated,
        'runtime': runtime,
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
        'public_feedback': 'none used',
    }


def validate_results_identities(config, config_checksum, results, context, pool, embeddings_path):
    if results.get('configuration_checksum') != config_checksum:
        raise PilotError('results configuration checksum differs')
    if results.get('configuration') != config:
        raise PilotError('results configuration differs from the pilot config')
    identities = results.get('identities', {})
    expected = {
        'feature_input_identity': pool.feature_input_identity,
        'snapshot_provenance_identity': pool.snapshot_provenance_identity,
        'text_fingerprint': fingerprint([list(pair) for pair in pool.text_fingerprints]),
        'pilot_source_fingerprint': pilot_source_fingerprint(),
    }
    for name, value in expected.items():
        if identities.get(name) != value:
            raise PilotError(f'results {name} differs from the frozen inputs')
    if results.get('inputs', {}).get('embeddings', {}).get('sha256') != sha256(embeddings_path):
        raise PilotError('results embedding index checksum differs')
    return True


def replay_fit(config, results, context, pool, embeddings_path):
    semantic_config, _ = load_semantic(config)
    accepted = load_title_bge(config, semantic_config, context)
    if accepted != results.get('accepted_title_bge') and results.get('accepted_title_bge'):
        raise PilotError('results accepted title reference differs')
    models = frozen_model_document(config)
    material = embedding_material(config, results['configuration_checksum'], pool,
                                  semantic_config, models)
    store = load_enriched_bge(embeddings_path, pool, material)
    rows, fit_counts = build_outer_predictions(
        config, semantic_config, context, pool, store, accepted)
    evaluated = _evaluate_rows(context, rows)
    saved = results.get('outer_results')
    if evaluated != saved:
        raise PilotError('fresh-fit replay differs from saved outer results')
    return {'fit_counts': fit_counts, 'outer_rows': len(evaluated)}
