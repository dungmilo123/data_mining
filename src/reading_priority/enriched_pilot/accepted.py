"""Validate and reuse the accepted title-only KRR/BGE outer predictions."""
from __future__ import annotations

import json
import math
from pathlib import Path

from ..models import Prediction, prediction_from_payload
from ..selection import apply_policy
from .config import PilotError, check_reference, reference_path


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise PilotError(f'cannot read accepted evidence {path}: {exc}') from exc


def _partition_rows(context, outer_order):
    partitions = {part['id']: part for part in context.manifest['partitions']
                  if part['role'] != 'reserved-final'}
    if set(partitions) != set(outer_order):
        raise PilotError('accepted outer partitions differ from the pilot order')
    return partitions


def load_title_bge(config, semantic_config, context):
    results_path = check_reference(config['references']['semantic_results'], 'semantic_results')
    embeddings_path = check_reference(
        config['references']['semantic_embeddings'], 'semantic_embeddings')
    config_path = check_reference(config['references']['semantic_config'], 'semantic_config')
    results = _read_json(results_path)
    embeddings = _read_json(embeddings_path)
    artifacts = results.get('input_artifacts', {})
    expected = {
        'config': config['references']['semantic_config']['sha256'],
        'embeddings': config['references']['semantic_embeddings']['sha256'],
    }
    for name, digest in expected.items():
        if artifacts.get(name, {}).get('sha256') != digest:
            raise PilotError(f'accepted semantic {name} dependency differs')
    if results.get('complete') is not True:
        raise PilotError('accepted semantic matrix is incomplete')
    if embeddings.get('identity') is None or embeddings.get('payload_identity') is None:
        raise PilotError('accepted embedding identity is missing')
    if embeddings.get('material', {}).get('configuration_checksum') != config['references']['semantic_config']['sha256']:
        raise PilotError('accepted embedding configuration differs')
    families = {family['family_id']: family for family in results.get('families', [])}
    family = families.get(config['title_bge']['family_id'])
    if family is None or family.get('complete') is not True:
        raise PilotError('accepted title-only KRR/BGE family is missing or incomplete')
    rows = family.get('outer_results', [])
    if [row.get('outer_id') for row in rows] != list(config['outer_order']):
        raise PilotError('accepted title-only outer rows differ from the pilot order')
    partitions = _partition_rows(context, config['outer_order'])
    grid = semantic_config['grids']['kernel-ridge']
    allowed = {(alpha, gamma) for alpha in grid['alpha'] for gamma in grid['gamma']}
    output = []
    matched_scores = []
    for row in rows:
        outer = partitions[row['outer_id']]
        parameters = row.get('choice', {}).get('parameters')
        if not isinstance(parameters, dict) or set(parameters) != {'alpha', 'gamma'}:
            raise PilotError('accepted title-only KRR parameters are missing')
        key = (parameters['alpha'], parameters['gamma'])
        if key not in allowed:
            raise PilotError(f'accepted title-only parameters outside the frozen grid: {parameters}')
        payload = row.get('predictions')
        if not isinstance(payload, dict):
            raise PilotError('accepted title-only prediction payload is missing')
        prediction = prediction_from_payload(payload)
        if list(prediction.ids) != outer['validation_ids']:
            raise PilotError('accepted title-only prediction membership/order differs')
        if prediction.expected_gain is None or prediction.p_positive is None:
            raise PilotError('accepted title-only prediction lacks dual-head utilities')
        if prediction.info.get('representation') != config['title_bge']['encoder']:
            raise PilotError('accepted title-only prediction representation differs')
        policy = apply_policy(
            prediction.ids, prediction.utilities(), 'gain-ridge',
            config['title_bge']['policy']['family'],
            fraction=config['title_bge']['policy']['fraction'])
        if len(policy.selected_ids) != math.ceil(
                float(config['title_bge']['policy']['fraction']) * len(prediction.ids)):
            raise PilotError('fixed title-only policy selected the wrong count')
        matched_scores.append(row['primary_metrics']['score'])
        output.append({
            'outer_id': row['outer_id'], 'role': outer['role'],
            'parameters': dict(parameters),
            'prediction': prediction.payload(),
            'original_policy': {
                'policy_family': row['choice'].get('policy_family'),
                'policy_id': row['choice'].get('policy_id'),
                'params': row['choice'].get('params'),
                'metrics': row['primary_metrics'],
                'qualification': 'saved accepted inner-selected policy; context only',
            },
            'fixed_policy': {
                'policy_family': policy.policy_family,
                'config_id': policy.config_id,
                'params': dict(policy.params),
                'priority': [list(pair) for pair in sorted(policy.priority.items())],
                'selected_ids': list(policy.selected_ids),
            },
        })
    mean = sum(matched_scores[:5]) / 5
    if round(mean, 6) != 0.595542:
        raise PilotError(f'accepted matched KRR/BGE reference differs: {mean}')
    return {
        'family_id': config['title_bge']['family_id'],
        'configuration_checksum': results.get('configuration_checksum'),
        'embedding_identity': embeddings['identity'],
        'embedding_payload_identity': embeddings['payload_identity'],
        'paths': {
            'config': str(reference_path(config['references']['semantic_config'])),
            'results': str(results_path),
            'embeddings': str(embeddings_path),
        },
        'accepted_matched_score': mean,
        'rows': output,
    }


def fixed_prediction(row):
    prediction = prediction_from_payload(row['prediction'])
    if prediction.expected_gain is None:
        raise PilotError('reused title-only prediction has no gain utilities')
    return Prediction(ids=prediction.ids,
                      expected_gain=prediction.expected_gain,
                      info=dict(prediction.info))
