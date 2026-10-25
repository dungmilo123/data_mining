"""Read-only import of the forty verified Change 08 gain/inclusion units."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ..data import ROOT, sha256
from ..models import Prediction, prediction_from_payload
from ..semantic_models import validate_bundle
from ..splits import fingerprint
from .config import MODEL, InclusionError
from .io import read_json


def _boundary(partition, labels):
    return fingerprint({'train_ids': tuple(partition['train_ids']),
                        'labels': [labels[i] for i in partition['train_ids']]})


def _component(prediction, head):
    if head == 'kernel-ridge':
        return Prediction(prediction.ids, expected_gain=prediction.expected_gain,
                          info=prediction.info['gain'])
    return Prediction(prediction.ids, p_positive=prediction.p_positive,
                      info=prediction.info['inclusion'])


def validate_unit(document, partition, labels, *, require_gain=True):
    if (document.get('material_sha256') != fingerprint(document.get('material'))
            or document.get('payload_sha256') != fingerprint(document.get('prediction'))):
        raise InclusionError('Change 08 utility material/payload identity drift')
    material = document['material']
    if material.get('model') != MODEL:
        raise InclusionError('Change 08 unit model/encoder/gain/inclusion tuple drift')
    if (list(material.get('train_ids', ())) != list(partition['train_ids'])
            or list(material.get('predict_ids', ())) != list(partition['validation_ids'])
            or material.get('training_labels') != [[i, labels[i]]
                                                   for i in partition['train_ids']]):
        raise InclusionError('Change 08 unit training labels/boundary mismatch')
    bundle = prediction_from_payload(document['prediction'])
    validate_bundle(bundle)
    if tuple(bundle.ids) != tuple(partition['validation_ids']):
        raise InclusionError('Change 08 unit prediction IDs/order mismatch')
    expected_boundary = _boundary(partition, labels)
    gain_info, inclusion_info = bundle.info['gain'], bundle.info['inclusion']
    if (gain_info.get('head') != 'kernel-ridge'
            or gain_info.get('estimator') != 'KernelRidge'
            or gain_info.get('parameters') != {'alpha': 1, 'gamma': 2}
            or gain_info.get('settings') != {'fit_intercept': False, 'kernel': 'precomputed'}
            or gain_info.get('target') != MODEL['gain']['target']
            or gain_info.get('representation') != 'bge'
            or gain_info.get('training_ids') != list(partition['train_ids'])
            or gain_info.get('training_fingerprint') != expected_boundary
            or bundle.expected_gain is None or bundle.p_positive is None):
        raise InclusionError('Change 08 gain tuple/settings/target/boundary drift')
    inclusion_settings = {key: value for key, value in MODEL['inclusion'].items()
                          if key not in ('C', 'target')}
    if (inclusion_info.get('head') != 'inclusion'
            or inclusion_info.get('estimator') != 'LogisticRegression'
            or inclusion_info.get('target') != MODEL['inclusion']['target']
            or inclusion_info.get('settings') != inclusion_settings
            or inclusion_info.get('hyperparameter') != 1.0
            or inclusion_info.get('C') != 1.0
            or inclusion_info.get('training_ids') != list(partition['train_ids'])
            or inclusion_info.get('training_fingerprint') != expected_boundary):
        raise InclusionError('Change 08 native inclusion tuple/settings/boundary drift')
    receipts = document.get('imports')
    if not isinstance(receipts, list) or len(receipts) not in (1, 2):
        raise InclusionError('Change 08 unit must retain read-only import receipts')
    inclusion_parameters = {key: value for key, value in MODEL['inclusion'].items()
                            if key != 'target'}
    if len(receipts) == 2:
        by_head = {receipt.get('head'): receipt for receipt in receipts}
        if set(by_head) != {'kernel-ridge', 'inclusion'}:
            raise InclusionError('Change 08 import receipts do not cover both frozen heads')
        if by_head['kernel-ridge'].get('parameters') != {'alpha': 1, 'gamma': 2}:
            raise InclusionError('Change 08 KRR import receipt parameter drift')
        if by_head['inclusion'].get('parameters') != inclusion_parameters:
            raise InclusionError('Change 08 inclusion import receipt parameter drift')
    else:
        receipt = receipts[0]
        if receipt.get('source') != 'Change07-fixed-outer':
            raise InclusionError('single Change 08 import receipt has an unknown source')
        if (receipt.get('gain_provenance') != gain_info
                or receipt.get('inclusion_provenance') != inclusion_info
                or receipt.get('outer_id') != partition['id']
                or receipt.get('payload_sha256') != fingerprint(bundle.payload())):
            raise InclusionError('Change 07 fixed-outer import receipt provenance drift')
    if not require_gain and bundle.expected_gain is None:
        raise InclusionError('gain component is required')
    gain = _component(bundle, 'kernel-ridge')
    inclusion = _component(bundle, 'inclusion')
    return {'ids': tuple(bundle.ids), 'gain': gain, 'inclusion': inclusion,
            'bundle_identity': fingerprint(bundle.payload()),
            'gain_identity': fingerprint(gain.payload()),
            'inclusion_identity': fingerprint(inclusion.payload()),
            'training_fingerprint': expected_boundary,
            'training_ids_sha256': fingerprint(partition['train_ids']),
            'predict_ids_sha256': fingerprint(partition['validation_ids']),
            'imports': deepcopy(receipts)}


def partitions_by_id(accepted):
    context = accepted['context']
    outer = [p for p in context.manifest['partitions'] if p['role'] != 'reserved-final']
    result = {p['id']: p for p in context.inner['partitions'] + outer}
    if len(result) != 40:
        raise InclusionError('exactly forty frozen development boundaries required')
    return result


def index_document():
    path = ROOT / 'artifacts/change08/main-v2/predictions/index.json'
    return path, read_json(path)


def load_unit(unit, accepted):
    context = accepted['context']
    partitions = partitions_by_id(accepted)
    partition = partitions.get(unit['partition_id'])
    if partition is None:
        raise InclusionError('Change 08 unit references an unknown boundary')
    path = ROOT / 'artifacts/change08/main-v2' / unit['path']
    if sha256(path) != unit['sha256']:
        raise InclusionError('Change 08 unit bytes drift')
    document = read_json(path)
    labels = context.guard.labels_for(partition['train_ids'])
    result = validate_unit(document, partition, labels)
    if (result['bundle_identity'] != unit['utility_identity']
            or document['material_sha256'] != unit['material_identity']):
        raise InclusionError('Change 08 unit identity disagrees with the sealed index')
    result.update({'partition': partition, 'path': unit['path'],
                   'sha256': unit['sha256'], 'material_identity': unit['material_identity'],
                   'utility_identity': unit['utility_identity']})
    return result


def verify_all(accepted, config):
    path, index = index_document()
    receipts = []
    for unit in index['units']:
        loaded = load_unit(unit, accepted)
        receipts.append({
            'partition_id': loaded['partition']['id'], 'path': loaded['path'],
            'sha256': loaded['sha256'], 'utility_identity': loaded['utility_identity'],
            'material_identity': loaded['material_identity'],
            'gain_identity': loaded['gain_identity'],
            'inclusion_identity': loaded['inclusion_identity'],
            'training_fingerprint': loaded['training_fingerprint'],
            'training_ids_sha256': loaded['training_ids_sha256'],
            'predict_ids_sha256': loaded['predict_ids_sha256'],
        })
    return {'schema_version': 1, 'index_sha256': sha256(path),
            'index_identity': index['identity'],
            'protocol_identity': index['protocol_identity'], 'units': receipts,
            'identity': fingerprint(receipts)}


def unit_by_partition(accepted):
    _, index = index_document()
    return {unit['partition_id']: load_unit(unit, accepted) for unit in index['units']}
