"""Forty frozen boundaries x twenty-four inclusion candidates; inclusion-only fitting."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
import resource
import time
from unittest.mock import patch

import numpy as np

from ..data import ROOT, sha256
from ..finalization.adapters import FitInputs, _semantic_matrices
from ..semantic import development_records
from ..splits import fingerprint
from .config import (BUDGET, CALIBRATION, InclusionError, MODEL, POLICY, REGISTRY)
from .estimators import (fit_calibrated, folds_for_boundary, software_versions)
from .imports import unit_by_partition
from .io import read_json, source_identity, verify_inventory, write_json
from .references import (development_context, verified_protocol,
                         verify_incumbent_bundle)
from .replay import require_replay


def safe_candidate(identity):
    return identity.replace(':', '-').replace('.', 'p')


def unit_path(run, partition_id, candidate_id):
    return Path(run) / 'inclusion' / f'{partition_id}__{safe_candidate(candidate_id)}.json'


def _binary(labels, ids):
    return {identity: int(labels[identity] > 1) for identity in ids}


def unit_material(protocol, row, partition, labels, store, gain_unit, folds, source):
    material = {
        'schema_version': 1, 'protocol_identity': protocol['identity'],
        'candidate': row, 'partition_id': partition['id'],
        'train_ids': list(partition['train_ids']),
        'training_labels': [[identity, labels[identity]]
                            for identity in partition['train_ids']],
        'binary_labels': [[identity, int(labels[identity] > 1)]
                          for identity in partition['train_ids']],
        'predict_ids': list(partition['validation_ids']),
        'vectors': {'identity': store.identity, 'payload': store.payload_identity},
        'gain_unit': {'path': gain_unit['path'], 'sha256': gain_unit['sha256'],
                      'utility_identity': gain_unit['utility_identity'],
                      'gain_identity': gain_unit['gain_identity']},
        'incumbent_inclusion_identity': gain_unit['inclusion_identity'],
        'model': MODEL, 'policy': POLICY,
        'calibration': row['calibration'],
        'calibration_settings': CALIBRATION,
        'calibration_folds': folds,
        'source': source, 'software': software_versions(),
    }
    return material


def cached_unit(path, material):
    if not path.exists():
        return None
    document = read_json(path)
    if (document.get('material') != material
            or document.get('material_sha256') != fingerprint(material)
            or document.get('payload_sha256') != fingerprint(document.get('payload'))
            or document.get('protocol_identity') != material['protocol_identity']):
        raise InclusionError('incompatible/corrupt/partial inclusion cache unit')
    return document


def _check_payload(payload, row, ids):
    if list(payload.get('ids', ())) != list(ids):
        raise InclusionError('inclusion unit prediction IDs/order mismatch')
    probabilities = payload.get('p_positive')
    raw = payload.get('raw_scores')
    if (not isinstance(probabilities, list) or not isinstance(raw, list)
            or len(probabilities) != len(ids) or len(raw) != len(ids)):
        raise InclusionError('inclusion unit payload length mismatch')
    if not all(isinstance(value, (int, float)) and np.isfinite(value)
               for value in probabilities + raw):
        raise InclusionError('inclusion unit contains nonfinite output')
    if not all(0.0 <= float(value) <= 1.0 for value in probabilities):
        raise InclusionError('calibrated probability outside [0,1]')
    if row['family'] == 'A':
        if payload.get('fit_counts', {}).get('base_fits') != 0:
            raise InclusionError('Candidate A must retain zero fits')
        if payload['p_positive'] != payload['native_probability']:
            raise InclusionError('Candidate A was recalibrated')
        if payload.get('calibration') is not None:
            raise InclusionError('Candidate A must not carry a calibration map')
    else:
        counts = payload.get('fit_counts', {})
        if (counts.get('calibration_folds') != CALIBRATION['folds']
                or counts.get('final_fits') != 1 or counts.get('platt_fits') != 1
                or counts.get('base_fits') != CALIBRATION['folds'] + 1):
            raise InclusionError('fitted inclusion unit fit-count drift')
        if payload.get('calibration') is None:
            raise InclusionError('fitted inclusion unit lacks Platt calibration')
    return payload


def imported_payload(gain_unit, row):
    inclusion = gain_unit['inclusion']
    ids = list(gain_unit['ids'])
    native = [float(value) for value in inclusion.p_positive]
    return {
        'ids': ids, 'raw_scores': list(native), 'raw_kind': 'probability',
        'native_probability': list(native), 'p_positive': list(native),
        'calibration': None, 'oof_scores': None, 'fold_receipts': [],
        'fit_counts': {'calibration_folds': 0, 'final_fits': 0,
                       'platt_fits': 0, 'base_fits': 0},
        'estimator': 'LogisticRegression',
        'import_identity': gain_unit['inclusion_identity'],
        'import_unit_sha256': gain_unit['sha256'],
    }


@contextmanager
def no_gain_or_encode():
    def prohibited(*args, **kwargs):
        raise InclusionError('inclusion-head fitting attempted a forbidden gain fit or encode')
    with ExitStack() as stack:
        for name in ('sklearn.kernel_ridge.KernelRidge.fit',
                     'reading_priority.semantic_models.fit_gain',
                     'reading_priority.embeddings.FrozenEncoder.encode'):
            stack.enter_context(patch(name, side_effect=prohibited))
        yield


def fit_unit(row, partition, labels, store, context, records, protocol):
    train_ids = tuple(partition['train_ids'])
    predict_ids = tuple(partition['validation_ids'])
    train = development_records(context, train_ids)
    predict = development_records(context, predict_ids)
    inputs = FitInputs('development', train, predict, labels, store, store.identity)
    X_train, X_predict = _semantic_matrices(inputs)
    y = np.asarray([int(labels[identity] > 1) for identity in train_ids], dtype=np.int64)
    if row['family'] == 'E':
        from .estimators import tree_feasibility
        feasibility = tree_feasibility(len(y), row)
        if not feasibility['feasible']:
            raise InclusionError(feasibility['reason'])
    titles = {identity: records[identity] for identity in train_ids}
    folds = folds_for_boundary(train_ids, {identity: int(labels[identity] > 1)
                                           for identity in train_ids}, titles)
    started, cpu = time.perf_counter(), time.process_time()
    payload = fit_calibrated(row, X_train, y, X_predict, train_ids, folds)
    payload.update({
        'ids': list(predict_ids), 'partition_id': partition['id'],
        'candidate_id': row['id'],
        'fold_spec_identity': folds['identity'],
        'resources': {'wall_seconds': time.perf_counter() - started,
                      'cpu_seconds': time.process_time() - cpu,
                      'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
    })
    return payload, folds


def fit_inclusion(config, checksum, run):
    run = Path(run)
    protocol, _ = require_replay(config, checksum, run)
    if protocol['policy'] != POLICY or protocol['candidate_status'] is None:
        raise InclusionError('sealed policy or candidate status drift')
    accepted, _, _ = verify_incumbent_bundle(config)
    context, store = accepted['context'], accepted['embedding_store']
    records = {paper.id: paper for paper in context.papers}
    units = unit_by_partition(accepted)
    partitions = {p['id']: p for p in context.inner['partitions'] +
                  [p for p in context.manifest['partitions'] if p['role'] != 'reserved-final']}
    if len(partitions) != 40 or len(units) != 40:
        raise InclusionError('exactly forty boundaries and Change 08 units are required')
    source = source_identity()
    counts = {'units_total': 0, 'incumbent_units': 0, 'fitted_units': 0,
              'reused_units': 0, 'fresh_base_fits': 0, 'fresh_platt_fits': 0,
              'encodes': 0, 'fresh_gain_fits': 0}
    index_units = []
    started, cpu = time.perf_counter(), time.process_time()
    with no_gain_or_encode():
        for partition_id in tuple(config['outer_order']) + tuple(
                p['id'] for p in context.inner['partitions']):
            partition = partitions[partition_id]
            labels = context.guard.labels_for(partition['train_ids'])
            gain_unit = units[partition_id]
            for row in REGISTRY:
                path = unit_path(run, partition_id, row['id'])
                folds = None
                if row['family'] != 'A':
                    titles = {identity: records[identity]
                              for identity in partition['train_ids']}
                    folds = folds_for_boundary(
                        partition['train_ids'],
                        {identity: int(labels[identity] > 1)
                         for identity in partition['train_ids']}, titles)
                material = unit_material(protocol, row, partition, labels, store,
                                         gain_unit, folds, source)
                document = cached_unit(path, material)
                if document is not None:
                    payload = _check_payload(document['payload'], row,
                                             partition['validation_ids'])
                    counts['reused_units'] += 1
                else:
                    if row['family'] == 'A':
                        payload = imported_payload(gain_unit, row)
                        counts['incumbent_units'] += 1
                    else:
                        payload, _ = fit_unit(row, partition, labels, store, context,
                                              records, protocol)
                        counts['fitted_units'] += 1
                        counts['fresh_base_fits'] += payload['fit_counts']['base_fits']
                        counts['fresh_platt_fits'] += payload['fit_counts']['platt_fits']
                    payload = _check_payload(payload, row, partition['validation_ids'])
                    document = {
                        'material': material, 'material_sha256': fingerprint(material),
                        'payload': payload, 'payload_sha256': fingerprint(payload),
                        'protocol_identity': protocol['identity'],
                        'candidate_id': row['id'], 'partition_id': partition_id,
                        'fit_counts': payload['fit_counts'],
                        'resources': payload.get('resources'),
                    }
                    write_json(path, document, run)
                counts['units_total'] += 1
                index_units.append({
                    'partition_id': partition_id, 'candidate_id': row['id'],
                    'family': row['family'], 'path': str(path.relative_to(run)),
                    'sha256': sha256(path),
                    'material_identity': fingerprint(material),
                    'payload_identity': fingerprint(payload),
                    'scientific_identity': fingerprint({
                        key: value for key, value in payload.items()
                        if key != 'resources'}),
                    'calibration_identity': (None if payload['calibration'] is None
                                             else payload['calibration']['identity']),
                    'fold_spec_identity': (None if folds is None else folds['identity']),
                    'vector_identity': store.identity,
                    'gain_identity': gain_unit['gain_identity'],
                    'incumbent_inclusion_identity': gain_unit['inclusion_identity'],
                    'fit_counts': payload['fit_counts'],
                    'predict_ids': list(partition['validation_ids']),
                })
    if counts['units_total'] != BUDGET['total_units']:
        raise InclusionError('unexpected candidate-boundary unit count')
    total_base_fits = sum(u['fit_counts']['base_fits'] for u in index_units)
    if total_base_fits > BUDGET['max_base_fits']:
        raise InclusionError('base-fit budget exceeded')
    if counts['units_total'] > BUDGET['max_candidate_boundary_units']:
        raise InclusionError('candidate-boundary unit budget exceeded')
    if counts['fresh_gain_fits'] or counts['encodes']:
        raise InclusionError('inclusion fitting must not refit gain or encode')
    verify_inventory(read_json(run / 'preservation.json'))
    scientific_units = [{key: unit[key] for key in (
        'partition_id', 'candidate_id', 'family', 'material_identity',
        'scientific_identity', 'calibration_identity', 'fold_spec_identity',
        'vector_identity', 'gain_identity', 'incumbent_inclusion_identity',
        'fit_counts', 'predict_ids')} for unit in index_units]
    document = {'schema_version': 1, 'protocol_identity': protocol['identity'],
                'units': index_units, 'identity': fingerprint(index_units),
                'scientific_identity': fingerprint(scientific_units),
                'counts': counts,
                'resources': {'wall_seconds': time.perf_counter() - started,
                              'cpu_seconds': time.process_time() - cpu,
                              'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              'new_cache_bytes': sum((run / u['path']).stat().st_size
                                                     for u in index_units)}}
    path = run / 'inclusion/index.json'
    if path.exists():
        old = read_json(path)
        if old.get('units') != index_units or old.get('identity') != document['identity']:
            raise InclusionError('completed inclusion index drift')
        return old
    write_json(path, document, run)
    return document


def verified_index(run, protocol):
    index = read_json(Path(run) / 'inclusion/index.json')
    units = index.get('units', [])
    scientific_units = [{key: unit[key] for key in (
        'partition_id', 'candidate_id', 'family', 'material_identity',
        'scientific_identity', 'calibration_identity', 'fold_spec_identity',
        'vector_identity', 'gain_identity', 'incumbent_inclusion_identity',
        'fit_counts', 'predict_ids')} for unit in units]
    if (index.get('protocol_identity') != protocol['identity']
            or index.get('identity') != fingerprint(units)
            or index.get('scientific_identity') != fingerprint(scientific_units)
            or len(units) != BUDGET['total_units']
            or len({(u['partition_id'], u['candidate_id']) for u in units})
            != BUDGET['total_units']):
        raise InclusionError('complete matching inclusion index required')
    return index


def load_unit(run, index, partition_id, candidate_id, protocol):
    unit = next((u for u in index['units'] if u['partition_id'] == partition_id
                 and u['candidate_id'] == candidate_id), None)
    if unit is None:
        raise InclusionError('missing inclusion unit')
    path = Path(run) / unit['path']
    if sha256(path) != unit['sha256']:
        raise InclusionError('inclusion unit bytes drift')
    document = read_json(path)
    if (document.get('protocol_identity') != protocol['identity']
            or document.get('material_sha256') != unit['material_identity']
            or document.get('payload_sha256') != unit['payload_identity']
            or fingerprint(document.get('payload')) != unit['payload_identity']):
        raise InclusionError('inclusion unit scientific identity drift')
    return document['payload']
