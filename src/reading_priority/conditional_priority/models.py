"""Boundary-bound native logistic and positive-only precomputed RBF KRR."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.kernel_ridge import KernelRidge

from ..embeddings import vector_payload_sha256
from ..models import _fit_logistic
from ..semantic_models import rbf_kernel
from ..splits import fingerprint, normalize_title
from ..validation_reliability.config import GRID, ReliabilityError, defaults
from ..validation_reliability.guards import reject_training_weights
from ..validation_reliability.io import cache_read, cache_write
from ..validation_reliability.shift import normalize


def configuration_id(parameters):
    if parameters not in GRID:
        raise ReliabilityError('undeclared conditional configuration')
    return f"a{parameters['alpha']:g}-g{parameters['gamma']:g}"


def fit_numeric(head, X, labels, predict, ids, *, parameters=None, weights=None):
    reject_training_weights(weights)
    X, predict = np.asarray(X, dtype=np.float64), np.asarray(predict, dtype=np.float64)
    labels = np.asarray(labels)
    if (X.ndim != 2 or predict.ndim != 2 or X.shape[1] != predict.shape[1]
            or len(ids) != len(X) or labels.shape != (len(X),) or not len(X)
            or len(set(ids)) != len(ids) or not np.isfinite(X).all() or not np.isfinite(predict).all()
            or not np.isin(labels, [1, 2, 3, 4, 5]).all()):
        raise ReliabilityError('invalid supervised numeric boundary')
    settings = defaults()['models']
    if head == 'p':
        if parameters not in (None, {}):
            raise ReliabilityError('inclusion settings are frozen')
        target = (labels > 1).astype(np.int64)
        if set(target) != {0, 1}:
            raise ReliabilityError('native inclusion boundary requires both classes')
        model = _fit_logistic(X, target, 1, settings['p'])
        return model.predict_proba(predict)[:, 1], list(ids)
    if head not in ('g', 'c') or parameters not in GRID:
        raise ReliabilityError('undeclared gain head/configuration')
    if head == 'g' and parameters != settings['g']:
        raise ReliabilityError('unconditional reference cannot be tuned')
    use = np.ones(len(X), dtype=bool) if head == 'g' else labels > 1
    if head == 'c' and int(use.sum()) < settings['minimum_positives']:
        raise ReliabilityError('insufficient positive-only conditional training rows')
    fit_ids = [identity for identity, include in zip(ids, use) if include]
    target = (labels[use].astype(np.float64) - 1.0) / 4.0
    model = KernelRidge(alpha=parameters['alpha'], kernel='precomputed')
    model.fit(rbf_kernel(X[use], X[use], parameters['gamma']), target)
    values = model.predict(rbf_kernel(predict, X[use], parameters['gamma']))
    if not np.isfinite(values).all():
        raise ReliabilityError('nonfinite KRR output')
    return values, fit_ids


def material_for(bundle, partition, head, parameters, protocol, freeze):
    train, predict = partition['train_ids'], partition['validation_ids']
    training_records = bundle.scope.records(train)
    prediction_records = bundle.scope.records(predict)
    if (set(train) & set(predict)
            or len(train) != (1600 if partition['role'] == 'inner' else 1898) or len(predict) != 298
            or {normalize_title(p.title) for p in training_records} & {normalize_title(p.title) for p in prediction_records}
            or (partition['role'] == 'inner' and head == 'g')):
        raise ReliabilityError('supervised boundary geometry/leakage or forbidden inner g fit')
    labels = bundle.labels_for(train)
    X_raw, predict_raw = bundle.vectors_for(train), bundle.vectors_for(predict)
    X, X_predict = normalize(X_raw), normalize(predict_raw)
    settings = protocol['configuration']['models']
    positive_ids = [i for i in train if labels[i] > 1] if head == 'c' else list(train)
    material = {'partition_id': partition['id'], 'role': partition['role'], 'head': head,
                'parameters': parameters, 'train_ids': train, 'predict_ids': predict,
                'training_labels': [[i, labels[i]] for i in train], 'fit_ids': positive_ids,
                'fit_boundary_sha256': fingerprint([[i, labels[i]] for i in positive_ids]),
                'training_payload_sha256': vector_payload_sha256(X_raw, train),
                'prediction_payload_sha256': vector_payload_sha256(predict_raw, predict),
                'normalized_training_sha256': vector_payload_sha256(X, train),
                'embedding_identity': bundle.development_store.identity,
                'embedding_payload_identity': bundle.development_store.payload_identity,
                'settings': settings, 'policy': protocol['configuration']['policy'],
                'protocol_identity': protocol['identity'], 'freeze_identity': freeze['identity'],
                'source': protocol['source']}
    return material, X, [labels[i] for i in train], X_predict


def component_path(run, partition, head, parameters):
    suffix = 'fixed' if head == 'p' else configuration_id(parameters)
    return Path(run) / 'predictions/components' / f"{partition['id']}--{head}--{suffix}.json"


def component(bundle, partition, head, parameters, protocol, freeze, run, *, fit_allowed):
    material, X, labels, X_predict = material_for(bundle, partition, head, parameters, protocol, freeze)
    path = component_path(run, partition, head, parameters)
    cached = cache_read(path, material)
    if cached is not None:
        if (cached.get('ids') != partition['validation_ids'] or len(cached.get('values', [])) != 298
                or cached.get('fit_ids') != material['fit_ids']):
            raise ReliabilityError('cached prediction/positive boundary drift')
        return cached, False
    if not fit_allowed:
        raise ReliabilityError(f'missing component in fit-free stage: {path}')
    directory = Path(run) / 'predictions/components'
    if sum(1 for _ in directory.glob('*.json')) >= 135:
        raise ReliabilityError('135 predictive-fit budget exhausted')
    values, fit_ids = fit_numeric(head, X, labels, X_predict, partition['train_ids'], parameters=parameters)
    payload = {'ids': partition['validation_ids'], 'values': values.tolist(), 'fit_ids': fit_ids,
               'fit_boundary_sha256': material['fit_boundary_sha256']}
    cache_write(path, material, payload, run)
    return payload, True
