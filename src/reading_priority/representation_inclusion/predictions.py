"""One fixed native logistic fit per representation/boundary; no gain fits."""
from __future__ import annotations

from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from ..data import sha256
from ..embeddings import vector_payload_sha256
from ..splits import fingerprint, normalize_title
from .cache import load_probability_unit, orchestrate_units, supervised_material
from .config import REGISTRY, RepresentationError, protocol_defaults, read_json
from .development import checked_execution
from .io import write_json
from .population import DevelopmentScope
from .protocol import seal, verify_seal
from .references import verify_references
from .vectors import extraction_material, load_vectors, supervised_features


def fit_native(candidate, train, predict, train_ids, predict_ids, labels, titles):
    train_ids, predict_ids = tuple(train_ids), tuple(predict_ids)
    if (candidate not in ('B', 'C', 'D') or len(train_ids) > 1898 or len(predict_ids) > 298
            or len(train_ids) != len(set(train_ids)) or len(predict_ids) != len(set(predict_ids))
            or set(train_ids) & set(predict_ids) or set(labels) != set(train_ids)):
        raise RepresentationError('fixed inclusion fit boundary/candidate/label mismatch')
    groups = [{normalize_title(titles[i]) for i in identities} for identities in (train_ids, predict_ids)]
    if groups[0] & groups[1]:
        raise RepresentationError('normalized-title group crosses the inclusion boundary')
    for matrix, ids in ((train, train_ids), (predict, predict_ids)):
        if (not isinstance(matrix, np.ndarray) or matrix.dtype != np.float64
                or matrix.shape != (len(ids), REGISTRY[candidate]['dimension'])
                or not np.isfinite(matrix).all()
                or np.any(np.abs(np.linalg.norm(matrix, axis=1) - 1) > 1e-12)):
            raise RepresentationError('fixed head requires full-dimensional float64-L2 features')
    if any(type(labels[i]) is not int or labels[i] not in (1, 2, 3, 4, 5) for i in train_ids):
        raise RepresentationError('training labels must be original integer ratings')
    target = np.array([int(labels[i] > 1) for i in train_ids])
    if set(target) != {0, 1}:
        raise RepresentationError('native logistic head needs both training classes')
    parameters = {k: v for k, v in protocol_defaults()['head'].items() if k != 'target'}
    model = LogisticRegression(**parameters)
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(train, target)
    if any(issubclass(w.category, ConvergenceWarning) for w in observed):
        raise RepresentationError('fixed logistic head did not converge; no parameter changes permitted')
    positive = list(model.classes_).index(1)
    probabilities = model.predict_proba(predict)[:, positive]
    return {'ids': list(predict_ids), 'p_positive': [float(p) for p in probabilities],
            'fits': 1, 'import_identity': None}


def feature_stores(protocol, run, accepted):
    """Use the accepted main normalizer; BGE never enters a fresh encoder."""
    run = Path(run)
    store = accepted['embedding_store']
    scope = DevelopmentScope.from_context(accepted['context'])
    ids = tuple(i for i, _ in scope.titles)
    from ..semantic import development_records
    native = store.lookup('bge', development_records(accepted['context'], ids))
    features = supervised_features(native)
    result = {'A': {'ids': ids, 'features': features,
                    'identity': {'accepted_store': store.identity,
                                 'native_payload_sha256': vector_payload_sha256(native, ids),
                                 'feature_payload_sha256': vector_payload_sha256(features, ids)}}}
    scientific = protocol['scientific_protocol']
    for candidate in 'BCD':
        if scientific['resources'][candidate]['status'] != 'feasible':
            continue
        material = extraction_material(
            candidate, protocol['rows'], population_identity=protocol['population_identity'],
            models_identity=protocol['models_identity'],
            runtime=scientific['runtimes']['specter2' if candidate in 'BC' else 'main'],
            source=protocol['source'], protocol_identity=protocol['identity'])
        native, document = load_vectors(run / f'embeddings/{candidate}/index.json', material)
        result[candidate] = {'ids': ids, 'features': supervised_features(native),
                             'identity': document['content']}
    return result


def fit_inclusion(run, *, stop_after=None):
    run = Path(run)
    protocol = checked_execution(run)
    accepted, gain_units, references = verify_references()
    if references['identity'] != protocol['references_identity']:
        raise RepresentationError('accepted utility/reference identity changed')
    context = accepted['context']
    scope = DevelopmentScope.from_context(context)
    stores = feature_stores(protocol, run, accepted)
    titles = dict(scope.titles)
    lookup = {i: n for n, (i, _) in enumerate(scope.titles)}
    materials = []
    for candidate, vectors in stores.items():
        for key, unit in gain_units.items():
            partition = unit['partition']
            # All metadata/label guards execute before a potential model fit.
            scope.rows(partition['validation_ids'])
            labels = scope.labels_for(partition['train_ids'], context.guard)
            materials.append(supervised_material(candidate, partition, labels, vectors['identity'],
                                                   unit, protocol, protocol['source']))

    def compute(material):
        candidate, key = material['candidate'], material['partition_id']
        if candidate == 'A':
            return {'ids': material['predict_ids'],
                    'p_positive': list(gain_units[key]['inclusion'].p_positive),
                    'fits': 0, 'import_identity': gain_units[key]['inclusion_identity']}
        train, predict = ([lookup[i] for i in material[name]] for name in ('train_ids', 'predict_ids'))
        return fit_native(candidate, stores[candidate]['features'][train], stores[candidate]['features'][predict],
                          material['train_ids'], material['predict_ids'], dict(material['training_labels']), titles)

    started = time.perf_counter()
    result = orchestrate_units(run, materials, compute, stop_after=stop_after)
    checked_execution(run)
    if stop_after is not None:
        return result
    expected = 40 * len(stores)
    if len(result['units']) != expected:
        raise RepresentationError('incomplete fixed-head inclusion matrix')
    document = seal({'schema_version': 2, 'protocol_identity': protocol['identity'],
                     'units': result['units'], 'units_identity': result['identity'],
                     'candidates': list(stores), 'boundary_units_per_candidate': 40,
                     'gain_fits': 0, 'predictive_calibration_fits': 0,
                     'declared_new_inclusion_fits': 40 * (len(stores) - 1)})
    path = run / 'predictions/index.json'
    if path.exists():
        if read_json(path) != document:
            raise RepresentationError('completed inclusion index drift')
    else:
        write_json(path, document, run)
        write_json(run / 'predictions/execution.json', {
            'fresh_fits': result['fresh_fits'], 'wall_seconds': time.perf_counter() - started}, run)
    return document


def load_predictions(run):
    """Strict cache-only reader; missing units never trigger fitting."""
    run = Path(run)
    protocol = checked_execution(run)
    index = read_json(run / 'predictions/index.json')
    verify_seal(index)
    accepted, gain_units, references = verify_references()
    if (index.get('protocol_identity') != protocol['identity']
            or references['identity'] != protocol['references_identity']
            or index.get('units_identity') != fingerprint(index.get('units'))):
        raise RepresentationError('inclusion index/protocol/reference drift')
    stores = feature_stores(protocol, run, accepted)
    if index.get('candidates') != list(stores):
        raise RepresentationError('inclusion candidate coverage mismatch')
    result = {candidate: {} for candidate in stores}
    expected = {(c, p) for c in stores for p in gain_units}
    observed = set()
    scope = DevelopmentScope.from_context(accepted['context'])
    for unit in index['units']:
        key = (unit['candidate'], unit['partition_id'])
        if key not in expected or key in observed:
            raise RepresentationError('unknown/duplicate inclusion boundary')
        observed.add(key)
        candidate, partition_id = key
        original = gain_units[partition_id]
        material = supervised_material(
            candidate, original['partition'],
            scope.labels_for(original['partition']['train_ids'], accepted['context'].guard),
            stores[candidate]['identity'], original, protocol, protocol['source'])
        path = run / f'predictions/{candidate}/{partition_id}.json'
        if (unit['path'] != str(path.relative_to(run)) or not path.exists()
                or unit['sha256'] != sha256(path)
                or unit['material_identity'] != fingerprint(material)):
            raise RepresentationError('inclusion unit bytes/material/index mismatch')
        payload = load_probability_unit(path, material)
        if payload is None or fingerprint(payload) != unit['payload_identity']:
            raise RepresentationError('missing/changed inclusion probability unit')
        if candidate == 'A' and (payload['p_positive'] != list(original['inclusion'].p_positive)
                                 or payload['import_identity'] != original['inclusion_identity']):
            raise RepresentationError('A native probability import drift')
        result[candidate][partition_id] = payload
    if observed != expected:
        raise RepresentationError('incomplete inclusion candidate/partition matrix')
    return protocol, accepted, gain_units, result, index, stores
