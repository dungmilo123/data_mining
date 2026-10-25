"""Forty frozen development boundaries; no model grid or policy-dependent fits."""
from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
import resource
import time

from ..data import ROOT, sha256
from ..finalization.adapters import FitInputs, _semantic_matrices
from ..finalization.config import CANDIDATES
from ..models import prediction_from_payload
from ..semantic import development_records
from ..semantic_models import bundle_predictions, fit_gain, fit_inclusion, validate_bundle
from ..splits import fingerprint
from .config import MODEL, SelectionError
from .imports import import_outer, original_components, validate_component
from .io import read_json, source_identity, verify_inventory, write_json
from .references import verify_incumbent, verify_model
from .replay import require_replay


def utility_material(partition, labels, store):
    """Policy-free identity: exact vectors, targets, boundaries and estimator tuple."""
    return {'schema_version': 1, 'model': MODEL,
            'vectors': {'identity': store.identity, 'payload': store.payload_identity},
            'train_ids': list(partition['train_ids']),
            'training_labels': [[i, labels[i]] for i in partition['train_ids']],
            'predict_ids': list(partition['validation_ids']),
            'source': source_identity(),
            'software': {name: version(name) for name in (
                'numpy', 'scipy', 'scikit-learn', 'threadpoolctl')}}


def fit_missing(context, partition, store, semantic_config, missing):
    """Fit only requested components of the accepted BGE dual head."""
    if not missing or not set(missing) <= {'kernel-ridge', 'inclusion'}:
        raise SelectionError('only missing frozen gain/inclusion components may fit')
    candidate = next(c for c in CANDIDATES if c['id'] == MODEL['id'])
    verify_model(semantic_config, candidate)
    train = development_records(context, partition['train_ids'])
    predict = development_records(context, partition['validation_ids'])
    if len(train) > 1898 or len(predict) > 298:
        raise SelectionError('development fitting row limit exceeded')
    labels = context.guard.labels_for(partition['train_ids'])
    inputs = FitInputs('development', train, predict, labels, store, store.identity)
    X_train, X_predict = _semantic_matrices(inputs)
    args = (X_train, inputs.label_values, X_predict, inputs.train_ids, inputs.predict_ids)
    result = {}
    if 'kernel-ridge' in missing:
        result['kernel-ridge'] = fit_gain('kernel-ridge', *args, representation='bge',
                                          parameters={'alpha': 1, 'gamma': 2}, config=semantic_config)
    if 'inclusion' in missing:
        result['inclusion'] = fit_inclusion(*args, representation='bge', config=semantic_config)
    return result


def cached_unit(path, material):
    if not path.exists():
        return None
    document = read_json(path)
    if (document.get('material') != material
            or document.get('material_sha256') != fingerprint(material)
            or document.get('payload_sha256') != fingerprint(document.get('prediction'))
            or document.get('import_sha256') != fingerprint(document.get('imports'))):
        raise SelectionError('incompatible/corrupt/partial utility cache unit')
    bundle = prediction_from_payload(document['prediction'])
    validate_bundle(bundle)
    partition = {'train_ids': material['train_ids'], 'validation_ids': material['predict_ids']}
    labels = dict(material['training_labels'])
    settings = {'estimators': {
        'kernel-ridge': {'kernel': 'precomputed', 'fit_intercept': False},
        'inclusion': {k: v for k, v in MODEL['inclusion'].items() if k != 'target'}}}
    from ..models import Prediction
    for value, head in [
        (Prediction(bundle.ids, expected_gain=bundle.expected_gain, info=bundle.info['gain']), 'kernel-ridge'),
        (Prediction(bundle.ids, p_positive=bundle.p_positive, info=bundle.info['inclusion']), 'inclusion')]:
        validate_component(value, partition, labels, head, settings)
    return bundle


def policy_result_identity(bundle, policy, protocol_identity):
    return fingerprint({'utility_identity': fingerprint(bundle.payload()),
                        'policy': policy, 'protocol_identity': protocol_identity})


def predict(config, checksum, run):
    run = Path(run)
    protocol, _ = require_replay(config, checksum, run)
    accepted, _, _ = verify_incumbent(config)
    context, store = accepted['context'], accepted['embedding_store']
    reader = original_components(accepted)
    outer = [p for p in context.manifest['partitions'] if p['role'] != 'reserved-final']
    partitions = context.inner['partitions'] + outer
    if len(partitions) != 40 or len({p['id'] for p in partitions}) != 40:
        raise SelectionError('exactly forty unique frozen development boundaries required')
    counts = {'fresh_gain_fits': 0, 'fresh_inclusion_fits': 0, 'imported_components': 0,
              'reused_new_units': 0, 'encodes': 0}
    started, cpu = time.perf_counter(), time.process_time()
    units = []
    for partition in partitions:
        # Validate title/ID scope before any analytical lookup.
        development_records(context, partition['train_ids'])
        development_records(context, partition['validation_ids'])
        labels = context.guard.labels_for(partition['train_ids'])
        material = utility_material(partition, labels, store)
        path = run / f'predictions/{partition["id"]}.json'
        bundle = cached_unit(path, material)
        if bundle is not None:
            counts['reused_new_units'] += 1
        else:
            imported, components = [], {}
            for head, parameters in [('kernel-ridge', {'alpha': 1, 'gamma': 2}),
                                      ('inclusion', accepted['semantic_config']['estimators']['inclusion'])]:
                value, receipt = reader.import_component(
                    partition, labels, head, parameters, accepted['semantic_config'])
                if value is not None:
                    components[head] = value
                    imported.append(receipt)
            if len(components) < 2 and 'parent_outer_id' not in partition:
                outer_bundle, receipt = import_outer(accepted, partition, labels)
                if outer_bundle is not None:
                    from ..models import Prediction
                    components = {
                        'kernel-ridge': Prediction(outer_bundle.ids, expected_gain=outer_bundle.expected_gain,
                                                  info=outer_bundle.info['gain']),
                        'inclusion': Prediction(outer_bundle.ids, p_positive=outer_bundle.p_positive,
                                               info=outer_bundle.info['inclusion'])}
                    imported = [receipt]
            counts['imported_components'] += len(components)
            missing = {'kernel-ridge', 'inclusion'} - set(components)
            if missing:
                components.update(fit_missing(context, partition, store, accepted['semantic_config'], missing))
                counts['fresh_gain_fits'] += 'kernel-ridge' in missing
                counts['fresh_inclusion_fits'] += 'inclusion' in missing
            for head, value in components.items():
                validate_component(value, partition, labels, head, accepted['semantic_config'])
            bundle = bundle_predictions(components['kernel-ridge'], components['inclusion'])
            payload = bundle.payload()
            write_json(path, {'material': material, 'material_sha256': fingerprint(material),
                              'prediction': payload, 'payload_sha256': fingerprint(payload),
                              'imports': imported, 'import_sha256': fingerprint(imported)}, run)
        units.append({'partition_id': partition['id'], 'path': str(path.relative_to(run)),
                      'sha256': sha256(path), 'utility_identity': fingerprint(bundle.payload()),
                      'material_identity': fingerprint(material), 'predict_ids': list(bundle.ids)})
    if counts['fresh_gain_fits'] + counts['fresh_inclusion_fits'] > 80:
        raise SelectionError('development fresh-fit budget exceeded')
    verify_inventory(read_json(run / 'preservation.json'))
    document = {'protocol_identity': protocol['identity'], 'units': units,
                'identity': fingerprint(units), 'counts': counts,
                'resources': {'wall_seconds': time.perf_counter() - started,
                              'cpu_seconds': time.process_time() - cpu,
                              'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              'new_cache_bytes': sum((run / u['path']).stat().st_size for u in units)}}
    path = run / 'predictions/index.json'
    if path.exists():
        old = read_json(path)
        if old['units'] != units or old['identity'] != document['identity']:
            raise SelectionError('completed prediction index drift')
        return document
    write_json(path, document, run)
    return document
