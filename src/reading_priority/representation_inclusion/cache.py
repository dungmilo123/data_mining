"""Exact predictive dependencies and immutable, phase-specific cache units."""
from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..data import ROOT, sha256
from ..splits import fingerprint
from .config import REGISTRY, RepresentationError, protocol_defaults
from .io import cached_json, write_json
from .protocol import verify_seal


def verify_source(source, root=ROOT):
    if source.get('identity') != fingerprint(source.get('files')):
        raise RepresentationError('execution source descriptor identity drift')
    for name, digest in source['files'].items():
        path = Path(root) / name
        if not path.is_file() or sha256(path) != digest:
            raise RepresentationError(f'sealed execution source/lock drift: {name}')


def supervised_material(candidate, partition, labels, vectors, gain_unit, protocol, source):
    if candidate not in REGISTRY:
        raise RepresentationError('unregistered inclusion representation')
    train, predict = list(partition['train_ids']), list(partition['validation_ids'])
    if (len(train) != len(set(train)) or len(predict) != len(set(predict))
            or set(train) & set(predict) or set(labels) != set(train)):
        raise RepresentationError('supervised material requires exact disjoint boundaries and training truth only')
    defaults = protocol_defaults()
    return {'schema_version': 2, 'phase': 'development', 'candidate': candidate,
            'registry': REGISTRY[candidate], 'partition_id': partition['id'],
            'train_ids': train, 'predict_ids': predict,
            'training_labels': [[i, labels[i]] for i in train],
            'head': defaults['head'], 'policy': defaults['policy'],
            'vectors': vectors, 'gain_identity': gain_unit['gain_identity'],
            'accepted_bundle_identity': gain_unit['utility_identity'],
            'membership_identity': fingerprint({'train_ids': train, 'predict_ids': predict}),
            'scientific_protocol_identity': protocol['scientific_protocol']['identity'],
            'execution_protocol_identity': protocol['identity'], 'source': source,
            'main_lock_sha256': source['files']['uv.lock'],
            'worker_lock_sha256': source['files']['runtimes/specter2/uv.lock'],
            'software': {name: version(name) for name in ('numpy', 'scipy', 'scikit-learn', 'threadpoolctl')}}


def validate_probability_payload(payload, material):
    if (set(payload) != {'ids', 'p_positive', 'fits', 'import_identity'}
            or payload['ids'] != material['predict_ids']):
        raise RepresentationError('candidate probability payload schema/order drift')
    probability = np.asarray(payload['p_positive'], dtype=np.float64)
    if (probability.shape != (len(payload['ids']),) or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))):
        raise RepresentationError('invalid native candidate probabilities')
    if payload['fits'] != (0 if material['candidate'] == 'A' else 1):
        raise RepresentationError('candidate fit count must be zero for A or one fixed logistic fit')
    if material['candidate'] == 'A' and not payload['import_identity']:
        raise RepresentationError('A must retain its accepted inclusion import identity')
    if material['candidate'] != 'A' and payload['import_identity'] is not None:
        raise RepresentationError('challenger probabilities cannot impersonate accepted imports')
    return payload


def load_probability_unit(path, material):
    payload = cached_json(path, material)
    return None if payload is None else validate_probability_payload(payload, material)


def publish_probability_unit(path, material, payload, run):
    validate_probability_payload(payload, material)
    write_json(path, {'material': material, 'material_sha256': fingerprint(material),
                      'payload': payload, 'payload_sha256': fingerprint(payload)}, run)


def cached_or_compute(path, material, run, compute):
    existing = load_probability_unit(path, material)
    if existing is not None:
        return existing, False
    payload = compute()
    publish_probability_unit(path, material, payload, run)
    return payload, True


def orchestrate_units(run, materials, compute, *, stop_after=None):
    """One atomic unit per boundary, with exact compatible resume and fit caps."""
    run = Path(run)
    keys = [(m['candidate'], m['partition_id']) for m in materials]
    if (len(keys) != len(set(keys))
            or sum(candidate != 'A' for candidate, _ in keys) > 120
            or sum(candidate == 'A' for candidate, _ in keys) > 40):
        raise RepresentationError('duplicate inclusion units or declared 40/120 budget exceeded')
    units, fresh_fits, new_units = [], 0, 0
    for material in materials:
        path = run / f'predictions/{material["candidate"]}/{material["partition_id"]}.json'
        payload, created = cached_or_compute(path, material, run, lambda: compute(material))
        fresh_fits += payload['fits'] if created else 0
        new_units += int(created)
        units.append({'candidate': material['candidate'], 'partition_id': material['partition_id'],
                      'path': str(path.relative_to(run)), 'sha256': sha256(path),
                      'material_identity': fingerprint(material),
                      'payload_identity': fingerprint(payload)})
        if stop_after is not None and new_units >= stop_after:
            return {'state': 'interrupted-after-complete-unit', 'fresh_fits': fresh_fits, 'units': units}
    return {'state': 'predictions-complete', 'fresh_fits': fresh_fits, 'units': units,
            'identity': fingerprint(units)}
