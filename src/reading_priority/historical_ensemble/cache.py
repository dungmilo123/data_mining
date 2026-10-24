"""Content-bound supervised cache with atomic complete units and guarded resume.

Every root binds verified embedding payload identity, configuration, source,
fixtures, protocol/reference hashes, lock/software and original inputs.  Every
component additionally binds ordered training IDs/labels, prediction IDs,
model-input metadata, feature/tokenizer provenance, head parameters and target
semantics.  Numerically close vectors are still different dependencies.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import re

from ..data import sha256
from ..splits import fingerprint
from .config import EnsembleError, reference_path
from .io import check_destination, write_json
from .models import HeadOutput
from .predictions import PredictionError, from_payload as prediction_from_payload
from .source import SOURCE_FILES


CACHE_SCHEMA = 2


def head_payload(output):
    if not isinstance(output, HeadOutput):
        raise EnsembleError('cache requires a HeadOutput')
    for name, values in (('rating', output.rating), ('inclusion', output.inclusion)):
        if values is not None:
            if len(values) == 0:
                raise EnsembleError(f'{name} output is empty')
            if any(isinstance(value, bool) or not isinstance(value, (int, float, float))
                   or not math.isfinite(float(value)) for value in values):
                raise EnsembleError(f'{name} output contains invalid values')
    return {'rating': None if output.rating is None else list(output.rating),
            'inclusion': None if output.inclusion is None else list(output.inclusion),
            'info': dict(output.info)}


def head_from_payload(payload):
    if not isinstance(payload, dict) or set(payload) != {'rating', 'inclusion', 'info'}:
        raise EnsembleError('invalid cached head payload')
    if not isinstance(payload['info'], dict):
        raise EnsembleError('cached head info must be a mapping')
    if payload['rating'] is None and payload['inclusion'] is None:
        raise EnsembleError('cached head has no outputs')
    return HeadOutput(
        None if payload['rating'] is None else tuple(float(v) for v in payload['rating']),
        None if payload['inclusion'] is None else tuple(float(v) for v in payload['inclusion']),
        dict(payload['info']))


class HistoricalCache:
    def __init__(self, directory, identity, config, protected=()):
        self.directory = Path(directory)
        self.identity = deepcopy(identity)
        self.config = config
        self.protected = tuple(protected)
        self.loaded, self.saved = 0, 0
        if not isinstance(identity, dict):
            raise EnsembleError('cache identity must be a mapping')
        payload = identity.get('embedding_payload')
        if not isinstance(payload, dict):
            raise EnsembleError('cache root requires a verified embedding payload descriptor')
        if fingerprint(payload) != identity.get('embedding_identity'):
            raise EnsembleError('cache embedding payload descriptor/digest mismatch')
        if not isinstance(identity.get('source_manifest_fingerprint'), str):
            raise EnsembleError('cache root requires a source manifest fingerprint')
        if not isinstance(identity.get('configuration_checksum'), str):
            raise EnsembleError('cache root requires a configuration checksum')
        self.root = self.directory / 'identity.json'
        check_destination(self.root, config, self.protected)
        if self.root.exists():
            from ..semantic import read_json
            if read_json(self.root) != identity:
                raise EnsembleError('supervised cache root identity drift; use a fresh destination')
        else:
            if self.directory.exists() and any(self.directory.glob('*.json')):
                raise EnsembleError('partial supervised cache has no identity')
            write_json(self.root, identity, config, self.protected)

    def check_store(self, store):
        if self.identity['embedding_identity'] != store.identity:
            raise EnsembleError('in-memory embedding content identity differs from cache root')
        if self.identity['embedding_payload'] != store.payload_identity:
            raise EnsembleError('in-memory embedding descriptor differs from cache root')
        return True

    def _material(self, outer, variant, head, parameters, labels, feature_provenance,
                  predict_ids):
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', outer['id']):
            raise EnsembleError('unsafe outer cache identity')
        train_ids = tuple(outer['train_ids'])
        predict_ids = tuple(predict_ids)
        if len(train_ids) != len(labels):
            raise EnsembleError('cache training labels differ from IDs')
        if set(train_ids) & set(predict_ids):
            raise EnsembleError('cache training/prediction IDs overlap')
        if len(set(predict_ids)) != len(predict_ids):
            raise EnsembleError('cache prediction IDs contain duplicates')
        return {
            'schema_version': CACHE_SCHEMA,
            'root_identity_fingerprint': fingerprint(self.identity),
            'configuration_checksum': self.identity['configuration_checksum'],
            'source_manifest_fingerprint': self.identity['source_manifest_fingerprint'],
            'embedding_identity': self.identity['embedding_identity'],
            'embedding_payload': self.identity['embedding_payload'],
            'outer_id': outer['id'], 'role': outer['role'],
            'train_ids': list(train_ids),
            'training_labels': [[identity, labels[identity]] for identity in train_ids],
            'predict_ids': list(predict_ids),
            'variant': variant, 'head': head,
            'parameters': deepcopy(parameters),
            'target_semantics': ['Label', '1[Label>1]'],
            'feature_provenance': deepcopy(feature_provenance),
            'training_fingerprint': fingerprint({
                'train_ids': train_ids,
                'labels': [labels[identity] for identity in train_ids]}),
        }

    def _path(self, outer, variant, head, parameters, predict_ids):
        base = f"{outer['id']}__{variant}__{head}"
        suffix = fingerprint({'parameters': parameters,
                              'predict_ids': list(predict_ids)})[:16]
        return self.directory / f'{base}__{suffix}.json'

    def load(self, outer, variant, head, parameters, labels, feature_provenance,
             predict_ids):
        from ..semantic import read_json
        material = self._material(outer, variant, head, parameters, labels,
                                  feature_provenance, predict_ids)
        path = self._path(outer, variant, head, parameters, predict_ids)
        if not path.exists():
            return None
        document = read_json(path)
        if (document.get('schema_version') != CACHE_SCHEMA
                or document.get('material') != material
                or document.get('payload_sha256') != fingerprint(document.get('payload'))):
            raise EnsembleError(f'incompatible/partial supervised cache unit: {path}')
        output = head_from_payload(document['payload'])
        info = output.info
        if (list(info.get('training_ids', [])) != material['train_ids']
                or info.get('training_fingerprint') != material['training_fingerprint']
                or list(info.get('prediction_ids', [])) != material['predict_ids']):
            raise EnsembleError(f'cached head boundary mismatch: {path}')
        self.loaded += 1
        return output

    def save(self, outer, variant, head, parameters, labels, feature_provenance,
             predict_ids, output):
        material = self._material(outer, variant, head, parameters, labels,
                                  feature_provenance, predict_ids)
        path = self._path(outer, variant, head, parameters, predict_ids)
        if path.exists():
            raise EnsembleError('refusing to replace a completed supervised cache unit')
        if (list(output.info.get('training_ids', [])) != material['train_ids']
                or list(output.info.get('prediction_ids', [])) != material['predict_ids']):
            raise EnsembleError('fit output boundary differs from cache material')
        payload = head_payload(output)
        write_json(path, {'schema_version': CACHE_SCHEMA, 'material': material,
                          'payload_sha256': fingerprint(payload), 'payload': payload},
                   self.config, self.protected)
        self.saved += 1


def root_identity(config, checksum, references, store, source_checks, fixtures,
                  preservation, software):
    """Root dependencies shared by every component in one run."""
    from ..data import INPUTS, ROOT
    from ..semantic import semantic_source_fingerprint
    recursive = sorted((ROOT / 'src/reading_priority/historical_ensemble').glob('*.py'))
    wrappers = [ROOT / 'scripts/ensemble.py']
    return {
        'schema_version': CACHE_SCHEMA,
        'configuration_checksum': checksum,
        'configuration': deepcopy(config),
        'protocol': {
            'outer_order': list(config['outer_order']),
            'coverage': deepcopy(config['coverage']),
            'tolerances': deepcopy(config['tolerances']),
        },
        'reference_fingerprint': fingerprint(references),
        'reference_hashes': {
            name: {'path': str(reference['path']), 'sha256': reference['sha256']}
            for name, reference in config['references'].items()},
        'input_checksums': {name: sha256(path) for name, path in INPUTS.items()},
        'input_files': {name: str(path) for name, path in INPUTS.items()},
        'source_manifest_fingerprint': fingerprint(source_checks),
        'source_manifest': deepcopy(source_checks),
        'fixture_fingerprint': fingerprint(fixtures),
        'fixtures': deepcopy(fixtures),
        'historical_implementation': [deepcopy(entry) for entry in SOURCE_FILES],
        'new_source': [{'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)}
                       for path in recursive if path.is_file()],
        'wrappers': [{'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)}
                     for path in wrappers if path.is_file()],
        'reused_source': {
            'semantic_source_fingerprint': semantic_source_fingerprint(),
            'reused_modules': {str(path.relative_to(ROOT)): sha256(path) for path in (
                ROOT / 'src/reading_priority' / name for name in (
                    'data.py', 'metric.py', 'splits.py', 'embeddings.py',
                    'semantic.py', 'semantic_io.py', 'classical.py',
                    'models.py', 'selection.py'))},
        },
        'lock_sha256': sha256(ROOT / 'uv.lock'),
        'preservation_fingerprint': fingerprint(preservation),
        'preservation': deepcopy(preservation),
        'embedding_identity': store.identity,
        'embedding_payload': store.payload_identity,
        'software': dict(software),
    }


def validate_reference_row(row, context, kind):
    """Validate saved LICS/classical-style rows without fitting."""
    from ..metric import evaluate
    outer = next((p for p in context.manifest['partitions']
                  if p['id'] == row.get('outer_id') and p['role'] != 'reserved-final'),
                 None)
    if outer is None or row.get('role') != outer['role']:
        raise EnsembleError(f'{kind}: outer role/identity mismatch')
    ids = tuple(row['predictions']['ids'])
    if ids != tuple(outer['validation_ids']):
        raise EnsembleError(f'{kind}: prediction membership/order differs')
    if row['n_training'] != len(outer['train_ids']) or row['n_validation'] != len(ids):
        raise EnsembleError(f'{kind}: training boundary differs')
    truth = context.guard.labels_for(ids)
    try:
        metrics = evaluate(truth.items(), row['primary_priorities']).__dict__.copy()
    except (KeyError, TypeError, ValueError) as exc:
        raise EnsembleError(f'{kind}: invalid saved priorities: {exc}') from exc
    if metrics != row['primary_metrics']:
        raise EnsembleError(f'{kind}: canonical metrics differ from saved evidence')
    payload = row['predictions']
    for name in ('expected_gain', 'p_positive'):
        values = payload.get(name)
        if values is None or len(values) != len(ids):
            raise EnsembleError(f'{kind}: incomplete {name} utilities')
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(float(value)) for value in values):
            raise EnsembleError(f'{kind}: nonfinite {name} utilities')
    if any(float(value) < 0 or float(value) > 1 for value in payload['p_positive']):
        raise EnsembleError(f'{kind}: saved probability outside [0,1]')
    return outer
