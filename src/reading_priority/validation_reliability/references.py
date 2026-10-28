"""Read-only Change 11 reference bridge and phase-scoped analytical access.

The submission cache is authenticated in full, but only its test rows leave
this bridge. Its development rows are used solely for the declared overlap
check. Supervised development features always come from the development cache.
Authenticating historical receipts does not create a new final evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from ..data import INPUTS, ROOT, Paper, load_papers, sha256
from ..embeddings import vector_payload_sha256
from ..finalization.vectors import (PhasePool, all_train_test_titles,
                                    load_finalization_vectors)
from ..inclusion_head.references import _relative_paths
from ..representation_inclusion.references import verify_references as accepted_references
from ..semantic import development_records
from ..splits import fingerprint, normalize_title
from ..inclusion_head.io import read_json


class ReferenceError(ValueError):
    """Missing, modified, or out-of-scope accepted reference material."""


REFERENCE_HASHES = {
    'artifacts/change01/splits.json':
        'f34d8f700d7db2e8a74de4bcb0675fbf8174b3eaefd5e665a620c06bd2de97fd',
    'artifacts/change02/inner-splits.json':
        '2bdb3cb9d0b6b5d91cf55b26e7e784a3fc5925318504d9889ccf3f85436f9ef7',
    'artifacts/change08/main-v2/predictions/index.json':
        'e8811369c9c60caf66cd4977424887d91403359881b6d09fe977518e6301cf10',
    'artifacts/change07/main-v3/submission/submission.csv':
        '85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec',
    'artifacts/change07/final-consumption.json':
        'fa5514aa5c67f83056e163bf10095dd870071a16d04ca179f3deffe0eed601b7',
}
DEVELOPMENT_IDENTITY = '7c82c81f4dc7bd03ae0d18966f75d8662afe05958ba2f3e9eccfc35f31928ef7'
SUBMISSION_IDENTITY = '4ee8db4346fdbce593aa934d545e128a9a76b57811cab1fdbfa62432bfba03bf'
UNIT_INDEX_IDENTITY = '64483b1c4b80bb0337be399fdae964c6ef8195bb0d7eb572a6bd87251acb9a95'
SUBMISSION_INDEX = ROOT / 'artifacts/change07/main-v3/submission/vectors/index.json'


def check_hash(path, expected):
    path = Path(path)
    if not path.is_file() or sha256(path) != expected:
        raise ReferenceError(f'accepted reference checksum drift or missing file: {path}')
    return {'path': str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            'sha256': expected}


def portable_bridge(legacy):
    """Authenticate the original receipt, then hash its canonical relative form.

    The legacy receipt hashes checkout-local paths. Keeping that hash after
    rewriting the paths would bind an identity to a different payload and make
    every downstream seal checkout-dependent. Accepted asset/component hashes
    remain opaque and unchanged; only this imported receipt envelope is rehashed.
    """
    material = {key: value for key, value in legacy.items() if key != 'identity'}
    if legacy.get('identity') != fingerprint(material):
        raise ReferenceError('legacy reference receipt identity drift before canonicalization')
    # Normalize tuples as well as paths: the envelope must compare equal to its
    # persisted JSON form, not merely serialize to identical bytes. This changes
    # no JSON payload or hash, and prevents a false tuple-versus-list drift alarm.
    portable = json.loads(json.dumps(_relative_paths(material), allow_nan=False))
    portable['identity'] = fingerprint(portable)
    return portable


@dataclass(frozen=True)
class DevelopmentScope:
    """Validate an entire ID/title request before the first label/vector lookup."""
    papers: tuple[Paper, ...]
    reserved_ids: frozenset[str]
    reserved_groups: frozenset[str]

    def __post_init__(self):
        ids = tuple(p.id for p in self.papers)
        if not ids or ids != tuple(sorted(set(ids))):
            raise ReferenceError('development metadata requires unique canonical IDs')
        for paper in self.papers:
            if (paper.id in self.reserved_ids
                    or normalize_title(paper.title) in self.reserved_groups):
                raise ReferenceError('reserved-final ID or overlapping title group in development')

    @property
    def ids(self):
        return tuple(p.id for p in self.papers)

    def records(self, ids):
        ids = tuple(ids)
        lookup = {p.id: p for p in self.papers}
        if not ids or len(ids) != len(set(ids)):
            raise ReferenceError('analytical requests require nonempty unique development IDs')
        if any(i in self.reserved_ids or i not in lookup for i in ids):
            raise ReferenceError('reserved-final/test/unknown analytical request')
        return tuple(lookup[i] for i in ids)

    def labels_for(self, ids, guard):
        ids = tuple(ids)
        self.records(ids)
        return guard.labels_for(ids)

    def vectors_for(self, ids, store):
        return store.lookup('bge', self.records(ids))


def population_scope(context, test):
    records = {p.id: p for p in context.papers}
    reserved = frozenset(context.reserved)
    if (len(records) != 2494 or len(context.papers) != 2494 or len(reserved) != 298
            or not reserved.issubset(records)):
        raise ReferenceError('expected exact 2,494 train / 298 reserved-final IDs')
    groups = frozenset(normalize_title(records[i].title) for i in reserved)
    papers = development_records(context, sorted(set(records) - reserved))
    scope = DevelopmentScope(papers, reserved, groups)
    test_ids = [p.id for p in test]
    if (len(scope.ids) != 2196 or len(test_ids) != 596 or len(set(test_ids)) != 596
            or set(test_ids) & set(records)):
        raise ReferenceError('expected disjoint exact 2,196 development / 596 test populations')
    if any(normalize_title(p.title) in groups for p in test):
        raise ReferenceError('reserved-final overlapping title group in test audit population')
    return scope


def verify_unit_population(context, units):
    partitions = [p for p in context.manifest['partitions'] if p['role'] != 'reserved-final']
    partitions += context.inner['partitions']
    expected = {p['id']: p for p in partitions}
    if len(partitions) != 40 or len(expected) != 40 or set(units) != set(expected):
        raise ReferenceError('all forty exact Change 08 boundary units are required')
    for key, partition in expected.items():
        unit = units[key]
        if (unit['partition'] != partition
                or list(unit['ids']) != partition['validation_ids']
                or unit['training_ids_sha256'] != fingerprint(partition['train_ids'])
                or unit['predict_ids_sha256'] != fingerprint(partition['validation_ids'])):
            raise ReferenceError('Change 08 unit ordered membership identity drift')


def compare_overlap(development, submission, ids):
    """Tolerance is a repeatability check, never a cache-identity definition."""
    development, submission = np.asarray(development), np.asarray(submission)
    if (development.shape != submission.shape or development.shape != (len(ids), 768)
            or not np.isfinite(development).all() or not np.isfinite(submission).all()
            or not np.allclose(development, submission, atol=1e-6, rtol=1e-6)):
        raise ReferenceError('accepted same-profile BGE overlap exceeds atol=rtol=1e-6')
    return {'rows': len(ids), 'atol': 1e-6, 'rtol': 1e-6,
            'max_absolute_difference': float(np.max(np.abs(
                development.astype(np.float64) - submission.astype(np.float64)))),
            'development_payload_sha256': vector_payload_sha256(development, ids),
            'submission_payload_sha256': vector_payload_sha256(submission, ids),
            'authoritative_supervised_source': 'development cache only',
            'identity_rule': 'exact payload bytes; tolerance does not permit substitution'}


def submission_test_vectors(context, scope, test, development_matrix):
    index = read_json(SUBMISSION_INDEX)
    if index.get('identity') != SUBMISSION_IDENTITY:
        raise ReferenceError('accepted submission BGE identity drift')
    # All training titles are used only to authenticate the historical container.
    # There is no analytical request for a reserved-final row.
    pool = PhasePool('submission', all_train_test_titles(context.papers, test),
                     index['gate_identity'], frozenset(p.id for p in context.papers),
                     frozenset(p.id for p in test))
    store = load_finalization_vectors(SUBMISSION_INDEX, pool, index['material'], ('bge',))
    if store.identity != SUBMISSION_IDENTITY:
        raise ReferenceError('accepted submission BGE payload identity drift')
    overlap = compare_overlap(development_matrix, store.lookup('bge', scope.papers), scope.ids)
    matrix = store.lookup('bge', test)
    return matrix, overlap, {'identity': store.identity,
                             'payload_identity': store.payload_identity,
                             'index_sha256': sha256(SUBMISSION_INDEX),
                             'test_payload_sha256': vector_payload_sha256(matrix, tuple(p.id for p in test))}


@dataclass(frozen=True)
class ReferenceBundle:
    scope: DevelopmentScope
    test: tuple[Paper, ...]
    development_store: object
    label_guard: object
    historical_units: dict
    test_vectors: np.ndarray
    receipt: dict

    def labels_for(self, ids):
        return self.scope.labels_for(ids, self.label_guard)

    def vectors_for(self, ids):
        return self.scope.vectors_for(ids, self.development_store)


def verify_references():
    """Authenticate every declared reference without fitting, encoding or writing."""
    checked = {path: check_hash(ROOT / path, digest)
               for path, digest in REFERENCE_HASHES.items()}
    accepted, units, legacy = accepted_references()
    context, development_store = accepted['context'], accepted['embedding_store']
    if (development_store.identity != DEVELOPMENT_IDENTITY
            or legacy['change08']['identity'] != UNIT_INDEX_IDENTITY):
        raise ReferenceError('accepted development BGE or Change 08 index identity drift')
    input_hashes = legacy['incumbent']['input_checksums']
    for name, path in INPUTS.items():
        checked[name] = check_hash(path, input_hashes[name])
    test_dataset = load_papers(INPUTS['test_formatted.csv'])
    if test_dataset.labels is not None:
        raise ReferenceError('test audit population must be label-free')
    test = tuple(sorted(test_dataset.papers, key=lambda p: p.id))
    scope = population_scope(context, test)
    if scope.ids != development_store.pool.ids:
        raise ReferenceError('exact development cache IDs/order differ from development population')
    verify_unit_population(context, units)
    matrix = scope.vectors_for(scope.ids, development_store)
    test_matrix, overlap, submission = submission_test_vectors(context, scope, test, matrix)
    # Immutable storage prevents caller-side changes after content authentication.
    test_matrix = np.frombuffer(test_matrix.tobytes(order='C'), dtype=np.float32).reshape(test_matrix.shape)
    receipt = {
        'schema_version': 1, 'passed': True, 'references': checked,
        'accepted_bridge': portable_bridge(legacy),
        'population': {'development_ids': list(scope.ids),
                       'reserved_final_ids': sorted(scope.reserved_ids),
                       'reserved_final_title_groups': sorted(scope.reserved_groups),
                       'test_ids': [p.id for p in test]},
        'development_bge_identity': development_store.identity,
        'submission_bge': submission, 'overlap': overlap,
        'model_fits': 0, 'encodes': 0, 'new_final_evaluations': 0,
    }
    receipt['identity'] = fingerprint(receipt)
    return ReferenceBundle(scope, test, development_store, context.guard, units, test_matrix, receipt)
