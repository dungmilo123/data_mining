"""Manifest exchange shared by orchestrator and isolated extraction worker."""
from __future__ import annotations

import hashlib
from importlib.metadata import distributions
import platform

from ..splits import fingerprint
from .config import REGISTRY, RepresentationError, profiles
from .protocol import seal, verify_seal


REQUEST_FIELDS = {'schema_version', 'action', 'candidate', 'registry', 'profile', 'rows',
                  'phase', 'population_identity', 'plan_identity', 'dependencies', 'identity'}


def request(action, candidate, rows, *, phase, population_identity, plan_identity, dependencies):
    document = seal({'schema_version': 1, 'action': action, 'candidate': candidate,
                     'registry': REGISTRY.get(candidate), 'profile': profiles().get(candidate),
                     'rows': rows, 'phase': phase, 'population_identity': population_identity,
                     'plan_identity': plan_identity, 'dependencies': dependencies})
    validate_request(document)
    return document


def validate_request(document):
    verify_seal(document)
    if set(document) != REQUEST_FIELDS or document['schema_version'] != 1:
        raise RepresentationError('worker request schema/extra fields rejected')
    candidate = document['candidate']
    if (candidate not in ('B', 'C', 'D') or document['registry'] != REGISTRY[candidate]
            or document['profile'] != profiles()[candidate]):
        raise RepresentationError('worker request model/adapter/profile drift')
    if document['action'] not in ('probe', 'encode'):
        raise RepresentationError('unknown worker action')
    if document['phase'] != 'development':
        raise RepresentationError('worker requires development phase; submission needs separate authorization')
    if document['action'] == 'probe' and document['rows']:
        raise RepresentationError('runtime probe cannot encode rows')
    if document['action'] == 'encode' and not document['rows']:
        raise RepresentationError('encoding requires rows')
    ids = []
    for row in document['rows']:
        if set(row) != {'id', 'title', 'input_sha256'}:
            raise RepresentationError('worker rows reject labels/metadata')
        if (not isinstance(row['id'], str) or not row['id']
                or not isinstance(row['title'], str) or not row['title'].strip()
                or row['input_sha256'] != hashlib.sha256(row['title'].encode()).hexdigest()):
            raise RepresentationError('worker input ID/title/digest invalid')
        ids.append(row['id'])
    if len(ids) != len(set(ids)):
        raise RepresentationError('duplicate worker row IDs')
    if not isinstance(document['dependencies'], dict) or not document['dependencies']:
        raise RepresentationError('worker dependencies are required')
    return document


def runtime_receipt():
    packages = {dist.metadata['Name'].lower().replace('_', '-'): dist.version
                for dist in distributions()}
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': dict(sorted(packages.items()))}


def validate_result(document, original, *, require_passed=True):
    verify_seal(document)
    validate_request(original)
    if (document.get('request_identity') != original['identity']
            or document.get('candidate') != original['candidate']
            or document.get('dependencies') != original['dependencies']
            or document.get('ids') != [row['id'] for row in original['rows']]
            or document.get('input_sha256') != fingerprint(original['rows'])
            or (require_passed and document.get('passed') is not True)
            or not document.get('runtime')):
        raise RepresentationError('worker result/request integrity mismatch')
    return document
