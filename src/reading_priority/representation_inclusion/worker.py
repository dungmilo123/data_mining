"""Label-free smoke execution shared by isolated and main-runtime workers."""
from __future__ import annotations

import hashlib
import io
import resource
import time
from pathlib import Path

import numpy as np

from ..data import sha256
from ..embeddings import vector_payload_sha256
from ..splits import fingerprint
from .config import RepresentationError, read_json
from .encoders import load_encoder
from .exchange import runtime_receipt, validate_request
from .io import publish, write_json
from .protocol import seal, verify_seal
from .vectors import validate_vectors


def validate_population(document):
    validate_request(document)
    dependencies = document['dependencies']
    plan = read_json(dependencies['plan_path'])
    verify_seal(plan)
    from .retry import validate_retry_plan
    validate_retry_plan(plan, Path(dependencies['plan_path']).parent)
    references = read_json(dependencies['references_path'])
    if (plan['identity'] != document['plan_identity']
            or references['identity'] != plan['references_identity']
            or fingerprint({k: v for k, v in references.items() if k != 'identity'}) != references['identity']
            or document['population_identity'] != plan['population_identity']):
        raise RepresentationError('worker population/plan/reference identity mismatch')
    allowed = dict(references['bge']['title_fingerprints'])
    for row in document['rows']:
        if allowed.get(row['id']) != hashlib.sha256(row['title'].encode()).hexdigest():
            raise RepresentationError('worker protected/test/changed-title rejection')
    if dependencies.get('operation') != 'smoke' or [(r['id'], r['title']) for r in document['rows']] != [
            tuple(r) for r in plan['smoke_titles']]:
        raise RepresentationError('only the exact sealed sixteen smoke titles are admitted')
    return plan


def execute_smoke(document, run, result_path):
    from contextlib import ExitStack
    from unittest.mock import patch
    def prohibited(*args, **kwargs):
        raise RepresentationError('local-only worker attempted network access')
    with ExitStack() as stack:
        for target in ('socket.socket', 'socket.create_connection', 'socket.getaddrinfo'):
            stack.enter_context(patch(target, side_effect=prohibited))
        return _execute_smoke(document, run, result_path)


def _execute_smoke(document, run, result_path):
    validate_population(document)
    started, cpu = time.perf_counter(), time.process_time()
    dependencies = document['dependencies']
    models_path = Path(dependencies['models_path'])
    if sha256(models_path) != dependencies['models_file_sha256']:
        raise RepresentationError('worker models manifest checksum mismatch')
    encoder = load_encoder(document['candidate'], models_path)
    if encoder.assets_identity != dependencies['models_identity']:
        raise RepresentationError('worker models content identity mismatch')
    rows = document['rows']
    ids = [r['id'] for r in rows]
    batch = encoder.profile['batch_size']
    matrices, reports = [], []
    for effective in (batch, batch, max(1, batch // 2)):
        matrix, report = encoder.encode(rows, batch_size=effective)
        validate_vectors(matrix, ids, document['candidate'])
        matrices.append(matrix)
        reports.append(report)
    checks = {'repeat': np.allclose(matrices[0], matrices[1], atol=1e-6, rtol=1e-6),
              'smaller_batch': np.allclose(matrices[0], matrices[2], atol=1e-6, rtol=1e-6),
              'frozen': all(r['frozen_parameters'] for r in reports),
              'alignment': all(m.shape == matrices[0].shape for m in matrices),
              'nondegenerate': all(np.unique(m, axis=0).shape[0] > 1 for m in matrices)}
    checks = {k: bool(v) for k, v in checks.items()}
    stream = io.BytesIO()
    np.savez_compressed(stream, first=matrices[0], repeat=matrices[1], smaller=matrices[2])
    payload_path = Path(result_path).with_suffix('.npz')
    publish(payload_path, stream.getvalue(), run)
    result = seal({'schema_version': 1, 'passed': all(checks.values()),
                   'request_identity': document['identity'], 'candidate': document['candidate'],
                   'dependencies': dependencies, 'ids': ids,
                   'input_sha256': fingerprint(rows), 'runtime': runtime_receipt(),
                   'encodes': 48, 'checks': checks, 'reports': reports,
                   'payload_sha256': sha256(payload_path),
                   'native_payload_sha256': [vector_payload_sha256(m, ids) for m in matrices],
                   'repeat_max_abs': float(np.max(np.abs(matrices[0] - matrices[1]))),
                   'smaller_batch_max_abs': float(np.max(np.abs(matrices[0] - matrices[2]))),
                   'wall_seconds': time.perf_counter() - started,
                   'cpu_seconds': time.process_time() - cpu,
                   'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})
    write_json(result_path, result, run)
    return result
