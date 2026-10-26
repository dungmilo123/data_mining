"""Development-stage orchestration linked to the successful corrective seal."""
from __future__ import annotations

from pathlib import Path
import sys

from ..data import ROOT, sha256
from ..splits import fingerprint
from .assets import verify_models
from .cache import verify_source
from .config import RepresentationError, read_json, validate_config
from .exchange import request
from .io import inventory, source_identity, verify_inventory, write_json
from .population import DevelopmentScope
from .preflight import guarded_worker
from .protocol import seal, verify_seal
from .references import verify_references
from .retry import evidence_inventory, validate_retry_plan, verify_prior_evidence
from .runtime import dependencies
from .vectors import extraction_material, extract_shards, load_vectors


# These are the mathematical extraction and asset implementations that actually
# passed smoke. New orchestration gets its own exact source seal; it cannot alter
# these implementations or silently spend another smoke allowance.
PREFLIGHT_DEPENDENCIES = (
    'src/reading_priority/representation_inclusion/encoders.py',
    'src/reading_priority/representation_inclusion/assets.py',
    'src/reading_priority/representation_inclusion/config.py',
    'src/reading_priority/embeddings.py', 'src/reading_priority/semantic.py',
    'src/reading_priority/data.py', 'src/reading_priority/splits.py',
    'pyproject.toml', 'uv.lock', 'runtimes/specter2/pyproject.toml', 'runtimes/specter2/uv.lock',
)


def checked_preflight(path, config):
    path = Path(path)
    protocol = read_json(path)
    verify_seal(protocol)
    validate_config(config)
    if (protocol.get('kind') != 'scientific-protocol'
            or protocol.get('preflight_checks_passed') is not True
            or protocol.get('configuration') != config):
        raise RepresentationError('a successful current scientific preflight is required')
    plan = read_json(path.parent / 'preflight-plan.json')
    authority = validate_retry_plan(plan, path.parent)
    if (protocol['plan_identity'] != plan['identity']
            or protocol.get('corrective_retry_identity') != authority['identity']):
        raise RepresentationError('scientific preflight/corrective authority mismatch')
    for name in PREFLIGHT_DEPENDENCIES:
        if sha256(ROOT / name) != protocol['source']['files'][name]:
            raise RepresentationError(f'verified extraction method/assets/runtime changed: {name}')
    return protocol


def prepare_development(config, run, preflight_path, models_path):
    run = Path(run)
    if run.exists():
        raise RepresentationError('development preparation requires a fresh namespace')
    scientific = checked_preflight(preflight_path, config)
    models = verify_models(models_path)
    if any(scientific['models'][c] != models['identity'] for c in 'BCD'):
        raise RepresentationError('models differ from scientific preflight')
    before, previous = inventory(), evidence_inventory()
    accepted, _, references = verify_references()
    scope = DevelopmentScope.from_context(accepted['context'])
    source = source_identity()
    document = seal({'schema_version': 1, 'kind': 'development-execution-protocol',
                     'scientific_protocol': scientific, 'configuration': config,
                     'preflight_path': str(Path(preflight_path).resolve().relative_to(ROOT)),
                     'preflight_sha256': sha256(preflight_path),
                     'models_path': str(Path(models_path).resolve().relative_to(ROOT)),
                     'models_sha256': sha256(models_path), 'models_identity': models['identity'],
                     'source': source, 'population_identity': scope.identity,
                     'rows': scope.rows([i for i, _ in scope.titles]),
                     'references_identity': references['identity'],
                     'state': 'development-prepared', 'new_final_evaluations': 0})
    verify_inventory(before)
    verify_prior_evidence(previous)
    for name, value in [('preservation', before), ('prior-evidence', previous),
                         ('references', references), ('execution-protocol', document)]:
        write_json(run / f'{name}.json', value, run)
    return document


def checked_execution(run):
    run = Path(run)
    protocol = read_json(run / 'execution-protocol.json')
    verify_seal(protocol)
    validate_config(protocol['configuration'])
    verify_source(protocol['source'])
    checked_preflight(ROOT / protocol['preflight_path'], protocol['configuration'])
    if (sha256(ROOT / protocol['preflight_path']) != protocol['preflight_sha256']
            or sha256(ROOT / protocol['models_path']) != protocol['models_sha256']):
        raise RepresentationError('execution preflight/model reference bytes changed')
    verify_inventory(read_json(run / 'preservation.json'))
    verify_prior_evidence(read_json(run / 'prior-evidence.json'))
    return protocol


def encode_candidate(run, candidate, *, stop_after=None):
    run = Path(run)
    protocol = checked_execution(run)
    if candidate not in 'BCD' or len(candidate) != 1:
        raise RepresentationError('only B/C/D may enter new development extraction')
    scientific = protocol['scientific_protocol']
    if scientific['resources'][candidate]['status'] != 'feasible':
        raise RepresentationError('infeasible candidate cannot encode')
    material = extraction_material(
        candidate, protocol['rows'], population_identity=protocol['population_identity'],
        models_identity=protocol['models_identity'],
        runtime=scientific['runtimes']['specter2' if candidate in 'BC' else 'main'],
        source=protocol['source'], protocol_identity=protocol['identity'])
    directory = run / f'embeddings/{candidate}'
    index_path = directory / 'index.json'
    if index_path.exists():
        return load_vectors(index_path, material)[1]
    dep = {**dependencies(), 'operation': 'development-bulk',
           'execution_protocol_path': str((run / 'execution-protocol.json').resolve()),
           'execution_protocol_identity': protocol['identity'],
           'material_identity': fingerprint(material),
           'stop_after': stop_after}
    manifest = request('encode', candidate, protocol['rows'], phase='development',
                       population_identity=protocol['population_identity'],
                       plan_identity=scientific['plan_identity'], dependencies=dep)
    # A distinct invocation namespace allows resume while retaining every request
    # and execution record; completed shards themselves remain immutable.
    attempt = 0
    while (run / f'extraction/{candidate}/attempt-{attempt:02d}/request.json').exists():
        attempt += 1
    base = run / f'extraction/{candidate}/attempt-{attempt:02d}'
    write_json(base / 'request.json', manifest, run)
    write_json(base / 'material.json', material, run)
    python = ROOT / ('runtimes/specter2/.venv/bin/python' if candidate in 'BC' else '.venv/bin/python')
    argv = [str(python), 'scripts/representation_bulk_worker.py', '--request',
            str(base / 'request.json'), '--material', str(base / 'material.json'),
            '--result', str(base / 'result.json'), '--run', str(run)]
    elapsed = sum(read_json(p)['wall_seconds'] for p in (run / 'execution').glob('bulk-*.json'))
    if elapsed >= 21600:
        raise RepresentationError('six-hour extraction pass budget already exhausted')
    execution = guarded_worker(argv, run, f'bulk-{candidate}-{attempt:02d}',
                               timeout=min(7200, 21600 - elapsed))
    if execution['exit_code'] != 0:
        raise RepresentationError(f'bulk extraction failed; preserve evidence: {execution["stderr"]}')
    result = read_json(base / 'result.json')
    verify_seal(result)
    if (result['request_identity'] != manifest['identity'] or not result['passed']
            or result['material_identity'] != fingerprint(material)):
        raise RepresentationError('bulk worker dependency/result integrity failure')
    if stop_after is not None:
        return result
    # The isolated worker publishes native shards only; float64 feature hashing
    # and the final index stay in the accepted main numerical environment.
    document = extract_shards(material, directory, run,
                              lambda _: (_ for _ in ()).throw(RepresentationError('missing committed worker shard')))
    checked_execution(run)
    return document
