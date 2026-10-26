"""Bounded label-free smoke, resource measurements, and feasibility seal."""
from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

from ..data import ROOT, sha256
from .assets import verify_models
from .config import RepresentationError, read_json
from .exchange import request, runtime_receipt, validate_result
from .io import source_identity, verify_inventory, write_json
from .population import DevelopmentScope
from .protocol import scientific_protocol, seal, verify_seal
from .references import verify_references
from .runtime import dependencies, restore_and_probe


def disk_bytes(paths):
    seen, total = set(), 0
    for root in paths:
        for path in Path(root).rglob('*'):
            if path.is_file():
                stat = path.stat()
                key = (stat.st_dev, stat.st_ino)
                if key not in seen:
                    total += stat.st_size
                    seen.add(key)
    return total


def available_memory():
    values = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(values['MemAvailable'].strip().split()[0]) * 1024


def classify_execution(execution):
    """Only the supervising resource guard establishes automatic infeasibility.

    Tracebacks, missing assets, adapter mismatches and arbitrary nonzero exits
    are unresolved execution/integrity failures. Never infer compatibility or
    resource impossibility from exception text.
    """
    reason = execution.get('limit_reason')
    if reason in ('worker-rss-limit', 'worker-time-limit') and execution['exit_code'] != 0:
        return 'resource-infeasible'
    if execution['exit_code'] != 0 or reason is not None:
        raise RepresentationError('preflight execution/integrity failure; feasibility is unresolved: '
                                  + execution.get('stderr', ''))
    return 'completed'


def require_smoke_checks(result):
    required = {'repeat', 'smaller_batch', 'frozen', 'alignment', 'nondegenerate'}
    if (result.get('passed') is not True or set(result.get('checks', {})) != required
            or any(value is not True for value in result['checks'].values())
            or result.get('encodes') != 48):
        raise RepresentationError('smoke integrity/repeatability checks failed; not model infeasibility')


def guarded_worker(argv, run, name, *, timeout=240, rss_limit=8 * 1024**3):
    started = time.perf_counter()
    peak, reason = 0, None
    process = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, start_new_session=True)
    while True:
        status = Path(f'/proc/{process.pid}/status')
        if status.exists():
            lines = status.read_text().splitlines()
            rss = next((int(line.split()[1]) * 1024 for line in lines if line.startswith('VmRSS:')), 0)
            peak = max(peak, rss)
        if peak > rss_limit or time.perf_counter() - started > timeout:
            reason = 'worker-rss-limit' if peak > rss_limit else 'worker-time-limit'
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
            break
        try:
            stdout, stderr = process.communicate(timeout=0.1)
            break
        except subprocess.TimeoutExpired:
            pass
    receipt = seal({'argv': argv, 'cwd': str(ROOT), 'exit_code': process.returncode,
                    'stdout': stdout, 'stderr': stderr, 'limit_reason': reason,
                    'wall_seconds': time.perf_counter() - started, 'observed_peak_rss_bytes': peak})
    write_json(Path(run) / f'execution/{name}.json', receipt, run)
    return receipt


def smoke(config, run, models_path):
    from .retry import validate_retry_plan, verify_prior_evidence
    run = Path(run)
    plan = read_json(run / 'preflight-plan.json')
    verify_seal(plan)
    if plan['configuration'] != config or plan['source'] != source_identity():
        raise RepresentationError('source/config changed after plan; use fresh preparation')
    retry_authority = validate_retry_plan(plan, run)
    models = verify_models(models_path)
    accepted, _, references = verify_references()
    scope = DevelopmentScope.from_context(accepted['context'])
    if scope.identity != plan['population_identity'] or references['identity'] != plan['references_identity']:
        raise RepresentationError('preflight reference/population drift')
    # Installation occurs before loading any candidate and does not encode titles.
    runtime = restore_and_probe(run)
    rows = scope.rows([i for i, _ in plan['smoke_titles']])
    disk = disk_bytes([ROOT / 'artifacts/change10', ROOT / 'runtimes/specter2'])
    hardware = {'platform': platform.platform(), 'logical_cpus': os.cpu_count(),
                'cpuinfo': Path('/proc/cpuinfo').read_text().split('model name', 1)[-1].split('\n', 1)[0],
                'available_memory_bytes': available_memory(),
                'available_disk_bytes': shutil.disk_usage(ROOT).free,
                'new_storage_bytes': disk, 'accelerator': 'unavailable; CPU-only protocol'}
    write_json(run / 'hardware.json', hardware, run)
    if (disk > 8 * 1024**3 or hardware['available_disk_bytes'] < 128 * 1024**2
            or hardware['available_memory_bytes'] < 8 * 1024**3):
        raise RepresentationError('current memory/disk cannot support sealed preflight ceiling')
    resources = {'A': seal({'candidate': 'A', 'plan_identity': plan['identity'],
                             'status': 'feasible', 'evidence': 'verified accepted cache-only baseline',
                             'encodes': 0, 'fits': 0})}
    for candidate in ('B', 'C', 'D'):
        verify_prior_evidence(read_json(run / 'prior-evidence.json'))
        dep = {**dependencies(), 'models_path': str(Path(models_path).resolve()),
               'models_file_sha256': sha256(models_path), 'models_identity': models['identity'],
               'plan_path': str((run / 'preflight-plan.json').resolve()),
               'references_path': str((run / 'references.json').resolve()), 'operation': 'smoke'}
        manifest = request('encode', candidate, rows, phase='development',
                           population_identity=scope.identity, plan_identity=plan['identity'], dependencies=dep)
        scope.validate_rows(manifest['rows'])
        request_path = run / f'smoke/{candidate}/request.json'
        result_path = run / f'smoke/{candidate}/result.json'
        write_json(request_path, manifest, run)
        python = ROOT / ('runtimes/specter2/.venv/bin/python' if candidate in ('B', 'C') else '.venv/bin/python')
        script = 'runtimes/specter2/worker.py' if candidate in ('B', 'C') else 'scripts/representation_worker.py'
        execution = guarded_worker([str(python), script, '--request', str(request_path),
                                     '--result', str(result_path), '--run', str(run)], run, f'smoke-{candidate}')
        try:
            outcome = classify_execution(execution)
        except RepresentationError as exc:
            write_json(run / 'preflight-failure.json', seal({
                'state': 'blocked-execution-integrity', 'candidate': candidate,
                'plan_identity': plan['identity'], 'execution_identity': execution['identity'],
                'reason': str(exc), 'scientific_protocol_published': False}), run)
            raise
        if outcome == 'resource-infeasible':
            resources[candidate] = seal({'candidate': candidate, 'plan_identity': plan['identity'],
                                          'status': 'infeasible', 'evidence': execution['identity'],
                                          'reason': execution['limit_reason'] or execution['stderr']})
            continue
        result = validate_result(read_json(result_path), manifest, require_passed=False)
        require_smoke_checks(result)
        estimated = result['reports'][0]['wall_seconds'] / 16 * 2196 + (
            result['wall_seconds'] - sum(r['wall_seconds'] for r in result['reports']))
        feasible = (result['passed'] and result['peak_rss_bytes'] <= 8 * 1024**3
                    and estimated <= 7200)
        resources[candidate] = seal({'candidate': candidate, 'plan_identity': plan['identity'],
                                      'status': 'feasible' if feasible else 'infeasible',
                                      'evidence': result['identity'], 'execution_identity': execution['identity'],
                                      'smoke_rows': result['encodes'], 'checks_passed': result['passed'],
                                      'peak_rss_bytes': result['peak_rss_bytes'],
                                      'wall_seconds': result['wall_seconds'], 'cpu_seconds': result['cpu_seconds'],
                                      'estimated_seconds': estimated,
                                      'estimated_vector_bytes': 2196 * config['registry'][candidate]['dimension'] * 12,
                                      'repeat_max_abs': result['repeat_max_abs'],
                                      'smaller_batch_max_abs': result['smaller_batch_max_abs']})
    verify_inventory(read_json(run / 'preservation.json'))
    verify_prior_evidence(read_json(run / 'prior-evidence.json'))
    consumption = seal({'schema_version': 1, 'retry_authorization_identity': retry_authority['identity'],
                        'observed_retry_rows': {c: r.get('smoke_rows', 0) for c, r in resources.items()},
                        'prior_rows': retry_authority['previously_encoded_rows'],
                        'additional_qwen_rows': resources.get('D', {}).get('smoke_rows', 0),
                        'prior_evidence_unchanged': True})
    if consumption['observed_retry_rows'] != retry_authority['retry_encoded_rows']:
        raise RepresentationError('corrective smoke did not complete its exact declared row allocation')
    write_json(run / 'retry-consumption.json', consumption, run)
    if sum(r.get('estimated_seconds', 0) for r in resources.values() if r['status'] == 'feasible') > 21600:
        raise RepresentationError('combined extraction estimate exceeds six-hour pass budget')
    write_json(run / 'resources.json', resources, run)
    runtimes = {'main': runtime_receipt(), 'specter2': runtime['runtime']}
    protocol = scientific_protocol(plan, {c: models['identity'] for c in 'BCD'}, resources, runtimes, source_identity())
    write_json(run / 'protocol.json', protocol, run)
    return protocol
