"""Restore/probe the separate locked runtime and retain executed receipts."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time

from ..data import ROOT, sha256
from .config import RepresentationError, read_json
from .exchange import request, validate_result
from .io import write_json
from .protocol import seal


def dependencies():
    return {'main_lock_sha256': sha256(ROOT / 'uv.lock'),
            'worker_lock_sha256': sha256(ROOT / 'runtimes/specter2/uv.lock'),
            'worker_source_sha256': sha256(ROOT / 'runtimes/specter2/worker.py')}


def execute(argv, run, name, *, timeout=600, env=None):
    started = time.perf_counter()
    executed = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True,
                              text=True, timeout=timeout)
    receipt = seal({'argv': argv, 'cwd': str(ROOT), 'exit_code': executed.returncode,
                    'stdout': executed.stdout, 'stderr': executed.stderr,
                    'wall_seconds': time.perf_counter() - started})
    write_json(Path(run) / f'execution/{name}.json', receipt, run)
    if executed.returncode:
        raise RepresentationError(f'{name} failed: {executed.stderr}')
    return receipt


def restore_and_probe(run):
    run = Path(run)
    before = {name: sha256(ROOT / name) for name in ('pyproject.toml', 'uv.lock')}
    restored = execute(['uv', 'sync', '--frozen', '--project', 'runtimes/specter2'],
                       run, 'specter2-sync', timeout=600)
    manifest = request('probe', 'B', [], phase='development',
                       population_identity='no-input-runtime-probe',
                       plan_identity='runtime-restoration-only', dependencies=dependencies())
    write_json(run / 'runtime/probe-request.json', manifest, run)
    result_path = run / 'runtime/probe-result.json'
    invocation = execute(['uv', 'run', '--frozen', '--project', 'runtimes/specter2',
                          'python', 'runtimes/specter2/worker.py',
                          '--request', str(run / 'runtime/probe-request.json'),
                          '--result', str(result_path), '--run', str(run)],
                         run, 'specter2-probe', timeout=120)
    result = validate_result(read_json(result_path), manifest)
    after = {name: sha256(ROOT / name) for name in before}
    if before != after or not result.get('cpu_only'):
        raise RepresentationError('root environment drift or non-CPU isolated runtime')
    receipt = seal({'schema_version': 1, 'passed': True, 'root_before': before,
                    'root_after': after, 'dependencies': dependencies(),
                    'restoration_identity': restored['identity'],
                    'invocation_identity': invocation['identity'],
                    'worker_result_identity': result['identity'],
                    'runtime': result['runtime'], 'encodes': 0,
                    'note': 'import compatibility only; model loading/feasibility unmeasured'})
    write_json(run / 'runtime/receipt.json', receipt, run)
    return receipt
