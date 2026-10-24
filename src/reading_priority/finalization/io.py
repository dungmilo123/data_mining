"""Alias-aware publication, source identity and executed command receipts."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import tempfile
import time

from ..data import INPUTS, ROOT, sha256
from ..splits import fingerprint
from .config import FinalizationError, reference_path


PROTECTED_DIRECTORIES = (
    'datasets', 'src', 'scripts', 'tests', 'openspec',
    'artifacts/change01', 'artifacts/change02', 'artifacts/change03',
    'artifacts/change04', 'artifacts/change05', 'artifacts/change06',
)
PROTECTED_FILES = (
    'pyproject.toml', 'uv.lock', 'README.md', 'AGENTS.md',
    'experiments/foundation.json', 'experiments/classical.json',
    'experiments/semantic.json', 'experiments/ensemble.json',
    'experiments/abstracts.json', 'experiments/enriched_pilot.json',
    'experiments/finalization.json',
    'experiments/change01.md', 'experiments/change02.md', 'experiments/change03.md',
    'experiments/change04.md', 'experiments/change05.md', 'experiments/change06.md',
)


def protected_roots(config=None, extra=()):
    roots = [ROOT / name for name in (*PROTECTED_DIRECTORIES, *PROTECTED_FILES)]
    roots.extend(Path(path) for path in INPUTS.values())
    if config is not None:
        roots.extend(reference_path(reference) for reference in config['references'].values())
    roots.extend(Path(path) for path in extra if path is not None)
    return roots


def check_destination(path, config=None, extra=()):
    path = Path(path)
    if path.is_symlink():
        raise FinalizationError(f'refusing symlink output destination: {path}')
    resolved = path.resolve()
    roots = protected_roots(config, extra)
    for source in roots:
        target = Path(source).resolve()
        if resolved == target or resolved.is_relative_to(target):
            raise FinalizationError(f'refusing protected output destination: {path}')
    if path.exists():
        inode = (path.stat().st_dev, path.stat().st_ino)
        for source in roots:
            source = Path(source)
            candidates = (candidate for candidate in source.rglob('*')
                          if candidate.is_file()) if source.is_dir() else (
                (source,) if source.is_file() else ())
            for candidate in candidates:
                try:
                    stat = candidate.stat()
                except OSError:
                    continue
                if inode == (stat.st_dev, stat.st_ino):
                    raise FinalizationError(
                        f'refusing hardlinked output destination: {path}')
    return path


def atomic_write(path, payload, config=None, extra=()):
    """Replace one complete unit atomically, preserving old bytes on failure."""
    path = check_destination(path, config, extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        check_destination(path, config, extra)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def write_json(path, value, config=None, extra=()):
    if Path(path).suffix != '.json':
        raise FinalizationError('finalization JSON outputs require a .json extension')
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
               + '\n').encode('utf-8')
    return atomic_write(path, payload, config, extra)


def write_markdown(path, text, config=None, extra=()):
    if Path(path).suffix != '.md':
        raise FinalizationError('finalization Markdown outputs require a .md extension')
    return atomic_write(path, text.encode('utf-8'), config, extra)


def read_json(path):
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise FinalizationError(f'cannot read JSON {path}: {exc}') from exc


def scientific_payload(document, volatile=()):
    """Drop declared volatile fields before hashing stable scientific content."""
    if isinstance(document, dict):
        return {key: scientific_payload(value, volatile)
                for key, value in sorted(document.items())
                if key not in volatile}
    if isinstance(document, list):
        return [scientific_payload(value, volatile) for value in document]
    return deepcopy(document)


def source_fingerprint():
    files = sorted(
        [*(ROOT / 'src/reading_priority/finalization').glob('*.py'),
         *(ROOT / 'src/reading_priority/historical_ensemble').glob('*.py'),
         *(ROOT / 'src/reading_priority').glob('*.py'),
         ROOT / 'scripts/finalize.py'])
    return fingerprint([
        {'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)}
        for path in files if path.is_file()])


def dirty_state_fingerprint():
    """Identify uncommitted source bytes without requiring a clean Git tree."""
    try:
        result = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT,
                                capture_output=True, text=True, timeout=30)
        status = result.stdout.splitlines() if result.returncode == 0 else []
    except (OSError, subprocess.SubprocessError):
        status = []
    return {'source_fingerprint': source_fingerprint(),
            'git_status': sorted(status),
            'dirty': bool(status)}


def source_identity():
    return {'source_fingerprint': source_fingerprint(),
            'lock_sha256': sha256(ROOT / 'uv.lock')}


def hardware():
    return {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'machine': platform.machine(),
        'processor': platform.processor(),
        'host_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'memory_method': 'Linux getrusage RUSAGE_SELF ru_maxrss (KiB)',
    }


def preservation_inventory(config=None):
    """Hash every accepted input/evidence byte used by the finalizer."""
    paths = set(Path(path).resolve() for path in INPUTS.values())
    for directory in ('artifacts/change01', 'artifacts/change02', 'artifacts/change03',
                      'artifacts/change04', 'artifacts/change05', 'artifacts/change06'):
        paths.update(path.resolve() for path in (ROOT / directory).rglob('*')
                     if path.is_file() and '__pycache__' not in path.parts
                     and path.suffix != '.pyc')
    for name in ('foundation.json', 'classical.json', 'semantic.json', 'ensemble.json',
                 'abstracts.json', 'enriched_pilot.json', 'finalization.json'):
        paths.add((ROOT / 'experiments' / name).resolve())
    if config is not None:
        paths.update(reference_path(reference).resolve()
                     for reference in config['references'].values())
    return {'schema_version': 1, 'files': {
        str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path):
        sha256(path) for path in sorted(paths)}}


def verify_inventory(inventory, config=None):
    current = preservation_inventory(config)
    changed = sorted(set(inventory.get('files', {})) ^ set(current['files']))
    changed += sorted(name for name in set(inventory.get('files', {})) & set(current['files'])
                      if inventory['files'][name] != current['files'][name])
    return {'passed': not changed, 'changed': changed}


def command_receipt(name, argv, cwd, exit_code, stdout='', stderr='',
                    inputs=(), outputs=(), assets=(), seeds=None,
                    started=None, cpu_seconds=None, scope=None):
    def hashes(paths):
        result = {}
        for path in paths:
            path = Path(path)
            result[str(path)] = sha256(path) if path.is_file() else None
        return result
    return {
        'name': name,
        'argv': [str(value) for value in argv],
        'cwd': str(Path(cwd).resolve()),
        'exit_code': int(exit_code),
        'stdout_sha256': __import__('hashlib').sha256(stdout.encode('utf-8')).hexdigest(),
        'stderr_sha256': __import__('hashlib').sha256(stderr.encode('utf-8')).hexdigest(),
        'stdout_bytes': len(stdout.encode('utf-8')),
        'stderr_bytes': len(stderr.encode('utf-8')),
        'input_sha256': hashes(inputs),
        'output_sha256': hashes(outputs),
        'asset_sha256': hashes(assets),
        'seeds': deepcopy(seeds),
        'source': dirty_state_fingerprint(),
        'lock_sha256': sha256(ROOT / 'uv.lock'),
        'hardware': hardware(),
        'wall_seconds': None if started is None else time.perf_counter() - started,
        'cpu_seconds': cpu_seconds,
        'resource_scope': scope or 'process-local measurement; volatile',
    }


def append_evidence(run, receipt, config=None):
    path = Path(run) / 'execution-evidence.json'
    if path.exists():
        document = read_json(path)
    else:
        document = {'schema_version': 1, 'kind': 'Change 07 executed receipts',
                    'commands': [], 'checks': {}}
    document.setdefault('superseded', [])
    retained = []
    for previous in document.get('commands', []):
        if previous.get('name') == receipt.get('name'):
            document['superseded'].append(previous)
        else:
            retained.append(previous)
    retained.append(receipt)
    document['commands'] = retained
    write_json(path, document, config)
    return document


def verify_receipts(run, required, config=None, allowed_source_fingerprints=None):
    path = Path(run) / 'execution-evidence.json'
    if not path.is_file():
        return {'passed': False, 'missing': list(required), 'failed': [],
                'path': str(path)}
    document = read_json(path)
    names = [command.get('name') for command in document.get('commands', [])]
    missing = [name for name in required if name not in names]
    failed = []
    allowed = set(allowed_source_fingerprints or {source_fingerprint()})
    for command in document.get('commands', []):
        if command.get('name') not in required:
            continue
        if command.get('exit_code') != 0:
            failed.append({'name': command.get('name'), 'reason': 'nonzero exit'})
            continue
        if command.get('source', {}).get('source_fingerprint') not in allowed:
            failed.append({'name': command.get('name'), 'reason': 'source fingerprint drift'})
        for output, digest in command.get('output_sha256', {}).items():
            if digest is None:
                continue
            if not Path(output).is_file() or sha256(output) != digest:
                failed.append({'name': command.get('name'),
                               'reason': f'output hash drift: {output}'})
    return {'passed': not missing and not failed, 'missing': missing,
            'failed': failed, 'path': str(path)}


def copy_clean_snapshot(destination, *, include_assets=False):
    """Copy source/inputs without Git, environments, fitted state or Change 07 caches."""
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FinalizationError(f'clean snapshot requires an empty destination: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('src', 'scripts', 'tests', 'experiments', 'datasets'):
        shutil.copytree(ROOT / name, destination / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('pyproject.toml', 'uv.lock', 'README.md', 'AGENTS.md'):
        shutil.copy2(ROOT / name, destination / name)
    if include_assets:
        target = destination / 'artifacts/change03/model-assets'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ROOT / 'artifacts/change03/model-assets', target)
        models_target = destination / 'artifacts/change03/cache-v2/models.json'
        models_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / 'artifacts/change03/cache-v2/models.json', models_target)
    return destination
