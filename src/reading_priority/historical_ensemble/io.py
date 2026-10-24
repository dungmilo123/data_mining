"""Alias-aware output protection and immutable preservation inventories.

Accepted Change 01-03 trees, original data, historical source, configurations,
reports and supplied reference paths are never legal output destinations.
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import tempfile

from ..data import INPUTS, ROOT, sha256
from .config import EnsembleError, reference_path
from .source import (SOURCE_DIRTY_STATE, SOURCE_FILES, SOURCE_GITIGNORE_SHA256,
                     SOURCE_ROOT_TEXT)


def protected_roots(config=None, extra=()):
    roots = [
        ROOT / 'datasets', ROOT / 'src', ROOT / 'scripts', ROOT / 'tests',
        ROOT / 'openspec', ROOT / 'artifacts/change01', ROOT / 'artifacts/change02',
        ROOT / 'artifacts/change03',
        ROOT / 'pyproject.toml', ROOT / 'uv.lock', ROOT / 'README.md',
        ROOT / 'AGENTS.md',
    ]
    roots.extend(ROOT / 'experiments' / name for name in (
        'foundation.json', 'classical.json', 'semantic.json', 'ensemble.json',
        'change01.md', 'change02.md', 'change03.md', 'change04.md'))
    roots.extend(Path(path) for path in INPUTS.values())
    historical = Path(SOURCE_ROOT_TEXT)
    roots.append(historical)
    roots.extend(historical / entry['path'] for entry in SOURCE_FILES)
    roots.append(historical / '.gitignore')
    if config is not None:
        roots.extend(reference_path(reference) for reference in config['references'].values())
    roots.extend(Path(path) for path in extra if path is not None)
    return roots


def check_destination(path, config=None, extra=()):
    path = Path(path)
    if path.is_symlink():
        raise EnsembleError(f'refusing symlink output destination: {path}')
    resolved = path.resolve()
    roots = protected_roots(config, extra)
    for source in roots:
        target = Path(source).resolve()
        if resolved == target or resolved.is_relative_to(target):
            raise EnsembleError(f'refusing protected output destination: {path}')
    if path.exists():
        inode = (path.stat().st_dev, path.stat().st_ino)
        for source in roots:
            source = Path(source)
            candidates = source.rglob('*') if source.is_dir() and not _historical_root(source) else (
                (source,) if source.is_file() else ())
            for candidate in candidates:
                if candidate.is_file():
                    stat = candidate.stat()
                    if inode == (stat.st_dev, stat.st_ino):
                        raise EnsembleError(
                            f'refusing hardlinked output destination: {path}')
    return path


def _historical_root(path):
    try:
        return Path(path).resolve() == Path(SOURCE_ROOT_TEXT).resolve()
    except OSError:
        return False


def atomic_write(path, payload, config=None, extra=()):
    """Replace one validated unit atomically, preserving old bytes on failure."""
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
        raise EnsembleError('Change 04 JSON outputs require a .json extension')
    import json
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')
    return atomic_write(path, payload, config, extra)


def write_markdown(path, text, config=None, extra=()):
    if Path(path).suffix != '.md':
        raise EnsembleError('Change 04 Markdown outputs require a .md extension')
    return atomic_write(path, text.encode('utf-8'), config, extra)


def check_source_hashes():
    """Verify every inspected historical byte if the read-only checkout exists."""
    root = Path(SOURCE_ROOT_TEXT)
    if not root.is_dir():
        return {'available': False, 'root': SOURCE_ROOT_TEXT, 'checks': None,
                'reason': 'historical read-only checkout absent; portable manifest retained'}
    checks = {}
    for entry in SOURCE_FILES:
        path = root / entry['path']
        if not path.is_file():
            raise EnsembleError(f'missing inspected historical file: {entry["path"]}')
        actual = sha256(path)
        if actual != entry['sha256']:
            raise EnsembleError(
                f'historical source checksum drift: {entry["path"]}: {actual}')
        checks[entry['path']] = {'sha256': actual, 'role': entry['role']}
    gitignore = root / '.gitignore'
    if not gitignore.is_file() or sha256(gitignore) != SOURCE_GITIGNORE_SHA256:
        raise EnsembleError('pre-existing historical .gitignore change was not preserved')
    checks['.gitignore'] = {'sha256': SOURCE_GITIGNORE_SHA256,
                            'role': 'pre-existing dirty state, preserved'}
    return {'available': True, 'root': SOURCE_ROOT_TEXT,
            'head': '879274a33234b3799cf702dbc0d032ed17e0c1ec',
            'dirty_state': list(SOURCE_DIRTY_STATE), 'checks': checks}


def _files_under(directory):
    directory = Path(directory)
    if not directory.exists():
        return []
    return [path for path in directory.rglob('*') if path.is_file()
            and '__pycache__' not in path.parts and path.suffix not in ('.pyc',)]


def preservation_inventory(config=None):
    """Hash accepted evidence, original data, source, configs and reports.

    New Change 04 artifacts are deliberately absent: they are outputs, not
    preserved inputs.  Historical files are included only when the read-only
    checkout is present.
    """
    paths = set(Path(path).resolve() for path in INPUTS.values())
    for directory in ('artifacts/change01', 'artifacts/change02', 'artifacts/change03',
                      'src', 'scripts', 'tests'):
        files = _files_under(ROOT / directory)
        if directory == 'scripts':
            files = [path for path in files
                     if path.name != 'ensemble_acceptance.py']
        paths.update(path.resolve() for path in files)
    for name in ('foundation.json', 'classical.json', 'semantic.json', 'ensemble.json',
                 'change01.md', 'change02.md', 'change03.md'):
        path = ROOT / 'experiments' / name
        if path.is_file():
            paths.add(path.resolve())
    for name in ('pyproject.toml', 'uv.lock'):
        path = ROOT / name
        if path.is_file():
            paths.add(path.resolve())
    if config is not None:
        paths.update(reference_path(reference).resolve()
                     for reference in config['references'].values())
    root = Path(SOURCE_ROOT_TEXT)
    historical = {}
    if root.is_dir():
        for entry in SOURCE_FILES:
            paths.add((root / entry['path']).resolve())
            historical[entry['path']] = entry['sha256']
        paths.add((root / '.gitignore').resolve())
        historical['.gitignore'] = SOURCE_GITIGNORE_SHA256
    return {
        'schema_version': 1,
        'files': {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path):
                  sha256(path) for path in sorted(paths)},
        'historical_source': {
            'available': root.is_dir(), 'head': '879274a33234b3799cf702dbc0d032ed17e0c1ec',
            'dirty_state': list(SOURCE_DIRTY_STATE), 'files': historical},
    }


def verify_inventory(inventory, config=None):
    current = preservation_inventory(config)
    return {'passed': inventory == current,
            'changed': sorted(set(inventory['files']) ^ set(current['files']))
            + sorted(name for name in set(inventory['files']) & set(current['files'])
                     if inventory['files'][name] != current['files'][name]),
            'historical_source_unchanged': inventory['historical_source']
            == current['historical_source']}
