"""Alias-aware output protection, atomic publication and preservation pins.

Accepted datasets, Change 01-04 evidence, original source/configuration files
and supplied references are never legal output destinations.  Every published
unit is replaced atomically so a failed publication leaves prior bytes intact.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from ..data import ROOT, sha256
from .config import EnrichmentError, reference_path

_INODE_CACHE = {}


def _excluded(relative, config):
    relative = relative.replace(os.sep, '/')
    suffix = Path(relative).suffix
    parts = set(Path(relative).parts)
    policy = config['preservation'] if config is not None else {
        'excluded_suffixes': ['.pyc'], 'excluded_parts': ['__pycache__'],
        'excluded_scripts': [], 'excluded_prefixes': []}
    if suffix in policy['excluded_suffixes']:
        return True
    if parts & set(policy['excluded_parts']):
        return True
    if relative in policy['excluded_scripts']:
        return True
    return any(relative == prefix or relative.startswith(prefix + '/')
               for prefix in policy['excluded_prefixes'])


def preservation_paths(config):
    paths = set()
    for directory in config['preservation']['directories']:
        root = ROOT / directory
        if not root.is_dir():
            continue
        for path in root.rglob('*'):
            if path.is_file():
                relative = (str(path.relative_to(ROOT))
                            if path.is_relative_to(ROOT) else str(path))
                if not _excluded(relative, config):
                    paths.add(path.resolve())
    for name in config['preservation']['files']:
        path = ROOT / name
        if path.is_file():
            paths.add(path.resolve())
    config_path = ROOT / 'experiments/abstracts.json'
    if config_path.is_file():
        paths.add(config_path.resolve())
    for reference in config['references'].values():
        paths.add(reference_path(reference).resolve())
    return sorted(paths)


def _files_under(directory):
    directory = Path(directory)
    if not directory.exists():
        return []
    return [path for path in directory.rglob('*') if path.is_file()]


def protected_roots(config, extra=()):
    roots = [
        ROOT / 'datasets',
        ROOT / 'src',
        ROOT / 'scripts',
        ROOT / 'tests',
        ROOT / 'openspec',
        ROOT / 'artifacts/change01',
        ROOT / 'artifacts/change02',
        ROOT / 'artifacts/change03',
        ROOT / 'artifacts/change04',
        ROOT / 'pyproject.toml',
        ROOT / 'uv.lock',
        ROOT / 'README.md',
        ROOT / 'AGENTS.md',
        ROOT / 'experiments/abstracts.json',
        ROOT / 'experiments/foundation.json',
        ROOT / 'experiments/classical.json',
        ROOT / 'experiments/semantic.json',
        ROOT / 'experiments/ensemble.json',
        ROOT / 'experiments/change01.md',
        ROOT / 'experiments/change02.md',
        ROOT / 'experiments/change03.md',
        ROOT / 'experiments/change04.md',
    ]
    if config is not None:
        roots.extend(reference_path(reference)
                     for reference in config['references'].values())
    roots.extend(Path(path) for path in extra if path is not None)
    return roots


def _protected_inodes(roots):
    key = tuple(sorted(str(Path(root).resolve()) for root in roots))
    if key in _INODE_CACHE:
        return _INODE_CACHE[key]
    inodes = set()
    for root in roots:
        root = Path(root)
        files = _files_under(root) if root.is_dir() else ((root,) if root.is_file() else ())
        for path in files:
            try:
                stat = path.stat()
            except OSError:
                continue
            inodes.add((stat.st_dev, stat.st_ino))
    _INODE_CACHE[key] = inodes
    return inodes


def check_destination(path, config=None, extra=()):
    path = Path(path)
    if path.is_symlink():
        raise EnrichmentError(f'refusing symlink output destination: {path}')
    resolved = path.resolve()
    roots = protected_roots(config, extra)
    for source in roots:
        target = Path(source).resolve()
        if resolved == target or resolved.is_relative_to(target):
            raise EnrichmentError(f'refusing protected output destination: {path}')
    if path.exists():
        try:
            stat = path.stat()
        except OSError as exc:
            raise EnrichmentError(f'cannot inspect output destination {path}: {exc}') from exc
        if (stat.st_dev, stat.st_ino) in _protected_inodes(roots):
            raise EnrichmentError(f'refusing hardlinked output destination: {path}')
    return path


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
        raise EnrichmentError('abstract-enrichment JSON outputs require .json')
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
               + '\n').encode('utf-8')
    return atomic_write(path, payload, config, extra)


def write_markdown(path, text, config=None, extra=()):
    if Path(path).suffix != '.md':
        raise EnrichmentError('abstract-enrichment Markdown outputs require .md')
    return atomic_write(path, text.encode('utf-8'), config, extra)


def write_jsonl(path, rows, config=None, extra=()):
    if Path(path).suffix != '.jsonl':
        raise EnrichmentError('abstract-enrichment JSONL outputs require .jsonl')
    payload = b''.join(
        (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)
         + '\n').encode('utf-8') for row in rows)
    return atomic_write(path, payload, config, extra)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise EnrichmentError(f'cannot read JSON {path}: {exc}') from exc


def preservation_inventory(config):
    """Hash preserved inputs; outputs and this change's new scripts are absent."""
    paths = preservation_paths(config)
    files = {}
    for path in paths:
        relative = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        files[relative] = sha256(path)
    return {
        'schema_version': 1,
        'kind': 'abstract-enrichment preservation inventory',
        'files': dict(sorted(files.items())),
    }


def verify_inventory(inventory, config):
    current = preservation_inventory(config)
    changed = sorted(set(inventory['files']) ^ set(current['files']))
    changed += sorted(name for name in set(inventory['files']) & set(current['files'])
                      if inventory['files'][name] != current['files'][name])
    return {'passed': inventory == current, 'changed': changed,
            'preserved_files': len(current['files'])}
