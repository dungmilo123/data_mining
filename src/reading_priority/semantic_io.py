"""Alias-aware output boundary and atomic publication for Change 03 only."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from .data import ROOT
from .semantic import SemanticError

PROTECTED_DIRECTORIES = ('datasets', 'src', 'scripts', 'tests', 'openspec',
                         'artifacts/change01', 'artifacts/change02')
PROTECTED_FILES = ('pyproject.toml', 'uv.lock', 'README.md', 'AGENTS.md',
                   'experiments/foundation.json', 'experiments/classical.json',
                   'experiments/semantic.json', 'experiments/change01.md',
                   'experiments/change02.md', 'experiments/change03.md')


def check_destination(path, protected=()):
    path = Path(path)
    if path.is_symlink():
        raise SemanticError(f'refusing symlink output destination: {path}')
    resolved = path.resolve()
    roots = [ROOT / item for item in (*PROTECTED_DIRECTORIES, *PROTECTED_FILES)]
    roots += [Path(p) for p in protected if p is not None]
    for source in roots:
        target = source.resolve()
        if resolved == target or resolved.is_relative_to(target):
            raise SemanticError(f'refusing protected output destination: {path}')
    if path.exists():
        inode = (path.stat().st_dev, path.stat().st_ino)
        for source in roots:
            files = source.rglob('*') if source.is_dir() else (source,)
            for candidate in files:
                if candidate.is_file():
                    stat = candidate.stat()
                    if inode == (stat.st_dev, stat.st_ino):
                        raise SemanticError(f'refusing hardlinked output destination: {path}')
    return path


def atomic_write(path, payload, protected=()):
    """Replace one validated unit, preserving old bytes on failed publication."""
    path = check_destination(path, protected)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        check_destination(path, protected)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value, protected=()):
    if Path(path).suffix != '.json':
        raise SemanticError('semantic JSON outputs require a .json extension')
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')
    atomic_write(path, payload, protected)


def write_markdown(path, text, protected=()):
    if Path(path).suffix != '.md':
        raise SemanticError('semantic Markdown outputs require a .md extension')
    atomic_write(path, text.encode('utf-8'), protected)
