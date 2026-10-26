"""Change 10-only immutable output and Change 01–09 preservation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from ..data import ROOT, sha256
from ..splits import fingerprint
from .config import RepresentationError, read_json


CONFIGS = ('foundation', 'classical', 'semantic', 'ensemble', 'abstracts',
           'enriched_pilot', 'finalization', 'selection', 'inclusion', 'inclusion-authorized')


def evidence_roots(root=ROOT):
    root = Path(root)
    return [root / 'datasets', *(root / f'artifacts/change{i:02d}' for i in range(1, 10)),
            *(root / f'experiments/{name}.json' for name in CONFIGS),
            root / 'artifacts/change07/final-consumption.json',
            root / 'pyproject.toml', root / 'uv.lock']


def check_destination(path, run, *, root=ROOT):
    path, run, root = Path(path).absolute(), Path(run).absolute(), Path(root).absolute()
    allowed = root / 'artifacts/change10'
    if not run.is_relative_to(allowed) or run == allowed:
        raise RepresentationError('run must be a versioned namespace below artifacts/change10')
    for candidate in (path, *path.parents, run, *run.parents):
        if candidate.is_symlink():
            raise RepresentationError(f'refusing symlink output component: {candidate}')
    if (not path.resolve().is_relative_to(run.resolve()) or path.resolve() == run.resolve()
            or not run.resolve().is_relative_to(allowed.resolve())):
        raise RepresentationError('output must be inside its Change 10 run namespace')
    for source in [*evidence_roots(root), *(root / p for p in ('src', 'scripts', 'tests',
                                                              'openspec', 'runtimes', 'experiments'))]:
        if path.resolve().is_relative_to(source.resolve()):
            raise RepresentationError(f'protected output destination: {path}')
    if path.exists():
        raise RepresentationError(f'refusing existing output (including hardlinks): {path}')
    return path


def publish(path, payload, run, *, root=ROOT):
    path = check_destination(path, run, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        check_destination(path, run, root=root)
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except FileExistsError as exc:
        raise RepresentationError(f'concurrent output publication refused: {path}') from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def write_json(path, document, run, *, root=ROOT):
    return publish(path, (json.dumps(document, sort_keys=True, indent=2, allow_nan=False)
                          + '\n').encode('utf-8'), run, root=root)


def inventory(root=ROOT):
    root = Path(root)
    files = set()
    for source in evidence_roots(root):
        if not source.exists():
            raise RepresentationError(f'missing protected evidence root: {source}')
        files.update(p for p in source.rglob('*') if p.is_file()) if source.is_dir() else files.add(source)
    return {'schema_version': 1, 'files': {
        str(path.relative_to(root)): sha256(path) for path in sorted(files)
        if '__pycache__' not in path.parts and path.suffix != '.pyc'}}


def verify_inventory(before, root=ROOT):
    after = inventory(root)
    changed = sorted(k for k in before['files'].keys() | after['files'].keys()
                     if before['files'].get(k) != after['files'].get(k))
    if changed:
        raise RepresentationError(f'protected evidence changed: {changed}')
    return after


def cached_json(path, material):
    path = Path(path)
    if path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
        raise RepresentationError('cache aliases are forbidden')
    if not path.exists():
        return None
    document = read_json(path)
    if (document.get('material') != material
            or document.get('material_sha256') != fingerprint(material)
            or 'payload' not in document
            or document.get('payload_sha256') != fingerprint(document['payload'])):
        raise RepresentationError('incompatible/corrupt/partial cache; use a fresh namespace')
    return document['payload']


def source_identity(root=ROOT):
    """Conservatively include imported implementation, not just new modules."""
    root = Path(root)
    paths = {p for parent in ('src', 'scripts', 'runtimes')
             for p in (root / parent).rglob('*.py')
             if not any(part in ('.venv', '__pycache__') for part in p.parts)}
    paths.update(root / name for name in ('pyproject.toml', 'uv.lock',
                                         'experiments/representations.json'))
    paths.update(p for name in ('runtimes/specter2/pyproject.toml', 'runtimes/specter2/uv.lock')
                 if (p := root / name).exists())
    files = {str(p.relative_to(root)): sha256(p) for p in sorted(paths)}
    return {'files': files, 'identity': fingerprint(files)}
