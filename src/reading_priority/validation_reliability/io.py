"""Immutable Change 11 publication, exact cache identities and preservation."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import tempfile
import platform
from importlib.metadata import version

from ..data import ROOT, sha256
from ..splits import fingerprint
from .config import ReliabilityError, read_json


def source_identity(root=ROOT):
    root = Path(root)
    paths = {p for folder in ('src', 'scripts') for p in (root / folder).rglob('*.py')
             if '__pycache__' not in p.parts}
    paths.update(root / p for p in ('pyproject.toml', 'uv.lock', 'experiments/reliability.json'))
    files = {str(p.relative_to(root)): sha256(p) for p in sorted(paths)}
    return {'files': files, 'identity': fingerprint(files),
            'python': platform.python_version(),
            'software': {name: version(name) for name in ('numpy', 'scipy', 'scikit-learn', 'pandas')},
            'numeric_threads': 1}


def inventory(root=ROOT):
    root = Path(root)
    paths = set()
    parents = [root / 'datasets', *(root / f'artifacts/change{i:02d}' for i in range(1, 11)),
               root / 'pyproject.toml', root / 'uv.lock']
    parents += [p for p in (root / 'experiments').glob('*.json') if p.name != 'reliability.json']
    parents += [p for p in (root / 'experiments').glob('change*.md') if p.name != 'change11.md']
    for parent in parents:
        if not parent.exists():
            raise ReliabilityError(f'missing protected evidence root: {parent}')
        paths.update(p for p in parent.rglob('*') if p.is_file()) if parent.is_dir() else paths.add(parent)
    def streamed_digest(path):
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()
    return {'schema_version': 1, 'files': {str(p.relative_to(root)): streamed_digest(p) for p in sorted(paths)
                                         if '__pycache__' not in p.parts and p.suffix != '.pyc'}}


def verify_inventory(before, root=ROOT):
    after = inventory(root)
    changed = sorted(k for k in before['files'].keys() | after['files'].keys()
                     if before['files'].get(k) != after['files'].get(k))
    if changed:
        raise ReliabilityError(f'protected historical evidence changed: {changed}')
    return {'passed': True, 'files': len(after['files']), 'identity': fingerprint(after)}


def snapshot_namespaces(namespaces, root=ROOT):
    """Preserve earlier Change 11 attempts separately from the research seal."""
    root = Path(root)
    allowed = root / 'artifacts/change11'
    files = {}
    for namespace in namespaces:
        namespace = Path(namespace)
        if (namespace.is_symlink() or not namespace.is_dir()
                or not namespace.resolve().is_relative_to(allowed.resolve())):
            raise ReliabilityError('prior-evidence snapshot requires existing Change 11 namespaces')
        for path in sorted(namespace.rglob('*')):
            if path.is_file():
                files[str(path.relative_to(root))] = sha256(path)
    document = {'files': files, 'scope': 'immutable earlier Change 11 attempts'}
    document['identity'] = fingerprint(document)
    return document


def verify_snapshot(document, root=ROOT):
    material = {k: v for k, v in document.items() if k != 'identity'}
    if document.get('identity') != fingerprint(material) or not document.get('files'):
        raise ReliabilityError('prior-evidence snapshot identity drift or empty inventory')
    for name, digest in document['files'].items():
        path = Path(root) / name
        if (not path.resolve().is_relative_to((Path(root) / 'artifacts/change11').resolve())
                or not path.is_file() or sha256(path) != digest):
            raise ReliabilityError(f'preserved Change 11 evidence drift: {name}')
    return {'passed': True, 'files': len(document['files']), 'identity': document['identity']}


def check_destination(path, run, *, root=ROOT, must_be_new=True):
    path, run, root = Path(path).absolute(), Path(run).absolute(), Path(root).absolute()
    allowed = root / 'artifacts/change11'
    if not run.is_relative_to(allowed) or run == allowed:
        raise ReliabilityError('run must be a versioned namespace below artifacts/change11')
    for candidate in (path, *path.parents, run, *run.parents):
        if candidate.is_symlink():
            raise ReliabilityError('symlink output aliases are forbidden')
    if (not path.resolve().is_relative_to(run.resolve()) or path.resolve() == run.resolve()
            or not run.resolve().is_relative_to(allowed.resolve())):
        raise ReliabilityError('output must remain inside its Change 11 namespace')
    if path.suffix.lower() == '.csv' or 'submission' in path.name.lower():
        raise ReliabilityError('Change 11 cannot publish submissions or CSVs')
    if path.exists() and must_be_new:
        raise ReliabilityError(f'existing output/hardlink publication refused: {path}')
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
        raise ReliabilityError(f'concurrent publication refused: {path}') from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def json_bytes(document):
    return (json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def write_json(path, document, run, *, root=ROOT):
    return publish(path, json_bytes(document), run, root=root)


def emit(path, document, run, *, root=ROOT):
    """Unchanged replay is read-only; different content never replaces a file."""
    path = Path(path)
    check_destination(path, run, root=root, must_be_new=False)
    if path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
        raise ReliabilityError('cache source aliases are forbidden')
    if path.exists():
        if path.read_bytes() != json_bytes(document):
            raise ReliabilityError(f'incompatible replay; use a fresh namespace: {path}')
    else:
        write_json(path, document, run, root=root)
    return document


def cache_read(path, material):
    path = Path(path)
    if path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
        raise ReliabilityError('cache source aliases are forbidden')
    if not path.exists():
        return None
    document = read_json(path)
    if (document.get('material') != material or document.get('material_sha256') != fingerprint(material)
            or 'payload' not in document or document.get('payload_sha256') != fingerprint(document['payload'])):
        raise ReliabilityError('incompatible/corrupt cache; use a fresh namespace')
    return document['payload']


def cache_write(path, material, payload, run):
    emit(path, {'material': material, 'material_sha256': fingerprint(material),
                'payload': payload, 'payload_sha256': fingerprint(payload)}, run)
    return payload
