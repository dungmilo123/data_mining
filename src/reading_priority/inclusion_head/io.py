"""Run-local immutable publication and preservation of Change 01-08 evidence."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from ..data import ROOT, sha256
from ..finalization.io import source_fingerprint as legacy_source_fingerprint
from ..splits import fingerprint
from .config import InclusionError


ORIGINAL_CONFIGS = ('foundation', 'classical', 'semantic', 'ensemble',
                    'abstracts', 'enriched_pilot', 'finalization', 'selection')
HISTORICAL_ROOTS = tuple(f'artifacts/change{i:02d}' for i in range(1, 9))


def protected_roots(root=ROOT):
    root = Path(root)
    return [root / 'datasets',
            *(root / name for name in HISTORICAL_ROOTS),
            *(root / f'experiments/{name}.json' for name in ORIGINAL_CONFIGS),
            root / 'artifacts/change07/final-consumption.json',
            root / 'experiments/inclusion.json',
            root / 'src', root / 'scripts', root / 'tests', root / 'openspec',
            root / 'pyproject.toml', root / 'uv.lock']


def check_destination(path, run, *, root=ROOT):
    path, run, root = Path(path), Path(run), Path(root)
    allowed = root / 'artifacts/change09'
    if not run.resolve().is_relative_to(allowed.resolve()) or run.resolve() == allowed.resolve():
        raise InclusionError('run must be a versioned namespace below artifacts/change09')
    for candidate in (path, *path.parents, run, *run.parents):
        if candidate.is_symlink():
            raise InclusionError(f'refusing symlink output component: {candidate}')
    if not path.resolve().is_relative_to(run.resolve()) or path.resolve() == run.resolve():
        raise InclusionError('output must be inside its run namespace')
    for source in protected_roots(root):
        if path.resolve() == source.resolve() or path.resolve().is_relative_to(source.resolve()):
            raise InclusionError(f'refusing protected destination: {path}')
    if path.exists():
        raise InclusionError(f'refusing existing output (including hardlinks): {path}')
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
    except FileExistsError as exc:
        raise InclusionError(f'concurrent publication refused: {path}') from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def write_json(path, value, run, *, root=ROOT):
    return publish(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
                          + '\n').encode('utf-8'), run, root=root)


def read_json(path):
    from .config import _unique_fields
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'),
                          object_pairs_hook=_unique_fields)
    except (OSError, json.JSONDecodeError) as exc:
        raise InclusionError(f'cannot read {path}: {exc}') from exc


def inventory(root=ROOT):
    root = Path(root)
    paths = set()
    for source in [root / 'datasets',
                   *(root / name for name in HISTORICAL_ROOTS),
                   *(root / f'experiments/{name}.json' for name in ORIGINAL_CONFIGS),
                   root / 'experiments/inclusion.json',
                   root / 'artifacts/change07/final-consumption.json']:
        if not source.exists():
            raise InclusionError(f'missing protected evidence root: {source}')
        paths.update(p for p in source.rglob('*') if p.is_file()) if source.is_dir() else paths.add(source)
    return {'schema_version': 1, 'files': {
        str(path.relative_to(root)): sha256(path) for path in sorted(paths)
        if '__pycache__' not in path.parts and path.suffix != '.pyc'}}


def verify_inventory(before, root=ROOT):
    after = inventory(root)
    names = set(before['files']) | set(after['files'])
    changed = sorted(name for name in names if before['files'].get(name) != after['files'].get(name))
    if changed:
        raise InclusionError(f'protected evidence changed: {changed}')
    return after


def source_identity():
    files = [*Path(__file__).parent.glob('*.py'), ROOT / 'scripts/inclusion.py']
    return {'source_fingerprint': fingerprint([
        {'path': str(p.relative_to(ROOT)), 'sha256': sha256(p)} for p in sorted(files)]),
        'legacy_source_fingerprint': legacy_source_fingerprint(),
        'lock_sha256': sha256(ROOT / 'uv.lock')}
