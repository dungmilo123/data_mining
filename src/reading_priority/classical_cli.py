"""Local-only classical dispatcher. Reports stay outside datasets/source paths."""
from __future__ import annotations

import argparse
import gzip
from importlib.metadata import PackageNotFoundError, version
import json
import os
import platform
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from .classical import (ClassicalError, DEVELOPMENT_ROLES, FinalLabelAccessError,
                        check_manifest, implementation_fingerprint, load_config,
                        load_context, prepare_protocol, run_nested,
                        source_implementation_fingerprint, validate_inner_manifest,
                        validate_manifest_partitions)
from .data import INPUTS, ROOT, sha256
from .diagnostics import analyze_errors, decompose, global_oracle_report
from .features import FeatureError
from .models import ModelError
from .reporting import build_comparison, build_recommendation, render_markdown
from .selection import PolicyError

DEFAULT_CONFIG = ROOT / 'experiments/classical.json'
PROTECTED_DIRECTORIES = ('datasets', 'src', 'scripts', 'tests', 'openspec',
                         'artifacts/change01')
PROTECTED_FILES = ('pyproject.toml', 'uv.lock', 'experiments/foundation.json',
                   'README.md', 'AGENTS.md')


def _protected_paths(extra=()):
    paths = [ROOT / name for name in PROTECTED_DIRECTORIES]
    paths += [ROOT / name for name in PROTECTED_FILES]
    paths += [Path(path) for path in INPUTS.values()]
    paths += [Path(path) for path in extra if path is not None]
    return paths


def _check_destination(path, protected=()):
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f'refusing symlink output destination: {path}')
    resolved = path.resolve()
    for source in _protected_paths(protected):
        source = Path(source)
        source_resolved = source.resolve()
        if resolved == source_resolved or resolved.is_relative_to(source_resolved):
            raise ValueError(f'refusing protected output destination: {path}')
        if path.exists() and source.exists():
            try:
                if path.samefile(source):
                    raise ValueError(f'refusing hardlinked output destination: {path}')
            except FileNotFoundError:
                pass
    return path


def _atomic_write(path, text, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        mode = 'wb' if binary else 'w'
        kwargs = {} if binary else {'encoding': 'utf-8'}
        with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False,
                                         **kwargs) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value, protected=()):
    path = _check_destination(path, protected)
    if path.suffix != '.json':
        raise ValueError('diagnostic output must have .json extension')
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'
    _atomic_write(path, text)


def write_markdown(path, text, protected=()):
    path = _check_destination(path, protected)
    if path.suffix != '.md':
        raise ValueError('report output must have .md extension')
    _atomic_write(path, text)


def _git(*arguments):
    try:
        result = subprocess.run(['git', *arguments], cwd=ROOT, capture_output=True,
                                text=True, check=False)
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _dependency_versions():
    output = {}
    for name in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'threadpoolctl'):
        try:
            output[name] = version(name)
        except PackageNotFoundError:
            output[name] = 'not-installed'
    return output


def provenance(config, config_path, argv, *, extra_hashes=None, foundation_checksums=None):
    return {
        'command': shlex.join(['uv', 'run', '--frozen', 'python',
                               'scripts/classical.py', *argv]),
        'configuration_path': str(config_path),
        'configuration_checksum': sha256(config_path),
        'configuration': config,
        'input_checksums': {name: sha256(path) for name, path in INPUTS.items()},
        'lock_checksum': sha256(ROOT / 'uv.lock'),
        'foundation_checksums': foundation_checksums or {
            name: config['foundation'][f'{name}_sha256']
            for name in ('config', 'manifest', 'baselines')},
        'source_implementation_fingerprint': source_implementation_fingerprint(),
        'python': platform.python_version(),
        'python_implementation': platform.python_implementation(),
        'dependencies': _dependency_versions(),
        'platform': platform.platform(),
        'machine': platform.machine(),
        'processor': platform.processor(),
        'git_revision': _git('rev-parse', 'HEAD'),
        'git_dirty_state': _git('status', '--porcelain'),
        'threads': dict(config['threads']),
        'seeds': {'outer_order': list(config['outer_order']),
                  'inner': dict(config['inner']), 'random': dict(config['random'])},
        'extra_artifact_hashes': extra_hashes or {},
    }


def _load_json(path):
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ClassicalError(f'cannot read JSON {path}: {exc}') from exc


def _context(config_path):
    return load_context(config_path)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare-protocol',
                       help='persist the 30 shared inner grouped partitions')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('run', help='run the frozen nested development matrix')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--inner-splits', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cache', type=Path,
                   default=ROOT / 'artifacts/change02/predictions')
    p.add_argument('--no-resume', action='store_true',
                   help='refit while still rejecting incompatible cache contents')
    p = sub.add_parser('summarize',
                       help='write paired comparison tables and recommendation')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--recommendation-out', type=Path, required=True)
    p = sub.add_parser('decompose',
                       help='five-condition selection/ordering decomposition')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--recommendation', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('analyze-errors',
                       help='development error, stratum and disagreement diagnostics')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--recommendation', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('global-oracle',
                       help='exact true-gain global oracle sweep on each development split')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--out', type=Path, required=True)
    return parser


def main(argv=None):
    parser = _parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        config, config_checksum = load_config(args.config)
        if args.command == 'prepare-protocol':
            _check_destination(args.out, [args.config])
            context = _context(args.config)
            document = prepare_protocol(context)
            write_json(args.out, document)
            print(f'{args.command}: wrote {args.out}')
            return 0
        if args.command == 'run':
            _check_destination(args.out, [args.inner_splits, args.config])
            _check_destination(args.cache / '_cache_probe.json.gz',
                               [args.inner_splits, args.config])
            context = load_context(args.config, inner_path=args.inner_splits)
            proof = provenance(config, args.config, argv,
                               extra_hashes={'inner_splits': sha256(args.inner_splits)})
            def progress(message):
                print(message, file=sys.stderr)
            results = run_nested(context, context.inner, cache_directory=args.cache,
                                 resume=not args.no_resume, provenance=proof,
                                 progress=progress)
            results['runtime']['started_utc'] = timestamp
            results['runtime']['elapsed_seconds'] = time.perf_counter() - started
            write_json(args.out, results, [args.inner_splits, args.config])
            print(f'{args.command}: wrote {args.out}')
            return 0
        if args.command == 'summarize':
            _check_destination(args.out, [args.results, args.config])
            _check_destination(args.recommendation_out, [args.results, args.config, args.out])
            results = _load_json(args.results)
            comparison = build_comparison(results, config)
            recommendation = build_recommendation(comparison, results, config)
            comparison['runtime'] = {'generated_utc': timestamp,
                                      'elapsed_seconds': time.perf_counter() - started}
            write_markdown(args.out, render_markdown(comparison, recommendation),
                           [args.results, args.config])
            write_json(args.recommendation_out, recommendation,
                       [args.results, args.config, args.out])
            print(f'{args.command}: wrote {args.out} and {args.recommendation_out}')
            return 0
        if args.command == 'decompose':
            _check_destination(args.out, [args.results, args.recommendation, args.config])
            context = _context(args.config)
            results = _load_json(args.results)
            recommendation = _load_json(args.recommendation)
            document = decompose(results, recommendation, context)
            document['runtime'] = {'generated_utc': timestamp,
                                   'elapsed_seconds': time.perf_counter() - started}
            write_json(args.out, document, [args.results, args.recommendation, args.config])
            print(f'{args.command}: wrote {args.out}')
            return 0
        if args.command == 'analyze-errors':
            _check_destination(args.out, [args.results, args.recommendation, args.config])
            context = _context(args.config)
            results = _load_json(args.results)
            recommendation = _load_json(args.recommendation)
            document = analyze_errors(results, recommendation, context)
            document['runtime'] = {'generated_utc': timestamp,
                                   'elapsed_seconds': time.perf_counter() - started}
            write_json(args.out, document, [args.results, args.recommendation, args.config])
            print(f'{args.command}: wrote {args.out}')
            return 0
        if args.command == 'global-oracle':
            _check_destination(args.out, [args.config])
            context = _context(args.config)
            document = global_oracle_report(context)
            document['runtime'] = {'generated_utc': timestamp,
                                   'elapsed_seconds': time.perf_counter() - started}
            write_json(args.out, document, [args.config])
            print(f'{args.command}: wrote {args.out}')
            return 0
        raise ClassicalError(f'unknown command {args.command!r}')
    except (ClassicalError, FinalLabelAccessError, FeatureError, ModelError,
            PolicyError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
