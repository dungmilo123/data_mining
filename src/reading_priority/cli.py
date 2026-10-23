"""Local-only diagnostic dispatcher. Generated JSON stays outside datasets."""
from __future__ import annotations
import argparse
import json
import os
import sys
import tempfile
import time
import platform
import shlex
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from .data import ROOT, INPUTS, validate_data, load_papers, sha256
from .splits import generate_manifest, replay_manifest, validate_config


def write_json(path, value, protected=()):
    path = Path(path)
    resolved = path.resolve()
    dataset_dir = (ROOT/'datasets').resolve()
    if resolved.is_relative_to(dataset_dir):
        raise ValueError(f'output must be outside datasets: {path}')
    for source in (*INPUTS.values(), ROOT/'pyproject.toml', ROOT/'uv.lock', *protected):
        source = Path(source)
        if resolved == source.resolve() or (path.exists() and source.exists() and path.samefile(source)):
            raise ValueError(f'protected output destination: {path}')
    if path.suffix != '.json':
        raise ValueError('diagnostic output must have .json extension')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
            f.write('\n')
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def provenance(config_path, manifest_path, argv, config):
    def git(*arguments):
        result = subprocess.run(['git', *arguments], cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f'git provenance unavailable: {result.stderr.strip()}')
        return result.stdout.strip()
    return {'command': shlex.join(['uv', 'run', '--frozen', 'python', 'scripts/foundation.py', *argv]),
            'input_checksums': {k: sha256(v) for k, v in INPUTS.items()},
            'configuration_checksum': sha256(config_path), 'lock_checksum': sha256(ROOT/'uv.lock'),
            'manifest_checksum': sha256(manifest_path),
            'python': platform.python_version(), 'python_implementation': platform.python_implementation(),
            'dependencies': {name: version(name) for name in ('pandas', 'scikit-learn', 'numpy')},
            'platform': platform.platform(), 'machine': platform.machine(),
            'git_revision': git('rev-parse', 'HEAD'), 'git_dirty_state': git('status', '--porcelain'),
            'seeds': config['roles'], 'random_policy_seed_offset': config['random_policy_seed_offset']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('validate-data', help='strict input checks and observed data report')
    p.add_argument('--config', type=Path, default=ROOT/'experiments/foundation.json')
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('generate-splits', help='reserve final and persist grouped development partitions')
    p.add_argument('--config', type=Path, default=ROOT/'experiments/foundation.json')
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('run-baselines', help='evaluate non-ML development policies only')
    p.add_argument('--config', type=Path, default=ROOT/'experiments/foundation.json')
    p.add_argument('--splits', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('verify-evaluator', help='independent fixed-seed synthetic verification')
    p.add_argument('--seed', type=int, default=20261023)
    p.add_argument('--cases', type=int, default=1000)
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        if args.command == 'verify-evaluator':
            # Repository-only adapter; ordinary runtime commands do not import tests.
            import importlib.util
            spec = importlib.util.spec_from_file_location('foundation_reference', ROOT/'tests/reference_metric.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            from .metric import evaluate
            print(json.dumps(module.verify(args.seed, args.cases, scorer=evaluate), sort_keys=True))
            return 0
        config = json.loads(args.config.read_text())
        validate_config(config)
        if args.command == 'run-baselines':
            from .baselines import run_baselines
            data = load_papers(INPUTS['train.csv'], True)
            manifest = json.loads(args.splits.read_text())
            replay_manifest(manifest, data.papers, config,
                            {k: sha256(v) for k, v in INPUTS.items()}, sha256(args.config))
            results = run_baselines(data, manifest, config)
            report = {'results': results, 'provenance': provenance(args.config, args.splits, argv, config),
                      'runtime': {'started_utc': timestamp, 'elapsed_seconds': time.perf_counter()-started}}
        elif args.command == 'generate-splits':
            data = load_papers(INPUTS['train.csv'], True)
            report = generate_manifest(data.papers, config, {k: sha256(v) for k, v in INPUTS.items()}, sha256(args.config))
        else:
            report = validate_data(config)
        write_json(args.out, report, [args.config, *([args.splits] if hasattr(args, 'splits') else [])])
        print(f'{args.command}: wrote {args.out}')
    except (ValueError, OSError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0
