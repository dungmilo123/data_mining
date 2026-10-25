"""Fresh locked-environment reproduction and exact scientific comparison."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import time

from ..data import ROOT, sha256
from ..finalization.io import copy_clean_snapshot
from .config import InclusionError
from .io import publish, read_json, source_identity, verify_inventory, write_json
from .submission import validate_submissions


def _unit_payload_identities(run):
    index = read_json(Path(run) / 'inclusion/index.json')
    return {(unit['partition_id'], unit['candidate_id']): unit.get(
                'scientific_identity', unit['payload_identity'])
            for unit in index['units']}


def reproduce(config, checksum, run, *, workdir, config_path):
    run, workdir = Path(run), Path(workdir)
    validation = validate_submissions(config, checksum, run)
    if workdir.exists() and any(workdir.iterdir()):
        raise InclusionError('reproduction workdir must be new and empty')
    copy_clean_snapshot(workdir)
    for number in range(1, 9):
        source = ROOT / f'artifacts/change{number:02d}'
        shutil.copytree(source, workdir / f'artifacts/change{number:02d}',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    environment = {key: value for key, value in os.environ.items()
                   if key != 'VIRTUAL_ENV'}
    environment.update({'UV_OFFLINE': '1', 'HF_HUB_OFFLINE': '1',
                        'TRANSFORMERS_OFFLINE': '1',
                        'PYTHONPATH': str(workdir / 'src')})
    config_relative = Path(config_path)
    if config_relative.is_absolute():
        try:
            config_relative = config_relative.relative_to(ROOT)
        except ValueError:
            config_relative = Path('experiments') / config_relative.name
    if not str(config_relative).startswith('experiments/'):
        raise InclusionError('reproduction configuration must be below experiments/')
    commands = [
        ['uv', 'sync', '--frozen'],
        ['uv', 'run', '--frozen', 'python', '-m',
         'reading_priority.inclusion_head.reproduction_worker',
         '--config', str(config_relative),
         '--run', 'artifacts/change09/clean'],
    ]
    receipts = []
    for number, command in enumerate(commands):
        started = time.perf_counter()
        result = subprocess.run(command, cwd=workdir, env=environment,
                                capture_output=True, timeout=7200)
        log = result.stdout + result.stderr
        path = run / f'clean/logs/{number:02d}.log'
        publish(path, log, run)
        receipts.append({'argv': command, 'cwd': str(workdir),
                         'exit_code': result.returncode,
                         'log_path': str(path.relative_to(run)),
                         'log_sha256': sha256(path),
                         'wall_seconds': time.perf_counter() - started})
        if result.returncode:
            write_json(run / 'clean-reproduction-failure.json',
                       {'passed': False, 'commands': receipts}, run)
            raise InclusionError(f'clean reproduction command failed; see {path}')
    clean = workdir / 'artifacts/change09/clean'
    old_choices = read_json(run / 'inner-choices.json')
    new_choices = read_json(clean / 'inner-choices.json')
    old_comparison = read_json(run / 'comparison.json')
    new_comparison = read_json(clean / 'comparison.json')
    old_recommendation = read_json(run / 'recommendation.json')
    new_recommendation = read_json(clean / 'recommendation.json')
    checks = {
        'inner_choices': old_choices['choices'] == new_choices['choices'],
        'deployment': old_choices['deployment'] == new_choices['deployment'],
        'calibrated_probabilities': _unit_payload_identities(run)
                                    == _unit_payload_identities(clean),
        'paired_results': old_comparison['streams'] == new_comparison['streams'],
        'recommendation': old_recommendation['qualifications']
                          == new_recommendation['qualifications']
                          and old_recommendation['candidates']
                          == new_recommendation['candidates']
                          and old_recommendation['recommended_config']
                          == new_recommendation['recommended_config'],
        'incumbent_csv': (ROOT / 'artifacts/change07/main-v3/submission/submission.csv')
                         .read_bytes()
                         == (clean / 'incumbent/saved/submission.csv').read_bytes(),
        'integration_proofs': read_json(clean / 'integration-proofs.json')['passed'],
        'authorization_outcome': validation['mode'] in ('refusal', 'published'),
    }
    refusal = run / 'submission-refusal.json'
    if refusal.exists():
        checks['refusal'] = read_json(refusal) == read_json(clean / 'submission-refusal.json')
    manifest = run / 'submission-manifest.json'
    if manifest.exists():
        old_manifest = read_json(manifest)
        new_manifest = read_json(clean / 'submission-manifest.json')
        checks['candidate_versions'] = ([entry['version'] for entry in old_manifest['entries']]
                                        == [entry['version'] for entry in new_manifest['entries']])
        for entry in old_manifest['entries']:
            checks[f'csv:{entry["version"]}'] = (
                (run / entry['csv_path']).read_bytes()
                == (clean / entry['csv_path']).read_bytes())
    verify_inventory(read_json(run / 'preservation.json'))
    document = {
        'passed': all(checks.values()),
        'checks': checks, 'commands': receipts, 'workdir': str(workdir),
        'source': source_identity(), 'new_final_evaluations': 0,
        'fresh_environment': True,
        'no_copied_change09_caches_or_decisions': True,
        'integration_proofs': read_json(clean / 'integration-proofs.json'),
        'scientific_equality': 'exact',
        'authorization_outcome': validation['mode'],
    }
    write_json(run / 'clean-reproduction.json', document, run)
    if not document['passed']:
        raise InclusionError(f'clean scientific/CSV equality failed: {checks}')
    return document
