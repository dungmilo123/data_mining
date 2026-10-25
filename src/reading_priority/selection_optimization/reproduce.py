"""Fresh source/environment/extraction/fit and independently repeated policy decisions."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import time

from ..data import ROOT, sha256
from ..finalization.io import copy_clean_snapshot
from .config import SelectionError
from .io import publish, read_json, source_identity, verify_inventory, write_json
from .submission import validate_submissions


def reproduce(config, checksum, run, *, workdir):
    run, workdir = Path(run), Path(workdir)
    validate_submissions(config, checksum, run)
    if workdir.exists() and any(workdir.iterdir()):
        raise SelectionError('reproduction workdir must be new and empty')
    copy_clean_snapshot(workdir)
    # Only immutable historical references; no Change 08 caches, choices or seal.
    for i in range(1, 8):
        source = ROOT / f'artifacts/change{i:02d}'
        shutil.copytree(source, workdir / f'artifacts/change{i:02d}',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    environment = {k: v for k, v in os.environ.items() if k != 'VIRTUAL_ENV'}
    environment.update({'UV_OFFLINE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                        'READING_PRIORITY_MODEL_DIR': str(workdir / 'artifacts/change03/model-assets'),
                        'PYTHONPATH': str(workdir / 'src')})
    commands = [['uv', 'sync', '--frozen'],
                ['uv', 'run', '--frozen', 'python', '-m',
                 'reading_priority.selection_optimization.reproduction_worker',
                 '--config', 'experiments/selection.json', '--run', 'artifacts/change08/clean']]
    receipts = []
    for number, command in enumerate(commands):
        started = time.perf_counter()
        result = subprocess.run(command, cwd=workdir, env=environment, capture_output=True,
                                timeout=1800)
        log = result.stdout + result.stderr
        path = run / f'clean/logs/{number:02d}.log'
        publish(path, log, run)
        receipts.append({'argv': command, 'cwd': str(workdir), 'exit_code': result.returncode,
                         'log_path': str(path.relative_to(run)), 'log_sha256': sha256(path),
                         'wall_seconds': time.perf_counter() - started})
        if result.returncode:
            write_json(run / 'clean-reproduction-failure.json', {'passed': False, 'commands': receipts}, run)
            raise SelectionError(f'clean reproduction command failed; see {path}')
    clean = workdir / 'artifacts/change08/clean'
    old_manifest = read_json(run / 'submission-manifest.json')
    new_manifest = read_json(clean / 'submission-manifest.json')
    old_predictions = read_json(run / 'generation/predictions.json')
    new_predictions = read_json(clean / 'generation/predictions.json')
    checks = {'fresh_extraction': new_predictions['extraction']['encoded_records'] == 3090,
              'fresh_two_heads': new_predictions['resources']['gain_fits'] == 1
                                 and new_predictions['resources']['inclusion_fits'] == 1,
              'utilities': old_predictions['utilities'] == new_predictions['utilities'],
              'vector_content': old_predictions['vector_payload_identity'] == new_predictions['vector_payload_identity'],
              'inner_choices': read_json(run / 'inner-choices.json')['choices'] == read_json(clean / 'inner-choices.json')['choices'],
              'deployment': read_json(run / 'inner-choices.json')['deployment'] == read_json(clean / 'inner-choices.json')['deployment'],
              'paired_results': read_json(run / 'comparison.json')['streams'] == read_json(clean / 'comparison.json')['streams'],
              'qualification': read_json(run / 'recommendation.json')['qualifications'] == read_json(clean / 'recommendation.json')['qualifications'],
              'candidate_versions': [e['version'] for e in old_manifest['entries']] == [e['version'] for e in new_manifest['entries']],
              'integration_proofs': read_json(clean / 'integration-proofs.json')['passed']}
    for entry in old_manifest['entries']:
        checks[f'csv:{entry["version"]}'] = (run / entry['csv_path']).read_bytes() == (clean / entry['csv_path']).read_bytes()
        checks[f'validation:{entry["version"]}'] = read_json(run / entry['validation_path']) == read_json(clean / entry['validation_path'])
    verify_inventory(read_json(run / 'preservation.json'))
    document = {'passed': all(checks.values()), 'checks': checks, 'commands': receipts,
                'workdir': str(workdir), 'source': source_identity(), 'new_final_evaluations': 0,
                'fresh_environment': True, 'no_copied_change08_caches_or_decisions': True,
                'integration_proofs': read_json(clean / 'integration-proofs.json'),
                'scientific_equality': 'exact; volatile timings and relocated root seals excluded'}
    write_json(run / 'clean-reproduction.json', document, run)
    if not document['passed']:
        raise SelectionError(f'clean scientific/CSV equality failed: {checks}')
    return document
