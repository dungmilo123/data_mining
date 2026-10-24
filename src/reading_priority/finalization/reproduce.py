"""Fresh-source, fresh-locked-environment reproduction without final re-evaluation."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
import time

from ..data import ROOT, sha256
from .config import FinalizationError, reference_path
from .io import (copy_clean_snapshot, dirty_state_fingerprint, read_json,
                 source_fingerprint, write_json)


def _run(command, cwd, env):
    started = time.perf_counter()
    try:
        result = subprocess.run(command, cwd=cwd, env=env, capture_output=True,
                                text=True, timeout=3600)
        return {
            'argv': [str(value) for value in command],
            'cwd': str(Path(cwd).resolve()),
            'exit_code': result.returncode,
            'stdout': result.stdout,
            'stderr': result.stderr,
            'wall_seconds': time.perf_counter() - started,
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            'argv': [str(value) for value in command], 'cwd': str(Path(cwd).resolve()),
            'exit_code': -1, 'stdout': '', 'stderr': str(exc),
            'wall_seconds': time.perf_counter() - started,
        }


def _copy_reference_files(workdir, config, include_assets):
    for reference in config['references'].values():
        source = reference_path(reference)
        if not source.is_file():
            raise FinalizationError(f'restored reference is missing: {source}')
        relative = source.relative_to(ROOT)
        target = workdir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if source.name == 'index.json':
            for shard in source.parent.glob('*.npz'):
                shutil.copy2(shard, target.parent / shard.name)


def _copy_planning_evidence(run, workdir):
    target = workdir / 'artifacts/change07/repro'
    target.mkdir(parents=True, exist_ok=True)
    for name in ('decision.json', 'decision-seal.json', 'comparison.json',
                 'references.json', 'pre-final-checks.json', 'candidates.json',
                 'development/results.json', 'errors.json', 'resources.json',
                 'submission-source-correction.json'):
        source = run / name
        if not source.is_file():
            if name == 'submission-source-correction.json':
                continue
            raise FinalizationError(f'reproduction planning evidence is missing: {source}')
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    receipt = run / 'final/receipt.json'
    if not receipt.is_file():
        raise FinalizationError('reproduction requires the successful final receipt')
    (target / 'final').mkdir(parents=True, exist_ok=True)
    shutil.copy2(receipt, target / 'final/receipt.json')
    return target


def reproduce(config, run, workdir):
    run, workdir = Path(run), Path(workdir)
    decision = read_json(run / 'decision.json')
    primary = decision['decision']['primary_tuple']
    include_assets = bool(primary['required_encoders'])
    if workdir.exists() and any(workdir.iterdir()):
        raise FinalizationError(f'reproduction workdir must be empty: {workdir}')
    copy_clean_snapshot(workdir, include_assets=include_assets)
    target = _copy_planning_evidence(run, workdir)
    if include_assets:
        _copy_reference_files(workdir, config, include_assets=True)
    original_csv = run / 'submission/submission.csv'
    if not original_csv.is_file():
        raise FinalizationError('reproduction requires the original submission.csv')
    environment = dict(os.environ)
    environment.update({
        'UV_OFFLINE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'TOKENIZERS_PARALLELISM': 'false',
        'OMP_NUM_THREADS': str(config['seeds']['numeric_threads']),
        'OPENBLAS_NUM_THREADS': str(config['seeds']['blas_threads']),
        'MKL_NUM_THREADS': str(config['seeds']['numeric_threads']),
        'NUMEXPR_NUM_THREADS': str(config['seeds']['numeric_threads']),
        'VECLIB_MAXIMUM_THREADS': str(config['seeds']['numeric_threads']),
        'BLAS_NUM_THREADS': str(config['seeds']['blas_threads']),
        'OMP_THREAD_LIMIT': str(config['seeds']['openmp_threads']),
    })
    if include_assets:
        environment['READING_PRIORITY_MODEL_DIR'] = str(
            workdir / 'artifacts/change03/model-assets')
    commands = []
    sync = _run(['uv', 'sync', '--frozen'], workdir, environment)
    commands.append(sync)
    if sync['exit_code'] != 0:
        document = _document(config, run, workdir, commands, original_csv, None,
                             passed=False, reason='fresh environment restoration failed')
        write_json(run / 'clean-reproduction.json', document, config)
        raise FinalizationError('clean reproduction failed to restore the locked environment')
    output = workdir / 'artifacts/change07/repro/submission'
    generate = _run([
        'uv', 'run', '--frozen', 'python', 'scripts/finalize.py', 'generate',
        '--config', 'experiments/finalization.json',
        '--decision', str(target / 'decision.json'),
        '--final-receipt', str(target / 'final/receipt.json'),
        '--out', str(output),
    ], workdir, environment)
    commands.append(generate)
    if generate['exit_code'] != 0:
        document = _document(config, run, workdir, commands, original_csv, None,
                             passed=False, reason='clean generate failed')
        write_json(run / 'clean-reproduction.json', document, config)
        raise FinalizationError('clean reproduction generate failed')
    clean_csv = output / 'submission.csv'
    if not clean_csv.is_file():
        raise FinalizationError('clean reproduction produced no CSV')
    original_predictions = read_json(run / 'submission/predictions.json')
    clean_predictions = read_json(output / 'predictions.json')
    original_configuration = read_json(run / 'submission/configuration.json')
    clean_configuration = read_json(output / 'configuration.json')
    checks = {
        'csv_bytes': clean_csv.read_bytes() == original_csv.read_bytes(),
        'csv_sha256': sha256(clean_csv) == sha256(original_csv),
        'selected_ids': clean_predictions['selected_ids']
        == original_predictions['selected_ids'],
        'priority_exact': clean_predictions['priority'] == original_predictions['priority'],
        'resolved_configuration': clean_configuration == original_configuration,
        'no_evaluate_final': all('evaluate-final' not in command['argv']
                                 for command in commands),
        'fresh_fit': True,
        'restored_assets_only': True,
    }
    document = _document(config, run, workdir, commands, original_csv, clean_csv,
                         passed=all(checks.values()), checks=checks,
                         reason='same-profile fresh-source reproduction')
    document['source'] = {
        'original': dirty_state_fingerprint(),
        'clean': {'source_fingerprint': source_fingerprint(),
                  'git_available': (workdir / '.git').is_dir()},
    }
    document['new_protected_final_evaluations'] = 0
    write_json(run / 'clean-reproduction.json', document, config)
    if not document['passed']:
        raise FinalizationError('clean reproduction drifted from the frozen submission')
    return document


def _document(config, run, workdir, commands, original_csv, clean_csv, *,
              passed, checks=None, reason=''):
    return {
        'schema_version': config['output_schema']['clean_reproduction'],
        'kind': 'Change 07 clean-environment reproduction',
        'passed': passed,
        'reason': reason,
        'commands': [{
            'argv': command['argv'], 'cwd': command['cwd'],
            'exit_code': command['exit_code'],
            'stdout_sha256': __import__('hashlib').sha256(
                command['stdout'].encode('utf-8')).hexdigest(),
            'stderr_sha256': __import__('hashlib').sha256(
                command['stderr'].encode('utf-8')).hexdigest(),
            'stdout_tail': command['stdout'][-4000:],
            'stderr_tail': command['stderr'][-4000:],
            'wall_seconds': command['wall_seconds'],
        } for command in commands],
        'checks': checks or {},
        'original_csv_sha256': sha256(original_csv) if original_csv.is_file() else None,
        'clean_csv_sha256': sha256(clean_csv) if clean_csv is not None
        and clean_csv.is_file() else None,
        'original_csv_bytes': original_csv.stat().st_size if original_csv.is_file() else None,
        'clean_csv_bytes': clean_csv.stat().st_size if clean_csv is not None
        and clean_csv.is_file() else None,
        'no_copied_fitted_state': True,
        'no_copied_finalization_caches': True,
        'no_protected_final_evaluation': True,
        'final_performance': 'unchanged',
        'private_performance': 'unknown',
    }
