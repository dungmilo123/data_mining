"""One clean, relocated, locked extraction/fit pass with executed receipts."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from ..data import ROOT, sha256
from ..finalization.io import copy_clean_snapshot
from .config import RepresentationError, read_json
from .development import checked_execution
from .io import publish, source_identity, verify_inventory, write_json
from .preflight import disk_bytes
from .protocol import seal, verify_seal
from .retry import verify_prior_evidence


def rebase_reference_locators(document, physical_root, logical_origin):
    """Canonicalize verified receipt locator fields, never data or utilities.

    The main bridge retained some absolute legacy `path` strings. All files are
    verified against their registered hashes at the relocated physical root;
    only those receipt path fields are mapped back to their logical origin so
    a relocation does not become a different scientific dependency.
    """
    if isinstance(document, dict):
        result = {}
        for key, value in document.items():
            if key == 'path' and isinstance(value, str) and value.startswith(str(physical_root) + os.sep):
                result[key] = str(Path(logical_origin) / Path(value).relative_to(physical_root))
            else:
                result[key] = rebase_reference_locators(value, physical_root, logical_origin)
        return result
    if isinstance(document, list):
        return [rebase_reference_locators(v, physical_root, logical_origin) for v in document]
    if isinstance(document, tuple):
        return tuple(rebase_reference_locators(v, physical_root, logical_origin) for v in document)
    return document


def stable_unit_payloads(run):
    run = Path(run)
    index = read_json(run / 'predictions/index.json')
    return {(row['candidate'], row['partition_id']): read_json(run / row['path'])['payload']
            for row in index['units']}


def reproduce(run, workdir):
    run, workdir = Path(run), Path(workdir)
    protocol = checked_execution(run)
    if workdir.exists():
        raise RepresentationError('clean reproduction requires a new workdir')
    if (run / 'clean-plan.json').exists():
        raise RepresentationError('the one clean extraction/fit pass has already been allocated')
    plan = seal({'schema_version': 1, 'execution_protocol_identity': protocol['identity'],
                 'main_source': source_identity(), 'workdir': str(workdir),
                 'extraction_passes': 1, 'rows_per_new_candidate': 2196,
                 'smoke_rows': 0, 'max_new_inclusion_fits': 120,
                 'max_worker_rss_bytes': 8 * 1024**3, 'max_storage_bytes': 8 * 1024**3,
                 'max_seconds_per_encoder': 7200, 'max_seconds_extraction_pass': 21600,
                 'interruption_after_native_shards': 1,
                 'interruption_after_new_inclusion_units': 10,
                 'new_final_evaluations': 0, 'deployment_authorized': False})
    write_json(run / 'clean-plan.json', plan, run)
    copy_clean_snapshot(workdir)
    shutil.copytree(ROOT / 'runtimes/specter2', workdir / 'runtimes/specter2',
                    ignore=shutil.ignore_patterns('.venv', '__pycache__', '*.pyc'))
    for number in range(1, 10):
        shutil.copytree(ROOT / f'artifacts/change{number:02d}', workdir / f'artifacts/change{number:02d}',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    # Restore only accepted reference/acquisition/preflight namespaces. In
    # particular, no main-v1 vectors, predictions, choices or comparisons enter.
    previous = read_json(run / 'prior-evidence.json')
    for namespace in previous['namespaces']:
        shutil.copytree(ROOT / namespace, workdir / namespace)
    seed = {'execution_protocol': protocol, 'references': read_json(run / 'references.json'),
            'preservation': read_json(run / 'preservation.json'), 'prior_evidence': previous,
            'logical_origin': str(ROOT), 'reproduction_source': plan['main_source']}
    # New temporary input, not part of any historical/protected namespace.
    (workdir / 'reproduction-input.json').write_text(json.dumps(seed, sort_keys=True) + '\n', encoding='utf-8')
    restored_bytes = disk_bytes([workdir])
    expected_runtime_bytes = disk_bytes([ROOT / '.venv', ROOT / 'runtimes/specter2/.venv'])
    write_json(run / 'clean/storage-plan.json', {
        'restored_input_bytes': restored_bytes, 'accepted_installed_runtime_upper_estimate': expected_runtime_bytes,
        'limit_bytes': 8 * 1024**3}, run)
    if restored_bytes + expected_runtime_bytes + 256 * 1024**2 > 8 * 1024**3:
        raise RepresentationError('clean restored inputs/runtime/output estimate exceeds the declared 8-GiB budget')
    environment = {k: v for k, v in os.environ.items() if k != 'VIRTUAL_ENV'}
    environment.update({'UV_OFFLINE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                        'PYTHONPATH': str(workdir / 'src'), 'TOKENIZERS_PARALLELISM': 'false'})
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_THREAD_LIMIT'):
        environment[name] = '1'
    commands = [['uv', 'sync', '--frozen'],
                ['uv', 'sync', '--frozen', '--project', 'runtimes/specter2'],
                ['uv', 'run', '--frozen', 'python', '-m',
                 'reading_priority.representation_inclusion.reproduction_worker',
                 '--input', 'reproduction-input.json', '--run', 'artifacts/change10/clean-v1']]
    receipts = []
    for number, argv in enumerate(commands):
        started = time.perf_counter()
        result = subprocess.run(argv, cwd=workdir, env=environment, capture_output=True, timeout=21600)
        path = run / f'clean/command-{number:02d}.log'
        publish(path, result.stdout + result.stderr, run)
        receipt = {'argv': argv, 'cwd': str(workdir), 'exit_code': result.returncode,
                   'log_path': str(path.relative_to(run)), 'log_sha256': sha256(path),
                   'wall_seconds': time.perf_counter() - started}
        receipts.append(receipt)
        write_json(run / f'clean/command-{number:02d}.json', receipt, run)
        if result.returncode:
            write_json(run / 'clean-reproduction-failure.json', {'passed': False, 'commands': receipts}, run)
            raise RepresentationError(f'clean command failed; inspect {path}')
        if disk_bytes([workdir]) > 8 * 1024**3:
            raise RepresentationError('clean restored environment exceeded its storage budget')
    clean = workdir / 'artifacts/change10/clean-v1'
    checks = {'native_and_feature_content': True,
              'native_probabilities_and_fit_counts': stable_unit_payloads(run) == stable_unit_payloads(clean)}
    for candidate in 'BCD':
        main_index = read_json(run / f'embeddings/{candidate}/index.json')
        clean_index = read_json(clean / f'embeddings/{candidate}/index.json')
        checks['native_and_feature_content'] &= main_index['content'] == clean_index['content']
    for name in ('choices', 'comparison', 'classification', 'representation-diagnostics', 'selection-disagreements'):
        checks[name] = read_json(run / f'{name}.json') == read_json(clean / f'{name}.json')
    checks['comparison_markdown'] = (run / 'comparison.md').read_bytes() == (clean / 'comparison.md').read_bytes()
    proof = read_json(clean / 'integration-proofs.json')
    verify_seal(proof)
    checks['interruption_and_guarded_replay'] = proof['passed']
    checks['clean_storage_within_budget'] = disk_bytes([workdir]) <= 8 * 1024**3
    verify_inventory(read_json(run / 'preservation.json'))
    verify_prior_evidence(previous)
    document = seal({'schema_version': 1, 'passed': all(checks.values()), 'checks': checks,
                     'commands': receipts, 'workdir': str(workdir),
                     'clean_storage_bytes': disk_bytes([workdir]),
                     'no_copied_new_vectors_predictions_or_choices': True,
                     'fresh_locked_main_and_worker_environments': True,
                     'reproduction_source_identity': plan['main_source']['identity'],
                     'locator_rebasing': 'verified legacy receipt path fields only; no data or utilities changed',
                     'integration_proof_identity': proof['identity'], 'new_final_evaluations': 0})
    write_json(run / 'clean-reproduction.json', document, run)
    write_json(run / 'resume-proof.json', proof, run)
    if not document['passed']:
        raise RepresentationError(f'clean exact scientific comparison failed: {checks}')
    return document


def main(args):
    if not args.run or not args.workdir:
        raise ValueError('reproduce requires --run and --workdir')
    print(json.dumps(reproduce(args.run, args.workdir), indent=2))
    return 0
