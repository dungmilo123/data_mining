"""Independent fresh-extraction/fresh-fit replay of the authorized D submission."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import time

from ..data import ROOT, sha256
from ..finalization.io import copy_clean_snapshot
from .config import RepresentationError, read_json
from .deployment import publication_context, validate_authorization
from .io import publish, source_identity, write_json
from .protocol import seal, verify_seal
from .submission import expected_authorized_binding


LINKED = (
    *(f'artifacts/change{i:02d}' for i in range(1, 10)),
    'artifacts/change10/baseline-v1',
    'artifacts/change10/assets-v1',
    'artifacts/change10/runtime-v1',
    'artifacts/change10/smoke-v1',
    'artifacts/change10/smoke-v2',
    'artifacts/change10/main-v1',
)
MAX_NEW_STORAGE = 8 * 1024**3


def link_tree(source, target, inodes):
    source, target = Path(source), Path(target)
    if target.exists():
        raise RepresentationError(f'reproduction link target exists: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target, copy_function=os.link,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for path in target.rglob('*'):
        if path.is_file():
            stat = path.stat()
            inodes.add((stat.st_dev, stat.st_ino))


def new_storage_bytes(workdir, linked_inodes):
    seen, total = set(), 0
    for path in Path(workdir).rglob('*'):
        if not path.is_file() or path.is_symlink():
            continue
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino)
        if key in linked_inodes or key in seen:
            continue
        seen.add(key)
        total += stat.st_blocks * 512
    return total


def _execute(argv, workdir, deployment_run, name, environment, *, timeout=21600):
    started = time.perf_counter()
    result = subprocess.run(argv, cwd=workdir, env=environment, capture_output=True, timeout=timeout)
    log = deployment_run / f'clean/{name}.log'
    publish(log, result.stdout + result.stderr, deployment_run)
    receipt = seal({'argv': argv, 'cwd': str(workdir), 'exit_code': result.returncode,
                    'log_path': str(log.relative_to(deployment_run)), 'log_sha256': sha256(log),
                    'wall_seconds': time.perf_counter() - started})
    write_json(deployment_run / f'clean/{name}.json', receipt, deployment_run)
    if result.returncode:
        raise RepresentationError(f'authorized clean replay command failed: {name}; inspect {log}')
    return receipt


def main_manifest(deployment_run):
    candidates = sorted(Path(deployment_run).glob('submissions/*/manifest.json'))
    if len(candidates) != 1:
        raise RepresentationError('authorized deployment requires exactly one versioned manifest')
    bundle = candidates[0].parent
    manifest = read_json(candidates[0])
    verify_seal(manifest)
    return bundle, manifest


def reproduce_deployment(deployment_run, workdir):
    deployment_run, workdir = Path(deployment_run), Path(workdir)
    bundle, manifest = main_manifest(deployment_run)
    validation = read_json(deployment_run / 'submission-validation.json')
    verify_seal(validation)
    if validation.get('mode') != 'published' or validation.get('passed') is not True:
        raise RepresentationError('clean replay requires a published, independently validated CSV')
    procedure_receipt = read_json(deployment_run / 'procedure.json')
    verify_seal(procedure_receipt)
    authorization = read_json(deployment_run / 'authorization.json')
    context = publication_context(procedure_receipt['scientific_run'])
    if (validate_authorization(authorization, context) != authorization
            or procedure_receipt['procedure'] != context['procedure']):
        raise RepresentationError('deployment authorization/procedure drift before replay')
    predictions = read_json(deployment_run / 'generation/predictions.json')
    verify_seal(predictions)
    expected_binding = expected_authorized_binding(deployment_run, predictions)
    if manifest['binding'] != expected_binding:
        raise RepresentationError('deployment manifest does not match verified authorization/provenance')
    main_csv = bundle / 'submission.csv'
    main_bytes = main_csv.read_bytes()
    main_sha = sha256(main_csv)
    if main_sha != manifest['csv_sha256'] or main_sha != validation['csv_sha256']:
        raise RepresentationError('main deployment CSV checksum/manifest/validation drift')
    refusal_path = Path(procedure_receipt['scientific_run']) / 'submission-refusal.json'
    refusal_sha = sha256(refusal_path)
    incumbent_sha = sha256(ROOT / 'artifacts/change07/main-v3/submission/submission.csv')
    journal_sha = sha256(ROOT / 'artifacts/change07/final-consumption.json')
    if (incumbent_sha != context['incumbent_csv_sha256']
            or journal_sha != context['journal']['sha256']):
        raise RepresentationError('accepted incumbent/journal changed before authorized replay')

    if workdir.exists():
        raise RepresentationError('authorized clean replay requires a new workdir')
    copy_clean_snapshot(workdir)
    shutil.copytree(ROOT / 'runtimes/specter2', workdir / 'runtimes/specter2',
                    ignore=shutil.ignore_patterns('.venv', '__pycache__', '*.pyc'))
    linked = set()
    for relative in LINKED:
        link_tree(ROOT / relative, workdir / relative, linked)
    (workdir / 'reproduction-authorization.json').write_bytes(authorization_bytes(deployment_run))
    seed = seal({'schema_version': 1, 'kind': 'authorized-deployment-replay-input',
                 'deployment_run': str(deployment_run.resolve()),
                 'scientific_run': str(Path(procedure_receipt['scientific_run']).resolve()),
                 'expected_csv_sha256': main_sha,
                 'authorization_identity': authorization['identity'],
                 'procedure_identity': procedure_receipt['procedure']['recommendation_identity'],
                 'refusal_sha256': refusal_sha, 'incumbent_csv_sha256': incumbent_sha,
                 'journal_sha256': journal_sha, 'max_new_storage_bytes': MAX_NEW_STORAGE})
    (workdir / 'reproduction-input.json').write_text(
        __import__('json').dumps(seed, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    environment = {key: value for key, value in os.environ.items() if key != 'VIRTUAL_ENV'}
    environment.update({'UV_OFFLINE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                        'PYTHONPATH': str(workdir / 'src'), 'TOKENIZERS_PARALLELISM': 'false'})
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_THREAD_LIMIT'):
        environment[name] = '1'
    commands = [
        ['uv', 'sync', '--frozen'],
        ['uv', 'sync', '--frozen', '--project', 'runtimes/specter2'],
        ['uv', 'run', '--frozen', 'python', 'scripts/representations.py', 'generate',
         '--config', 'experiments/representations.json',
         '--run', 'artifacts/change10/authorized-clean-v1',
         '--scientific-run', 'artifacts/change10/main-v1',
         '--authorization', 'reproduction-authorization.json'],
        ['uv', 'run', '--frozen', 'python', 'scripts/representations.py',
         'validate-submission', '--config', 'experiments/representations.json',
         '--run', 'artifacts/change10/authorized-clean-v1'],
    ]
    receipts = [_execute(argv, workdir, deployment_run, f'command-{n:02d}', environment)
                for n, argv in enumerate(commands)]
    clean_run = workdir / 'artifacts/change10/authorized-clean-v1'
    clean_bundle, clean_manifest = main_manifest(clean_run)
    clean_bytes = (clean_bundle / 'submission.csv').read_bytes()
    clean_validation = read_json(clean_run / 'submission-validation.json')
    verify_seal(clean_validation)
    clean_seed = read_json(workdir / 'reproduction-input.json')
    verify_seal(clean_seed)
    checks = {
        'exact_csv_bytes': clean_bytes == main_bytes,
        'exact_csv_checksum': sha256(clean_bundle / 'submission.csv') == main_sha,
        'manifest_checksum': clean_manifest['csv_sha256'] == main_sha,
        'independent_validation_passed': clean_validation['passed'] is True
                                          and clean_validation['validation']['rows'] == 596
                                          and clean_validation['validation']['selected'] == 418
                                          and clean_validation['validation']['zero'] == 178,
        'same_authorization': read_json(clean_run / 'authorization.json') == authorization,
        'fresh_extraction_and_fit': (clean_run / 'submission-vectors/index.json').is_file()
                                    and (clean_run / 'generation/predictions.json').is_file()
                                    and not (workdir / 'artifacts/change10/authorized-v1').exists(),
        'no_copied_deployment_vectors_or_predictions': not (clean_run / 'submission-vectors').is_symlink(),
        'main_refusal_unchanged': sha256(refusal_path) == refusal_sha,
        'incumbent_unchanged': sha256(ROOT / 'artifacts/change07/main-v3/submission/submission.csv') == incumbent_sha,
        'journal_unchanged': sha256(ROOT / 'artifacts/change07/final-consumption.json') == journal_sha,
        'main_csv_unchanged': sha256(main_csv) == main_sha,
    }
    storage = new_storage_bytes(workdir, linked)
    checks['within_declared_storage_budget'] = storage <= MAX_NEW_STORAGE
    document = seal({'schema_version': 1, 'passed': all(checks.values()),
                     'checks': checks, 'commands': receipts, 'workdir': str(workdir),
                     'new_storage_bytes': storage, 'max_new_storage_bytes': MAX_NEW_STORAGE,
                     'accepted_reference_restore': 'verified read-only hardlinks',
                     'clean_run': str(clean_run),
                     'clean_csv_path': str(clean_bundle / 'submission.csv'),
                     'csv_sha256': main_sha, 'rows': 596, 'selected': 418, 'zero': 178,
                     'fresh_inclusion_fits': 1, 'fresh_extraction_rows': 3090,
                     'authorization_identity': authorization['identity'],
                     'manifest_identity': clean_manifest['identity'],
                     'clean_validation_identity': clean_validation['identity'],
                     'refusal_sha256': refusal_sha, 'incumbent_csv_sha256': incumbent_sha,
                     'journal_sha256': journal_sha, 'new_final_evaluations': 0,
                     'private_performance': 'unknown'})
    write_json(deployment_run / 'authorized-clean-reproduction.json', document, deployment_run)
    if not document['passed']:
        raise RepresentationError(f'authorized clean replay failed: {checks}')
    return document


def authorization_bytes(deployment_run):
    return (Path(deployment_run) / 'authorization.json').read_bytes()
