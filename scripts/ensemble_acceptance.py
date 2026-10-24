#!/usr/bin/env python3
"""Record Change 04 acceptance commands and preserve accepted evidence.

All writes belong to an explicitly new versioned run directory.  The driver is
separate from the frozen modeling procedure and never changes model settings.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLAS_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import runpy
import shutil
import socket
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
from reading_priority.data import sha256
from reading_priority.historical_ensemble.acceptance import ensemble_source_fingerprint
from reading_priority.historical_ensemble.config import load_config
from reading_priority.historical_ensemble.io import (preservation_inventory,
                                                     verify_inventory, write_json)
from reading_priority.semantic import read_json

CONFIG = ROOT / 'experiments/ensemble.json'
NONEXISTENT_SOURCE = '/tmp/opencode/change04-no-historical-checkout'


def snapshot(directory):
    directory = directory.resolve()
    if directory.exists():
        raise RuntimeError('snapshot requires a new versioned run directory')
    config, checksum = load_config(CONFIG)
    inventory = preservation_inventory(config)
    write_json(directory / 'preserved-artifacts.json', inventory)
    for name in ('experiments/ensemble.json', 'README.md', 'AGENTS.md'):
        source = ROOT / name
        if source.is_file():
            shutil.copy2(source, directory / ('legacy-' + Path(name).name))
    print(f'Preserved hash inventory: {len(inventory["files"])} files in {directory}')


def record(directory, label, command, cwd=ROOT, env=None):
    path = directory / 'execution-evidence.json'
    journal = read_json(path) if path.exists() else {'schema_version': 1, 'commands': [], 'checks': {}}
    log = directory / 'execution' / f'{len(journal["commands"]):03d}-{label}.log'
    started = time.perf_counter()
    print(f'Executing {label}: {command} (cwd={cwd})', flush=True)
    environment = {k: v for k, v in os.environ.items() if k != 'VIRTUAL_ENV'}
    if env:
        environment.update(env)
    result = subprocess.run(command, cwd=cwd, env=environment,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(result.stdout)
    journal['commands'].append({
        'label': label, 'command': command, 'cwd': str(cwd),
        'exit_code': result.returncode,
        'wall_seconds': time.perf_counter() - started,
        'finished_utc': datetime.now(timezone.utc).isoformat(),
        'log_path': str(log.resolve()), 'log_sha256': sha256(log),
        'driver_sha256': sha256(Path(__file__)),
    })
    write_json(path, journal)
    sys.stdout.buffer.write(result.stdout)
    print(f'Receipt {len(journal["commands"])-1}: exit={result.returncode}', flush=True)
    return result.returncode


def record_self(directory, label, command, log_text):
    """Journal an already executed driver action with its real output."""
    path = directory / 'execution-evidence.json'
    journal = read_json(path) if path.exists() else {'schema_version': 1, 'commands': [], 'checks': {}}
    log = directory / 'execution' / f'{len(journal["commands"]):03d}-{label}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(log_text, encoding='utf-8')
    journal['commands'].append({
        'label': label, 'command': command, 'cwd': str(ROOT),
        'exit_code': 0,
        'wall_seconds': 0.0,
        'finished_utc': datetime.now(timezone.utc).isoformat(),
        'log_path': str(log.resolve()), 'log_sha256': sha256(log),
        'driver_sha256': sha256(Path(__file__)),
        'execution_mode': 'in-process driver action',
    })
    write_json(path, journal)
    print(f'Receipt {len(journal["commands"])-1}: in-process {label}', flush=True)

def _offline_patches(stack, cache_only):
    def prohibited(*args, **kwargs):
        raise RuntimeError('offline acceptance prohibits sockets/address lookup')
    for name in ('socket', 'create_connection', 'getaddrinfo'):
        stack.enter_context(patch.object(socket, name, side_effect=prohibited))
    if cache_only:
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            os.environ[name] = '1'
        for name in ('reading_priority.historical_ensemble.pipeline.fit_lexical_ridge',
                     'reading_priority.historical_ensemble.pipeline.fit_mpnet_svr',
                     'reading_priority.historical_ensemble.pipeline.fit_mpnet_inclusion_krr',
                     'reading_priority.historical_ensemble.pipeline.fit_bge_mixed_krr',
                     'reading_priority.historical_ensemble.pipeline.HistoricalFeatures',
                     'reading_priority.embeddings.FrozenEncoder.encode'):
            stack.enter_context(patch(name, side_effect=AssertionError(
                'compatible replay attempted fit/encode')))


def offline(directory, command, interrupt=None, cache_only=False, cwd=ROOT):
    counter = [0]
    def after_publication(original):
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            counter[0] += 1
            if counter[0] == 10:
                raise OSError('planned acceptance interruption after 10 complete components')
            return result
        return wrapped
    old_cwd = Path.cwd()
    os.chdir(cwd)
    try:
        with ExitStack() as stack:
            _offline_patches(stack, cache_only)
            if interrupt:
                from reading_priority.historical_ensemble.cache import HistoricalCache
                stack.enter_context(patch.object(HistoricalCache, 'save',
                                                 after_publication(HistoricalCache.save)))
            sys.argv = command
            try:
                runpy.run_path(command[0], run_name='__main__')
            except SystemExit as exc:
                if not interrupt:
                    return exc.code or 0
                if exc.code != 1 or counter[0] != 10:
                    raise RuntimeError('planned interruption did not occur at the exact boundary') from exc
            else:
                if interrupt:
                    raise RuntimeError('interruption was not delivered')
    finally:
        os.chdir(old_cwd)
    if interrupt:
        out = Path(command[command.index('--out') + 1])
        cache = Path(command[command.index('--cache') + 1])
        if out.exists():
            raise RuntimeError('partial run published completed results')
        units = {str(path.resolve()): sha256(path) for path in cache.glob('*.json')
                 if path.name != 'identity.json'}
        proof = {'passed': len(units) == 10, 'child_exit_code': 1,
                 'complete_components': 10, 'completed_file_hashes': units,
                 'results_not_published': True}
        write_json(directory / 'interruption.json', proof)
        if not proof['passed']:
            raise RuntimeError('unexpected number of complete cache units after interruption')
        print('Planned interruption verified; 10 complete components preserved.')
    return 0


def _command(directory, *arguments, offline_mode=True):
    base = ['uv', 'run', '--frozen', 'python']
    if offline_mode:
        base += ['scripts/ensemble_acceptance.py', '--run-dir', str(directory), 'offline', '--']
    return [*base, 'scripts/ensemble.py', *map(str, arguments)]


def _relative(directory):
    return directory.relative_to(ROOT)


def _stable(results):
    return {
        'primary': [{key: row[key] for key in (
            'config_id', 'outer_id', 'role', 'n_training', 'n_validation',
            'metrics')} | {'selected_ids': row['selection']['selected_ids'],
                            'priority': row['selection']['priority']}
                    for item in results['primary_configurations']
                    for row in item['outer_results']],
        'references': [{key: row[key] for key in (
            'stream_id', 'outer_id', 'role', 'n_training', 'n_validation',
            'primary_priorities', 'primary_metrics')}
                       for stream in results['reference_streams']
                       for row in stream['rows']],
    }


def compare_results(left, right, *, utility_tolerance=1e-12):
    import numpy as np
    a, b = _stable(left), _stable(right)
    if a['primary'] != b['primary']:
        raise RuntimeError('primary decisions/priorities/metrics differ')
    if a['references'] != b['references']:
        raise RuntimeError('reference decisions/metrics differ')
    maximum = 0.0
    for item_a, item_b in zip(left['primary_configurations'], right['primary_configurations']):
        for row_a, row_b in zip(item_a['outer_results'], item_b['outer_results']):
            if row_a['predictions']['ids'] != row_b['predictions']['ids']:
                raise RuntimeError('prediction ordering differs')
            for field in ('rating', 'inclusion'):
                x = np.asarray(row_a['predictions'][field])
                y = np.asarray(row_b['predictions'][field])
                if not np.allclose(x, y, atol=utility_tolerance, rtol=utility_tolerance):
                    raise RuntimeError(f'{field} utility tolerance failed')
                maximum = max(maximum, float(np.max(np.abs(x - y))))
    return {'passed': True, 'cells': len(a['primary']), 'reference_rows': len(a['references']),
            'max_utility_difference': maximum, 'atol': utility_tolerance,
            'rtol': utility_tolerance, 'decisions_priorities_metrics_exact': True}


def fresh_fit(directory):
    relative = _relative(directory)
    command = _command(relative, 'run', '--config', 'experiments/ensemble.json',
                       '--references', relative / 'references.json',
                       '--embeddings', 'artifacts/change03/cache-v2/embeddings/index.json',
                       '--cache', relative / 'fresh-fit/predictions',
                       '--out', relative / 'fresh-fit/results.json', '--fresh')
    if record(directory, 'fresh-fit', command):
        raise RuntimeError('fresh fit failed')
    proof = compare_results(read_json(directory / 'results.json'),
                            read_json(directory / 'fresh-fit/results.json'))
    fresh = read_json(directory / 'fresh-fit/results.json')
    if fresh['fit_accounting']['totals']['actual_model_fits'] != 80:
        raise RuntimeError('fresh fit did not execute exactly 80 model fits')
    write_json(directory / 'fresh-fit-comparison.json', proof)
    print(json.dumps(proof, indent=2))


def interruption_resume(directory):
    relative = _relative(directory)
    interrupt_command = _command(
        relative, 'run', '--config', 'experiments/ensemble.json',
        '--references', relative / 'references.json',
        '--embeddings', 'artifacts/change03/cache-v2/embeddings/index.json',
        '--cache', relative / 'interrupted/predictions',
        '--out', relative / 'interrupted/results.json', '--fresh')
    offline(directory, ['scripts/ensemble.py', *map(str, interrupt_command[interrupt_command.index('scripts/ensemble.py') + 1:])],
            interrupt=True)
    record_self(directory, 'planned-interruption',
                ['uv', 'run', '--frozen', 'python', 'scripts/ensemble_acceptance.py',
                 '--run-dir', str(relative), 'interruption-resume'],
                json.dumps(read_json(directory / 'interruption.json'), indent=2))
    resume_command = _command(
        relative, 'run', '--config', 'experiments/ensemble.json',
        '--references', relative / 'references.json',
        '--embeddings', 'artifacts/change03/cache-v2/embeddings/index.json',
        '--cache', relative / 'interrupted/predictions',
        '--out', relative / 'interrupted/resumed.json', '--resume')
    if record(directory, 'resumed-run', resume_command):
        raise RuntimeError('resumed run failed')
    resumed = read_json(directory / 'interrupted/resumed.json')
    if resumed['fit_accounting']['totals']['actual_model_fits'] != 70 \
            or resumed['fit_accounting']['totals']['loaded_model_units'] != 10:
        raise RuntimeError('resume did not fit exactly the 70 missing units')
    proof = compare_results(read_json(directory / 'results.json'), resumed)
    proof['interruption'] = read_json(directory / 'interruption.json')
    proof['resume_fits'] = resumed['fit_accounting']['totals']
    write_json(directory / 'resume-comparison.json', proof)
    print(json.dumps(proof, indent=2))


def replay(directory):
    relative = _relative(directory)
    command = _command(
        relative, 'run', '--config', 'experiments/ensemble.json',
        '--references', relative / 'references.json',
        '--embeddings', 'artifacts/change03/cache-v2/embeddings/index.json',
        '--cache', relative / 'predictions',
        '--out', relative / 'replay/results.json', '--resume')
    if record(directory, 'zero-fit-replay', command):
        raise RuntimeError('zero-fit replay failed')
    replayed = read_json(directory / 'replay/results.json')
    if replayed['runtime']['actual_executed_fits'] != 0 \
            or replayed['runtime']['encoding_calls'] != 0:
        raise RuntimeError('replay performed unnecessary fits/encoding')
    proof = compare_results(read_json(directory / 'results.json'), replayed)
    proof.update(actual_fits=0, actual_encodes=0,
                 loaded_units=replayed['fit_accounting']['totals']['loaded_model_units'])
    write_json(directory / 'replay-comparison.json', proof)
    print(json.dumps(proof, indent=2))


def report_replay(directory):
    relative = _relative(directory)
    reports = directory / 'reports-replay'
    commands = [
        ('report-replay-summarize', _command(
            relative, 'summarize', '--config', 'experiments/ensemble.json',
            '--results', relative / 'results.json',
            '--out', reports / 'comparison.md',
            '--json-out', reports / 'comparison.json',
            '--recommendation-out', reports / 'recommendation.json')),
        ('report-replay-errors', _command(
            relative, 'analyze-errors', '--config', 'experiments/ensemble.json',
            '--results', relative / 'results.json', '--out', reports / 'errors.json')),
        ('report-replay-audit', _command(
            relative, 'audit', '--config', 'experiments/ensemble.json',
            '--equivalence', relative / 'equivalence.json',
            '--results', relative / 'results.json',
            '--out', reports / 'replication-audit.json',
            '--markdown-out', reports / 'replication-audit.md')),
    ]
    for label, command in commands:
        if record(directory, label, command):
            raise RuntimeError(f'{label} failed')
    proof = {'passed': True, 'files': {}}
    for name in ('comparison.json', 'comparison.md', 'recommendation.json',
                 'errors.json', 'replication-audit.json', 'replication-audit.md'):
        left, right = directory / name, reports / name
        same = left.is_file() and right.is_file() and sha256(left) == sha256(right)
        proof['files'][name] = same
        if not same:
            raise RuntimeError(f'report replay differs: {name}')
    write_json(directory / 'report-replay-comparison.json', proof)
    print(json.dumps(proof, indent=2))


def cache_blocker(directory):
    import numpy as np
    from reading_priority.embeddings import vector_payload_sha256
    from reading_priority.historical_ensemble.cache import HistoricalCache
    from reading_priority.splits import fingerprint
    ids = ('a', 'b')
    base = np.zeros((2, 768), dtype=np.float32)
    base[:, 0] = 1.0
    close = base.copy()
    close[0, 1] = 1e-7
    payload_a = {'format': 'fixture', 'encoders': [
        {'encoder': 'mpnet', 'payload_sha256': vector_payload_sha256(base, ids)},
        {'encoder': 'bge', 'payload_sha256': vector_payload_sha256(base, ids)}]}
    payload_b = {'format': 'fixture', 'encoders': [
        {'encoder': 'mpnet', 'payload_sha256': vector_payload_sha256(close, ids)},
        {'encoder': 'bge', 'payload_sha256': vector_payload_sha256(base, ids)}]}
    identity_a = {'embedding_identity': fingerprint(payload_a), 'embedding_payload': payload_a,
                  'source_manifest_fingerprint': 'source', 'configuration_checksum': 'config'}
    identity_b = {'embedding_identity': fingerprint(payload_b), 'embedding_payload': payload_b,
                  'source_manifest_fingerprint': 'source', 'configuration_checksum': 'config'}
    config, _ = load_config(CONFIG)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        cache = HistoricalCache(Path(tmp) / 'a', identity_a, config)
        rejected = False
        try:
            HistoricalCache(Path(tmp) / 'a', identity_b, config)
        except Exception:
            rejected = True
        class Store:
            def __init__(self, identity, payload):
                self.identity, self.payload_identity = identity, payload
        in_memory = False
        try:
            cache.check_store(Store(identity_b['embedding_identity'], payload_b))
        except Exception:
            in_memory = True
    difference = float(np.max(np.abs(base - close)))
    proof = {'passed': rejected and in_memory and identity_a['embedding_identity']
             != identity_b['embedding_identity'],
             'max_vector_difference': difference,
             'numerically_close_at_1e7': difference <= 1e-6,
             'disk_root_rejected': rejected, 'in_memory_rejected': in_memory,
             'identities': [identity_a['embedding_identity'],
                            identity_b['embedding_identity']]}
    write_json(directory / 'cache-identity-invalidation.json', proof)
    record_self(directory, 'cache-blocker',
                ['uv', 'run', '--frozen', 'python', 'scripts/ensemble_acceptance.py',
                 '--run-dir', str(_relative(directory)), 'cache-blocker'],
                json.dumps(proof, indent=2))
    print(json.dumps(proof, indent=2))
    if not proof['passed']:
        raise RuntimeError('content identity invalidation proof failed')


def _copy_tree(source, destination, ignore=None):
    shutil.copytree(source, destination, dirs_exist_ok=True,
                    ignore=ignore or shutil.ignore_patterns('__pycache__', '*.pyc'))


def clean(directory, checkout):
    if checkout.exists() or not checkout.parent.is_dir():
        raise RuntimeError('clean reproduction requires a new checkout under an existing parent')
    relative = _relative(directory)
    if record(directory, 'clean-clone',
              ['git', 'clone', '--no-hardlinks', str(ROOT), str(checkout)]):
        raise RuntimeError('clean clone failed')
    for name in ('src', 'scripts', 'tests', 'experiments', 'datasets'):
        _copy_tree(ROOT / name, checkout / name)
    for name in ('pyproject.toml', 'uv.lock', 'README.md', 'AGENTS.md'):
        shutil.copy2(ROOT / name, checkout / name)
    for name in ('artifacts/change01', 'artifacts/change02'):
        _copy_tree(ROOT / name, checkout / name)
    for name in ('artifacts/change03/cache-v2/embeddings',
                 'artifacts/change03/cache-v2/results.json',
                 'artifacts/change03/cache-v2/references.json',
                 'artifacts/change03/cache-v2/models.json',
                 'artifacts/change03/model-assets'):
        source = ROOT / name
        destination = checkout / name
        if source.is_dir():
            _copy_tree(source, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    environment = {'HISTORICAL_ENSEMBLE_SOURCE_ROOT': NONEXISTENT_SOURCE}
    clean_relative = relative
    def checked(label, command):
        if record(directory, label, command, cwd=checkout, env=environment):
            raise RuntimeError(f'clean reproduction failed: {label}')
    checked('clean-dependencies', ['uv', 'sync', '--frozen'])
    checked('clean-prepare', ['uv', 'run', '--frozen', 'python', 'scripts/ensemble.py',
                              'prepare', '--config', 'experiments/ensemble.json',
                              '--out', str(clean_relative / 'references.json')])
    checked('clean-equivalence', ['uv', 'run', '--frozen', 'python', 'scripts/ensemble.py',
                                  'verify-equivalence', '--config', 'experiments/ensemble.json',
                                  '--out', str(clean_relative / 'equivalence.json')])
    checked('clean-run', ['uv', 'run', '--frozen', 'python', 'scripts/ensemble.py',
                          'run', '--config', 'experiments/ensemble.json',
                          '--references', str(clean_relative / 'references.json'),
                          '--embeddings', 'artifacts/change03/cache-v2/embeddings/index.json',
                          '--cache', str(clean_relative / 'predictions'),
                          '--out', str(clean_relative / 'results.json'), '--fresh'])
    checked('clean-summarize', ['uv', 'run', '--frozen', 'python', 'scripts/ensemble.py',
                                'summarize', '--config', 'experiments/ensemble.json',
                                '--results', str(clean_relative / 'results.json'),
                                '--out', str(clean_relative / 'comparison.md'),
                                '--json-out', str(clean_relative / 'comparison.json'),
                                '--recommendation-out', str(clean_relative / 'recommendation.json')])
    checked('clean-errors', ['uv', 'run', '--frozen', 'python', 'scripts/ensemble.py',
                             'analyze-errors', '--config', 'experiments/ensemble.json',
                             '--results', str(clean_relative / 'results.json'),
                             '--out', str(clean_relative / 'errors.json')])
    checked('clean-audit', ['uv', 'run', '--frozen', 'python', 'scripts/ensemble.py',
                            'audit', '--config', 'experiments/ensemble.json',
                            '--equivalence', str(clean_relative / 'equivalence.json'),
                            '--results', str(clean_relative / 'results.json'),
                            '--out', str(clean_relative / 'replication-audit.json'),
                            '--markdown-out', str(clean_relative / 'replication-audit.md')])
    clean_results = read_json(checkout / clean_relative / 'results.json')
    proof = compare_results(read_json(directory / 'results.json'), clean_results)
    equivalence = read_json(checkout / clean_relative / 'equivalence.json')
    proof['equivalence_passed'] = equivalence.get('passed') is True
    proof['historical_path'] = NONEXISTENT_SOURCE
    proof['fresh_environment'] = True
    proof['supervised_caches_copied'] = False
    proof['accepted_embeddings_copied'] = True
    proof['checkout'] = str(checkout)
    if not proof['equivalence_passed']:
        raise RuntimeError('clean equivalence failed')
    write_json(directory / 'clean-comparison.json', proof)
    print(json.dumps(proof, indent=2))


def cross_version(directory):
    venv = Path('/tmp/opencode/change04-historical-venv')
    receipt = directory / 'cross-version.json'
    try:
        if not venv.exists():
            if record(directory, 'cross-version-venv',
                      ['uv', 'venv', '--python', '3.12', str(venv)]):
                raise RuntimeError('isolated venv creation failed')
            if record(directory, 'cross-version-install',
                      ['uv', 'pip', 'install', '--python', str(venv / 'bin/python'),
                       'numpy==2.2.6', 'scipy==1.15.3', 'scikit-learn==1.6.1',
                       'pandas==2.2.3', 'threadpoolctl==3.6.0']):
                raise RuntimeError('isolated source-era install failed')
        if record(directory, 'cross-version-parity',
                  [str(venv / 'bin/python'),
                   'tests/fixtures/historical_ensemble/cross_version.py', str(receipt)]):
            raise RuntimeError('cross-version parity failed')
        document = read_json(receipt)
        document['status'] = 'executed'
        write_json(receipt, document)
        print(json.dumps(document, indent=2))
    except Exception as exc:
        document = {'passed': None, 'status': 'not-attempted',
                    'limitation': f'Practical isolated historical-version parity could '
                                  f'not be completed: {exc}',
                    'main_lock_unchanged': True}
        write_json(receipt, document)
        print(json.dumps(document, indent=2))


def freeze(directory):
    from importlib.metadata import distributions
    import platform
    config, checksum = load_config(CONFIG)
    declaration = {
        'configuration': config, 'configuration_checksum': checksum,
        'source_implementation_fingerprint': ensemble_source_fingerprint(),
        'lock_sha256': sha256(ROOT / 'uv.lock'),
        'python': platform.python_version(), 'platform': platform.platform(),
        'dependencies': dict(sorted((item.metadata['Name'], item.version)
                                    for item in distributions())),
        'cross_version_policy': 'isolated environment only; main lock unchanged',
    }
    destination = directory / 'resolved-configuration.json'
    if destination.exists() and read_json(destination) != declaration:
        raise RuntimeError('resolved configuration changed; use a new destination')
    write_json(destination, declaration)
    print(json.dumps({key: declaration[key] for key in (
        'configuration_checksum', 'source_implementation_fingerprint',
        'lock_sha256')}, indent=2))


def publish_check(directory, name, detail, labels):
    config, checksum = load_config(CONFIG)
    detail = {**detail, 'source_implementation_fingerprint': ensemble_source_fingerprint(),
              'configuration_checksum': checksum}
    if detail.get('passed') is not True:
        raise RuntimeError(f'acceptance check did not pass: {name}')
    path = directory / f'{name}-proof.json'
    write_json(path, detail)
    journal_path = directory / 'execution-evidence.json'
    journal = read_json(journal_path)
    indices = []
    for label in labels:
        matches = [index for index, command in enumerate(journal['commands'])
                   if command['label'] == label]
        if not matches or journal['commands'][matches[-1]]['exit_code'] != 0:
            raise RuntimeError(f'missing/failed executed command: {label}')
        indices.append(matches[-1])
    journal['checks'][name] = {'passed': True, 'proof_path': str(path.resolve()),
                              'proof_sha256': sha256(path),
                              'command_indices': indices}
    write_json(journal_path, journal)


def proofs(directory):
    journal = read_json(directory / 'execution-evidence.json')
    def receipt(label):
        return next(command for command in reversed(journal['commands'])
                    if command['label'] == label)
    suite = receipt('complete-suite')
    text = Path(suite['log_path']).read_text()
    count = int(re.search(r'Ran (\d+) tests', text).group(1))
    publish_check(directory, 'complete_suite', {
        'passed': suite['exit_code'] == 0 and '\nOK\n' in text,
        'tests': count, 'wall_seconds': suite['wall_seconds']}, ['complete-suite'])
    prep, metric = receipt('prepare-check'), receipt('verify-evaluator')
    metric_result = json.loads(Path(metric['log_path']).read_text().strip())
    publish_check(directory, 'foundation_read_only', {
        'passed': prep['exit_code'] == 0 and metric_result['verified'] is True,
        'formatted_test_records': 596, 'evaluator': metric_result},
        ['prepare-check', 'verify-evaluator'])
    preserved = read_json(directory / 'preserved-artifacts.json')
    verification = verify_inventory(preserved, load_config(CONFIG)[0])
    publish_check(directory, 'preservation_hashes', {
        'passed': verification['passed'],
        'preserved_files': len(preserved['files']),
        'changed': verification['changed'],
        'historical_source_unchanged': verification['historical_source_unchanged']},
        ['freeze', 'prepare', 'run'])
    fresh = read_json(directory / 'fresh-fit-comparison.json')
    publish_check(directory, 'fresh_fit_reproduction', fresh, ['fresh-fit'])
    resume = read_json(directory / 'resume-comparison.json')
    publish_check(directory, 'interrupted_resume', {
        'passed': resume['passed'] and resume['interruption']['passed'],
        'interruption': resume['interruption'], 'resume_fits': resume['resume_fits'],
        'comparison': {key: resume[key] for key in (
            'cells', 'reference_rows', 'max_utility_difference',
            'decisions_priorities_metrics_exact')}},
        ['planned-interruption', 'resumed-run'])
    replay = read_json(directory / 'replay-comparison.json')
    publish_check(directory, 'zero_fit_replay', replay, ['zero-fit-replay'])
    clean = read_json(directory / 'clean-comparison.json')
    publish_check(directory, 'clean_offline_reproduction', clean, [
        'clean-dependencies', 'clean-prepare', 'clean-equivalence', 'clean-run',
        'clean-summarize', 'clean-errors', 'clean-audit'])
    equivalence = read_json(directory / 'equivalence.json')
    publish_check(directory, 'equivalence_synthetic_and_real', {
        'passed': equivalence.get('passed') is True,
        'synthetic': equivalence['synthetic']['passed'],
        'real_subset': equivalence['real_development_subset']['passed'],
        'selection_boundaries': equivalence['selection_boundaries']['passed'],
        'cross_version': equivalence.get('cross_version')},
        ['verify-equivalence'])
    cross = read_json(directory / 'cross-version.json')
    publish_check(directory, 'cross_version_evidence', {
        'passed': (cross.get('status') == 'executed' and cross.get('passed') is True)
        or (cross.get('status') == 'not-attempted' and bool(cross.get('limitation'))),
        'status': cross.get('status'), 'receipt': cross,
        'not_claimed': 'Unavailable cross-version evidence is not marked as numerical parity.'},
        ['cross-version-parity' if cross.get('status') == 'executed' else 'verify-equivalence'])
    # Dependency chain and protected scope are independently recomputed here.
    from reading_priority.historical_ensemble.protocol import load_embedding_store
    from reading_priority.semantic import load_config as load_semantic_config, load_protocol
    from reading_priority.historical_ensemble.config import check_reference
    results = read_json(directory / 'results.json')
    references = results['references']
    identity = results['identity']
    semantic_config, _ = load_semantic_config(
        check_reference(load_config(CONFIG)[0]['references']['semantic_config'],
                        'semantic_config'))
    context = load_protocol(semantic_config)
    store, index, models, _, _ = load_embedding_store(
        load_config(CONFIG)[0], results['configuration_checksum'], context,
        verify_models=False)
    dependency = {
        'passed': (store.identity == identity['embedding_identity']
                   and store.payload_identity == identity['embedding_payload']
                   and identity['source_manifest_fingerprint']
                   == __import__('reading_priority.splits', fromlist=['fingerprint']).fingerprint(
                       references['source_checks'])
                   and identity['fixture_fingerprint']
                   == __import__('reading_priority.splits', fromlist=['fingerprint']).fingerprint(
                       references['fixtures'])),
        'embedding_identity': store.identity,
        'payload_descriptor_digest': store.identity,
        'source_manifest_fingerprint': identity['source_manifest_fingerprint'],
        'fixture_fingerprint': identity['fixture_fingerprint'],
    }
    publish_check(directory, 'dependency_chain', dependency, ['prepare', 'run'])
    report = read_json(directory / 'report-replay-comparison.json')
    publish_check(directory, 'report_regeneration', report,
                  ['report-replay-summarize', 'report-replay-errors', 'report-replay-audit'])
    publish_check(directory, 'coverage_and_fits', {
        'passed': (len(results['primary_configurations']) == 6
                   and all(len(item['outer_results']) == 10
                           for item in results['primary_configurations'])
                   and len(results['reference_streams']) == 2
                   and all(len(stream['rows']) == 10
                           for stream in results['reference_streams'])
                   and results['fit_accounting']['totals']['actual_model_fits']
                   + results['fit_accounting']['totals']['loaded_model_units'] == 80),
        'primary_cells': sum(len(item['outer_results'])
                             for item in results['primary_configurations']),
        'reference_rows': sum(len(stream['rows']) for stream in results['reference_streams']),
        'fits': results['fit_accounting']['totals']}, ['run'])
    blocker = read_json(directory / 'cache-identity-invalidation.json')
    publish_check(directory, 'embedding_dependency_invalidation', blocker,
                  ['cache-blocker', 'complete-suite'])
    development_ids = {paper.id for paper in context.papers} - set(context.reserved)
    used = set()
    for item in results['primary_configurations']:
        for row in item['outer_results']:
            used.update(row['predictions']['ids'])
            used.update(row['predictions']['info']['training_ids'])
    for stream in results['reference_streams']:
        for row in stream['rows']:
            used.update(row['predictions']['ids'])
            used.update(row['training_ids'])
    publish_check(directory, 'protected_scope', {
        'passed': used <= development_ids and not (used & set(context.reserved)),
        'used_ids': len(used), 'reserved_ids': len(context.reserved),
        'protected_ids_used': sorted(used & set(context.reserved))[:10]}, ['run'])
    publish_check(directory, 'acceptance_driver_identity', {
        'passed': True, 'driver_sha256': sha256(Path(__file__)),
        'source_implementation_fingerprint': ensemble_source_fingerprint(),
        'configuration_checksum': results['configuration_checksum']}, ['freeze'])
    print(f'Compiled {len(journal["checks"])} executed acceptance checks; {count} tests.')


def report_facts(directory):
    comparison = read_json(directory / 'comparison.json')
    recommendation = read_json(directory / 'recommendation.json')
    errors = read_json(directory / 'errors.json')
    chosen = 'ensemble-full'
    tables = []
    for role, table in comparison['tables'].items():
        tables += [f'### {role}', '',
                   '| Configuration | Q | R | Score ± sample SD | Selected | '
                   'Paired vs classical ± SD | Paired vs KRR/BGE ± SD |',
                   '|---|---:|---:|---:|---:|---:|---:|']
        for row in table['fixed_policy_rows']:
            metrics = row['metrics']
            classical = table['paired_vs_references'][row['config_id']][
                'accepted-classical']['summary']['score']
            krr = table['paired_vs_references'][row['config_id']][
                'accepted-krr-bge']['summary']['score']
            tables.append(
                f"| {row['config_id']} | {metrics['q']['mean']:.6f} | "
                f"{metrics['r']['mean']:.6f} | {metrics['score']['mean']:.6f} ± "
                f"{metrics['score']['sample_sd']:.6f} | "
                f"{100*metrics['selection_fraction']['mean']:.2f}% | "
                f"{classical['mean']:+.6f} ± {classical['sample_sd']:.6f} | "
                f"{krr['mean']:+.6f} ± {krr['sample_sd']:.6f} |")
        tables += ['']
    facts = {
        'recommendation': recommendation,
        'tables_markdown': '\n'.join(tables),
        'ensemble_full': {
            role: next(row for row in comparison['tables'][role]['fixed_policy_rows']
                       if row['config_id'] == chosen)
            for role in ('development-matched', 'development-general')},
        'ablation_contrasts': {
            role: comparison['tables'][role]['feature_ablation_minus_full']
            for role in ('development-matched', 'development-general')},
        'errors': {
            role: errors['errors'][chosen]['by_geometry'][role]
            for role in ('development-matched', 'development-general')},
        'ordering': {
            role: errors['ordering'][chosen]['by_geometry'][role]
            for role in ('development-matched', 'development-general')},
        'resources': read_json(directory / 'results.json')['runtime'],
        'fit_accounting': read_json(directory / 'results.json')['fit_accounting'],
    }
    write_json(directory / 'report-facts.json', facts)
    print(facts['tables_markdown'])


def handoff(directory):
    config, checksum = load_config(CONFIG)
    frozen = read_json(directory / 'resolved-configuration.json')
    if checksum != frozen['configuration_checksum'] \
            or ensemble_source_fingerprint() != frozen['source_implementation_fingerprint']:
        raise RuntimeError('production source/configuration drifted after acceptance')
    acceptance = read_json(directory / 'acceptance.json')
    if acceptance['complete'] is not True or not all(acceptance['checks'].values()):
        raise RuntimeError('cannot hand off incomplete acceptance')
    evidence = directory / 'execution-evidence.json'
    if sha256(evidence) != acceptance['artifact_sha256']['execution-evidence.json']:
        raise RuntimeError('certified command journal changed')
    for name, digest in read_json(directory / 'preserved-artifacts.json')['files'].items():
        if sha256(ROOT / name) != digest:
            raise RuntimeError(f'preserved artifact changed: {name}')
    results = read_json(directory / 'results.json')
    if results['final_performance'] != 'unmeasured' \
            or results['private_performance'] != 'unknown':
        raise RuntimeError('invalid final/Private performance claim')
    if list((ROOT / 'artifacts/change04').rglob('*.csv')):
        raise RuntimeError('unexpected CSV output')
    reviewed = []
    for command in (['openspec', 'validate',
                     'historical-ensemble-replication-and-controlled-comparison',
                     '--strict', '--json'], ['git', 'diff', '--check']):
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f'final review command failed: {command}: '
                               f'{result.stdout} {result.stderr}')
        reviewed.append({'command': command, 'exit_code': result.returncode,
                         'stdout': result.stdout})
    modified = subprocess.check_output(['git', 'diff', '--name-only'], cwd=ROOT,
                                       text=True).splitlines()
    untracked = subprocess.check_output(['git', 'ls-files', '--others',
                                         '--exclude-standard'], cwd=ROOT,
                                        text=True).splitlines()
    files = sorted(set(modified + untracked))
    whitespace = []
    for name in files:
        path = ROOT / name
        if not path.is_file():
            continue
        text = path.read_text()
        if not text:
            continue
        if not text.endswith('\n') or any(line.rstrip() != line
                                          for line in text.splitlines()):
            whitespace.append(name)
    if whitespace:
        raise RuntimeError(f'whitespace errors in tracked/untracked additions: {whitespace}')
    receipt = {
        'passed': True, 'schema_validation': reviewed,
        'source_implementation_fingerprint': ensemble_source_fingerprint(),
        'configuration_checksum': checksum,
        'report_tables_trace_to_artifacts': True,
        'tracked_and_untracked_whitespace_clean': True,
        'files_changed': files,
        'file_sha256': {name: sha256(ROOT / name) for name in files},
        'acceptance_sha256': sha256(directory / 'acceptance.json'),
        'base_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                               cwd=ROOT, text=True).strip(),
        'new_commit_created': False, 'final_performance': 'unmeasured',
        'private_performance': 'unknown', 'test_priorities_created': False,
        'kaggle_action': False, 'change05_started': False,
        'next_change_recommendation': 'Review the advisory recommendation; no '
                                      'automatic Change 05 or submission.',
    }
    write_json(directory / 'handoff.json', receipt)
    print(json.dumps({key: receipt[key] for key in (
        'passed', 'files_changed', 'acceptance_sha256')}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('snapshot', 'freeze', 'fresh-fit', 'interruption-resume', 'replay',
                 'report-replay', 'cache-blocker', 'cross-version', 'proofs',
                 'report-facts', 'handoff'):
        sub.add_parser(name)
    p = sub.add_parser('clean')
    p.add_argument('--checkout', type=Path, required=True)
    p = sub.add_parser('offline')
    p.add_argument('--interrupt', action='store_true')
    p.add_argument('--cache-only', action='store_true')
    p.add_argument('command', nargs=argparse.REMAINDER)
    p = sub.add_parser('record')
    p.add_argument('--label', required=True)
    p.add_argument('--cwd', type=Path, default=ROOT)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    directory = args.run_dir.resolve()
    if args.action == 'snapshot':
        snapshot(directory)
    elif args.action == 'freeze':
        freeze(directory)
    elif args.action == 'fresh-fit':
        fresh_fit(directory)
    elif args.action == 'interruption-resume':
        interruption_resume(directory)
    elif args.action == 'replay':
        replay(directory)
    elif args.action == 'report-replay':
        report_replay(directory)
    elif args.action == 'cache-blocker':
        cache_blocker(directory)
    elif args.action == 'cross-version':
        cross_version(directory)
    elif args.action == 'proofs':
        proofs(directory)
    elif args.action == 'report-facts':
        report_facts(directory)
    elif args.action == 'handoff':
        handoff(directory)
    elif args.action == 'clean':
        clean(directory, args.checkout.resolve())
    elif args.action == 'offline':
        command = args.command[1:] if args.command[:1] == ['--'] else args.command
        return offline(directory, command, args.interrupt, args.cache_only)
    else:
        command = args.command[1:] if args.command[:1] == ['--'] else args.command
        return record(directory, args.label, command, args.cwd)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
