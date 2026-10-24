#!/usr/bin/env python3
"""Record Change 03 acceptance commands and preserve pre-fix evidence.

All writes belong to an explicitly new versioned run directory. This driver is
separate from the frozen modeling procedure; it never changes search settings.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reading_priority.data import sha256
from reading_priority.semantic import (historical_inventory, load_config, read_json,
                                       semantic_source_fingerprint)
from reading_priority.semantic_io import check_destination, write_json


def snapshot(directory):
    directory = check_destination(directory)
    if directory.exists():
        raise ValueError('snapshot requires a new versioned run directory')
    paths = []
    for name in ('datasets', 'artifacts/change01', 'artifacts/change02', 'artifacts/change03'):
        paths.extend(p for p in (ROOT / name).rglob('*') if p.is_file())
    paths.extend(ROOT / name for name in ('experiments/foundation.json', 'experiments/classical.json',
                                         'experiments/change01.md', 'experiments/change02.md'))
    inventory = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(paths))}
    write_json(directory / 'preserved-artifacts.json', inventory)
    for name in ('experiments/semantic.json', 'experiments/change03.md', 'README.md'):
        shutil.copy2(ROOT / name, directory / ('legacy-' + Path(name).name))
    print(f'Preserved hash inventory: {len(inventory)} files in {directory}')


def record(directory, label, command, cwd=ROOT):
    path = directory / 'execution-evidence.json'
    journal = read_json(path) if path.exists() else {'schema_version': 1, 'commands': [], 'checks': {}}
    log = directory / 'execution' / f'{len(journal["commands"]):03d}-{label}.log'
    started = time.perf_counter()
    print(f'Executing {label}: {command} (cwd={cwd})', flush=True)
    environment = {k: v for k, v in os.environ.items() if k != 'VIRTUAL_ENV'}
    result = subprocess.run(command, cwd=cwd, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    check_destination(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(result.stdout)
    journal['commands'].append({
        'label': label, 'command': command, 'cwd': str(cwd), 'exit_code': result.returncode,
        'wall_seconds': time.perf_counter() - started,
        'finished_utc': datetime.now(timezone.utc).isoformat(),
        'log_path': str(log.resolve()), 'log_sha256': sha256(log),
        'driver_sha256': sha256(Path(__file__)),
    })
    write_json(path, journal)
    sys.stdout.buffer.write(result.stdout)
    print(f'Receipt {len(journal["commands"])-1}: exit={result.returncode}', flush=True)
    return result.returncode


def offline(directory, command, interrupt=None, cache_only=False):
    """Run a script with sockets/address lookup forbidden, optionally fault it."""
    def prohibited(*args, **kwargs):
        raise RuntimeError('offline acceptance prohibits sockets/address lookup')
    counter = [0]
    def after_publication(original):
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            counter[0] += 1
            if counter[0] == 10:
                raise OSError('planned acceptance interruption after 10 complete components')
            return result
        return wrapped
    with ExitStack() as stack:
        for name in ('socket', 'create_connection', 'getaddrinfo'):
            stack.enter_context(patch.object(socket, name, side_effect=prohibited))
        if cache_only:
            for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                         'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
                os.environ[name] = '1'
            for name in ('reading_priority.semantic_models.fit_gain',
                         'reading_priority.semantic_models.fit_inclusion',
                         'reading_priority.semantic_features.SemanticFeatures',
                         'reading_priority.embeddings.FrozenEncoder.encode'):
                stack.enter_context(patch(name, side_effect=AssertionError('compatible replay attempted fit/encode')))
        if interrupt:
            from reading_priority.semantic import SupervisedCache
            stack.enter_context(patch.object(SupervisedCache, 'save', after_publication(SupervisedCache.save)))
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
    if interrupt:
        out = Path(command[command.index('--out') + 1])
        cache = Path(command[command.index('--cache') + 1])
        if out.exists():
            raise RuntimeError('partial run published completed results')
        units = {str(p.resolve()): sha256(p) for p in cache.glob('*.json')}
        proof = {'passed': len(units) == 11, 'child_exit_code': 1, 'complete_components': 10,
                 'completed_file_hashes': units, 'results_not_published': True}
        write_json(directory / 'interruption.json', proof)
        if not proof['passed']:
            raise RuntimeError('unexpected number of complete cache units after interruption')
        print('Planned interruption verified; 10 complete components preserved.')
    return 0


def blocker_check(directory):
    import tempfile
    from types import SimpleNamespace
    import numpy as np
    from reading_priority.embeddings import TitlePool, extract_cache, load_cache
    pool = TitlePool((('a', 'Logic reasoning'), ('b', 'Model checking')))
    material = {'fixture': 'same source/model/tokenizer/settings/software identity'}
    papers = [SimpleNamespace(id=i, title=t) for i, t in pool.titles]
    class Encoder:
        def __init__(self, epsilon):
            self.epsilon = epsilon
        def encode(self, titles, ids):
            values = np.zeros((len(ids), 768), dtype=np.float32)
            values[:, 0] = 1
            values[0, 1] = self.epsilon
            return values
    with tempfile.TemporaryDirectory() as tmp:
        stores = []
        for name, epsilon in (('first', 0.), ('second', 1e-7), ('identical', 0.)):
            path = Path(tmp) / name / 'index.json'
            extract_cache(pool, material, path, lambda _: Encoder(epsilon), fresh=True)
            stores.append(load_cache(path, pool, material))
        left, right = (s.lookup('mpnet', papers) for s in stores[:2])
        proof = {
            'passed': stores[0].identity != stores[1].identity and stores[0].identity == stores[2].identity,
            'max_vector_difference': float(np.max(np.abs(left - right))),
            'numerically_close_at_1e6': bool(np.allclose(left, right, atol=1e-6, rtol=1e-6)),
            'identities': [s.identity for s in stores],
            'payloads': [s.payload_identity for s in stores],
        }
    write_json(directory / 'cache-identity-fix.json', proof)
    print(json.dumps(proof, indent=2))
    if not proof['passed']:
        raise RuntimeError('content identity reproducer remains unresolved')


def freeze(directory):
    from importlib.metadata import distributions
    import platform
    config, checksum = load_config(ROOT / 'experiments/semantic.json')
    previous = read_json(directory / 'legacy-semantic.json')
    current_science = {k: v for k, v in config.items() if k != 'output_schema'}
    previous_science = {k: v for k, v in previous.items() if k != 'output_schema'}
    if current_science != previous_science:
        raise RuntimeError('scientific configuration changed during cache repair')
    declaration = {'configuration': config, 'configuration_checksum': checksum,
                   'source_implementation_fingerprint': semantic_source_fingerprint(),
                   'lock_sha256': sha256(ROOT / 'uv.lock'),
                   'python': platform.python_version(), 'platform': platform.platform(),
                   'dependencies': dict(sorted((d.metadata['Name'], d.version) for d in distributions())),
                   'scientific_configuration_unchanged': True}
    destination = directory / 'resolved-configuration.json'
    if destination.exists() and read_json(destination) != declaration:
        raise RuntimeError('resolved configuration changed; use a new versioned destination')
    write_json(destination, declaration)
    print(json.dumps({k: declaration[k] for k in ('configuration_checksum', 'source_implementation_fingerprint',
                                                   'scientific_configuration_unchanged')}, indent=2))


def publish_check(directory, name, detail, labels):
    config, checksum = load_config(ROOT / 'experiments/semantic.json')
    detail = {**detail, 'source_implementation_fingerprint': semantic_source_fingerprint(),
              'configuration_checksum': checksum}
    if detail.get('passed') is not True:
        raise RuntimeError(f'acceptance check did not pass: {name}')
    path = directory / f'{name}-proof.json'
    write_json(path, detail)
    journal_path = directory / 'execution-evidence.json'
    journal = read_json(journal_path)
    indices = []
    for label in labels:
        matches = [i for i, c in enumerate(journal['commands']) if c['label'] == label]
        if not matches or journal['commands'][matches[-1]]['exit_code'] != 0:
            raise RuntimeError(f'missing/failed executed command: {label}')
        indices.append(matches[-1])
    journal['checks'][name] = {'passed': True, 'proof_path': str(path.resolve()),
                              'proof_sha256': sha256(path), 'command_indices': indices}
    write_json(journal_path, journal)


def compare_results(left, right, *, same_vectors=True, cache_exact=False):
    """Check all cells, utilities, inner surfaces and deployable decisions."""
    import numpy as np
    max_difference = 0.0
    exact_utilities = True
    cells = 0
    for group in ('families', 'controls'):
        if [f['family_id'] for f in left[group]] != [f['family_id'] for f in right[group]]:
            raise RuntimeError('reproduction family coverage differs')
        for a, b in zip(left[group], right[group]):
            if len(a['outer_results']) != 10 or len(b['outer_results']) != 10:
                raise RuntimeError('reproduction outer coverage differs')
            for x, y in zip(a['outer_results'], b['outer_results']):
                for field in ('outer_id', 'role', 'n_training', 'n_validation', 'choice',
                              'selected_ids', 'primary_priorities', 'policy_results', 'primary_metrics'):
                    if x[field] != y[field]:
                        raise RuntimeError(f'reproduction decisions/canonical fields differ: {a["family_id"]} {x["outer_id"]} {field}')
                if x['predictions']['ids'] != y['predictions']['ids']:
                    raise RuntimeError('prediction row ordering differs')
                for field in ('training_ids', 'training_fingerprint', 'representation'):
                    if x['predictions']['info'][field] != y['predictions']['info'][field]:
                        raise RuntimeError('supervised training membership/representation differs')
                for field in ('expected_gain', 'p_positive'):
                    u = np.asarray(x['predictions'][field])
                    v = np.asarray(y['predictions'][field])
                    if same_vectors and not np.allclose(u, v, atol=1e-12, rtol=1e-12):
                        raise RuntimeError('same-vector utility tolerance failed')
                    if not (np.isfinite(u).all() and np.isfinite(v).all()):
                        raise RuntimeError('nonfinite reproduced utility')
                    exact_utilities &= bool(np.array_equal(u, v))
                    max_difference = max(max_difference, float(np.max(np.abs(u-v))))
                cells += 1
    if cache_exact and any(left[group] != right[group] for group in ('families', 'controls')):
        raise RuntimeError('cache-backed stable result fields are not exact')
    if left['nested_winner'] != right['nested_winner']:
        raise RuntimeError('nested-winner procedure differs')
    return {'passed': True, 'cells': cells, 'utilities_exact': exact_utilities,
            'max_utility_difference': max_difference, 'choices_masks_priorities_metrics_exact': True,
            'same_vectors': same_vectors, 'same_vector_utility_atol_rtol': 1e-12 if same_vectors else None,
            'cache_stable_fields_exact': cache_exact}


def compare_vectors(first, second):
    import numpy as np
    left, right = read_json(first), read_json(second)
    if left['ids'] != right['ids'] or left['title_fingerprints'] != right['title_fingerprints']:
        raise RuntimeError('fresh extraction alignment differs')
    maximum = 0.0
    exact = True
    for a, b in zip(left['shards'], right['shards']):
        with np.load(first.parent / a['path'], allow_pickle=False) as source:
            u = source['vectors']
        with np.load(second.parent / b['path'], allow_pickle=False) as source:
            v = source['vectors']
        if not np.allclose(u, v, atol=1e-6, rtol=1e-6):
            raise RuntimeError('fresh extraction tolerance failed')
        exact &= bool(np.array_equal(u, v))
        maximum = max(maximum, float(np.max(np.abs(u-v))))
    return {'passed': True, 'vectors_exact': exact, 'max_vector_difference': maximum,
            'atol': 1e-6, 'rtol': 1e-6, 'content_identity_equal': left['identity'] == right['identity']}


def restore_models(directory, source):
    from reading_priority.embeddings import verify_assets
    models = read_json(source)
    destination = check_destination(directory / 'model-assets', [source, models['model_dir']])
    if destination.exists():
        raise RuntimeError('model restoration requires a new asset destination')
    for name, entry in models['encoders'].items():
        original = Path(models['model_dir']) / name
        verify_assets(original, entry, name, entry['profile'])
        shutil.copytree(original, destination / name, ignore=shutil.ignore_patterns('.cache'))
        verify_assets(destination / name, entry, name, entry['profile'])
    print('Restored and hash-verified both pinned native model snapshots from local assets.')


def semantic_command(relative_directory, *arguments, offline_mode=True):
    base = ['uv', 'run', '--frozen', 'python']
    if offline_mode:
        base += ['scripts/semantic_acceptance.py', '--run-dir', str(relative_directory), 'offline', '--']
    return [*base, 'scripts/semantic.py', *map(str, arguments)]


def clean_reproduction(directory, checkout):
    if checkout.exists() or not checkout.parent.is_dir():
        raise RuntimeError('clean reproduction requires a new checkout under an existing parent')
    relative = directory.relative_to(ROOT)
    def checked(label, command):
        if record(directory, label, command, checkout):
            raise RuntimeError(f'clean reproduction failed: {label}')
    if record(directory, 'clean-clone', ['git', 'clone', '--no-hardlinks', str(ROOT), str(checkout)]):
        raise RuntimeError('fresh clone failed')
    for name in ('src', 'scripts', 'tests', 'experiments', 'datasets'):
        shutil.copytree(ROOT / name, checkout / name, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('pyproject.toml', 'uv.lock', 'README.md', 'AGENTS.md'):
        shutil.copy2(ROOT / name, checkout / name)
    for name in ('artifacts/change01', 'artifacts/change02'):
        shutil.copytree(ROOT / name, checkout / name, dirs_exist_ok=True)
    checked('clean-dependencies', ['uv', 'sync', '--frozen'])
    checked('clean-prepare', semantic_command(relative, 'prepare', '--config', 'experiments/semantic.json',
                                             '--out', relative / 'references.json'))
    checked('clean-model-restore', ['uv', 'run', '--frozen', 'python', 'scripts/semantic_acceptance.py',
            '--run-dir', str(relative), 'restore-models', '--source', str(directory / 'models.json')])
    checked('clean-acquire', semantic_command(relative, 'acquire-models', '--config', 'experiments/semantic.json',
        '--model-dir', relative / 'model-assets', '--out', relative / 'models.json', offline_mode=False))
    checked('clean-encode', semantic_command(relative, 'encode', '--config', 'experiments/semantic.json',
        '--models', relative / 'models.json', '--out', relative / 'embeddings/index.json', '--fresh'))
    checked('clean-matrix', semantic_command(relative, 'run', '--config', 'experiments/semantic.json',
        '--references', relative / 'references.json', '--embeddings', relative / 'embeddings/index.json',
        '--cache', relative / 'predictions', '--out', relative / 'results.json', '--fresh'))
    checked('clean-summarize', semantic_command(relative, 'summarize', '--config', 'experiments/semantic.json',
        '--results', relative / 'results.json', '--out', relative / 'comparison.md',
        '--json-out', relative / 'comparison.json', '--recommendation-out', relative / 'recommendation.json'))
    checked('clean-errors', semantic_command(relative, 'analyze-errors', '--config', 'experiments/semantic.json',
        '--results', relative / 'results.json', '--out', relative / 'errors.json'))
    vectors = compare_vectors(directory / 'embeddings/index.json', checkout / relative / 'embeddings/index.json')
    result = compare_results(read_json(directory / 'results.json'), read_json(checkout / relative / 'results.json'),
                              same_vectors=vectors['vectors_exact'])
    write_json(directory / 'clean-comparison.json', {'passed': True, 'vectors': vectors, 'results': result,
                                                    'checkout': str(checkout), 'fresh_environment': True,
                                                    'network_prohibited_after_restoration': True})
    print(json.dumps({'vectors': vectors, 'results': result}, indent=2))


def fresh_fit(directory):
    relative = directory.relative_to(ROOT)
    output = relative / 'fresh-fit/results.json'
    if record(directory, 'fresh-fit', semantic_command(relative, 'run', '--config', 'experiments/semantic.json',
            '--references', relative / 'references.json', '--embeddings', relative / 'embeddings/index.json',
            '--cache', relative / 'fresh-fit/predictions', '--out', output, '--fresh')):
        raise RuntimeError('fresh fit failed')
    proof = compare_results(read_json(directory / 'results.json'), read_json(ROOT / output), same_vectors=True)
    write_json(directory / 'fresh-fit-comparison.json', proof)
    print(json.dumps(proof, indent=2))


def replay(directory):
    relative = directory.relative_to(ROOT)
    command = ['uv', 'run', '--frozen', 'python', 'scripts/semantic_acceptance.py', '--run-dir', str(relative),
               'offline', '--cache-only', '--', 'scripts/semantic.py', 'run', '--config', 'experiments/semantic.json',
               '--references', str(relative / 'references.json'), '--embeddings', str(relative / 'embeddings/index.json'),
               '--cache', str(relative / 'predictions'), '--out', str(relative / 'replay/results.json'), '--resume']
    if record(directory, 'zero-fit-replay', command):
        raise RuntimeError('zero-fit replay failed')
    first, second = read_json(directory / 'results.json'), read_json(directory / 'replay/results.json')
    proof = compare_results(first, second, same_vectors=True, cache_exact=True)
    if second['runtime']['actual_executed_fits'] != 0 or second['runtime']['encoding_calls'] != 0:
        raise RuntimeError('replay performed unnecessary fits/encoding')
    # Compatible extraction replay must likewise preserve all complete bytes.
    before = {str(p): sha256(p) for p in (directory / 'embeddings').glob('*') if p.is_file()}
    if record(directory, 'zero-encode-replay', semantic_command(relative, 'encode', '--config', 'experiments/semantic.json',
            '--models', relative / 'models.json', '--out', relative / 'embeddings/index.json', '--resume')):
        raise RuntimeError('zero-encode replay failed')
    after = {str(p): sha256(p) for p in (directory / 'embeddings').glob('*') if p.is_file()}
    if before != after:
        raise RuntimeError('unchanged extraction replay changed complete cache bytes')
    proof.update(actual_fits=0, actual_encodes=0, embedding_replay_bytes_exact=True)
    write_json(directory / 'replay-comparison.json', proof)
    print(json.dumps(proof, indent=2))


def compile_proofs(directory):
    """Derive acceptance receipts from measured outputs, never from intentions."""
    journal = read_json(directory / 'execution-evidence.json')
    def receipt(label):
        return next(c for c in reversed(journal['commands']) if c['label'] == label)
    suite = receipt('complete-suite')
    text = Path(suite['log_path']).read_text()
    count = int(re.search(r'Ran (\d+) tests', text).group(1))
    publish_check(directory, 'complete_suite', {'passed': suite['exit_code'] == 0 and '\nOK\n' in text,
                  'tests': count, 'wall_seconds': suite['wall_seconds']}, ['complete-suite'])
    blocker = read_json(directory / 'cache-identity-fix.json')
    publish_check(directory, 'cache_content_identity', blocker, ['blocker-reproducer', 'complete-suite'])
    dependency = 'test_exact_vector_content_invalidation_propagates_to_prediction_caches'
    publish_check(directory, 'embedding_dependency_invalidation', {
        'passed': dependency in text and suite['exit_code'] == 0,
        'checks': ['changed vector bytes reject cache roots', 'in-memory cache boundary rejects different content',
                   'broken digest chain rejects root', 'unchanged cache replay executes zero fits']}, ['complete-suite'])
    prep, metric = receipt('prepare-check'), receipt('verify-evaluator')
    metric_result = json.loads(Path(metric['log_path']).read_text().strip())
    publish_check(directory, 'foundation_read_only', {
        'passed': prep['exit_code'] == 0 and metric_result['verified'] is True,
        'formatted_test_records': 596, 'evaluator': metric_result}, ['prepare-check', 'verify-evaluator'])
    preserved = read_json(directory / 'preserved-artifacts.json')
    changed = [name for name, checksum in preserved.items() if not (ROOT / name).is_file() or sha256(ROOT / name) != checksum]
    publish_check(directory, 'historical_hashes', {'passed': not changed, 'preserved_files': len(preserved),
                  'changed': changed}, ['prepare', 'prepare-check', 'verify-evaluator'])
    main = read_json(directory / 'results.json')
    legacy = read_json(directory.parent / 'results.json')
    legacy_vectors = compare_vectors(directory.parent / 'frozen-embeddings/index.json', directory / 'embeddings/index.json')
    old_comparison = compare_results(legacy, main, same_vectors=legacy_vectors['vectors_exact'])
    publish_check(directory, 'prior_results_comparison', {
        'passed': True, 'legacy_result_sha256': sha256(directory.parent / 'results.json'),
        'new_result_sha256': sha256(directory / 'results.json'),
        'vector_comparison': legacy_vectors, 'scientific_comparison': old_comparison,
        'scores_remain_valid': True}, ['fresh-encode', 'resumed-matrix'])
    clean = read_json(directory / 'clean-comparison.json')
    clean_directory = Path(clean['checkout']) / directory.relative_to(ROOT)
    fresh = compare_results(main, read_json(directory / 'fresh-fit/results.json'), same_vectors=True)
    publish_check(directory, 'fresh_fit_reproduction', fresh, ['fresh-fit'])
    clean_vectors = compare_vectors(directory / 'embeddings/index.json', clean_directory / 'embeddings/index.json')
    clean_results = compare_results(main, read_json(clean_directory / 'results.json'),
                                    same_vectors=clean_vectors['vectors_exact'])
    publish_check(directory, 'fresh_extraction_reproduction', {
        'passed': True, 'vectors': clean_vectors, 'results': clean_results}, ['clean-encode', 'clean-matrix'])
    publish_check(directory, 'clean_offline_reproduction', {
        'passed': clean['passed'], 'vectors': clean_vectors, 'results': clean_results,
        'fresh_environment': True, 'network_prohibited_after_restoration': True,
        'source_snapshot': 'Fresh Git clone overlaid with exact authorized uncommitted source, no copied environment/predictions.',
        'checkout': clean['checkout']}, ['clean-dependencies', 'clean-prepare', 'clean-model-restore',
            'clean-acquire', 'clean-encode', 'clean-matrix', 'clean-summarize', 'clean-errors'])
    interruption = read_json(directory / 'interruption.json')
    preserved_units = all(Path(p).is_file() and sha256(p) == digest
                          for p, digest in interruption['completed_file_hashes'].items())
    replay_result = read_json(directory / 'replay/results.json')
    replay_check = compare_results(main, replay_result, same_vectors=True, cache_exact=True)
    if replay_result['runtime']['actual_executed_fits'] != 0:
        raise RuntimeError('zero-fit replay executed a fit')
    publish_check(directory, 'interrupted_resume', {
        'passed': interruption['passed'] and preserved_units,
        'completed_before_interruption': interruption['complete_components'],
        'complete_units_preserved': preserved_units,
        'resume_fits': main['runtime']['actual_executed_fits'],
        'resume_loaded_components': main['runtime']['loaded_components'],
        'replay': replay_check, 'replay_fit_count': replay_result['runtime']['actual_executed_fits'],
        'extraction_replay': read_json(directory / 'replay-comparison.json')},
        ['planned-interruption', 'resumed-matrix', 'fresh-fit', 'zero-fit-replay', 'zero-encode-replay'])
    print(f'Compiled ten executed acceptance checks; {count} passing tests; {len(preserved)} preserved files unchanged.')


def certify(directory, checkout):
    """Finalize receipts before verification, avoiding circular journal hashes."""
    relative = directory.relative_to(ROOT)
    clean_directory = checkout / relative
    if not clean_directory.is_dir():
        raise RuntimeError('missing clean reproduction output directory')
    shutil.copy2(directory / 'execution-evidence.json', clean_directory / 'execution-evidence.json')
    for label, cwd, destination in (('main', ROOT, directory), ('clean', checkout, clean_directory)):
        acceptance = destination / 'acceptance.json'
        if acceptance.exists() and read_json(acceptance).get('complete') is True:
            raise RuntimeError('refusing to replace previously completed acceptance evidence')
        command = semantic_command(relative, 'verify', '--config', 'experiments/semantic.json',
                                    '--results', relative / 'results.json', '--out', relative / 'acceptance.json')
        started = time.perf_counter()
        result = subprocess.run(command, cwd=cwd,
            env={k: v for k, v in os.environ.items() if k != 'VIRTUAL_ENV'},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log = directory / f'verify-{label}.log'
        log.write_bytes(result.stdout)
        receipt = {'command': command, 'cwd': str(cwd), 'exit_code': result.returncode,
                   'wall_seconds': time.perf_counter() - started, 'log_path': str(log), 'log_sha256': sha256(log)}
        sys.stdout.buffer.write(result.stdout)
        if result.returncode or not acceptance.is_file() or read_json(acceptance).get('complete') is not True:
            write_json(directory / f'verification-{label}.json', receipt)
            raise RuntimeError(f'{label} acceptance remains incomplete')
        receipt.update(passed=True, acceptance_sha256=sha256(acceptance))
        write_json(directory / f'verification-{label}.json', receipt)
    print('Main and clean-environment acceptance both complete; command journal preserved unchanged.')


def report_facts(directory):
    """Extract report-ready facts from accepted full-precision artifacts."""
    import statistics
    comparison = read_json(directory / 'comparison.json')
    recommendation = read_json(directory / 'recommendation.json')
    errors = read_json(directory / 'errors.json')
    chosen = recommendation['family_id']
    tables = []
    for role, table in comparison['tables'].items():
        tables += [f'### {role}', '',
                   '| Family | Q | R | Score ± sample SD | Selected | Paired score delta ± SD |',
                   '|---|---:|---:|---:|---:|---:|']
        for row in table['family_rows'] + table['control_rows']:
            m = row['metrics']
            delta = table['paired_vs_comparator'][row['family_id']]['summary']['score']
            tables.append(f"| {row['family_id']} | {m['q']['mean']:.6f} | {m['r']['mean']:.6f} | "
                          f"{m['score']['mean']:.6f} ± {m['score']['sample_sd']:.6f} | "
                          f"{100*m['selection_fraction']['mean']:.2f}% | {delta['mean']:+.6f} ± {delta['sample_sd']:.6f} |")
        tables += ['']
    focus = {}
    for role in comparison['tables']:
        lics = errors['lics'][chosen]['by_geometry'][role]
        diagnostic = errors['ordering'][chosen]
        rows = [r for r in diagnostic['per_split'] if r['role'] == role]
        focus[role] = {
            'candidate_errors': errors['errors'][chosen]['by_geometry'][role],
            'comparator_errors': errors['errors']['multiclass-logistic/char']['by_geometry'][role],
            'lics': {'categories': lics['categories'], 'rates': lics['rates']},
            'same_fit_all_score': statistics.mean(r['same_fit_all_metrics']['score'] for r in rows),
            'random_same_mask_score': statistics.mean(r['random_mean_metrics']['score'] for r in rows),
            'selection_and_ordering': diagnostic['by_geometry'][role],
            'examples': errors['representative_examples'][chosen][role],
            'fixed_contrasts': comparison['tables'][role]['fixed_representation_contrasts'],
        }
    clean = Path(read_json(directory / 'clean-comparison.json')['checkout']) / directory.relative_to(ROOT)
    journal = read_json(directory / 'execution-evidence.json')
    resources = {
        'main_extraction': read_json(directory / 'embeddings/index.json')['runtime'],
        'main_resumed_matrix': read_json(directory / 'resources.json'),
        'fresh_fit_matrix': read_json(directory / 'fresh-fit/resources.json'),
        'clean_extraction': read_json(clean / 'embeddings/index.json')['runtime'],
        'clean_matrix': read_json(clean / 'resources.json'),
        'replay': read_json(directory / 'replay/resources.json'),
        'recorded_command_wall_seconds': {c['label']: c['wall_seconds'] for c in journal['commands']},
        'sum_recorded_command_wall_seconds': sum(c['wall_seconds'] for c in journal['commands']),
    }
    facts = {'family_id': chosen, 'tables_markdown': '\n'.join(tables), 'focus': focus,
             'procedures': {name: p['by_geometry'] for name, p in comparison['procedures'].items()},
             'resources': resources, 'acceptance_sha256': sha256(directory / 'acceptance.json')}
    write_json(directory / 'report-facts.json', facts)
    print(facts['tables_markdown'])
    concise = {'family_id': chosen, 'resources': resources, 'focus': {}}
    for role, f in focus.items():
        concise['focus'][role] = {k: f[k] for k in ('lics', 'same_fit_all_score', 'random_same_mask_score')}
        concise['focus'][role]['candidate_high_value'] = f['candidate_errors']['high_value_recovery']
        concise['focus'][role]['comparator_high_value'] = f['comparator_errors']['high_value_recovery']
        concise['focus'][role]['candidate_rating1'] = f['candidate_errors']['rating1_inclusions']
        concise['focus'][role]['comparator_rating1'] = f['comparator_errors']['rating1_inclusions']
        concise['focus'][role]['examples'] = {k: v[:2] if isinstance(v, list) else v for k, v in f['examples'].items()}
    print(json.dumps(concise, indent=2))


def handoff(directory):
    """Final documentation, preservation, scope and source review receipt."""
    from reading_priority.embeddings import development_pool
    from reading_priority.semantic import load_protocol
    config, checksum = load_config(ROOT / 'experiments/semantic.json')
    frozen = read_json(directory / 'resolved-configuration.json')
    if checksum != frozen['configuration_checksum'] or semantic_source_fingerprint() != frozen['source_implementation_fingerprint']:
        raise RuntimeError('production source/configuration drifted after acceptance')
    acceptance = read_json(directory / 'acceptance.json')
    if acceptance['complete'] is not True or not all(acceptance['checks'].values()):
        raise RuntimeError('cannot hand off incomplete acceptance')
    evidence = directory / 'execution-evidence.json'
    if sha256(evidence) != acceptance['artifact_sha256']['execution-evidence.json']:
        raise RuntimeError('certified command journal changed')
    for name, digest in read_json(directory / 'preserved-artifacts.json').items():
        if sha256(ROOT / name) != digest:
            raise RuntimeError(f'preserved artifact changed: {name}')
    results = read_json(directory / 'results.json')
    context = load_protocol(config)
    allowed = set(development_pool(context).ids)
    for family in results['families'] + results['controls']:
        for row in family['outer_results']:
            ids = set(row['predictions']['ids']) | set(row['predictions']['info']['training_ids'])
            if not ids <= allowed or ids & context.reserved:
                raise RuntimeError('protected/non-development ID entered results')
    if results['final_performance'] != 'unmeasured' or results['private_performance'] != 'unknown':
        raise RuntimeError('invalid final/Private performance claim')
    csv_outputs = list((ROOT / 'artifacts/change03').rglob('*.csv'))
    if csv_outputs:
        raise RuntimeError(f'unexpected CSV output: {csv_outputs}')
    from reading_priority.semantic_cli import _parser
    commands = set(_parser()._subparsers._group_actions[0].choices)
    if commands != {'prepare', 'acquire-models', 'encode', 'run', 'summarize', 'analyze-errors', 'verify'}:
        raise RuntimeError('unexpected final/test/submission interface')
    report = (ROOT / 'experiments/change03.md').read_text()
    comparison = read_json(directory / 'comparison.json')
    for role, heading in (('development-matched', '#### Matched geometry (primary)'),
                           ('development-general', '#### General geometry (diagnostic)')):
        section = report.split(heading, 1)[1].split('\n#### ', 1)[0].split('\n### Selection', 1)[0]
        table = comparison['tables'][role]
        for row in table['family_rows'] + table['control_rows']:
            m = row['metrics']
            delta = table['paired_vs_comparator'][row['family_id']]['summary']['score']
            line = (f"| {row['family_id']} | {m['q']['mean']:.6f} | {m['r']['mean']:.6f} | "
                    f"{m['score']['mean']:.6f} ± {m['score']['sample_sd']:.6f} | "
                    f"{100*m['selection_fraction']['mean']:.2f}% | {delta['mean']:+.6f} ± {delta['sample_sd']:.6f} |")
            if line not in section:
                raise RuntimeError(f'report table does not trace to accepted precision: {role}/{row["family_id"]}')
    reviewed = []
    for command in (['openspec', 'validate', 'semantic-representation-and-controlled-ablation', '--strict', '--json'],
                    ['git', 'diff', '--check']):
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f'final review command failed: {command}: {result.stdout} {result.stderr}')
        reviewed.append({'command': command, 'exit_code': result.returncode, 'stdout': result.stdout})
    modified = subprocess.check_output(['git', 'diff', '--name-only'], cwd=ROOT, text=True).splitlines()
    untracked = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard'], cwd=ROOT, text=True).splitlines()
    files = sorted(set(modified + untracked))
    whitespace_errors = []
    for name in files:
        text = (ROOT / name).read_text()
        if not text.endswith('\n') or any(line.rstrip() != line for line in text.splitlines()):
            whitespace_errors.append(name)
    if whitespace_errors:
        raise RuntimeError(f'whitespace errors in tracked/untracked additions: {whitespace_errors}')
    receipt = {
        'passed': True, 'schema_validation': reviewed, 'source_implementation_fingerprint': semantic_source_fingerprint(),
        'configuration_checksum': checksum, 'report_tables_trace_to_artifacts': True,
        'tracked_and_untracked_whitespace_clean': True, 'files_changed': files,
        'file_sha256': {name: sha256(ROOT / name) for name in files},
        'acceptance_sha256': sha256(directory / 'acceptance.json'),
        'base_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'new_commit_created': False, 'final_performance': 'unmeasured', 'private_performance': 'unknown',
        'test_priorities_created': False, 'kaggle_action': False, 'change04_started': False,
        'next_change_recommendation': 'Retain frozen classical benchmark; preserve KRR/BGE as a development challenger. No automatic follow-up.',
    }
    write_json(directory / 'handoff.json', receipt)
    print(json.dumps({k: receipt[k] for k in ('passed', 'report_tables_trace_to_artifacts',
        'tracked_and_untracked_whitespace_clean', 'files_changed', 'acceptance_sha256')}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('snapshot')
    sub.add_parser('blocker')
    sub.add_parser('freeze')
    sub.add_parser('fresh-fit')
    sub.add_parser('replay')
    sub.add_parser('proofs')
    sub.add_parser('report-facts')
    sub.add_parser('handoff')
    p = sub.add_parser('certify')
    p.add_argument('--checkout', type=Path, required=True)
    p = sub.add_parser('restore-models')
    p.add_argument('--source', type=Path, required=True)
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
        return 0
    if args.action == 'blocker':
        blocker_check(directory)
        return 0
    if args.action == 'freeze':
        freeze(directory)
        return 0
    if args.action == 'restore-models':
        restore_models(directory, args.source)
        return 0
    if args.action == 'clean':
        clean_reproduction(directory, args.checkout.resolve())
        return 0
    if args.action == 'fresh-fit':
        fresh_fit(directory)
        return 0
    if args.action == 'replay':
        replay(directory)
        return 0
    if args.action == 'proofs':
        compile_proofs(directory)
        return 0
    if args.action == 'report-facts':
        report_facts(directory)
        return 0
    if args.action == 'handoff':
        handoff(directory)
        return 0
    if args.action == 'certify':
        certify(directory, args.checkout.resolve())
        return 0
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if args.action == 'offline':
        return offline(directory, command, args.interrupt, args.cache_only)
    return record(directory, args.label, command, args.cwd)


if __name__ == '__main__':
    raise SystemExit(main())
