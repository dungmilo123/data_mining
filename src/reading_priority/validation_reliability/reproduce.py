"""Fresh relocated, locked-environment scientific replay and interruption proof."""
from __future__ import annotations

import os
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from ..data import ROOT, sha256
from ..splits import fingerprint
from .config import ReliabilityError, read_json
from .io import emit, publish


SCIENTIFIC_FILES = ('protocol.json', 'references.json', 'preservation.json', 'inner-units.json',
                    'inner-results.json', 'choices.json', 'reliability.json', 'simulation-omission.json',
                    'predictions/index.json', 'comparison.json', 'diagnostics.json')


def command(argv, cwd, log, run, *, env=None):
    result = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, timeout=3600)
    publish(log, result.stdout + b'\n--- stderr ---\n' + result.stderr, run)
    receipt = {'argv': list(argv), 'cwd': str(cwd), 'exit_code': result.returncode,
               'log': str(log.relative_to(run)), 'log_sha256': sha256(log)}
    try:
        receipt['result'] = json.loads(result.stdout)
    except (ValueError, UnicodeDecodeError):
        pass  # uv sync has no structured scientific result; its full log is retained.
    if result.returncode:
        raise ReliabilityError(f'command failed with exit {result.returncode}; see {log}')
    return receipt


def reproduce(config, run, partitions, workdir):
    if workdir is None:
        raise ReliabilityError('reproduce requires --workdir below /tmp/opencode')
    workdir = Path(workdir).absolute()
    if (not workdir.is_relative_to(Path('/tmp/opencode')) or workdir.exists()
            or any(p.is_symlink() for p in (workdir, *workdir.parents))):
        raise ReliabilityError('clean reproduction requires a new non-aliased /tmp/opencode directory')
    workdir.mkdir()
    for name in ('src', 'scripts', 'tests', 'experiments'):
        shutil.copytree(ROOT / name, workdir / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.venv'))
    for name in ('pyproject.toml', 'uv.lock', 'README.md', 'AGENTS.md'):
        shutil.copy2(ROOT / name, workdir / name)
    shutil.copytree(ROOT / 'datasets', workdir / 'datasets')
    def reuse_readonly(source, target):
        # Only accepted Change 01–10 reference bytes are linked, never Change 11
        # partitions, predictive caches or choices. The pipeline never writes here.
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
        return target
    for i in range(1, 11):
        name = f'artifacts/change{i:02d}'
        shutil.copytree(ROOT / name, workdir / name, copy_function=reuse_readonly,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    environment = {**os.environ, 'UV_OFFLINE': '1', 'PYTHONHASHSEED': '0',
                   'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    # Omit runtime overrides inherited from an earlier representation experiment.
    environment.pop('PYTHONPATH', None)
    commands = [command(['uv', 'sync', '--frozen', '--python', sys.executable], workdir,
                        run / 'reproduction/00-sync.log', run, env=environment)]
    clean_run = workdir / 'artifacts/change11/main-v1'
    clean_partitions = workdir / 'artifacts/change11/partitions-v1'
    stages = [('prepare', []), ('audit-shift', []), ('build-partitions', ['--stop-after', '1']),
              ('build-partitions', []), ('audit-partitions', []), ('freeze-partitions', []),
              ('fit-conditional', ['--stop-after', '1']), ('fit-conditional', []),
              ('tune-conditional', []), ('reliability', []), ('compare', []), ('diagnose', [])]
    committed_partitions, committed_models = {}, {}
    preserved_partition, preserved_models = False, False
    partition_counts, model_counts = {}, {}
    for index, (stage, flags) in enumerate(stages, 1):
        argv = ['uv', 'run', '--frozen', 'python', 'scripts/reliability.py', stage, *flags]
        commands.append(command(argv, workdir, run / f'reproduction/{index:02d}-{stage}.log', run, env=environment))
        if stage == 'build-partitions' and flags:
            committed_partitions = {str(p.relative_to(clean_partitions)): sha256(p)
                                    for p in clean_partitions.rglob('*.json') if 'outer' in p.parts or 'inner' in p.parts}
        elif stage == 'build-partitions':
            preserved_partition = bool(committed_partitions) and all(sha256(clean_partitions / p) == digest
                                                                     for p, digest in committed_partitions.items())
            partition_counts = commands[-1]['result']
        if stage == 'fit-conditional' and flags:
            committed_models = {str(p.relative_to(clean_run)): sha256(p)
                                for p in (clean_run / 'predictions/components').glob('*.json')}
        elif stage == 'fit-conditional':
            preserved_models = bool(committed_models) and all(sha256(clean_run / p) == digest
                                                              for p, digest in committed_models.items())
            model_counts = commands[-1]['result']
    matching = {}
    for name in SCIENTIFIC_FILES:
        matching[f'main/{name}'] = {'primary': sha256(run / name), 'clean': sha256(clean_run / name)}
    for path in sorted(partitions.rglob('*.json')):
        name = str(path.relative_to(partitions))
        matching[f'partitions/{name}'] = {'primary': sha256(path), 'clean': sha256(clean_partitions / name)}
    index = read_json(run / 'predictions/index.json')
    for name, digest in index['components'].items():
        matching[f'component/{name}'] = {'primary': digest, 'clean': sha256(clean_run / name)}
    equal = all(row['primary'] == row['clean'] for row in matching.values())
    from ..conditional_priority.qualification import qualification_document
    projected = qualification_document(read_json(run / 'comparison.json'), clean_replay_verified=True)
    clean_projected = qualification_document(read_json(clean_run / 'comparison.json'), clean_replay_verified=True)
    decision_equal = projected == clean_projected
    from .report import render_report
    from .guards import no_predictive_fits
    def report_projection(scientific_run, partition_run, decision):
        documents = [read_json(partition_run / name) for name in ('shift.json', 'matching.json')]
        documents += [read_json(scientific_run / name) for name in ('reliability.json', 'comparison.json', 'diagnostics.json')]
        return render_report(config, read_json(scientific_run / 'protocol.json'), *documents, decision['recommendation'])
    with no_predictive_fits():
        main_report = report_projection(run, partitions, projected)
        clean_report = report_projection(clean_run, clean_partitions, clean_projected)
    report_equal = main_report == clean_report
    counts_valid = (len(committed_partitions) == 1 and partition_counts['committed'] == 19
                    and partition_counts['reused'] == 1 and len(committed_models) == 1
                    and model_counts['committed'] == 104 and model_counts['reused'] == 1)
    publish(run / 'reproduction/clean-report.md', clean_report.encode('utf-8'), run)
    document = {'protocol_identity': read_json(run / 'protocol.json')['identity'],
                'passed': equal and decision_equal and report_equal and counts_valid and preserved_partition and preserved_models,
                'comparison_sha256': sha256(run / 'comparison.json'), 'file_comparisons': matching,
                'qualification_identity': fingerprint(projected), 'qualification_and_decision_match': decision_equal,
                'report_sha256': hashlib.sha256(clean_report.encode('utf-8')).hexdigest(),
                'report_replay_match': report_equal, 'report_predictive_fits': 0, 'report_encodes': 0,
                'commands': commands, 'fresh_environment': True, 'fresh_test_aware_predictive_fits': True,
                'copied_change11_partitions_predictions_decisions': 0, 'encodes': 0,
                'interruption': {'partition_committed': committed_partitions, 'model_committed': committed_models,
                                 'partition_bytes_preserved': preserved_partition, 'model_bytes_preserved': preserved_models,
                                 'partition_resume': partition_counts, 'model_resume': model_counts,
                                 'only_missing_work_ran': counts_valid},
                'workdir': str(workdir), 'limitations': 'same host, same lock; accepted historical assets are read-only reused'}
    if not document['passed']:
        emit(run / 'clean-reproduction-failure.json', document, run)
        raise ReliabilityError('fresh clean reproduction differed; inspect clean-reproduction-failure.json')
    emit(run / 'clean-reproduction.json', document, run)
    return {'state': 'clean-reproduction-passed', 'compared_files': len(matching),
            'qualification_identity': document['qualification_identity']}
