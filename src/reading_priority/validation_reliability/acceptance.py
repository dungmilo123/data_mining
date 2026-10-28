"""Executed integration receipts and immutable evidence/preservation acceptance."""
from __future__ import annotations

import os
from pathlib import Path

from ..data import ROOT, sha256
from ..splits import fingerprint
from .config import ReliabilityError, read_json
from .io import emit, verify_inventory, verify_snapshot
from .references import verify_references
from .reproduce import command


CHECKS = {
    'unittest': ['uv', 'run', '--frozen', 'python', '-m', 'unittest', 'discover', '-s', 'tests', '-t', '.', '-v'],
    'data': ['uv', 'run', '--frozen', 'python', 'scripts/prepare_data.py', '--check'],
    'evaluator': ['uv', 'run', '--frozen', 'python', 'scripts/foundation.py', 'verify-evaluator', '--seed', '20261023', '--cases', '1000'],
}


def checks(run):
    index_path = run / 'checks/index.json'
    if index_path.exists():
        receipts = read_json(index_path)
    else:
        receipts = {'commands': {}}
        for name, argv in CHECKS.items():
            receipts['commands'][name] = command(argv, ROOT, run / f'checks/{name}.log', run,
                                                 env={**os.environ, 'UV_OFFLINE': '1'})
        emit(index_path, receipts, run)
    if set(receipts.get('commands', {})) != set(CHECKS):
        raise ReliabilityError('missing executed integration check receipts')
    for name, receipt in receipts['commands'].items():
        if (receipt['argv'] != CHECKS[name] or receipt['exit_code'] != 0
                or sha256(run / receipt['log']) != receipt['log_sha256']):
            raise ReliabilityError('integration command/log receipt drift')
    return receipts


def verify(config, protocol, run, partitions):
    executed = checks(run)
    bundle = verify_references()
    references = read_json(run / 'references.json')
    if bundle.receipt != references:
        raise ReliabilityError('accepted reference identities drifted')
    preservation = verify_inventory(read_json(run / 'preservation.json'))
    required = ['references.json', 'protocol.json', 'preservation.json', 'reliability.json', 'inner-units.json',
                'inner-results.json', 'choices.json', 'predictions/index.json', 'comparison.json', 'diagnostics.json',
                'qualification.json', 'recommendation.json', 'clean-reproduction.json', 'report.md',
                'simulation-omission.json', 'checks/index.json']
    files = {name: sha256(run / name) for name in required}
    comparison = read_json(run / 'comparison.json')
    clean = read_json(run / 'clean-reproduction.json')
    qualification = read_json(run / 'qualification.json')
    recommendation = read_json(run / 'recommendation.json')
    from ..conditional_priority.qualification import qualification_document
    expected = qualification_document(comparison, clean_replay_verified=True)
    if (qualification.get('protocol_identity') != protocol['identity']
            or qualification.get('comparison_sha256') != files['comparison.json']
            or qualification.get('clean_reproduction_sha256') != files['clean-reproduction.json']
            or any(qualification.get(key) != value for key, value in expected.items())
            or recommendation.get('protocol_identity') != protocol['identity']
            or recommendation.get('qualification_sha256') != files['qualification.json']
            or any(recommendation.get(key) != value for key, value in expected['recommendation'].items())
            or clean.get('qualification_identity') != fingerprint(expected)):
        raise ReliabilityError('qualification/recommendation identity or frozen-gate replay drift')
    if (not clean['passed'] or clean['comparison_sha256'] != files['comparison.json']
            or clean.get('report_sha256') != files['report.md'] or not clean.get('report_replay_match')
            or recommendation['outcome'] not in ('retain-incumbent', 'qualified-challenger')
            or recommendation['state'] != 'awaiting-human-review'
            or comparison['predictive_fit_count'] > 135):
        raise ReliabilityError('incomplete scientific acceptance')
    if any(p.suffix.lower() == '.csv' for p in run.rglob('*')):
        raise ReliabilityError('forbidden Change 11 submission/CSV output')
    index = read_json(run / 'predictions/index.json')
    if (index.get('identity') != fingerprint({k: v for k, v in index.items() if k != 'identity'})
            or comparison.get('prediction_identity') != index['identity']):
        raise ReliabilityError('prediction/comparison identity drift at acceptance')
    for path, digest in index['components'].items():
        if not (run / path).resolve().is_relative_to(run.resolve()) or sha256(run / path) != digest:
            raise ReliabilityError('predictive component identity drift at acceptance')
    document = {'complete': True, 'state': 'awaiting-human-review', 'protocol_identity': protocol['identity'],
                'files': files, 'partition_freeze_sha256': sha256(partitions / 'freeze.json'),
                'preservation': preservation, 'clean_reproduction': True,
                'new_final_evaluations': 0, 'encodes': 0, 'submission_created': False, 'kaggle_access': False,
                'private_performance': 'unknown', 'checks': list(executed['commands'])}
    prior_snapshots = sorted((ROOT / 'artifacts/change11').glob('repair-*/prior-evidence.json'))
    if prior_snapshots:
        document['prior_change11_preservation'] = {
            str(prior.relative_to(ROOT)): {**verify_snapshot(read_json(prior)), 'sha256': sha256(prior)}
            for prior in prior_snapshots}
    document['identity'] = fingerprint(document)
    emit(run / 'acceptance.json', document, run)
    return document
