"""Executed checks and final engineering acceptance; never claim missing proofs."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import time
from unittest.mock import patch

from ..data import ROOT, sha256
from .config import RepresentationError, read_json
from .deployment import generate
from .development import checked_execution
from .guards import cache_only
from .io import publish, source_identity, verify_inventory, write_json
from .preflight import disk_bytes
from .protocol import seal, verify_seal
from .qualification import qualify, recommend, verify_engineering
from .retry import verify_prior_evidence
from .selection import publish_equal
from .submission import validate_refusal


COMMANDS = {
    'unittest': ['uv', 'run', '--frozen', 'python', '-m', 'unittest', 'discover', '-s', 'tests', '-t', '.', '-v'],
    'isolated-worker': ['uv', 'run', '--frozen', '--project', 'runtimes/specter2', 'python', '-m', 'unittest',
                        'tests.test_representation_encoders', 'tests.test_representation_exchange',
                        'tests.test_representation_assets', '-v'],
    'data': ['uv', 'run', '--frozen', 'python', 'scripts/prepare_data.py', '--check'],
    'evaluator': ['uv', 'run', '--frozen', 'python', 'scripts/foundation.py', 'verify-evaluator',
                  '--seed', '20261023', '--cases', '1000'],
    'openspec': ['openspec', 'validate', 'scientific-embedding-selection-ablation', '--strict', '--json'],
}


def verify_checks(run):
    run = Path(run)
    index = read_json(run / 'checks/index.json')
    verify_seal(index)
    if index.get('source') != source_identity():
        raise RepresentationError('source changed since the executed acceptance checks')
    if set(index.get('commands', {})) != set(COMMANDS):
        raise RepresentationError('missing required executed check receipts')
    for name, argv in COMMANDS.items():
        receipt = index['commands'][name]
        path = run / receipt['log_path']
        if (receipt['argv'] != argv or receipt['exit_code'] != 0
                or not path.resolve().is_relative_to(run.resolve()) or not path.is_file()
                or sha256(path) != receipt['log_sha256']):
            raise RepresentationError(f'failed/falsified/missing executed check: {name}')
    return index


def checks(run):
    run = Path(run)
    checked_execution(run)
    commands = {}
    for name, argv in COMMANDS.items():
        started = time.perf_counter()
        result = subprocess.run(argv, cwd=ROOT, capture_output=True, timeout=1200)
        payload = result.stdout + result.stderr
        path = run / f'checks/{name}.log'
        publish(path, payload, run)
        receipt = {'argv': argv, 'cwd': str(ROOT), 'exit_code': result.returncode,
                   'log_path': str(path.relative_to(run)), 'log_sha256': sha256(path),
                   'wall_seconds': time.perf_counter() - started}
        match = re.search(rb'Ran (\d+) tests', payload)
        if match:
            receipt['tests_run'] = int(match.group(1))
        commands[name] = receipt
        write_json(run / f'checks/{name}.json', receipt, run)
        print(f'{name}: exit={result.returncode}', flush=True)
        if result.returncode:
            raise RepresentationError(f'acceptance command failed; inspect {path}')
    document = seal({'schema_version': 1, 'commands': commands, 'source': source_identity()})
    write_json(run / 'checks/index.json', document, run)
    engineering = evaluate(run, require_report=False)
    write_json(run / 'engineering-acceptance.json', engineering, run)
    return document


def evaluate(run, *, require_report=True):
    run = Path(run)
    receipts = verify_checks(run)
    with cache_only():
        protocol = checked_execution(run)
        qualification, recommendation = qualify(run)
        refusal = validate_refusal(run)
        # Executed refusal replay must not reach either data access or a worker.
        with patch('reading_priority.representation_inclusion.publication.load_full_data',
                   side_effect=AssertionError('unauthorized full-training access')):
            generate(run)
        previous = read_json(run / 'prior-evidence.json')
        verify_prior_evidence(previous)
        protected = verify_inventory(read_json(run / 'preservation.json'))
        diagnostics = {}
        for name in ('classification', 'representation-diagnostics', 'selection-disagreements'):
            document = read_json(run / f'{name}.json')
            verify_seal(document)
            if len(document['rows']) != 40 or any(sha256(ROOT / path) != digest
                                                   for path, digest in document['diagnostic_source'].items()):
                raise RepresentationError('incomplete or source-drifted diagnostic evidence')
            diagnostics[name] = document['identity']
        encoded = {}
        for candidate in 'BCD':
            results = [read_json(path) for path in (run / f'extraction/{candidate}').glob('attempt-*/result.json')]
            for result in results:
                verify_seal(result)
            encoded[candidate] = sum(len(report['token_lengths']) for result in results for report in result['reports'])
        scientific = protocol['scientific_protocol']
        consumption = read_json(ROOT / protocol['preflight_path']).get('corrective_retry_identity')
        choices = read_json(run / 'choices.json')
        expected_recommendation = recommend(qualification['outcomes'], choices['deployment_preference'])
        summary = {
            'all_executed_checks_passed': True,
            'main_new_inclusion_fits_120': read_json(run / 'predictions/execution.json')['fresh_fits'] == 120,
            'exact_2196_development_rows_per_candidate': encoded == dict.fromkeys('BCD', 2196),
            'clean_extraction_fit_resume_replay': verify_engineering(run),
            'one_current_outcome_per_procedure': set(qualification['outcomes']) == set('ABCD') | {'nested-selector'},
            'nested_selector_safeguard_enforced': (recommendation['recommended_representation'] is None
                                                  or qualification['outcomes']['nested-selector']['outcome'] == 'Qualified'),
            'sealed_inner_preference_applied': all(recommendation[k] == value for k, value in expected_recommendation.items()),
            'explicit_refusal_validated': refusal['passed'],
            'corrective_authority_not_transferred': bool(consumption),
            'prior_change10_evidence_unchanged': True,
            'all_change01_09_evidence_unchanged': True,
            'root_lock_unchanged': sha256(ROOT / 'uv.lock') == protected['files']['uv.lock'],
            'root_manifest_unchanged': sha256(ROOT / 'pyproject.toml') == protected['files']['pyproject.toml'],
            'main_storage_within_budget': disk_bytes([ROOT / 'artifacts/change10', ROOT / 'runtimes/specter2']) <= 8 * 1024**3,
            'zero_new_final_evaluations': refusal.get('new_final_evaluations', 0) == 0,
        }
        required = ('comparison.md', 'qualification.md', 'submission-refusal.json', 'clean-reproduction.json',
                    'resume-proof.json', 'comparison-replay.json', 'submission-validation.json')
        if require_report:
            required += ('report.md',)
        files = {name: sha256(run / name) for name in required if (run / name).is_file()}
        summary['required_reports_and_receipts_present'] = set(files) == set(required)
    if not all(summary.values()):
        raise RepresentationError(f'engineering acceptance remains incomplete: {summary}')
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, timeout=30)
    return seal({'schema_version': 1, 'complete': bool(require_report), 'passed': True,
                 'state': 'awaiting-human-review' if require_report else 'engineering-passed-awaiting-report',
                 'checks': summary, 'diagnostics': diagnostics, 'evidence_files': files,
                 'executed_checks_identity': receipts['identity'],
                 'scientific_protocol_identity': scientific['identity'],
                 'recommendation_identity': recommendation['identity'],
                 'recommended_representation': recommendation['recommended_representation'],
                 'publication_mode': 'refusal', 'source': source_identity(),
                 'source_commit': commit.stdout.strip() if commit.returncode == 0 else 'unavailable',
                 'source_is_uncommitted': True,
                 'protected_file_count': len(protected['files']),
                 'new_final_evaluations': 0, 'private_performance': 'unknown'})


def main(args):
    if not args.run:
        raise ValueError('verify requires --run')
    document = evaluate(args.run)
    publish_equal(Path(args.run) / 'acceptance.json', document, args.run)
    print(json.dumps(document, indent=2))
    return 0
