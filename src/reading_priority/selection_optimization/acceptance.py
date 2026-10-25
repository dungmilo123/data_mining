"""Acceptance requires executed current-source proofs, not just output existence."""
from __future__ import annotations

from pathlib import Path

from ..data import ROOT, sha256
from .checks import COMMANDS
from .config import SelectionError
from .io import read_json, source_identity, verify_inventory, write_json
from .references import JOURNAL_HASH
from .submission import validate_submissions


def proof_checks(run, source):
    run = Path(run)
    result = {}
    for name in ('clean-reproduction.json', 'checks/index.json'):
        path = run / name
        if not path.is_file():
            result[name] = False
            continue
        document = read_json(path)
        passed = document.get('passed') is True and document.get('source') == source
        if name == 'checks/index.json':
            passed &= [r['argv'] for r in document.get('commands', [])] == COMMANDS
        else:
            passed &= document.get('new_final_evaluations') == 0
            required = {'candidate_versions', 'csv:incumbent-v1', 'deployment',
                        'fresh_extraction', 'fresh_two_heads', 'inner_choices',
                        'integration_proofs', 'paired_results', 'qualification',
                        'utilities', 'validation:incumbent-v1', 'vector_content'}
            passed &= required <= set(document.get('checks', {}))
            passed &= all(document.get('checks', {}).values())
            commands = document.get('commands', [])
            passed &= len(commands) == 2
            if len(commands) == 2:
                passed &= commands[0].get('argv') == ['uv', 'sync', '--frozen']
                passed &= commands[1].get('argv', [])[:6] == [
                    'uv', 'run', '--frozen', 'python', '-m',
                    'reading_priority.selection_optimization.reproduction_worker']
            passed &= document.get('fresh_environment') is True
            passed &= document.get('no_copied_change08_caches_or_decisions') is True
            proof = document.get('integration_proofs', {})
            passed &= all(proof.get(k) is True for k in (
                'passed', 'interruption_delivered', 'preserved_after_resume',
                'guarded_zero_fit_encode_network_replay', 'no_copied_change08_decisions',
                'no_copied_new_supervised_caches'))
            passed &= len(proof.get('committed_before_interruption', [])) == 10
            passed &= proof.get('stable_before') == proof.get('stable_after') and bool(proof.get('stable_before'))
        for receipt in document.get('commands', []):
            log = run / receipt['log_path']
            passed &= receipt.get('exit_code') == 0 and log.is_file() and sha256(log) == receipt['log_sha256']
        result[name] = bool(passed)
    return result


def verify(config, checksum, run):
    run = Path(run)
    validation = validate_submissions(config, checksum, run)
    source = source_identity()
    checks = proof_checks(run, source)
    checks['every_csv_validates'] = validation['passed']
    checks['protected_inventory'] = verify_inventory(read_json(run / 'preservation.json')) is not None
    checks['final_journal_unchanged'] = sha256(ROOT / 'artifacts/change07/final-consumption.json') == JOURNAL_HASH
    receipts = [read_json(p) for p in sorted((run / 'execution').glob('*.json'))]
    required = {'prepare', 'replay-incumbent', 'predict', 'tune', 'compare', 'recommend',
                'generate', 'validate-submissions', 'reproduce'}
    successful = {r['stage'] for r in receipts if r['exit_code'] == 0 and r['source'] == source}
    checks['executed_stages'] = required <= successful
    checks['no_failed_stages'] = all(r['exit_code'] == 0 for r in receipts)
    document = {'complete': all(checks.values()), 'checks': checks, 'source': source,
                'state': 'awaiting-human-review' if all(checks.values()) else 'incomplete',
                'new_final_evaluations': 0, 'private_performance': 'unknown', 'kaggle_action': 'none'}
    write_json(run / 'execution-evidence.json', {'commands': receipts, 'source': source}, run)
    write_json(run / 'acceptance.json', document, run)
    if not document['complete']:
        raise SelectionError(f'acceptance incomplete: {checks}')
    return document
