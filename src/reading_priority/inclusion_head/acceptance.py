"""Acceptance requires executed current-source proofs, not just output existence."""
from __future__ import annotations

from pathlib import Path

from ..data import ROOT, sha256
from .checks import COMMANDS
from .config import InclusionError
from .io import read_json, source_identity, verify_inventory, write_json
from .references import check_hash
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
            passed &= [receipt['argv'] for receipt in document.get('commands', [])] == COMMANDS
        else:
            passed &= document.get('new_final_evaluations') == 0
            passed &= document.get('fresh_environment') is True
            passed &= document.get('no_copied_change09_caches_or_decisions') is True
            passed &= document.get('scientific_equality') == 'exact'
            checks = document.get('checks', {})
            passed &= bool(checks) and all(checks.values())
            commands = document.get('commands', [])
            passed &= len(commands) == 2
            if len(commands) == 2:
                passed &= commands[0].get('argv') == ['uv', 'sync', '--frozen']
                passed &= commands[1].get('argv', [])[:6] == [
                    'uv', 'run', '--frozen', 'python', '-m',
                    'reading_priority.inclusion_head.reproduction_worker']
            proof = document.get('integration_proofs', {})
            passed &= all(proof.get(key) is True for key in (
                'passed', 'interruption_delivered', 'preserved_after_resume',
                'guarded_zero_fit_encode_network_replay',
                'no_copied_change09_decisions', 'no_copied_change09_caches'))
            passed &= len(proof.get('committed_before_interruption', [])) == 10
            passed &= (proof.get('stable_before') == proof.get('stable_after')
                       and bool(proof.get('stable_before')))
        for receipt in document.get('commands', []):
            log = run / receipt['log_path']
            passed &= (receipt.get('exit_code') == 0 and log.is_file()
                       and sha256(log) == receipt['log_sha256'])
        result[name] = bool(passed)
    return result


def verify(config, checksum, run):
    run = Path(run)
    validation = validate_submissions(config, checksum, run)
    source = source_identity()
    checks = proof_checks(run, source)
    checks['every_csv_validates'] = validation['passed']
    checks['authorization_outcome'] = validation['mode'] in ('refusal', 'published')
    checks['protected_inventory'] = verify_inventory(
        read_json(run / 'preservation.json')) is not None
    checks['final_journal_unchanged'] = (
        sha256(ROOT / 'artifacts/change07/final-consumption.json')
        == config['references']['change07_final_journal']['sha256'])
    checks['change07_08_inventory_unchanged'] = checks['protected_inventory']
    receipts = [read_json(path) for path in sorted((run / 'execution').glob('*.json'))]
    required = {'prepare', 'replay-incumbent', 'fit-inclusion', 'tune', 'compare',
                'recommend', 'generate', 'validate-submissions', 'reproduce'}
    successful = {receipt['stage'] for receipt in receipts
                  if receipt['exit_code'] == 0 and receipt['source'] == source}
    checks['executed_stages'] = required <= successful
    checks['no_failed_stages'] = all(receipt['exit_code'] == 0 for receipt in receipts)
    document = {
        'complete': all(checks.values()), 'checks': checks, 'source': source,
        'state': 'awaiting-human-review' if all(checks.values()) else 'incomplete',
        'new_final_evaluations': 0, 'private_performance': 'unknown',
        'kaggle_action': 'none',
        'authorization_outcome': validation['mode'],
        'submission_refusal_or_manifest': validation.get('refusal_identity',
                                                         validation.get('manifest_identity')),
    }
    write_json(run / 'execution-evidence.json', {'commands': receipts, 'source': source}, run)
    write_json(run / 'acceptance.json', document, run)
    if not document['complete']:
        raise InclusionError(f'acceptance incomplete: {checks}')
    return document
