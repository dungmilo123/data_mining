"""Acceptance aggregation: missing or falsified receipts stay incomplete."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from ..data import ROOT, sha256
from .config import FinalizationError
from .confirmation import JOURNAL_PATH, journal_state, verify_receipt
from .decision import verify_decision
from .io import (read_json, source_fingerprint, verify_inventory,
                 verify_receipts, write_json)
from .submission import validate_submission


REQUIRED_RECEIPTS = ('prepare', 'compare', 'decide', 'evaluate-final',
                     'generate', 'validate-submission', 'reproduce')


def verify_run(config, config_checksum, run, *, write=True):
    run = Path(run)
    checks = {}
    notes = []
    try:
        decision = verify_decision(config, run, allow_source_correction=True)
        checks['sealed_decision'] = True
    except (FinalizationError, OSError, ValueError) as exc:
        decision = None
        checks['sealed_decision'] = False
        notes.append(f'decision: {exc}')
    receipt_path = run / 'final/receipt.json'
    try:
        receipt = verify_receipt(receipt_path, config, decision) \
            if decision is not None else None
        checks['final_receipt'] = receipt is not None
    except (FinalizationError, OSError, ValueError, TypeError) as exc:
        receipt = None
        checks['final_receipt'] = False
        notes.append(f'final receipt: {exc}')
    bundle = run / 'submission'
    validation = None
    if bundle.is_dir():
        try:
            validation = validate_submission(
                config, bundle,
                expected_candidate=read_json(bundle / 'configuration.json')['candidate'],
                decision=decision, receipt=receipt)
            checks['independent_validation'] = validation['passed']
        except (FinalizationError, OSError, ValueError, KeyError) as exc:
            notes.append(f'submission validation: {exc}')
            checks['independent_validation'] = False
    else:
        checks['independent_validation'] = False
        notes.append('submission bundle is missing')
    clean_path = run / 'clean-reproduction.json'
    clean = read_json(clean_path) if clean_path.is_file() else None
    checks['clean_reproduction'] = bool(clean and clean.get('passed') is True)
    if clean:
        checks['clean_csv_equals_frozen'] = (
            clean.get('original_csv_sha256') == clean.get('clean_csv_sha256'))
        commands = clean.get('commands', [])
        checks['clean_no_final_evaluation'] = all(
            'evaluate-final' not in command.get('argv', []) for command in commands)
    else:
        checks['clean_csv_equals_frozen'] = False
        checks['clean_no_final_evaluation'] = False
    provenance_path = bundle / 'provenance.json'
    provenance = read_json(provenance_path) if provenance_path.is_file() else None
    if provenance and validation:
        checks['csv_checksum'] = provenance.get('csv_sha256') == validation['csv_sha256']
        checks['all_test_ids'] = validation['rows'] == 596 and validation['unique_ids'] == 596
        checks['finite_distinct_positives'] = validation['checks'].get(
            'finite_nonnegative') and validation['checks'].get('distinct_positive')
    else:
        checks['csv_checksum'] = False
        checks['all_test_ids'] = False
        checks['finite_distinct_positives'] = False
    allowed_sources = {source_fingerprint()}
    if decision is not None and decision.get('source_correction'):
        allowed_sources.add(decision['source_correction']['original_source'][
            'source_fingerprint'])
    receipts = verify_receipts(run, REQUIRED_RECEIPTS, config,
                               allowed_source_fingerprints=allowed_sources)
    checks['executed_receipts'] = receipts['passed']
    notes.extend([f'missing receipt: {name}' for name in receipts['missing']])
    notes.extend([f'{item["name"]}: {item["reason"]}' for item in receipts['failed']])
    references_path = run / 'references.json'
    if references_path.is_file():
        references = read_json(references_path)
        inventory = verify_inventory(references.get('preservation'), config)
        checks['preservation_unchanged'] = inventory['passed']
    else:
        checks['preservation_unchanged'] = False
    entry = journal_state({
        'dataset_sha256': sha256(ROOT / 'datasets/train.csv'),
        'split_sha256': config['references']['foundation_manifest']['sha256'],
        'reserved_sha256': _reserved_fingerprint(config),
    })
    checks['single_completed_consumption'] = bool(
        entry and entry.get('state') == 'completed'
        and receipt is not None
        and entry.get('receipt_sha256') == sha256(receipt_path))
    checks['production_source_authorized'] = bool(
        decision is not None and (decision.get('source_correction') is not None
                                  or decision['decision'].get('source', {}).get(
                                      'source_fingerprint') == source_fingerprint()))
    checks['no_kaggle_action'] = bool(
        provenance and provenance.get('kaggle_action') == 'none'
        and receipt and receipt.get('kaggle_action') == 'none')
    checks['private_unknown'] = bool(
        receipt and receipt.get('private_performance') == 'unknown')
    checks['no_automatic_followup'] = True
    complete = all(checks.values())
    document = {
        'schema_version': config['output_schema']['acceptance'],
        'kind': 'Change 07 acceptance aggregation',
        'complete': complete,
        'checks': checks,
        'notes': notes,
        'receipts': receipts,
        'deliverables': _deliverables(run, decision, receipt, validation, clean,
                                      provenance),
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'final_performance': receipt.get('final_performance') if receipt else 'unmeasured',
        'private_performance': 'unknown',
        'kaggle_action': 'none',
        'automatic_followup_change': False,
    }
    if write:
        write_json(run / 'acceptance.json', document, config)
    return document


def _reserved_fingerprint(config):
    from ..splits import fingerprint
    from .config import reference_path
    manifest = read_json(reference_path(
        config['references']['foundation_manifest']))
    final = next(part for part in manifest['partitions']
                 if part['role'] == 'reserved-final')
    return fingerprint(sorted(final['validation_ids']))


def _deliverables(run, decision, receipt, validation, clean, provenance):
    bundle = run / 'submission'
    return {
        'decision_and_rationale': (run / 'decision.json').is_file()
        and (run / 'decision.md').is_file(),
        'both_final_results': bool(receipt and receipt.get('evaluation', {}).get(
            'candidates')),
        'selected_configuration': (bundle / 'configuration.json').is_file(),
        'candidate_csv': (bundle / 'submission.csv').is_file(),
        'structural_validation': bool(validation and validation.get('passed')),
        'clean_reproduction_proof': bool(clean and clean.get('passed')),
        'exact_commands': (run / 'execution-evidence.json').is_file(),
        'known_limitations': (run / 'report.md').is_file(),
    }
