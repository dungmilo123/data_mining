"""Explicit post-final source correction for full-data submission generation.

The confirmatory event is never rerun.  A correction is admissible only when the
sealed decision and passed final receipt are unchanged, the shared consumption
record is completed, and the corrected source differs solely by the recorded
implementation diff.  It authorizes the full-data fit, not a new evaluation.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

from ..data import ROOT, sha256
from ..splits import fingerprint
from .config import FinalizationError
from .confirmation import dataset_key, journal_state
from .io import read_json, scientific_payload, source_identity, write_json


CORRECTION_NAME = 'submission-source-correction.json'
DECISION_VOLATILE = ('generated_utc', 'sealed_utc')


def _git_diff_hash():
    try:
        result = subprocess.run(
            ['git', 'diff', '--binary', '--', 'src', 'scripts'],
            cwd=ROOT, capture_output=True, timeout=60)
        if result.returncode == 0:
            return hashlib.sha256(result.stdout).hexdigest()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _changed_files():
    try:
        result = subprocess.run(['git', 'diff', '--name-only', '--', 'src', 'scripts'],
                                cwd=ROOT, capture_output=True, text=True, timeout=60)
        if result.returncode == 0:
            return sorted(line for line in result.stdout.splitlines() if line.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return []


def _verify_seal(decision_path, decision, seal):
    if seal.get('decision_sha256') != sha256(decision_path):
        raise FinalizationError('original decision bytes do not match their seal')
    if seal.get('scientific_payload_fingerprint') != fingerprint(
            scientific_payload(decision, DECISION_VOLATILE)):
        raise FinalizationError('original decision scientific payload does not match its seal')


def create_correction(config, run, reason):
    """Create the one documented correction for a pre-submission source fix."""
    run = Path(run)
    decision_path = run / 'decision.json'
    seal_path = run / 'decision-seal.json'
    receipt_path = run / 'final/receipt.json'
    for path in (decision_path, seal_path, receipt_path):
        if not path.is_file():
            raise FinalizationError(f'correction requires {path}')
    decision = read_json(decision_path)
    seal = read_json(seal_path)
    receipt = read_json(receipt_path)
    _verify_seal(decision_path, decision, seal)
    if receipt.get('status') != 'passed':
        raise FinalizationError('correction requires a passed final receipt')
    if receipt.get('decision_scientific_fingerprint') != seal.get(
            'scientific_payload_fingerprint'):
        raise FinalizationError('final receipt does not bind the sealed decision')
    if receipt.get('decision', {}).get('primary') != decision['decision'].get('primary'):
        raise FinalizationError('final receipt primary differs from the decision')
    if receipt.get('decision', {}).get('primary') == decision['decision'].get('fallback'):
        raise FinalizationError('correction requires a distinct primary/fallback')
    if not isinstance(reason, str) or not reason.strip():
        raise FinalizationError('correction requires a nonempty human-readable reason')
    original = decision['decision'].get('source')
    corrected = source_identity()
    if original == corrected:
        raise FinalizationError('no source correction is needed')
    key = dataset_key(config)
    entry = journal_state(key)
    if entry is None or entry.get('state') != 'completed':
        raise FinalizationError('correction requires a completed consumption record')
    if entry.get('receipt_sha256') != sha256(receipt_path):
        raise FinalizationError('completed consumption does not bind the final receipt')
    document = {
        'schema_version': 1,
        'kind': 'Change 07 post-final source correction authorization',
        'reason': reason.strip(),
        'original_decision_sha256': sha256(decision_path),
        'original_decision_scientific_fingerprint':
            seal['scientific_payload_fingerprint'],
        'original_receipt_sha256': sha256(receipt_path),
        'original_source': deepcopy(original),
        'corrected_source': deepcopy(corrected),
        'changed_source_files': _changed_files(),
        'git_diff_sha256': _git_diff_hash(),
        'final_event_rerun': False,
        'new_protected_final_evaluations': 0,
        'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    write_json(run / CORRECTION_NAME, document, config)
    return document


def validate_correction(config, run, decision=None, receipt=None):
    run = Path(run)
    path = run / CORRECTION_NAME
    if not path.is_file():
        raise FinalizationError('source correction is missing')
    correction = read_json(path)
    decision_path = run / 'decision.json'
    seal_path = run / 'decision-seal.json'
    receipt_path = run / 'final/receipt.json'
    decision = decision or read_json(decision_path)
    seal = read_json(seal_path)
    receipt = receipt or read_json(receipt_path)
    if correction.get('schema_version') != 1:
        raise FinalizationError('unsupported source-correction schema')
    if not isinstance(correction.get('reason'), str) or not correction['reason'].strip():
        raise FinalizationError('source correction lacks a reason')
    if correction.get('final_event_rerun') is not False:
        raise FinalizationError('source correction must not rerun the final event')
    if correction.get('new_protected_final_evaluations') != 0:
        raise FinalizationError('source correction must record zero new final evaluations')
    if correction.get('original_decision_sha256') != sha256(decision_path):
        raise FinalizationError('source correction does not bind the decision bytes')
    if correction.get('original_decision_scientific_fingerprint') != seal.get(
            'scientific_payload_fingerprint'):
        raise FinalizationError('source correction decision fingerprint drift')
    if correction.get('original_receipt_sha256') != sha256(receipt_path):
        raise FinalizationError('source correction does not bind the final receipt')
    if correction.get('original_source') != decision['decision'].get('source'):
        raise FinalizationError('source correction original identity drift')
    if correction.get('corrected_source') != source_identity():
        raise FinalizationError('source correction does not match the current source')
    if receipt.get('status') != 'passed':
        raise FinalizationError('source correction receipt is not passed')
    if receipt.get('decision_scientific_fingerprint') != seal.get(
            'scientific_payload_fingerprint'):
        raise FinalizationError('source correction receipt/decision identity drift')
    if receipt.get('decision', {}).get('primary') != decision['decision'].get('primary'):
        raise FinalizationError('source correction receipt primary drift')
    entry = journal_state(dataset_key(config))
    if entry is not None:
        if entry.get('state') != 'completed':
            raise FinalizationError('source correction consumption is not completed')
        if entry.get('receipt_sha256') != sha256(receipt_path):
            raise FinalizationError('source correction consumption receipt drift')
    return correction
