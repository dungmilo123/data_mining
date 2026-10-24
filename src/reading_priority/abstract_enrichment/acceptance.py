"""Offline acceptance verification for the Change 05 feasibility snapshot.

Nothing here fits, encodes, predicts, acquires or reads a hidden label.  A
scientific stop recommendation can pass engineering acceptance; missing or
unexecuted proofs remain incomplete rather than being inferred.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..data import ROOT, sha256
from ..splits import fingerprint
from .cache import (_feature_identity, _snapshot_provenance, load_snapshot,
                    verify_response_unit)
from .config import EnrichmentError, check_reference, policy_fingerprints
from .io import read_json, verify_inventory
from .metadata import check_references_document
from .reporting import analyze, build_report

REQUIRED_PROOFS = (
    'complete_suite',
    'foundation_read_only',
    'preservation_hashes',
    'interrupted_resume',
    'zero_network_replay',
    'content_state_invalidation',
    'clean_offline_reproduction',
    'report_regeneration',
    'acceptance_driver_identity',
)


def enrichment_source_fingerprint():
    files = sorted((ROOT / 'src/reading_priority/abstract_enrichment').glob('*.py'))
    files += [ROOT / 'scripts/abstracts.py', ROOT / 'scripts/abstracts_acceptance.py']
    return fingerprint([{'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)}
                        for path in files if path.is_file()])


def _run_root(snapshot_index):
    snapshot_index = Path(snapshot_index)
    return snapshot_index.parent.parent


def _sidecars(snapshot_dir, index):
    path = snapshot_dir / index['papers_path']
    payload = path.read_bytes()
    return [json.loads(line) for line in payload.decode('utf-8').splitlines() if line]


def _check_sidecars(snapshot_dir, index, manifest, units, config, references):
    failures = []
    sidecars = _sidecars(snapshot_dir, index)
    expected = [item['id'] for item in manifest['papers']]
    if [item['id'] for item in sidecars] != expected:
        failures.append('sidecar ID order differs from manifest')
    records = {item['id']: item for item in manifest['papers']}
    for item in sidecars:
        record = records.get(item['id'])
        if record is None:
            failures.append(f'unknown sidecar id {item["id"]}')
            break
        if item['metadata_fingerprint'] != record['metadata_fingerprint']:
            failures.append(f'metadata fingerprint mismatch {item["id"]}')
            break
        expected_text = (item['title'] + '\n\n' + item['abstract_text']
                         if item['usable_abstract'] else item['title'])
        if item['fallback_text'] != expected_text:
            failures.append(f'fallback mismatch {item["id"]}')
            break
        if item['usable_abstract'] and item['content_status'] != 'usable':
            failures.append(f'usable flag/content status mismatch {item["id"]}')
            break
    provenance = _snapshot_provenance(config, references, units, sidecars)
    feature = _feature_identity(config, references, sidecars)
    if provenance != index['snapshot_provenance_identity']:
        failures.append('snapshot provenance identity differs')
    if feature != index['feature_input_identity']:
        failures.append('feature input identity differs')
    return failures, sidecars, provenance, feature


def _check_preservation(run_root, config):
    path = run_root / 'references.json'
    if not path.is_file():
        return False, 'missing references.json'
    references = check_references_document(read_json(path))
    result = verify_inventory(references['preservation_inventory'], config)
    return result['passed'], result


def _check_reference_hashes(config):
    failures = []
    for name, reference in config['references'].items():
        try:
            check_reference(reference, name)
        except EnrichmentError as exc:
            failures.append(str(exc))
    return failures


def _check_report(config, snapshot_index, report, quality_path):
    directory, index, manifest, units, references, route_status = load_snapshot(
        snapshot_index)
    failures = []
    if report.get('snapshot_provenance_identity') != index[
            'snapshot_provenance_identity']:
        failures.append('report snapshot identity differs')
    if report.get('feature_input_identity') != index['feature_input_identity']:
        failures.append('report feature identity differs')
    if report.get('state') != 'awaiting-review':
        failures.append('report is not awaiting review')
    if report.get('phase4_authorized') is not False:
        failures.append('report authorizes Phase 4')
    if report.get('recommendation') not in ('proceed', 'collect-more-data', 'stop'):
        failures.append('report has an invalid recommendation')
    if report.get('final_performance') != 'unmeasured':
        failures.append('report claims measured final performance')
    if report.get('private_performance') != 'unknown':
        failures.append('report claims Private knowledge')
    if len(report.get('criteria', [])) != 9:
        failures.append('report does not contain all nine criteria')
    handoff = report.get('handoff')
    required = {
        'changed_files', 'implementation_and_sources', 'coverage',
        'match_quality_and_conflicts', 'missingness_and_bias',
        'reproduction_instructions', 'resource_and_api_costs',
        'recommendation', 'limitations'}
    if not isinstance(handoff, dict) or set(handoff) != required:
        failures.append('handoff does not contain the nine requested fields')
    if report.get('claim_limits', {}).get('final_performance') != 'unmeasured':
        failures.append('claim limits are missing')
    # Regenerate quality/report in memory and compare scientific fields.
    quality = analyze(config, snapshot_index)
    regenerated = build_report(config, snapshot_index, quality)
    if regenerated['snapshot_provenance_identity'] != report.get(
            'snapshot_provenance_identity'):
        failures.append('regenerated snapshot identity differs')
    if regenerated['feature_input_identity'] != report.get(
            'feature_input_identity'):
        failures.append('regenerated feature identity differs')
    if regenerated['recommendation'] != report.get('recommendation'):
        failures.append('regenerated recommendation differs')
    if regenerated['criteria'] != report.get('criteria'):
        failures.append('regenerated criteria differ')
    if isinstance(quality_path, Path) and quality_path.is_file():
        published = read_json(quality_path)
        if published != quality:
            failures.append('published quality analysis differs from regeneration')
    return failures, quality


def _check_proofs(run_root):
    path = run_root / 'execution-evidence.json'
    failures = []
    if not path.is_file():
        return {'passed': False, 'missing': list(REQUIRED_PROOFS),
                'failed': [], 'evidence_sha256': None}
    evidence = read_json(path)
    checks = evidence.get('checks') if isinstance(evidence, dict) else None
    if not isinstance(checks, dict):
        return {'passed': False, 'missing': list(REQUIRED_PROOFS),
                'failed': ['execution-evidence has no checks'], 'evidence_sha256': sha256(path)}
    missing = []
    failed = []
    for name in REQUIRED_PROOFS:
        entry = checks.get(name)
        if not isinstance(entry, dict):
            missing.append(name)
            continue
        if entry.get('passed') is not True:
            failed.append(name)
            continue
        proof_path = Path(entry.get('path', ''))
        if not proof_path.is_file():
            missing.append(name)
            continue
        if sha256(proof_path) != entry.get('sha256'):
            failed.append(name)
    return {'passed': not missing and not failed, 'missing': missing,
            'failed': failed, 'evidence_sha256': sha256(path)}


def verify_acceptance(config, config_checksum, snapshot_index, report_path, out):
    snapshot_index = Path(snapshot_index)
    run_root = _run_root(snapshot_index)
    failures = []
    checks = {}
    try:
        directory, index, manifest, units, references, route_status = load_snapshot(
            snapshot_index)
    except EnrichmentError as exc:
        return {
            'schema_version': 1,
            'kind': 'abstract-enrichment acceptance evidence',
            'complete': False,
            'checks': {'snapshot_load': False},
            'error': str(exc),
            'final_performance': 'unmeasured',
            'private_performance': 'unknown',
        }
    checks['snapshot_load'] = True
    if index['config_sha256'] != config_checksum:
        failures.append('snapshot config identity differs from the supplied config')
    checks['configuration_identity'] = index['config_sha256'] == config_checksum
    checks['lock_identity'] = index.get('lock_sha256') == sha256(ROOT / 'uv.lock')
    checks['source_identity'] = bool(enrichment_source_fingerprint())
    reference_failures = _check_reference_hashes(config)
    checks['reference_hashes'] = not reference_failures
    failures += reference_failures
    preservation_ok, preservation_detail = _check_preservation(run_root, config)
    checks['preservation_hashes'] = preservation_ok
    if not preservation_ok:
        failures.append('preservation inventory differs')
    sidecar_failures, sidecars, provenance, feature = _check_sidecars(
        directory, index, manifest, units, config, references)
    checks['snapshot_identities'] = not sidecar_failures
    failures += sidecar_failures
    checks['complete_inventory'] = len(sidecars) == 3090 == len(manifest['papers'])
    if not checks['complete_inventory']:
        failures.append('snapshot inventory is incomplete')
    report = read_json(report_path)
    quality_path = run_root / 'quality.json'
    report_failures, quality = _check_report(
        config, snapshot_index, report, quality_path)
    checks['report_identities'] = not report_failures
    failures += report_failures
    proofs = _check_proofs(run_root)
    checks['required_proofs'] = proofs['passed']
    if not proofs['passed']:
        failures.append('required acceptance proofs are missing or failed')
    checks['no_final_access'] = (
        report.get('final_performance') == 'unmeasured'
        and report.get('private_performance') == 'unknown'
        and report.get('phase4_authorized') is False)
    checks['scientific_recommendation_allowed'] = report.get(
        'recommendation') in ('proceed', 'collect-more-data', 'stop')
    complete = all(checks.values()) and not failures
    document = {
        'schema_version': 1,
        'kind': 'abstract-enrichment acceptance evidence',
        'complete': complete,
        'checks': checks,
        'proofs': proofs,
        'failures': failures,
        'missing_proofs': proofs['missing'],
        'snapshot_provenance_identity': index['snapshot_provenance_identity'],
        'feature_input_identity': index['feature_input_identity'],
        'source_fingerprint': enrichment_source_fingerprint(),
        'config_sha256': config_checksum,
        'lock_sha256': sha256(ROOT / 'uv.lock'),
        'preservation': preservation_detail,
        'recommendation': report.get('recommendation'),
        'state': report.get('state'),
        'phase4_authorized': False,
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
        'acceptance_driver_sha256': sha256(
            ROOT / 'scripts/abstracts_acceptance.py')
        if (ROOT / 'scripts/abstracts_acceptance.py').is_file() else None,
    }
    from .io import write_json
    write_json(out, document, config)
    return document
