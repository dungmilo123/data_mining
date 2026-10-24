"""Independent acceptance verification for frozen Change 04 artifacts.

This module never fits, tunes or encodes.  It recomputes canonical coverage and
metrics, reloads verified vectors, checks preservation and source identities,
regenerates all reports from frozen results, and requires genuine executed
receipts.  Missing or failed checks remain incomplete rather than inferred.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ..data import ROOT, sha256
from ..semantic import load_config as load_semantic_config, load_protocol, read_json
from .config import EnsembleError, check_reference
from .io import preservation_inventory, verify_inventory
from .protocol import load_embedding_store
from .reporting import (analyze_errors, build_audit, build_comparison,
                        build_recommendation, render_audit_markdown,
                        render_comparison_markdown, validate_results)


REQUIRED_CHECKS = (
    'complete_suite', 'foundation_read_only', 'preservation_hashes',
    'fresh_fit_reproduction', 'interrupted_resume', 'zero_fit_replay',
    'clean_offline_reproduction', 'equivalence_synthetic_and_real',
    'cross_version_evidence', 'dependency_chain', 'report_regeneration',
    'coverage_and_fits', 'embedding_dependency_invalidation',
    'protected_scope', 'acceptance_driver_identity',
)


def ensemble_source_fingerprint():
    from ..splits import fingerprint
    files = sorted((ROOT / 'src/reading_priority/historical_ensemble').glob('*.py'))
    files += [ROOT / 'scripts/ensemble.py', ROOT / 'scripts/ensemble_acceptance.py']
    return fingerprint([{'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)}
                        for path in files if path.is_file()])


def _read(path):
    return read_json(path) if Path(path).is_file() else None


def _check_report(name, actual, expected, artifacts):
    path = Path(name)
    checks = actual == expected
    if checks:
        artifacts[path.name] = sha256(path)
    return checks


def verify_acceptance(config, results, directory):
    directory = Path(directory)
    checks = {}
    artifacts = {}
    try:
        validate_results(results, config, _context(config))
    except (EnsembleError, ValueError) as exc:
        return {'schema_version': config['output_schema']['acceptance'],
                'kind': 'historical ensemble acceptance evidence',
                'complete': False, 'checks': {'results_validation': False},
                'error': str(exc), 'artifact_sha256': {},
                'final_performance': 'unmeasured', 'private_performance': 'unknown'}
    context = _context(config)
    references = results.get('references')
    if not isinstance(references, dict):
        references = _read(directory / 'references.json')
    checks['results_validation'] = True
    checks['complete_results'] = results.get('complete') is True
    checks['claim_limits'] = (
        results.get('final_performance') == 'unmeasured'
        and results.get('private_performance') == 'unknown'
        and results.get('public_feedback') == 'none used')
    # Coverage and fit accounting.
    primary = results['primary_configurations']
    checks['coverage_and_fits'] = (
        len(primary) == config['coverage']['primary_configurations']
        and all(len(item['outer_results']) == config['coverage']['outer'] for item in primary)
        and len(results['reference_streams']) == config['coverage']['reference_streams']
        and all(len(stream['rows']) == config['coverage']['outer']
                for stream in results['reference_streams'])
        and results['fit_accounting']['totals']['actual_model_fits']
        + results['fit_accounting']['totals']['loaded_model_units']
        == config['coverage']['unique_fits_total'])
    # Accepted reference means.
    reference_means = {}
    for stream in results['reference_streams']:
        means = {role: sum(row['primary_metrics']['score']
                           for row in stream['rows'] if row['role'] == role) / 5
                 for role in ('development-matched', 'development-general')}
        reference_means[stream['id']] = means
    expected_means = config['expected_reference_means']
    checks['reference_means'] = all(
        abs(reference_means[name][role] - expected_means[name][role]['score']) <= 1e-12
        for name in expected_means for role in ('development-matched',
                                                'development-general'))
    # Input artifacts and dependency chain.
    inputs = results.get('input_artifacts', {})
    checks['input_artifact_schema'] = set(inputs) == {'config', 'references', 'embeddings'}
    input_checks = []
    for name, entry in inputs.items():
        path = Path(entry['path'])
        path = path if path.is_absolute() else ROOT / path
        valid = path.is_file() and sha256(path) == entry['sha256']
        input_checks.append(valid)
        checks[f'input_{name}'] = valid
        if valid:
            artifacts[f'input_{name}'] = sha256(path)
    checks['input_artifacts'] = all(input_checks)
    identity = results['identity']
    checks['lock_identity'] = identity.get('lock_sha256') == sha256(ROOT / 'uv.lock')
    checks['configuration_identity'] = (
        identity.get('configuration_checksum') == results['configuration_checksum'])
    checks['source_identity'] = _source_matches(identity)
    checks['preservation_hashes'] = verify_inventory(identity['preservation'], config)['passed']
    try:
        semantic_config, _ = load_semantic_config(
            check_reference(config['references']['semantic_config'], 'semantic_config'))
        context = load_protocol(semantic_config)
        store, index, models, _, _ = load_embedding_store(
            config, results['configuration_checksum'], context, verify_models=False)
        checks['embedding_payload_chain'] = (
            store.identity == identity.get('embedding_identity')
            and store.payload_identity == identity.get('embedding_payload')
            and store.identity == references['embeddings']['identity']
            and store.payload_identity == references['embeddings']['payload_identity'])
        checks['dependency_chain'] = (
            checks['embedding_payload_chain']
            and identity.get('source_manifest_fingerprint')
            == __import__('reading_priority.splits', fromlist=['fingerprint']).fingerprint(
                references['source_checks'])
            and identity.get('fixture_fingerprint')
            == __import__('reading_priority.splits', fromlist=['fingerprint']).fingerprint(
                references['fixtures']))
    except (EnsembleError, ValueError, OSError) as exc:
        checks['embedding_payload_chain'] = False
        checks['dependency_chain'] = False
        checks['dependency_error'] = str(exc)
    # Protected scope: no final/test IDs anywhere.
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
    checks['protected_scope'] = used <= development_ids and not (used & set(context.reserved))
    checks['no_submission_artifacts'] = not list(directory.rglob('*.csv'))
    from .cli import _parser
    checks['interface_scope'] = set(
        _parser()._subparsers._group_actions[0].choices) == {
            'prepare', 'verify-equivalence', 'run', 'summarize', 'analyze-errors',
            'audit', 'verify'}
    # Report regeneration.
    comparison = build_comparison(results, config, context)
    recommendation = build_recommendation(comparison, results, config)
    errors = analyze_errors(results, config, context)
    equivalence = _read(directory / 'equivalence.json')
    audit = build_audit(config, references, equivalence, results, comparison)
    checks['comparison_json'] = _check_report(
        directory / 'comparison.json', _read(directory / 'comparison.json'),
        comparison, artifacts)
    checks['recommendation_json'] = _check_report(
        directory / 'recommendation.json', _read(directory / 'recommendation.json'),
        recommendation, artifacts)
    checks['errors_json'] = _check_report(
        directory / 'errors.json', _read(directory / 'errors.json'), errors, artifacts)
    checks['replication_audit_json'] = _check_report(
        directory / 'replication-audit.json', _read(directory / 'replication-audit.json'),
        audit, artifacts)
    comparison_markdown = directory / 'comparison.md'
    checks['comparison_md'] = (
        comparison_markdown.is_file()
        and comparison_markdown.read_text(encoding='utf-8')
        == render_comparison_markdown(comparison, recommendation))
    if checks['comparison_md']:
        artifacts['comparison.md'] = sha256(comparison_markdown)
    audit_markdown = directory / 'replication-audit.md'
    checks['replication_audit_md'] = (
        audit_markdown.is_file()
        and audit_markdown.read_text(encoding='utf-8') == render_audit_markdown(audit))
    if checks['replication_audit_md']:
        artifacts['replication-audit.md'] = sha256(audit_markdown)
    checks['report_regeneration'] = all(
        checks[name] for name in ('comparison_json', 'recommendation_json',
                                  'errors_json', 'replication_audit_json',
                                  'comparison_md', 'replication_audit_md'))
    # Equivalence evidence must be present and passed (fit-free validation).
    checks['equivalence_synthetic_and_real'] = bool(
        isinstance(equivalence, dict) and equivalence.get('passed') is True
        and equivalence.get('synthetic', {}).get('passed') is True
        and equivalence.get('real_development_subset', {}).get('passed') is True
        and equivalence.get('selection_boundaries', {}).get('passed') is True)
    if isinstance(equivalence, dict):
        artifacts['equivalence.json'] = sha256(directory / 'equivalence.json')
        cross = equivalence.get('cross_version', {})
        checks['cross_version_evidence'] = (
            (cross.get('status') == 'executed' and cross.get('passed') is True)
            or (cross.get('status') == 'not-attempted'
                and bool(cross.get('limitation'))))
    else:
        checks['cross_version_evidence'] = False
    # Executed receipts.
    evidence_path = directory / 'execution-evidence.json'
    evidence = _read(evidence_path) if evidence_path.is_file() else {}
    command_validity = []
    for command in evidence.get('commands', []):
        log = Path(command.get('log_path', ''))
        valid = (command.get('exit_code') == 0 and bool(command.get('command'))
                 and log.is_file() and sha256(log) == command.get('log_sha256'))
        command_validity.append(valid)
    receipts = evidence.get('checks', {})
    for name in REQUIRED_CHECKS:
        receipt = receipts.get(name, {})
        indices = receipt.get('command_indices', [])
        proof = Path(receipt.get('proof_path', ''))
        valid = (receipt.get('passed') is True and bool(indices)
                 and all(type(index) is int and 0 <= index < len(command_validity)
                         and command_validity[index] for index in indices)
                 and proof.is_file() and sha256(proof) == receipt.get('proof_sha256'))
        if valid:
            detail = read_json(proof)
            valid = (detail.get('passed') is True
                     and detail.get('source_implementation_fingerprint')
                     == ensemble_source_fingerprint()
                     and detail.get('configuration_checksum')
                     == results['configuration_checksum'])
        checks[f'receipt_{name}'] = bool(valid)
    checks['acceptance_driver_identity'] = bool(
        receipts.get('acceptance_driver_identity', {}).get('passed') is True)
    if evidence_path.is_file():
        artifacts['execution-evidence.json'] = sha256(evidence_path)
    results_path = directory / 'results.json'
    if results_path.is_file():
        artifacts['results.json'] = sha256(results_path)
    complete = all(checks.get(name) is True for name in checks
                   if name not in ('dependency_error',))
    return {
        'schema_version': config['output_schema']['acceptance'],
        'kind': 'historical ensemble acceptance evidence',
        'complete': complete, 'checks': checks,
        'configuration_checksum': results['configuration_checksum'],
        'identity': identity, 'artifact_sha256': artifacts,
        'execution_evidence': evidence,
        'resource_measurements': results['runtime'],
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
        'scope': 'No final/test priorities, submission or Kaggle action; no Change 05.',
    }


def _context(config):
    semantic_config, _ = load_semantic_config(
        check_reference(config['references']['semantic_config'], 'semantic_config'))
    return load_protocol(semantic_config)


def _source_matches(identity):
    from ..splits import fingerprint
    current = {
        'new_source': [{'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)}
                       for path in sorted((ROOT / 'src/reading_priority/historical_ensemble').glob('*.py'))
                       if path.is_file()],
        'wrappers': [{'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)}
                     for path in (ROOT / 'scripts/ensemble.py',)
                     if path.is_file()],
    }
    return (identity.get('new_source') == current['new_source']
            and identity.get('wrappers') == current['wrappers'])
