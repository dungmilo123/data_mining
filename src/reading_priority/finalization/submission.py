"""Audited full-data fit, deterministic CSV publication and independent validation."""
from __future__ import annotations

from copy import deepcopy
import csv
import io
import math
import os
from pathlib import Path
import platform
import resource
import time

from ..data import INPUTS, ROOT, load_papers, read_rows, sha256
from ..splits import fingerprint
from .adapters import FitInputs, fit_candidate
from .config import FinalizationError, candidate as candidate_config
from .confirmation import verify_receipt
from .decision import verify_decision
from .io import (atomic_write, check_destination, dirty_state_fingerprint, read_json,
                 scientific_payload, source_fingerprint, source_identity, write_json)
from .populations import load_train_labels, records_by_id, submission_population
from .references import load_verified_references
from .vectors import (PhasePool, all_train_test_titles, encoder_factory,
                      ensure_finalization_vectors, phase_material)


REQUIRED_HEADER = ('id', 'priority')


def _priority_text(value, candidate):
    if candidate['policy']['family'] == 'historical-fixed':
        return repr(float(value))
    integral = float(value)
    if not integral.is_integer():
        raise FinalizationError('ceiling-policy priorities must be integers')
    return str(int(integral))


def render_csv(candidate, priorities, ids):
    lines = ['id,priority']
    for identity in sorted(ids):
        lines.append(f'{identity},{_priority_text(priorities[identity], candidate)}')
    return ('\n'.join(lines) + '\n').encode('utf-8')


def _selection_counts(candidate, n):
    policy = candidate['policy']
    if policy['family'] == 'top-blend':
        return math.ceil(float(policy['fraction']) * n)
    return int(math.floor(n * float(policy['keep']) + 0.5))


def validate_submission(config, bundle, *, expected_candidate=None,
                        decision=None, receipt=None):
    bundle = Path(bundle)
    csv_path = bundle / 'submission.csv'
    if not csv_path.is_file():
        raise FinalizationError('submission.csv is missing')
    text = csv_path.read_text(encoding='utf-8')
    checksum = sha256(csv_path)
    try:
        rows = read_rows(text, REQUIRED_HEADER, str(csv_path))
    except ValueError as exc:
        return {
            'schema_version': config['output_schema']['submission_validation'],
            'kind': 'Change 07 independent on-disk submission validation',
            'passed': False, 'checks': {'header': False, 'parse': False},
            'error': str(exc), 'csv_sha256': checksum, 'rows': 0,
            'hidden_score_estimate': 'absent',
            'final_performance': 'unknown for hidden split',
            'private_performance': 'unknown',
        }
    if not rows:
        return {
            'schema_version': config['output_schema']['submission_validation'],
            'kind': 'Change 07 independent on-disk submission validation',
            'passed': False, 'checks': {'header': True, 'row_count': False},
            'error': 'submission.csv contains no data rows', 'csv_sha256': checksum,
            'rows': 0, 'hidden_score_estimate': 'absent',
            'final_performance': 'unknown for hidden split',
            'private_performance': 'unknown',
        }
    ids = [row['id'] for row in rows]
    values = {}
    invalid = []
    for row in rows:
        try:
            value = float(row['priority'])
        except ValueError:
            invalid.append(row['id'])
            continue
        values[row['id']] = value
    test = load_papers(INPUTS['test_formatted.csv'])
    test_ids = {paper.id for paper in test.papers}
    configuration = read_json(bundle / 'configuration.json')
    predictions = read_json(bundle / 'predictions.json')
    if expected_candidate is None:
        expected_candidate = configuration['candidate']
    policy = expected_candidate['policy']
    selected = tuple(predictions['selected_ids'])
    frozen_priority = {identity: float(value)
                       for identity, value in predictions['priority']}
    positive = {identity: value for identity, value in values.items() if value > 0}
    checks = {
        'header': list(rows[0]) == list(REQUIRED_HEADER),
        'row_count': len(rows) == 596,
        'unique_ids': len(ids) == len(set(ids)),
        'exact_test_ids': set(ids) == test_ids and len(ids) == len(test_ids),
        'lexical_row_order': ids == sorted(ids),
        'finite_nonnegative': not invalid and all(
            math.isfinite(value) and value >= 0 for value in values.values()),
        'all_rows_have_priority': len(values) == len(rows),
        'distinct_positive': len(positive) == len(set(positive.values())),
        'zero_exclusions': set(values) == test_ids and all(
            (values[identity] == 0) == (identity not in selected)
            for identity in test_ids),
        'selected_count': len(selected) == _selection_counts(expected_candidate, 596),
        'ranked_order': sorted(positive, key=lambda identity: (
            -values[identity], identity)) == list(selected),
        'priority_round_trip': set(values) == test_ids and all(
            values[identity] == frozen_priority[identity] for identity in test_ids),
        'frozen_mask': set(selected) == {identity for identity in test_ids
                                         if frozen_priority[identity] > 0},
        'candidate_identity': predictions.get('candidate_id') == expected_candidate['id'],
    }
    if decision is not None:
        checks['decision_primary'] = decision['decision']['primary'] == \
            expected_candidate['id']
    if receipt is not None:
        checks['receipt_primary'] = receipt['decision']['primary'] == \
            expected_candidate['id']
        checks['receipt_status'] = receipt.get('status') == 'passed'
    checks['no_hidden_label_estimate'] = True
    report = {
        'schema_version': config['output_schema']['submission_validation'],
        'kind': 'Change 07 independent on-disk submission validation',
        'passed': all(checks.values()),
        'checks': checks,
        'csv_sha256': checksum,
        'rows': len(rows),
        'unique_ids': len(set(ids)),
        'selected': len(selected),
        'excluded': len(test_ids) - len(selected),
        'candidate_id': expected_candidate['id'],
        'policy': deepcopy(policy),
        'hidden_score_estimate': 'absent; structural validation does not imply '
                                 'hidden-label performance',
        'final_performance': 'unknown for hidden split',
        'private_performance': 'unknown',
    }
    return report


def _vector_bundle(config, accepted, receipt, out, papers, test_papers, candidate):
    required = candidate['required_encoders']
    if not required:
        return None, None
    gate = receipt['decision_scientific_fingerprint']
    pool = PhasePool('submission', all_train_test_titles(papers, test_papers),
                     gate, frozenset(paper.id for paper in papers),
                     frozenset(paper.id for paper in test_papers))
    material = phase_material(config, accepted['semantic_config'],
                              accepted['semantic_config_checksum'],
                              accepted['embedding_models'], pool, required)
    index_path = out / 'vectors/index.json'
    store, document, _ = ensure_finalization_vectors(
        index_path, pool, material, required,
        encoder_factory(accepted['embedding_models'], accepted['semantic_config']))
    return store, document


def generate(config, config_checksum, decision_path, final_receipt_path, out):
    decision_path = Path(decision_path)
    run = decision_path.resolve().parent
    if not decision_path.is_file():
        raise FinalizationError('generate requires the sealed decision.json')
    decision = verify_decision(config, run, allow_source_correction=True)
    receipt = verify_receipt(final_receipt_path, config, decision)
    if (receipt['decision_scientific_fingerprint']
            != decision['seal']['scientific_payload_fingerprint']):
        raise FinalizationError('final receipt and sealed decision identities differ')
    if receipt.get('configuration_checksum') != config_checksum:
        raise FinalizationError('final receipt configuration checksum drift')
    if receipt['audit'].get('passed') is not True:
        raise FinalizationError('generate is blocked by a failed final audit')
    current_source = source_fingerprint()
    correction = decision.get('source_correction')
    decision_source_fingerprint = decision['decision'].get('source', {}).get(
        'source_fingerprint')
    receipt_source_fingerprint = receipt.get('source', {}).get('source_fingerprint')
    if decision_source_fingerprint != current_source and correction is None:
        raise FinalizationError('production source drifted without an admissible correction')
    if receipt_source_fingerprint != current_source:
        if correction is None:
            raise FinalizationError('final receipt source drifted without a correction')
        if correction.get('original_receipt_sha256') != sha256(Path(final_receipt_path)):
            raise FinalizationError('source correction does not bind the final receipt')
    correction_path = run / 'submission-source-correction.json'
    correction_sha = sha256(correction_path) if correction_path.is_file() else None
    if receipt['decision']['primary'] == receipt['decision']['fallback']:
        raise FinalizationError('generate requires a distinct primary/fallback decision')
    primary_id = receipt['decision']['primary']
    candidate = candidate_config(config, primary_id)
    out = Path(out)
    check_destination(out / 'submission.csv', config)
    if out.exists():
        extras = [path.name for path in out.iterdir() if path.name != 'vectors']
        if extras:
            raise FinalizationError(
                'generate requires a new submission namespace or a reusable vector cache')

    papers, train_labels = load_train_labels()
    test = load_papers(INPUTS['test_formatted.csv'])
    population = submission_population(papers, test.papers, train_labels)
    records = records_by_id(papers)
    test_records = records_by_id(test.papers)
    accepted = load_verified_references(config) if candidate['required_encoders'] else None
    vector_store, vector_document = _vector_bundle(
        config, accepted, receipt, out, papers, test.papers, candidate)
    fit_papers = tuple(records[identity] for identity in population.fit_ids)
    predict_papers = tuple(test_records[identity] for identity in population.predict_ids)
    started, cpu_started = time.perf_counter(), time.process_time()
    output = fit_candidate(
        candidate,
        FitInputs('submission', fit_papers, predict_papers, population.labels,
                  vector_store, None if vector_store is None else vector_store.identity),
        _classical_config(config),
        None if accepted is None else accepted['semantic_config'],
        None if accepted is None else accepted['historical']['config'])
    if tuple(output.predict_ids) != tuple(population.predict_ids):
        raise FinalizationError('test prediction IDs/order differ from the formatted test')
    priorities = {identity: float(value)
                  for identity, value in output.selection['priority']}
    if set(priorities) != set(population.predict_ids):
        raise FinalizationError('policy priorities do not cover all test IDs')
    payload = render_csv(candidate, priorities, population.predict_ids)
    configuration = {
        'schema_version': config['output_schema']['submission_configuration'],
        'kind': 'Change 07 selected full-data submission configuration',
        'configuration_checksum': config_checksum,
        'decision_sha256': decision['seal']['decision_sha256'],
        'final_receipt_sha256': sha256(Path(final_receipt_path)),
        'candidate': deepcopy(candidate),
        'policy': deepcopy(candidate['policy']),
        'populations': {
            'fit_rows': len(population.fit_ids),
            'predict_rows': len(population.predict_ids),
            'fit_ids_sha256': fingerprint(list(population.fit_ids)),
            'predict_ids_sha256': fingerprint(list(population.predict_ids)),
        },
        'train_only_learned_state': True,
        'test_labels_available': False,
        'source': source_identity(),
        'source_correction_sha256': correction_sha,
        'original_decision_source_fingerprint': decision_source_fingerprint,
    }
    state_inventory = {
        'schema_version': 1,
        'kind': 'Change 07 fitted-state inventory',
        'candidate_id': primary_id,
        'feature_fits': deepcopy(output.info.get('feature_fits', {})),
        'model_info': deepcopy(output.info),
        'training_ids_sha256': fingerprint(list(output.train_ids)),
        'prediction_ids_sha256': fingerprint(list(output.predict_ids)),
        'vector_identity': None if vector_document is None else vector_document['identity'],
        'selected_count': len(output.selection['selected_ids']),
        'policy_config_id': output.selection['config_id'],
        'serialized_estimator_bytes': False,
        'reconstruction': 'refit the declared pipeline on the ordered training IDs',
    }
    predictions = {
        'schema_version': config['output_schema']['submission_predictions'],
        'kind': 'Change 07 full-data test predictions',
        'candidate_id': primary_id,
        'training_ids': list(output.train_ids),
        'prediction_ids': list(output.predict_ids),
        'utilities': deepcopy(output.utilities),
        'selected_ids': list(output.selection['selected_ids']),
        'priority': [[identity, value] for identity, value in sorted(priorities.items())],
        'selection': deepcopy(output.selection),
        'info': deepcopy(output.info),
        'fit_resources': {
            'wall_seconds': time.perf_counter() - started,
            'cpu_seconds': time.process_time() - cpu_started,
            'host_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        'final_performance': 'unknown for hidden split',
        'private_performance': 'unknown',
    }
    write_json(out / 'configuration.json', configuration, config)
    write_json(out / 'model/state-inventory.json', state_inventory, config)
    write_json(out / 'predictions.json', predictions, config)
    check_destination(out / 'submission.csv', config)
    atomic_write(out / 'submission.csv', payload, config)
    validation = validate_submission(config, out, expected_candidate=candidate,
                                     decision=decision, receipt=receipt)
    write_json(out / 'validation.json', validation, config)
    csv_sha = sha256(out / 'submission.csv')
    provenance = {
        'schema_version': config['output_schema']['submission_provenance'],
        'kind': 'Change 07 full-data submission provenance',
        'configuration_checksum': config_checksum,
        'candidate_id': primary_id,
        'decision_sha256': decision['seal']['decision_sha256'],
        'final_receipt_sha256': sha256(Path(final_receipt_path)),
        'input_checksums': {name: sha256(path) for name, path in INPUTS.items()},
        'csv_sha256': csv_sha,
        'csv_bytes': (out / 'submission.csv').stat().st_size,
        'validation_sha256': sha256(out / 'validation.json'),
        'training_ids_sha256': fingerprint(list(output.train_ids)),
        'prediction_ids_sha256': fingerprint(list(output.predict_ids)),
        'training_label_fingerprint': fingerprint(
            [list(pair) for pair in sorted(population.labels.items())]),
        'policy': deepcopy(candidate['policy']),
        'vector_identity': None if vector_document is None else vector_document['identity'],
        'vector_payload_identity': None if vector_document is None else
            vector_document['payload_identity'],
        'encoders': list(candidate['required_encoders']),
        'seeds': deepcopy(config['seeds']),
        'source': source_identity(),
        'source_dirty_state': dirty_state_fingerprint(),
        'source_correction_sha256': correction_sha,
        'original_decision_source_fingerprint': decision_source_fingerprint,
        'hardware': {'python': platform.python_version(),
                     'platform': platform.platform(),
                     'host_peak_rss_kib':
                         resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        'final_performance': 'unknown for hidden split',
        'private_performance': 'unknown',
        'kaggle_action': 'none',
    }
    write_json(out / 'provenance.json', provenance, config)
    if not validation['passed']:
        raise FinalizationError(
            'independent submission validation failed; readiness remains incomplete')
    return {'configuration': configuration, 'predictions': predictions,
            'validation': validation, 'provenance': provenance,
            'csv_path': str(out / 'submission.csv'), 'csv_sha256': csv_sha}


def _classical_config(config):
    from ..classical import load_config as load_classical
    return load_classical(
        ROOT / config['references']['classical_config']['path'])[0]
