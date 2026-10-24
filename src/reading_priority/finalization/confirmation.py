"""One durable, nonadaptive confirmatory evaluation and consumption journal."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import time

from ..data import INPUTS, ROOT, load_papers, sha256
from ..metric import evaluate
from ..splits import fingerprint
from .adapters import FitInputs, fit_candidate
from .config import FinalizationError, candidate as candidate_config
from .io import (atomic_write, dirty_state_fingerprint, read_json,
                 scientific_payload, source_identity, write_json)
from .populations import confirmation_population, load_train_labels
from .references import load_verified_references
from .vectors import (PhasePool, all_training_titles, encoder_factory,
                      ensure_finalization_vectors, phase_material)


JOURNAL_PATH = ROOT / 'artifacts/change07/final-consumption.json'
LOCK_PATH = ROOT / 'artifacts/change07/final-consumption.lock'


def dataset_key(config):
    return {
        'dataset_sha256': sha256(INPUTS['train.csv']),
        'split_sha256': config['references']['foundation_manifest']['sha256'],
        'reserved_sha256': fingerprint(sorted(
            _reserved_ids(config))),
    }


def _reserved_ids(config):
    from .config import reference_path
    manifest = read_json(reference_path(config['references']['foundation_manifest']))
    final = [part for part in manifest['partitions']
             if part['role'] == 'reserved-final']
    if len(final) != 1:
        raise FinalizationError('manifest must contain exactly one reserved-final role')
    return final[0]['validation_ids']


def key_fingerprint(key):
    return fingerprint(key)


def _ensure_parent(path):
    path.parent.mkdir(parents=True, exist_ok=True)


def _read_journal():
    if not JOURNAL_PATH.is_file():
        return {'schema_version': 1, 'kind': 'Change 07 final consumption journal',
                'entries': {}}
    document = read_json(JOURNAL_PATH)
    if document.get('schema_version') != 1:
        raise FinalizationError('unsupported consumption journal schema')
    return document


def _write_journal(document):
    _ensure_parent(JOURNAL_PATH)
    payload = (json.dumps(document, indent=2, sort_keys=True, allow_nan=False)
               + '\n').encode('utf-8')
    atomic_write(JOURNAL_PATH, payload)


def _locked():
    _ensure_parent(LOCK_PATH)
    handle = open(LOCK_PATH, 'a+b')
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    return handle


def _unlock(handle):
    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    handle.close()


def journal_state(key):
    handle = _locked()
    try:
        document = _read_journal()
        return deepcopy(document['entries'].get(key_fingerprint(key)))
    finally:
        _unlock(handle)


def begin_event(key, decision_document, seal, run):
    """Atomically reserve or return the one durable event for this dataset/split."""
    _ensure_parent(JOURNAL_PATH)
    key_id = key_fingerprint(key)
    decision_identity = fingerprint(scientific_payload(decision_document,
                                                       ('generated_utc',)))
    handle = _locked()
    try:
        document = _read_journal()
        entry = document['entries'].get(key_id)
        now = datetime.now(timezone.utc).isoformat()
        if entry is None:
            entry = {
                'state': 'reserved', 'dataset_key': deepcopy(key),
                'decision_identity': decision_identity,
                'decision_sha256': seal['decision_sha256'],
                'run': str(Path(run).resolve()),
                'created_utc': now, 'updated_utc': now,
                'truth_accessed': False,
            }
            document['entries'][key_id] = entry
            _write_journal(document)
            return {'state': 'reserved', 'entry': deepcopy(entry),
                    'reused': False}
        if entry['dataset_key'] != key:
            raise FinalizationError('consumption journal key collision')
        if entry['decision_identity'] != decision_identity:
            raise FinalizationError(
                'this dataset/split was already reserved with a different decision; '
                'a new decision cannot reset final consumption')
        state = entry['state']
        if state == 'completed':
            return {'state': 'completed', 'entry': deepcopy(entry), 'reused': True}
        if state == 'consuming':
            raise FinalizationError(
                'final consumption is already consuming/incomplete; automatic '
                'recovery is blocked and the event must be reviewed')
        if state == 'stopped':
            raise FinalizationError(
                'final consumption is stopped with retained evidence; no automatic '
                're-evaluation is permitted')
        if state == 'reserved':
            return {'state': 'reserved', 'entry': deepcopy(entry), 'reused': False}
        raise FinalizationError(f'unknown final consumption state {state!r}')
    finally:
        _unlock(handle)


def mark_consuming(key, predictions_sha256, run):
    key_id = key_fingerprint(key)
    handle = _locked()
    try:
        document = _read_journal()
        entry = document['entries'][key_id]
        if entry['state'] != 'reserved':
            raise FinalizationError('consumption reservation changed before scoring')
        entry['state'] = 'consuming'
        entry['predictions_sha256'] = predictions_sha256
        entry['truth_accessed'] = True
        entry['updated_utc'] = datetime.now(timezone.utc).isoformat()
        _write_journal(document)
        return deepcopy(entry)
    finally:
        _unlock(handle)


def abandon_reserved_event(key, reason):
    """Abandon a reservation only before any predictions or truth access.

    This is a pre-consumption recovery path for a corrected implementation.  It
    never removes a consuming/stopped/completed entry and preserves an audit
    trail of the abandoned reservation.
    """
    key_id = key_fingerprint(key)
    handle = _locked()
    try:
        document = _read_journal()
        entry = document['entries'].get(key_id)
        if entry is None:
            return None
        if entry.get('state') != 'reserved':
            raise FinalizationError(
                'only a reserved pre-consumption event may be abandoned')
        if entry.get('truth_accessed') or entry.get('predictions_sha256'):
            raise FinalizationError('a truth-accessed reservation cannot be abandoned')
        document.setdefault('abandoned_reserved', []).append({
            'entry': deepcopy(entry), 'reason': reason,
            'abandoned_utc': datetime.now(timezone.utc).isoformat(),
        })
        del document['entries'][key_id]
        _write_journal(document)
        return deepcopy(entry)
    finally:
        _unlock(handle)


def complete_event(key, receipt_sha256, run, *, stopped=False, evidence=None,
                   receipt_path=None):
    key_id = key_fingerprint(key)
    handle = _locked()
    try:
        document = _read_journal()
        entry = document['entries'][key_id]
        if entry['state'] not in ('consuming', 'reserved'):
            raise FinalizationError('final consumption completed twice')
        entry['state'] = 'stopped' if stopped else 'completed'
        entry['updated_utc'] = datetime.now(timezone.utc).isoformat()
        if receipt_sha256 is not None:
            entry['receipt_sha256'] = receipt_sha256
        if receipt_path is not None:
            entry['receipt_path'] = str(Path(receipt_path).resolve())
        if evidence is not None:
            entry['evidence_sha256'] = fingerprint(evidence)
        _write_journal(document)
        return deepcopy(entry)
    finally:
        _unlock(handle)


def final_truth(train_path, ids, key):
    """Open reserved truth only after the durable consuming state exists."""
    entry = journal_state(key)
    if entry is None or entry.get('state') not in ('consuming', 'completed'):
        raise FinalizationError(
            'analytical final truth requested before durable consumption state')
    dataset = load_papers(train_path, True)
    labels = {identity: dataset.labels[identity] for identity in ids}
    if len(labels) != len(ids):
        raise FinalizationError('reserved truth IDs are incomplete')
    return labels


def _high_value_rate(priority, truth):
    excluded = [identity for identity in truth
                if priority[identity] == 0 and truth[identity] in (4, 5)]
    denominator = sum(label in (4, 5) for label in truth.values())
    return (None if denominator == 0 else len(excluded) / denominator,
            len(excluded), denominator)


def _audit_candidate(config, decision, candidate_id, output, truth, metrics):
    thresholds = decision['audit_thresholds'][candidate_id]
    priority = dict(output.selection['priority'])
    rate, excluded, denominator = _high_value_rate(priority, truth)
    flags = []
    integrity = []
    if tuple(output.predict_ids) != tuple(sorted(truth)):
        integrity.append('prediction IDs differ from the sealed population')
    if set(priority) != set(truth):
        integrity.append('selection priorities do not cover the prediction IDs')
    if not all(math.isfinite(float(value)) and float(value) >= 0
               for value in priority.values()):
        integrity.append('nonfinite or negative priority')
    score_floor = thresholds['score_degradation_floor']
    if metrics['score'] < score_floor:
        flags.append({
            'kind': 'degradation',
            'observed': metrics['score'], 'threshold': score_floor,
            'description': 'final score below frozen matched mean minus the sealed floor',
        })
    if metrics['r'] < thresholds['recall_floor']:
        flags.append({
            'kind': 'recall',
            'observed': metrics['r'], 'threshold': thresholds['recall_floor'],
            'description': 'final recall below the sealed matched recall floor',
        })
    if rate is None:
        high_value = {'applicable': False, 'rate': None,
                      'excluded': excluded, 'denominator': denominator,
                      'threshold': thresholds['high_value_rate_ceiling'],
                      'flag': False}
    else:
        high_value = {
            'applicable': True, 'rate': rate,
            'excluded': excluded, 'denominator': denominator,
            'threshold': thresholds['high_value_rate_ceiling'],
            'flag': bool(rate > thresholds['high_value_rate_ceiling']),
        }
        if high_value['flag']:
            flags.append({
                'kind': 'high-value',
                'observed': rate, 'threshold': thresholds['high_value_rate_ceiling'],
                'description': 'combined rating-4/5 false-exclusion rate above its '
                               'sealed ceiling',
            })
    return {
        'candidate_id': candidate_id,
        'integrity_errors': integrity,
        'material_flags': flags,
        'high_value': high_value,
        'metrics': deepcopy(metrics),
        'passed': not integrity and not flags,
    }


def verify_receipt(path, config, decision):
    path = Path(path)
    if not path.is_file():
        raise FinalizationError(f'final receipt is missing: {path}')
    document = read_json(path)
    if (document.get('schema_version') != config['output_schema']['final_receipt']
            or document.get('status') != 'passed'):
        raise FinalizationError('final receipt is not a passed Change 07 receipt')
    if (document.get('configuration_checksum')
            != document.get('decision', {}).get('configuration_checksum')):
        raise FinalizationError('final receipt configuration identity drift')
    if document.get('decision', {}).get('primary') != decision['decision']['primary']:
        raise FinalizationError('final receipt primary differs from the sealed decision')
    if document.get('decision', {}).get('primary') == document.get('decision', {}).get(
            'fallback'):
        raise FinalizationError('final receipt lacks a distinct fallback')
    return document


def evaluate_final(config, config_checksum, run):
    from .decision import verify_decision
    references = read_json(run / 'references.json')
    if (references.get('configuration_checksum') != config_checksum
            or references.get('configuration') != config):
        raise FinalizationError('reference/configuration identity drift')
    decision = verify_decision(config, run)
    accepted = load_verified_references(config)
    papers, train_labels = load_train_labels()
    population = confirmation_population(accepted['context'].manifest, papers,
                                         train_labels)
    key = dataset_key(config)
    event = begin_event(key, decision['decision'], decision['seal'], run)
    if event['reused']:
        receipt_path = Path(event['entry']['receipt_path']) if 'receipt_path' in \
            event['entry'] else Path(event['entry']['run']) / 'final/receipt.json'
        if sha256(receipt_path) != event['entry'].get('receipt_sha256'):
            raise FinalizationError('completed consumption receipt checksum drift')
        receipt = read_json(receipt_path)
        if receipt.get('status') != 'passed':
            raise FinalizationError('completed consumption receipt is not passed')
        return {'state': 'completed', 'reused': True, 'receipt': receipt,
                'receipt_path': str(receipt_path)}
    primary_id = decision['decision']['primary']
    fallback_id = decision['decision']['fallback']
    selected = [candidate_config(config, primary_id),
                candidate_config(config, fallback_id)]
    required = sorted({encoder for item in selected for encoder in item['required_encoders']})
    vector_store = None
    vector_document = None
    if required:
        index_path = run / 'final/vectors/index.json'
        gate = decision['seal']['scientific_payload_fingerprint']
        pool = PhasePool('confirmation', all_training_titles(papers),
                         gate, frozenset(population.fit_ids),
                         frozenset(population.predict_ids))
        material = phase_material(config, accepted['semantic_config'],
                                  accepted['semantic_config_checksum'],
                                  accepted['embedding_models'], pool, required)
        vector_store, vector_document, _ = ensure_finalization_vectors(
            index_path, pool, material, required,
            encoder_factory(accepted['embedding_models'],
                            accepted['semantic_config']))
    records = {paper.id: paper for paper in papers}
    fit_papers = tuple(records[identity] for identity in population.fit_ids)
    predict_papers = tuple(records[identity] for identity in population.predict_ids)
    classical_config = _classical_config(config)
    outputs = {}
    fit_started, fit_cpu = time.perf_counter(), time.process_time()
    for candidate in selected:
        outputs[candidate['id']] = fit_candidate(
            candidate,
            FitInputs('confirmation', fit_papers, predict_papers, population.labels,
                      vector_store, None if vector_store is None else vector_store.identity),
            classical_config, accepted['semantic_config'], accepted['historical']['config'])
    predictions = {
        'schema_version': config['output_schema']['final_predictions'],
        'kind': 'Change 07 sealed confirmatory predictions',
        'complete': True,
        'sealed': True,
        'truth_accessed': False,
        'configuration_checksum': config_checksum,
        'decision_sha256': decision['seal']['decision_sha256'],
        'decision_scientific_fingerprint':
            decision['seal']['scientific_payload_fingerprint'],
        'populations': {
            'fit_ids': list(population.fit_ids),
            'predict_ids': list(population.predict_ids),
            'fit_ids_sha256': fingerprint(list(population.fit_ids)),
            'predict_ids_sha256': fingerprint(list(population.predict_ids)),
        },
        'training_label_fingerprint': fingerprint(
            [list(pair) for pair in sorted(population.labels.items())]),
        'candidates': {identity: output.payload() for identity, output in outputs.items()},
        'vectors': None if vector_document is None else {
            'path': str(Path('final/vectors/index.json')),
            'identity': vector_document['identity'],
            'payload_identity': vector_document['payload_identity'],
            'encoders': vector_document['encoders'],
            'phase': vector_document['phase'],
            'population': vector_document['population'],
        },
        'fit_resources': {
            'wall_seconds': time.perf_counter() - fit_started,
            'cpu_seconds': time.process_time() - fit_cpu,
            'host_peak_rss_kib':
                __import__('resource').getrusage(
                    __import__('resource').RUSAGE_SELF).ru_maxrss,
        },
        'source': source_identity(),
    }
    predictions['predictions_fingerprint'] = fingerprint(
        scientific_payload(predictions, ('fit_resources',)))
    write_json(run / 'final/predictions.json', predictions, config)
    predictions_sha = sha256(run / 'final/predictions.json')
    mark_consuming(key, predictions_sha, run)
    truth = final_truth(INPUTS['train.csv'], population.predict_ids, key)
    evaluations = {}
    audits = {}
    for identity, output in outputs.items():
        priority = dict(output.selection['priority'])
        metrics = evaluate(list(truth.items()), list(priority.items())).__dict__
        evaluations[identity] = {
            **deepcopy(metrics),
            'selected_ids': list(output.selection['selected_ids']),
            'prediction_fingerprint': fingerprint(output.payload()),
        }
        audits[identity] = _audit_candidate(config, decision['decision'], identity,
                                             output, truth, metrics)
    differences = {
        'primary-minus-fallback': {
            key_name: evaluations[primary_id][key_name]
            - evaluations[fallback_id][key_name]
            for key_name in ('q', 'r', 'score', 'n_selected',
                             'selection_fraction', 'n_worthwhile_recovered')},
        'primary': primary_id, 'fallback': fallback_id,
        'interpretation': 'reported transparently; a higher fallback score never '
                          'promotes the fallback',
    }
    evaluation_document = {
        'schema_version': config['output_schema']['final_evaluation'],
        'kind': 'Change 07 one-time confirmatory evaluation',
        'configuration_checksum': config_checksum,
        'decision_sha256': decision['seal']['decision_sha256'],
        'predictions_sha256': predictions_sha,
        'truth_population': {
            'n': len(truth), 'n_worthwhile': sum(label > 1 for label in truth.values()),
            'ids_sha256': fingerprint(sorted(truth)),
        },
        'candidates': evaluations,
        'differences': differences,
        'final_performance': 'measured once',
        'private_performance': 'unknown',
    }
    audit_document = {
        'schema_version': config['output_schema']['final_audit'],
        'kind': 'Change 07 material-problem audit',
        'configuration_checksum': config_checksum,
        'decision_sha256': decision['seal']['decision_sha256'],
        'predictions_sha256': predictions_sha,
        'candidates': audits,
        'passed': all(item['passed'] for item in audits.values()),
        'material_problem_rule': deepcopy(config['audit_rules']),
        'final_performance': 'measured once',
        'private_performance': 'unknown',
    }
    write_json(run / 'final/evaluation.json', evaluation_document, config)
    write_json(run / 'final/audit.json', audit_document, config)
    if not audit_document['passed']:
        evidence = {
            'schema_version': config['output_schema']['final_audit'],
            'status': 'stopped',
            'reason': 'material-problem criterion breached or prediction invalid',
            'evaluation_sha256': sha256(run / 'final/evaluation.json'),
            'audit_sha256': sha256(run / 'final/audit.json'),
            'predictions_sha256': predictions_sha,
            'consumption_key': key_fingerprint(key),
            'final_performance': 'measured once',
            'private_performance': 'unknown',
        }
        write_json(run / 'final/stopped.json', evidence, config)
        complete_event(key, None, run, stopped=True, evidence=evidence)
        raise FinalizationError(
            'final audit stopped: a material-problem criterion failed; no submission '
            'may be produced and the consumption history remains intact')
    receipt = {
        'schema_version': config['output_schema']['final_receipt'],
        'kind': 'Change 07 portable successful final receipt',
        'status': 'passed',
        'configuration_checksum': config_checksum,
        'decision_sha256': decision['seal']['decision_sha256'],
        'decision_scientific_fingerprint':
            decision['seal']['scientific_payload_fingerprint'],
        'decision': {
            'primary': primary_id, 'fallback': fallback_id,
            'primary_tuple': decision['decision']['primary_tuple'],
            'fallback_tuple': decision['decision']['fallback_tuple'],
            'configuration_checksum': config_checksum,
        },
        'populations': predictions['populations'],
        'predictions_sha256': predictions_sha,
        'predictions_fingerprint': predictions['predictions_fingerprint'],
        'evaluation_sha256': sha256(run / 'final/evaluation.json'),
        'audit_sha256': sha256(run / 'final/audit.json'),
        'evaluation': evaluation_document,
        'audit': audit_document,
        'vectors': predictions['vectors'],
        'source': source_identity(),
        'source_dirty_state': dirty_state_fingerprint(),
        'consumption_key': key_fingerprint(key),
        'final_performance': 'measured once',
        'private_performance': 'unknown',
        'public_feedback_used': False,
        'kaggle_action': 'none',
    }
    write_json(run / 'final/receipt.json', receipt, config)
    receipt_sha = sha256(run / 'final/receipt.json')
    complete_event(key, receipt_sha, run, receipt_path=run / 'final/receipt.json')
    return {'state': 'completed', 'reused': False, 'receipt': receipt,
            'receipt_path': str(run / 'final/receipt.json'),
            'predictions': predictions, 'evaluation': evaluation_document,
            'audit': audit_document}


def _classical_config(config):
    from ..classical import load_config as load_classical
    return load_classical(
        ROOT / config['references']['classical_config']['path'])[0]
