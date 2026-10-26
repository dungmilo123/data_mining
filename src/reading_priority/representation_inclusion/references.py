"""Read-only Change 10 bridge; never regenerate accepted evidence."""
from __future__ import annotations

from ..data import ROOT
from ..embeddings import vector_payload_sha256
from ..inclusion_head.config import load_config as load_accepted_config
from ..inclusion_head.imports import unit_by_partition
from ..inclusion_head.io import read_json
from ..inclusion_head.policy import apply
from ..inclusion_head.references import (check_hash, verify_change08_index,
                                         verify_incumbent_bundle)
from ..inclusion_head.replay import INCUMBENT_RUN, exact_saved_replay
from ..semantic import development_records
from ..semantic_models import apply_semantic_policy, bundle_predictions
from ..splits import fingerprint


class ReferenceError(ValueError):
    """Accepted evidence does not reproduce its registered identity."""


def replay_unit(unit, outer_row=None):
    """Compare policy paths without reading any validation truth."""
    gain, inclusion = unit['gain'], unit['inclusion']
    selected = apply(unit['ids'], gain.expected_gain, inclusion.p_positive)
    independent = apply_semantic_policy(
        bundle_predictions(gain, inclusion), 'top-blend', fraction='0.70', alpha=0.75)
    priority = [[i, p] for i, p in sorted(selected['priority'].items())]
    if (selected['n_selected'] != 209
            or selected['selected_ids'] != list(independent.selected_ids)
            or selected['priority'] != independent.priority):
        raise ReferenceError('incumbent development mask/order/priority replay failed')
    if outer_row is not None:
        if (outer_row['utilities']['expected_gain'] != dict(zip(unit['ids'], gain.expected_gain))
                or outer_row['utilities']['p_positive'] != dict(zip(unit['ids'], inclusion.p_positive))
                or outer_row['selection']['selected_ids'] != selected['selected_ids']
                or outer_row['selection']['priority'] != priority):
            raise ReferenceError('Change 07 fixed outer utilities/mask/order/priority drift')
    return {'partition_id': unit['partition']['id'],
            'gain_identity': unit['gain_identity'],
            'inclusion_identity': unit['inclusion_identity'],
            'source_sha256': unit['sha256'],
            'training_ids_sha256': unit['training_ids_sha256'],
            'predict_ids_sha256': unit['predict_ids_sha256'],
            'selected_ids': selected['selected_ids'], 'priority': priority,
            'n_selected': selected['n_selected']}


def verify_references():
    """Verify pins before guarded access; return context and portable receipts.

    Accepted legacy validators may replay historical scores. This bridge performs
    no new candidate scoring, fitting, encoding, or full-data target lookup.
    """
    config, checksum = load_accepted_config(ROOT / 'experiments/inclusion.json')
    memberships = {name: check_hash(ROOT / ref['path'], ref['sha256'])
                   for name, ref in config['memberships'].items()}
    index = verify_change08_index(config)
    accepted, _, incumbent = verify_incumbent_bundle(config)
    context, store = accepted['context'], accepted['embedding_store']
    units = unit_by_partition(accepted)
    expected = {p['id'] for p in context.inner['partitions']} | {
        p['id'] for p in context.manifest['partitions'] if p['role'] != 'reserved-final'}
    if len(units) != 40 or set(units) != expected:
        raise ReferenceError('forty exact ordered development boundaries are required')
    records = development_records(context, store.pool.ids)
    matrix = store.lookup('bge', records)
    if len(records) != 2196 or tuple(p.id for p in records) != store.pool.ids:
        raise ReferenceError('accepted BGE development population/order drift')
    fixed = read_json(INCUMBENT_RUN / 'development/results.json')['candidates']['semantic-krr-bge']
    outer = {row['outer_id']: row for row in fixed}
    if set(outer) != set(config['outer_order']) or len(fixed) != 10:
        raise ReferenceError('accepted fixed outer stream must contain all ten folds')
    replays = [replay_unit(unit, outer.get(key)) for key, unit in sorted(units.items())]
    predictions = read_json(INCUMBENT_RUN / 'submission/predictions.json')
    _, submission = exact_saved_replay(
        predictions, (INCUMBENT_RUN / 'submission/submission.csv').read_bytes(),
        expected_utilities_identity=fingerprint(predictions['utilities']))
    receipt = {
        'schema_version': 1, 'passed': True,
        'accepted_configuration_sha256': checksum, 'memberships': memberships,
        'incumbent': incumbent, 'change08': index,
        'bge': {'identity': store.identity, 'payload_identity': store.payload_identity,
                'native_payload_sha256': vector_payload_sha256(matrix, store.pool.ids),
                'ids': list(store.pool.ids), 'title_fingerprints': list(store.pool.fingerprints)},
        'units': replays, 'submission_replay': submission,
        'journal': check_hash(ROOT / config['references']['change07_final_journal']['path'],
                              config['references']['change07_final_journal']['sha256']),
        'model_fits': 0, 'encodes': 0, 'new_final_evaluations': 0,
    }
    receipt['identity'] = fingerprint(receipt)
    return accepted, units, receipt
