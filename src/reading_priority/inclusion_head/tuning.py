"""Inner-only candidate selection and modal deployment derivation, sealed before outer scoring."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import statistics

from ..splits import fingerprint
from .config import FAMILIES, InclusionError, REGISTRY
from .estimators import candidate, preference_key
from .imports import unit_by_partition
from .io import read_json, write_json
from .policy import metrics as policy_metrics
from .predictions import load_unit as load_inclusion_unit, verified_index
from .references import development_context, verify_incumbent_bundle
from .replay import require_replay


def choose(stats, family_name):
    candidates = [identity for identity in stats if candidate(identity)['family'] == family_name]
    if not candidates:
        raise InclusionError(f'no declared {family_name} candidates')
    best = max(float(stats[identity]['mean_score']) for identity in candidates)
    tied = [identity for identity in candidates
            if abs(float(stats[identity]['mean_score']) - best) <= 1e-12]
    return min(tied, key=preference_key)


def derive_deployment(choices):
    matched = [row for row in choices if row['role'] == 'development-matched']
    if len(matched) != 5 or len({row['outer_id'] for row in matched}) != 5:
        raise InclusionError('deployment derivation requires five matched inner choices')
    result = {}
    for family_name in FAMILIES:
        counts = Counter(row['winners'][family_name] for row in matched)
        top = max(counts.values())
        modal = [identity for identity, count in counts.items() if count == top]
        aggregate = {
            identity: {
                'mean_score': statistics.mean(
                    row['stats'][identity]['mean_score'] for row in matched),
                'mean_fraction': statistics.mean(
                    row['stats'][identity]['mean_fraction'] for row in matched),
            }
            for identity in modal
        }
        winner = choose(aggregate, family_name)
        result[family_name] = {
            'config_id': winner, 'candidate': candidate(winner),
            'frequency': counts[winner],
            'frequencies': dict(sorted(counts.items())),
            'modal_aggregate_inner': aggregate,
            'derivation': 'mode of five matched inner-only complete winners; '
                          'aggregate fifteen-inner tie',
        }
    return result


def _inclusion_scores(run, index, protocol, partition_id, gain_unit, context):
    ids = tuple(gain_unit['ids'])
    gains = dict(zip(ids, gain_unit['gain'].expected_gain))
    truth = context.guard.labels_for(ids)
    result = {}
    for row in REGISTRY:
        payload = load_inclusion_unit(run, index, partition_id, row['id'], protocol)
        if tuple(payload['ids']) != ids:
            raise InclusionError('inclusion unit IDs differ from gain unit IDs')
        probabilities = dict(zip(ids, payload['p_positive']))
        result[row['id']] = policy_metrics(ids, gains, probabilities, truth)
    return result


def inner_choices(run, index, protocol, context, gain_units, outer):
    parts = [partition for partition in context.inner['partitions']
             if partition['parent_outer_id'] == outer['id']]
    if len(parts) != 3:
        raise InclusionError('exactly three inner boundaries required per outer')
    sweeps, receipts = [], []
    for partition in parts:
        used = set(partition['train_ids']) | set(partition['validation_ids'])
        if used & set(outer['validation_ids']):
            raise InclusionError('inner boundary touches its outer reporting labels')
        gain_unit = gain_units[partition['id']]
        sweep = _inclusion_scores(run, index, protocol, partition['id'], gain_unit, context)
        sweeps.append(sweep)
        receipts.append({
            'partition_id': partition['id'],
            'gain_identity': gain_unit['gain_identity'],
            'inclusion_identity': {
                identity: fingerprint({'payload': sweep[identity]['selected_ids'],
                                       'metrics': sweep[identity]['metrics']})
                for identity in sweep},
            'training_ids_sha256': fingerprint(partition['train_ids']),
            'predict_ids_sha256': fingerprint(partition['validation_ids']),
        })
    stats = {}
    for row in REGISTRY:
        identity = row['id']
        scores = [sweep[identity]['metrics']['score'] for sweep in sweeps]
        fractions = [sweep[identity]['metrics']['selection_fraction'] for sweep in sweeps]
        stats[identity] = {'mean_score': statistics.mean(scores),
                           'mean_fraction': statistics.mean(fractions),
                           'inner_scores': scores}
    return {'outer_id': outer['id'], 'role': outer['role'], 'stats': stats,
            'winners': {family_name: choose(stats, family_name)
                        for family_name in FAMILIES},
            'boundaries': receipts}


def tune(config, checksum, run):
    run = Path(run)
    protocol, _ = require_replay(config, checksum, run)
    if (run / 'comparison.json').exists() and not (run / 'inner-choices.json').exists():
        raise InclusionError('cannot introduce inner choices after outer comparison')
    context, _ = development_context()
    accepted, _, _ = verify_incumbent_bundle(config)
    index = verified_index(run, protocol)
    gain_units = unit_by_partition(accepted)
    outer = {partition['id']: partition
             for partition in context.manifest['partitions']
             if partition['role'] != 'reserved-final'}
    choices = [inner_choices(run, index, protocol, context, gain_units, outer[identity])
               for identity in config['outer_order']]
    document = {
        'protocol_identity': protocol['identity'],
        'inclusion_index_identity': index['scientific_identity'],
        'choices': choices, 'deployment': derive_deployment(choices),
        'evidence': 'inner-only inclusion-head selection on historically reused '
                    'overlapping complements; outer labels are not read',
        'outer_labels_read': False,
    }
    document['identity'] = fingerprint(document)
    path = run / 'inner-choices.json'
    if path.exists():
        if read_json(path) != document:
            raise InclusionError('inner choices changed after sealing')
    else:
        write_json(path, document, run)
    return document


def verified_choices(run, protocol, index):
    document = read_json(Path(run) / 'inner-choices.json')
    identity = document.pop('identity', None)
    if (identity != fingerprint(document)
            or document.get('protocol_identity') != protocol['identity']
            or document.get('inclusion_index_identity') != index['scientific_identity']
            or len(document.get('choices', [])) != 10
            or document.get('outer_labels_read') is not False):
        raise InclusionError('inner choice seal changed or incomplete')
    if document['deployment'] != derive_deployment(document['choices']):
        raise InclusionError('deployment tuple differs from sealed inner derivation')
    document['identity'] = identity
    return document
