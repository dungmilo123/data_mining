"""Inner-only decisions and modal deployment derivation, sealed before reporting."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import statistics

from ..data import ROOT, sha256
from ..finalization.config import load_config as final_config
from ..finalization.references import accepted_embedding_store, load_accepted_context
from ..semantic import development_records
from ..splits import fingerprint
from .config import REFERENCE_ID, SelectionError
from .io import read_json, write_json
from .policies import REGISTRY, controlled_sweep
from .predictions import cached_unit, utility_material
from .replay import require_replay


FAMILIES = ('F', 'S', 'A', 'global')


def preference(identity, fraction):
    p = REGISTRY[identity]
    tier = 0 if identity == REFERENCE_ID else 1 if 'F' in p['analysis_families'] else (
        2 if 'S' in p['analysis_families'] else 3)
    return tier, -fraction, identity


def choose(stats, family):
    candidates = [i for i in stats if family == 'global' or family in REGISTRY[i]['analysis_families']]
    if not candidates:
        raise SelectionError('no declared inner policy candidates')
    best = max(stats[i]['mean_score'] for i in candidates)
    tied = [i for i in candidates if abs(stats[i]['mean_score'] - best) <= 1e-12]
    return min(tied, key=lambda i: preference(i, stats[i]['mean_fraction']))


def derive_deployment(choices):
    """Accept only inner summaries, never outer outcomes or full-data targets."""
    matched = [row for row in choices if row['role'] == 'development-matched']
    if len(matched) != 5 or len({row['outer_id'] for row in matched}) != 5:
        raise SelectionError('deployment derivation requires five complete matched inner choices')
    result = {}
    for family in FAMILIES:
        counts = Counter(row['winners'][family] for row in matched)
        top = max(counts.values())
        modal = [i for i, count in counts.items() if count == top]
        aggregate = {i: {'mean_score': statistics.mean(row['stats'][i]['mean_score'] for row in matched),
                          'mean_fraction': statistics.mean(row['stats'][i]['mean_fraction'] for row in matched)}
                     for i in modal}
        winner = choose(aggregate, family)
        result[family] = {'policy_id': winner, 'policy': REGISTRY[winner],
                           'frequency': counts[winner], 'frequencies': dict(sorted(counts.items())),
                           'modal_aggregate_inner': aggregate,
                           'derivation': 'mode of five matched inner-only complete winners; aggregate fifteen-inner tie'}
    return result


def development_context():
    config, _ = final_config(ROOT / 'experiments/finalization.json')
    context, semantic_config, checksum, _ = load_accepted_context(config)
    store, _, _ = accepted_embedding_store(config, context, semantic_config, checksum)
    return context, store


def prediction_index(run, protocol):
    index = read_json(Path(run) / 'predictions/index.json')
    if (index.get('protocol_identity') != protocol['identity']
            or index.get('identity') != fingerprint(index.get('units'))
            or len(index.get('units', [])) != 40
            or len({u['partition_id'] for u in index['units']}) != 40):
        raise SelectionError('complete matching forty-boundary predictions required')
    return index


def load_unit(run, index, partition, context, store):
    unit = next((u for u in index['units'] if u['partition_id'] == partition['id']), None)
    if unit is None or unit['predict_ids'] != list(partition['validation_ids']):
        raise SelectionError('missing/wrong prediction boundary')
    expected_path = f'predictions/{partition["id"]}.json'
    if unit['path'] != expected_path:
        raise SelectionError('utility path differs from frozen boundary')
    path = Path(run) / expected_path
    if sha256(path) != unit['sha256']:
        raise SelectionError('utility bytes drift')
    development_records(context, partition['train_ids'])
    development_records(context, partition['validation_ids'])
    material = utility_material(partition, context.guard.labels_for(partition['train_ids']), store)
    bundle = cached_unit(path, material)
    if bundle is None or fingerprint(bundle.payload()) != unit['utility_identity']:
        raise SelectionError('utility scientific identity drift')
    return bundle


def inner_choices(context, store, run, index, outer):
    parts = [p for p in context.inner['partitions'] if p['parent_outer_id'] == outer['id']]
    if len(parts) != 3:
        raise SelectionError('exactly three inner boundaries required per outer')
    sweeps, receipts = [], []
    for p in parts:
        if (set(p['train_ids']) | set(p['validation_ids'])) & set(outer['validation_ids']):
            raise SelectionError('inner boundary touches its outer reporting labels')
        bundle = load_unit(run, index, p, context, store)
        truth = context.guard.labels_for(p['validation_ids'])
        sweeps.append(controlled_sweep(bundle, truth))
        receipts.append({'partition_id': p['id'], 'utility_identity': fingerprint(bundle.payload()),
                         'training_ids_sha256': fingerprint(p['train_ids']),
                         'predict_ids_sha256': fingerprint(p['validation_ids'])})
    stats = {i: {'mean_score': statistics.mean(s[i]['metrics']['score'] for s in sweeps),
                  'mean_fraction': statistics.mean(s[i]['metrics']['selection_fraction'] for s in sweeps),
                  'inner_scores': [s[i]['metrics']['score'] for s in sweeps]}
             for i in REGISTRY}
    return {'outer_id': outer['id'], 'role': outer['role'], 'stats': stats,
            'winners': {f: choose(stats, f) for f in FAMILIES}, 'boundaries': receipts}


def tune(config, checksum, run):
    run = Path(run)
    protocol, _ = require_replay(config, checksum, run)
    if (run / 'comparison.json').exists() and not (run / 'inner-choices.json').exists():
        raise SelectionError('cannot introduce inner choices after outer comparison')
    context, store = development_context()
    index = prediction_index(run, protocol)
    outer = {p['id']: p for p in context.manifest['partitions'] if p['role'] != 'reserved-final'}
    choices = [inner_choices(context, store, run, index, outer[i]) for i in config['outer_order']]
    document = {'protocol_identity': protocol['identity'], 'prediction_identity': index['identity'],
                'choices': choices, 'deployment': derive_deployment(choices),
                'evidence': 'inner-only policy selection on historically reused overlapping complements'}
    document['identity'] = fingerprint(document)
    path = run / 'inner-choices.json'
    if path.exists():
        if read_json(path) != document:
            raise SelectionError('inner choices changed after sealing')
    else:
        write_json(path, document, run)
    return document


def verified_choices(run, protocol, index):
    document = read_json(Path(run) / 'inner-choices.json')
    identity = document.pop('identity', None)
    if (identity != fingerprint(document) or document['protocol_identity'] != protocol['identity']
            or document['prediction_identity'] != index['identity']
            or len(document['choices']) != 10):
        raise SelectionError('inner choice seal changed or incomplete')
    if document['deployment'] != derive_deployment(document['choices']):
        raise SelectionError('deployment tuple differs from sealed inner derivation')
    document['identity'] = identity
    return document
