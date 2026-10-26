"""Inner-only representation selection, sealed before new outer scoring."""
from __future__ import annotations

import math
from pathlib import Path
import statistics

from ..inclusion_head.policy import metrics
from ..splits import fingerprint
from .config import RepresentationError, protocol_defaults, read_json
from .io import write_json
from .population import DevelopmentScope
from .predictions import load_predictions
from .protocol import seal, verify_seal


def preference(means):
    if not means or set(means) - set('ABCD') or any(not math.isfinite(v) for v in means.values()):
        raise RepresentationError('representation preference requires complete finite inner means')
    remaining, order = dict(means), []
    while remaining:
        best = max(remaining.values())
        close = [c for c, value in remaining.items() if best - value <= 0.001]
        chosen = min(close, key=lambda c: ('ABCD'.index(c), c))
        order.append(chosen)
        del remaining[chosen]
    return order


def build_choices(protocol_identity, rows, outer_to_inner, candidates):
    config = protocol_defaults()
    if (set(outer_to_inner) != set(config['outer_order']) or not candidates
            or candidates[0] != 'A' or len(candidates) != len(set(candidates))
            or set(candidates) - set('ABCD')
            or any(len(v) != 3 or len(set(v)) != 3 for v in outer_to_inner.values())):
        raise RepresentationError('choices require ten outers, three inners each, and the sealed feasible candidates')
    expected = {(c, inner) for c in candidates for inners in outer_to_inner.values() for inner in inners}
    if len(expected) != 30 * len(candidates):
        raise RepresentationError('inner partitions must be unique across parent outers')
    observed = {}
    for row in rows:
        key = row['candidate'], row['partition_id']
        if key not in expected or key in observed or not math.isfinite(row['metrics']['score']):
            raise RepresentationError('unknown/duplicate/nonfinite inner result')
        observed[key] = row['metrics']['score']
    if set(observed) != expected:
        raise RepresentationError('missing feasible-candidate inner result')
    means = {outer: {c: statistics.mean(observed[c, i] for i in inners) for c in candidates}
             for outer, inners in outer_to_inner.items()}
    matched = [inner for outer in config['outer_order'] if outer.startswith('development-matched-')
               for inner in outer_to_inner[outer]]
    if len(matched) != 15:
        raise RepresentationError('deployment preference requires fifteen matched inners')
    deployment_means = {c: statistics.mean(observed[c, i] for i in matched) for c in candidates}
    return seal({'schema_version': 1, 'protocol_identity': protocol_identity,
                 'state': 'inner-choices-sealed', 'candidates': candidates,
                 'outer_winners': {outer: preference(means[outer])[0] for outer in config['outer_order']},
                 'outer_inner_means': means, 'deployment_inner_means': deployment_means,
                 'deployment_preference': preference(deployment_means),
                 'inner_results_identity': fingerprint(rows),
                 'selection_rule': config['selection']})


def publish_equal(path, document, run):
    path = Path(path)
    if path.exists():
        if read_json(path) != document:
            raise RepresentationError(f'immutable stage output disagrees: {path}')
    else:
        write_json(path, document, run)


def choose(run):
    run = Path(run)
    if (run / 'comparison.json').exists() and not (run / 'choices.json').exists():
        raise RepresentationError('cannot derive inner choices after outer comparison')
    protocol, accepted, units, predictions, index, _ = load_predictions(run)
    context = accepted['context']
    scope = DevelopmentScope.from_context(context)
    rows, outer_to_inner = [], {outer: [] for outer in protocol['configuration']['outer_order']}
    for partition in context.inner['partitions']:
        parent = partition['parent_outer_id']
        outer_to_inner[parent].append(partition['id'])
        truth = scope.labels_for(partition['validation_ids'], context.guard)
        original = units[partition['id']]
        for candidate in predictions:
            payload = predictions[candidate][partition['id']]
            result = metrics(payload['ids'], original['gain'].expected_gain, payload['p_positive'], truth)
            rows.append({'candidate': candidate, 'partition_id': partition['id'],
                         'parent_outer_id': parent, 'metrics': result['metrics']})
    inner = seal({'schema_version': 1, 'protocol_identity': protocol['scientific_protocol']['identity'],
                  'prediction_index_identity': index['identity'], 'rows': rows})
    choices = build_choices(protocol['scientific_protocol']['identity'], rows, outer_to_inner,
                             list(predictions))
    publish_equal(run / 'inner-results.json', inner, run)
    publish_equal(run / 'choices.json', choices, run)
    return choices
