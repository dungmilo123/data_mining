"""Canonical paired fixed-head and genuinely inner-selected outer evidence."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import statistics

from ..inclusion_head.policy import apply
from ..metric import evaluate
from ..splits import fingerprint
from .config import RepresentationError, protocol_defaults, read_json
from .population import DevelopmentScope
from .predictions import load_predictions
from .protocol import require_outer_choices, seal, verify_seal
from .selection import build_choices, publish_equal


def distribution(values):
    values = list(values)
    if not values or any(v is None for v in values):
        return {'n': len(values), 'mean': None, 'reason': 'missing/undefined required value'}
    return {'n': len(values), 'mean': statistics.mean(values), 'median': statistics.median(values),
            'sd': statistics.stdev(values) if len(values) > 1 else 0.0,
            'min': min(values), 'max': max(values), 'range': max(values) - min(values),
            'values': values, 'positive_folds': sum(v > 1e-12 for v in values)}


def rates(ids, truth, selected, papers):
    result = {}
    for venue in ('overall', 'cav', 'lics'):
        members = [i for i in ids if venue == 'overall' or papers[i].venue == venue]
        positives = [i for i in members if truth[i] > 1]
        high = [i for i in members if truth[i] in (4, 5)]
        recovered = sum(i in selected for i in positives)
        excluded_high = sum(i not in selected for i in high)
        result[venue] = {'worthwhile': len(positives), 'recovered': recovered,
                         'recall': recovered / len(positives) if positives else None,
                         'recall_reason': None if positives else 'no worthwhile papers in full stratum',
                         'high_value': len(high), 'excluded_high_value': excluded_high,
                         'high_value_exclusion_rate': excluded_high / len(high) if high else None,
                         'high_value_reason': None if high else 'no rating-4/5 papers in full stratum'}
    return result


def score_fold(candidate, partition, payload, gain, truth, papers):
    ids = tuple(payload['ids'])
    if (len(ids) != 298 or ids != tuple(partition['validation_ids'])
            or len(set(ids)) != 298 or set(truth) != set(ids) or not set(ids) <= set(papers)
            or len(gain) != len(ids)):
        raise RepresentationError('outer scoring requires exactly 298 aligned identities, truth and gains')
    selected = apply(ids, gain, payload['p_positive'])
    if selected['n_selected'] != 209:
        raise RepresentationError('fixed policy must select exactly 209 per outer')
    metrics = evaluate(truth.items(), selected['priority'].items()).__dict__
    return {'candidate': candidate, 'outer_id': partition['id'], 'role': partition['role'],
            'ids': list(ids), 'gain_values_sha256': fingerprint([list(ids), list(gain)]),
            'metrics': metrics, 'selection': selected,
            'rates': rates(ids, truth, set(selected['selected_ids']), papers)}


def summarize_stream(rows, baseline):
    order = protocol_defaults()['outer_order']
    if ([r['outer_id'] for r in rows] != order
            or [r['outer_id'] for r in baseline] != order):
        raise RepresentationError('paired comparison requires ten aligned ordered folds')
    for row, original in zip(rows, baseline):
        if (row['ids'] != original['ids'] or row['gain_values_sha256'] != original['gain_values_sha256']):
            raise RepresentationError('paired candidates have misaligned IDs or changed gain bytes')
        common = set(row['selection']['selected_ids']) & set(original['selection']['selected_ids'])
        if ([i for i in row['selection']['selected_ids'] if i in common]
                != [i for i in original['selection']['selected_ids'] if i in common]):
            raise RepresentationError('common-selected raw-gain order changed')
    result = {}
    for geometry in ('matched', 'general'):
        pairs = [(r, b) for r, b in zip(rows, baseline) if r['role'] == f'development-{geometry}']
        if len(pairs) != 5:
            raise RepresentationError('each geometry requires exactly five aligned folds')
        metrics = {key: distribution(r['metrics'][key] for r, _ in pairs)
                   for key in ('q', 'r', 'score', 'selection_fraction')}
        paired = {key: distribution(r['metrics'][key] - b['metrics'][key] for r, b in pairs)
                  for key in ('q', 'r', 'score')}
        rate_deltas = {}
        for venue in ('overall', 'cav', 'lics'):
            rate_deltas[venue] = {}
            for key in ('recall', 'high_value_exclusion_rate'):
                deltas = [None if r['rates'][venue][key] is None or b['rates'][venue][key] is None
                          else r['rates'][venue][key] - b['rates'][venue][key] for r, b in pairs]
                rate_deltas[venue][key] = distribution(deltas)
        result[geometry] = {'metrics': metrics, 'paired_deltas': paired,
                            'rate_deltas': rate_deltas,
                            'fold_order': [r['outer_id'] for r, _ in pairs],
                            'common_selected_order_invariant': True}
    return result


def compare(run):
    run = Path(run)
    protocol, accepted, units, predictions, index, _ = load_predictions(run)
    scientific = protocol['scientific_protocol']
    choices = require_outer_choices(scientific, read_json(run / 'choices.json'))
    inner = read_json(run / 'inner-results.json')
    verify_seal(inner)
    outer_to_inner = {outer: [] for outer in protocol['configuration']['outer_order']}
    for p in accepted['context'].inner['partitions']:
        outer_to_inner[p['parent_outer_id']].append(p['id'])
    if (inner['prediction_index_identity'] != index['identity'] or choices != build_choices(
            scientific['identity'], inner['rows'], outer_to_inner, list(predictions))):
        raise RepresentationError('inner choices do not replay from the sealed predictions')
    context = accepted['context']
    scope = DevelopmentScope.from_context(context)
    papers = {p.id: p for p in context.papers if p.id not in context.reserved}
    streams = {candidate: [] for candidate in predictions}
    streams['nested-selector'] = []
    for outer in protocol['configuration']['outer_order']:
        partition = units[outer]['partition']
        truth = scope.labels_for(partition['validation_ids'], context.guard)
        fold = {}
        for candidate in predictions:
            row = score_fold(candidate, partition, predictions[candidate][outer],
                              units[outer]['gain'].expected_gain, truth, papers)
            streams[candidate].append(row)
            fold[candidate] = row
        nested = deepcopy(fold[choices['outer_winners'][outer]])
        nested['chosen_representation'] = nested['candidate']
        nested['candidate'] = 'nested-selector'
        streams['nested-selector'].append(nested)
    document = seal({'schema_version': 1, 'scientific_protocol_identity': scientific['identity'],
                     'choices_identity': choices['identity'], 'streams': streams,
                     'summaries': {name: summarize_stream(rows, streams['A']) for name, rows in streams.items()},
                     'fixed_head_singleton_and_fixed_deployment': 'identical predictions, not independent evidence',
                     'holdouts': 'historically reused and overlapping; descriptive paired comparisons',
                     'state': 'outer-comparison-complete'})
    publish_equal(run / 'comparison.json', document, run)
    return document
