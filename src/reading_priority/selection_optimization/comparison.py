"""Canonical paired outer evidence; never selects new policy parameters."""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import statistics

from ..metric import evaluate
from ..splits import fingerprint
from .config import REFERENCE_ID, SelectionError
from .io import publish, read_json, write_json
from .policies import apply, controlled_sweep, diagnostics
from .replay import require_replay
from .tuning import (FAMILIES, development_context, load_unit, prediction_index,
                     verified_choices)


ROLES = ('development-matched', 'development-general')
METRICS = ('q', 'r', 'score', 'n_selected', 'selection_fraction', 'n_worthwhile_recovered')


def distribution(values):
    values = list(values)
    return {'n': len(values), 'values': values,
            'mean': statistics.mean(values) if values else None,
            'sample_sd': statistics.stdev(values) if len(values) > 1 else (0.0 if values else None),
            'median': statistics.median(values) if values else None,
            'min': min(values) if values else None, 'max': max(values) if values else None,
            'positive': sum(v > 1e-12 for v in values),
            'negative': sum(v < -1e-12 for v in values),
            'tied': sum(abs(v) <= 1e-12 for v in values)}


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def errors(ids, selection, truth, records, incumbent):
    selected = set(selection['selected_ids'])
    reference = set(incumbent['selected_ids'])
    by_rating = Counter(truth.values())
    included = Counter(truth[i] for i in selected)
    excluded = Counter(truth[i] for i in ids if i not in selected)
    weights = {i: 1 / math.log2(rank + 2) for rank, i in enumerate(selection['selected_ids'])}
    denominator = math.fsum(weights.values())
    venues = {}
    for venue in sorted({records[i].venue for i in ids}):
        members = [i for i in ids if records[i].venue == venue]
        worthwhile = sum(truth[i] > 1 for i in members)
        recovered = sum(truth[i] > 1 and i in selected for i in members)
        high = sum(truth[i] in (4, 5) for i in members)
        high_excluded = sum(truth[i] in (4, 5) and i not in selected for i in members)
        venues[venue] = {'n': len(members), 'worthwhile': worthwhile, 'recovered': recovered,
                         'recall': rate(recovered, worthwhile), 'high_value': high,
                         'high_value_excluded': high_excluded,
                         'high_value_exclusion_rate': rate(high_excluded, high),
                         'rating1_included': sum(truth[i] == 1 and i in selected for i in members),
                         'global_q_contribution': rate(math.fsum(
                             weights[i] * (truth[i] - 1) / 4 for i in members if i in selected), denominator) or 0.0}
    def examples(members):
        ordered = sorted(members, key=lambda i: (records[i].venue not in ('cav', 'lics'), i))[:10]
        return [{'id': i, 'title': records[i].title, 'venue': records[i].venue, 'label': truth[i]} for i in ordered]
    union = selected | reference
    return {'rating_counts': {str(k): v for k, v in sorted(by_rating.items())}, 'rating1_included': included[1],
            'rating1_inclusion_rate': rate(included[1], by_rating[1]),
            'false_exclusions': {str(r): excluded[r] for r in range(2, 6)},
            'false_exclusion_rates': {str(r): rate(excluded[r], by_rating[r]) for r in range(2, 6)},
            'high_value_exclusion_rate': rate(excluded[4] + excluded[5], by_rating[4] + by_rating[5]),
            'error_ids': {'rating1_included': sorted(i for i in selected if truth[i] == 1),
                          **{f'rating{r}_excluded': sorted(i for i in ids if i not in selected and truth[i] == r)
                             for r in range(2, 6)},
                          'rating45_excluded': sorted(i for i in ids if i not in selected and truth[i] in (4, 5))},
            'venues': venues, 'overlap': {'intersection': len(selected & reference),
                                         'union': len(union), 'jaccard': rate(len(selected & reference), len(union)) or (1.0 if not union else 0.0),
                                         'additions': sorted(selected - reference), 'removals': sorted(reference - selected)},
            'examples': {'false_additions': examples(i for i in selected - reference if truth[i] == 1),
                         'false_removals': examples(i for i in reference - selected if truth[i] > 1),
                         'high_value_exclusions': examples(i for i in ids if i not in selected and truth[i] in (4, 5))}}


def aggregate(rows, reference):
    if [r['outer_id'] for r in rows] != [r['outer_id'] for r in reference] or len(rows) != 10:
        raise SelectionError('paired evidence requires exact aligned ten outer folds')
    output = {'summary': {}, 'paired': {}}
    for role in ROLES:
        pairs = [(a, b) for a, b in zip(rows, reference) if a['role'] == role]
        if len(pairs) != 5 or any(a['role'] != b['role'] or a['ids'] != b['ids'] for a, b in pairs):
            raise SelectionError('five complete aligned folds per geometry required')
        output['summary'][role] = {m: distribution(a['metrics'][m] for a, _ in pairs) for m in METRICS}
        paired = {m: distribution(a['metrics'][m] - b['metrics'][m] for a, b in pairs) for m in ('q', 'r', 'score')}
        paired['jaccard'] = distribution(a['errors']['overlap']['jaccard'] for a, _ in pairs)
        paired['venues'] = {}
        for venue in ('cav', 'lics'):
            changes = {}
            for field in ('recall', 'high_value_exclusion_rate'):
                values = []
                for a, b in pairs:
                    left = a['errors']['venues'].get(venue, {}).get(field)
                    right = b['errors']['venues'].get(venue, {}).get(field)
                    if left is not None and right is not None:
                        values.append(left - right)
                changes[field] = distribution(values)
            paired['venues'][venue] = changes
        output['paired'][role] = paired
    output['appearances'] = len([i for row in rows for i in row['ids']])
    output['unique_papers'] = len({i for row in rows for i in row['ids']})
    output['error_counts'] = {}
    for role in ROLES:
        grouped = [row['errors'].get('error_ids', {}) for row in rows if row['role'] == role]
        output['error_counts'][role] = {}
        for category in sorted({k for group in grouped for k in group}):
            ids = [i for group in grouped for i in group.get(category, [])]
            output['error_counts'][role][category] = {'appearances': len(ids), 'unique': len(set(ids))}
    return output


def render(document):
    lines = ['# Change 08 paired policy comparison', '',
             'Nested inner-selected procedures are primary evidence. Fixed deployment replays',
             'are descriptive development-selected evidence on reused overlapping holdouts.',
             'Adaptive counts are a model-implied heuristic; Private performance is unknown.', '',
             '| Stream | Geometry | Q | R | Score ± SD | Delta | Selected fraction |',
             '|---|---|---:|---:|---:|---:|---:|']
    for name, stream in document['streams'].items():
        for role in ROLES:
            s, p = stream['summary'][role], stream['paired'][role]
            lines.append(f"| {name} | {role} | {s['q']['mean']:.6f} | {s['r']['mean']:.6f} | "
                         f"{s['score']['mean']:.6f} ± {s['score']['sample_sd']:.6f} | "
                         f"{p['score']['mean']:+.6f} | {s['selection_fraction']['mean']:.4f} |")
    lines += ['', 'Sensitivity rows and the conditional best-prefix oracle are descriptive',
              'diagnostics, not another policy selection path or a global optimal-mask bound.', '']
    return '\n'.join(lines)


def compare(config, checksum, run):
    run = Path(run)
    protocol, _ = require_replay(config, checksum, run)
    index = prediction_index(run, protocol)
    seal = verified_choices(run, protocol, index)  # Before loading outer truth.
    context, store = development_context()
    records = {p.id: p for p in context.papers}
    partitions = {p['id']: p for p in context.manifest['partitions'] if p['role'] != 'reserved-final'}
    choices = {c['outer_id']: c for c in seal['choices']}
    streams = {'incumbent': []}
    streams.update({f'{layer}:{family}': [] for layer in ('nested', 'deployment') for family in FAMILIES})
    sensitivity, controls = [], []
    for identity in config['outer_order']:
        part = partitions[identity]
        bundle = load_unit(run, index, part, context, store)
        incumbent = apply(bundle, REFERENCE_ID)
        truth = context.guard.labels_for(bundle.ids)
        policies = {'incumbent': REFERENCE_ID}
        policies.update({f'nested:{f}': choices[identity]['winners'][f] for f in FAMILIES})
        policies.update({f'deployment:{f}': seal['deployment'][f]['policy_id'] for f in FAMILIES})
        for name, policy_id in policies.items():
            result = apply(bundle, policy_id)
            streams[name].append({'outer_id': identity, 'role': part['role'], 'ids': list(bundle.ids),
                                   'policy_id': policy_id, 'selected_ids': result['selected_ids'],
                                   'metrics': evaluate(truth.items(), result['priority'].items()).__dict__,
                                   'errors': errors(bundle.ids, result, truth, records, incumbent)})
        sensitivity.append({'outer_id': identity, 'role': part['role'], 'policies': controlled_sweep(bundle, truth)})
        controls.append({'outer_id': identity, 'role': part['role'], **diagnostics(bundle, truth)})
    document = {'protocol_identity': protocol['identity'], 'inner_choices_identity': seal['identity'],
                'prediction_identity': index['identity'], 'streams': {
                    name: {'rows': rows, **aggregate(rows, streams['incumbent']),
                           'evidence': 'nested inner-selected procedure' if name.startswith('nested:') else
                           'descriptive fixed deployment replay'} for name, rows in streams.items()},
                'independent_observations': False, 'private_performance': 'unknown'}
    document['identity'] = fingerprint(document)
    products = {'comparison.json': document,
                'policy-sensitivity.json': {'eligible': False, 'rows': sensitivity, 'controls': controls},
                'errors.json': {name: {'rows': [r['errors'] for r in rows],
                                      'appearances': len([i for r in rows for i in r['ids']]),
                                      'unique_papers': len({i for r in rows for i in r['ids']}),
                                      'error_counts': document['streams'][name]['error_counts']}
                                for name, rows in streams.items()}}
    for name, value in products.items():
        path = run / name
        if path.exists():
            if read_json(path) != value:
                raise SelectionError(f'completed comparison product drift: {name}')
        else:
            write_json(path, value, run)
    text = render(document).encode()
    if (run / 'comparison.md').exists():
        if (run / 'comparison.md').read_bytes() != text:
            raise SelectionError('comparison Markdown drift')
    else:
        publish(run / 'comparison.md', text, run)
    return document
