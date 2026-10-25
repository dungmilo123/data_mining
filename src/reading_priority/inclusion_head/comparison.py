"""Canonical paired outer evidence and reporting-only diagnostics."""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import statistics

from ..metric import evaluate
from ..semantic import development_records
from ..splits import fingerprint
from .config import FAMILIES, InclusionError, REGISTRY
from .diagnostics import (classification, example_details, reliability, selection)
from .imports import unit_by_partition
from .io import publish, read_json, write_json
from .policy import apply
from .predictions import load_unit as load_inclusion_unit, verified_index
from .references import development_context, verify_incumbent_bundle
from .replay import require_replay
from .tuning import verified_choices


ROLES = ('development-matched', 'development-general')
METRICS = ('q', 'r', 'score', 'n_selected', 'selection_fraction',
           'n_worthwhile_recovered')


def distribution(values):
    values = list(values)
    return {'n': len(values), 'values': values,
            'mean': statistics.mean(values) if values else None,
            'sample_sd': statistics.stdev(values) if len(values) > 1 else (
                0.0 if values else None),
            'median': statistics.median(values) if values else None,
            'min': min(values) if values else None, 'max': max(values) if values else None,
            'positive': sum(value > 1e-12 for value in values),
            'negative': sum(value < -1e-12 for value in values),
            'tied': sum(abs(value) <= 1e-12 for value in values)}


def aggregate(rows, reference):
    if ([row['outer_id'] for row in rows] != [row['outer_id'] for row in reference]
            or len(rows) != 10):
        raise InclusionError('paired evidence requires exact aligned ten outer folds')
    output = {'summary': {}, 'paired': {}}
    for role in ROLES:
        pairs = [(left, right) for left, right in zip(rows, reference)
                 if left['role'] == role]
        if (len(pairs) != 5
                or any(left['role'] != right['role'] or left['ids'] != right['ids']
                       for left, right in pairs)):
            raise InclusionError('five complete aligned folds per geometry required')
        output['summary'][role] = {
            metric: distribution(left['metrics'][metric] for left, _ in pairs)
            for metric in METRICS}
        paired = {metric: distribution(left['metrics'][metric] - right['metrics'][metric]
                                      for left, right in pairs)
                  for metric in ('q', 'r', 'score')}
        paired['jaccard'] = distribution(
            left['selection']['overlap']['jaccard'] for left, _ in pairs)
        paired['high_value_exclusion_rate'] = distribution(
            left['selection']['high_value_exclusion_rate']
            - right['selection']['high_value_exclusion_rate']
            for left, right in pairs)
        paired['venues'] = {}
        for venue in ('cav', 'lics'):
            changes = {}
            for field in ('recall', 'high_value_exclusion_rate'):
                values = []
                for left, right in pairs:
                    first = left['selection']['venues'].get(venue, {}).get(field)
                    second = right['selection']['venues'].get(venue, {}).get(field)
                    if first is not None and second is not None:
                        values.append(first - second)
                changes[field] = distribution(values)
            paired['venues'][venue] = changes
        output['paired'][role] = paired
    output['appearances'] = len([identity for row in rows for identity in row['ids']])
    output['unique_papers'] = len({identity for row in rows for identity in row['ids']})
    output['error_counts'] = {}
    for role in ROLES:
        grouped = [row['selection'].get('error_ids', {}) for row in rows
                   if row['role'] == role]
        output['error_counts'][role] = {}
        for category in sorted({key for group in grouped for key in group}):
            identities = [identity for group in grouped
                          for identity in group.get(category, [])]
            output['error_counts'][role][category] = {
                'appearances': len(identities), 'unique': len(set(identities))}
    return output


def _probabilities(ids, payload):
    if tuple(payload['ids']) != tuple(ids):
        raise InclusionError('inclusion payload IDs differ from the outer boundary')
    return dict(zip(ids, payload['p_positive']))


def _raw(ids, payload):
    return dict(zip(ids, payload['raw_scores']))


def _examples(ids, truth, gain, probability, raw, raw_kind, selected,
              incumbent_selected, records, incumbent_auc, candidate_auc, score_delta):
    selected_set, incumbent_set = set(selected), set(incumbent_selected)
    additions = sorted(selected_set - incumbent_set)
    removals = sorted(incumbent_set - selected_set)
    differences = sorted(selected_set ^ incumbent_set)
    categories = {
        'recovered_worthwhile': [identity for identity in additions
                                 if truth[identity] > 1],
        'new_false_inclusions': [identity for identity in additions
                                 if truth[identity] == 1],
        'high_value_exclusions': [identity for identity in ids
                                  if identity not in selected_set
                                  and truth[identity] in (4, 5)],
        'cav_lics_differences': [identity for identity in differences
                                 if records[identity].venue in ('cav', 'lics')],
        'calibration_only': [identity for identity in ids
                             if abs(float(probability[identity]) - float(raw[identity])) >= 0.1
                             and (identity in selected_set) == (identity in incumbent_set)],
    }
    result = {}
    for name, members in categories.items():
        result[name] = [example_details(ids, truth, gain, probability, raw, raw_kind,
                                        selected, incumbent_selected, records, identity)
                        for identity in members[:20]]
        result[f'{name}_count'] = len(members)
    result['classification_without_score'] = {
        'incumbent_roc_auc': incumbent_auc,
        'candidate_roc_auc': candidate_auc,
        'paired_score_delta': score_delta,
        'flag': (incumbent_auc is not None and candidate_auc is not None
                 and candidate_auc > incumbent_auc and score_delta <= 0.0),
    }
    return result


def render(document):
    lines = ['# Change 09 inclusion-head comparison', '',
             'Nested inner-selected procedures are primary evidence. Fixed deployment replays',
             'are descriptive development-selected evidence on reused overlapping holdouts.',
             'Selection count and raw-gain order are frozen; Q/R changes come only from which',
             'papers enter the mask. Private performance is unknown.', '',
             '| Stream | Geometry | Q | R | Score ± SD | Delta | Selected fraction | Jaccard |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for name, stream in document['streams'].items():
        for role in ROLES:
            summary = stream['summary'][role]
            paired = stream['paired'][role]
            lines.append(
                f"| {name} | {role} | {summary['q']['mean']:.6f} | "
                f"{summary['r']['mean']:.6f} | "
                f"{summary['score']['mean']:.6f} ± {summary['score']['sample_sd']:.6f} | "
                f"{paired['score']['mean']:+.6f} | "
                f"{summary['selection_fraction']['mean']:.4f} | "
                f"{paired['jaccard']['mean']:.4f} |")
    lines += ['', 'Diagnostics are reporting-only and cannot promote a candidate without',
              'a paired competition-score improvement. Reused development complements',
              'overlap and are not independent observations.', '']
    return '\n'.join(lines)


def compare(config, checksum, run):
    run = Path(run)
    protocol, _ = require_replay(config, checksum, run)
    index = verified_index(run, protocol)
    seal = verified_choices(run, protocol, index)  # Before loading outer truth.
    context, _ = development_context()
    accepted, _, _ = verify_incumbent_bundle(config)
    gain_units = unit_by_partition(accepted)
    records = {paper.id: paper for paper in context.papers}
    partitions = {partition['id']: partition
                  for partition in context.manifest['partitions']
                  if partition['role'] != 'reserved-final'}
    choices = {row['outer_id']: row for row in seal['choices']}
    streams = {'incumbent': []}
    streams.update({f'{layer}:{family}': [] for layer in ('nested', 'deployment')
                    for family in FAMILIES})
    diagnostics = {name: [] for name in streams}
    calibration = {name: [] for name in streams}
    errors = {name: [] for name in streams}
    for identity in config['outer_order']:
        partition = partitions[identity]
        gain_unit = gain_units[identity]
        ids = tuple(gain_unit['ids'])
        development_records(context, ids)
        if ids != tuple(partition['validation_ids']):
            raise InclusionError('gain unit IDs differ from the outer partition')
        truth = context.guard.labels_for(ids)
        gains = dict(zip(ids, gain_unit['gain'].expected_gain))
        incumbent_payload = load_inclusion_unit(run, index, identity, 'A', protocol)
        incumbent_probability = _probabilities(ids, incumbent_payload)
        incumbent_raw = _raw(ids, incumbent_payload)
        incumbent = apply(ids, gains, incumbent_probability)
        incumbent_selection = selection(ids, incumbent['selected_ids'],
                                        incumbent['selected_ids'], truth, records)
        incumbent_classification = classification(
            ids, truth, [incumbent_probability[i] for i in ids],
            [incumbent_raw[i] for i in ids], incumbent_payload['raw_kind'])
        incumbent_metrics = evaluate(truth.items(), incumbent['priority'].items()).__dict__
        policies = {'incumbent': 'A'}
        policies.update({f'nested:{family}': choices[identity]['winners'][family]
                         for family in FAMILIES})
        policies.update({f'deployment:{family}': seal['deployment'][family]['config_id']
                         for family in FAMILIES})
        for name, candidate_id in policies.items():
            payload = (incumbent_payload if candidate_id == 'A'
                       else load_inclusion_unit(run, index, identity, candidate_id, protocol))
            probabilities = _probabilities(ids, payload)
            raw = _raw(ids, payload)
            result = apply(ids, gains, probabilities)
            metrics = evaluate(truth.items(), result['priority'].items()).__dict__
            selected = result['selected_ids']
            selection_document = selection(
                ids, selected, incumbent['selected_ids'], truth, records)
            classification_document = classification(
                ids, truth, [probabilities[i] for i in ids],
                [raw[i] for i in ids], payload['raw_kind'])
            calibration_document = {
                'outer_id': identity, 'role': partition['role'],
                'reliability': classification_document['reliability'],
                'slope': classification_document['calibration_slope'],
                'intercept': classification_document['calibration_intercept'],
                'ece': classification_document['ece'],
                'raw_rank_equivalent': classification_document['raw_rank_equivalent'],
            }
            row = {'outer_id': identity, 'role': partition['role'],
                   'ids': list(ids), 'candidate_id': candidate_id,
                   'selected_ids': selected,
                   'metrics': metrics, 'selection': selection_document}
            streams[name].append(row)
            diagnostics[name].append({
                'outer_id': identity, 'role': partition['role'],
                'candidate_id': candidate_id,
                'classification': classification_document,
                'selection_summary': {
                    key: selection_document[key] for key in (
                        'overlap', 'rating1_included', 'rating1_inclusion_rate',
                        'false_exclusions', 'false_exclusion_rates',
                        'high_value_exclusion_rate')},
            })
            calibration[name].append(calibration_document)
            if name != 'incumbent':
                errors[name].append({
                    'outer_id': identity, 'role': partition['role'],
                    'candidate_id': candidate_id,
                    'examples': _examples(
                        ids, truth, gains, probabilities, raw, payload['raw_kind'],
                        selected, incumbent['selected_ids'], records,
                        incumbent_classification['roc_auc'],
                        classification_document['roc_auc'],
                        metrics['score'] - incumbent_metrics['score']),
                })
    document = {
        'protocol_identity': protocol['identity'],
        'inner_choices_identity': seal['identity'],
        'inclusion_index_identity': index['scientific_identity'],
        'streams': {
            name: {'rows': rows, **aggregate(rows, streams['incumbent']),
                   'evidence': 'nested inner-selected procedure'
                   if name.startswith('nested:') else
                   'descriptive fixed deployment replay'}
            for name, rows in streams.items()},
        'independent_observations': False, 'private_performance': 'unknown',
        'policy_id': config['policy']['id'],
        'note': 'selection count and raw-gain order are fixed; only the mask changes',
    }
    document['identity'] = fingerprint(document)
    products = {
        'comparison.json': document,
        'diagnostics.json': {
            'protocol_identity': protocol['identity'],
            'streams': diagnostics,
            'note': 'reporting-only; no diagnostic can promote a candidate',
        },
        'calibration.json': {
            'protocol_identity': protocol['identity'],
            'streams': calibration,
            'note': 'raw versus calibrated; rank metrics and scale metrics separated',
        },
        'errors.json': {
            'protocol_identity': protocol['identity'],
            'streams': errors,
            'error_counts': {name: document['streams'][name]['error_counts']
                             for name in streams},
            'appearances': {name: document['streams'][name]['appearances']
                            for name in streams},
            'unique_papers': {name: document['streams'][name]['unique_papers']
                              for name in streams},
        },
    }
    for name, value in products.items():
        path = run / name
        if path.exists():
            if read_json(path) != value:
                raise InclusionError(f'completed comparison product drift: {name}')
        else:
            write_json(path, value, run)
    text = render(document).encode()
    if (run / 'comparison.md').exists():
        if (run / 'comparison.md').read_bytes() != text:
            raise InclusionError('comparison Markdown drift')
    else:
        publish(run / 'comparison.md', text, run)
    return document
