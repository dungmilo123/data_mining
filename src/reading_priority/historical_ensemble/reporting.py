"""Fit-free paired reports, error analysis, audit and advisory recommendation."""
from __future__ import annotations

from copy import deepcopy
import math
import random
import statistics

import numpy as np

from ..classical import METRICS
from ..metric import evaluate
from ..semantic import development_records
from ..splits import fingerprint
from .config import EnsembleError, PROTOCOL_VERSION
from .selection import historical_fixed
from .source import DISCREPANCIES, MAPPING, portable_manifest


ROLES = ('development-matched', 'development-general')
PRIMARY_ORDER = (
    'classical-historical-policy', 'bge-only', 'mpnet-only', 'ensemble-full',
    'ensemble-no-authors', 'ensemble-no-lexical')
REFERENCE_ORDER = ('accepted-classical', 'accepted-krr-bge')
HISTORICAL_DEVELOPMENT_SCORE = 0.6539919148675517
USER_PUBLIC_SCORE = 0.65882


def describe(values):
    values = list(values)
    if not values or any(not math.isfinite(float(value)) for value in values):
        raise EnsembleError('cannot summarize empty/nonfinite evidence')
    return {'mean': statistics.mean(values),
            'sample_sd': statistics.stdev(values) if len(values) > 1 else 0.0,
            'min': min(values), 'max': max(values), 'n': len(values)}


def metric_summary(rows):
    return {metric: describe(row[metric] for row in rows) for metric in METRICS}


def _outer(context, outer_id):
    outer = next((part for part in context.manifest['partitions']
                  if part['id'] == outer_id and part['role'] != 'reserved-final'), None)
    if outer is None:
        raise EnsembleError(f'unknown outer partition {outer_id!r}')
    return outer


def _validate_priority(priority, ids, metrics, guard):
    if not isinstance(priority, dict) or set(priority) != set(ids):
        raise EnsembleError('saved priority IDs differ from prediction membership')
    for value in priority.values():
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) or float(value) < 0:
            raise EnsembleError('saved priority is invalid')
    truth = guard.labels_for(ids)
    recomputed = evaluate(truth.items(), priority.items()).__dict__.copy()
    if recomputed != metrics:
        raise EnsembleError('saved canonical metrics differ from recomputation')
    selected = sorted((i for i, value in priority.items() if value > 0),
                      key=lambda i: (-priority[i], i))
    return selected, recomputed


def validate_results(results, config, context):
    if (results.get('schema_version') != config['output_schema']['results']
            or results.get('complete') is not True
            or results.get('configuration') != config):
        raise EnsembleError('incomplete/incompatible historical results')
    primary = results.get('primary_configurations', [])
    if [item.get('config_id') for item in primary] != list(PRIMARY_ORDER):
        raise EnsembleError('primary configurations differ from the six declarations')
    references = results.get('reference_streams', [])
    if [item.get('id') for item in references] != list(REFERENCE_ORDER):
        raise EnsembleError('reference streams differ from the two declarations')
    for item in primary:
        rows = item.get('outer_results', [])
        if [row['outer_id'] for row in rows] != config['outer_order']:
            raise EnsembleError(f'{item["config_id"]}: incomplete/misaligned outer coverage')
        for row in rows:
            outer = _outer(context, row['outer_id'])
            if row['role'] != outer['role']:
                raise EnsembleError('row role differs from the saved outer')
            ids = tuple(row['predictions']['ids'])
            if ids != tuple(outer['validation_ids']):
                raise EnsembleError('prediction membership/order differs')
            if row['n_training'] != len(outer['train_ids']):
                raise EnsembleError('row training boundary differs')
            if row['n_validation'] != len(ids):
                raise EnsembleError('row validation count differs')
            if set(row['selection']['selected_ids']) != {
                    i for i, v in row['selection']['priority'].items() if v > 0}:
                raise EnsembleError('selected IDs differ from positive priorities')
            if len(row['selection']['selected_ids']) != row['selection']['n_selected']:
                raise EnsembleError('selected count differs from selected IDs')
            selected, metrics = _validate_priority(
                row['selection']['priority'], ids, row['metrics'], context.guard)
            if list(row['selection']['selected_ids']) != selected:
                raise EnsembleError('saved selected order differs from priorities')
            if metrics['n_selected'] != row['selection']['n_selected'] \
                    or metrics['selection_fraction'] != row['selection']['selection_fraction']:
                raise EnsembleError('saved selection counts differ from canonical metrics')
            for field in ('rating', 'inclusion'):
                values = row['predictions'].get(field)
                if values is None or len(values) != len(ids) or any(
                        isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(float(value)) for value in values):
                    raise EnsembleError(f'row predictions lack finite {field}')
    for stream in references:
        rows = stream.get('rows', [])
        if [row['outer_id'] for row in rows] != config['outer_order']:
            raise EnsembleError(f'{stream["id"]}: incomplete/misaligned reference coverage')
        for row in rows:
            outer = _outer(context, row['outer_id'])
            ids = tuple(row['predictions']['ids'])
            if ids != tuple(outer['validation_ids']):
                raise EnsembleError('reference prediction membership differs')
            if row['role'] != outer['role']:
                raise EnsembleError('reference role differs')
            priority = dict(row['primary_priorities'])
            _validate_priority(priority, ids, row['primary_metrics'], context.guard)
    accounting = results.get('fit_accounting', {})
    totals = accounting.get('totals', {})
    if (totals.get('actual_model_fits', -1) + totals.get('loaded_model_units', -1)
            != config['coverage']['unique_fits_total']):
        raise EnsembleError('fit accounting does not equal the declared 80 units')
    if len(primary) * 10 != config['coverage']['primary_cells']:
        raise EnsembleError('primary cell coverage differs')
    if sum(len(stream['rows']) for stream in references) != config['coverage']['reference_rows']:
        raise EnsembleError('reference row coverage differs')
    return results


def _rows_by_role(rows, role):
    return [row for row in rows if row['role'] == role]


def _paired(rows, references, metric_names=METRICS):
    left, right = {row['outer_id']: row for row in rows}, {
        row['outer_id']: row for row in references}
    if left.keys() != right.keys():
        raise EnsembleError('paired split sets differ')
    differences = []
    for split_id, row in left.items():
        other = right[split_id]
        if list(row['predictions']['ids']) != list(other['predictions']['ids']):
            raise EnsembleError('paired validation memberships differ')
        left_metrics = row.get('metrics', row.get('primary_metrics'))
        right_metrics = other.get('metrics', other.get('primary_metrics'))
        if left_metrics is None or right_metrics is None:
            raise EnsembleError('paired row lacks canonical metrics')
        differences.append({'split_id': split_id, **{
            metric: left_metrics[metric] - right_metrics[metric]
            for metric in metric_names}})
    return {'per_split': differences, 'summary': metric_summary(differences)}


def _summary_row(config_id, rows):
    if len(rows) != 5:
        raise EnsembleError(f'{config_id}: exactly five splits per geometry required')
    return {
        'config_id': config_id, 'n_splits': 5,
        'metrics': metric_summary([row['metrics'] for row in rows]),
        'per_split': [{'split_id': row['outer_id'],
                       'policy': deepcopy(row['selection']['params']),
                       'selected_count': row['selection']['n_selected'],
                       'metrics': deepcopy(row['metrics'])} for row in rows],
    }


def _reference_summary(stream, rows):
    if len(rows) != 5:
        raise EnsembleError(f'{stream["id"]}: exactly five splits per geometry required')
    return {
        'stream_id': stream['id'], 'family_id': stream['family_id'],
        'n_splits': 5, 'metrics': metric_summary([row['primary_metrics'] for row in rows]),
        'per_split': [{'split_id': row['outer_id'], 'choice': deepcopy(row['choice']),
                       'metrics': deepcopy(row['primary_metrics'])} for row in rows],
        'qualification': stream['qualification'],
        'preservation': stream['preservation'],
    }


def build_comparison(results, config, context):
    validate_results(results, config, context)
    primaries = {item['config_id']: item['outer_results']
                 for item in results['primary_configurations']}
    references = {item['id']: item for item in results['reference_streams']}
    tables = {}
    for role in ROLES:
        fixed = [_summary_row(name, _rows_by_role(primaries[name], role))
                 for name in PRIMARY_ORDER]
        reference_rows = [_reference_summary(references[name],
                                             _rows_by_role(references[name]['rows'], role))
                          for name in REFERENCE_ORDER]
        paired = {}
        for name in PRIMARY_ORDER:
            paired[name] = {}
            for reference in REFERENCE_ORDER:
                delta = _paired(_rows_by_role(primaries[name], role),
                                _rows_by_role(references[reference]['rows'], role))
                delta['interpretation'] = (
                    'same saved utilities, historical policy versus the original '
                    'decision policy; policy-only control'
                    if name == 'classical-historical-policy' and reference == 'accepted-classical'
                    else 'system-level model-and-policy comparison; not a controlled '
                         'model effect')
                delta['policy_confounded'] = not (
                    name == 'classical-historical-policy' and reference == 'accepted-classical')
                paired[name][reference] = delta
        ablations = {}
        full = _rows_by_role(primaries['ensemble-full'], role)
        for name in ('ensemble-no-authors', 'ensemble-no-lexical'):
            ablations[name] = {
                'left': name, 'right': 'ensemble-full',
                'interpretation': 'Predeclared feature-block removal; only the named '
                                  'blocks are removed and kernel weights are not redistributed.',
                **_paired(_rows_by_role(primaries[name], role), full)}
        components = {}
        for left, right in (
                ('bge-only', 'mpnet-only'),
                ('ensemble-full', 'bge-only'),
                ('ensemble-full', 'mpnet-only')):
            components[f'{left}-minus-{right}'] = {
                'left': left, 'right': right,
                'interpretation': 'Final component-weight contrast; component predictions '
                                  'are shared and only final weights differ.',
                **_paired(_rows_by_role(primaries[left], role),
                          _rows_by_role(primaries[right], role))}
        classical_control = {
            'left': 'classical-historical-policy', 'right': 'accepted-classical',
            'interpretation': 'Same saved classical utilities; only the selection policy differs.',
            'policy_confounded': False,
            **_paired(_rows_by_role(primaries['classical-historical-policy'], role),
                      _rows_by_role(references['accepted-classical']['rows'], role))}
        tables[role] = {
            'fixed_policy_rows': fixed,
            'reference_streams': reference_rows,
            'paired_vs_references': paired,
            'same_policy_classical_control': classical_control,
            'feature_ablation_minus_full': ablations,
            'component_contrasts': components,
        }
    return {
        'schema_version': config['output_schema']['comparison'],
        'kind': 'historical ensemble development comparison',
        'protocol_version': PROTOCOL_VERSION,
        'configuration_checksum': results['configuration_checksum'],
        'identity_fingerprint': fingerprint(results['identity']),
        'tables': tables,
        'fit_accounting': {
            **deepcopy(results['fit_accounting']),
            'expected_unique_fits_total': config['coverage']['unique_fits_total'],
            'expected_unique_fits_per_outer': config['coverage']['unique_fits_per_outer']},
        'notes': {
            'geometry': 'Matched is primary; general is diagnostic. No pooled official score.',
            'overlap': 'Reused development holdouts overlap; sample SD/min/max are descriptive, '
                       'not independent-observation inference.',
            'references': 'Original accepted decisions retain their own policies and metrics; '
                          'they are not fixed-policy rows.',
            'ablation': deepcopy(config['ablation_semantics']),
            'public': '0.65882 is external user context, never a target or comparison estimate.',
        },
        'report_only': True, 'deployable': False,
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
    }


def _candidate_map(comparison, name):
    for row in comparison['tables']['development-matched']['fixed_policy_rows']:
        if row['config_id'] == name:
            return row
    raise EnsembleError(f'missing comparison row {name}')


def _reference_map(comparison, name, role):
    for row in comparison['tables'][role]['reference_streams']:
        if row['stream_id'] == name:
            return row
    raise EnsembleError(f'missing reference {name}')


def build_recommendation(comparison, results, config):
    matched = comparison['tables']['development-matched']
    general = comparison['tables']['development-general']
    ensemble = _candidate_map(comparison, 'ensemble-full')
    classical = _reference_map(comparison, 'accepted-classical', 'development-matched')
    krr = _reference_map(comparison, 'accepted-krr-bge', 'development-matched')
    ensemble_score = ensemble['metrics']['score']['mean']
    classical_score = classical['metrics']['score']['mean']
    krr_score = krr['metrics']['score']['mean']
    paired_classical = matched['paired_vs_references']['ensemble-full']['accepted-classical']
    paired_krr = matched['paired_vs_references']['ensemble-full']['accepted-krr-bge']
    delta_classical = paired_classical['summary']['score']
    delta_krr = paired_krr['summary']['score']
    ensemble_highest = ensemble_score > classical_score and ensemble_score > krr_score
    positive_both = delta_classical['mean'] > 0 and delta_krr['mean'] > 0
    uncertain = (delta_classical['mean'] <= delta_classical['sample_sd']
                 or delta_krr['mean'] <= delta_krr['sample_sd'])
    if ensemble_highest and positive_both and not uncertain:
        recommendation = 'advance-replicated-ensemble'
        rationale = ('Full fixed ensemble has the highest matched mean and positive paired '
                     'mean differences versus both accepted references beyond observed '
                     'sample variation.')
        retain = 'accepted-classical'
        challenger = 'full replicated ensemble'
    elif ensemble_highest and positive_both:
        recommendation = 'retain-classical-with-ensemble-challenger'
        rationale = ('Full ensemble has the highest matched mean, but at least one paired '
                     'advantage is within observed sample variation. Evidence is equivocal.')
        retain = 'accepted-classical'
        challenger = 'full replicated ensemble'
    elif krr_score > classical_score and _reference_vs_reference(
            comparison, 'accepted-krr-bge', 'accepted-classical')['summary']['score']['mean'] > 0:
        recommendation = 'retain-krr-bge-challenger'
        rationale = ('KRR/BGE retains its matched advantage over accepted classical while '
                     'the full ensemble does not establish a decisive advantage.')
        retain = 'accepted-krr-bge'
        challenger = 'full replicated ensemble'
    else:
        recommendation = 'retain-accepted-classical'
        rationale = ('Neither challenger establishes a matched advantage beyond observed '
                     'variation; retaining the accepted classical comparator is valid.')
        retain = 'accepted-classical'
        challenger = 'accepted-krr-bge and full replicated ensemble'
    general_ensemble = next(row for row in comparison['tables']['development-general']
                            ['fixed_policy_rows'] if row['config_id'] == 'ensemble-full')
    return {
        'schema_version': config['output_schema']['recommendation'],
        'kind': 'advisory development-selected recommendation',
        'recommended_action': recommendation,
        'retain': retain, 'challenger': challenger,
        'rationale': rationale,
        'development_selected': True,
        'matched': {
            'ensemble_full': ensemble['metrics'],
            'accepted_classical': classical['metrics'],
            'accepted_krr_bge': krr['metrics'],
            'paired_ensemble_minus_classical': delta_classical,
            'paired_ensemble_minus_krr_bge': delta_krr,
        },
        'general': {
            'ensemble_full': general_ensemble['metrics'],
            'accepted_classical': deepcopy(_reference_map(
                comparison, 'accepted-classical', 'development-general')['metrics']),
            'accepted_krr_bge': deepcopy(_reference_map(
                comparison, 'accepted-krr-bge', 'development-general')['metrics']),
        },
        'uncertainty': {
            'equivocal': uncertain,
            'note': 'Overlapping reused development holdouts; paired sample SD is '
                    'descriptive, not an independent-observation confidence interval.',
            'reused_development_bias': 'All candidates are development-selected; matched '
                                       'differences are optimistic and not final evidence.',
        },
        'decision_rule': 'Advance only when the full ensemble has the highest matched mean '
                         'and positive paired mean differences versus both references that '
                         'exceed observed sample variation; otherwise retain a comparator and '
                         'keep challengers explicit.',
        'resource_cost': deepcopy(results['runtime']),
        'unresolved_discrepancies': [item['id'] for item in DISCREPANCIES
                                      if item['status'] not in ('resolved',
                                                                'resolved-by-source-precedence',
                                                                'closed-by-mapping',
                                                                'external-context-only')],
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
        'public_feedback': 'No Public score participates in selection.',
        'next_change': 'Review paired evidence and unresolved discrepancies; no automatic '
                       'Change 05 or submission.',
    }


def _reference_vs_reference(comparison, left, right):
    table = {row['stream_id']: row for row in
             comparison['tables']['development-matched']['reference_streams']}
    if left not in table or right not in table:
        raise EnsembleError('missing reference stream for contrast')
    # Pair original per-split metrics by split ID.
    left_rows = {row['split_id']: row['metrics'] for row in table[left]['per_split']}
    right_rows = {row['split_id']: row['metrics'] for row in table[right]['per_split']}
    differences = [{'split_id': split_id, **{
        metric: left_rows[split_id][metric] - right_rows[split_id][metric]
        for metric in METRICS}} for split_id in left_rows]
    return {'per_split': differences, 'summary': metric_summary(differences)}


def _selected(row, key='selection'):
    if key == 'selection':
        return set(row['selection']['selected_ids'])
    return {identity for identity, value in row['primary_priorities'] if value > 0}


def _rate(numerator, denominator):
    numerator, denominator = set(numerator), set(denominator)
    if not numerator <= denominator:
        raise EnsembleError('diagnostic numerator is not a subset of denominator')
    return {'count': len(numerator), 'denominator': len(denominator),
            'rate': len(numerator) / len(denominator) if denominator else None,
            'ids': sorted(numerator), 'denominator_ids': sorted(denominator)}


def _aggregate(records):
    numerator = sum(record['count'] for record in records)
    denominator = sum(record['denominator'] for record in records)
    ids = set().union(*(set(record['ids']) for record in records))
    denominator_ids = set().union(*(set(record['denominator_ids']) for record in records))
    rates = [record['rate'] for record in records if record['rate'] is not None]
    return {'split_appearances': numerator, 'denominator_split_appearances': denominator,
            'appearance_rate': numerator / denominator if denominator else None,
            'unique_papers': len(ids), 'unique_denominator_papers': len(denominator_ids),
            'per_split_rate': describe(rates) if rates else None,
            'n_undefined_strata': len(records) - len(rates)}


def _counts(row, context, selected):
    ids = tuple(row['predictions']['ids'])
    papers = development_records(context, ids)
    truth = context.guard.labels_for(ids)
    by_rating = {label: {i for i in ids if truth[i] == label} for label in range(1, 6)}
    positive = {i for i in ids if truth[i] > 1}
    venues = {}
    for venue in sorted({paper.venue for paper in papers}):
        venue_ids = {paper.id for paper in papers if paper.venue == venue}
        venues[venue] = {
            'selection': _rate(selected & venue_ids, venue_ids),
            'worthwhile_recall': _rate(selected & venue_ids & positive,
                                       venue_ids & positive)}
    return {
        'split_id': row['outer_id'], 'role': row['role'],
        'rating1_inclusions': _rate(selected & by_rating[1], by_rating[1]),
        'false_exclusions': {str(label): _rate(by_rating[label] - selected,
                                               by_rating[label])
                             for label in range(2, 6)},
        'high_value_recovery': {
            '4': _rate(selected & by_rating[4], by_rating[4]),
            '5': _rate(selected & by_rating[5], by_rating[5]),
            '4-5': _rate(selected & (by_rating[4] | by_rating[5]),
                         by_rating[4] | by_rating[5])},
        'venues': venues,
    }


def _rank_view(row, reference=False):
    if reference:
        priority = dict(row['primary_priorities'])
        ids = tuple(row['predictions']['ids'])
        ordered = sorted((i for i, value in priority.items() if value > 0),
                         key=lambda i: (-priority[i], i))
        payload = row['predictions']
        return {
            'selected': set(ordered),
            'ranks': {identity: index for index, identity in enumerate(ordered, 1)},
            'priority': priority,
            'expected_gain': dict(zip(ids, payload['expected_gain'])),
            'p_positive': dict(zip(ids, payload['p_positive'])),
        }
    return {
        'selected': set(row['selection']['selected_ids']),
        'ranks': {identity: index for index, identity in
                  enumerate(row['selection']['selected_ids'], 1)},
        'priority': row['selection']['priority'],
        'rating': dict(zip(row['predictions']['ids'], row['predictions']['rating'])),
        'inclusion': dict(zip(row['predictions']['ids'], row['predictions']['inclusion'])),
    }


def _example(context, identity, row, reference, category, reference_stream,
             candidate_is_reference=False):
    paper, = development_records(context, [identity])
    label = context.guard.labels_for([identity])[identity]
    candidate = _rank_view(row, reference=candidate_is_reference)
    comparator = _rank_view(reference, reference=True)
    def method(view, reference_side):
        if reference_side:
            return {
                'selected': identity in view['selected'],
                'rank': view['ranks'].get(identity),
                'priority': view['priority'][identity],
                'expected_gain': view['expected_gain'][identity],
                'p_positive': view['p_positive'][identity],
            }
        return {
            'selected': identity in view['selected'],
            'rank': view['ranks'].get(identity),
            'priority': view['priority'][identity],
            'rating': view['rating'][identity],
            'inclusion': view['inclusion'][identity],
        }
    return {
        'id': identity, 'split_id': row['outer_id'], 'role': row['role'],
        'category': category, 'reference_stream': reference_stream,
        'title': paper.title, 'venue': paper.venue, 'year': paper.year,
        'label': label, 'gain': (label - 1) / 4,
        'candidate': method(candidate, candidate_is_reference),
        'reference': method(comparator, True),
    }


def _lics_compare(context, row, reference, reference_stream,
                  candidate_is_reference=False):
    papers = development_records(context, row['predictions']['ids'])
    if list(row['predictions']['ids']) != list(reference['predictions']['ids']):
        raise EnsembleError('LICS paired prediction IDs differ')
    ids = {paper.id for paper in papers if paper.venue == 'lics'}
    truth = context.guard.labels_for(ids)
    left = _selected(row, 'reference' if candidate_is_reference else 'selection')
    right = _selected(reference, 'reference')
    positive = {i for i in ids if truth[i] > 1}
    high = {i for i in ids if truth[i] >= 4}
    ones = {i for i in ids if truth[i] == 1}
    categories = {
        'rescued_positive': (left - right) & positive,
        'lost_positive': (right - left) & positive,
        'rescued_high_value': (left - right) & high,
        'lost_high_value': (right - left) & high,
        'new_rating1_inclusion': (left - right) & ones,
        'avoided_rating1_inclusion': (right - left) & ones,
    }
    rates = {}
    for name, denominator in (('worthwhile_recovery', positive),
                              ('high_value_recovery', high),
                              ('rating1_inclusion', ones)):
        candidate = _rate(left & denominator, denominator)
        comparator = _rate(right & denominator, denominator)
        rates[name] = {
            'candidate': candidate, 'comparator': comparator,
            'delta_count': candidate['count'] - comparator['count'],
            'delta_rate': (candidate['rate'] - comparator['rate']
                           if denominator else None)}
    examples = []
    for category, identities in categories.items():
        examples.extend(_example(context, identity, row, reference, category,
                                 reference_stream, candidate_is_reference)
                        for identity in identities)
    examples.sort(key=lambda item: (item['category'],
                                    -item['gain'], item['id'], item['split_id']))
    return {'split_id': row['outer_id'], 'role': row['role'], 'rates': rates,
            'categories': {name: sorted(values) for name, values in categories.items()},
            'examples': examples}


def _error_family(context, rows, reference_rows, reference_stream, identity,
                  candidate_is_reference=False):
    selection_key = 'reference' if candidate_is_reference else 'selection'
    per_split = [_counts(row, context, _selected(row, selection_key)) for row in rows]
    lics = [_lics_compare(context, row, reference, reference_stream,
                          candidate_is_reference)
            for row, reference in zip(rows, reference_rows)]
    geometries = {}
    for role in ROLES:
        selected_counts = [row for row in per_split if row['role'] == role]
        selected_lics = [row for row in lics if row['role'] == role]
        venues = sorted({venue for row in selected_counts for venue in row['venues']})
        geometries[role] = {
            'rating1_inclusions': _aggregate([row['rating1_inclusions']
                                              for row in selected_counts]),
            'false_exclusions': {str(label): _aggregate([
                row['false_exclusions'][str(label)] for row in selected_counts])
                for label in range(2, 6)},
            'high_value_recovery': {label: _aggregate([
                row['high_value_recovery'][label] for row in selected_counts])
                for label in ('4', '5', '4-5')},
            'venues': {venue: {name: _aggregate([
                row['venues'][venue][name] for row in selected_counts if venue in row['venues']])
                for name in ('selection', 'worthwhile_recall')} for venue in venues},
            'lics': {
                'categories': {name: {
                    'split_appearances': len([i for row in selected_lics
                                              for i in row['categories'][name]]),
                    'unique_papers': len({i for row in selected_lics
                                          for i in row['categories'][name]})}
                    for name in selected_lics[0]['categories']},
                'rates': {name: {
                    'candidate': _aggregate([row['rates'][name]['candidate']
                                             for row in selected_lics]),
                    'comparator': _aggregate([row['rates'][name]['comparator']
                                              for row in selected_lics]),
                    'paired_delta_count': describe([row['rates'][name]['delta_count']
                                                    for row in selected_lics])}
                    for name in selected_lics[0]['rates']},
                'examples': [example for row in selected_lics
                             for example in row['examples']],
            },
        }
    return {'identity': identity, 'reference_stream': reference_stream,
            'per_split': per_split, 'lics_per_split': lics,
            'by_geometry': geometries}


def _ordering(row, context, config, outer_index):
    ids = tuple(row['predictions']['ids'])
    development_records(context, ids)
    truth = context.guard.labels_for(ids)
    mask = _selected(row)
    rating = dict(zip(ids, row['predictions']['rating']))
    inclusion = dict(zip(ids, row['predictions']['inclusion']))
    all_selection = historical_fixed(
        ids, [rating[i] for i in ids], [inclusion[i] for i in ids], keep=1.0,
        gain_weight=config['policy']['gain_weight'])
    all_metrics = evaluate(truth.items(), all_selection.priority.items()).__dict__.copy()
    random_rows = []
    for order in range(config['seeds']['diagnostic_random_orders']):
        seed = (config['seeds']['diagnostic_random_seed_base']
                + config['seeds']['diagnostic_random_seed_step'] * outer_index + order)
        shuffled = sorted(mask)
        random.Random(seed).shuffle(shuffled)
        priority = {identity: 0.0 for identity in ids}
        values = np.linspace(10.0, 1.0, len(shuffled))
        for identity, value in zip(shuffled, values):
            priority[identity] = float(value)
        metrics = evaluate(truth.items(), priority.items()).__dict__.copy()
        if metrics['r'] != row['metrics']['r'] or metrics['n_selected'] != len(mask):
            raise EnsembleError('random ordering changed selection mask/R')
        random_rows.append({'seed': seed, 'order': shuffled, 'metrics': metrics})
    random_mean = {metric: statistics.mean(item['metrics'][metric]
                                           for item in random_rows)
                   for metric in METRICS}
    selected_order = list(row['selection']['selected_ids'])
    high = {'4': {i for i in ids if truth[i] == 4},
            '5': {i for i in ids if truth[i] == 5},
            '4-5': {i for i in ids if truth[i] >= 4}}
    top50 = set(selected_order[:50])
    return {
        'split_id': row['outer_id'], 'role': row['role'], 'diagnostic_only': True,
        'selected_ids': selected_order, 'model_metrics': row['metrics'],
        'same_fit_all_metrics': all_metrics, 'random_orders': random_rows,
        'random_mean_metrics': random_mean,
        'selection_delta': {metric: row['metrics'][metric] - all_metrics[metric]
                            for metric in METRICS},
        'ordering_delta': {metric: row['metrics'][metric] - random_mean[metric]
                           for metric in METRICS},
        'top50_high_value_recovery': {label: _rate(top50 & values, values)
                                      for label, values in high.items()},
        'interpretation': 'Conditional same-fit selection and same-mask ordering '
                          'diagnostics; not additive causal contributions or tuning '
                          'objectives.',
    }


def analyze_errors(results, config, context):
    validate_results(results, config, context)
    primary = {item['config_id']: item['outer_results']
               for item in results['primary_configurations']}
    references = {item['id']: item for item in results['reference_streams']}
    errors = {}
    for name in PRIMARY_ORDER:
        errors[name] = _error_family(
            context, primary[name], references['accepted-classical']['rows'],
            'accepted-classical', name)
    for name in REFERENCE_ORDER:
        stream = references[name]
        other = 'accepted-krr-bge' if name == 'accepted-classical' else 'accepted-classical'
        errors[name] = _error_family(context, stream['rows'], references[other]['rows'],
                                     other, name, candidate_is_reference=True)
    ordering = {}
    for name in PRIMARY_ORDER:
        rows = [_ordering(row, context, config, index)
                for index, row in enumerate(primary[name])]
        ordering[name] = {
            'per_split': rows,
            'by_geometry': {role: {
                'selection_effect': metric_summary(
                    [row['selection_delta'] for row in rows if row['role'] == role]),
                'ordering_effect': metric_summary(
                    [row['ordering_delta'] for row in rows if row['role'] == role]),
                'top50_recovery': {label: _aggregate([
                    row['top50_high_value_recovery'][label] for row in rows
                    if row['role'] == role]) for label in ('4', '5', '4-5')},
            } for role in ROLES},
        }
    return {
        'schema_version': config['output_schema']['errors'],
        'kind': 'historical ensemble frozen development diagnostics',
        'diagnostic_only': True, 'deployable': False,
        'configuration_checksum': results['configuration_checksum'],
        'identity_fingerprint': fingerprint(results['identity']),
        'errors': errors, 'ordering': ordering,
        'notes': {
            'denominators': 'Stratum rates have explicit denominators; no-positive '
                            'stratum recall is null. Canonical whole-split R is unchanged.',
            'overlap': 'Split appearances and unique-paper counts differ; repeated '
                       'holdouts are not independent.',
            'ordering': 'Conditional nonadditive diagnostics; never tuning objectives.',
            'scope': 'Frozen predictions only; no retuning or protected final/test data.',
        },
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
    }


def _equivalence_links(equivalence):
    if not equivalence:
        return {'available': False, 'passed': None}
    return {
        'available': True,
        'passed': equivalence.get('mandatory_same_environment_passed'),
        'synthetic_passed': equivalence.get('synthetic', {}).get('passed'),
        'real_subset_passed': equivalence.get('real_development_subset', {}).get('passed'),
        'selection_boundaries_passed': equivalence.get('selection_boundaries', {}).get('passed'),
        'max_abs': {
            'synthetic': equivalence.get('synthetic', {}).get('observed_max_abs'),
            'real_subset': equivalence.get('real_development_subset', {}).get('observed_max_abs'),
        },
        'cross_version': equivalence.get('cross_version'),
    }


def _mapping_evidence(mapping, equivalence, results):
    links = _equivalence_links(equivalence)
    mapping_id = mapping['id']
    checks = []
    if mapping_id in ('text-cleaner', 'author-tokenizer', 'metadata', 'title-vocabulary',
                      'semantic-matrix'):
        checks = ['features', 'real-development subset']
    elif mapping_id in ('mpnet-rating-svr', 'mpnet-inclusion-krr', 'bge-mixed-krr',
                        'shared-lexical-ridge'):
        checks = ['raw selected heads', 'real-development subset']
    elif mapping_id == 'final-combination':
        checks = ['component/final outputs', 'selection boundaries']
    elif mapping_id in ('count-ties-priorities',):
        checks = ['selection boundaries', '298/596 counts', 'lexical tie']
    elif mapping_id == 'metric':
        checks = ['independent canonical evaluator']
    elif mapping_id in ('old-validation-search', 'historical-reservation'):
        return {'evidence': 'intentionally changed', 'passed': None,
                'checks': checks, 'note': 'Validation geometry is not reproduced.'}
    elif mapping_id == 'frozen-encoders':
        return {'evidence': 'documented approximation; historical vectors absent',
                'passed': None, 'checks': checks,
                'note': 'Current pinned encoder provenance is preserved; no byte-identical '
                        'historical claims.'}
    elif mapping_id == 'historical-dependencies':
        cross = links.get('cross_version') or {}
        return {'evidence': cross.get('status', 'not-attempted'),
                'passed': cross.get('passed'), 'checks': checks,
                'note': cross.get('limitation', '')}
    elif mapping_id in ('component-choice', 'input-decoding'):
        return {'evidence': 'exact selected identity / equivalent input boundary',
                'passed': links.get('passed'), 'checks': checks}
    passed = links.get('available') and links.get('passed')
    return {'evidence': 'numerically equivalent within declared tolerances'
                        if passed else 'unresolved discrepancy',
            'passed': passed, 'checks': checks}


def build_audit(config, references, equivalence, results, comparison):
    links = _equivalence_links(equivalence)
    mapping_rows = []
    for mapping in MAPPING:
        evidence = _mapping_evidence(mapping, equivalence, results)
        mapping_rows.append({**deepcopy(mapping), 'numerical_evidence': evidence})
    discrepancies = []
    for item in DISCREPANCIES:
        entry = deepcopy(item)
        if item['id'] == 'software-profile-difference':
            cross = links.get('cross_version') or {}
            entry['cross_version_status'] = cross.get('status')
            entry['cross_version_passed'] = cross.get('passed')
        if item['id'] == 'encoder-data-approximation':
            entry['current_embedding_identity'] = results['identity']['embedding_identity']
        if item['id'] == 'public-provenance':
            entry['local_matched_score'] = next(
                row['metrics']['score']['mean'] for row in
                comparison['tables']['development-matched']['fixed_policy_rows']
                if row['config_id'] == 'ensemble-full')
            entry['historical_development_score'] = HISTORICAL_DEVELOPMENT_SCORE
        discrepancies.append(entry)
    current = next(row for row in comparison['tables']['development-matched']
                   ['fixed_policy_rows'] if row['config_id'] == 'ensemble-full')
    general = next(row for row in comparison['tables']['development-general']
                   ['fixed_policy_rows'] if row['config_id'] == 'ensemble-full')
    gap = {
        'historical_development_score': HISTORICAL_DEVELOPMENT_SCORE,
        'user_reported_public_score': USER_PUBLIC_SCORE,
        'public_status': 'external user context only; no upload/label inference',
        'current_ensemble_matched': current['metrics'],
        'current_ensemble_general': general['metrics'],
        'not_subtracted': 'Do not subtract Public from local scores as an improvement estimate.',
        'investigation_order': [
            'Validation geometry: historical ~2000 development/494 previously observed '
            'holdout versus current 2196 development pool, ten 1898/298 outers and saved '
            '1600/298 inner boundaries.',
            'Grouping and venue mix: historical cleaner grouping and adaptive fivefold '
            'selection versus current NFKC-casefold metadata groups and matched/general roles.',
            'Adaptive selection: historical model/policy/ensemble search versus frozen '
            'selected heads and a single policy; no nested-winner claim.',
            'Implementation/software: source-era defaults are pinned, but the production lock, '
            'encoders, tokenizer/pooling provenance and platform differ.',
            'Encoder provenance: current pinned content-bound vectors replace unpinned '
            'historical extraction; byte-identical historical vectors are unproven.',
        ],
        'model_attribution': 'No residual score difference is attributed to the model before '
                             'these non-model differences are accounted for.',
    }
    classification = {
        'architecture_vocabulary': [
            'exact architectural match', 'equivalent implementation',
            'documented approximation', 'unresolved discrepancy'],
        'numerical_vocabulary': [
            'exact inputs/outputs where demonstrated',
            'numerically equivalent within frozen tolerances',
            'intentionally changed with reason',
            'unresolved discrepancy'],
        'summary': {
            'exact architectural match': sum(
                row['architecture'] == 'exact-architectural-match'
                for row in mapping_rows),
            'equivalent implementation': sum(
                row['architecture'] == 'equivalent-implementation'
                for row in mapping_rows),
            'documented approximation': sum(
                row['architecture'] == 'documented-approximation'
                for row in mapping_rows),
            'unresolved discrepancy': sum(
                item['status'].startswith('unresolved') for item in discrepancies),
        },
    }
    unresolved = [item['id'] for item in discrepancies
                  if item['status'].startswith('unresolved')
                  or item['status'] == 'external-context-only']
    return {
        'schema_version': config['output_schema']['audit'],
        'kind': 'historical ensemble classified replication audit',
        'protocol_version': PROTOCOL_VERSION,
        'configuration_checksum': results['configuration_checksum'],
        'source': portable_manifest(),
        'mapping_rows': mapping_rows,
        'discrepancies': discrepancies,
        'unresolved_items': unresolved,
        'equivalence': links,
        'offline_gap_investigation': gap,
        'classification': classification,
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
        'public_feedback': 'No Public score used for selection or attribution.',
    }


def render_comparison_markdown(comparison, recommendation):
    lines = [
        '# Change 04 historical ensemble development comparison', '',
        'Final performance is unmeasured; Private is unknown. Matched geometry is primary; '
        'general is diagnostic. Reused development holdouts overlap, so sample SD and '
        'paired differences are descriptive, not independent-observation inference. '
        'No pooled official score is computed.', '',
        f"Advisory action: **{recommendation['recommended_action']}**. "
        f"{recommendation['rationale']}", '',
    ]
    for role, table in comparison['tables'].items():
        lines += [f'## {role}', '',
                  '### Six fixed-policy configurations', '',
                  '| Configuration | Q ± SD | R ± SD | Score ± SD | Selected fraction ± SD |',
                  '|---|---:|---:|---:|---:|']
        for row in table['fixed_policy_rows']:
            metrics = row['metrics']
            def cell(metric):
                value = metrics[metric]
                return f"{value['mean']:.6f} ± {value['sample_sd']:.6f}"
            lines.append(f"| {row['config_id']} | {cell('q')} | {cell('r')} | "
                         f"{cell('score')} | {cell('selection_fraction')} |")
        lines += ['', '### Preserved original reference streams', '',
                  '| Stream | Q ± SD | R ± SD | Score ± SD | Selected fraction ± SD |',
                  '|---|---:|---:|---:|---:|']
        for row in table['reference_streams']:
            metrics = row['metrics']
            def cell(metric):
                value = metrics[metric]
                return f"{value['mean']:.6f} ± {value['sample_sd']:.6f}"
            lines.append(f"| {row['stream_id']} | {cell('q')} | {cell('r')} | "
                         f"{cell('score')} | {cell('selection_fraction')} |")
        lines += ['', '### Paired score differences versus original references', '',
                  '| Configuration | vs accepted-classical | vs accepted-KRR/BGE |',
                  '|---|---:|---:|']
        for name in PRIMARY_ORDER:
            left = table['paired_vs_references'][name]['accepted-classical']['summary']['score']
            right = table['paired_vs_references'][name]['accepted-krr-bge']['summary']['score']
            lines.append(f"| {name} | {left['mean']:+.6f} ± {left['sample_sd']:.6f} | "
                         f"{right['mean']:+.6f} ± {right['sample_sd']:.6f} |")
        lines += ['', 'Policy-confounded comparisons are system-level; only the classical '
                  'same-utility control isolates the historical policy.', '',
                  '### Feature ablations minus full', '',
                  '| Contrast | Paired score delta ± SD |', '|---|---:|']
        for name, delta in table['feature_ablation_minus_full'].items():
            value = delta['summary']['score']
            lines.append(f"| {name} | {value['mean']:+.6f} ± {value['sample_sd']:.6f} |")
        lines += ['', '### Component-weight contrasts', '',
                  '| Contrast | Paired score delta ± SD |', '|---|---:|']
        for name, delta in table['component_contrasts'].items():
            value = delta['summary']['score']
            lines.append(f"| {name} | {value['mean']:+.6f} ± {value['sample_sd']:.6f} |")
        lines += ['', '### Same-utility classical policy control', '',
                  f"Historical policy minus original decisions: "
                  f"{table['same_policy_classical_control']['summary']['score']['mean']:+.6f} "
                  f"± {table['same_policy_classical_control']['summary']['score']['sample_sd']:.6f}. "
                  'Only the selection policy changes; the saved utilities are identical.', '']
    lines += ['## Fit accounting', '',
              f"Actual model fits: {comparison['fit_accounting']['totals']['actual_model_fits']}; "
              f"loaded complete units: {comparison['fit_accounting']['totals']['loaded_model_units']}; "
              f"expected unique units: {comparison['fit_accounting']['expected_unique_fits_total']}.",
              '', 'Full-precision canonical fields, per-split rows, reference identities and '
              'conditional ordering diagnostics are in the structured artifacts.', '']
    return '\n'.join(lines)


def render_audit_markdown(audit):
    lines = ['# Change 04 replication audit', '',
             'Numerical equivalence does not imply artifact identity. Historical 0.65882 '
             'Public remains user-provided external context.', '',
             '## Mapping', '',
             '| Component | Architecture | Evidence | Passed |',
             '|---|---|---|---|']
    for row in audit['mapping_rows']:
        evidence = row['numerical_evidence']
        passed = evidence.get('passed')
        lines.append(f"| {row['component']} | {row['architecture']} | "
                     f"{evidence['evidence']} | {passed} |")
    lines += ['', '## Discrepancy register', '',
              '| ID | Status | Finding |', '|---|---|---|']
    for item in audit['discrepancies']:
        lines.append(f"| {item['id']} | {item['status']} | {item['finding']} |")
    lines += ['', '## Offline gap investigation', '',
              f"Historical development {audit['offline_gap_investigation']['historical_development_score']:.6f}; "
              f"user-reported Public {audit['offline_gap_investigation']['user_reported_public_score']:.6f}; "
              f"current matched score "
              f"{audit['offline_gap_investigation']['current_ensemble_matched']['score']['mean']:.6f}. "
              'These are not directly comparable.', '']
    lines += [f"- {item}" for item in
              audit['offline_gap_investigation']['investigation_order']]
    lines += ['', 'Unresolved items: ' + ', '.join(audit['unresolved_items']) + '.', '']
    return '\n'.join(lines)
