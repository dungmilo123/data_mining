"""Frozen development-only semantic comparisons; downstream code never fits.

Matched and general geometries stay separate. Overlapping split variability is
descriptive. Fixed representation controls and independently tuned systems are
different estimands; neither yields an independent final performance estimate.
"""
from __future__ import annotations

from copy import deepcopy
import math
import statistics
import random

from .classical import DEVELOPMENT_ROLES, METRICS
from .metric import evaluate
from .semantic import (HEADS, REPRESENTATIONS, SemanticError, development_records,
                       choose_inner, families)


def describe(values):
    values = list(values)
    if not values or any(not math.isfinite(v) for v in values):
        raise SemanticError('cannot summarize empty/nonfinite evidence')
    return {'mean': statistics.mean(values), 'sample_sd': statistics.stdev(values) if len(values) > 1 else 0.0,
            'min': min(values), 'max': max(values), 'n': len(values)}


def metric_summary(rows):
    return {metric: describe(row[metric] for row in rows) for metric in METRICS}


def _validate_row(row, context, reference=None):
    ids = tuple(row['predictions']['ids'])
    development_records(context, ids)
    if len(ids) != len(set(ids)):
        raise SemanticError('duplicate report prediction IDs')
    if reference is not None and set(ids) != set(reference['predictions']['ids']):
        raise SemanticError('paired reporting ID sets differ')
    truth = context.guard.labels_for(ids)
    if evaluate(truth.items(), row['primary_priorities']).__dict__ != row['primary_metrics']:
        raise SemanticError('saved primary canonical fields differ from recomputation')
    for policy in row.get('policy_results', {}).values():
        if 'priority' in policy:
            if evaluate(truth.items(), policy['priority']).__dict__ != policy['metrics']:
                raise SemanticError('saved policy canonical fields differ from recomputation')
    return row


def validate_results(results, config, context):
    if (results.get('schema_version') != 1 or results.get('complete') is not True
            or results.get('configuration') != config):
        raise SemanticError('incomplete/incompatible semantic results')
    expected_families = list(families(config))
    if [f.get('family_id') for f in results.get('families', [])] != expected_families:
        raise SemanticError('semantic family matrix differs from fifteen declared families')
    controls = results.get('controls', [])
    if [f.get('family_id') for f in controls] != [f'control/{r}' for r in REPRESENTATIONS]:
        raise SemanticError('fixed controls are incomplete or misidentified')
    comparator = results['references']['comparator']
    if comparator.get('family_id') != 'multiclass-logistic/char':
        raise SemanticError('wrong frozen comparator')
    references = {r['outer_id']: r for r in comparator['outer_results']}
    if list(references) != config['outer_order'] or len(comparator['outer_results']) != 10:
        raise SemanticError('frozen comparator split alignment differs')
    for family in [*results['families'], *controls]:
        if family in results['families'] and not family.get('complete'):
            raise SemanticError('failed/incomplete semantic family')
        rows = family.get('outer_results', [])
        if [r['outer_id'] for r in rows] != config['outer_order']:
            raise SemanticError('missing/duplicate/misaligned semantic outer cell')
        for index, row in enumerate(rows):
            role = 'development-matched' if index < 5 else 'development-general'
            reference = references[row['outer_id']]
            if row.get('role') != role or reference.get('role') != role:
                raise SemanticError('reporting geometry/role mismatch')
            _validate_row(row, context, reference)
    for row in references.values():
        _validate_row(row, context)
    family_map = {f['family_id']: {r['outer_id']: r for r in f['outer_results']}
                  for f in results['families']}
    nested = results['nested_winner']['outer_results']
    if [r['outer_id'] for r in nested] != config['outer_order']:
        raise SemanticError('semantic nested-winner has incomplete outer coverage')
    for row in nested:
        candidates = [rows[row['outer_id']]['choice'] for rows in family_map.values()]
        winner = choose_inner(candidates, config['tie']['absolute_tolerance'])
        source = family_map[winner['family_id']][row['outer_id']]
        if (row['family_id'] != winner['family_id'] or row['metrics'] != source['primary_metrics']
                or row['role'] != source['role']):
            raise SemanticError('semantic nested-winner does not match frozen inner-only choices')
    classical = results['references']['classical_nested_winner']['outer_results']
    if [r['outer_id'] for r in classical] != config['outer_order']:
        raise SemanticError('classical nested-winner has incomplete outer coverage')
    for row in classical:
        _validate_row(row, context, references[row['outer_id']])
    return results


def _paired(rows, references):
    left, right = {r['outer_id']: r for r in rows}, {r['outer_id']: r for r in references}
    if left.keys() != right.keys():
        raise SemanticError('paired split sets differ')
    differences = []
    for split_id, row in left.items():
        other = right[split_id]
        if set(row['predictions']['ids']) != set(other['predictions']['ids']):
            raise SemanticError('paired validation memberships differ')
        differences.append({'split_id': split_id, **{
            metric: row['primary_metrics'][metric] - other['primary_metrics'][metric]
            for metric in METRICS}})
    return {'per_split': differences, 'summary': metric_summary(differences)}


REPRESENTATION_PAIRS = (('mpnet', 'char'), ('bge', 'char'),
                        ('mpnet-char', 'char'), ('bge-char', 'char'),
                        ('mpnet-char', 'mpnet'), ('bge-char', 'bge'))


def contrasts(results, role):
    family_rows = {f['family_id']: [r for r in f['outer_results'] if r['role'] == role]
                   for f in [*results['families'], *results['controls']]}
    fixed, tuned, effects = [], [], {}
    for left, right in REPRESENTATION_PAIRS:
        fixed.append({'left': f'control/{left}', 'right': f'control/{right}',
                      'interpretation': 'Representation-only at the declared fixed operating point.',
                      **_paired(family_rows[f'control/{left}'], family_rows[f'control/{right}'])})
        for head in HEADS:
            tuned.append({'left': f'{head}/{left}', 'right': f'{head}/{right}',
                          'interpretation': 'Within-estimator independently tuned systems; not a representation-only gain.',
                          **_paired(family_rows[f'{head}/{left}'], family_rows[f'{head}/{right}'])})
    for name, rows in family_rows.items():
        all_rows = [{**r, 'primary_metrics': r['policy_results']['all']['metrics']} for r in rows]
        effects[name] = {'interpretation': 'Selected versus same-fit all-selected; conditional, not additive causal attribution.',
                          **_paired(rows, all_rows)}
    return {'fixed_representation_contrasts': fixed, 'tuned_within_estimator_contrasts': tuned,
            'same_fit_selection_effects': effects}


def build_comparison(results, config, context):
    validate_results(results, config, context)
    tables = {}
    for role in DEVELOPMENT_ROLES:
        comparator = [r for r in results['references']['comparator']['outer_results'] if r['role'] == role]
        family_rows, policy_rows, control_rows = [], [], []
        paired = {}
        for family in [*results['families'], *results['controls']]:
            rows = [r for r in family['outer_results'] if r['role'] == role]
            if len(rows) != 5:
                raise SemanticError('every family/control requires five splits per geometry')
            summary = {'family_id': family['family_id'], 'n_splits': 5,
                       'metrics': metric_summary([r['primary_metrics'] for r in rows]),
                       'per_split': [{'split_id': r['outer_id'], 'choice': r['choice'],
                                      'metrics': r['primary_metrics']} for r in rows]}
            if family['family_id'].startswith('control/'):
                control_rows.append(summary)
            else:
                family_rows.append(summary)
            paired[family['family_id']] = _paired(rows, comparator)
            policies = rows[0]['policy_results'].keys()
            for name in policies:
                if any(name not in r['policy_results'] for r in rows):
                    raise SemanticError('missing policy comparison cell')
                policy_rows.append({'family_id': family['family_id'], 'policy_family': name,
                                    'n_splits': 5, 'metrics': metric_summary([
                                        r['policy_results'][name]['metrics'] for r in rows]),
                                    'per_split': [{'split_id': r['outer_id'],
                                                   **r['policy_results'][name]} for r in rows]})
        tables[role] = {'family_rows': family_rows, 'policy_rows': policy_rows,
                        'control_rows': control_rows, 'paired_vs_comparator': paired,
                        **contrasts(results, role)}
    return {
        'schema_version': 1, 'kind': 'semantic development comparison',
        'tables': tables, 'report_only': True, 'deployable': False,
        'configuration_checksum': results['configuration_checksum'],
        'identity': results['identity'],
        'procedures': procedure_evidence(results),
        'notes': {
            'geometry': 'Matched is primary; general is diagnostic. No pooled official score.',
            'overlap': 'Reused holdouts overlap; sample SD/min/max are descriptive, not independent-observation inference.',
            'tuned': 'Independently inner-tuned systems; differences are not representation-only effects.',
            'controls': 'Representation-only intervention at fixed Ridge alpha=10, C=1, top-gain fraction=.70.',
        },
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
    }


def procedure_evidence(results):
    output = {}
    for name, source, metric_key, qualification in (
        ('frozen_comparator', results['references']['comparator'], 'primary_metrics',
         'Saved multiclass/char; post-outer-comparison selection bias applies (0.586131 historical matched).'),
        ('classical_nested_winner', results['references']['classical_nested_winner'], 'primary_metrics',
         'Distinct classical inner-only family-selection procedure (0.575704 historical matched).'),
        ('semantic_nested_winner', results['nested_winner'], 'metrics',
         'Semantic family selected per outer using inner scores only.'),
    ):
        output[name] = {'family_id': source['family_id'], 'qualification': qualification,
                        'outer_results': deepcopy(source['outer_results']),
                        'by_geometry': {role: metric_summary([
                            r[metric_key] for r in source['outer_results'] if r['role'] == role])
                            for role in DEVELOPMENT_ROLES}}
    return output


def choose_leader(rows, tolerance=1e-12):
    best = max(r['metrics']['score']['mean'] for r in rows)
    candidates = [r for r in rows if best - r['metrics']['score']['mean'] <= tolerance]
    return min(candidates, key=lambda row: (
        HEADS.index(row['family_id'].split('/')[0]),
        REPRESENTATIONS.index(row['family_id'].split('/')[1])))


def build_recommendation(comparison, results, config):
    leader = choose_leader(comparison['tables']['development-matched']['family_rows'],
                           config['tie']['absolute_tolerance'])
    family_id = leader['family_id']
    general = next(r for r in comparison['tables']['development-general']['family_rows']
                   if r['family_id'] == family_id)
    return {
        'schema_version': 1, 'kind': 'development-selected semantic recommendation',
        'family_id': family_id, 'development_selected': True,
        'matched': leader, 'general': general,
        'paired_vs_comparator': {role: comparison['tables'][role]['paired_vs_comparator'][family_id]
                                 for role in DEVELOPMENT_ROLES},
        'rule': 'Highest matched outer mean; ties within 1e-12 prefer Ridge, KRR, SVR then declared representation order.',
        'qualification': 'Post-hoc development selection on reused overlapping holdouts; optimistic, not independent final evidence or a scientific improvement claim.',
        'procedures': deepcopy(comparison['procedures']),
        'resource_cost': results['runtime'],
        'next_change': 'Review paired effects, controls and resource costs; retaining the frozen classical benchmark is permitted. No automatic next change.',
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
        'public_feedback': 'No Public score participates in selection.',
    }


def render_markdown(comparison, recommendation):
    lines = ['# Change 03 semantic development comparison', '',
             'Final is unmeasured; Private is unknown. Reused holdouts overlap; '
             'variability and paired differences are descriptive. The matrix leader '
             'is post-hoc development-selected and optimistic.', '']
    def cell(row, metric):
        value = row['metrics'][metric]
        return f"{value['mean']:.6f} ± {value['sample_sd']:.6f}"
    for role, table in comparison['tables'].items():
        lines += [f'## {role}', '', '### Independently tuned systems', '',
                  '| Family | Q ± SD | R ± SD | Score ± SD | Selected fraction ± SD | Paired score delta ± SD |',
                  '|---|---:|---:|---:|---:|---:|']
        for row in table['family_rows']:
            delta = table['paired_vs_comparator'][row['family_id']]['summary']['score']
            lines.append(f"| {row['family_id']} | {cell(row, 'q')} | {cell(row, 'r')} | {cell(row, 'score')} | "
                         f"{cell(row, 'selection_fraction')} | {delta['mean']:+.6f} ± {delta['sample_sd']:.6f} |")
        lines += ['', 'Tuning differs by family; these are not representation-only gains.', '',
                  '### Fixed representation controls', '',
                  'Ridge alpha=10, inclusion C=1, top-gain fraction=0.70; raw-gain order.', '',
                  '| Representation | Q ± SD | R ± SD | Score ± SD | Selected fraction ± SD |',
                  '|---|---:|---:|---:|---:|']
        for row in table['control_rows']:
            lines.append(f"| {row['family_id']} | {cell(row, 'q')} | {cell(row, 'r')} | {cell(row, 'score')} | {cell(row, 'selection_fraction')} |")
        lines += ['', '### Same-fit policy comparisons', '',
                  '| Family | Policy | Q ± SD | R ± SD | Score ± SD | Selected fraction ± SD |',
                  '|---|---|---:|---:|---:|---:|']
        for row in table['policy_rows']:
            lines.append(f"| {row['family_id']} | {row['policy_family']} | {cell(row, 'q')} | {cell(row, 'r')} | {cell(row, 'score')} | {cell(row, 'selection_fraction')} |")
        lines += ['', '### Fixed representation contrasts', '',
                  '| Left − right | Paired score delta ± SD |', '|---|---:|']
        for row in table['fixed_representation_contrasts']:
            value = row['summary']['score']
            lines.append(f"| {row['left']} − {row['right']} | {value['mean']:+.6f} ± {value['sample_sd']:.6f} |")
        lines += ['']
    lines += ['## Procedure identities', '']
    for name, procedure in comparison['procedures'].items():
        score = procedure['by_geometry']['development-matched']['score']
        lines.append(f"- **{name}**: matched {score['mean']:.6f} ± {score['sample_sd']:.6f}. {procedure['qualification']}")
    lines += ['', f"Development-selected semantic family: **{recommendation['family_id']}**.", '',
              recommendation['qualification'], '',
              'Full-precision per-split canonical fields, fold-specific choices, min/max, '
              'paired Q/R/selection deltas, tuned contrasts and conditional selection effects '
              'are in the structured comparison. Runtime/resource fields are separate from '
              'scientific metrics. No pooled official score is computed.', '']
    return '\n'.join(lines)


def rate_record(numerator, denominator):
    numerator, denominator = set(numerator), set(denominator)
    if not numerator <= denominator:
        raise SemanticError('diagnostic numerator is not a subset of denominator')
    return {'count': len(numerator), 'denominator': len(denominator),
            'rate': len(numerator) / len(denominator) if denominator else None,
            'ids': sorted(numerator), 'denominator_ids': sorted(denominator)}


def error_counts(context, row):
    """Error rates are stratum rates; undefined strata are explicitly None."""
    ids = tuple(row['predictions']['ids'])
    papers = development_records(context, ids)
    truth = context.guard.labels_for(ids)
    selected = {i for i, priority in row['primary_priorities'] if priority > 0}
    if not selected <= set(ids):
        raise SemanticError('diagnostic mask contains non-reporting IDs')
    by_rating = {label: {i for i in ids if truth[i] == label} for label in range(1, 6)}
    positive = {i for i in ids if truth[i] > 1}
    venues = {}
    for venue in sorted({p.venue for p in papers}):
        venue_ids = {p.id for p in papers if p.venue == venue}
        venues[venue] = {'selection': rate_record(selected & venue_ids, venue_ids),
                         'worthwhile_recall': rate_record(selected & venue_ids & positive,
                                                         venue_ids & positive)}
    return {
        'split_id': row['outer_id'], 'role': row['role'],
        'rating1_inclusions': rate_record(selected & by_rating[1], by_rating[1]),
        'false_exclusions': {str(label): rate_record(by_rating[label] - selected, by_rating[label])
                             for label in range(2, 6)},
        'high_value_recovery': {
            '4': rate_record(selected & by_rating[4], by_rating[4]),
            '5': rate_record(selected & by_rating[5], by_rating[5]),
            '4-5': rate_record(selected & (by_rating[4] | by_rating[5]), by_rating[4] | by_rating[5])},
        'venues': venues,
    }


def aggregate_rates(records):
    numerator = sum(r['count'] for r in records)
    denominator = sum(r['denominator'] for r in records)
    unique_ids = set().union(*(set(r['ids']) for r in records))
    unique_denominator = set().union(*(set(r['denominator_ids']) for r in records))
    rates = [r['rate'] for r in records if r['rate'] is not None]
    return {'split_appearances': numerator, 'denominator_split_appearances': denominator,
            'appearance_rate': numerator / denominator if denominator else None,
            'unique_papers': len(unique_ids), 'unique_denominator_papers': len(unique_denominator),
            'per_split_rate': describe(rates) if rates else None,
            'n_undefined_strata': len(records) - len(rates)}


def error_summaries(results, config, context):
    validate_results(results, config, context)
    families_in = [*results['families'], *results['controls'], results['references']['comparator']]
    output = {}
    for family in families_in:
        per_split = [error_counts(context, row) for row in family['outer_results']]
        geometries = {}
        for role in DEVELOPMENT_ROLES:
            rows = [r for r in per_split if r['role'] == role]
            venues = sorted({v for row in rows for v in row['venues']})
            geometries[role] = {
                'rating1_inclusions': aggregate_rates([r['rating1_inclusions'] for r in rows]),
                'false_exclusions': {str(label): aggregate_rates([
                    r['false_exclusions'][str(label)] for r in rows]) for label in range(2, 6)},
                'high_value_recovery': {label: aggregate_rates([
                    r['high_value_recovery'][label] for r in rows]) for label in ('4', '5', '4-5')},
                'venues': {venue: {name: aggregate_rates([
                    row['venues'][venue][name] for row in rows if venue in row['venues']])
                    for name in ('selection', 'worthwhile_recall')} for venue in venues},
            }
        output[family['family_id']] = {'per_split': per_split, 'by_geometry': geometries}
    return output


def _mask_rank(row):
    priority = dict(row['primary_priorities'])
    ordered = sorted((i for i, value in priority.items() if value > 0), key=lambda i: (-priority[i], i))
    return set(ordered), {i: index for index, i in enumerate(ordered, 1)}, priority


def _example(context, identity, row, reference, category):
    paper, = development_records(context, [identity])
    label = context.guard.labels_for([identity])[identity]
    def method(source):
        selected, ranks, priorities = _mask_rank(source)
        predictions = source['predictions']
        index = predictions['ids'].index(identity)
        return {
            'selected': identity in selected, 'rank': ranks.get(identity),
            'priority': priorities[identity],
            'raw_gain': predictions['expected_gain'][index],
            'p_positive': predictions['p_positive'][index],
            'settings': source.get('choice', {
                key: source.get(key) for key in ('chosen_hyperparameter', 'chosen_policy_family', 'chosen_params')}),
        }
    return {'id': identity, 'split_id': row['outer_id'], 'role': row['role'], 'category': category,
            'title': paper.title, 'venue': paper.venue, 'year': paper.year, 'label': label,
            'gain': (label - 1) / 4, 'candidate': method(row), 'comparator': method(reference)}


def paired_lics(context, row, reference):
    papers = development_records(context, row['predictions']['ids'])
    if set(row['predictions']['ids']) != set(reference['predictions']['ids']):
        raise SemanticError('LICS paired validation IDs differ')
    development_records(context, reference['predictions']['ids'])
    ids = {p.id for p in papers if p.venue == 'lics'}
    truth = context.guard.labels_for(ids)
    left, _, _ = _mask_rank(row)
    right, _, _ = _mask_rank(reference)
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
    for name, denominator in (('worthwhile_recovery', positive), ('high_value_recovery', high),
                               ('rating1_inclusion', ones)):
        candidate, comparator = rate_record(left & denominator, denominator), rate_record(right & denominator, denominator)
        rates[name] = {'candidate': candidate, 'comparator': comparator,
                       'delta_count': candidate['count'] - comparator['count'],
                       'delta_rate': candidate['rate'] - comparator['rate'] if denominator else None}
    examples = []
    for category, identities in categories.items():
        examples.extend(_example(context, i, row, reference, category) for i in identities)
    examples.sort(key=lambda item: (item['category'],
        -item['candidate']['priority'] if 'rating1' in item['category'] else -item['gain'],
        item['id'], item['split_id']))
    return {'split_id': row['outer_id'], 'role': row['role'], 'rates': rates,
            'categories': {name: sorted(values) for name, values in categories.items()},
            'examples': examples}


def lics_analysis(results, context):
    reference = {r['outer_id']: r for r in results['references']['comparator']['outer_results']}
    output = {}
    for family in [*results['families'], *results['controls']]:
        rows = [paired_lics(context, row, reference[row['outer_id']]) for row in family['outer_results']]
        geometries = {}
        for role in DEVELOPMENT_ROLES:
            selected = [r for r in rows if r['role'] == role]
            categories = {}
            for name in selected[0]['categories']:
                appearances = [i for r in selected for i in r['categories'][name]]
                categories[name] = {'split_appearances': len(appearances), 'unique_papers': len(set(appearances))}
            rates = {name: {'candidate': aggregate_rates([r['rates'][name]['candidate'] for r in selected]),
                            'comparator': aggregate_rates([r['rates'][name]['comparator'] for r in selected]),
                            'paired_delta_count': describe([r['rates'][name]['delta_count'] for r in selected])}
                     for name in selected[0]['rates']}
            examples = [e for r in selected for e in r['examples']]
            examples.sort(key=lambda e: (e['category'],
                -e['candidate']['priority'] if 'rating1' in e['category'] else -e['gain'],
                e['id'], e['split_id']))
            geometries[role] = {'categories': categories, 'rates': rates, 'examples': examples}
        output[family['family_id']] = {'per_split': rows, 'by_geometry': geometries}
    return output


def ordering_diagnostic(context, row, outer_index):
    from .selection import encode_priorities, order_ids
    ids = tuple(row['predictions']['ids'])
    development_records(context, ids)
    truth = context.guard.labels_for(ids)
    mask, ranks, _ = _mask_rank(row)
    predictions = row['predictions']
    utilities = {key: dict(zip(ids, predictions[key])) for key in ('expected_gain', 'p_positive')
                 if predictions[key] is not None}
    all_order = order_ids(ids, utilities)
    all_metrics = evaluate(truth.items(), encode_priorities(ids, all_order).items()).__dict__.copy()
    random_rows = []
    for j in range(10):
        seed = 400000 + 100 * outer_index + j
        ordered = sorted(mask)
        random.Random(seed).shuffle(ordered)
        priorities = encode_priorities(ids, ordered)
        metrics = evaluate(truth.items(), priorities.items()).__dict__.copy()
        if metrics['r'] != row['primary_metrics']['r'] or metrics['n_selected'] != len(mask):
            raise SemanticError('random ordering changed the selection mask/recall')
        random_rows.append({'seed': seed, 'order': ordered, 'metrics': metrics})
    random_mean = {metric: statistics.mean(r['metrics'][metric] for r in random_rows) for metric in METRICS}
    selected_order = sorted(mask, key=lambda i: ranks[i])
    high_value = {'4': {i for i in ids if truth[i] == 4}, '5': {i for i in ids if truth[i] == 5},
                  '4-5': {i for i in ids if truth[i] >= 4}}
    top50 = set(selected_order[:50])
    return {
        'split_id': row['outer_id'], 'role': row['role'], 'diagnostic_only': True,
        'selected_ids': selected_order, 'model_metrics': row['primary_metrics'],
        'same_fit_all_metrics': all_metrics, 'random_orders': random_rows, 'random_mean_metrics': random_mean,
        'selection_delta': {metric: row['primary_metrics'][metric] - all_metrics[metric] for metric in METRICS},
        'ordering_delta': {metric: row['primary_metrics'][metric] - random_mean[metric] for metric in METRICS},
        'top50_high_value_recovery': {label: rate_record(top50 & values, values) for label, values in high_value.items()},
        'selected_high_value_ranks': {label: {
            'rank_summary': describe([ranks[i] for i in values & mask]) if values & mask else None,
            'n_excluded': len(values - mask), 'denominator': len(values)}
            for label, values in high_value.items()},
        'interpretation': 'Conditional same-fit selection and same-mask ordering diagnostics; not additive causal contributions or tuning objectives.',
    }


def ordering_analysis(results, context):
    output = {}
    for family in [*results['families'], *results['controls'], results['references']['comparator']]:
        rows = [ordering_diagnostic(context, row, index) for index, row in enumerate(family['outer_results'])]
        output[family['family_id']] = {
            'per_split': rows,
            'by_geometry': {role: {
                'selection_effect': metric_summary([r['selection_delta'] for r in rows if r['role'] == role]),
                'ordering_effect': metric_summary([r['ordering_delta'] for r in rows if r['role'] == role]),
                'top50_recovery': {label: aggregate_rates([
                    r['top50_high_value_recovery'][label] for r in rows if r['role'] == role])
                    for label in ('4', '5', '4-5')},
            } for role in DEVELOPMENT_ROLES},
        }
    return output


def analyze_errors(results, config, context):
    validate_results(results, config, context)
    references = {r['outer_id']: r for r in results['references']['comparator']['outer_results']}
    examples = {}
    for family in [*results['families'], *results['controls'], results['references']['comparator']]:
        by_geometry = {}
        for role in DEVELOPMENT_ROLES:
            included, excluded = [], []
            for row in family['outer_results']:
                if row['role'] != role:
                    continue
                counts = error_counts(context, row)
                reference = references[row['outer_id']]
                included.extend(_example(context, i, row, reference, 'rating1_inclusion')
                                for i in counts['rating1_inclusions']['ids'])
                for stratum in counts['false_exclusions'].values():
                    excluded.extend(_example(context, i, row, reference, 'worthwhile_exclusion')
                                    for i in stratum['ids'])
            included.sort(key=lambda e: (-e['candidate']['priority'], e['id'], e['split_id']))
            excluded.sort(key=lambda e: (-e['gain'], e['id'], e['split_id']))
            by_geometry[role] = {'rating1_inclusions': included[:10], 'worthwhile_exclusions': excluded[:10],
                                  'example_limit_per_category': 10}
        examples[family['family_id']] = by_geometry
    return {
        'schema_version': 1, 'kind': 'frozen semantic development diagnostics',
        'diagnostic_only': True, 'deployable': False,
        'configuration_checksum': results['configuration_checksum'], 'identity': results['identity'],
        'errors': error_summaries(results, config, context), 'lics': lics_analysis(results, context),
        'ordering': ordering_analysis(results, context), 'representative_examples': examples,
        'notes': {
            'denominators': 'Stratum rates have explicit denominators; no-positive stratum rates are null. Canonical whole-split R remains unchanged.',
            'overlap': 'Split appearances and unique-paper counts are different; repeated holdouts are not independent.',
            'selection_ordering': 'Conditional nonadditive diagnostics; top-50 and errors are never tuning objectives.',
            'venue_shift': 'Matched/general stay separate. Observable test has no ICLP; transferable ICLP training rows are retained.',
            'scope': 'Observations from frozen predictions only. Future hypotheses require a separately authorized change.',
        },
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
    }


REQUIRED_ACCEPTANCE_CHECKS = (
    'complete_suite', 'foundation_read_only', 'historical_hashes',
    'clean_offline_reproduction', 'fresh_fit_reproduction',
    'fresh_extraction_reproduction', 'interrupted_resume',
    'cache_content_identity', 'embedding_dependency_invalidation', 'prior_results_comparison',
)


def verify_acceptance(results, config, context, directory):
    """Validate output artifacts plus receipts of checks actually executed.

    Missing/failed receipts remain failed, never inferred from tests or intentions.
    This function does not fit, extract or run commands on the user's behalf.
    """
    from pathlib import Path
    from .data import ROOT, sha256
    from .semantic import historical_inventory, read_json, semantic_source_fingerprint
    from .splits import fingerprint
    directory = Path(directory)
    validate_results(results, config, context)
    comparison = build_comparison(results, config, context)
    recommendation = build_recommendation(comparison, results, config)
    checks = {}
    artifacts = {}
    expected_reports = {
        'comparison.json': comparison, 'recommendation.json': recommendation,
        'errors.json': analyze_errors(results, config, context),
        'representation-controls.json': {'schema_version': 1, 'controls': results['controls']},
        'resources.json': results['runtime'],
    }
    for name, expected in expected_reports.items():
        path = directory / name
        checks[name] = path.is_file() and read_json(path) == expected
        if path.is_file():
            artifacts[name] = sha256(path)
    markdown = directory / 'comparison.md'
    checks['comparison.md'] = markdown.is_file() and markdown.read_text() == render_markdown(comparison, recommendation)
    if markdown.is_file():
        artifacts['comparison.md'] = sha256(markdown)
    checks['historical_hashes_current'] = historical_inventory(config) == results['references']['historical_hashes']
    checks['source_identity'] = results['identity']['source_implementation_fingerprint'] == semantic_source_fingerprint()
    checks['lock_identity'] = results['identity']['lock_sha256'] == sha256(ROOT / 'uv.lock')
    checks['coverage'] = (sum(len(f['outer_results']) for f in results['families']) == 150
                           and sum(len(f['outer_results']) for f in results['controls']) == 50)
    inputs = results.get('input_artifacts', {})
    checks['input_artifact_schema'] = set(inputs) == {'config', 'references', 'embeddings'}
    paths = {}
    for name, entry in inputs.items():
        path = Path(entry['path'])
        path = path if path.is_absolute() else ROOT / path
        paths[name] = path
        checks[f'input_{name}'] = path.is_file() and sha256(path) == entry['sha256']
        if path.is_file():
            artifacts[f'input_{name}'] = sha256(path)
    checks['embedding_payload_chain'] = False
    checks['model_assets'] = False
    if checks['input_artifact_schema'] and all(checks[f'input_{name}'] for name in paths):
        from .embeddings import cache_material, development_pool, load_cache, verify_assets
        pool = development_pool(context)
        index = read_json(paths['embeddings'])
        material = cache_material(config, results['configuration_checksum'],
                                  {'encoders': index['material']['encoders']}, pool,
                                  verify_model_files=False)
        store = load_cache(paths['embeddings'], pool, material)
        identity = results['identity']
        checks['embedding_payload_chain'] = (
            identity.get('embedding_identity') == store.identity
            and identity.get('embedding_payload') == store.payload_identity
            and fingerprint(store.payload_identity) == store.identity)
        models_path = directory / 'models.json'
        if models_path.is_file():
            models = read_json(models_path)
            checks['model_assets'] = models['encoders'] == index['material']['encoders']
            for name, profile in config['encoders'].items():
                verify_assets(Path(models['model_dir']) / name, models['encoders'][name], name, profile)
            artifacts['models.json'] = sha256(models_path)
    evidence_path = directory / 'execution-evidence.json'
    evidence = read_json(evidence_path) if evidence_path.is_file() else {}
    receipt_checks = evidence.get('checks', {})
    commands = evidence.get('commands', [])
    command_validity = []
    for command in commands:
        log = Path(command.get('log_path', ''))
        valid = (command.get('exit_code') == 0 and bool(command.get('command'))
                 and log.is_file() and sha256(log) == command.get('log_sha256'))
        command_validity.append(valid)
    for name in REQUIRED_ACCEPTANCE_CHECKS:
        receipt = receipt_checks.get(name, {})
        indices = receipt.get('command_indices', [])
        proof = Path(receipt.get('proof_path', ''))
        valid = (receipt.get('passed') is True and bool(indices)
                 and all(type(i) is int and 0 <= i < len(command_validity) and command_validity[i] for i in indices)
                 and proof.is_file() and sha256(proof) == receipt.get('proof_sha256'))
        if valid:
            detail = read_json(proof)
            valid = (detail.get('passed') is True
                     and detail.get('source_implementation_fingerprint') == semantic_source_fingerprint()
                     and detail.get('configuration_checksum') == results['configuration_checksum'])
        checks[name] = bool(valid)
    if evidence_path.is_file():
        artifacts['execution-evidence.json'] = sha256(evidence_path)
    return {
        'schema_version': 1, 'kind': 'semantic acceptance evidence',
        'complete': all(checks.values()), 'checks': checks,
        'configuration_checksum': results['configuration_checksum'],
        'identity': results['identity'], 'artifact_sha256': artifacts,
        'execution_evidence': evidence, 'resource_measurements': results['runtime'],
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
        'scope': 'No final/test priorities, submission or Kaggle action; stop before any next change.',
    }
