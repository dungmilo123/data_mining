"""Paired outer analysis, missingness diagnostics and the pilot decision."""
from __future__ import annotations

from collections import defaultdict
import json
import math
import statistics
from pathlib import Path

from ..metric import evaluate
from .config import PilotError

CONFIGS = ('title_bge', 'enriched_bge', 'enriched_tfidf_ridge')
GEOMETRIES = ('matched', 'general', 'all')
RATE_KEYS = (
    'selection_rate', 'worthwhile_recall', 'label1_inclusion_rate',
    'label2_exclusion_rate', 'label3_exclusion_rate',
    'label23_exclusion_rate', 'label4_recovery_rate', 'label5_recovery_rate',
    'label45_recovery_rate')


def _geometry(rows, geometry):
    if geometry == 'matched':
        return [row for row in rows if row['role'] == 'development-matched']
    if geometry == 'general':
        return [row for row in rows if row['role'] == 'development-general']
    return list(rows)


def _stats(values):
    values = [float(value) for value in values]
    if not values:
        return {'mean': None, 'sd': None, 'min': None, 'max': None, 'n': 0}
    return {
        'mean': statistics.mean(values),
        'sd': statistics.stdev(values) if len(values) > 1 else 0.0,
        'min': min(values), 'max': max(values), 'n': len(values),
    }


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _paper_group_stats(ids, truth, rank, weight, selected, total_weight, q):
    ids = set(ids)
    selected_group = selected & ids
    worthwhile = {identity for identity in ids if truth[identity] > 1}
    recovered = {identity for identity in selected_group if truth[identity] > 1}
    ones = {identity for identity in ids if truth[identity] == 1}
    twos = {identity for identity in ids if truth[identity] == 2}
    threes = {identity for identity in ids if truth[identity] == 3}
    fours = {identity for identity in ids if truth[identity] == 4}
    fives = {identity for identity in ids if truth[identity] == 5}
    high = fours | fives
    twos_threes = twos | threes
    gain = {identity: (truth[identity] - 1) / 4 for identity in ids}
    contribution = math.fsum(
        weight[identity] * gain[identity] for identity in selected_group) / total_weight
    selected_gain = math.fsum(gain[identity] for identity in selected_group)
    return {
        'n': len(ids),
        'n_selected': len(selected_group),
        'selection_rate': _rate(len(selected_group), len(ids)),
        'n_worthwhile': len(worthwhile),
        'n_worthwhile_selected': len(recovered),
        'worthwhile_recall': _rate(len(recovered), len(worthwhile)),
        'n_label1': len(ones),
        'n_label1_selected': len(ones & selected_group),
        'label1_inclusion_rate': _rate(len(ones & selected_group), len(ones)),
        'n_label2': len(twos),
        'n_label2_excluded': len(twos - selected_group),
        'label2_exclusion_rate': _rate(len(twos - selected_group), len(twos)),
        'n_label3': len(threes),
        'n_label3_excluded': len(threes - selected_group),
        'label3_exclusion_rate': _rate(len(threes - selected_group), len(threes)),
        'n_label23': len(twos_threes),
        'n_label23_excluded': len(twos_threes - selected_group),
        'label23_exclusion_rate': _rate(len(twos_threes - selected_group),
                                         len(twos_threes)),
        'n_label4': len(fours),
        'n_label4_selected': len(fours & selected_group),
        'label4_recovery_rate': _rate(len(fours & selected_group), len(fours)),
        'n_label5': len(fives),
        'n_label5_selected': len(fives & selected_group),
        'label5_recovery_rate': _rate(len(fives & selected_group), len(fives)),
        'n_label45': len(high),
        'n_label45_selected': len(high & selected_group),
        'label45_recovery_rate': _rate(len(high & selected_group), len(high)),
        'selected_gain_sum': selected_gain,
        'mean_selected_gain': _rate(selected_gain, len(selected_group)),
        'q_contribution': contribution,
        'q_share': _rate(contribution, q) if q else None,
    }


def _split_analysis(context, pool, row, name):
    entry = row['configs'][name]
    ids = tuple(entry['prediction']['ids'])
    truth = context.guard.labels_for(ids)
    priority = {identity: value for identity, value in entry['policy']['priority']}
    if set(priority) != set(ids):
        raise PilotError(f'{row["outer_id"]}/{name}: priority IDs differ')
    ordered = sorted((identity for identity in ids if priority[identity] > 0),
                     key=lambda identity: (-priority[identity], identity))
    weight = {identity: 1 / math.log2(index + 2)
              for index, identity in enumerate(ordered)}
    total_weight = math.fsum(weight.values())
    gain = {identity: (truth[identity] - 1) / 4 for identity in ids}
    q = (math.fsum(weight[identity] * gain[identity] for identity in ordered)
         / total_weight) if ordered else 0.0
    recovered = sum(truth[identity] > 1 for identity in ordered)
    worthwhile_total = sum(label > 1 for label in truth.values())
    r = recovered / worthwhile_total if worthwhile_total else 0.0
    score = 2 * q * r / (q + r) if q > 0 and r > 0 else 0.0
    metrics = evaluate(truth.items(), priority.items()).__dict__.copy()
    if any(abs(metrics[key] - value) > 1e-12 for key, value in (
            ('q', q), ('r', r), ('score', score))):
        raise PilotError(f'{row["outer_id"]}/{name}: canonical metric replay differs')
    if tuple(entry['policy']['selected_ids']) != tuple(ordered):
        raise PilotError(f'{row["outer_id"]}/{name}: selected order differs')
    selected = set(ordered)
    by_id = pool.by_id()
    truths = {identity: truth[identity] for identity in ids}
    groups = {
        'abstract_usable': {identity for identity in ids
                            if by_id[identity].usable_abstract},
        'abstract_fallback': {identity for identity in ids
                              if not by_id[identity].usable_abstract},
    }
    for identity in ids:
        groups.setdefault(f'venue_{by_id[identity].venue}', set()).add(identity)
    group_stats = {
        name: _paper_group_stats(ids, truths, ordered, weight, selected,
                                 total_weight, q)
        for name, ids in groups.items()}
    return {
        'outer_id': row['outer_id'], 'role': row['role'],
        'metrics': metrics, 'q': q, 'r': r, 'score': score,
        'selected_ids': list(ordered), 'total_weight': total_weight,
        'groups': group_stats,
        'examples': _examples(truth, selected, priority, by_id, ordered),
    }


def _examples(truth, selected, priority, by_id, ordered):
    rank = {identity: index + 1 for index, identity in enumerate(ordered)}
    def record(identity, category, gain_value):
        paper = by_id[identity]
        return {
            'category': category, 'id': identity, 'title': paper.title,
            'venue': paper.venue, 'label': truth[identity],
            'usable_abstract': paper.usable_abstract,
            'priority': priority[identity],
            'rank': rank.get(identity),
            'gain': (truth[identity] - 1) / 4,
            'gain_value': gain_value,
        }
    ones = [identity for identity in selected if truth[identity] == 1]
    low_excluded = [identity for identity in truth
                    if truth[identity] in (2, 3) and identity not in selected]
    high_excluded = [identity for identity in truth
                     if truth[identity] in (4, 5) and identity not in selected]
    return {
        'rating1_inclusions': [record(identity, 'rating1_inclusion', None)
                               for identity in sorted(
                                   ones, key=lambda identity: (priority[identity] * -1,
                                                               identity))[:3]],
        'rating23_exclusions': [record(identity, 'rating23_exclusion', None)
                                for identity in sorted(
                                    low_excluded,
                                    key=lambda identity: (priority[identity],
                                                          identity))[:3]],
        'rating45_exclusions': [record(identity, 'rating45_exclusion', None)
                                for identity in sorted(
                                    high_excluded,
                                    key=lambda identity: (priority[identity],
                                                          identity))[:3]],
    }


def _empty_group():
    return {
        'n': 0, 'n_selected': 0, 'n_worthwhile': 0,
        'n_worthwhile_selected': 0, 'n_label1': 0, 'n_label1_selected': 0,
        'n_label2': 0, 'n_label2_excluded': 0, 'n_label3': 0,
        'n_label3_excluded': 0, 'n_label23': 0, 'n_label23_excluded': 0,
        'n_label4': 0, 'n_label4_selected': 0, 'n_label5': 0,
        'n_label5_selected': 0, 'n_label45': 0, 'n_label45_selected': 0,
        'selected_gain_sum': 0.0, 'selection_rate': None,
        'worthwhile_recall': None, 'label1_inclusion_rate': None,
        'label2_exclusion_rate': None, 'label3_exclusion_rate': None,
        'label23_exclusion_rate': None, 'label4_recovery_rate': None,
        'label5_recovery_rate': None, 'label45_recovery_rate': None,
        'mean_selected_gain': None, 'q_contribution_mean': 0.0,
        'q_share_mean': None, 'n_splits': 0,
    }


def _aggregate_group(rows):
    if not rows:
        return _empty_group()
    total = defaultdict(float)
    count_keys = (
        'n', 'n_selected', 'n_worthwhile', 'n_worthwhile_selected',
        'n_label1', 'n_label1_selected', 'n_label2', 'n_label2_excluded',
        'n_label3', 'n_label3_excluded', 'n_label23', 'n_label23_excluded',
        'n_label4', 'n_label4_selected', 'n_label5', 'n_label5_selected',
        'n_label45', 'n_label45_selected', 'selected_gain_sum')
    for row in rows:
        for key in count_keys:
            total[key] += row[key]
    q_contributions = [row['q_contribution'] for row in rows]
    q_shares = [row['q_share'] for row in rows if row['q_share'] is not None]
    result = {key: int(total[key]) for key in count_keys}
    result.update({
        'selected_gain_sum': float(total['selected_gain_sum']),
        'selection_rate': _rate(total['n_selected'], total['n']),
        'worthwhile_recall': _rate(total['n_worthwhile_selected'],
                                    total['n_worthwhile']),
        'label1_inclusion_rate': _rate(total['n_label1_selected'], total['n_label1']),
        'label2_exclusion_rate': _rate(total['n_label2_excluded'], total['n_label2']),
        'label3_exclusion_rate': _rate(total['n_label3_excluded'], total['n_label3']),
        'label23_exclusion_rate': _rate(total['n_label23_excluded'],
                                         total['n_label23']),
        'label4_recovery_rate': _rate(total['n_label4_selected'], total['n_label4']),
        'label5_recovery_rate': _rate(total['n_label5_selected'], total['n_label5']),
        'label45_recovery_rate': _rate(total['n_label45_selected'],
                                        total['n_label45']),
        'mean_selected_gain': _rate(total['selected_gain_sum'], total['n_selected']),
        'q_contribution_mean': statistics.mean(q_contributions),
        'q_share_mean': statistics.mean(q_shares) if q_shares else None,
        'n_splits': len(rows),
    })
    return result


def _config_summary(analysis_rows, name):
    rows = [{**row['configs'][name], 'role': row['role'],
             'outer_id': row['outer_id']} for row in analysis_rows]
    geometry = {}
    for label in GEOMETRIES:
        subset = [row for row in rows
                  if label == 'all' or row['role'].endswith(label)]
        metrics = {key: _stats(row['metrics'][key] for row in subset)
                   for key in ('q', 'r', 'score', 'n_selected',
                               'selection_fraction', 'n_worthwhile_recovered')}
        groups = defaultdict(list)
        for row in subset:
            for group_name, group in row['groups'].items():
                groups[group_name].append(group)
        geometry[label] = {
            'n_splits': len(subset), 'metrics': metrics,
            'groups': {group_name: _aggregate_group(group_rows)
                       for group_name, group_rows in sorted(groups.items())},
        }
    return {'config': name, 'geometries': geometry}


def _paired(rows, left, right, geometry='all'):
    subset = [row for row in rows
              if geometry == 'all' or row['role'].endswith(geometry)]
    if not subset:
        raise PilotError(f'no rows for geometry {geometry}')
    output = {}
    for key in ('q', 'r', 'score', 'selection_fraction'):
        deltas = [row['configs'][left]['metrics'][key]
                  - row['configs'][right]['metrics'][key] for row in subset]
        output[key] = {
            'mean': statistics.mean(deltas),
            'sd': statistics.stdev(deltas) if len(deltas) > 1 else 0.0,
            'min': min(deltas), 'max': max(deltas), 'n': len(deltas),
            'positive_folds': sum(value > 1e-12 for value in deltas),
            'negative_folds': sum(value < -1e-12 for value in deltas),
            'zero_folds': sum(abs(value) <= 1e-12 for value in deltas),
        }
    return output


def _group_delta(rows, left, right, geometry, group):
    subset = [row for row in rows
              if (geometry == 'all' or row['role'].endswith(geometry))
              and group in row['configs'][left]['groups']
              and group in row['configs'][right]['groups']]
    left_rows = [row['configs'][left]['groups'][group] for row in subset]
    right_rows = [row['configs'][right]['groups'][group] for row in subset]
    left_agg, right_agg = _aggregate_group(left_rows), _aggregate_group(right_rows)
    keys = ('n_selected', 'n_worthwhile_selected', 'n_label1_selected',
            'n_label23_excluded', 'n_label45_selected', 'selected_gain_sum',
            'q_contribution_mean', 'q_share_mean', 'selection_rate',
            'worthwhile_recall', 'label1_inclusion_rate',
            'label23_exclusion_rate', 'label45_recovery_rate')
    return {key: (None if left_agg.get(key) is None or right_agg.get(key) is None
                  else left_agg[key] - right_agg[key]) for key in keys}


def _stratum(rows, name, geometry):
    subset = [row for row in rows
              if geometry == 'all' or row['role'].endswith(geometry)]
    groups = set()
    for row in subset:
        groups.update(row['configs'][name]['groups'])
    return {group: _aggregate_group(
                [row['configs'][name]['groups'][group] for row in subset
                 if group in row['configs'][name]['groups']])
            for group in sorted(groups)}


def _rating_diagnostics(rows, name, geometry):
    summary = _stratum(rows, name, geometry)
    result = {}
    for group, values in summary.items():
        if not group.startswith('venue_') and group not in (
                'abstract_usable', 'abstract_fallback'):
            continue
        result[group] = {
            'n_appearances': values['n'],
            'rating1_included': values['n_label1_selected'],
            'rating1_inclusion_rate': values['label1_inclusion_rate'],
            'rating2_excluded': values['n_label2_excluded'],
            'rating2_exclusion_rate': values['label2_exclusion_rate'],
            'rating3_excluded': values['n_label3_excluded'],
            'rating3_exclusion_rate': values['label3_exclusion_rate'],
            'rating23_excluded': values['n_label23_excluded'],
            'rating23_exclusion_rate': values['label23_exclusion_rate'],
            'rating45_recovered': values['n_label45_selected'],
            'rating45_recovery_rate': values['label45_recovery_rate'],
        }
    return result


def _lics_concentration(rows, left, right, geometry):
    venues = sorted({key[6:] for row in rows for key in row['configs'][left]['groups']
                     if key.startswith('venue_')})
    deltas = {}
    for venue in venues:
        deltas[venue] = _group_delta(rows, left, right, geometry, f'venue_{venue}')
    lics = deltas.get('lics', {})
    test_venues = [venue for venue in ('cav', 'lics', 'kr', 'lpnmr')
                   if venue in deltas]
    non_lics = [venue for venue in test_venues if venue != 'lics']
    positive_q = {venue: max(0.0, deltas[venue]['q_contribution_mean'] or 0.0)
                  for venue in test_venues}
    positive_r = {venue: max(0, deltas[venue]['n_worthwhile_selected'] or 0)
                  for venue in test_venues}
    q_total = sum(positive_q.values())
    r_total = sum(positive_r.values())
    return {
        'by_test_venue': {venue: deltas[venue] for venue in test_venues},
        'diagnostic_iclp': deltas.get('iclp'),
        'lics_positive_q_share': (positive_q['lics'] / q_total) if q_total else None,
        'lics_positive_recovery_share': (positive_r['lics'] / r_total) if r_total else None,
        'non_lics_mean_q_delta': (statistics.mean(
            deltas[venue]['q_contribution_mean'] or 0.0 for venue in non_lics)
            if non_lics else None),
        'non_lics_recovery_delta': sum(
            deltas[venue]['n_worthwhile_selected'] or 0 for venue in non_lics),
        'at_expense_of': [venue for venue in non_lics
                          if (deltas[venue]['n_worthwhile_selected'] or 0) < 0
                          and (deltas[venue]['n_selected'] or 0) < 0],
        'qualification': 'Q contributions are conditional within global ranks; no subset Q/R score is computed.',
    }


def _classify(primary, rules):
    matched = primary['matched']
    general = primary['general']
    score = matched['score']
    q = matched['q']
    r = matched['r']
    promising = (
        score['mean'] >= rules['meaningful_matched_gain']
        and score['positive_folds'] >= rules['matched_direction_folds']
        and general['score']['mean'] >= rules['general_noninferiority_loss']
        and general['score']['positive_folds'] >= rules['general_direction_folds']
        and (not rules['promising_requires_positive_q_or_r']
             or q['mean'] > 0 or r['mean'] > 0))
    negative = (
        score['mean'] <= rules['negative_matched_loss']
        and score['negative_folds'] >= rules['matched_direction_folds'])
    if promising:
        outcome = 'promising'
    elif negative:
        outcome = 'negative'
    else:
        outcome = 'inconclusive'
    return {
        'classification': outcome,
        'matched_mean_score_delta': score['mean'],
        'matched_positive_folds': score['positive_folds'],
        'matched_negative_folds': score['negative_folds'],
        'matched_q_delta': q['mean'],
        'matched_r_delta': r['mean'],
        'general_mean_score_delta': general['score']['mean'],
        'general_positive_folds': general['score']['positive_folds'],
        'general_q_delta': general['q']['mean'],
        'general_r_delta': general['r']['mean'],
    }


def build_analysis(config, results, context, pool, embeddings_path=None,
                   results_path=None):
    if results.get('complete') is not True:
        raise PilotError('results are incomplete')
    rows = results['outer_results']
    if len(rows) != 10:
        raise PilotError('analysis requires ten outer rows')
    analysis_rows = []
    for row in rows:
        configs = {name: _split_analysis(context, pool, row, name)
                   for name in CONFIGS}
        analysis_rows.append({**row, 'configs': configs})
    summaries = {name: _config_summary(analysis_rows, name) for name in CONFIGS}
    by_id = pool.by_id()
    group_names = sorted({key for row in analysis_rows
                          for key in row['configs']['title_bge']['groups']})
    geometry_groups = {}
    for geometry in GEOMETRIES:
        geometry_groups[geometry] = {}
        for group in group_names:
            subset = [row for row in analysis_rows
                      if (geometry == 'all' or row['role'].endswith(geometry))
                      and group in row['configs']['title_bge']['groups']]
            geometry_groups[geometry][group] = {
                'title_bge': _aggregate_group(
                    [row['configs']['title_bge']['groups'][group]
                     for row in subset]),
                'enriched_bge': _aggregate_group(
                    [row['configs']['enriched_bge']['groups'][group]
                     for row in subset]),
                'enriched_tfidf_ridge': _aggregate_group(
                    [row['configs']['enriched_tfidf_ridge']['groups'][group]
                     for row in subset]),
            }
            geometry_groups[geometry][group]['enriched_bge_minus_title_bge'] = _group_delta(
                analysis_rows, 'enriched_bge', 'title_bge', geometry, group)
            geometry_groups[geometry][group][
                'enriched_tfidf_ridge_minus_title_bge'] = _group_delta(
                    analysis_rows, 'enriched_tfidf_ridge', 'title_bge',
                    geometry, group)
    paired = {
        'enriched_bge_minus_title_bge': {
            geometry: _paired(analysis_rows, 'enriched_bge', 'title_bge', geometry)
            for geometry in GEOMETRIES},
        'enriched_tfidf_ridge_minus_title_bge': {
            geometry: _paired(analysis_rows, 'enriched_tfidf_ridge',
                              'title_bge', geometry)
            for geometry in GEOMETRIES},
        'enriched_tfidf_ridge_minus_enriched_bge': {
            geometry: _paired(analysis_rows, 'enriched_tfidf_ridge',
                              'enriched_bge', geometry)
            for geometry in GEOMETRIES},
    }
    ratings = {
        name: {geometry: _rating_diagnostics(analysis_rows, name, geometry)
               for geometry in GEOMETRIES}
        for name in CONFIGS
    }
    concentration = {
        'enriched_bge_minus_title_bge': {
            geometry: _lics_concentration(analysis_rows, 'enriched_bge',
                                         'title_bge', geometry)
            for geometry in GEOMETRIES},
        'enriched_tfidf_ridge_minus_title_bge': {
            geometry: _lics_concentration(analysis_rows, 'enriched_tfidf_ridge',
                                         'title_bge', geometry)
            for geometry in GEOMETRIES},
    }
    primary = paired['enriched_bge_minus_title_bge']
    secondary = paired['enriched_tfidf_ridge_minus_title_bge']
    primary_class = _classify(primary, config['decision_rules'])
    secondary_class = _classify(secondary, config['decision_rules'])
    outcome = primary_class['classification']
    if outcome == 'promising':
        acquisition = {
            'justified': True,
            'reason': ('The primary same-estimator enriched representation cleared the '
                       'predeclared matched-gain and direction thresholds; confirm on '
                       'broader coverage before treating this as a general effect.'),
        }
    elif outcome == 'negative':
        acquisition = {
            'justified': False,
            'reason': ('The primary enriched representation degraded matched performance '
                       'with consistent direction; more abstracts are not justified by '
                       'this pilot.'),
        }
    else:
        acquisition = {
            'justified': False,
            'reason': ('The primary enriched representation did not clear the predeclared '
                       'matched-gain and direction thresholds; more abstracts are not '
                       'justified by this pilot alone.'),
        }
    coverage = {
        'development_papers': len(pool.ids),
        'usable_abstracts': len(pool.usable_ids),
        'title_only_fallbacks': len(pool.fallback_ids),
        'usable_fraction': len(pool.usable_ids) / len(pool.ids),
        'development_venue_counts': {},
        'usable_by_venue': {},
        'fallback_by_venue': {},
    }
    for paper in pool.papers:
        coverage['development_venue_counts'][paper.venue] = (
            coverage['development_venue_counts'].get(paper.venue, 0) + 1)
        target = 'usable_by_venue' if paper.usable_abstract else 'fallback_by_venue'
        coverage[target][paper.venue] = coverage[target].get(paper.venue, 0) + 1
    runtime = dict(results.get('runtime', {}))
    embedding_index = None
    if embeddings_path and Path(embeddings_path).is_file():
        index = Path(embeddings_path)
        embedding_index = json.loads(index.read_text(encoding='utf-8'))
        runtime['embedding_index_bytes'] = index.stat().st_size
        runtime['embedding_shard_bytes'] = sum(
            path.stat().st_size for path in index.parent.glob('bge-*.npz'))
        runtime['embedding_index'] = str(index)
        runtime['embedding_runtime'] = embedding_index.get('runtime')
        runtime['embedding_text_stats'] = {
            key: value for key, value in embedding_index.get('text_stats', {}).items()
            if key not in ('token_counts', 'truncated_ids')
        }
    storage = {
        'references_json_bytes': None,
        'results_json_bytes': None,
        'embedding_index_bytes': runtime.get('embedding_index_bytes'),
        'embedding_shard_bytes': runtime.get('embedding_shard_bytes'),
    }
    if results_path and Path(results_path).is_file():
        storage['results_json_bytes'] = Path(results_path).stat().st_size
    reference_path = results.get('references', {}).get('path')
    if reference_path and Path(reference_path).is_file():
        storage['references_json_bytes'] = Path(reference_path).stat().st_size
    accepted_rows = [row['accepted_reference']['original_policy']['metrics']['score']
                     for row in rows if row['role'] == 'development-matched']
    accepted_reference = {
        'family_id': rows[0]['accepted_reference']['family_id'],
        'accepted_original_policy_matched_score': statistics.mean(accepted_rows),
        'fixed_policy_title_bge_matched_score': summaries['title_bge'][
            'geometries']['matched']['metrics']['score']['mean'],
        'qualification': ('The original accepted per-outer inner-selected policies are '
                          'context only; the controlled comparison uses one fixed policy.'),
    }
    examples = {}
    for geometry in GEOMETRIES:
        examples[geometry] = {
            name: {
                'rating1_inclusions': [
                    item for row in analysis_rows
                    if geometry == 'all' or row['role'].endswith(geometry)
                    for item in row['configs'][name]['examples']['rating1_inclusions']
                ][:5],
                'rating23_exclusions': [
                    item for row in analysis_rows
                    if geometry == 'all' or row['role'].endswith(geometry)
                    for item in row['configs'][name]['examples']['rating23_exclusions']
                ][:5],
                'rating45_exclusions': [
                    item for row in analysis_rows
                    if geometry == 'all' or row['role'].endswith(geometry)
                    for item in row['configs'][name]['examples']['rating45_exclusions']
                ][:5],
            }
            for name in CONFIGS
        }
    return {
        'schema_version': 1,
        'kind': 'limited enriched-reading pilot analysis',
        'configuration_checksum': results['configuration_checksum'],
        'identities': results['identities'],
        'coverage': coverage,
        'summaries': summaries,
        'accepted_reference': accepted_reference,
        'storage': storage,
        'paired': paired,
        'decision': {
            'primary_comparison': config['decision_rules']['primary_comparison'],
            'secondary_comparison': config['decision_rules']['secondary_comparison'],
            'primary': primary_class,
            'secondary': secondary_class,
            'overall_outcome': outcome,
            'further_acquisition': acquisition,
            'classification_rule': {
                'meaningful_matched_gain': config['decision_rules'][
                    'meaningful_matched_gain'],
                'negative_matched_loss': config['decision_rules'][
                    'negative_matched_loss'],
                'matched_direction_folds': config['decision_rules'][
                    'matched_direction_folds'],
                'general_noninferiority_loss': config['decision_rules'][
                    'general_noninferiority_loss'],
                'general_direction_folds': config['decision_rules'][
                    'general_direction_folds'],
                'primary_is_fixed': 'enriched_bge_minus_title_bge',
                'secondary_cannot_upgrade_primary': True,
            },
            'seven_required_reports': {
                'overall_paired_score_difference': primary_class[
                    'matched_mean_score_delta'],
                'q_r_differences': {
                    'q': primary_class['matched_q_delta'],
                    'r': primary_class['matched_r_delta'],
                },
                'variability_and_direction': {
                    'matched_score': primary['matched']['score'],
                    'general_score': primary['general']['score'],
                },
                'performance_by_abstract_availability': geometry_groups['all'][
                    'abstract_usable']['enriched_bge_minus_title_bge'],
                'venue_failure_modes': concentration[
                    'enriched_bge_minus_title_bge']['all'],
                'runtime_storage_reproduction_cost': runtime,
                'accepted_reference_context': accepted_reference,
                'additional_acquisition_justified': acquisition['justified'],
            },
        },
        'strata': geometry_groups,
        'ratings': ratings,
        'venue_concentration': concentration,
        'examples': examples,
        'runtime': runtime,
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
        'public_feedback': 'none used',
        'qualification': ('Ten overlapping reused development partitions; no independent '
                          'holdout. Differences are descriptive, not significance claims.'),
    }


def _fmt(value, digits=4):
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def _metric_row(summary, config_name, geometry):
    metrics = summary[config_name]['geometries'][geometry]['metrics']
    return {
        'config': config_name,
        'q': metrics['q']['mean'],
        'r': metrics['r']['mean'],
        'score': metrics['score']['mean'],
        'score_sd': metrics['score']['sd'],
        'selected': metrics['selection_fraction']['mean'],
    }


def _paired_row(pair, geometry):
    return {
        'score': pair[geometry]['score']['mean'],
        'score_sd': pair[geometry]['score']['sd'],
        'q': pair[geometry]['q']['mean'],
        'r': pair[geometry]['r']['mean'],
        'positive': pair[geometry]['score']['positive_folds'],
        'negative': pair[geometry]['score']['negative_folds'],
        'n': pair[geometry]['score']['n'],
    }


def render_markdown(analysis, results):
    lines = []
    add = lines.append
    add('# Limited Phase 4 enriched-reading pilot')
    add('')
    add('**Scope:** exploratory development-only evaluation of the frozen '
        '`main-v5` snapshot. No API acquisition, final-holdout access, Kaggle '
        'submission, encoder fine-tuning, external model, ensemble-weight search '
        'or automatic follow-up. Private performance is unknown.')
    add('')
    add('## Frozen inputs and controls')
    add('')
    add(f"- Feature-input identity: `{results['identities']['feature_input_identity']}`")
    add(f"- Snapshot provenance identity: `{results['identities']['snapshot_provenance_identity']}`")
    add(f"- Enriched BGE content identity: `{results['identities']['embedding_identity']}`")
    add(f"- Development papers: {analysis['coverage']['development_papers']:,}; "
        f"usable abstracts: {analysis['coverage']['usable_abstracts']:,} "
        f"({analysis['coverage']['usable_fraction']:.2%}); title-only fallbacks: "
        f"{analysis['coverage']['title_only_fallbacks']:,}.")
    add(f"- Truncated BGE inputs: {results['coverage']['truncated_bge_inputs']} "
        f"(max token count {_fmt(results['coverage']['max_bge_tokens'], 0)}).")
    add('- Primary comparison: `enriched_bge - title_bge`, same KRR estimator and '
        'per-outer accepted hyperparameters, fixed `top-gain` fraction `0.70` '
        'for selection and ordering. `enriched_tfidf_ridge` is a secondary '
        'model-family challenger and cannot upgrade the primary decision.')
    add('- All ten accepted development outer partitions; whole-split Q/R/Score is '
        'primary. Stratum tables are conditional diagnostics, not competition scores.')
    accepted = analysis['accepted_reference']
    add(f"- Accepted title-only KRR/BGE original-policy context: matched "
        f"{_fmt(accepted['accepted_original_policy_matched_score'])}; the fixed-policy "
        f"title-only control scores {_fmt(accepted['fixed_policy_title_bge_matched_score'])}. "
        f"{accepted['qualification']}")
    add('')
    add('## Whole-split results')
    add('')
    add('| Geometry | Configuration | Q | R | Score mean | Score SD | Selected |')
    add('|---|---|---:|---:|---:|---:|---:|')
    for geometry in ('matched', 'general', 'all'):
        for name in CONFIGS:
            row = _metric_row(analysis['summaries'], name, geometry)
            add(f"| {geometry} | `{name}` | {_fmt(row['q'])} | {_fmt(row['r'])} | "
                f"{_fmt(row['score'])} | {_fmt(row['score_sd'])} | "
                f"{row['selected']:.2%} |")
    add('')
    add('## Paired differences')
    add('')
    add('| Comparison | Geometry | Score delta | SD | Q delta | R delta | Positive / negative folds |')
    add('|---|---|---:|---:|---:|---:|---:|')
    for label, paired in (
            ('enriched_bge - title_bge',
             analysis['paired']['enriched_bge_minus_title_bge']),
            ('enriched_tfidf_ridge - title_bge',
             analysis['paired']['enriched_tfidf_ridge_minus_title_bge']),
            ('enriched_tfidf_ridge - enriched_bge',
             analysis['paired']['enriched_tfidf_ridge_minus_enriched_bge'])):
        for geometry in ('matched', 'general', 'all'):
            row = _paired_row(paired, geometry)
            add(f"| {label} | {geometry} | {_fmt(row['score'])} | {_fmt(row['score_sd'])} | "
                f"{_fmt(row['q'])} | {_fmt(row['r'])} | "
                f"{row['positive']} / {row['negative']} (n={row['n']}) |")
    add('')
    add('## Abstract availability and test-supported venues')
    add('')
    add('| Geometry / stratum | Configuration | Selected | Worthwhile recall | '
        'Rating-1 included | Rating-2/3 excluded | Rating-4/5 recovered | Q contribution |')
    add('|---|---|---:|---:|---:|---:|---:|---:|')
    strata = analysis['strata']['all']
    for group in ('abstract_usable', 'abstract_fallback',
                  'venue_cav', 'venue_lics', 'venue_kr', 'venue_lpnmr',
                  'venue_iclp'):
        if group not in strata:
            continue
        for name in CONFIGS:
            values = strata[group][name]
            add(f"| {group} | `{name}` | {values['n_selected']}/{values['n']} | "
                f"{_fmt(values['worthwhile_recall'])} | "
                f"{values['n_label1_selected']}/{values['n_label1']} | "
                f"{values['n_label23_excluded']}/{values['n_label23']} | "
                f"{values['n_label45_selected']}/{values['n_label45']} | "
                f"{_fmt(values['q_contribution_mean'])} |")
    add('')
    add('### LICS concentration')
    add('')
    conc = analysis['venue_concentration']['enriched_bge_minus_title_bge']['all']
    add(f"- LICS share of positive test-venue Q-contribution delta: "
        f"{_fmt(conc['lics_positive_q_share'])}; positive recovered-paper delta share: "
        f"{_fmt(conc['lics_positive_recovery_share'])}.")
    add(f"- Non-LICS mean test-venue Q-contribution delta: "
        f"{_fmt(conc['non_lics_mean_q_delta'])}; non-LICS recovered delta: "
        f"{_fmt(conc['non_lics_recovery_delta'])}.")
    add(f"- Test venues with negative recovered and selected deltas: "
        f"{conc['at_expense_of'] or 'none'}.")
    add(f"- {conc['qualification']}")
    add('')
    add('| Test venue | Q-contribution delta | Recovered delta | Rating-1 delta | Selected delta |')
    add('|---|---:|---:|---:|---:|')
    for venue, values in conc['by_test_venue'].items():
        add(f"| {venue} | {_fmt(values['q_contribution_mean'])} | "
            f"{_fmt(values['n_worthwhile_selected'])} | "
            f"{_fmt(values['n_label1_selected'])} | "
            f"{_fmt(values['n_selected'])} |")
    add('')
    add('## Decision analysis')
    add('')
    decision = analysis['decision']
    primary = decision['primary']
    add(f"1. Overall paired matched score difference versus title-only BGE: "
        f"**{_fmt(primary['matched_mean_score_delta'])}**.")
    add(f"2. Matched Q/R differences: **{_fmt(primary['matched_q_delta'])} / "
        f"{_fmt(primary['matched_r_delta'])}**.")
    add(f"3. Matched direction: **{primary['matched_positive_folds']} positive, "
        f"{primary['matched_negative_folds']} negative** of 5; general mean delta "
        f"{_fmt(primary['general_mean_score_delta'])} "
        f"({primary['general_positive_folds']}/5 positive).")
    add(f"4. Abstract-availability diagnostic: usable-abstract Q-contribution delta "
        f"{_fmt(decision['seven_required_reports']['performance_by_abstract_availability']['q_contribution_mean'])}; "
        f"title-fallback Q-contribution delta "
        f"{_fmt(analysis['strata']['all']['abstract_fallback']['enriched_bge_minus_title_bge']['q_contribution_mean'])}.")
    add(f"5. Venue failure modes: LICS Q-contribution delta "
        f"{_fmt(conc['by_test_venue']['lics']['q_contribution_mean'])}; CAV/KR/LPNMR "
        f"recovered deltas {conc['by_test_venue']['cav']['n_worthwhile_selected']}/"
        f"{conc['by_test_venue']['kr']['n_worthwhile_selected']}/"
        f"{conc['by_test_venue']['lpnmr']['n_worthwhile_selected']}.")
    runtime = analysis['runtime']
    embedding_runtime = runtime.get('embedding_runtime') or {}
    add(f"6. Runtime/storage: enriched encoding "
        f"{_fmt(embedding_runtime.get('wall_seconds'), 2)} s wall, "
        f"{_fmt(embedding_runtime.get('cpu_seconds'), 2)} s CPU; outer fits "
        f"{_fmt(runtime.get('wall_seconds'), 2)} s wall, "
        f"{_fmt(runtime.get('cpu_seconds'), 2)} s CPU; enriched embedding index "
        f"{runtime.get('embedding_index_bytes', 0):,} bytes plus "
        f"{runtime.get('embedding_shard_bytes', 0):,} shard bytes.")
    add(f"7. Additional abstract acquisition justified: **{decision['further_acquisition']['justified']}**. "
        f"{decision['further_acquisition']['reason']}")
    add('')
    add('## Outcome')
    add('')
    add(f"Primary classification: **{decision['overall_outcome']}**. "
        f"Secondary TF-IDF/Ridge classification: **{decision['secondary']['classification']}**.")
    add('')
    add('The classification is based on the predeclared practical thresholds, not '
        'a significance test. The ten holdouts overlap and were reused for model '
        'family evaluation; this is not an independent estimate. No Private '
        'leaderboard improvement is claimed.')
    add('')
    add('## Selected diagnostic examples')
    add('')
    for category in ('rating1_inclusions', 'rating23_exclusions', 'rating45_exclusions'):
        add(f"### {category.replace('_', ' ').title()}")
        examples = analysis['examples']['matched']['enriched_bge'][category]
        if not examples:
            add('None in the selected matched folds.')
        for item in examples:
            add(f"- `{item['id']}` ({item['venue']}, label {item['label']}, "
                f"usable={item['usable_abstract']}, rank={item['rank']}): {item['title']}")
        add('')
    add('## Reproducibility and limits')
    add('')
    add('- Fit count: 10 enriched-BGE KRR folds and 10 enriched-TF-IDF Ridge folds; '
        'the title-only baseline reuses 10 accepted saved prediction sets and was not refit.')
    add('- TF-IDF vocabularies, Ridge heads and KRR heads are fit only on each outer '
        'training complement. Abstract text is frozen by content identity before fitting.')
    add('- The development usable-abstract rate is partial and uneven across venues; '
        'LPNMR has no usable development abstracts, so its diagnostics are fallback-only.')
    add('- ICLP is retained in training but absent from test; its diagnostics are '
        'reported separately and are not test-supported.')
    add('- Final holdout is unmeasured and Private performance is unknown. This pilot '
        'stops for review; it does not authorize another change.')
    add('')
    return '\n'.join(lines) + '\n'
