"""Development-only selection/ordering decomposition and conditional oracles.

All five conditions use the frozen recommended-family outer predictions and the
canonical evaluator. Oracle construction receives development labels only after
prediction and policy choices are frozen. Oracle selection is an exact dynamic
program over subsequences of the fixed model order; it returns candidate masks,
never its own metric formula.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import math
import random
import statistics

import numpy as np

from .classical import (ClassicalError, DEVELOPMENT_ROLES, METRICS, _partition,
                        random_seed)
from .metric import evaluate
from .selection import apply_policy, default_order_field, encode_priorities, order_ids


def _validate_ordinary_artifact(document, name, kind):
    if not isinstance(document, dict):
        raise ClassicalError(f'{name} must be a JSON object')
    if document.get('diagnostic_only') is True or document.get('deployable') is False:
        raise ClassicalError(f'{name} is nondeployable/diagnostic and cannot be used here')
    if document.get('kind') != kind:
        raise ClassicalError(f'{name} has unexpected kind {document.get("kind")!r}')


def validate_recommendation(recommendation):
    _validate_ordinary_artifact(recommendation, 'recommendation', 'classical recommendation')
    if recommendation.get('deployable') is not True:
        raise ClassicalError('recommendation is not marked deployable')
    family_id = recommendation.get('family_id')
    if not isinstance(family_id, str) or '/' not in family_id:
        raise ClassicalError('recommendation lacks a family id')
    return family_id


def _family(results, family_id):
    for family in results.get('families', []):
        if family.get('family_id') == family_id:
            if not family.get('complete'):
                raise ClassicalError(f'recommended family is incomplete: {family_id}')
            return family
    raise ClassicalError(f'recommended family is absent from results: {family_id}')


def _truth(guard, ids):
    truth = guard.labels_for(ids)
    return [(identity, truth[identity]) for identity in ids]


def _score(guard, ids, ordered_ids):
    priority = encode_priorities(ids, ordered_ids)
    labels = guard.labels_for(ids)
    return evaluate([(identity, labels[identity]) for identity in ids],
                    list(priority.items()))


def _mean(values):
    return math.fsum(values) / len(values) if values else 0.0


def _sd(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _summary(rows):
    return {metric: {'mean': _mean([row[metric] for row in rows]),
                     'sample_sd': _sd([row[metric] for row in rows]),
                     'min': min(row[metric] for row in rows),
                     'max': max(row[metric] for row in rows)}
            for metric in METRICS}


def global_oracle(labels):
    """Exact canonical-score maximizer over every inclusion count.

    Papers are ordered by true decreasing gain, ties by ascending string ID,
    matching the evaluator's ranking rule. For any selected count k the top-k
    prefix simultaneously maximizes Q (best gains at the smallest discounted
    ranks) and R (it contains the most worthwhile papers possible), so sweeping
    k=0..n yields the global upper bound over all subsets and orderings. The
    curve and the winning evaluation are produced by the canonical evaluator;
    this is a nondeployable diagnostic, never a prediction.
    """
    if not isinstance(labels, Mapping):
        raise ClassicalError('global oracle labels must be a mapping')
    ids = list(labels)
    truth = list(labels.items())
    # Canonical validation of identity, label and empty-prediction contracts.
    evaluate(truth, [(identity, 0.0) for identity in ids])
    order = sorted(ids, key=lambda identity: (-(labels[identity] - 1), identity))
    total_positives = sum(labels[identity] > 1 for identity in ids)
    curve = []
    best = None
    for k in range(len(order) + 1):
        priority = encode_priorities(ids, order[:k])
        metrics = evaluate(truth, list(priority.items()))
        row = {'k': k, 'n_selected': metrics.n_selected,
               'selection_fraction': metrics.selection_fraction,
               'n_worthwhile_recovered': metrics.n_worthwhile_recovered,
               'q': metrics.q, 'r': metrics.r, 'score': metrics.score}
        curve.append(row)
        if best is None or row['score'] > best['score']:
            best = row
    return {
        'selected_ids': order[:best['n_selected']],
        'score': best['score'], 'q': best['q'], 'r': best['r'],
        'n_selected': best['n_selected'],
        'selection_fraction': best['selection_fraction'],
        'n_worthwhile_recovered': best['n_worthwhile_recovered'],
        'curve': curve,
        'resource': {'n_items': len(ids), 'n_positive': total_positives,
                     'evaluations': len(curve)},
    }


def global_oracle_report(context):
    """Evaluate the global true-gain oracle on every development partition."""
    per_split = []
    for outer_id in context.config['outer_order']:
        partition = _partition(context, outer_id)
        ids = tuple(partition['validation_ids'])
        result = global_oracle(context.guard.labels_for(ids))
        per_split.append({
            'outer_id': outer_id, 'role': partition['role'], 'n': len(ids),
            'selected_ids': result['selected_ids'],
            'score': result['score'], 'q': result['q'], 'r': result['r'],
            'n_selected': result['n_selected'],
            'selection_fraction': result['selection_fraction'],
            'n_worthwhile_recovered': result['n_worthwhile_recovered'],
            'curve': result['curve'],
        })
    aggregates = {}
    for role in DEVELOPMENT_ROLES:
        rows = [row for row in per_split if row['role'] == role]
        if not rows:
            continue
        aggregates[role] = {'n_splits': len(rows), 'metrics': _summary(rows),
                            'mean_curve': [
                                {'k': k,
                                 'q': _mean([row['curve'][k]['q'] for row in rows]),
                                 'r': _mean([row['curve'][k]['r'] for row in rows]),
                                 'score': _mean([row['curve'][k]['score'] for row in rows])}
                                for k in range(len(rows[0]['curve']))]}
    return {
        'schema_version': 1,
        'kind': 'global true-gain oracle',
        'diagnostic_only': True,
        'deployable': False,
        'definition': 'Sort all split papers by decreasing true gain (ties by ascending '
                      'string ID), evaluate every prefix k=0..n with the canonical '
                      'evaluator, and keep the highest score.',
        'interpretation': 'Absolute nondeployable upper bound for each 298-paper split; '
                          'uses hidden labels at prediction time and is not a model, '
                          'submission or attainable performance estimate.',
        'per_split': per_split,
        'aggregates': aggregates,
        'notes': {
            'selection': 'For a fixed k, the top-k true-gain prefix maximizes both Q and '
                         'R, so the sweep bounds all subsets and orderings.',
            'ties': 'The first strictly higher score wins, so equal-score prefixes keep '
                    'the smallest k.',
        },
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
    }


def oracle_selection(ordered_ids, labels, all_ids=None):
    """Exact canonical-score maximizer over subsequences of a fixed model order.

    State (i,k,h) stores the largest discounted-gain numerator for the first i
    papers, k selected and h worthwhile papers recovered. Since the Q denominator
    and R are fixed at (k,h), keeping only the largest numerator is sufficient.
    """
    order = list(ordered_ids)
    n = len(order)
    if all_ids is not None and set(order) != set(all_ids):
        raise ClassicalError('oracle order does not cover the evaluation ids')
    if len(set(order)) != n:
        raise ClassicalError('oracle order contains duplicate ids')
    if any(identity not in labels for identity in order):
        raise ClassicalError('oracle order contains an unlabelled id')
    gains = [(labels[identity] - 1) / 4.0 for identity in order]
    positives = [1 if labels[identity] > 1 else 0 for identity in order]
    total_positives = sum(positives)
    if n == 0:
        return {'selected_ids': [], 'score': 0.0, 'q': 0.0, 'r': 0.0,
                'n_selected': 0, 'selection_fraction': 0.0,
                'n_worthwhile_recovered': 0,
                'resource': {'n_items': 0, 'n_positive': 0, 'states': 1,
                             'terminal_states': 1}}
    hmax = total_positives
    best = np.full((n + 1, hmax + 1), -np.inf, dtype=np.float64)
    best[0, 0] = 0.0
    back = np.zeros((n + 1, n + 1, hmax + 1), dtype=np.uint8)
    weights = [1.0 / math.log2(k + 1) for k in range(1, n + 1)]
    states = 1
    for i in range(1, n + 1):
        gain = gains[i - 1]
        delta = positives[i - 1]
        upper = min(i, n)
        for k in range(upper, 0, -1):
            contribution = weights[k - 1] * gain
            previous = best[k - 1]
            if delta:
                candidate = np.full(hmax + 1, -np.inf, dtype=np.float64)
                candidate[1:] = previous[:-1] + contribution
            else:
                candidate = previous + contribution
            current = best[k]
            update = candidate > current
            if update.any():
                current[update] = candidate[update]
                back[i, k, update] = 1
            states += int(update.size)
    cumulative_weight = [0.0]
    for weight in weights:
        cumulative_weight.append(cumulative_weight[-1] + weight)
    best_choice = None
    terminal_states = 0
    for k in range(0, n + 1):
        for h in range(0, hmax + 1):
            numerator = best[k, h]
            if not math.isfinite(float(numerator)):
                continue
            terminal_states += 1
            if k == 0:
                q = 0.0
            else:
                q = float(numerator) / cumulative_weight[k]
            r = h / total_positives if total_positives else 0.0
            score = 2 * q * r / (q + r) if q > 0 and r > 0 else 0.0
            candidate = (score, q, r, k, h)
            if best_choice is None or score > best_choice[0]:
                best_choice = candidate
    if best_choice is None:
        raise ClassicalError('oracle selection found no reachable terminal state')
    score, q, r, k, h = best_choice
    selected_reversed = []
    current_i, current_k, current_h = n, k, h
    while current_i > 0 and current_k > 0:
        if back[current_i, current_k, current_h]:
            selected_reversed.append(order[current_i - 1])
            current_k -= 1
            current_h -= positives[current_i - 1]
        current_i -= 1
    selected = list(reversed(selected_reversed))
    if len(selected) != k:
        raise ClassicalError('oracle selection reconstruction length mismatch')
    priority = encode_priorities(order, selected)
    evaluation = evaluate([(identity, labels[identity]) for identity in order],
                          list(priority.items()))
    if abs(evaluation.score - score) > 1e-9:
        raise ClassicalError('oracle reconstruction does not reproduce its DP score')
    return {
        'selected_ids': selected,
        'score': evaluation.score, 'q': evaluation.q, 'r': evaluation.r,
        'n_selected': evaluation.n_selected,
        'selection_fraction': evaluation.selection_fraction,
        'n_worthwhile_recovered': evaluation.n_worthwhile_recovered,
        'resource': {'n_items': n, 'n_positive': total_positives,
                     'states': states, 'terminal_states': terminal_states},
    }


def decompose(results, recommendation, context):
    if results.get('schema_version') != context.config['output_schema']['results_version']:
        raise ClassicalError('results schema version mismatch')
    if results.get('diagnostic_only') is True or results.get('deployable') is False:
        raise ClassicalError('diagnostic results cannot be decomposed again')
    family_id = validate_recommendation(recommendation)
    family = _family(results, family_id)
    model_id = family['model_id']
    total_resource = Counter()
    per_split = []
    for outer_index, outer_id in enumerate(context.config['outer_order']):
        outer_result = next((row for row in family['outer_results']
                             if row['outer_id'] == outer_id), None)
        if outer_result is None:
            raise ClassicalError(f'{family_id}: missing outer result {outer_id}')
        outer = _partition(context, outer_id)
        ids = tuple(outer_result['predictions']['ids'])
        if ids != tuple(outer['validation_ids']):
            raise ClassicalError(f'{outer_id}: prediction ids do not match evaluation ids')
        utilities = {}
        for field in ('p_positive', 'expected_gain'):
            values = outer_result['predictions'].get(field)
            if values is not None:
                utilities[field] = dict(zip(ids, (float(value) for value in values)))
        labels = context.guard.labels_for(ids)
        truth = [(identity, labels[identity]) for identity in ids]
        policy = apply_policy(ids, utilities, model_id,
                              outer_result['chosen_policy_family'],
                              **outer_result['chosen_params'])
        stored_priority = dict(outer_result['primary_priorities'])
        if policy.priority != stored_priority:
            raise ClassicalError(f'{outer_id}: stored primary priorities do not reproduce')
        model_selected = _score(context.guard, ids, policy.selected_ids)
        order_field = default_order_field(utilities)
        all_order = order_ids(ids, utilities, order_field)
        all_selected = _score(context.guard, ids, all_order)
        # Random order on exactly the frozen model mask, canonical selected IDs.
        canonical_selected = sorted(policy.selected_ids)
        random_orders = []
        random_metrics = []
        for index in range(context.config['random']['count']):
            seed = random_seed(context.config, outer_index, index)
            shuffled = list(canonical_selected)
            random.Random(seed).shuffle(shuffled)
            priority = encode_priorities(ids, shuffled)
            metrics = evaluate(truth, list(priority.items()))
            random_metrics.append(metrics.__dict__.copy())
            random_orders.append({'seed': seed, 'order': shuffled,
                                  'metrics': metrics.__dict__.copy()})
        random_mean = {metric: _mean([row[metric] for row in random_metrics])
                       for metric in METRICS}
        random_sd = {metric: _sd([row[metric] for row in random_metrics])
                     for metric in METRICS}
        oracle_order = sorted(policy.selected_ids,
                              key=lambda identity: (-(labels[identity] - 1),
                                                    identity))
        oracle_ordered = _score(context.guard, ids, oracle_order)
        oracle_mask = oracle_selection(all_order, labels, all_ids=ids)
        for key, value in oracle_mask['resource'].items():
            total_resource[key] += value
        if set(policy.selected_ids) != set(canonical_selected):
            raise ClassicalError('random ordering changed the model mask')
        conditions = {
            'model_order_all_selected': all_selected.__dict__.copy(),
            'model_order_model_selected': model_selected.__dict__.copy(),
            'random_order_model_selected': {
                'summary_mean': random_mean, 'summary_sample_sd': random_sd,
                'seeds': random_orders,
                'n_seeds': len(random_orders),
                'same_mask': set(policy.selected_ids) == set(canonical_selected),
            },
            'oracle_order_model_selected': oracle_ordered.__dict__.copy(),
            'oracle_selection_model_order': {
                **{key: oracle_mask[key] for key in
                   ('score', 'q', 'r', 'n_selected', 'selection_fraction',
                    'n_worthwhile_recovered')},
                'selected_ids': oracle_mask['selected_ids'],
                'resource': oracle_mask['resource'],
            },
        }
        paired = {
            'selection_effect_model_selected_minus_all': {
                metric: model_selected.__dict__[metric] - all_selected.__dict__[metric]
                for metric in METRICS},
            'model_ordering_minus_random_mean': {
                metric: model_selected.__dict__[metric] - random_mean[metric]
                for metric in METRICS},
            'oracle_ordering_headroom': {
                metric: oracle_ordered.__dict__[metric] - model_selected.__dict__[metric]
                for metric in METRICS},
            'oracle_selection_headroom': {
                metric: oracle_mask[metric] - model_selected.__dict__[metric]
                for metric in METRICS},
            'n_selected_model': model_selected.n_selected,
            'n_selected_oracle': oracle_mask['n_selected'],
        }
        per_split.append({'outer_id': outer_id, 'role': outer['role'],
                          'conditions': conditions, 'paired': paired})
    aggregates = {}
    for role in DEVELOPMENT_ROLES:
        split_rows = [row for row in per_split if row['role'] == role]
        if not split_rows:
            continue
        condition_rows = {}
        for condition in ('model_order_all_selected', 'model_order_model_selected',
                          'random_order_model_selected', 'oracle_order_model_selected',
                          'oracle_selection_model_order'):
            if condition == 'random_order_model_selected':
                rows_for_condition = [row['conditions'][condition]['summary_mean']
                                      for row in split_rows]
            else:
                rows_for_condition = [row['conditions'][condition] for row in split_rows]
            condition_rows[condition] = _summary(rows_for_condition)
        paired_rows = {
            'selection_effect_model_selected_minus_all': _summary(
                [row['paired']['selection_effect_model_selected_minus_all']
                 for row in split_rows]),
            'model_ordering_minus_random_mean': _summary(
                [row['paired']['model_ordering_minus_random_mean']
                 for row in split_rows]),
            'oracle_ordering_headroom': _summary(
                [row['paired']['oracle_ordering_headroom'] for row in split_rows]),
            'oracle_selection_headroom': _summary(
                [row['paired']['oracle_selection_headroom'] for row in split_rows]),
            'n_selected_model_mean': _mean([row['paired']['n_selected_model']
                                            for row in split_rows]),
            'n_selected_oracle_mean': _mean([row['paired']['n_selected_oracle']
                                             for row in split_rows]),
        }
        aggregates[role] = {'n_splits': len(split_rows),
                            'conditions': condition_rows, 'paired': paired_rows}
    return {
        'schema_version': context.config['output_schema']['decomposition_version'],
        'kind': 'conditional selection and ordering decomposition',
        'diagnostic_only': True,
        'deployable': False,
        'family_id': family_id,
        'model_id': model_id,
        'feature_id': family['feature_id'],
        'condition_notes': {
            'model_order_all_selected': 'all outer papers, model order',
            'model_order_model_selected': 'frozen model mask, model order',
            'random_order_model_selected': 'same frozen model mask, canonical-ID '
                                           'random order, ten seeds per split',
            'oracle_order_model_selected': 'same frozen model mask, true-gain order',
            'oracle_selection_model_order': 'exact score-maximizing subsequence of '
                                            'the fixed model order; conditional bound',
        },
        'interpretation':
            'Oracle conditions are conditional, nondeployable upper bounds. Selection '
            'and ordering headroom are not additive and are not estimates of attainable '
            'final performance.',
        'per_split': per_split,
        'aggregates': aggregates,
        'resource': {'oracle_dp': dict(total_resource),
                     'n_outer_splits': len(per_split),
                     'random_seeds_per_split': context.config['random']['count']},
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
    }


def _rate(numerator, denominator):
    return None if denominator == 0 else numerator / denominator


def _stratum(rows):
    total = len(rows)
    selected = sum(row['selected'] for row in rows)
    positives = sum(row['label'] > 1 for row in rows)
    recovered = sum(row['selected'] and row['label'] > 1 for row in rows)
    false_inclusions = sum(row['selected'] and row['label'] == 1 for row in rows)
    false_exclusions = sum((not row['selected']) and row['label'] > 1 for row in rows)
    rating_one = sum(row['label'] == 1 for row in rows)
    return {'n': total, 'selected': selected,
            'selection_fraction': _rate(selected, total),
            'worthwhile': positives, 'worthwhile_recovered': recovered,
            'worthwhile_recall': _rate(recovered, positives),
            'false_inclusions': false_inclusions,
            'false_inclusion_rate': _rate(false_inclusions, total),
            'false_exclusions': false_exclusions,
            'false_exclusion_rate': _rate(false_exclusions, total),
            'false_exclusion_rate_worthwhile': _rate(false_exclusions, positives),
            'rating_one': rating_one,
            'false_inclusion_rate_rating_one': _rate(false_inclusions, rating_one)}


def analyze_errors(results, recommendation, context):
    if results.get('schema_version') != context.config['output_schema']['results_version']:
        raise ClassicalError('results schema version mismatch')
    family_id = validate_recommendation(recommendation)
    family = _family(results, family_id)
    model_id, feature_id = family['model_id'], family['feature_id']
    per_split = []
    all_rows = []
    for outer_id in context.config['outer_order']:
        outer_result = next((row for row in family['outer_results']
                             if row['outer_id'] == outer_id), None)
        if outer_result is None:
            raise ClassicalError(f'{family_id}: missing outer result {outer_id}')
        outer = _partition(context, outer_id)
        ids = tuple(outer_result['predictions']['ids'])
        if ids != tuple(outer['validation_ids']):
            raise ClassicalError(f'{outer_id}: prediction id mismatch')
        utilities = {}
        for field in ('p_positive', 'expected_gain'):
            values = outer_result['predictions'].get(field)
            if values is not None:
                utilities[field] = dict(zip(ids, (float(value) for value in values)))
        labels = context.guard.labels_for(ids)
        policy = apply_policy(ids, utilities, model_id,
                              outer_result['chosen_policy_family'],
                              **outer_result['chosen_params'])
        selected = set(policy.selected_ids)
        records = {paper.id: paper for paper in context.papers}
        rows = []
        for identity in ids:
            rows.append({
                'id': identity, 'label': labels[identity], 'selected': identity in selected,
                'title': records[identity].title, 'venue': records[identity].venue,
                'year': records[identity].year,
                'p_positive': None if 'p_positive' not in utilities else
                utilities['p_positive'][identity],
                'expected_gain': None if 'expected_gain' not in utilities else
                utilities['expected_gain'][identity],
            })
        all_rows.extend({**row, 'outer_id': outer_id, 'role': outer['role']} for row in rows)
        false_exclusions = [row for row in rows if not row['selected'] and row['label'] > 1]
        false_inclusions = [row for row in rows if row['selected'] and row['label'] == 1]
        false_exclusions.sort(key=lambda row: (-(row['label'] - 1), row['id']))
        false_inclusions.sort(key=lambda row: (-(row.get('expected_gain') or 0.0),
                                               -(row.get('p_positive') or 0.0), row['id']))
        by_label = {}
        for label in range(2, 6):
            denominator = sum(row['label'] == label for row in rows)
            count = sum(row['label'] == label for row in false_exclusions)
            by_label[str(label)] = {'false_exclusions': count, 'label_count': denominator,
                                    'rate': _rate(count, denominator)}
        rating_one_count = sum(row['label'] == 1 for row in rows)
        false_inclusion_rate = _rate(len(false_inclusions), rating_one_count)
        per_split.append({
            'outer_id': outer_id, 'role': outer['role'],
            'n': len(rows), 'n_selected': len(selected),
            'false_exclusions': len(false_exclusions),
            'false_exclusion_rate': _rate(len(false_exclusions), sum(row['label'] > 1 for row in rows)),
            'false_exclusions_by_label': by_label,
            'false_inclusions_rating_one': len(false_inclusions),
            'false_inclusion_rate_rating_one': false_inclusion_rate,
            'false_exclusion_examples': false_exclusions[:5],
            'false_inclusion_examples': false_inclusions[:5],
        })
    def group(key):
        buckets = {}
        for row in all_rows:
            buckets.setdefault(row[key], []).append(row)
        return {str(name): _stratum(values) | {
            'unique_ids': len({row['id'] for row in values})}
                for name, values in sorted(buckets.items())}
    decades = {}
    for row in all_rows:
        decades.setdefault(f'{10 * (row["year"] // 10)}s', []).append(row)
    decade_summary = {name: _stratum(values) | {
        'unique_ids': len({row['id'] for row in values})}
        for name, values in sorted(decades.items())}
    appearances = Counter(row['id'] for row in all_rows)
    # Pairwise inclusion/rank disagreements for the same outer and feature.
    feature_rows = {}
    for outer_id in context.config['outer_order']:
        by_model = {}
        for candidate in results['families']:
            if candidate['feature_id'] != feature_id:
                continue
            row = next((item for item in candidate['outer_results']
                        if item['outer_id'] == outer_id), None)
            if row is not None:
                by_model[candidate['model_id']] = row
        if 'binary-logistic' in by_model and 'gain-ridge' in by_model:
            binary, ridge = by_model['binary-logistic'], by_model['gain-ridge']
            binary_ids = tuple(binary['predictions']['ids'])
            ridge_ids = tuple(ridge['predictions']['ids'])
            if binary_ids != ridge_ids:
                raise ClassicalError(f'{outer_id}: binary/ridge prediction ids differ')
            labels = context.guard.labels_for(binary_ids)
            binary_utils = {field: dict(zip(binary_ids, values))
                            for field, values in binary['predictions'].items()
                            if field in ('p_positive', 'expected_gain') and values is not None}
            ridge_utils = {field: dict(zip(ridge_ids, values))
                           for field, values in ridge['predictions'].items()
                           if field in ('p_positive', 'expected_gain') and values is not None}
            binary_policy = apply_policy(binary_ids, binary_utils, 'binary-logistic',
                                         binary['chosen_policy_family'], **binary['chosen_params'])
            ridge_policy = apply_policy(ridge_ids, ridge_utils, 'gain-ridge',
                                        ridge['chosen_policy_family'], **ridge['chosen_params'])
            binary_mask, ridge_mask = set(binary_policy.selected_ids), set(ridge_policy.selected_ids)
            binary_rank = {identity: rank for rank, identity in
                           enumerate(binary_policy.selected_ids, 1)}
            ridge_rank = {identity: rank for rank, identity in
                          enumerate(ridge_policy.selected_ids, 1)}
            common = binary_mask & ridge_mask
            pair_disagreements = 0
            ordered_common = sorted(common)
            for index, left in enumerate(ordered_common):
                for right in ordered_common[index + 1:]:
                    if (binary_rank[left] - binary_rank[right]) * \
                            (ridge_rank[left] - ridge_rank[right]) < 0:
                        pair_disagreements += 1
            disagreements = sorted(binary_mask ^ ridge_mask)
            examples = []
            for identity in disagreements[:10]:
                examples.append({
                    'id': identity, 'label': labels[identity],
                    'in_binary_only': identity in binary_mask - ridge_mask,
                    'in_ridge_only': identity in ridge_mask - binary_mask,
                    'p_positive': binary_utils.get('p_positive', {}).get(identity),
                    'expected_gain': ridge_utils.get('expected_gain', {}).get(identity),
                })
            feature_rows[outer_id] = {
                'n_binary_selected': len(binary_mask),
                'n_ridge_selected': len(ridge_mask),
                'inclusion_disagreement_count': len(disagreements),
                'inclusion_disagreement_examples': examples,
                'common_selected': len(common),
                'common_pair_rank_disagreements': pair_disagreements,
            }
    multiclass_rows = {}
    for outer_id in context.config['outer_order']:
        row = next((item for item in results['families']
                    if item['family_id'] == f'multiclass-logistic/{feature_id}'), None)
        if row is None:
            continue
        outer_result = next((item for item in row['outer_results']
                             if item['outer_id'] == outer_id), None)
        if outer_result is None:
            continue
        ids = tuple(outer_result['predictions']['ids'])
        utilities = {}
        values = outer_result['predictions']
        for field in ('p_positive', 'expected_gain'):
            if values.get(field) is not None:
                utilities[field] = dict(zip(ids, values[field]))
        if set(utilities) == {'p_positive', 'expected_gain'}:
            probability_rank = order_ids(ids, utilities, 'p_positive')
            gain_rank = order_ids(ids, utilities, 'expected_gain')
            p_rank = {identity: rank for rank, identity in enumerate(probability_rank, 1)}
            g_rank = {identity: rank for rank, identity in enumerate(gain_rank, 1)}
            pair_disagreements = 0
            for index, left in enumerate(sorted(ids)):
                for right in sorted(ids)[index + 1:]:
                    if (p_rank[left] - p_rank[right]) * (g_rank[left] - g_rank[right]) < 0:
                        pair_disagreements += 1
            multiclass_rows[outer_id] = {
                'common_pair_rank_disagreements': pair_disagreements,
                'probability_vs_gain_rank_disagreements': sum(
                    p_rank[identity] != g_rank[identity] for identity in ids),
            }
    return {
        'schema_version': context.config['output_schema']['errors_version'],
        'kind': 'development error analysis',
        'diagnostic_only': True,
        'deployable': False,
        'family_id': family_id,
        'model_id': model_id,
        'feature_id': feature_id,
        'policy_note': 'Uses the frozen recommended-family outer decisions; no refit.',
        'per_split': per_split,
        'aggregate': {
            'false_exclusions': sum(row['false_exclusions'] for row in per_split),
            'false_inclusions_rating_one': sum(row['false_inclusions_rating_one']
                                               for row in per_split),
            'appearances': len(all_rows),
            'unique_ids': len(appearances),
            'repeated_ids': dict(sorted((identity, count) for identity, count
                                        in appearances.items() if count > 1)),
            'repeated_appearance_count': sum(count - 1 for count in appearances.values()
                                             if count > 1),
        },
        'per_venue': group('venue'),
        'per_year': group('year'),
        'per_decade': decade_summary,
        'binary_ridge_disagreement': {
            'feature_id': feature_id,
            'split_alignment': 'same outer split, same feature, exact ID set',
            'per_split': feature_rows,
        },
        'multiclass_dual_utility': {
            'feature_id': feature_id,
            'per_split': multiclass_rows,
        },
        'notes': {
            'stratum_denominators': 'Rates use their explicit stratum denominator; a '
                                    'zero denominator yields null, not recall 1.',
            'repeated_appearances': 'Repeated outer appearances are not independent papers.',
            'selection_policy': 'Rating-1 false inclusions are positive-priority '
                                'inclusions of label 1, not all label-1 papers.',
        },
    }
