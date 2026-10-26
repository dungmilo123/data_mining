"""Membership changes, fixed cutoff windows and deterministic development errors."""
from __future__ import annotations

from collections import Counter

from ..inclusion_head.diagnostics import selection as accepted_selection
from ..splits import normalize_title
from .config import RepresentationError


def metric_divergence(candidate_classification, baseline_classification, candidate_score, baseline_score):
    improvements = {}
    for field in ('roc_auc', 'pr_auc'):
        left, right = candidate_classification[field], baseline_classification[field]
        improvements[field] = None if left is None or right is None else left > right + 1e-12
    improvements['f1'] = (candidate_classification['precision_recall_f1']['f1']
                           > baseline_classification['precision_recall_f1']['f1'] + 1e-12)
    return {'improved_diagnostics': improvements,
            'score_delta': candidate_score - baseline_score,
            'classification_improves_but_score_decreases':
                any(v is True for v in improvements.values()) and candidate_score < baseline_score - 1e-12}


def cutoff_window(selection):
    scores = selection['selection_scores']
    order = sorted(scores, key=lambda i: (-scores[i], i))
    n = selection['n_selected']
    return {'included': order[max(0, n - 10):n], 'excluded': order[n:n + 10],
            'boundary_score': scores[order[n - 1]] if n else None,
            'definition': 'ten included and ten excluded nearest the fixed selection boundary'}


def disagreement(row, original, truth, papers, probabilities, gain, classification, baseline_classification):
    if row['ids'] != original['ids'] or row['gain_values_sha256'] != original['gain_values_sha256']:
        raise RepresentationError('disagreement analysis requires aligned frozen gain bytes')
    selected, baseline = row['selection']['selected_ids'], original['selection']['selected_ids']
    common = set(selected) & set(baseline)
    if [i for i in selected if i in common] != [i for i in baseline if i in common]:
        raise RepresentationError('common-selected raw-gain order changed')
    document = accepted_selection(row['ids'], selected, baseline, truth, papers)
    additions, removals = set(selected) - set(baseline), set(baseline) - set(selected)
    categories = {
        'additions': sorted(additions), 'removals': sorted(removals),
        'recovered_worthwhile': sorted(i for i in additions if truth[i] > 1),
        'lost_worthwhile': sorted(i for i in removals if truth[i] > 1),
        'recovered_high_value': sorted(i for i in additions if truth[i] in (4, 5)),
        'lost_high_value': sorted(i for i in removals if truth[i] in (4, 5)),
        'rating1_added': sorted(i for i in additions if truth[i] == 1),
        'high_value_excluded': document['error_ids']['rating45_excluded'],
    }
    window, baseline_window = cutoff_window(row['selection']), cutoff_window(original['selection'])
    window_ids = set(window['included'] + window['excluded'])
    baseline_ids = set(baseline_window['included'] + baseline_window['excluded'])
    probability = dict(zip(row['ids'], probabilities))
    gain = dict(zip(row['ids'], gain))
    rank = {identity: n + 1 for n, identity in enumerate(selected)}
    def details(identity):
        return {'id': identity, 'title': papers[identity].title, 'venue': papers[identity].venue,
                'label': truth[identity], 'title_group': normalize_title(papers[identity].title),
                'probability': probability[identity], 'raw_gain': gain[identity],
                'selection_score': row['selection']['selection_scores'][identity],
                'selected': identity in set(selected), 'incumbent_selected': identity in set(baseline),
                'recommended_rank': rank.get(identity)}
    document.update({'candidate': row['candidate'], 'outer_id': row['outer_id'], 'role': row['role'],
                     'categories': categories, 'common_selected_order_invariant': True,
                     'cutoff_window': window, 'incumbent_cutoff_window': baseline_window,
                     'cutoff_window_overlap': sorted(window_ids & baseline_ids),
                     'cutoff_examples': [details(i) for i in window['included'] + window['excluded']],
                     'examples': {name: [details(i) for i in identities[:10]]
                                  for name, identities in categories.items()},
                     'classification_score_translation': metric_divergence(
                         classification, baseline_classification, row['metrics']['score'], original['metrics']['score'])})
    return document


def appearance_summary(rows):
    result = {}
    for geometry in ('matched', 'general'):
        selected = [row for row in rows if row['role'] == f'development-{geometry}']
        categories = sorted({name for row in selected for name in row['categories']})
        result[geometry] = {}
        for name in categories:
            counts = Counter(i for row in selected for i in row['categories'][name])
            result[geometry][name] = {'appearances': sum(counts.values()), 'unique_papers': len(counts),
                                      'appearance_counts': dict(sorted(counts.items()))}
    return result
