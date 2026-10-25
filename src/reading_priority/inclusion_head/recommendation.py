"""Sealed qualification and complexity rules; no post-hoc operating point."""
from __future__ import annotations

from pathlib import Path
import statistics

from ..splits import fingerprint
from .config import FAMILIES, InclusionError, RULES
from .io import read_json, write_json
from .predictions import verified_index
from .replay import require_replay
from .tuning import verified_choices


def qualify_layer(stream):
    paired = stream['paired']
    matched = paired['development-matched']
    general = paired['development-general']
    score = matched['score']
    safeguards = {
        'complete_matched': score['n'] == 5,
        'complete_general': general['score']['n'] == 5,
        'worst_loss': score['min'] is not None and score['min'] >= -0.005,
        'general': general['score']['mean'] is not None
                   and general['score']['mean'] >= -0.003,
    }
    unresolved = []
    for venue in ('cav', 'lics'):
        values = matched['venues'][venue]['recall']
        key = f'{venue}:recall'
        if values['n'] == 0:
            unresolved.append(key)
            safeguards[key] = False
        else:
            safeguards[key] = values['mean'] >= -0.03
    high = matched['high_value_exclusion_rate']
    if high['n'] == 0:
        unresolved.append('rating4-5:false_exclusion')
        safeguards['rating4-5:false_exclusion'] = False
    else:
        safeguards['rating4-5:false_exclusion'] = high['mean'] <= 0.02
    base = all(safeguards.values())
    promotion = {
        'mean_material': score['mean'] is not None and score['mean'] >= 0.003,
        'positive_median': score['median'] is not None and score['median'] > 1e-12,
        'consistent': score['positive'] >= 4,
    }
    exploratory = {
        'nonnegative_mean': score['mean'] is not None and score['mean'] >= 0.0,
        'consistent': score['positive'] >= 3,
    }
    return {'promotion': base and all(promotion.values()),
            'exploratory': base and all(exploratory.values()),
            'safeguards': safeguards, 'promotion_checks': promotion,
            'exploratory_checks': exploratory, 'unresolved': unresolved}


def qualify(nested, deployment):
    left, right = qualify_layer(nested), qualify_layer(deployment)
    jaccard = deployment['paired']['development-matched']['jaccard']['mean']
    meaningful = jaccard is not None and jaccard <= 0.98
    classification = (
        'promotion' if left['promotion'] and right['promotion'] else
        'exploratory' if left['exploratory'] and right['exploratory'] and meaningful
        else 'rejected')
    return {'classification': classification, 'nested': left, 'deployment': right,
            'meaningful_jaccard': meaningful, 'deployment_jaccard_mean': jaccard}


def _matched_scores(streams, family):
    return [row['metrics']['score'] for row in streams[f'nested:{family}']['rows']
            if row['role'] == 'development-matched']


def _paired_median(streams, candidate_family, reference_family):
    left = _matched_scores(streams, candidate_family)
    right = _matched_scores(streams, reference_family)
    if len(left) != len(right) or not left:
        raise InclusionError('paired complexity comparison requires aligned folds')
    return statistics.median([a - b for a, b in zip(left, right)])


def prefer(candidates, streams):
    """Sequential simplicity preference with the sealed 0.003 supersession rule."""
    if not candidates:
        return None
    order = {family: index for index, family in enumerate(FAMILIES)}
    ordered = sorted(candidates, key=lambda candidate: (
        order[candidate['family']], candidate['config_id']))
    winner = ordered[0]
    for candidate in ordered[1:]:
        if candidate['family'] == winner['family']:
            left = streams[f"nested:{candidate['family']}"]['summary'][
                'development-matched']['score']['mean']
            right = streams[f"nested:{winner['family']}"]['summary'][
                'development-matched']['score']['mean']
            if left > right + 1e-12:
                winner = candidate
            continue
        if order[candidate['family']] <= order[winner['family']]:
            continue
        candidate_mean = streams[f"nested:{candidate['family']}"]['summary'][
            'development-matched']['score']['mean']
        winner_mean = streams[f"nested:{winner['family']}"]['summary'][
            'development-matched']['score']['mean']
        advantage = candidate_mean - winner_mean
        median = _paired_median(streams, candidate['family'], winner['family'])
        if advantage >= 0.003 and median > 0.0:
            winner = candidate
    return winner


def build(comparison, choices, authorization):
    streams = comparison['streams']
    evidence, candidates = {}, []
    for family in FAMILIES:
        if family == 'A':
            evidence[family] = {'classification': 'reference',
                                'note': 'accepted incumbent inclusion head'}
            continue
        evidence[family] = qualify(streams[f'nested:{family}'],
                                   streams[f'deployment:{family}'])
        if evidence[family]['classification'] != 'rejected':
            candidates.append({
                'family': family,
                'config_id': choices['deployment'][family]['config_id'],
                'classification': evidence[family]['classification'],
                'qualification': evidence[family],
            })
    promoted = [candidate for candidate in candidates
                if candidate['classification'] == 'promotion']
    winner = prefer(promoted, streams)
    recommended_family = winner['family'] if winner else 'A'
    recommended_config = winner['config_id'] if winner else 'A'
    authorized = authorization['changed_inclusion_head'] is True
    deployment_status = ('refused-no-authorization' if winner and not authorized else
                         'authorized' if winner else 'retained-incumbent')
    return {
        'qualifications': evidence, 'candidates': candidates,
        'promotion_recommendation': bool(winner),
        'recommended_family': recommended_family,
        'recommended_config': recommended_config,
        'authorization': dict(authorization),
        'deployment_status': deployment_status,
        'rules': RULES, 'private_performance': 'unknown',
        'note': 'engineering decision on reused development evidence; '
                'human review is required before any upload',
    }


def recommend(config, checksum, run):
    run = Path(run)
    protocol, _ = require_replay(config, checksum, run)
    index = verified_index(run, protocol)
    choices = verified_choices(run, protocol, index)
    comparison = read_json(run / 'comparison.json')
    content = {key: value for key, value in comparison.items() if key != 'identity'}
    if (comparison.get('identity') != fingerprint(content)
            or comparison['inner_choices_identity'] != choices['identity']
            or comparison['inclusion_index_identity'] != index['scientific_identity']):
        raise InclusionError('comparison seal/inner choice identity drift')
    document = {'protocol_identity': protocol['identity'],
                'choices_identity': choices['identity'],
                'comparison_identity': comparison['identity'],
                **build(comparison, choices, config['authorization'])}
    document['identity'] = fingerprint(document)
    path = run / 'recommendation.json'
    if path.exists():
        if read_json(path) != document:
            raise InclusionError('sealed recommendation changed')
    else:
        write_json(path, document, run)
    return document
