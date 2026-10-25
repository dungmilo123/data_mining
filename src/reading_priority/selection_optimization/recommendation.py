"""D6 practical gates on nested and fixed evidence; no new operating points."""
from __future__ import annotations

from pathlib import Path
import statistics

from ..splits import fingerprint
from .config import REFERENCE_ID, RULES, SelectionError
from .io import read_json, write_json
from .replay import require_replay
from .tuning import prediction_index, verified_choices


def qualify_layer(stream):
    paired = stream['paired']
    matched = paired['development-matched']
    general = paired['development-general']
    score = matched['score']
    safeguards = {
        'complete_matched': score['n'] == 5,
        'complete_general': general['score']['n'] == 5,
        'worst_loss': score['min'] is not None and score['min'] >= -0.005,
        'general': general['score']['mean'] is not None and general['score']['mean'] >= -0.003,
    }
    unresolved = []
    for venue in ('cav', 'lics'):
        for field, threshold, direction in [('recall', -0.03, 'min'),
                                             ('high_value_exclusion_rate', 0.02, 'max')]:
            values = matched['venues'][venue][field]
            key = f'{venue}:{field}'
            if values['n'] == 0:
                unresolved.append(key)
                safeguards[key] = False
            else:
                safeguards[key] = values['mean'] >= threshold if direction == 'min' else values['mean'] <= threshold
    base = all(safeguards.values())
    promotion = {'mean_material': score['mean'] is not None and score['mean'] >= .003,
                 'positive_median': score['median'] is not None and score['median'] > 1e-12,
                 'consistent': score['positive'] >= 4}
    exploratory = {'nonnegative_mean': score['mean'] is not None and score['mean'] >= 0,
                   'consistent': score['positive'] >= 3}
    return {'promotion': base and all(promotion.values()),
            'exploratory': base and all(exploratory.values()),
            'safeguards': safeguards, 'promotion_checks': promotion,
            'exploratory_checks': exploratory, 'unresolved': unresolved}


def qualify(nested, deployment):
    left, right = qualify_layer(nested), qualify_layer(deployment)
    meaningful = deployment['paired']['development-matched']['jaccard']['mean'] <= .98
    classification = ('promotion' if left['promotion'] and right['promotion'] else
                      'exploratory' if left['exploratory'] and right['exploratory'] and meaningful else 'rejected')
    return {'classification': classification, 'nested': left, 'deployment': right,
            'meaningful_jaccard': meaningful}


def prefer(candidates, streams):
    if not candidates:
        return None
    def score(c):
        return streams[f'nested:{c["family"]}']['summary']['development-matched']['score']['mean']
    best = max(score(c) for c in candidates)
    tied = [c for c in candidates if best - score(c) <= .001]
    winner = min(tied, key=lambda c: (('F', 'S', 'A').index(c['family']), c['policy_id']))
    if winner['family'] == 'A':
        fixed = [c for c in candidates if c['family'] != 'A']
        simpler = prefer(fixed, streams)
        if simpler is not None:
            arows = streams['nested:A']['rows']
            frows = streams[f'nested:{simpler["family"]}']['rows']
            delta = [a['metrics']['score'] - b['metrics']['score'] for a, b in zip(arows, frows)
                     if a['role'] == 'development-matched']
            if score(winner) - score(simpler) < .003 or statistics.median(delta) <= 0:
                winner = simpler
    return winner


def build(comparison, choices):
    streams = comparison['streams']
    evidence, eligible = {}, []
    for family in ('F', 'S', 'A'):
        evidence[family] = qualify(streams[f'nested:{family}'], streams[f'deployment:{family}'])
        if evidence[family]['classification'] != 'rejected':
            eligible.append({'family': family, 'policy_id': choices['deployment'][family]['policy_id'],
                             'classification': evidence[family]['classification']})
    candidates = [c for c in eligible if c['family'] == 'F' and c['policy_id'] != REFERENCE_ID]
    alternatives = [c for c in eligible if c['family'] in ('S', 'A')
                    and c['policy_id'] != REFERENCE_ID
                    and c['policy_id'] not in {p['policy_id'] for p in candidates}]
    promoted = [c for c in alternatives if c['classification'] == 'promotion']
    alternative = prefer(promoted or alternatives, streams)
    if alternative:
        candidates.append(alternative)
    primary = prefer([c for c in candidates if c['classification'] == 'promotion'], streams)
    return {'qualifications': evidence, 'candidates': candidates,
            'recommended_policy': primary['policy_id'] if primary else REFERENCE_ID,
            'rules': RULES, 'private_performance': 'unknown',
            'note': 'engineering decision on reused development evidence; human upload review required'}


def recommend(config, checksum, run):
    run = Path(run)
    protocol, _ = require_replay(config, checksum, run)
    choices = verified_choices(run, protocol, prediction_index(run, protocol))
    comparison = read_json(run / 'comparison.json')
    content = {k: v for k, v in comparison.items() if k != 'identity'}
    if comparison.get('identity') != fingerprint(content) or comparison['inner_choices_identity'] != choices['identity']:
        raise SelectionError('comparison seal/inner choice identity drift')
    document = {'protocol_identity': protocol['identity'], 'choices_identity': choices['identity'],
                'comparison_identity': comparison['identity'], **build(comparison, choices)}
    document['identity'] = fingerprint(document)
    path = run / 'recommendation.json'
    if path.exists():
        if read_json(path) != document:
            raise SelectionError('sealed recommendation changed')
    else:
        write_json(path, document, run)
    return document
