"""Frozen engineering gates and sole retain-or-qualify recommendation."""
from __future__ import annotations

from pathlib import Path
import statistics

from ..data import sha256
from ..splits import fingerprint
from ..validation_reliability.config import HISTORICAL, OUTERS, ReliabilityError, defaults, read_json
from ..validation_reliability.io import emit
from ..validation_reliability.references import REFERENCE_HASHES, check_hash
from ..validation_reliability.statistics import family_of, summary, validate_rows


def decide(qualification):
    eligible = [v for v in ('B1', 'B2', 'B3') if qualification[v]['qualified']]
    incomplete = any(not q.get('complete', False) for q in qualification.values())
    if incomplete:
        chosen = 'A'
        eligible = []
    elif 'B3' in eligible:
        chosen = 'B3'
    elif eligible == ['B1'] or eligible == ['B2']:
        chosen = eligible[0]
    elif len(eligible) == 2:
        left, right = [qualification[v]['test_aware_mean'] for v in ('B1', 'B2')]
        chosen = 'B1' if abs(left - right) <= .001 or left > right else 'B2'
    else:
        chosen = 'A'
    return {'outcome': 'retain-incumbent' if chosen == 'A' else 'qualified-challenger',
            'variant': chosen, 'eligible': eligible,
            'reason': ('inconclusive: incomplete aligned evidence' if incomplete else 'no candidate passed every frozen gate')
                      if chosen == 'A' else 'all frozen engineering gates passed with fixed precedence',
            'private_performance': 'unknown', 'state': 'awaiting-human-review',
            'submission_created': False, 'kaggle_access': False}


def qualification_document(comparison, *, clean_replay_verified):
    rows = comparison.get('partitions', [])
    try:
        validate_rows(rows, OUTERS + HISTORICAL, ('A', 'B1', 'B2', 'B3'))
    except (ReliabilityError, KeyError, TypeError) as exc:
        variants = {v: {'qualified': False, 'complete': False, 'test_aware_mean': None,
                         'failed': ['completeness'], 'reason': str(exc), 'gates': {}}
                    for v in ('B1', 'B2', 'B3')}
        return {'variants': variants, 'recommendation': decide(variants), 'engineering_not_significance': True}
    rules = defaults()['qualification']
    variants = {}
    for variant in ('B1', 'B2', 'B3'):
        gates = {}
        def gate(name, value, threshold, relation):
            if value is None:
                passed = False
            elif relation == '>=':
                passed = value >= threshold
            elif relation == '<=':
                passed = value <= threshold
            else:
                passed = value > threshold
            gates[name] = {'passed': bool(passed), 'value': value, 'threshold': threshold,
                           'relation': relation, 'reason': None if value is not None else 'undefined denominator/evidence'}
        deltas = {}
        for family in ('test-aware', 'matched', 'general'):
            population = [r for r in rows if family_of(r['id']) == family]
            deltas[family] = [r['variants'][variant]['metrics']['score'] - r['variants']['A']['metrics']['score']
                              for r in population]
        test = summary(deltas['test-aware'])
        gate('test_aware_mean', test['mean'], rules['test_aware_mean_min'], '>=')
        gate('test_aware_positive', test['positive'], rules['positive_min'], '>=')
        gate('test_aware_median', test['median'], rules['median_gt'], '>')
        gate('mean_at_least_sample_sd', test['mean'] - test['sample_sd'], 0.0, '>=')
        gate('matched_mean', statistics.mean(deltas['matched']), rules['matched_mean_min'], '>=')
        gate('general_mean', statistics.mean(deltas['general']), rules['general_mean_min'], '>=')
        gate('worst_any_geometry', min(d for values in deltas.values() for d in values), rules['worst_min'], '>=')
        for family in ('test-aware', 'matched', 'general'):
            population = [r for r in rows if family_of(r['id']) == family]
            for venue in rules['recall_venues']:
                values = []
                for row in population:
                    a = row['variants']['A']['strata']['venue'][venue]['worthwhile_recall']['value']
                    b = row['variants'][variant]['strata']['venue'][venue]['worthwhile_recall']['value']
                    values.append(None if a is None or b is None else b - a)
                gate(f'{family}:{venue}:worthwhile_recall',
                     statistics.mean(values) if all(v is not None for v in values) else None,
                     rules['venue_recall_min'], '>=')
            venues = ['cav', 'lics', 'kr', 'lpnmr'] + (['iclp'] if family == 'general' else [])
            for venue in [None, *venues]:
                values = []
                for row in population:
                    def error(v):
                        result = row['variants'][v]
                        return result['errors'] if venue is None else result['strata']['venue'][venue]
                    a, b = [error(v)['high_value_false_exclusion']['value'] for v in ('A', variant)]
                    values.append(None if a is None or b is None else b - a)
                gate(f'{family}:{venue or "overall"}:high_value_false_exclusion',
                     statistics.mean(values) if all(v is not None for v in values) else None,
                     rules['high_value_exclusion_max'], '<=')
        isolated = all(set(r['variants']['A']['selected_ids']) == set(r['variants']['B1']['selected_ids'])
                       and set(r['variants']['B2']['selected_ids']) == set(r['variants']['B3']['selected_ids']) for r in rows)
        gate('decomposition_complete', int(isolated), 1, '>=')
        gate('reproducibility', int(clean_replay_verified), 1, '>=')
        failed = [name for name, entry in gates.items() if not entry['passed']]
        variants[variant] = {'qualified': not failed, 'complete': True, 'gates': gates, 'failed': failed,
                             'test_aware_mean': test['mean'], 'test_aware_summary': test}
    return {'variants': variants, 'recommendation': decide(variants), 'engineering_not_significance': True,
            'overlap_caveat': '4/5 consistency is not five independent confirmations; bootstrap/oracles never qualify'}


def qualify(config, protocol, run, partitions):
    from ..data import ROOT
    for path, digest in REFERENCE_HASHES.items():
        check_hash(ROOT / path, digest)
    clean = read_json(run / 'clean-reproduction.json')
    if (not clean.get('passed') or clean.get('protocol_identity') != protocol['identity']
            or clean.get('comparison_sha256') != sha256(run / 'comparison.json')):
        raise ReliabilityError('completed same-protocol clean replay is required for qualification')
    comparison = read_json(run / 'comparison.json')
    document = qualification_document(comparison, clean_replay_verified=True)
    if fingerprint(document) != clean['qualification_identity']:
        raise ReliabilityError('clean/main gates and recommendation differ')
    qualification = {'protocol_identity': protocol['identity'], 'comparison_sha256': sha256(run / 'comparison.json'),
                     'clean_reproduction_sha256': sha256(run / 'clean-reproduction.json'), **document}
    emit(run / 'qualification.json', qualification, run)
    recommendation = {'protocol_identity': protocol['identity'],
                      'qualification_sha256': sha256(run / 'qualification.json'), **document['recommendation']}
    emit(run / 'recommendation.json', recommendation, run)
    return recommendation
