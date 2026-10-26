"""Predeclared criterion-level outcomes; never choose by maximum outer mean."""
from __future__ import annotations

import json
import operator
from pathlib import Path

from ..data import sha256
from .comparison import compare
from .config import RepresentationError, protocol_defaults, read_json
from .development import checked_execution
from .guards import cache_only
from .protocol import seal, verify_seal
from .selection import publish_equal


def qualify_stream(name, summary, *, engineering, integrity=True, infeasible_evidence=None):
    if not integrity:
        raise RepresentationError('integrity failure stops qualification')
    if name == 'A':
        return {'candidate': name, 'outcome': 'Qualified', 'reference_only': True,
                'criteria': {'exact_accepted_lineage': {'passed': True}},
                'eligible_for_challenger': False}
    if summary is None and infeasible_evidence:
        return {'candidate': name, 'outcome': 'Infeasible', 'reference_only': False,
                'criteria': {'feasibility': {'passed': False, 'evidence': infeasible_evidence}},
                'eligible_for_challenger': False}
    rules = protocol_defaults()['qualification']
    criteria = {}
    def criterion(key, observed, relation, threshold, *, complete=True):
        passed = None if observed is None or not complete else {
            '>=': operator.ge, '>': operator.gt, '<=': operator.le}[relation](observed, threshold)
        criteria[key] = {'observed': observed, 'relation': relation, 'threshold': threshold,
                         'passed': passed, 'reason': None if passed is not None else 'required evidence/denominator incomplete'}
    for geometry in ('matched', 'general'):
        item = (summary or {}).get(geometry, {})
        score = item.get('paired_deltas', {}).get('score', {})
        complete = score.get('n') == 5 and len(item.get('fold_order', [])) == 5
        criterion(f'{geometry}.mean_score_delta', score.get('mean'), '>=', rules[f'{geometry}_mean_min'], complete=complete)
        criterion(f'{geometry}.median_score_delta', score.get('median'), '>' if geometry == 'matched' else '>=',
                  rules['matched_median_gt'] if geometry == 'matched' else rules['general_median_min'], complete=complete)
        criterion(f'{geometry}.positive_folds', score.get('positive_folds'), '>=', rules[f'{geometry}_positive_min'], complete=complete)
        criterion(f'{geometry}.worst_score_delta', score.get('min'), '>=', rules[f'{geometry}_worst_min'], complete=complete)
        for venue in ('cav', 'lics'):
            rate = item.get('rate_deltas', {}).get(venue, {}).get('recall', {})
            criterion(f'{geometry}.{venue}.worthwhile_recall_delta', rate.get('mean'), '>=',
                      rules['venue_recall_delta_min'], complete=rate.get('n') == 5)
        for venue in ('overall', 'cav', 'lics'):
            rate = item.get('rate_deltas', {}).get(venue, {}).get('high_value_exclusion_rate', {})
            criterion(f'{geometry}.{venue}.high_value_exclusion_delta', rate.get('mean'), '<=',
                      rules['high_value_exclusion_delta_max'], complete=rate.get('n') == 5)
    criteria['decision_relevant_reproduction'] = {
        'passed': True if engineering else None,
        'reason': None if engineering else 'clean extraction/fitting/resume evidence is incomplete'}
    failed = [k for k, value in criteria.items() if value['passed'] is False]
    unresolved = [k for k, value in criteria.items() if value['passed'] is None]
    outcome = 'Rejected' if failed else 'Inconclusive' if unresolved else 'Qualified'
    return {'candidate': name, 'outcome': outcome, 'reference_only': False, 'criteria': criteria,
            'failed_criteria': failed, 'unresolved_criteria': unresolved,
            'eligible_for_challenger': outcome == 'Qualified' and name != 'nested-selector'}


def recommend(outcomes, preference):
    if set(outcomes) != {'A', 'B', 'C', 'D', 'nested-selector'}:
        raise RepresentationError('exactly one outcome for each A–D and the nested selector is required')
    if len(preference) != len(set(preference)) or set(preference) - set('ABCD'):
        raise RepresentationError('invalid sealed deployment preference')
    selector_passed = outcomes['nested-selector']['outcome'] == 'Qualified'
    preferred = next((c for c in preference if c != 'A' and outcomes[c]['outcome'] == 'Qualified'), None)
    chosen = preferred if selector_passed else None
    return {'action': 'recommend-challenger' if chosen else 'retain-A',
            'recommended_representation': chosen, 'retained_incumbent': 'semantic-krr-bge',
            'sealed_inner_preference': preference, 'nested_selector_passed': selector_passed,
            'selection_rule': 'first individually qualified challenger in sealed inner preference, subject to selector safeguard',
            'private_performance': 'unknown', 'publication_authority': 'separate explicit representation authorization required'}


def verify_engineering(run):
    run = Path(run)
    if not (run / 'clean-reproduction.json').exists() or not (run / 'resume-proof.json').exists():
        return False
    reproduction = read_json(run / 'clean-reproduction.json')
    resume = read_json(run / 'resume-proof.json')
    verify_seal(reproduction)
    verify_seal(resume)
    required = {'native_and_feature_content', 'native_probabilities_and_fit_counts', 'choices',
                'comparison', 'classification', 'representation-diagnostics', 'selection-disagreements',
                'comparison_markdown', 'interruption_and_guarded_replay', 'clean_storage_within_budget'}
    for receipt in reproduction.get('commands', []):
        path = run / receipt['log_path']
        if (not path.resolve().is_relative_to(run.resolve()) or receipt['exit_code'] != 0
                or not path.is_file() or sha256(path) != receipt['log_sha256']):
            raise RepresentationError('reproduction executed-command evidence drift')
    return (reproduction.get('passed') is True and len(reproduction.get('commands', [])) == 3
            and set(reproduction.get('checks', {})) == required
            and all(value is True for value in reproduction['checks'].values())
            and resume.get('passed') is True and resume.get('preserved_one_native_shard') is True
            and resume.get('preserved_ten_new_inclusion_units') is True
            and len(resume.get('committed_new_inclusion_units', [])) == 10
            and resume.get('total_fresh_inclusion_fits') == 120
            and resume.get('guarded_unchanged_replay') is True)


def qualify(run):
    run = Path(run)
    with cache_only():
        protocol = checked_execution(run)
        comparison = compare(run)
        choices = read_json(run / 'choices.json')
        verify_seal(choices)
        engineering = verify_engineering(run)
        resources = protocol['scientific_protocol']['resources']
        outcomes = {c: qualify_stream(c, comparison['summaries'].get(c), engineering=engineering,
                                      infeasible_evidence=resources[c]['evidence'] if resources[c]['status'] == 'infeasible' else None)
                    for c in 'ABCD'}
        outcomes['nested-selector'] = qualify_stream('nested-selector', comparison['summaries']['nested-selector'],
                                                      engineering=engineering)
        document = seal({'schema_version': 1, 'scientific_protocol_identity': protocol['scientific_protocol']['identity'],
                         'comparison_identity': comparison['identity'], 'choices_identity': choices['identity'],
                         'rules': protocol['configuration']['qualification'], 'outcomes': outcomes,
                         'clean_reproduction_sha256': sha256(run / 'clean-reproduction.json') if engineering else None})
        recommendation = seal({'schema_version': 1, 'qualification_identity': document['identity'],
                                'scientific_protocol_identity': protocol['scientific_protocol']['identity'],
                                'choices_identity': choices['identity'],
                                **recommend(outcomes, choices['deployment_preference'])})
        publish_equal(run / 'qualification.json', document, run)
        publish_equal(run / 'recommendation.json', recommendation, run)
    return document, recommendation


def main(args):
    if not args.run:
        raise ValueError('qualify requires --run')
    qualification, recommendation = qualify(args.run)
    print(json.dumps({'outcomes': {c: {'outcome': v['outcome'], 'failed_criteria': v.get('failed_criteria', [])}
                                   for c, v in qualification['outcomes'].items()},
                      'recommendation': recommendation}, indent=2))
    return 0
