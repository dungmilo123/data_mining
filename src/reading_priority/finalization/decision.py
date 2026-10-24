"""D4 fixed development decision and append-only scientific seal."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import math

from ..data import ROOT, sha256
from ..splits import fingerprint
from .comparison import GEOMETRIES, replay_frozen_rows
from .config import FinalizationError, candidate as candidate_config
from .io import (dirty_state_fingerprint, read_json, scientific_payload,
                 source_identity, write_json, write_markdown)


DECISION_VOLATILE = ('generated_utc', 'sealed_utc')


def _score_summary(comparison, candidate_id, geometry):
    return comparison['candidates'][candidate_id]['frozen'][geometry]


def _paired_sd(comparison, left, right, geometry):
    if left == right:
        return 0.0
    names = [f'{left}-minus-{right}', f'{right}-minus-{left}']
    for name in names:
        item = comparison['paired'].get(name, {}).get(geometry)
        if item is not None:
            return abs(float(item['sample_sd']))
    raise FinalizationError(f'missing paired comparison {left}/{right}')


def _leader(comparison, rules):
    values = [(candidate_id,
               _score_summary(comparison, candidate_id, 'development-matched')['score']['mean'])
              for candidate_id in comparison['candidates']]
    best = max(value for _, value in values)
    close = [candidate_id for candidate_id, value in values
             if best - value <= rules['leader_tolerance']]
    return min(close, key=lambda identity: identity)


def _rates(comparison, candidate_id):
    diagnostic = comparison['candidates'][candidate_id]['diagnostics']['development-matched']
    return diagnostic['rating45_false_exclusion_rate']['mean']


def _complete(comparison, candidate_id):
    item = comparison['candidates'].get(candidate_id)
    if item is None:
        return False
    for geometry in GEOMETRIES:
        summary = item['frozen'].get(geometry, {})
        if any(summary.get(metric, {}).get('n') != 5 for metric in
               ('q', 'r', 'score', 'n_selected', 'selection_fraction',
                'n_worthwhile_recovered')):
            return False
    return True


def build_decision(config, comparison, references, pre_final, *, source_override=None):
    rules = config['decision_rules']
    if comparison.get('complete') is not True:
        raise FinalizationError('development comparison is incomplete')
    candidate_ids = [item['id'] for item in config['candidates']]
    missing = [identity for identity in candidate_ids
               if not _complete(comparison, identity)]
    if missing:
        raise FinalizationError(f'incomplete candidate evidence: {missing}')
    leader = _leader(comparison, rules)
    leader_score = _score_summary(comparison, leader, 'development-matched')['score']['mean']
    leader_general = _score_summary(comparison, leader,
                                    'development-general')['score']['mean']
    leader_rate = _rates(comparison, leader)
    available_rates = [rate for rate in (_rates(comparison, identity)
                                         for identity in candidate_ids)
                       if rate is not None]
    if not available_rates or leader_rate is None:
        raise FinalizationError('high-value diagnostic is completely unavailable')
    checks = {}
    for candidate_id in candidate_ids:
        matched = _score_summary(comparison, candidate_id, 'development-matched')
        general = _score_summary(comparison, candidate_id, 'development-general')
        score = matched['score']['mean']
        deficit = leader_score - score
        sd = _paired_sd(comparison, leader, candidate_id, 'development-matched')
        threshold = max(rules['matched_deficit_floor'],
                        rules['matched_deficit_sd_multiple'] * sd)
        rate = _rates(comparison, candidate_id)
        high_value_pass = None if rate is None else bool(
            rate <= leader_rate + rules['high_value_rate_tolerance'])
        general_pass = bool(
            general['score']['mean'] >= leader_general - rules['general_score_tolerance'])
        complete = True
        checks[candidate_id] = {
            'complete_evidence': complete,
            'matched_mean_score': score,
            'leader_deficit': deficit,
            'paired_score_sd_vs_leader': sd,
            'matched_deficit_threshold': threshold,
            'matched_deficit_pass': bool(deficit <= threshold),
            'high_value_rate': rate,
            'high_value_rate_leader': leader_rate,
            'high_value_rate_pass': high_value_pass,
            'high_value_rate_omitted': rate is None,
            'general_mean_score': general['score']['mean'],
            'general_floor': leader_general - rules['general_score_tolerance'],
            'general_pass': general_pass,
            'shortlisted': bool(deficit <= threshold and high_value_pass is not False
                                and general_pass),
            'complexity_tier': candidate_config(config, candidate_id)['complexity_tier'],
        }
    shortlist = [identity for identity in candidate_ids
                 if checks[identity]['shortlisted']]
    if not shortlist:
        raise FinalizationError('D4 shortlist is empty; decision cannot be sealed')
    primary = min(shortlist, key=lambda identity: (
        checks[identity]['complexity_tier'], identity))
    fallback_pool = [identity for identity in candidate_ids
                     if identity != primary and checks[identity]['complete_evidence']]
    if not fallback_pool:
        raise FinalizationError('decision requires a distinct complete fallback')
    fallback = min(fallback_pool, key=lambda identity: (
        checks[identity]['complexity_tier'], identity))
    if primary == fallback:
        raise FinalizationError('primary and fallback must be distinct')
    thresholds = {}
    for identity in (primary, fallback):
        matched = _score_summary(comparison, identity, 'development-matched')
        mean_score = matched['score']['mean']
        sd = matched['score']['sample_sd']
        mean_r = matched['r']['mean']
        rate = _rates(comparison, identity)
        thresholds[identity] = {
            'matched_mean_score': mean_score,
            'matched_score_sample_sd': sd,
            'score_degradation_floor': mean_score - max(
                config['audit_rules']['score_floor'],
                config['audit_rules']['score_sample_sd_multiple'] * sd),
            'matched_mean_r': mean_r,
            'recall_floor': mean_r - config['audit_rules']['recall_drop'],
            'matched_mean_high_value_rate': rate,
            'high_value_rate_ceiling': None if rate is None else (
                rate + config['audit_rules']['high_value_rate_increase']),
        }
    decision = {
        'configuration_checksum': references['configuration_checksum'],
        'reference_fingerprint': fingerprint(references),
        'primary': primary,
        'fallback': fallback,
        'primary_tuple': deepcopy(candidate_config(config, primary)),
        'fallback_tuple': deepcopy(candidate_config(config, fallback)),
        'leader': leader,
        'leader_matched_mean_score': leader_score,
        'shortlist': shortlist,
        'rubric': deepcopy(rules),
        'checks': checks,
        'rationale': {
            'selection_rule': 'highest frozen matched mean defines the leader; '
                              'shortlist within the fixed practical tolerances; '
                              'then prefer the lower complexity/shift tier',
            'primary_reason': f'{primary} is the simplest shortlisted complete candidate',
            'fallback_reason': f'{fallback} is the simplest distinct complete candidate '
                               'by the same tiers',
            'public_score_used': False,
            'final_score_role': 'confirmation only; never promotes the fallback',
        },
        'audit_rules': deepcopy(config['audit_rules']),
        'audit_thresholds': thresholds,
        'phase_populations': deepcopy(config['populations']),
        'pre_final_checks_sha256': sha256_of(pre_final),
        'preservation': deepcopy(references['preservation']),
        'source': deepcopy(source_override) if source_override is not None
        else source_identity(),
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
    }
    return decision


def sha256_of(document):
    import hashlib
    import json
    payload = json.dumps(document, sort_keys=True, separators=(',', ':'),
                         allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def decide(config, config_checksum, run):
    comparison_path = run / 'comparison.json'
    references_path = run / 'references.json'
    if not comparison_path.is_file() or not references_path.is_file():
        raise FinalizationError('decide requires prepared references and comparison')
    comparison = read_json(comparison_path)
    references = read_json(references_path)
    if (references.get('configuration_checksum') != config_checksum
            or references.get('configuration') != config):
        raise FinalizationError('reference/configuration identity drift')
    if (comparison.get('configuration_checksum') != config_checksum
            or comparison.get('configuration') != config):
        raise FinalizationError('comparison/configuration identity drift')
    pre_final = replay_frozen_rows(config, run)
    write_json(run / 'pre-final-checks.json', pre_final, config)
    if not pre_final['passed']:
        raise FinalizationError('pre-final fixed-model parity check failed')
    decision = build_decision(config, comparison, references, pre_final)
    decision_path = run / 'decision.json'
    seal_path = run / 'decision-seal.json'
    if decision_path.exists() or seal_path.exists():
        if not decision_path.is_file() or not seal_path.is_file():
            raise FinalizationError('incomplete decision/seal pair; refusing replacement')
        existing = verify_decision(config, run)
        if existing['decision']['primary'] != decision['primary'] or \
                existing['decision']['fallback'] != decision['fallback']:
            raise FinalizationError('decision already sealed with different content')
        return existing['decision'], existing['seal']
    document = {
        'schema_version': config['output_schema']['decision'],
        'kind': 'Change 07 pre-final primary/fallback decision',
        'configuration_checksum': config_checksum,
        'configuration': deepcopy(config),
        'decision': decision,
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
        'public_feedback_used': False,
    }
    write_json(decision_path, document, config)
    seal = {
        'schema_version': config['output_schema']['seal'],
        'kind': 'Change 07 append-only decision seal',
        'configuration_checksum': config_checksum,
        'decision_sha256': sha256(decision_path),
        'scientific_payload_fingerprint': fingerprint(
            scientific_payload(document, DECISION_VOLATILE)),
        'sealed_utc': datetime.now(timezone.utc).isoformat(),
    }
    write_json(seal_path, seal, config)
    write_markdown(run / 'decision.md', render_decision(document, seal), config)
    return document, seal


def verify_decision(config, run, *, allow_source_correction=False):
    decision_path = run / 'decision.json'
    seal_path = run / 'decision-seal.json'
    if not decision_path.is_file() or not seal_path.is_file():
        raise FinalizationError('sealed decision is missing')
    document = read_json(decision_path)
    seal = read_json(seal_path)
    if (document.get('configuration_checksum') != document.get('decision', {}).get(
            'configuration_checksum')
            or seal.get('configuration_checksum') != document.get('configuration_checksum')):
        raise FinalizationError('decision configuration identity drift')
    if seal.get('decision_sha256') != sha256(decision_path):
        raise FinalizationError('decision bytes changed after sealing')
    if seal.get('scientific_payload_fingerprint') != fingerprint(
            scientific_payload(document, DECISION_VOLATILE)):
        raise FinalizationError('decision scientific payload changed after sealing')
    comparison = read_json(run / 'comparison.json')
    references = read_json(run / 'references.json')
    pre_final = read_json(run / 'pre-final-checks.json')
    current_source = source_identity()
    decision_source = document['decision'].get('source')
    correction = None
    if decision_source != current_source:
        if not allow_source_correction:
            raise FinalizationError('production source drifted after decision sealing')
        from .correction import validate_correction
        correction = validate_correction(config, run, document, None)
        recomputed = build_decision(config, comparison, references, pre_final,
                                    source_override=decision_source)
    else:
        recomputed = build_decision(config, comparison, references, pre_final)
    if recomputed != document['decision']:
        raise FinalizationError('sealed decision differs from recomputed D4 result')
    if recomputed['primary'] == recomputed['fallback']:
        raise FinalizationError('primary and fallback must be distinct')
    for identity in (recomputed['primary'], recomputed['fallback']):
        if recomputed['audit_thresholds'][identity]['high_value_rate_ceiling'] is None:
            raise FinalizationError('sealed high-value audit threshold is unavailable')
    return {'decision': document['decision'], 'document': document, 'seal': seal,
            'source_correction': correction}


def render_decision(document, seal):
    decision = document['decision']
    lines = ['# Change 07 primary/fallback decision', '',
             f"**Primary:** `{decision['primary']}`  ",
             f"**Fallback:** `{decision['fallback']}`  ",
             f"**Leader:** `{decision['leader']}` (frozen matched mean "
             f"{decision['leader_matched_mean_score']:.6f})", '',
             'This is an engineering review heuristic, not a significance test or an '
             'independent-sample claim. Public leaderboard scores had no role.', '',
             '## Rubric checks', '',
             '| Candidate | Matched mean | Deficit threshold | High-value pass | General pass | Shortlisted | Tier |',
             '|---|---:|---:|---|---|---|---:|']
    for identity, check in decision['checks'].items():
        high = ('omitted' if check['high_value_rate_omitted']
                else ('yes' if check['high_value_rate_pass'] else 'no'))
        lines.append(
            f"| {identity} | {check['matched_mean_score']:.6f} | "
            f"{check['matched_deficit_threshold']:.6f} | {high} | "
            f"{'yes' if check['general_pass'] else 'no'} | "
            f"{'yes' if check['shortlisted'] else 'no'} | {check['complexity_tier']} |")
    lines += ['', '## Predeclared D6 thresholds', '',
              '| Candidate | Score floor | Recall floor | High-value rate ceiling |',
              '|---|---:|---:|---:|']
    for identity, threshold in decision['audit_thresholds'].items():
        lines.append(
            f"| {identity} | {threshold['score_degradation_floor']:.6f} | "
            f"{threshold['recall_floor']:.6f} | "
            f"{threshold['high_value_rate_ceiling']:.6f} |")
    lines += ['', '## Exact deployable tuples', '']
    import json as _json
    for name in ('primary_tuple', 'fallback_tuple'):
        lines.append(f"```json\n{_json.dumps(decision[name], indent=2, sort_keys=True)}\n```")
    lines += ['', f"Decision seal: `{seal['scientific_payload_fingerprint']}`", '']
    return '\n'.join(lines)
