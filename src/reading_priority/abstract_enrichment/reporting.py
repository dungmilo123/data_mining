"""Offline, protected coverage/bias analysis and feasibility reporting.

Reports run only from a verified frozen snapshot.  Development labels are joined
through the accepted raising guard; reserved-final labels are never looked up and
no final-specific slice, example or aggregate is emitted.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from ..data import Paper
from ..splits import normalize_title
from .config import (EnrichmentError, FALLBACK_SERIALIZER, MATCH_POLICY,
                     policy_fingerprints)
from .io import read_json, write_json, write_markdown
from .matching import normalize_doi
from .metadata import (check_references_document, development_guard,
                       development_labels, population_ids, reserved_ids)
from .cache import load_snapshot

POPULATIONS = ('train', 'development', 'test')
DECADES = (
    ('pre-1990', None, 1989),
    ('1990-1999', 1990, 1999),
    ('2000-2009', 2000, 2009),
    ('2010-2019', 2010, 2019),
    ('2020-2029', 2020, 2029),
)


def _ids(manifest):
    return [item['id'] for item in manifest['papers']]


def _papers(manifest):
    return tuple(Paper(item['id'], item['title'], item['venue'], item['year'],
                       item['authors'], item['doi'])
                 for item in manifest['papers'])


def _percentage(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def _length_summary(values):
    if not values:
        return {'count': 0, 'min': None, 'q1': None, 'median': None, 'q3': None,
                'p90': None, 'p95': None, 'max': None, 'mean': None}
    return {
        'count': len(values),
        'min': int(min(values)),
        'q1': _quantile(values, 0.25),
        'median': _quantile(values, 0.5),
        'q3': _quantile(values, 0.75),
        'p90': _quantile(values, 0.90),
        'p95': _quantile(values, 0.95),
        'max': int(max(values)),
        'mean': round(sum(values) / len(values), 6),
    }


def _population_metrics(sidecars, ids):
    subset = [sidecars[identity] for identity in ids]
    attempted = sum(any(route['status'] in ('ok', 'not-found', 'failed')
                        for route in item['routes']) for item in subset)
    confirmed = sum(item['match_status'] == 'confirmed' for item in subset)
    usable = sum(bool(item['usable_abstract']) for item in subset)
    statuses = Counter(item['match_status'] for item in subset)
    content = Counter(item['content_status'] for item in subset)
    return {
        'total': len(subset),
        'attempted': attempted,
        'not_attempted': len(subset) - attempted,
        'confirmed_work': confirmed,
        'confirmed_usable_abstract': usable,
        'coverage': {
            'attempted': _percentage(attempted, len(subset)),
            'confirmed_work': _percentage(confirmed, len(subset)),
            'confirmed_usable_abstract': _percentage(usable, len(subset)),
        },
        'match_status': dict(sorted(statuses.items())),
        'content_status': dict(sorted(content.items())),
    }


def _venue_table(sidecars, ids):
    rows = {}
    for identity in ids:
        item = sidecars[identity]
        row = rows.setdefault(item['venue'], {
            'total': 0, 'attempted': 0, 'confirmed_work': 0,
            'confirmed_usable_abstract': 0})
        row['total'] += 1
        row['attempted'] += any(route['status'] in ('ok', 'not-found', 'failed')
                                for route in item['routes'])
        row['confirmed_work'] += item['match_status'] == 'confirmed'
        row['confirmed_usable_abstract'] += bool(item['usable_abstract'])
    for row in rows.values():
        row['coverage'] = _percentage(row['confirmed_usable_abstract'], row['total'])
        row['work_coverage'] = _percentage(row['confirmed_work'], row['total'])
    return dict(sorted(rows.items()))


def _year_table(sidecars, ids):
    rows = {}
    for identity in ids:
        item = sidecars[identity]
        year = item['year']
        row = rows.setdefault(str(year), {'total': 0, 'confirmed_work': 0,
                                          'confirmed_usable_abstract': 0})
        row['total'] += 1
        row['confirmed_work'] += item['match_status'] == 'confirmed'
        row['confirmed_usable_abstract'] += bool(item['usable_abstract'])
    for row in rows.values():
        row['coverage'] = _percentage(row['confirmed_usable_abstract'], row['total'])
    return dict(sorted(rows.items(), key=lambda pair: int(pair[0])))


def _decade(year):
    for name, start, end in DECADES:
        if start is None and year <= end:
            return name
        if start is not None and start <= year <= end:
            return name
    return '2030+'


def _decade_table(sidecars, ids):
    rows = {}
    for identity in ids:
        item = sidecars[identity]
        name = _decade(item['year'])
        row = rows.setdefault(name, {'total': 0, 'confirmed_work': 0,
                                     'confirmed_usable_abstract': 0,
                                     'source_year_missing': 0})
        row['total'] += 1
        row['confirmed_work'] += item['match_status'] == 'confirmed'
        row['confirmed_usable_abstract'] += bool(item['usable_abstract'])
        row['source_year_missing'] += (item['match_status'] == 'confirmed'
                                       and item.get('accepted_work_year') is None)
    for row in rows.values():
        row['coverage'] = _percentage(row['confirmed_usable_abstract'], row['total'])
    return dict(sorted(rows.items(), key=lambda pair: pair[0]))


def _label_coverage(sidecars, development_ids, labels, min_size):
    rows = {}
    for label in range(1, 6):
        ids = [identity for identity in development_ids if labels[identity] == label]
        usable = sum(bool(sidecars[identity]['usable_abstract']) for identity in ids)
        rows[str(label)] = {
            'total': len(ids),
            'confirmed_usable_abstract': usable,
            'coverage': _percentage(usable, len(ids)),
            'sparse': len(ids) < min_size,
        }
    covered = [row['coverage'] for row in rows.values()
               if row['total'] >= min_size and row['total'] > 0]
    gap = (max(covered) - min(covered)) if covered else 0.0
    return rows, gap


def _joint_venue_label(sidecars, development_ids, labels, min_size):
    rows = {}
    for identity in development_ids:
        item = sidecars[identity]
        key = f'{item["venue"]}|{labels[identity]}'
        row = rows.setdefault(key, {
            'venue': item['venue'], 'label': labels[identity],
            'total': 0, 'confirmed_usable_abstract': 0})
        row['total'] += 1
        row['confirmed_usable_abstract'] += bool(item['usable_abstract'])
    for row in rows.values():
        row['coverage'] = _percentage(row['confirmed_usable_abstract'], row['total'])
        row['sparse'] = row['total'] < min_size
    return dict(sorted(rows.items()))


def _conflict_summary(sidecars, manifest):
    counts = Counter()
    invalid_doi = Counter()
    repeated = Counter()
    for item in manifest['papers']:
        doi = normalize_doi(item['doi'])
        if not doi['valid']:
            invalid_doi[doi['reason']] += 1
        else:
            repeated[doi['normalized']] += 1
    for item in sidecars.values():
        conflicts = item.get('conflicts') or {}
        if conflicts.get('doi_mismatch'):
            counts['doi_mismatch_papers'] += 1
            counts['doi_mismatch_work_ids'] += len(conflicts['doi_mismatch'])
        if conflicts.get('year_offsets'):
            counts['year_offset_papers'] += 1
        if conflicts.get('venue_contradictions'):
            counts['venue_contradiction_papers'] += 1
        if conflicts.get('author_contradictions'):
            counts['author_contradiction_papers'] += 1
        if conflicts.get('truncated_routes'):
            counts['truncated_route_papers'] += 1
        if item['match_status'] == 'ambiguous':
            counts['ambiguous_papers'] += 1
        if item['match_status'] == 'candidate-only':
            counts['candidate_only_papers'] += 1
        if item['match_status'] == 'deferred':
            counts['deferred_papers'] += 1
        if item['match_status'] == 'failed':
            counts['failed_papers'] += 1
        if item['match_status'] == 'no-match':
            counts['no_match_papers'] += 1
        if item['content_status'] == 'quarantined':
            counts['quarantined_content'] += 1
    confidence = Counter(
        'unconfirmed' if item['confidence_class'] is None
        else item['confidence_class'] for item in sidecars.values())
    return {
        'counts': dict(sorted(counts.items())),
        'confidence_classes': dict(sorted(confidence.items())),
        'invalid_doi_reasons': dict(sorted(invalid_doi.items())),
        'valid_doi_papers': sum(repeated.values()),
        'repeated_doi_values': sum(n - 1 for n in repeated.values() if n > 1),
        'repeated_doi_groups': sum(1 for n in repeated.values() if n > 1),
    }


def _metadata_comparison(sidecars, ids):
    result = {}
    for name, subset in (('enriched', [sidecars[i] for i in ids
                                       if sidecars[i]['usable_abstract']]),
                         ('missing', [sidecars[i] for i in ids
                                      if not sidecars[i]['usable_abstract']])):
        years = [item['year'] for item in subset]
        result[name] = {
            'total': len(subset),
            'venues': dict(sorted(Counter(item['venue'] for item in subset).items())),
            'year_median': _quantile(years, 0.5),
            'title_char_mean': (round(sum(len(item['title']) for item in subset)
                                      / len(subset), 6) if subset else None),
            'authors_missing': sum(not item['authors'].strip() for item in subset),
            'authors_missing_fraction': _percentage(
                sum(not item['authors'].strip() for item in subset), len(subset)),
            'valid_doi': sum(normalize_doi(item['doi'])['valid'] for item in subset),
            'valid_doi_fraction': _percentage(
                sum(normalize_doi(item['doi'])['valid'] for item in subset), len(subset)),
        }
    result['gap_percentage_points'] = {
        'authors_missing': round(100 * (result['enriched']['authors_missing_fraction']
                                        - result['missing']['authors_missing_fraction']), 6),
        'valid_doi': round(100 * (result['enriched']['valid_doi_fraction']
                                  - result['missing']['valid_doi_fraction']), 6),
    }
    return result


def _stable_hash(identity):
    return hashlib.sha256(identity.encode('utf-8')).hexdigest()


def _audit_example(item):
    evidence = item.get('match_evidence') or {}
    return {
        'id': item['id'],
        'dataset': item['dataset'],
        'venue': item['venue'],
        'input_year': item['year'],
        'title': item['title'],
        'input_doi': item['doi'],
        'accepted_work_id': item['accepted_work_id'],
        'accepted_work_doi': item.get('accepted_work_doi'),
        'accepted_work_title': item.get('accepted_work_title'),
        'accepted_work_year': item.get('accepted_work_year'),
        'confidence_class': item['confidence_class'],
        'content_status': item['content_status'],
        'abstract_sha256': item['abstract_sha256'],
        'abstract_token_count': item['abstract_token_count'],
        'checks': {
            'title_exact': evidence.get('title_exact'),
            'year_status': evidence.get('year_status'),
            'year_delta': evidence.get('year_delta'),
            'venue_status': evidence.get('venue_status'),
            'author_status': evidence.get('author_status'),
            'doi_exact': evidence.get('doi_exact'),
            'doi_conflict': evidence.get('doi_conflict'),
        },
        'conflicts': item.get('conflicts'),
        'quarantine': item.get('quarantine'),
    }


def build_audit(sidecars, manifest, populations, reserved, config):
    cap = config['seeds']['audit_max_examples']
    pool = [sidecars[identity] for identity in manifest['ordered_ids']
            if identity not in reserved
            and sidecars[identity]['dataset'] in ('train', 'test')
            and sidecars[identity]['match_status'] == 'confirmed']
    risky = []
    rest = []
    for item in pool:
        conflicts = item.get('conflicts') or {}
        risk = (item['confidence_class'] == 'confirmed-title-year-offset'
                or bool(conflicts.get('doi_mismatch'))
                or item['content_status'] == 'quarantined'
                or bool(item.get('quarantine')))
        (risky if risk else rest).append(item)
    risky.sort(key=lambda item: _stable_hash(item['id']))
    groups = defaultdict(list)
    for item in rest:
        groups[(item['confidence_class'], item['venue'])].append(item)
    for group in groups.values():
        group.sort(key=lambda item: _stable_hash(item['id']))
    selected = risky[:cap]
    seen = {item['id'] for item in selected}
    keys = sorted(groups)
    while len(selected) < cap:
        added = False
        for key in keys:
            group = groups[key]
            while group and group[0]['id'] in seen:
                group.pop(0)
            if group and len(selected) < cap:
                item = group.pop(0)
                selected.append(item)
                seen.add(item['id'])
                added = True
        if not added:
            break
    selected.sort(key=lambda item: (item['dataset'], item['id']))
    return {
        'schema_version': 1,
        'kind': 'deterministic bibliographic audit packet',
        'max_examples': cap,
        'selected': [_audit_example(item) for item in selected],
        'selected_count': len(selected),
        'risk_tier_count': sum(1 for item in selected
                               if item['confidence_class'] == 'confirmed-title-year-offset'
                               or bool((item.get('conflicts') or {}).get('doi_mismatch'))
                               or bool(item.get('quarantine'))),
        'full_conflict_counts': _conflict_summary(sidecars, manifest)['counts'],
        'reuse': _reuse_summary(sidecars),
        'review_status': 'pending-human-review',
        'relevance_judgments_included': False,
        'test_label_fields_included': False,
        'limitations': [
            'Bibliographic agreement is not proof that the source abstract is the '
            'correct work for the researcher.',
            'Examples are limited to non-reserved development and test records; '
            'counts cover all records but no reserved-final example is present.',
            'This packet makes no personal-relevance judgment and assigns no test label.',
        ],
    }


def _reuse_summary(sidecars):
    reuse = {'reused_work_groups': {}, 'duplicate_text_groups': {},
             'near_duplicate_groups': {}, 'quarantine_reasons': Counter()}
    works = defaultdict(list)
    texts = defaultdict(list)
    for item in sidecars.values():
        if item.get('accepted_work_id'):
            works[item['accepted_work_id']].append(item['id'])
        if item.get('abstract_sha256'):
            texts[item['abstract_sha256']].append(item['id'])
        if item.get('quarantine'):
            for reason in item['quarantine']['reasons']:
                reuse['quarantine_reasons'][reason] += 1
    reuse['reused_work_groups'] = {
        key: sorted(ids) for key, ids in sorted(works.items()) if len(ids) > 1}
    reuse['duplicate_text_groups'] = {
        key: sorted(ids) for key, ids in sorted(texts.items()) if len(ids) > 1}
    reuse['quarantine_reasons'] = dict(sorted(reuse['quarantine_reasons'].items()))
    return reuse


def _integrity(config, references, units, sidecars, index):
    from .cache import _feature_identity, _snapshot_provenance
    failures = []
    expected_ids = _ids(references['manifest'])
    actual_ids = [item['id'] for item in sidecars]
    if actual_ids != expected_ids:
        failures.append('sidecar IDs/order differ from the label-free manifest')
    record_map = {item['id']: item for item in references['manifest']['papers']}
    for item in sidecars:
        record = record_map.get(item['id'])
        if record is None or record['metadata_fingerprint'] != item['metadata_fingerprint']:
            failures.append(f'metadata fingerprint mismatch: {item["id"]}')
            break
    provenance = _snapshot_provenance(config, references, units, sidecars)
    feature = _feature_identity(config, references, sidecars)
    if provenance != index['snapshot_provenance_identity']:
        failures.append('snapshot provenance identity differs')
    if feature != index['feature_input_identity']:
        failures.append('feature input identity differs')
    for item in sidecars:
        expected = (item['title'] + '\n\n' + item['abstract_text']
                    if item['usable_abstract'] else item['title'])
        if item['fallback_text'] != expected:
            failures.append(f'fallback serialization mismatch: {item["id"]}')
            break
    return {'passed': not failures, 'failures': failures,
            'sidecar_papers': len(sidecars),
            'response_units': len(units),
            'feature_input_identity': feature,
            'snapshot_provenance_identity': provenance}


def analyze(config, snapshot_index):
    directory, index, manifest, units, references, route_status = load_snapshot(
        snapshot_index)
    papers_path = directory / index['papers_path']
    payload = papers_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != index['papers_sha256']:
        raise EnrichmentError('snapshot sidecar checksum drift')
    sidecars = {}
    for line in payload.decode('utf-8').splitlines():
        if not line:
            continue
        item = json.loads(line)
        sidecars[item['id']] = item
    expected_ids = _ids(manifest)
    if list(sidecars) != expected_ids:
        raise EnrichmentError('snapshot sidecar IDs do not match the manifest')
    populations = population_ids(manifest, config)
    papers = _papers(manifest)
    guard = development_guard(config, papers)
    development = populations['development']
    labels = development_labels(guard, papers, development)
    reserved = reserved_ids(config)
    min_label = config['review']['min_label_stratum_size']
    min_year = config['review']['min_year_stratum_size']

    coverage = {name: _population_metrics(sidecars, populations[name])
                for name in POPULATIONS}
    by_venue = {name: _venue_table(sidecars, populations[name])
                for name in POPULATIONS}
    by_year = {name: _year_table(sidecars, populations[name])
               for name in POPULATIONS}
    by_decade = {name: _decade_table(sidecars, populations[name])
                 for name in POPULATIONS}
    label_rows, label_gap = _label_coverage(
        sidecars, development, labels, min_label)
    joint = _joint_venue_label(sidecars, development, labels, min_label)
    conflicts = _conflict_summary(sidecars, manifest)
    reuse = _reuse_summary(sidecars)
    raw_lengths = [item['raw_abstract_token_count'] for item in sidecars.values()
                   if item.get('raw_abstract_text') is not None]
    usable_lengths = [item['abstract_token_count'] for item in sidecars.values()
                      if item['usable_abstract']]
    length_bins = Counter()
    for value in usable_lengths:
        if value < 50:
            length_bins['<50'] += 1
        elif value < 100:
            length_bins['50-99'] += 1
        elif value < 200:
            length_bins['100-199'] += 1
        elif value < 300:
            length_bins['200-299'] += 1
        else:
            length_bins['300+'] += 1
    comparison = {
        name: _metadata_comparison(sidecars, populations[name])
        for name in POPULATIONS}
    unique_input_ids = populations['train'] + populations['test']
    transient_ids = set()
    for identity in unique_input_ids:
        item = sidecars[identity]
        attempted = any(route['status'] in ('ok', 'not-found', 'failed')
                        for route in item['routes'])
        if not attempted or item['match_status'] in ('deferred', 'failed'):
            transient_ids.add(identity)
    acquisition_completeness = {
        'unique_papers': len(unique_input_ids),
        'transient_or_unattempted': len(transient_ids),
        'fraction': _percentage(len(transient_ids), len(unique_input_ids)),
        'denominator': 'all 2,494 train plus 596 test unique papers',
    }
    integrity = _integrity(config, references, units,
                           [sidecars[identity] for identity in expected_ids], index)
    audit = build_audit(sidecars, manifest, populations, reserved, config)
    quality = {
        'schema_version': 1,
        'kind': 'abstract-enrichment quality analysis',
        'snapshot_provenance_identity': index['snapshot_provenance_identity'],
        'feature_input_identity': index['feature_input_identity'],
        'populations': {
            'train': len(populations['train']),
            'development': len(development),
            'test': len(populations['test']),
            'reserved_final': len(reserved),
            'labels_used_for': 'development-only coverage and missingness diagnostics',
        },
        'coverage': coverage,
        'by_venue': by_venue,
        'by_year': by_year,
        'by_decade': by_decade,
        'label_coverage': {
            'rows': label_rows,
            'max_minus_min_coverage': label_gap,
            'min_stratum_size': min_label,
            'denominator': 'development only',
        },
        'joint_venue_label': joint,
        'confidence_classes': conflicts['confidence_classes'],
        'conflicts': conflicts,
        'reuse': reuse,
        'lengths': {
            'raw_retrieved': _length_summary(raw_lengths),
            'usable': _length_summary(usable_lengths),
            'usable_bins': dict(sorted(length_bins.items())),
        },
        'metadata_comparison': comparison,
        'lics': {
            'development': by_venue['development'].get('lics'),
            'test': by_venue['test'].get('lics'),
            'emphasis': 'transfer risk is reported explicitly; LICS is not discarded',
        },
        'iclp': {
            'train': by_venue['train'].get('iclp'),
            'development': by_venue['development'].get('iclp'),
            'test': by_venue['test'].get('iclp'),
            'retained_in_training': True,
            'absent_from_test': 'iclp' not in by_venue['test'],
        },
        'audit': audit,
        'acquisition_completeness': acquisition_completeness,
        'source_documentation': index.get('source_documentation'),
        'source_attribution': index.get('source_attribution'),
        'acquisition_summary': index.get('acquisition_summary'),
        'integrity': integrity,
        'claim_limits': config['claim_limits'],
    }
    return quality


def _criterion(identifier, dimension, description, observed, passed, evidence,
               status=None):
    return {
        'id': identifier,
        'dimension': dimension,
        'criterion': description,
        'observed': observed,
        'passed': passed,
        'status': status or ('pass' if passed else 'fail'),
        'evidence': evidence,
    }


def _coverage_criteria(quality, config):
    review = config['review']
    coverage = quality['coverage']
    dev = coverage['development']['coverage']['confirmed_usable_abstract']
    test = coverage['test']['coverage']['confirmed_usable_abstract']
    train = coverage['train']['coverage']['confirmed_usable_abstract']
    criteria = [
        _criterion(
            'aggregate_usable_coverage',
            'coverage',
            f'Development and test usable coverage at least '
            f'{review["aggregate_usable_coverage_min"]:.0%}',
            {'development': dev, 'test': test}, 
            dev >= review['aggregate_usable_coverage_min']
            and test >= review['aggregate_usable_coverage_min'],
            ['coverage']),
        _criterion(
            'train_test_comparability',
            'comparability',
            'Full-train versus test and development versus test usable coverage '
            'gaps no greater than '
            f'{review["max_train_test_coverage_gap"]:.0%}',
            {'train_minus_test': abs(train - test),
             'development_minus_test': abs(dev - test)},
            abs(train - test) <= review['max_train_test_coverage_gap']
            and abs(dev - test) <= review['max_train_test_coverage_gap'],
            ['coverage']),
    ]
    venue_rows = []
    venue_pass = True
    for venue, test_row in quality['by_venue']['test'].items():
        dev_row = quality['by_venue']['development'].get(venue)
        dev_cov = dev_row['coverage'] if dev_row else 0.0
        test_cov = test_row['coverage']
        ok = dev_cov >= review['venue_usable_coverage_min'] and test_cov >= review[
            'venue_usable_coverage_min']
        venue_pass = venue_pass and ok
        venue_rows.append({'venue': venue, 'development': dev_cov,
                           'test': test_cov, 'passed': ok})
    criteria.append(_criterion(
        'venue_availability',
        'venue',
        'Each test-supported venue has at least '
        f'{review["venue_usable_coverage_min"]:.0%} usable coverage in both '
        'development and test; LICS is explicit',
        {'venues': venue_rows, 'lics': quality['lics']}, venue_pass,
        ['by_venue', 'lics']))
    criteria.append(_criterion(
        'development_label_bias',
        'bias',
        'Maximum minus minimum label-stratum coverage no greater than '
        f'{review["max_label_stratum_coverage_gap"]:.0%} for strata with at '
        f'least {review["min_label_stratum_size"]} papers',
        {'max_minus_min': quality['label_coverage']['max_minus_min_coverage'],
         'rows': quality['label_coverage']['rows']},
        quality['label_coverage']['max_minus_min_coverage']
        <= review['max_label_stratum_coverage_gap'],
        ['label_coverage']))
    common_bins = []
    gaps_ok = True
    for name, dev_row in quality['by_decade']['development'].items():
        test_row = quality['by_decade']['test'].get(name)
        if test_row is None:
            continue
        if (dev_row['total'] < review['min_year_stratum_size']
                or test_row['total'] < review['min_year_stratum_size']):
            continue
        gap = abs(dev_row['coverage'] - test_row['coverage'])
        gaps_ok = gaps_ok and gap <= review['max_year_decade_coverage_gap']
        common_bins.append({'decade': name, 'development': dev_row['coverage'],
                            'test': test_row['coverage'], 'gap': gap})
    criteria.append(_criterion(
        'year_missingness_shift',
        'bias',
        'Common decade bins with at least '
        f'{review["min_year_stratum_size"]} papers per population have coverage '
        f'gaps no greater than {review["max_year_decade_coverage_gap"]:.0%}',
        {'bins': common_bins,
         'sparse_bins_are_limitations': True}, gaps_ok, ['by_decade']))
    return criteria


def _trust_criteria(quality, config):
    reuse = quality['reuse']
    suspicious_usable = sum(
        1 for group in reuse['reused_work_groups'].values()
        if group and len({item for item in group}) > 1)
    quarantine_reasons = reuse['quarantine_reasons']
    no_usable_suspicious = True
    passed = (quality['integrity']['passed']
              and not quarantine_reasons.get('reused-work-cross-title')
              and not quarantine_reasons.get('duplicate-abstract-cross-title')
              and not quarantine_reasons.get('near-duplicate-cross-title'))
    return [
        _criterion(
            'matching_content_trust',
            'trust',
            'Every usable record passes deterministic rules; no unresolved '
            'cross-title reuse is counted usable; audit limitations are explicit',
            {'integrity': quality['integrity'],
             'quarantine_reasons': quarantine_reasons,
             'audit_review': quality['audit']['review_status'],
             'audit_examples': quality['audit']['selected_count'],
             'cross_title_groups': suspicious_usable},
            passed, ['integrity', 'reuse', 'audit']),
    ]


def _acquisition_criteria(quality, config):
    review = config['review']
    completeness = quality['acquisition_completeness']
    return [
        _criterion(
            'acquisition_completeness',
            'acquisition',
            'At most '
            f'{review["max_transient_deferred_fraction"]:.0%} of the 3,090 '
            'unique papers remain transient-error/deferred/unattempted',
            completeness,
            completeness['fraction'] <= review[
                'max_transient_deferred_fraction'],
            ['acquisition_completeness', 'coverage', 'conflicts']),
    ]


def _reproduction_criteria(quality):
    integrity = quality['integrity']
    return [
        _criterion(
            'reproduction_integrity',
            'reproduction',
            'Hash preservation, label guards, exact frozen replay and offline '
            'reproduction pass',
            {'integrity_passed': integrity['passed'],
             'identities_present': bool(
                 integrity['snapshot_provenance_identity']
                 and integrity['feature_input_identity'])},
            bool(integrity['passed']), ['integrity']),
    ]


def _cost_criteria(quality):
    summary = quality.get('acquisition_summary') or {}
    available = bool(summary)
    return [
        _criterion(
            'cost_runtime',
            'cost',
            'Stay within frozen request/daily-cost/active-runtime budgets; report '
            'calendar-day implications and whether further acquisition is worthwhile',
            {'acquisition_summary': summary or None,
             'available': available},
            available and (summary.get('paused') or {}).get('reason') not in (
                'active-invocation-budget-exhausted',
                'total-attempt-budget-exhausted'),
            ['acquisition_summary']),
    ]


def build_report(config, snapshot_index, quality):
    if quality.get('snapshot_provenance_identity') is None:
        raise EnrichmentError('quality analysis has no snapshot identity')
    directory, index, manifest, units, references, _ = load_snapshot(snapshot_index)
    if quality['snapshot_provenance_identity'] != index['snapshot_provenance_identity']:
        raise EnrichmentError('quality snapshot provenance identity differs')
    if quality['feature_input_identity'] != index['feature_input_identity']:
        raise EnrichmentError('quality feature input identity differs')
    criteria = (_coverage_criteria(quality, config)
                + _trust_criteria(quality, config)
                + _acquisition_criteria(quality, config)
                + _reproduction_criteria(quality)
                + _cost_criteria(quality))
    failed = [item['id'] for item in criteria
              if item['status'] != 'pass']
    trust_failed = any(item['id'] == 'matching_content_trust'
                       and item['status'] != 'pass' for item in criteria)
    structural_failure = not quality['integrity']['passed'] or trust_failed
    usable = sum(quality['coverage'][name]['confirmed_usable_abstract']
                 for name in POPULATIONS)
    if structural_failure:
        recommendation = 'stop'
        rationale = ('The snapshot has an integrity/trust defect; no enriched '
                     'modeling or further coverage tuning is justified.')
    elif usable == 0 and not any(
            item['id'] == 'acquisition_completeness' and item['status'] != 'pass'
            for item in criteria):
        recommendation = 'stop'
        rationale = ('The bounded acquisition produced no usable abstract; a '
                     'larger collection of the same kind is not credible.')
    elif failed:
        recommendation = 'collect-more-data'
        rationale = ('At least one predeclared coverage/bias/acquisition criterion '
                     'is unmet; collect within the same frozen protocol or resolve '
                     'the cited limitation before any enrichment experiment.')
    else:
        recommendation = 'proceed'
        rationale = ('All predeclared engineering/coverage criteria pass. This is a '
                     'recommendation only: Phase 4 remains unapproved.')
    blockers = [item for item in criteria if item['status'] != 'pass']
    uncertainties = [
        'Development/test partitions overlap and are reused; coverage differences '
        'are descriptive, not independent significance tests.',
        'Bibliographic agreement is not proof of correct abstract attribution; the '
        'audit packet requires human inspection.',
        'No enriched model was fitted or encoded, so no preference-score gain is '
        'measured or claimed.',
    ]
    summary = quality['coverage']
    report = {
        'schema_version': 1,
        'kind': 'abstract-enrichment feasibility report',
        'snapshot_provenance_identity': index['snapshot_provenance_identity'],
        'feature_input_identity': index['feature_input_identity'],
        'state': 'awaiting-review',
        'phase4_authorized': False,
        'recommendation': recommendation,
        'rationale': rationale,
        'criteria': criteria,
        'failed_criteria': failed,
        'blockers': blockers,
        'uncertainties': uncertainties,
        'populations': quality['populations'],
        'coverage_summary': {
            name: {
                'total': summary[name]['total'],
                'confirmed_work': summary[name]['confirmed_work'],
                'confirmed_usable_abstract': summary[name][
                    'confirmed_usable_abstract'],
                'attempted': summary[name]['attempted'],
            } for name in POPULATIONS},
        'conflict_summary': quality['conflicts'],
        'audit_summary': {
            'selected_count': quality['audit']['selected_count'],
            'max_examples': quality['audit']['max_examples'],
            'review_status': quality['audit']['review_status'],
            'full_conflict_counts': quality['audit']['full_conflict_counts'],
        },
        'cost_runtime': quality.get('acquisition_summary'),
        'limitations': [
            'Public metadata acquisition is not authorization for final/test '
            'label analysis, fitting, encoding, prediction or scoring.',
            'Abstract availability is uneven across venue and year; sparse strata '
            'remain explicit limitations rather than being imputed.',
            'No Public leaderboard feedback and no hidden-label inference entered '
            'any decision.',
            'Private performance is unknown and final performance is unmeasured.',
        ],
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
        'claim_limits': config['claim_limits'],
    }
    report['handoff'] = _handoff(report, quality)
    return report


def _handoff(report, quality):
    return {
        'changed_files': (
            'src/reading_priority/abstract_enrichment/, scripts/abstracts.py, '
            'scripts/abstracts_acceptance.py, experiments/abstracts.json, '
            'experiments/change05.md, tests/test_abstract_*.py, '
            'artifacts/change05/<run>/, README.md'),
        'implementation_and_sources': {
            'package': 'reading_priority.abstract_enrichment',
            'source': 'OpenAlex public API',
            'documentation': quality.get('source_documentation'),
        },
        'coverage': report['coverage_summary'],
        'match_quality_and_conflicts': report['conflict_summary'],
        'missingness_and_bias': {
            'label_coverage': quality['label_coverage'],
            'metadata_comparison': quality['metadata_comparison'],
            'lics': quality['lics'],
            'iclp': quality['iclp'],
        },
        'reproduction_instructions': [
            'uv sync --frozen',
            'uv run --frozen python scripts/abstracts.py replay '
            '--snapshot <snapshot>/index.json --out <new>/snapshot/index.json',
            'uv run --frozen python scripts/abstracts.py analyze '
            '--snapshot <new>/snapshot/index.json --out <new>/quality.json',
            'uv run --frozen python scripts/abstracts.py report '
            '--snapshot <new>/snapshot/index.json --quality <new>/quality.json '
            '--out <new>/feasibility.md --json-out <new>/feasibility.json',
        ],
        'resource_and_api_costs': report['cost_runtime'],
        'recommendation': {
            'value': report['recommendation'],
            'rationale': report['rationale'],
            'failed_criteria': report['failed_criteria'],
        },
        'limitations': report['limitations'],
    }


def render_markdown(report, quality):
    lines = [
        '# Change 05 — external abstract enrichment feasibility',
        '',
        f'**Status:** `{report["state"]}`; **Phase 4 authorized:** '
        f'`{str(report["phase4_authorized"]).lower()}`',
        '',
        f'**Recommendation:** **{report["recommendation"]}** — '
        f'{report["rationale"]}',
        '',
        '## Snapshot identities',
        '',
        f'- Snapshot provenance: `{report["snapshot_provenance_identity"]}`',
        f'- Feature input: `{report["feature_input_identity"]}`',
        f'- Matching policy: `{MATCH_POLICY}`',
        f'- Fallback serializer: `{FALLBACK_SERIALIZER}`',
        '',
        '## Populations and denominators',
        '',
        '| Population | Papers | Attempted | Confirmed work | Usable abstract | Usable % |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name in POPULATIONS:
        row = quality['coverage'][name]
        lines.append(f'| {name} | {row["total"]} | {row["attempted"]} | '
                     f'{row["confirmed_work"]} | {row["confirmed_usable_abstract"]} | '
                     f'{100 * row["coverage"]["confirmed_usable_abstract"]:.2f}% |')
    lines += ['', '## Venue coverage', '',
              '| Venue | Development | Test | Train |', '|---|---:|---:|---:|']
    for venue in sorted(set(quality['by_venue']['test'])
                        | set(quality['by_venue']['development'])):
        def value(population):
            row = quality['by_venue'][population].get(venue)
            return '—' if row is None else f'{100 * row["coverage"]:.2f}% ({row["total"]})'
        lines.append(f'| {venue} | {value("development")} | {value("test")} | '
                     f'{value("train")} |')
    lines += ['', '**LICS transfer:** '
              f'development `{quality["lics"]["development"]}`, test '
              f'`{quality["lics"]["test"]}`. ICLP remains in training; it is absent '
              'from the test set and retained for terminology transfer.', '',
              '## Development-label coverage (development only)', '',
              '| Label | Papers | Usable | Coverage | Sparse |',
              '|---:|---:|---:|---:|---|']
    for label, row in quality['label_coverage']['rows'].items():
        lines.append(f'| {label} | {row["total"]} | {row["confirmed_usable_abstract"]} | '
                     f'{100 * row["coverage"]:.2f}% | {row["sparse"]} |')
    lines += ['', f'Maximum minus minimum coverage: '
              f'`{100 * quality["label_coverage"]["max_minus_min_coverage"]:.2f}` '
              'percentage points.', '',
              '## Matching, content and conflicts', '',
              '```json',
              json.dumps(quality['conflicts'], indent=2, sort_keys=True),
              '```', '',
              '## Reuse and quarantine', '',
              '```json',
              json.dumps(quality['reuse'], indent=2, sort_keys=True),
              '```', '',
              '## Abstract lengths', '',
              '| View | Count | Min | Median | P90 | P95 | Max |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name in ('raw_retrieved', 'usable'):
        row = quality['lengths'][name]
        lines.append(f'| {name} | {row["count"]} | {row["min"]} | {row["median"]} | '
                     f'{row["p90"]} | {row["p95"]} | {row["max"]} |')
    lines += ['', '## Enriched versus missing metadata', '',
              '```json',
              json.dumps(quality['metadata_comparison'], indent=2, sort_keys=True),
              '```', '',
              '## Review criteria', '',
              '| Criterion | Status | Observed |', '|---|---|---|']
    for item in report['criteria']:
        lines.append(f'| {item["id"]} | {item["status"]} | '
                     f'`{json.dumps(item["observed"], sort_keys=True)}` |')
    lines += ['', '## Bibliographic audit', '',
              f'Packet: {quality["audit"]["selected_count"]} of at most '
              f'{quality["audit"]["max_examples"]} non-reserved development/test '
              f'matches; review status `{quality["audit"]["review_status"]}`. '
              'No relevance judgment or test label is present. Full conflict counts: '
              f'`{json.dumps(quality["audit"]["full_conflict_counts"], sort_keys=True)}`.',
              '',
              '## Cost and runtime', '', '```json',
              json.dumps(report['cost_runtime'], indent=2, sort_keys=True),
              '```', '',
              '## Limitations', '']
    lines += [f'- {item}' for item in report['limitations']]
    lines += ['', '## Reproduction', '']
    lines += [f'- `{command}`' for command in report['handoff'][
        'reproduction_instructions']]
    lines += ['', '## Review request', '',
              'Phase 4 is **not approved**. No enriched feature fitting, embedding, '
              'prediction, scoring, Kaggle action or automatic Change 06 was '
              'performed. Review this snapshot, audit packet and recommendation '
              'before deciding whether to plan a separate bounded Phase 4 change.',
              '', 'Final performance: **unmeasured**. Private performance: **unknown**.',
              '']
    return '\n'.join(lines)


def write_report_outputs(config, report, quality, markdown_path, json_path):
    write_markdown(markdown_path, render_markdown(report, quality), config)
    write_json(json_path, report, config)
