"""Exact weighted title-group assignment over venue × year strata."""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import random

import numpy as np

from ..data import sha256
from ..splits import (Infeasible, SearchExhausted, fingerprint, metadata_fingerprint,
                      normalize_title, title_groups)
from .config import OUTERS, ReliabilityError, VENUES, read_json
from .io import emit
from .references import verify_references
from .shift import (domain_cv, nearest_distances, normalize, observable, quantiles,
                    standardized_differences, year_bucket)


def weighted_assign(papers, targets, weights, seed, search_budget=1000000, merge_level=0):
    """Include/exclude proof with exact residual singleton capacities; no ratings."""
    groups = title_groups(papers)
    if not {p.id for p in papers}.issubset(weights):
        raise ReliabilityError('partition weights miss pool IDs')
    dimensions = sorted(targets)
    if any(type(v) is not int or v < 0 for v in targets.values()):
        raise ReliabilityError('stratum targets must be nonnegative integers')
    rng = random.Random(seed)
    singleton = {s: [] for s in dimensions}
    multi = []
    def stratum(paper):
        bucket = year_bucket(paper.year)
        if merge_level == 1:
            bucket = 0 if bucket < 2 else 1
        elif merge_level == 2:
            bucket = 0
        return (paper.venue, bucket)
    for group in sorted(groups.values(), key=lambda group: tuple(p.id for p in group)):
        ws = [weights[p.id] for p in group]
        if any(not math.isfinite(w) or w <= 0 for w in ws):
            raise ReliabilityError('partition weights must be finite positive values')
        key = rng.random() ** (1.0 / (math.fsum(ws) / len(ws)))
        counts = Counter(stratum(p) for p in group)
        if any(targets.get(s, 0) == 0 for s in counts):
            continue
        vector = tuple(counts[s] for s in dimensions)
        if len(group) == 1:
            singleton[stratum(group[0])].append((key, group[0].id))
        else:
            multi.append((key, tuple(p.id for p in group), vector))
    for values in singleton.values():
        values.sort(key=lambda row: (-row[0], row[1]))
    multi.sort(key=lambda row: (-row[0], row[1]))
    capacities = [None] * (len(multi) + 1)
    capacities[-1] = tuple(len(singleton[s]) for s in dimensions)
    for index in range(len(multi) - 1, -1, -1):
        capacities[index] = tuple(a + b for a, b in zip(capacities[index + 1], multi[index][2]))
    seen, visited = set(), 0
    def search(index, remaining):
        nonlocal visited
        state = (index, remaining)
        if state in seen:
            return None
        if visited >= search_budget:
            raise SearchExhausted(f'weighted group search exhausted: seed={seed}, budget={search_budget}')
        visited += 1
        if any(n < 0 or n > cap for n, cap in zip(remaining, capacities[index])):
            seen.add(state)
            return None
        if index == len(multi):
            return [identity for s, n in zip(dimensions, remaining) for _, identity in singleton[s][:n]]
        _, ids, vector = multi[index]
        for include in (True, False):
            residual = tuple(n - c for n, c in zip(remaining, vector)) if include else remaining
            selected = search(index + 1, residual)
            if selected is not None:
                return list(ids) + selected if include else selected
        seen.add(state)
        return None
    selected = search(0, tuple(targets[s] for s in dimensions))
    if selected is None:
        raise Infeasible(f'proven infeasible intact-group target: seed={seed}, targets={targets}, capacity={capacities[0]}')
    validation = set(selected)
    training = {p.id for p in papers} - validation
    if len(validation) != sum(targets.values()) or any(
            {p.id for p in group} & validation and {p.id for p in group} & training for group in groups.values()):
        raise ReliabilityError('internal assignment size/group invariant failed')
    achieved = Counter(stratum(p) for p in papers if p.id in validation)
    if any(achieved[s] != target for s, target in targets.items()):
        raise ReliabilityError('internal stratum invariant failed')
    return sorted(training), sorted(validation), {'visited': visited, 'merge_level': merge_level}


def assign_with_merges(papers, settings, weights, seed):
    failures = []
    for level in range(3):
        targets = {}
        for venue, counts in settings['year_targets'].items():
            merged = counts if level == 0 else ([sum(counts[:2]), counts[2]] if level == 1 else [sum(counts)])
            targets.update({(venue, i): n for i, n in enumerate(merged)})
        try:
            train, validation, proof = weighted_assign(papers, targets, weights, seed,
                                                       settings['search_budget'], level)
            proof['proven_infeasible_predecessors'] = failures
            proof['targets'] = {f'{v}:{b}': n for (v, b), n in targets.items()}
            return train, validation, proof
        except Infeasible as exc:
            failures.append(str(exc))
    raise Infeasible(f'year-bucket merges exhausted without relaxing size/venues/groups: {failures}')


def verify_test_targets(test, settings):
    for venue, quota in settings['venue_quotas'].items():
        counts = [sum(p.venue == venue and year_bucket(p.year) == bucket for p in test) for bucket in range(3)]
        if not quota:
            achieved = [0, 0, 0]
        else:
            exact = [quota * n / sum(counts) for n in counts]
            achieved = [math.floor(n) for n in exact]
            for index in sorted(range(3), key=lambda i: (-(exact[i] - achieved[i]), i))[:quota - sum(achieved)]:
                achieved[index] += 1
        if achieved != settings['year_targets'][venue]:
            raise ReliabilityError(f'test-derived largest-remainder targets disagree with closed targets: {venue}')


def check_boundary(bundle, partition, pool_ids, *, outer_validation=()):
    train, validation = partition['train_ids'], partition['validation_ids']
    all_ids = train + validation
    papers = bundle.scope.records(all_ids)
    if (len(validation) != 298 or len(train) not in (1600, 1898)
            or set(train) & set(validation) or set(all_ids) != set(pool_ids)
            or set(all_ids) & set(outer_validation)
            or train != sorted(train) or validation != sorted(validation)):
        raise ReliabilityError('invalid partition complement/geometry/outer exclusion')
    training_groups = {normalize_title(p.title) for p in bundle.scope.records(train)}
    validation_groups = {normalize_title(p.title) for p in bundle.scope.records(validation)}
    if training_groups & validation_groups:
        raise ReliabilityError('title group split across boundary')
    if partition['metadata_fingerprint'] != metadata_fingerprint(papers):
        raise ReliabilityError('partition metadata/source fingerprint drift')
    counts = Counter(p.venue for p in bundle.scope.records(validation))
    if dict((v, counts[v]) for v in VENUES) != partition['venue_targets']:
        raise ReliabilityError('partition venue quotas drift')


def make_partition(bundle, pool, settings, weights, seed, identity, role, protocol, shift):
    papers = bundle.scope.records(pool)
    train, validation, proof = assign_with_merges(papers, settings, weights, seed)
    record = {'id': identity, 'role': role, 'seed': seed, 'pool_ids': list(pool),
              'train_ids': train, 'validation_ids': validation, 'proof': proof,
              'venue_targets': settings['venue_quotas'],
              'achieved_year_counts': dict(sorted(Counter(
                  f'{p.venue}:{year_bucket(p.year)}' for p in bundle.scope.records(validation)).items())),
              'metadata_fingerprint': metadata_fingerprint(papers),
              'weight_identity': shift['weight_identity'], 'protocol_identity': protocol['identity'],
              'algorithm': settings['algorithm'], 'source_identity': protocol['source']['identity'],
              'matching_report': f'matching.json#{identity}', 'groups_intact': True,
              'validation_unique_papers': len(validation)}
    check_boundary(bundle, record, pool)
    return record


def overlap_summary(partitions):
    sets = {p['id']: set(p['validation_ids']) for p in partitions}
    union = set().union(*sets.values())
    counts = Counter(i for ids in sets.values() for i in ids)
    return {'pairs': [{'left': a, 'right': b, 'overlap': len(sets[a] & sets[b])}
                      for index, a in enumerate(sets) for b in list(sets)[index + 1:]],
            'union': len(union), 'paper_appearances': sum(map(len, sets.values())),
            'papers_appearing_once': sum(n == 1 for n in counts.values()),
            'unique_per_partition': {key: sum(counts[i] == 1 for i in ids) for key, ids in sets.items()},
            'interpretation': 'overlapping sensitivity partitions, not independent holdouts'}


def build_partitions(config, protocol, bundle, shift, destination, stop_after=None):
    settings = config['partitions']
    verify_test_targets(bundle.test, settings)
    if set(shift['weights']) != set(bundle.scope.ids):
        raise ReliabilityError('shift weights do not cover the exact development pool')
    header = {'protocol_identity': protocol['identity'], 'shift_identity': shift['identity'],
              'metadata_fingerprint': metadata_fingerprint(bundle.scope.papers),
              'source_identity': protocol['source']['identity']}
    plan_path = destination / 'generation-plan.json'
    if plan_path.exists():
        plan = read_json(plan_path)
        if (plan.get('header') != header or plan.get('identity') != fingerprint(
                {'header': plan['header'], 'partitions': plan['partitions']})):
            raise ReliabilityError('incompatible partition generation resume')
        records = plan['partitions']
    else:
        records = []
        for i, identity in enumerate(OUTERS):
            outer = make_partition(bundle, bundle.scope.ids, settings, shift['weights'],
                                   settings['outer_seeds'][i], identity, 'test-aware', protocol, shift)
            records.append(outer)
            for j, seed in enumerate(settings['inner_seeds'][i]):
                inner = make_partition(bundle, outer['train_ids'], settings, shift['weights'], seed,
                                       f'{identity}-inner-{j}', 'inner', protocol, shift)
                check_boundary(bundle, inner, outer['train_ids'], outer_validation=outer['validation_ids'])
                records.append(inner)
        for record in records:
            family = [p for p in records if p['role'] == record['role']]
            record['pairwise_overlap'] = {p['id']: len(set(record['validation_ids']) & set(p['validation_ids']))
                                          for p in family if p['id'] != record['id']}
        plan = {'header': header, 'partitions': records}
        plan['identity'] = fingerprint(plan)
        emit(plan_path, plan, destination)
    committed, reused = 0, 0
    for record in records:
        path = partition_path(destination, record)
        check_boundary(bundle, record, record['pool_ids'])
        if path.exists():
            reused += 1
        else:
            committed += 1
        emit(path, record, destination)
        if stop_after is not None and committed >= stop_after:
            return {'state': 'interrupted-after-committed-partition', 'committed': committed, 'reused': reused}
    index = {'protocol_identity': protocol['identity'], 'shift_identity': shift['identity'],
             'partitions': [{ 'id': p['id'], 'path': str(partition_path(destination, p).relative_to(destination)),
                              'sha256': sha256(partition_path(destination, p))} for p in records]}
    index['identity'] = fingerprint(index)
    emit(destination / 'index.json', index, destination)
    return {'state': 'partitions-built', 'committed': committed, 'reused': reused,
            'index_identity': index['identity']}


def partition_path(destination, partition):
    if partition['role'] == 'inner':
        return destination / 'inner' / partition['id'].split('-inner-')[0] / f"{partition['id']}.json"
    return destination / 'outer' / f"{partition['id']}.json"


def load_partitions(destination, bundle, protocol):
    index = read_json(destination / 'index.json')
    if (index.get('protocol_identity') != protocol['identity'] or len(index.get('partitions', [])) != 20
            or index.get('identity') != fingerprint({k: v for k, v in index.items() if k != 'identity'})):
        raise ReliabilityError('incomplete/drifted partition index')
    records = []
    for row in index['partitions']:
        path = destination / row['path']
        if not path.resolve().is_relative_to(destination.resolve()) or sha256(path) != row['sha256']:
            raise ReliabilityError('partition path/hash drift')
        record = read_json(path)
        check_boundary(bundle, record, record['pool_ids'])
        if record['source_identity'] != protocol['source']['identity']:
            raise ReliabilityError('partition source fingerprint drift')
        records.append(record)
    expected = set(OUTERS) | {f'{o}-inner-{j}' for o in OUTERS for j in range(3)}
    if {p['id'] for p in records} != expected or len(records) != len(expected):
        raise ReliabilityError('incomplete/misaligned outer/inner stream')
    for outer in [p for p in records if p['role'] != 'inner']:
        check_boundary(bundle, outer, bundle.scope.ids)
        for inner in [p for p in records if p['id'].startswith(outer['id'] + '-inner-')]:
            check_boundary(bundle, inner, outer['train_ids'], outer_validation=outer['validation_ids'])
    return records


def matching_band(auc):
    return 'strong' if auc < .60 else ('moderate' if auc < .70 else 'limited')


def audit_partitions(config, protocol, bundle, shift, records):
    pooled_ids = shift['development_ids'] + shift['test_ids']
    coordinates = dict(zip(pooled_ids, shift['semantic']['pca']))
    rows = {row['id']: row for row in shift['rows']}
    numeric_names = ['year', 'title_length', 'author_missing', 'doi_missing']
    def features(papers):
        return np.asarray([[rows[p.id][n] for n in numeric_names] + coordinates[p.id] for p in papers])
    test_features = features(bundle.test)
    results = []
    for record in records:
        selected = bundle.scope.records(record['validation_ids'])
        training = bundle.scope.records(record['train_ids'])
        comparisons = {}
        for name, other in [('test', bundle.test), ('training', training)]:
            population = selected + other
            comparison = domain_cv(population, [0] * len(selected) + [1] * len(other),
                                   np.asarray([coordinates[p.id] for p in population]),
                                   'metadata-bge', config['domain']['C'], config['domain'])
            comparisons[name] = {k: v for k, v in comparison.items() if k != 'probabilities'}
        selected_matrix = bundle.vectors_for(record['validation_ids'])
        nearest = nearest_distances(bundle.test_vectors, selected_matrix,
                                     [normalize_title(p.title) for p in bundle.test],
                                     [normalize_title(p.title) for p in selected])
        results.append({'id': record['id'], 'target_venue': record['venue_targets'],
                        'achieved_venue': dict((v, sum(p.venue == v for p in selected)) for v in VENUES),
                        'target_year': record['proof']['targets'], 'achieved_year': record['achieved_year_counts'],
                        'merge_level': record['proof']['merge_level'], 'groups_intact': True,
                        'smd': dict(zip(numeric_names + [f'bge_pc{i}' for i in range(32)],
                                         standardized_differences(features(selected), test_features))),
                        'domain': comparisons, 'band': matching_band(comparisons['test']['auc']),
                        'test_to_selected_nearest': quantiles(nearest)})
    return {'protocol_identity': protocol['identity'], 'partitions': results,
            'outer_overlap': overlap_summary([p for p in records if p['role'] != 'inner']),
            'inner_overlap': overlap_summary([p for p in records if p['role'] == 'inner']),
            'rating_labels_read': 0, 'encodes': 0,
            'limitations': 'Matching observable X cannot establish equal P(Label|X) or Private performance.'}


def partition_stage(stage, config, protocol, run, destination, stop_after=None):
    bundle = verify_references()
    shift = read_json(destination / 'shift.json')
    if (shift['protocol_identity'] != protocol['identity']
            or shift['reference_identity'] != bundle.receipt['identity']
            or shift['identity'] != fingerprint({k: v for k, v in shift.items() if k != 'identity'})):
        raise ReliabilityError('shift/reference seal drift')
    if stage == 'build-partitions':
        return build_partitions(config, protocol, bundle, shift, destination, stop_after)
    records = load_partitions(destination, bundle, protocol)
    if stage == 'audit-partitions':
        document = audit_partitions(config, protocol, bundle, shift, records)
        document['identity'] = fingerprint(document)
        emit(destination / 'matching.json', document, destination)
        return {'matching_identity': document['identity'], 'partitions': len(records)}
    matching = read_json(destination / 'matching.json')
    if (matching.get('protocol_identity') != protocol['identity']
            or {r['id'] for r in matching['partitions']} != {p['id'] for p in records}):
        raise ReliabilityError('matching report is incomplete or incompatible')
    names = ['protocol.json', 'shift.json', 'generation-plan.json', 'index.json', 'matching.json']
    names += [str(partition_path(destination, p).relative_to(destination)) for p in records]
    freeze = {'protocol_identity': protocol['identity'],
              'files': {name: sha256(destination / name) for name in names},
              'outer_count': 5, 'inner_count': 15, 'rating_labels_read': 0}
    freeze['identity'] = fingerprint(freeze)
    emit(destination / 'freeze.json', freeze, destination)
    return {'state': 'partitions-frozen', 'identity': freeze['identity']}
