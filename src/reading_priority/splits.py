"""Metadata-only grouped partitions; labels are deliberately absent from this API."""
import re
import unicodedata

NORMALIZATION = 'nfkc-casefold-wordspace-v1'


def normalize_title(title):
    text = unicodedata.normalize('NFKC', title).casefold()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = ' '.join(text.split())
    if not text:
        raise ValueError(f'empty normalized title: {title!r}')
    return text

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict


class Infeasible(ValueError):
    """Constraints provably cannot be met with intact groups."""


class SearchExhausted(ValueError):
    """Budget exhausted; feasibility is unknown, constraints were not relaxed."""


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def metadata_fingerprint(papers):
    return fingerprint([asdict(p) for p in sorted(papers, key=lambda p: p.id)])


def title_groups(papers):
    groups = defaultdict(list)
    identities = set()
    for p in papers:
        if p.id in identities:
            raise ValueError(f'duplicate metadata id {p.id!r}')
        identities.add(p.id)
        groups[normalize_title(p.title)].append(p)
    return {k: tuple(sorted(v, key=lambda p: p.id)) for k, v in sorted(groups.items())}


def _int(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def validate_config(config):
    required = {'version', 'size', 'quotas', 'roles', 'random_policy_seed_offset',
                'search_budget', 'expectations'}
    if not isinstance(config, dict) or set(config) != required or type(config['version']) is not int or config['version'] != 1:
        raise ValueError('invalid foundation configuration fields/version')
    _int(config['size'], 'size', 1)
    _int(config['search_budget'], 'search_budget', 1)
    _int(config['random_policy_seed_offset'], 'random_policy_seed_offset')
    quotas = config['quotas']
    if not isinstance(quotas, dict) or set(quotas) != {'cav', 'lics', 'kr', 'lpnmr', 'iclp'}:
        raise ValueError('quotas must identify exactly cav/lics/kr/lpnmr/iclp')
    for venue, n in quotas.items():
        _int(n, f'quota {venue}')
    if sum(quotas.values()) != config['size'] or quotas['iclp'] != 0:
        raise ValueError('quotas must sum to size and have iclp=0')
    roles = config['roles']
    if not isinstance(roles, dict) or set(roles) != {'reserved-final', 'development-matched', 'development-general'}:
        raise ValueError('invalid roles')
    seeds = []
    for role, values in roles.items():
        if not isinstance(values, list) or not values or (role == 'reserved-final' and len(values) != 1):
            raise ValueError(f'invalid seeds for {role}')
        for seed in values:
            _int(seed, f'seed {role}')
        seeds.extend(values)
    if len(seeds) != len(set(seeds)):
        raise ValueError('seeds must be unique across roles')
    if not isinstance(config['expectations'], dict):
        raise ValueError('expectations must be a mapping')
    return config


def assign(papers, size, seed, quotas=None, search_budget=100000):
    """Seeded include/exclude search over groups; exact singleton residual fill.

    All groups/IDs are canonical before local RNG traversal. Zero-quota joint
    groups stay in training. Capacity and memo pruning prove infeasibility;
    budget exhaustion has a separate exception. No seed or constraint retries.
    Returns sorted validation IDs and the entire available training complement.
    """
    _int(size, 'size', 1)
    _int(seed, 'seed')
    _int(search_budget, 'search_budget', 1)
    groups = title_groups(papers)
    if size > len(papers):
        raise Infeasible(f'infeasible: size {size} exceeds available rows {len(papers)}')
    if quotas is not None:
        if not isinstance(quotas, dict) or not quotas:
            raise ValueError('quotas must be a nonempty mapping')
        for venue, n in quotas.items():
            if not isinstance(venue, str) or not venue:
                raise ValueError('invalid quota venue')
            _int(n, f'quota {venue}')
        if sum(quotas.values()) != size:
            raise ValueError('quotas must sum to size')
        unknown = set(quotas) - {p.venue for p in papers}
        if any(quotas[v] for v in unknown):
            raise Infeasible(f'infeasible: unknown/unavailable venue {sorted(unknown)}')
        dimensions = sorted(quotas)
        target = tuple(quotas[v] for v in dimensions)
    else:
        dimensions, target = ['*'], (size,)
    rng = random.Random(seed)
    singletons = {v: [] for v in dimensions}
    multi = []
    for key, group in groups.items():
        if quotas is not None and any(quotas.get(p.venue, 0) == 0 for p in group):
            continue
        counts = Counter(p.venue for p in group)
        vector = tuple(counts[v] for v in dimensions) if quotas is not None else (len(group),)
        if len(group) == 1:
            singletons[group[0].venue if quotas is not None else '*'].append(group[0].id)
        else:
            multi.append((key, group, vector))
    rng.shuffle(multi)
    for ids in singletons.values():
        rng.shuffle(ids)
    singleton_capacity = tuple(len(singletons[v]) for v in dimensions)
    capacities = [None]*(len(multi)+1)
    capacities[-1] = singleton_capacity
    for i in range(len(multi)-1, -1, -1):
        capacities[i] = tuple(a+b for a, b in zip(capacities[i+1], multi[i][2]))
    include_first = [bool(rng.getrandbits(1)) for _ in multi]
    seen, visited = set(), 0

    def search(index, remaining):
        nonlocal visited
        state = (index, remaining)
        if state in seen:
            return None
        if visited >= search_budget:
            raise SearchExhausted(f'search_exhausted: budget={search_budget}; size={size}; quotas={quotas}')
        visited += 1
        if any(n < 0 or n > capacity for n, capacity in zip(remaining, capacities[index])):
            seen.add(state)
            return None
        if index == len(multi):
            return [identity for v, count in zip(dimensions, remaining) for identity in singletons[v][:count]]
        _, group, vector = multi[index]
        for include in (include_first[index], not include_first[index]):
            residual = tuple(n-c for n, c in zip(remaining, vector)) if include else remaining
            result = search(index+1, residual)
            if result is not None:
                return [p.id for p in group]+result if include else result
        seen.add(state)
        return None

    selected = search(0, target)
    if selected is None:
        raise Infeasible(f'infeasible: intact title groups cannot meet size={size}, quotas={quotas}; '
                         f'eligible capacity={capacities[0]}')
    validation = set(selected)
    training = {p.id for p in papers} - validation
    assert len(validation) == size
    if quotas is not None:
        observed = Counter(p.venue for p in papers if p.id in validation)
        assert all(observed[v] == n for v, n in quotas.items())
    assert all(not ({p.id for p in g} & validation and {p.id for p in g} & training) for g in groups.values())
    return sorted(training), sorted(validation)


def generate_manifest(papers, config, input_checksums, config_checksum):
    """Reserve final groups before development; memberships depend on metadata.

    Source byte checksums (including labels) invalidate replay, while labels are
    never passed to assignment. Development fits have 1,898 supplied rows.
    Quotas approximate visible test metadata, not hidden split membership.
    """
    validate_config(config)
    groups = title_groups(papers)
    records = {p.id: p for p in papers}
    partitions = []
    reserved = set()
    for role in ('reserved-final', 'development-matched', 'development-general'):
        pool = tuple(p for p in papers if role == 'reserved-final' or p.id not in reserved)
        for seed in config['roles'][role]:
            quotas = None if role == 'development-general' else config['quotas']
            training, validation = assign(pool, config['size'], seed, quotas, config['search_budget'])
            if role == 'reserved-final':
                reserved = set(validation)
            partitions.append({'id': f'{role}-{seed}', 'role': role, 'seed': seed,
                               'pool': 'full-training-metadata' if role == 'reserved-final' else 'training-minus-reserved-final',
                               'pool_ids': sorted(p.id for p in pool), 'train_ids': training,
                               'validation_ids': validation, 'quotas': quotas,
                               'validation_venues': {v: sum(records[i].venue == v for i in validation)
                                                     for v in sorted(config['quotas'])},
                               'train_venues': dict(sorted(Counter(records[i].venue for i in training).items()))})
    dev = partitions[1:]
    overlaps = [{'left': a['id'], 'right': b['id'],
                 'validation_id_overlap': len(set(a['validation_ids']) & set(b['validation_ids']))}
                for index, a in enumerate(dev) for b in dev[index+1:]]
    final_groups = {normalize_title(records[i].title) for i in reserved}
    for part in dev:
        used = set(part['train_ids']) | set(part['validation_ids'])
        assert not used & reserved
        assert not {normalize_title(records[i].title) for i in used} & final_groups
        assert used == set(part['pool_ids'])
        assert not set(part['train_ids']) & set(part['validation_ids'])
    excluded = [{'normalized_title': key, 'ids': [p.id for p in group],
                 'venues': dict(sorted(Counter(p.venue for p in group).items()))}
                for key, group in groups.items() if len(group) > 1 and
                any(config['quotas'].get(p.venue, 0) == 0 for p in group)]
    return {'version': 1, 'normalization': NORMALIZATION, 'unicode_version': unicodedata.unidata_version,
            'metadata_fingerprint': metadata_fingerprint(papers),
            'input_checksums': input_checksums, 'config_checksum': config_checksum,
            'config_fingerprint': fingerprint(config), 'protocol': config,
            'partitions': partitions, 'overlaps': overlaps,
            'matched_ineligible_joint_groups': excluded,
            'checks': {'final_development_id_overlap': 0, 'final_development_title_overlap': 0,
                       'groups_intact': True, 'full_complements': True}}


def replay_manifest(manifest, papers, config, input_checksums, config_checksum):
    """Reject changed sources/configuration and modified memberships; never repair."""
    if manifest != generate_manifest(papers, config, input_checksums, config_checksum):
        raise ValueError('manifest replay failed: changed input/configuration fingerprints or partition contents')
    return manifest
