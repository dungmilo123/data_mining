"""Pure slate-decoder contracts shared by the dispatcher and GPU worker.

A *slate* is an ordered selection of unique paper IDs.  Its only scoring
semantics are the repository's canonical metric: the first selected row gets
the highest priority, the last selected row priority ``1`` and every unselected
row priority ``0``.  There is no fixed selection fraction, minimum count or
fallback; whatever the decoder emits (including the empty slate) is measured
exactly.

Training-only teacher plans are derived from the *fitting episode's* own true
grades.  They are never deployment predictions, calibration data or model
inputs for held-out rows.  The same canonical metric scores every teacher
prefix so teacher and evaluation cannot drift apart.

Episode sampling is a metadata-only, deterministic plan over the fitting pool.
Whole normalized-title groups are sampled without replacement, one fitting row
per group; a group's representative row is its lexicographically smallest ID,
so a group spanning venues contributes exactly one deterministic venue bucket.
The four-episode cycle alternates a scaled test-like venue quota and a uniform
draw over every fitting group (which keeps an otherwise zero-quota venue in
training).

Only standard-library imports live here.  No torch, NumPy or CSV access, and
no second scorer: every reward/evaluation call goes through
``reading_priority.metric.evaluate``.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from .. import metric
from . import protocol

__all__ = [
    'BASE_SIZE',
    'DEFAULT_SIZES',
    'EPISODES',
    'MIX_CYCLE',
    'MIX_VENUES',
    'cached_result',
    'canonical_evaluation',
    'canonical_reward',
    'group_representatives',
    'load_cached',
    'oracle_indices',
    'sample_episodes',
    'slate_priorities',
    'venue_quotas',
]

BASE_SIZE = 298
DEFAULT_SIZES = (298, 596)
EPISODES = 8
MIX_CYCLE = 4
MIX_VENUES = tuple(sorted(protocol.QUOTAS))


def _identities(values, name):
    """Validate a non-empty ordered list of unique non-empty string IDs."""
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f'{name} must be a sequence of string IDs')
    ordered = []
    seen = set()
    for identity in values:
        if not isinstance(identity, str) or not identity:
            raise ValueError(f'{name} must contain non-empty string IDs, '
                             f'got {identity!r}')
        if identity in seen:
            raise ValueError(f'{name} contains duplicate ID {identity!r}')
        seen.add(identity)
        ordered.append(identity)
    if not ordered:
        raise ValueError(f'{name} must not be empty')
    return ordered


def _slate(values, name='slate'):
    """Validate an ordered, duplicate-free list of string IDs (possibly empty)."""
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f'{name} must be a sequence of string IDs')
    ordered = []
    seen = set()
    for identity in values:
        if not isinstance(identity, str) or not identity:
            raise ValueError(f'{name} must contain non-empty string IDs, '
                             f'got {identity!r}')
        if identity in seen:
            raise ValueError(f'{name} contains duplicate ID {identity!r}')
        seen.add(identity)
        ordered.append(identity)
    return ordered


def _labels(ids, labels):
    """Validate exact grade coverage: same ID set, integer grades 1..5."""
    if not isinstance(labels, Mapping):
        raise ValueError('labels must be a mapping of ID -> integer grade')
    missing = sorted(set(ids) - set(labels))
    extra = sorted(repr(value) for value in set(labels) - set(ids))
    if missing or extra:
        raise ValueError(f'labels must cover exactly the scored IDs '
                         f'(missing={missing[:3]}, extra={extra[:3]})')
    truth = []
    for identity in ids:
        grade = labels[identity]
        if type(grade) is not int or not 1 <= grade <= 5:
            raise ValueError(f'label for {identity!r} must be an integer in 1..5, '
                             f'got {grade!r}')
        truth.append((identity, grade))
    return truth


def slate_priorities(ids, slate):
    """Canonical priorities for one ordered slate over ``ids``.

    The first selected ID receives ``len(slate)``, the last ``1`` and every
    unselected ID ``0``.  Positive priorities are therefore unique and their
    ranking is the decoder's chosen order.  No fraction/count policy exists.
    """
    ids = _identities(ids, 'ids')
    slate = _slate(slate, 'slate')
    members = set(ids)
    unknown = [identity for identity in slate if identity not in members]
    if unknown:
        raise ValueError(f'slate contains IDs outside the scored pool: {unknown[:3]}')
    priorities = {identity: 0.0 for identity in ids}
    total = len(slate)
    for rank, identity in enumerate(slate):
        priorities[identity] = float(total - rank)
    return priorities


def canonical_evaluation(ids, labels, slate):
    """Score one slate with the single canonical metric.

    ``labels`` must cover exactly ``ids`` with integer grades 1..5 (normally a
    fitting episode's own grades or held-out scoring labels).  Returns the
    immutable ``reading_priority.metric.Evaluation``; no second scorer exists.
    """
    ids = _identities(ids, 'ids')
    truth = _labels(ids, labels)
    priorities = slate_priorities(ids, slate)
    return metric.evaluate(truth, list(priorities.items()))


def canonical_reward(ids, labels, slate):
    """Exact canonical score of one slate (0 when the slate is empty)."""
    return canonical_evaluation(ids, labels, slate).score


def oracle_indices(ids, labels):
    """Training-only best true-grade prefix as original-input row indices.

    Sort grades descending, ties by lexicographic string ID, and score every
    prefix including empty with the canonical metric. The earliest best count
    wins. Returned indices address ``ids`` exactly, not an implicit reordered
    array; callers must never use this teacher on held-out labels.
    """
    ids = _identities(ids, 'ids')
    _labels(ids, labels)
    order = sorted(ids, key=lambda identity: (-labels[identity], identity))
    best_key = None
    best_count = 0
    for count in range(len(order) + 1):
        score = canonical_reward(ids, labels, order[:count])
        key = (score, -count)
        if best_key is None or key > best_key:
            best_key, best_count = key, count
    positions = {identity: position for position, identity in enumerate(ids)}
    return [positions[identity] for identity in order[:best_count]]


def group_representatives(ids, groups):
    """Map each normalized-title group to its lexicographically smallest ID."""
    ids = _identities(ids, 'ids')
    if not isinstance(groups, Mapping):
        raise ValueError('groups must be a mapping of ID -> normalized title')
    representatives = {}
    for identity in sorted(ids):
        title = groups.get(identity)
        if not isinstance(title, str) or not title:
            raise ValueError(f'groups[{identity!r}] must be a non-empty '
                             'normalized title')
        representatives.setdefault(title, identity)
    return representatives


def venue_quotas(size):
    """Largest-remainder scaling of the fixed test-like venue mix.

    ``protocol.QUOTAS`` sums to ``BASE_SIZE`` (298).  For a general episode size
    the quoted counts are scaled by ``size/BASE_SIZE`` with exact integer
    largest-remainder apportionment; remainder ties break by venue name so the
    result is process-independent.
    """
    if type(size) is not int or size < 1:
        raise ValueError(f'size must be a positive integer, got {size!r}')
    floors = {}
    remainders = {}
    for venue in MIX_VENUES:
        scaled = protocol.QUOTAS[venue] * size
        floors[venue] = scaled // BASE_SIZE
        remainders[venue] = scaled % BASE_SIZE
    remaining = size - sum(floors.values())
    order = sorted(MIX_VENUES, key=lambda venue: (-remainders[venue], venue))
    if not 0 <= remaining <= len(order):
        raise AssertionError('largest-remainder apportionment is inconsistent')
    for venue in order[:remaining]:
        floors[venue] += 1
    if sum(floors.values()) != size:
        raise AssertionError('venue quotas must sum to the episode size')
    return floors


def sample_episodes(ids, groups, venues, *, episodes=EPISODES,
                    sizes=DEFAULT_SIZES, seed=0):
    """Deterministic fitting-episode plan: unique title groups, one row each.

    ``ids`` is the fold's fitting pool, ``groups`` maps every fitting ID to its
    canonical normalized title and ``venues`` maps it to its metadata venue.
    Each episode contains ``sizes[episode % len(sizes)]`` distinct groups.
    Episodes whose index modulo four is 0/1 use :func:`venue_quotas`; the other
    two draw uniformly from every fitting group so zero-quota venues still
    train.  A venue/group pool too small for the requested size raises instead
    of silently shrinking the episode or borrowing held-out rows.
    """
    ids = _identities(ids, 'ids')
    if not isinstance(venues, Mapping):
        raise ValueError('venues must be a mapping of ID -> venue')
    if type(episodes) is not int or episodes < 1:
        raise ValueError(f'episodes must be a positive integer, got {episodes!r}')
    if not isinstance(sizes, Sequence) or isinstance(sizes, (str, bytes)) or not sizes:
        raise ValueError('sizes must be a non-empty sequence of positive integers')
    sizes = tuple(sizes)
    for size in sizes:
        if type(size) is not int or size < 1:
            raise ValueError(f'every episode size must be a positive integer, '
                             f'got {size!r}')
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f'seed must be an integer, got {seed!r}')

    representatives = group_representatives(ids, groups)
    representative_venue = {}
    for title, identity in representatives.items():
        venue = venues.get(identity)
        if not isinstance(venue, str) or not venue:
            raise ValueError(f'venues[{identity!r}] must be a non-empty venue')
        representative_venue[title] = venue

    by_venue = defaultdict(list)
    for title in sorted(representatives):
        by_venue[representative_venue[title]].append(representatives[title])
    pool = [representatives[title] for title in sorted(representatives)]

    plan = []
    generator = random.Random(seed)
    for episode in range(episodes):
        size = sizes[episode % len(sizes)]
        if episode % MIX_CYCLE < 2:
            quotas = venue_quotas(size)
            chosen = []
            for venue in sorted(quotas):
                need = quotas[venue]
                if not need:
                    continue
                bucket = sorted(by_venue.get(venue, ()))
                if len(bucket) < need:
                    raise ValueError(
                        f'episode {episode} venue {venue!r} needs {need} distinct '
                        f'title groups, only {len(bucket)} fitting groups available')
                chosen.extend(generator.sample(bucket, need))
            generator.shuffle(chosen)
        else:
            if len(pool) < size:
                raise ValueError(
                    f'episode {episode} needs {size} distinct fitting title '
                    f'groups, only {len(pool)} available')
            chosen = generator.sample(pool, size)
        plan.append(chosen)
    return plan


def _cached_blocks(row, fold, position):
    for key, pool in (('inner', fold['inner_evaluate']),
                      ('outer', fold['evaluate'])):
        block = row.get(key)
        if not isinstance(block, dict):
            raise ValueError(f'cached epoch {position} is missing the {key} block')
        forbidden = sorted({'gain', 'prob', 'auc'} & {name.lower()
                                                     for name in block})
        if forbidden:
            raise ValueError(
                f'cached {key} block {position} carries forbidden forecast '
                f'fields {forbidden}; slates are the only output')
        expected = list(pool)
        if block.get('ids') != expected:
            return False
        slate = block.get('slate')
        if not isinstance(slate, list):
            raise ValueError(f'cached {key} block {position} slate must be a list')
        members = set(expected)
        seen = set()
        for identity in slate:
            if not isinstance(identity, str) or not identity:
                raise ValueError(f'cached {key} block {position} contains an '
                                 'invalid slate ID')
            if identity in seen:
                raise ValueError(f'cached {key} block {position} repeats '
                                 f'slate ID {identity!r}')
            if identity not in members:
                raise ValueError(f'cached {key} block {position} slate ID '
                                 f'{identity!r} is outside the pool')
            seen.add(identity)
    return True


def cached_result(payload, fold, source, epochs):
    """Validate one worker fold cache; return it or ``None`` when stale.

    Identity mismatches (source, fold digest - which binds the ordered pools,
    fit-only labels and NPZ SHA-256 - or seed), an epoch budget/sequence
    mismatch and a pool ID mismatch are stale and return ``None`` so the
    dispatcher retrains.  Output that violates the decoding contract
    (fabricated gain/prob/AUC fields, a non-subset or non-unique slate,
    malformed blocks) raises instead of being silently accepted or retrained.
    """
    if not isinstance(payload, dict):
        raise ValueError('cached fold payload must be an object')
    if type(epochs) is not int or epochs < 1:
        raise ValueError(f'epochs must be a positive integer, got {epochs!r}')
    if (payload.get('seed') != fold.get('seed')
            or payload.get('digest') != fold.get('digest')
            or payload.get('source') != source):
        return None
    rows = payload.get('epochs')
    if not isinstance(rows, list):
        raise ValueError('cached fold epochs must be a list')
    if [row.get('epoch') if isinstance(row, dict) else None for row in rows] != \
            list(range(1, epochs + 1)):
        return None
    for position, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f'cached epoch {position} must be an object')
        forbidden = sorted({'gain', 'prob', 'auc'} & {name.lower()
                                                     for name in row})
        if forbidden:
            raise ValueError(
                f'cached epoch {position} carries forbidden forecast fields '
                f'{forbidden}; slates are the only output')
        if not _cached_blocks(row, fold, position):
            return None
    if 'wall_seconds' in payload:
        wall = payload['wall_seconds']
        if isinstance(wall, bool) or not isinstance(wall, (int, float)) \
                or not wall >= 0:
            raise ValueError('cached wall_seconds must be a nonnegative number')
    return payload


def load_cached(directory, fold, source, epochs):
    """Read ``fold-<seed>.json`` and return its validated payload or ``None``."""
    if not isinstance(fold, dict) or 'seed' not in fold:
        raise ValueError('fold must be an object carrying a seed')
    path = Path(directory) / f"fold-{fold['seed']}.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding='utf-8'))
    return cached_result(payload, fold, source, epochs)
