"""Label-free title-retrieval folds for the rated-memory cross-attention pilot.

The index holds frozen per-item vectors plus titles for the whole supplied
population (training and test).  Fold construction is allowed to see that
population's *metadata* only: labels for the held-out query pools are never
accepted, and the support pool is restricted to the fold's own ``fit`` IDs.

Retrieval is a deterministic cosine ranking over ``fit``:

* the query's entire normalized-title group is excluded, including when the
  query itself is a training episode (no own-label shortcut);
* at most one support ID per normalized-title group is kept;
* exact score ties break on ascending lexicographic string ID.

This module imports no torch and never loads an NPZ cache.  The caller
supplies the frozen vectors once.
"""
from __future__ import annotations

import hashlib
import json
import numbers
from collections import defaultdict
from collections.abc import Mapping

import numpy as np

from ..splits import NORMALIZATION, normalize_title

__all__ = ['RetrievalIndex']

INDEX_VERSION = 1
FOLD_VERSION = 1
DEFAULT_CANDIDATE_COUNT = 32
QUERY_CHUNK = 256
_TIE_BREAK = 'id-lex-ascending'
_GROUP_EXCLUSION = 'normalized-title-group'


def _json_sha256(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True,
                         separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('ascii')).hexdigest()


def _vector_sha256(matrix):
    canonical = np.ascontiguousarray(matrix, dtype='<f4')
    digest = hashlib.sha256()
    digest.update(b'memory-retrieval-vectors-v1\0')
    digest.update(f'{canonical.shape[0]}x{canonical.shape[1]}:<f4\0'.encode('ascii'))
    digest.update(canonical.tobytes(order='C'))
    return digest.hexdigest()


def _seed(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError('seed must be an integer')
    value = int(value)
    if value < 0:
        raise ValueError('seed must be nonnegative')
    return value


def _candidate_count(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError('candidate_count must be an integer')
    value = int(value)
    if value < 1:
        raise ValueError('candidate_count must be positive')
    return value


def _id_sequence(values, name):
    if isinstance(values, (str, bytes, Mapping, set, frozenset)):
        raise ValueError(f'{name} must be an ordered sequence of IDs')
    try:
        items = list(values)
    except TypeError as exc:
        raise ValueError(f'{name} must be a sequence of IDs') from exc
    seen = set()
    cleaned = []
    for pid in items:
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError(f'{name} contains an invalid id {pid!r}')
        if pid in seen:
            raise ValueError(f'{name} contains duplicate id {pid!r}')
        seen.add(pid)
        cleaned.append(str(pid))
    return cleaned


class RetrievalIndex:
    """Frozen retrieval corpus: one title vector per supplied ID.

    ``ids``, ``titles`` and ``vectors`` must share one row order.  Vectors are
    stored as contiguous float32 and L2-normalized internally for cosine
    retrieval; the public ``vectors`` attribute keeps the unnormalized float32
    matrix that the fingerprint binds.

    ``groups`` maps a normalized title to the lexicographically sorted tuple of
    every ID in that group (the same convention as ``splits.title_groups``).
    ``groups_by_id`` is its inverse and is what a worker request's ``groups``
    mapping needs.

    ``ids`` and ``titles`` must be *ordered row-aligned sequences*.  Mappings
    are deliberately rejected: ``tuple({pid: title})`` silently yields the
    keys, which would use IDs as titles, so real duplicate-title papers would
    fall into different groups and same-title group exclusion would fail.  A
    caller holding a ``{id: title}`` mapping must pass
    ``[mapping[pid] for pid in ids]`` instead.
    """

    def __init__(self, ids, vectors, titles):
        if (isinstance(ids, (str, bytes, set, frozenset, Mapping))
                or isinstance(titles, (str, bytes, set, frozenset, Mapping))):
            raise ValueError('ids and titles must be ordered row-aligned sequences; '
                             'mappings/sets/strings are rejected')
        ids = tuple(ids)
        if not ids:
            raise ValueError('retrieval index needs at least one id')
        seen = set()
        for pid in ids:
            if not isinstance(pid, str) or not pid.strip():
                raise ValueError(f'invalid retrieval id {pid!r}')
            if pid in seen:
                raise ValueError(f'duplicate retrieval id {pid!r}')
            seen.add(pid)
        titles = tuple(titles)
        if len(titles) != len(ids):
            raise ValueError(f'title count {len(titles)} != id count {len(ids)}')
        for pid, title in zip(ids, titles):
            if not isinstance(title, str):
                raise ValueError(f'id {pid!r}: title must be a string')
        ids = tuple(str(pid) for pid in ids)
        titles = tuple(str(title) for title in titles)

        matrix = np.asarray(vectors)
        if matrix.ndim != 2 or matrix.shape[0] != len(ids) or matrix.shape[1] < 1:
            raise ValueError(f'vectors must have shape [{len(ids)}, D], got {matrix.shape}')
        if not np.issubdtype(matrix.dtype, np.floating):
            raise ValueError(f'vectors must be floating point, got {matrix.dtype}')
        matrix = np.ascontiguousarray(matrix, dtype='<f4')
        if not np.isfinite(matrix).all():
            raise ValueError('vectors contain a non-finite value')
        norms = np.linalg.norm(matrix, axis=1)
        invalid_norms = ~np.isfinite(norms) | ~(norms > 0)
        if invalid_norms.any():
            bad = [ids[i] for i in np.flatnonzero(invalid_norms)[:5]]
            raise ValueError(f'vectors must have finite nonzero norms: {bad}')

        groups = defaultdict(list)
        groups_by_id = {}
        for pid, title in zip(ids, titles):
            try:
                key = normalize_title(title)
            except ValueError as exc:
                raise ValueError(f'id {pid!r}: {exc}') from exc
            groups_by_id[pid] = key
            groups[key].append(pid)

        self.ids = ids
        self.titles = titles
        self.vectors = matrix
        self.groups = {key: tuple(sorted(members)) for key, members in sorted(groups.items())}
        self.groups_by_id = {pid: groups_by_id[pid] for pid in ids}
        self._positions = {pid: position for position, pid in enumerate(ids)}
        self._group_keys = sorted(groups)
        self._group_codes = {key: code for code, key in enumerate(self._group_keys)}
        self._row_groups = np.asarray([self._group_codes[groups_by_id[pid]] for pid in ids],
                                      dtype=np.int32)
        self._normalized = matrix / norms[:, None].astype(np.float32)
        if not np.isfinite(self._normalized).all():
            raise ValueError('normalized vectors contain a non-finite value')

        self.fingerprints = {
            'ids': _json_sha256(list(ids)),
            'titles': _json_sha256(list(titles)),
            'groups': _json_sha256([[key, list(self.groups[key])]
                                    for key in self._group_keys]),
            'vectors': _vector_sha256(matrix),
        }
        self.fingerprint = _json_sha256({
            'version': INDEX_VERSION,
            'normalization': NORMALIZATION,
            'shape': [int(matrix.shape[0]), int(matrix.shape[1])],
            'dtype': '<f4',
            **self.fingerprints,
        })

    def make_fold(self, seed, fit, inner_evaluate, evaluate, labels,
                  candidate_count=DEFAULT_CANDIDATE_COUNT):
        """Build one deterministic, label-safe fold JSON object.

        ``labels`` must cover exactly the ``fit`` IDs, with integer values in
        ``1..5``.  Labels for ``inner_evaluate``/``evaluate`` IDs are rejected;
        those pools are query-only.  The returned ``neighbors`` maps every
        query ID (``fit`` then ``inner_evaluate`` then ``evaluate``, in the
        caller's order) to its ranked support candidates drawn only from
        ``fit``.  ``digest`` binds the index content, seed, pool membership,
        fit labels and the emitted neighbor lists.
        """
        seed = _seed(seed)
        candidate_count = _candidate_count(candidate_count)
        fit_ids = _id_sequence(fit, 'fit')
        inner_ids = _id_sequence(inner_evaluate, 'inner_evaluate')
        evaluate_ids = _id_sequence(evaluate, 'evaluate')
        if not fit_ids:
            raise ValueError('fit must contain at least one labelled id')

        for name, pool in (('fit', fit_ids), ('inner_evaluate', inner_ids),
                           ('evaluate', evaluate_ids)):
            unknown = [pid for pid in pool if pid not in self._positions]
            if unknown:
                raise ValueError(f'{name} contains ids absent from the retrieval index: '
                                 f'{unknown[:5]}')

        fit_set, inner_set, evaluate_set = set(fit_ids), set(inner_ids), set(evaluate_ids)
        for left_name, left, right_name, right in (
                ('fit', fit_set, 'inner_evaluate', inner_set),
                ('fit', fit_set, 'evaluate', evaluate_set),
                ('inner_evaluate', inner_set, 'evaluate', evaluate_set)):
            overlap = sorted(left & right)
            if overlap:
                raise ValueError(f'{left_name}/{right_name} overlap: {overlap[:5]}')

        if not isinstance(labels, Mapping):
            raise ValueError('labels must be a mapping of fit ids to ratings')
        label_ids = list(labels)
        for pid in label_ids:
            if not isinstance(pid, str):
                raise ValueError(f'label key must be a string id, got {pid!r}')
        unknown = [pid for pid in label_ids if pid not in self._positions]
        if unknown:
            raise ValueError(f'labels reference ids absent from the retrieval index: '
                             f'{sorted(unknown)[:5]}')
        foreign = sorted(set(label_ids) - fit_set)
        if foreign:
            held_out = (inner_set | evaluate_set) & set(foreign)
            if held_out:
                raise ValueError('labels for held-out evaluation ids are not allowed: '
                                 f'{sorted(held_out)[:5]}')
            raise ValueError(f'labels outside fit ids are not allowed: {foreign[:5]}')
        missing = [pid for pid in fit_ids if pid not in labels]
        if missing:
            raise ValueError(f'labels must cover every fit id; missing: {missing[:5]}')

        label_map = {}
        for pid in fit_ids:
            value = labels[pid]
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                raise ValueError(f'label for {pid!r} must be an integer')
            value = int(value)
            if value not in range(1, 6):
                raise ValueError(f'label for {pid!r} outside [1,5]')
            label_map[pid] = value

        query_ids = fit_ids + inner_ids + evaluate_ids
        neighbors = self._retrieve(query_ids, fit_ids, candidate_count)

        digest = _json_sha256({
            'version': FOLD_VERSION,
            'index': self.fingerprint,
            'retrieval': {
                'metric': 'cosine',
                'candidate_count': candidate_count,
                'group_exclusion': _GROUP_EXCLUSION,
                'unique_groups': True,
                'tie_break': _TIE_BREAK,
            },
            'seed': seed,
            'fit': fit_ids,
            'inner_evaluate': inner_ids,
            'evaluate': evaluate_ids,
            'labels': label_map,
            'neighbors': neighbors,
        })
        return {
            'seed': seed,
            'fit': list(fit_ids),
            'inner_evaluate': list(inner_ids),
            'evaluate': list(evaluate_ids),
            'labels': label_map,
            'neighbors': neighbors,
            'digest': digest,
        }

    def _retrieve(self, query_ids, fit_ids, candidate_count):
        fit_order = sorted(fit_ids)
        fit_positions = np.asarray([self._positions[pid] for pid in fit_order], dtype=np.int64)
        fit_codes = self._row_groups[fit_positions]
        fit_matrix = self._normalized[fit_positions]

        neighbors = {}
        for start in range(0, len(query_ids), QUERY_CHUNK):
            block = query_ids[start:start + QUERY_CHUNK]
            query_positions = np.asarray([self._positions[pid] for pid in block],
                                         dtype=np.int64)
            query_groups = self._row_groups[query_positions]
            scores = self._normalized[query_positions] @ fit_matrix.T
            # Exclude the query's whole normalized-title group before ranking.
            scores = np.where(query_groups[:, None] == fit_codes[None, :],
                              np.float32(-np.inf), scores)
            # fit_order is lexicographic, so a stable sort breaks exact score
            # ties on ascending string ID as required.
            order = np.argsort(-scores, axis=1, kind='stable')
            for row, pid in enumerate(block):
                chosen = []
                used_groups = set()
                for column in order[row]:
                    score = scores[row, column]
                    if not np.isfinite(score):
                        continue
                    code = int(fit_codes[column])
                    if code in used_groups:
                        continue
                    used_groups.add(code)
                    chosen.append(fit_order[column])
                    if len(chosen) >= candidate_count:
                        break
                neighbors[pid] = chosen
        return neighbors
