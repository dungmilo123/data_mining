"""Label-free inductive typed paper graph folds for the goal search.

The index is a population of papers with frozen dense title vectors plus
public metadata (venue, year, authors, published OpenAlex topics/keywords and
OpenAlex references).  It deliberately has **no label argument**: labels enter
only ``GraphIndex.make_fold``, must cover exactly the fold's fitting IDs, and
are returned in the fold JSON rather than stored in the NPZ arrays.

What ``make_fold`` emits
------------------------
For one fold it builds:

* node features from the frozen dense blocks (per-row L2, concatenated and
  scaled by ``1/sqrt(blocks)``) plus a venue one-hot and a standardized year.
  Venue vocabulary, year mean and year standard deviation are computed from
  **fitting rows only**; inner/outer query rows are transformed with those fit
  statistics.  A zero standard deviation uses ``1``.
* four typed relations (``semantic`` BGE cosine, ``authors`` full-name
  presence TF-IDF, ``aboutness`` published topic/keyword confidence cosine and
  ``coupling`` reference-ID TF-IDF).  Lexical vocabularies/IDFs fit the fold's
  fitting rows only; an empty/missing relation is an all-zero message, never
  fabricated values.
* deterministic top-``neighbors`` edges into the fitting pool.  Every query
  (fitting rows included) excludes its whole normalized-title group, keeps one
  support per normalized-title group, drops non-positive weights, ranks by
  ``(-weight, lexicographic string ID)`` and renormalizes retained weights to
  sum to 1 per relation.  Padding uses index 0 with weight 0.

The per-fold NPZ is written with a deterministic ZIP layout and an atomic
rename, so identical inputs produce identical bytes and the fold digest can
bind the array SHA-256.

Labels and leakage
------------------
There is no query-to-query edge and no query feature backflow: candidate
support is always a fitting ID.  The worker additionally masks every fitting
label group that shares a training target's title group before recomputing
multi-hop states; this module's job is to never hand it a held-out label, a
query support or an own-group shortcut.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import numbers
import os
import re
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ..abstract_enrichment.matching import split_authors
from ..splits import NORMALIZATION, normalize_title
from . import features, protocol, runner

__all__ = ['GraphIndex', 'load_index']

INDEX_VERSION = 1
FOLD_VERSION = 1
NPZ_VERSION = 1
DENSE_BLOCKS = ('bge', 'qwen', 'specter')
RELATIONS = ('semantic', 'authors', 'aboutness', 'coupling')
METADATA_COLUMNS = ('venue-onehot', 'year-standardized')
MAX_NEIGHBORS = 32
DEFAULT_NEIGHBORS = MAX_NEIGHBORS
ABOUTNESS_PATH = features.ROOT / 'artifacts' / 'goal3' / 'openalex-aboutness.json'
REFERENCES_PATH = features.ROOT / 'artifacts' / 'goal3' / 'references.json'
_WORK_ID = re.compile(r'W[0-9]+\Z')


# --- small deterministic helpers ------------------------------------------

def _json_sha256(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True,
                         separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('ascii')).hexdigest()


def _vector_sha256(matrix):
    canonical = np.ascontiguousarray(matrix, dtype='<f4')
    digest = hashlib.sha256()
    digest.update(b'inductive-typed-paper-graph-vectors-v1\0')
    digest.update(f'{canonical.shape[0]}x{canonical.shape[1]}:<f4\0'.encode('ascii'))
    digest.update(canonical.tobytes(order='C'))
    return digest.hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _relative(path):
    path = Path(path)
    try:
        return str(path.relative_to(features.ROOT))
    except ValueError:
        return str(path)


def _seed(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError('seed must be an integer')
    value = int(value)
    if value < 0:
        raise ValueError('seed must be nonnegative')
    return value


def _neighbor_count(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError('neighbors must be an integer')
    value = int(value)
    if not 1 <= value <= MAX_NEIGHBORS:
        raise ValueError(f'neighbors must be in [1, {MAX_NEIGHBORS}]')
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
        cleaned.append(pid)
    return cleaned


def _title_sequence(values, ids):
    if isinstance(values, (str, bytes, Mapping, set, frozenset)):
        raise ValueError('titles must be an ordered row-aligned sequence')
    try:
        items = list(values)
    except TypeError as exc:
        raise ValueError('titles must be a sequence of strings') from exc
    if len(items) != len(ids):
        raise ValueError(f'title count {len(items)} != id count {len(ids)}')
    cleaned = []
    for pid, title in zip(ids, items):
        if not isinstance(title, str):
            raise ValueError(f'id {pid!r}: title must be a string')
        cleaned.append(title)
    return cleaned


def _mapping(value, name, ids):
    if not isinstance(value, Mapping):
        raise ValueError(f'{name} must be a mapping of id -> value')
    for pid in value:
        if not isinstance(pid, str):
            raise ValueError(f'{name} keys must be string ids, got {pid!r}')
    wanted = set(ids)
    missing = [pid for pid in ids if pid not in value]
    if missing:
        raise ValueError(f'{name} is missing ids: {missing[:5]}')
    extra = sorted(pid for pid in value if pid not in wanted)
    if extra:
        raise ValueError(f'{name} contains ids outside the index: {extra[:5]}')
    return {pid: value[pid] for pid in ids}


def _matrix(value, name, rows):
    matrix = np.asarray(value)
    if matrix.ndim != 2 or matrix.shape[0] != rows or matrix.shape[1] < 1:
        raise ValueError(f'{name} must have shape [{rows}, D], got {matrix.shape}')
    if not np.issubdtype(matrix.dtype, np.floating):
        raise ValueError(f'{name} must be floating point, got {matrix.dtype}')
    matrix = np.ascontiguousarray(matrix, dtype='<f4')
    if not np.isfinite(matrix).all():
        raise ValueError(f'{name} contains a non-finite value')
    norms = np.linalg.norm(matrix, axis=1)
    invalid = ~np.isfinite(norms) | ~(norms > 0)
    if invalid.any():
        raise ValueError(f'{name} rows must have finite nonzero L2 norms; '
                         f'bad rows {np.flatnonzero(invalid)[:5].tolist()}')
    return matrix


def _year_mapping(value, ids):
    mapping = _mapping(value, 'year', ids)
    cleaned = {}
    for pid in ids:
        year = mapping[pid]
        if isinstance(year, bool) or not isinstance(year, numbers.Integral):
            raise ValueError(f'year for {pid!r} must be an integer')
        cleaned[pid] = int(year)
    return cleaned


def _venue_mapping(value, ids):
    mapping = _mapping(value, 'venue', ids)
    cleaned = {}
    for pid in ids:
        venue = mapping[pid]
        if not isinstance(venue, str):
            raise ValueError(f'venue for {pid!r} must be a string')
        cleaned[pid] = venue
    return cleaned


def _authors_mapping(value, ids):
    mapping = _mapping(value, 'authors', ids)
    cleaned = {}
    for pid in ids:
        authors = mapping[pid]
        if not isinstance(authors, str):
            raise ValueError(f'authors for {pid!r} must be a string')
        cleaned[pid] = authors
    return cleaned


def _aboutness_mapping(value, ids):
    mapping = _mapping(value, 'aboutness', ids)
    cleaned = {}
    for pid in ids:
        row = mapping[pid]
        if not isinstance(row, Mapping):
            raise ValueError(f'aboutness for {pid!r} must be an identifier -> confidence '
                             'mapping')
        features_row = {}
        for identifier, confidence in row.items():
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError(f'aboutness for {pid!r} has an invalid identifier '
                                 f'{identifier!r}')
            if isinstance(confidence, bool) or not isinstance(confidence, numbers.Real):
                raise ValueError(f'aboutness confidence for {pid!r}/{identifier!r} '
                                 'must be a number')
            confidence = float(confidence)
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError(f'aboutness confidence for {pid!r}/{identifier!r} '
                                 'outside [0, 1]')
            features_row[identifier] = confidence
        cleaned[pid] = features_row
    return cleaned


def _references_mapping(value, ids):
    mapping = _mapping(value, 'references', ids)
    cleaned = {}
    for pid in ids:
        row = mapping[pid]
        if isinstance(row, (str, bytes, Mapping, set, frozenset)):
            raise ValueError(f'references for {pid!r} must be an ordered sequence '
                             'of work ids')
        try:
            items = list(row)
        except TypeError as exc:
            raise ValueError(f'references for {pid!r} must be a sequence') from exc
        seen = set()
        references = []
        for reference in items:
            if not isinstance(reference, str) or not _WORK_ID.fullmatch(reference):
                raise ValueError(f'references for {pid!r} contain an invalid work id '
                                 f'{reference!r}')
            if reference in seen:
                raise ValueError(f'references for {pid!r} repeat {reference!r}')
            seen.add(reference)
            references.append(reference)
        cleaned[pid] = references
    return cleaned


# --- source validation (published OpenAlex metadata) ----------------------

def _source_titles(payload, name):
    if not isinstance(payload, Mapping):
        raise ValueError(f'{name}: source payload must be a JSON object')
    rows = payload.get('queries')
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError(f'{name}: source payload must contain an ordered queries list')
    titles = {}
    for position, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f'{name}: queries[{position}] must be an object')
        pid = row.get('id')
        title = row.get('title')
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError(f'{name}: queries[{position}] has an invalid id')
        if not isinstance(title, str):
            raise ValueError(f'{name}: query {pid!r} has a non-string title')
        if pid in titles:
            raise ValueError(f'{name}: duplicate source query id {pid!r}')
        titles[pid] = title
    return titles


def _validate_sources(aboutness, references, ids, titles):
    """Return source values for exactly ``ids`` after identity checks.

    A source query whose recorded ID is absent, or whose recorded title text
    differs from the current dataset title, is stale and rejected.  The value
    mappings must likewise cover every current ID (an empty dict/list is the
    legitimate zero-message value for a covered paper).
    """
    aboutness_titles = _source_titles(aboutness, 'openalex-aboutness')
    reference_titles = _source_titles(references, 'references')
    ids = tuple(ids)
    titles = tuple(titles)
    if not ids:
        raise ValueError('source validation needs at least one current id')
    if len(ids) != len(titles):
        raise ValueError(f'current id count {len(ids)} != title count {len(titles)}')
    aboutness_values = aboutness.get('topics-keywords')
    reference_values = references.get('references')
    if not isinstance(aboutness_values, Mapping):
        raise ValueError('openalex-aboutness: topics-keywords must be a mapping')
    if not isinstance(reference_values, Mapping):
        raise ValueError('references: references must be a mapping')

    aboutness_rows = {}
    reference_rows = {}
    for pid, title in zip(ids, titles):
        for name, source_titles in (('openalex-aboutness', aboutness_titles),
                                    ('references', reference_titles)):
            if pid not in source_titles:
                raise ValueError(f'{name}: stale source, current id {pid!r} missing')
            if source_titles[pid] != title:
                raise ValueError(f'{name}: stale source title for {pid!r}')
        for name, values in (('openalex-aboutness', aboutness_values),
                             ('references', reference_values)):
            if pid not in values:
                raise ValueError(f'{name}: stale source value for current id {pid!r}')
        aboutness_rows[pid] = aboutness_values[pid]
        reference_rows[pid] = reference_values[pid]
    return aboutness_rows, reference_rows


class GraphIndex:
    """Frozen label-free paper graph population.

    ``ids`` and ``titles`` are ordered row-aligned sequences.  ``dense`` maps a
    block name to a float matrix with one row per ID; ``bge``, ``qwen`` and
    ``specter`` are required and are the only blocks used for node content.
    ``venue``, ``year``, ``authors``, ``aboutness`` and ``references`` map every
    ID to its value.  Passing a ``{id: title}`` mapping as ``titles`` is
    rejected for the same reason as :class:`RetrievalIndex`: it would silently
    use IDs as titles and break own-title-group exclusion.
    """

    def __init__(self, ids, dense, titles, venue, year, authors, aboutness,
                 references, provenance=None, metadata_scale=0.3):
        ids = _id_sequence(ids, 'ids')
        if not ids:
            raise ValueError('graph index needs at least one id')
        titles = _title_sequence(titles, ids)

        if not isinstance(dense, Mapping):
            raise ValueError('dense must be a mapping of block name -> matrix')
        for name in dense:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f'invalid dense block name {name!r}')
        missing = [name for name in DENSE_BLOCKS if name not in dense]
        if missing:
            raise ValueError(f'dense is missing required blocks {missing}')
        blocks = {}
        for name in list(DENSE_BLOCKS) + sorted(set(dense) - set(DENSE_BLOCKS)):
            blocks[name] = _matrix(dense[name], f'dense[{name!r}]', len(ids))

        venue = _venue_mapping(venue, ids)
        year = _year_mapping(year, ids)
        authors = _authors_mapping(authors, ids)
        aboutness = _aboutness_mapping(aboutness, ids)
        references = _references_mapping(references, ids)

        if isinstance(metadata_scale, bool) or not isinstance(metadata_scale, numbers.Real):
            raise ValueError('metadata_scale must be a finite nonnegative number')
        metadata_scale = float(metadata_scale)
        if not math.isfinite(metadata_scale) or metadata_scale < 0.0:
            raise ValueError('metadata_scale must be a finite nonnegative number')

        if provenance is None:
            provenance = {}
        if not isinstance(provenance, Mapping):
            raise ValueError('provenance must be a JSON-serializable mapping')
        try:
            json.dumps(provenance, sort_keys=True, ensure_ascii=True,
                       separators=(',', ':'), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'provenance is not JSON-serializable: {exc}') from exc
        provenance = json.loads(json.dumps(provenance, sort_keys=True,
                                          ensure_ascii=True, allow_nan=False))

        groups = defaultdict(list)
        groups_by_id = {}
        for pid, title in zip(ids, titles):
            try:
                key = normalize_title(title)
            except ValueError as exc:
                raise ValueError(f'id {pid!r}: {exc}') from exc
            groups_by_id[pid] = key
            groups[key].append(pid)

        self.ids = tuple(ids)
        self.titles = tuple(titles)
        self.dense = blocks
        self.venue = venue
        self.year = year
        self.authors = authors
        self.aboutness = aboutness
        self.references = references
        self.metadata_scale = metadata_scale
        self.provenance = provenance
        self.groups = {key: tuple(sorted(members))
                       for key, members in sorted(groups.items())}
        self.groups_by_id = {pid: groups_by_id[pid] for pid in ids}
        self._positions = {pid: position for position, pid in enumerate(ids)}
        self._group_keys = tuple(sorted(self.groups))
        self._group_codes = {key: code for code, key in enumerate(self._group_keys)}
        self._row_groups = np.asarray(
            [self._group_codes[groups_by_id[pid]] for pid in ids], dtype=np.int64)

        self.fingerprints = {
            'ids': _json_sha256(list(ids)),
            'titles': _json_sha256(list(titles)),
            'groups': _json_sha256([[key, list(self.groups[key])]
                                    for key in self._group_keys]),
            'dense': {name: _vector_sha256(blocks[name]) for name in sorted(blocks)},
            'venue': _json_sha256([venue[pid] for pid in ids]),
            'year': _json_sha256([year[pid] for pid in ids]),
            'authors': _json_sha256([authors[pid] for pid in ids]),
            'aboutness': _json_sha256([[pid, sorted(aboutness[pid].items())]
                                       for pid in ids]),
            'references': _json_sha256([[pid, references[pid]] for pid in ids]),
            'provenance': _json_sha256(provenance),
        }
        self.fingerprint = _json_sha256({
            'version': INDEX_VERSION,
            'normalization': NORMALIZATION,
            'metadata_scale': metadata_scale,
            'blocks': list(blocks),
            **self.fingerprints,
        })

    # -- fold construction --------------------------------------------------

    def make_fold(self, seed, fit, inner_evaluate, evaluate, labels, array_path, *,
                  neighbors=DEFAULT_NEIGHBORS):
        """Build one deterministic, label-safe typed-graph fold.

        ``labels`` must cover exactly ``fit`` with integer ratings in ``1..5``.
        Held-out pools are query-only; their labels are rejected.  All three
        pools must be ID-disjoint and normalized-title-group disjoint.  The
        per-fold NPZ is written atomically to ``array_path`` and the returned
        fold JSON carries that absolute path and the NPZ file SHA-256; the
        worker consumes it without translation.
        """
        seed = _seed(seed)
        neighbors = _neighbor_count(neighbors)
        fit_ids = _id_sequence(fit, 'fit')
        inner_ids = _id_sequence(inner_evaluate, 'inner_evaluate')
        evaluate_ids = _id_sequence(evaluate, 'evaluate')
        if not fit_ids:
            raise ValueError('fit must contain at least one labelled id')
        if not evaluate_ids:
            raise ValueError('evaluate must contain at least one id')

        pools = (('fit', fit_ids), ('inner_evaluate', inner_ids),
                 ('evaluate', evaluate_ids))
        for name, pool in pools:
            unknown = [pid for pid in pool if pid not in self._positions]
            if unknown:
                raise ValueError(f'{name} contains ids absent from the graph index: '
                                 f'{unknown[:5]}')

        sets = {name: set(pool) for name, pool in pools}
        for left, right in (('fit', 'inner_evaluate'), ('fit', 'evaluate'),
                            ('inner_evaluate', 'evaluate')):
            overlap = sorted(sets[left] & sets[right])
            if overlap:
                raise ValueError(f'{left}/{right} overlap: {overlap[:5]}')
        groups = {name: {self.groups_by_id[pid] for pid in pool}
                  for name, pool in pools}
        for left, right in (('fit', 'inner_evaluate'), ('fit', 'evaluate'),
                            ('inner_evaluate', 'evaluate')):
            shared = sorted(groups[left] & groups[right])
            if shared:
                raise ValueError(f'{left}/{right} normalized-title-group overlap: '
                                 f'{shared[:5]}')

        label_map = self._validate_labels(labels, fit_ids, sets)

        features_fit, transform = self._node_features(fit_ids)
        features_inner, _ = self._node_features(inner_ids, transform)
        features_outer, _ = self._node_features(evaluate_ids, transform)
        dimension = int(features_fit.shape[1])

        pool_ids = fit_ids + inner_ids + evaluate_ids
        n_fit, n_inner, n_outer = len(fit_ids), len(inner_ids), len(evaluate_ids)
        shape = (len(RELATIONS), neighbors)
        fit_neighbors = np.zeros((n_fit,) + shape, dtype=np.int64)
        inner_neighbors = np.zeros((n_inner,) + shape, dtype=np.int64)
        outer_neighbors = np.zeros((n_outer,) + shape, dtype=np.int64)
        fit_weights = np.zeros((n_fit,) + shape, dtype=np.float32)
        inner_weights = np.zeros((n_inner,) + shape, dtype=np.float32)
        outer_weights = np.zeros((n_outer,) + shape, dtype=np.float32)

        fit_group_ids = self._fit_group_ids(fit_ids)
        for relation_index, relation in enumerate(RELATIONS):
            scores = self._relation_scores(relation, fit_ids, pool_ids)
            edge_ids, edge_weights = self._rank_edges(
                scores, fit_ids, pool_ids, neighbors)
            fit_neighbors[:, relation_index, :] = edge_ids[:n_fit]
            inner_neighbors[:, relation_index, :] = edge_ids[n_fit:n_fit + n_inner]
            outer_neighbors[:, relation_index, :] = edge_ids[n_fit + n_inner:]
            fit_weights[:, relation_index, :] = edge_weights[:n_fit]
            inner_weights[:, relation_index, :] = edge_weights[n_fit:n_fit + n_inner]
            outer_weights[:, relation_index, :] = edge_weights[n_fit + n_inner:]

        metadata = {
            'version': NPZ_VERSION,
            'seed': seed,
            'relations': list(RELATIONS),
            'neighbors': neighbors,
            'fit': list(fit_ids),
            'inner_evaluate': list(inner_ids),
            'evaluate': list(evaluate_ids),
            'normalization': NORMALIZATION,
            'features': transform,
            'ranking': {
                'group_exclusion': 'normalized-title-group',
                'unique_groups': True,
                'positive_weights': True,
                'ordering': '-weight,id-lex-ascending',
                'weight_normalization': 'sum1-per-relation',
                'padding': {'index': 0, 'weight': 0.0},
            },
            'group_encoding': {
                'count': int(fit_group_ids.max()) + 1 if fit_group_ids.size else 0,
                'definition': 'integer code of each unique normalized title among '
                              'fit IDs, assigned in sorted key order; rows follow '
                              'the fit list order',
            },
            'index': {
                'fingerprint': self.fingerprint,
                'ids': self.fingerprints['ids'],
                'dense': self.fingerprints['dense'],
                'groups': self.fingerprints['groups'],
            },
            'sources': self.provenance,
        }
        arrays = {
            'fit_x': np.ascontiguousarray(features_fit, dtype=np.float32),
            'inner_x': np.ascontiguousarray(features_inner, dtype=np.float32),
            'outer_x': np.ascontiguousarray(features_outer, dtype=np.float32),
            'fit_neighbors': fit_neighbors,
            'inner_neighbors': inner_neighbors,
            'outer_neighbors': outer_neighbors,
            'fit_weights': fit_weights,
            'inner_weights': inner_weights,
            'outer_weights': outer_weights,
            'fit_groups': fit_group_ids,
            'metadata': np.asarray(json.dumps(metadata, sort_keys=True,
                                              ensure_ascii=True,
                                              separators=(',', ':'),
                                              allow_nan=False)),
        }

        path = self._absolute_path(array_path)
        self._write_npz(path, arrays)
        array_sha256 = _file_sha256(path)
        digest = _json_sha256({
            'version': FOLD_VERSION,
            'index': self.fingerprint,
            'seed': seed,
            'fit': fit_ids,
            'inner_evaluate': inner_ids,
            'evaluate': evaluate_ids,
            'labels': label_map,
            'relations': list(RELATIONS),
            'neighbors': neighbors,
            'features': transform,
            'dimension': dimension,
            'arrays': {'sha256': array_sha256},
        })
        return {
            'seed': seed,
            'digest': digest,
            'fit': list(fit_ids),
            'inner_evaluate': list(inner_ids),
            'evaluate': list(evaluate_ids),
            'labels': label_map,
            'arrays': str(path),
            'array_sha256': array_sha256,
        }

    def _validate_labels(self, labels, fit_ids, sets):
        if not isinstance(labels, Mapping):
            raise ValueError('labels must be a mapping of fit ids to ratings')
        for pid in labels:
            if not isinstance(pid, str):
                raise ValueError(f'label key must be a string id, got {pid!r}')
            if pid not in self._positions:
                raise ValueError(f'labels reference ids absent from the graph index: '
                                 f'{pid!r}')
        foreign = sorted(set(labels) - sets['fit'])
        if foreign:
            held_out = (sets['inner_evaluate'] | sets['evaluate']) & set(foreign)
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
        return label_map

    def _node_features(self, ids, transform=None):
        """Fit-only metadata statistics, used unchanged for query rows."""
        if transform is None:
            venues = tuple(sorted({self.venue[pid] for pid in ids}))
            years = np.asarray([self.year[pid] for pid in ids], dtype=np.float64)
            mean = float(years.mean())
            std = float(years.std(ddof=0))
            if std == 0.0:
                # A constant fit year carries no scale information; use 1 so
                # standardization stays well-defined instead of dividing by 0.
                std = 1.0
            transform = {
                'dense_blocks': list(DENSE_BLOCKS),
                'dense_scale': 1.0 / math.sqrt(len(DENSE_BLOCKS)),
                'metadata_scale': self.metadata_scale,
                'venue_vocabulary': list(venues),
                'year_mean': mean,
                'year_std': std,
                'metadata_columns': list(METADATA_COLUMNS),
            }
        venue_index = {venue: column
                       for column, venue in enumerate(transform['venue_vocabulary'])}
        mean = transform['year_mean']
        std = transform['year_std']
        scale = transform['dense_scale']

        positions = [self._positions[pid] for pid in ids]
        parts = []
        for name in DENSE_BLOCKS:
            rows = self.dense[name][positions]
            norms = np.linalg.norm(rows, axis=1)[:, None]
            parts.append(rows / norms)
        dense = np.concatenate(parts, axis=1) * scale

        metadata = np.zeros((len(ids), len(venue_index) + 1), dtype=np.float64)
        for row, pid in enumerate(ids):
            column = venue_index.get(self.venue[pid])
            if column is not None:
                metadata[row, column] = 1.0
            metadata[row, -1] = (self.year[pid] - mean) / std
        metadata *= transform['metadata_scale']

        matrix = np.ascontiguousarray(np.hstack([dense, metadata]), dtype=np.float32)
        transform = dict(transform)
        transform['dimension'] = int(matrix.shape[1])
        return matrix, transform

    def _fit_group_ids(self, fit_ids):
        keys = sorted({self.groups_by_id[pid] for pid in fit_ids})
        codes = {key: code for code, key in enumerate(keys)}
        return np.asarray([codes[self.groups_by_id[pid]] for pid in fit_ids],
                          dtype=np.int64)

    def _relation_scores(self, relation, fit_ids, query_ids):
        """Dense cosine scores [len(query_ids), len(fit_ids)] for one relation."""
        fit_rows = [self._positions[pid] for pid in fit_ids]
        query_rows = [self._positions[pid] for pid in query_ids]
        if relation == 'semantic':
            return self._cosine_rows(self.dense['bge'], fit_rows,
                                     query_rows).astype(np.float64)
        if relation == 'authors':
            fit_tokens = [sorted(set(split_authors(self.authors[pid])))
                          for pid in fit_ids]
            if not any(fit_tokens):
                return np.zeros((len(query_ids), len(fit_ids)), dtype=np.float64)
            query_tokens = [sorted(set(split_authors(self.authors[pid])))
                            for pid in query_ids]
            return self._tfidf_cosine(fit_tokens, query_tokens,
                                      analyzer=lambda tokens: list(tokens))
        if relation == 'aboutness':
            fit_dicts = [self.aboutness[pid] for pid in fit_ids]
            if not any(fit_dicts):
                return np.zeros((len(query_ids), len(fit_ids)), dtype=np.float64)
            query_dicts = [self.aboutness[pid] for pid in query_ids]
            from sklearn.feature_extraction import DictVectorizer
            from sklearn.preprocessing import normalize
            vectorizer = DictVectorizer()
            fit_matrix = normalize(vectorizer.fit_transform(fit_dicts))
            query_matrix = normalize(vectorizer.transform(query_dicts))
            return np.asarray((query_matrix @ fit_matrix.T).toarray(),
                              dtype=np.float64)
        if relation == 'coupling':
            fit_documents = [' '.join(self.references[pid]) for pid in fit_ids]
            if not any(fit_documents):
                return np.zeros((len(query_ids), len(fit_ids)), dtype=np.float64)
            query_documents = [' '.join(self.references[pid]) for pid in query_ids]
            return self._tfidf_cosine(
                fit_documents, query_documents,
                token_pattern=r'(?u)\bW[0-9]+\b', lowercase=False)
        raise ValueError(f'unknown relation {relation!r}')

    def _cosine_rows(self, matrix, fit_rows, query_rows):
        def normalized(rows):
            block = matrix[rows].astype(np.float64)
            norms = np.linalg.norm(block, axis=1)[:, None]
            return block / norms
        return normalized(query_rows) @ normalized(fit_rows).T

    @staticmethod
    def _tfidf_cosine(fit_documents, query_documents, **options):
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(min_df=1, norm='l2', sublinear_tf=False,
                                     dtype=np.float64, **options)
        fit_matrix = vectorizer.fit_transform(fit_documents)
        query_matrix = vectorizer.transform(query_documents)
        return np.asarray((query_matrix @ fit_matrix.T).toarray(), dtype=np.float64)

    def _rank_edges(self, scores, fit_ids, query_ids, neighbors):
        """Deterministic top-K edges into the caller's fit order.

        Columns are ranked in lexicographic fit-ID order under a stable sort, so
        exact score ties break on ascending string ID before group dedupe; the
        retained column is mapped back to its position in the caller's ``fit``
        list for the NPZ arrays.
        """
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (len(query_ids), len(fit_ids)):
            raise ValueError(f'relation scores shape {scores.shape} does not match '
                             f'[{len(query_ids)}, {len(fit_ids)}]')
        order = sorted(range(len(fit_ids)), key=lambda position: fit_ids[position])
        sorted_positions = np.asarray(order, dtype=np.int64)
        fit_group_codes = self._row_groups[
            [self._positions[fit_ids[position]] for position in order]]
        query_group_codes = self._row_groups[
            [self._positions[pid] for pid in query_ids]]

        ranked = scores[:, order]
        allowed = np.isfinite(ranked) & (ranked > 0.0)
        allowed &= query_group_codes[:, None] != fit_group_codes[None, :]
        masked = np.where(allowed, ranked, -np.inf)
        ranking = np.argsort(-masked, axis=1, kind='stable')

        edge_ids = np.zeros((len(query_ids), neighbors), dtype=np.int64)
        edge_weights = np.zeros((len(query_ids), neighbors), dtype=np.float64)
        for row in range(len(query_ids)):
            used_groups = set()
            selected = []
            for column in ranking[row]:
                if len(selected) >= neighbors:
                    break
                if not allowed[row, column]:
                    continue
                code = int(fit_group_codes[column])
                if code in used_groups:
                    continue
                used_groups.add(code)
                selected.append(column)
            if not selected:
                # Absent/empty relation: all-zero message, index-0 padding.
                continue
            values = ranked[row, selected]
            total = float(values.sum())
            if not math.isfinite(total) or total <= 0.0:
                continue
            edge_ids[row, :len(selected)] = sorted_positions[selected]
            edge_weights[row, :len(selected)] = values / total
        return edge_ids, np.ascontiguousarray(edge_weights, dtype=np.float32)

    @staticmethod
    def _absolute_path(array_path):
        if isinstance(array_path, bool) or not isinstance(array_path, (str, os.PathLike)):
            raise ValueError('array_path must be a filesystem path')
        path = Path(array_path)
        if not path.name:
            raise ValueError('array_path must name a file')
        if not path.is_absolute():
            path = Path.cwd() / path
        return path.resolve()

    @staticmethod
    def _write_npz(path, arrays):
        """Write an NPZ deterministically and atomically.

        ``numpy.savez`` inherits the current ZIP timestamp, which would make
        identical folds hash differently.  This writer stores fixed-date
        entries so ``array_sha256`` and therefore the fold digest are stable.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
        os.close(descriptor)
        temporary = Path(temporary)
        try:
            with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED,
                                 allowZip64=True) as archive:
                for name, value in arrays.items():
                    buffer = io.BytesIO()
                    np.save(buffer, np.asanyarray(value), allow_pickle=False)
                    info = zipfile.ZipInfo(f'{name}.npy', date_time=(1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_STORED
                    info.external_attr = 0o600 << 16
                    archive.writestr(info, buffer.getvalue())
            os.replace(temporary, path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise


def load_index(include_test=False):
    """Load the cached population and published metadata into a ``GraphIndex``.

    The frozen BGE cache must already exist before ``runner.build_bundle`` is
    called: ``features.encode_bge`` encodes on CPU when a cache is absent, and
    an evaluation/preparation run must never silently download or encode.
    ``bundle.labels`` is intentionally never read or stored.
    """
    if not isinstance(include_test, bool):
        raise ValueError('include_test must be a boolean')
    bge_path = (features.EMBEDDINGS / 'bge-titles.npz' if not include_test
                else protocol.CACHE / 'embeddings' / 'bge-all.npz')
    if not bge_path.is_file():
        raise FileNotFoundError(
            f'missing frozen BGE cache {bge_path}; refusing to encode/download '
            'inside graph data preparation')

    bundle = runner.build_bundle(('bge', 'qwen', 'specter'), include_test=include_test)
    aboutness = json.loads(ABOUTNESS_PATH.read_text(encoding='utf-8'))
    references = json.loads(REFERENCES_PATH.read_text(encoding='utf-8'))
    ids = list(bundle.ids)
    titles = [bundle.titles[pid] for pid in ids]
    aboutness_rows, reference_rows = _validate_sources(
        aboutness, references, ids, titles)

    aboutness_features = {identifier
                          for pid in ids
                          for identifier in aboutness_rows[pid]}
    provenance = {
        'population': 'train' if not include_test else 'train+test',
        'ids': len(ids),
        'embeddings': {
            'bge': {'path': _relative(bge_path), 'file_sha256': _file_sha256(bge_path)},
            'qwen': {'path': _relative(features.QWEN / 'index.json'),
                     'index_sha256': _file_sha256(features.QWEN / 'index.json')},
            'specter': {'path': _relative(
                protocol.CACHE / 'embeddings' / 'specter-title.npz'),
                        'file_sha256': _file_sha256(
                            protocol.CACHE / 'embeddings' / 'specter-title.npz')},
        },
        'openalex_aboutness': {
            'path': _relative(ABOUTNESS_PATH),
            'file_sha256': _file_sha256(ABOUTNESS_PATH),
            'source_sha256': aboutness.get('source_sha256'),
            'identity_cache_sha256': aboutness.get('identity_cache_sha256'),
            'source': aboutness.get('source'),
            'license': aboutness.get('license'),
            'provenance_urls': aboutness.get('provenance_urls'),
            'concept_confidence_min': aboutness.get('concept_confidence_min'),
            'covered': sum(1 for pid in ids if aboutness_rows[pid]),
            'feature_ids': len(aboutness_features),
        },
        'references': {
            'path': _relative(REFERENCES_PATH),
            'file_sha256': _file_sha256(REFERENCES_PATH),
            'source_sha256': references.get('source_sha256'),
            'snapshot_manifest_sha256': references.get('snapshot_manifest_sha256'),
            'source': references.get('source'),
            'license': references.get('license'),
            'source_url': references.get('source_url'),
            'identified': len(references.get('identities') or {}),
            'selected_responses': len(references.get('selected_responses') or {}),
            'with_references': sum(1 for pid in ids if reference_rows[pid]),
            'reference_edges': sum(len(reference_rows[pid]) for pid in ids),
        },
    }
    return GraphIndex(
        ids,
        {name: bundle.dense[name] for name in DENSE_BLOCKS},
        titles,
        {pid: bundle.venue[pid] for pid in ids},
        {pid: bundle.year[pid] for pid in ids},
        {pid: bundle.authors[pid] for pid in ids},
        {pid: aboutness_rows[pid] for pid in ids},
        {pid: reference_rows[pid] for pid in ids},
        provenance=provenance,
    )
