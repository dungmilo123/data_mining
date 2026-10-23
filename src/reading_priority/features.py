"""Fold-fitted sparse title/metadata representations.

Every learned object here is fitted on the supplied training papers only.
Validation metadata is transformed through that frozen state; unseen venues
produce an all-zero venue block. Labels, IDs, authors and DOIs never enter the
feature API. Title length is the Python character count of the supplied
original Unicode title, before any vectorizer lowercasing/normalization.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class FeatureError(ValueError):
    """A representation could not be fitted or transformed."""


@dataclass(frozen=True)
class TextBlock:
    analyzer: str
    ngram_range: tuple[int, int]
    lowercase: bool
    min_df: int
    max_features: int
    norm: str
    sublinear_tf: bool


@dataclass(frozen=True)
class MetadataBlock:
    fields: tuple[str, ...]


@dataclass(frozen=True)
class FeatureSpec:
    feature_id: str
    blocks: tuple[tuple[TextBlock | MetadataBlock, float], ...]
    removed_metadata_fields: tuple[str, ...] = ()

    def definition(self):
        blocks = []
        for block, weight in self.blocks:
            if isinstance(block, TextBlock):
                blocks.append({'kind': 'tfidf', 'analyzer': block.analyzer,
                               'ngram_range': list(block.ngram_range),
                               'lowercase': block.lowercase, 'min_df': block.min_df,
                               'max_features': block.max_features, 'norm': block.norm,
                               'sublinear_tf': block.sublinear_tf, 'weight': weight})
            else:
                blocks.append({'kind': 'metadata', 'fields': list(block.fields),
                               'weight': weight})
        return {'feature_id': self.feature_id, 'blocks': blocks,
                'removed_metadata_fields': list(self.removed_metadata_fields)}


def resolve_feature_spec(feature_id, features, remove_metadata_fields=()):
    """Flatten a configured feature definition into leaf blocks and weights."""
    removed = tuple(remove_metadata_fields)
    if any(field not in ('venue', 'year', 'title_length') for field in removed):
        raise FeatureError(f'unsupported metadata field removal: {removed}')
    if feature_id not in features:
        raise FeatureError(f'unknown feature representation {feature_id!r}')

    def leaves(name, stack):
        if name in stack:
            raise FeatureError(f'recursive feature definition: {stack + (name,)}')
        block = features[name]
        kind = block.get('kind')
        if kind == 'tfidf':
            return [(TextBlock(block['analyzer'], tuple(block['ngram_range']),
                               block['lowercase'], block['min_df'],
                               block['max_features'], block['norm'],
                               block['sublinear_tf']), 1.0)]
        if kind == 'metadata':
            fields = tuple(field for field in block['fields'] if field not in removed)
            if not fields:
                raise FeatureError(f'feature {name!r} has no metadata fields left')
            return [(MetadataBlock(fields), 1.0)]
        if kind == 'concat':
            resolved = []
            for child in block['blocks']:
                weight = child['weight']
                if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                    raise FeatureError(f'invalid block weight in {name!r}')
                if not math.isfinite(weight) or weight <= 0:
                    raise FeatureError(f'invalid block weight in {name!r}')
                for leaf, leaf_weight in leaves(child['feature'], stack + (name,)):
                    resolved.append((leaf, leaf_weight * weight))
            return resolved
        raise FeatureError(f'unsupported feature kind {kind!r}')

    blocks = tuple(leaves(feature_id, ()))
    if not blocks:
        raise FeatureError(f'feature {feature_id!r} has no blocks')
    return FeatureSpec(feature_id, blocks, removed)


class FittedFeatures:
    """A fitted, reusable sparse transformer with training-only statistics."""

    def __init__(self, spec):
        self.spec = spec
        self._blocks = []
        self._fitted = False
        self.n_features_in_ = None
        self.n_features_out_ = None

    @staticmethod
    def _titles(papers):
        titles = [paper.title for paper in papers]
        if not papers:
            raise FeatureError('feature fit/transform requires at least one paper')
        if any(not isinstance(title, str) or not title.strip() for title in titles):
            raise FeatureError('titles must be nonempty strings')
        return titles

    def fit(self, papers):
        self._titles(papers)
        self._blocks = []
        for block, weight in self.spec.blocks:
            if isinstance(block, TextBlock):
                vectorizer = TfidfVectorizer(
                    analyzer=block.analyzer, ngram_range=block.ngram_range,
                    lowercase=block.lowercase, min_df=block.min_df,
                    max_features=block.max_features, norm=block.norm,
                    sublinear_tf=block.sublinear_tf, use_idf=True, smooth_idf=True,
                    dtype=np.float64)
                try:
                    matrix = vectorizer.fit_transform(self._titles(papers))
                except ValueError as exc:
                    raise FeatureError(f'{self.spec.feature_id}: text fit failed: {exc}') from exc
                if matrix.shape[1] == 0 or not vectorizer.vocabulary_:
                    raise FeatureError(f'{self.spec.feature_id}: empty learned vocabulary')
                self._blocks.append(('text', vectorizer, weight))
            else:
                encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=True,
                                        dtype=np.float64)
                venues = np.asarray([[paper.venue] for paper in papers], dtype=object)
                try:
                    encoder.fit(venues)
                except ValueError as exc:
                    raise FeatureError(f'{self.spec.feature_id}: venue fit failed: {exc}') from exc
                numeric = self._numeric(papers, block.fields)
                scaler = StandardScaler()
                if numeric.shape[1]:
                    scaler.fit(numeric)
                else:
                    scaler = None
                self._blocks.append(('metadata', (encoder, scaler, block.fields), weight))
        self._fitted = True
        self.n_features_in_ = len(papers)
        return self

    @staticmethod
    def _numeric(papers, fields):
        columns = []
        for field in fields:
            if field == 'venue':
                continue
            if field == 'year':
                columns.append(np.asarray([float(paper.year) for paper in papers]))
            elif field == 'title_length':
                columns.append(np.asarray([float(len(paper.title)) for paper in papers]))
            else:
                raise FeatureError(f'unsupported metadata field {field!r}')
        if not columns:
            return np.empty((len(papers), 0), dtype=np.float64)
        return np.column_stack(columns)

    def transform(self, papers):
        if not self._fitted:
            raise FeatureError('transform before fit')
        self._titles(papers)
        matrices = []
        for kind, fitted, weight in self._blocks:
            if kind == 'text':
                matrix = fitted.transform(self._titles(papers))
                if not sparse.issparse(matrix) or matrix.shape[1] == 0:
                    raise FeatureError(f'{self.spec.feature_id}: empty text transform')
            else:
                encoder, scaler, fields = fitted
                venues = np.asarray([[paper.venue] for paper in papers], dtype=object)
                venue_block = encoder.transform(venues)
                numeric = self._numeric(papers, fields)
                if scaler is not None and numeric.shape[1]:
                    numeric = scaler.transform(numeric)
                matrix = sparse.hstack([venue_block, sparse.csr_matrix(numeric)],
                                       format='csr')
            matrix = sparse.csr_matrix(matrix, dtype=np.float64) * float(weight)
            if matrix.data.size and not np.isfinite(matrix.data).all():
                raise FeatureError(f'{self.spec.feature_id}: nonfinite feature values')
            matrices.append(matrix)
        result = sparse.hstack(matrices, format='csr') if len(matrices) > 1 else matrices[0]
        result = sparse.csr_matrix(result, dtype=np.float64)
        if result.shape[1] == 0:
            raise FeatureError(f'{self.spec.feature_id}: empty feature matrix')
        if result.data.size and not np.isfinite(result.data).all():
            raise FeatureError(f'{self.spec.feature_id}: nonfinite feature values')
        self.n_features_out_ = result.shape[1]
        return result

    def fit_transform_train(self, papers):
        return self.fit(papers).transform(papers)

    @property
    def venue_categories_(self):
        categories = []
        for kind, fitted, _ in self._blocks:
            if kind == 'metadata':
                categories.append(tuple(str(value) for value in fitted[0].categories_[0]))
        return tuple(categories)

    @property
    def metadata_fields_(self):
        fields = []
        for kind, fitted, _ in self._blocks:
            if kind == 'metadata':
                fields.append(tuple(fitted[2]))
        return tuple(fields)


def fit_features(papers, spec):
    return FittedFeatures(spec).fit(papers)
