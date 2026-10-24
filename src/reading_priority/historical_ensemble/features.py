"""Fold-local historical model-input view and feature blocks.

The accepted strict loader remains authoritative for ``Paper`` identities,
grouping, labels and embedding titles.  This module only constructs the
historical *model-input* view: one loader-style HTML decode followed by the
historical cleaner's additional decode for title/author tokens.  Split
normalization is never substituted here, and exact embedding titles are never
changed.
"""
from __future__ import annotations

from dataclasses import dataclass
import html
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

from ..splits import fingerprint


class FeatureError(ValueError):
    """A historical feature contract could not be fitted or transformed."""


@dataclass(frozen=True)
class ModelPaper:
    """Historical model-input fields after the one loader-style decode."""
    id: str
    title: str
    venue: str
    year: float | None
    authors: str


def clean_text(value):
    """Source cleaner: unescape again, collapse whitespace, strip, lowercase."""
    return re.sub(r'\s+', ' ', html.unescape(str(value))).strip().lower()


def author_tokens(text):
    """Source callable analyzer: comma split, pre-clean nonblank, clean full name."""
    return [clean_text(part) for part in str(text).split(',') if part.strip()]


def view(paper):
    """Build the model-only view without touching the accepted ``Paper``."""
    if not isinstance(paper.title, str) or not isinstance(paper.venue, str):
        raise FeatureError('paper title/venue must be strings')
    if not isinstance(paper.authors, str):
        raise FeatureError('paper authors must be a string')
    if type(paper.year) is not int:
        raise FeatureError('current Paper years must be strict integers')
    return ModelPaper(
        id=paper.id,
        title=html.unescape(paper.title),
        venue=html.unescape(paper.venue),
        year=float(paper.year),
        authors=html.unescape(paper.authors),
    )


def fixture_view(identity, title, venue, year, authors):
    """Fixture constructor with the same one loader decode; year may be absent."""
    if not isinstance(identity, str) or not identity.strip():
        raise FeatureError('model-view IDs must be nonempty strings')
    if not isinstance(title, str) or not isinstance(venue, str) or not isinstance(authors, str):
        raise FeatureError('model-view text fields must be strings')
    if year is not None and (isinstance(year, bool) or not isinstance(year, (int, float))
                             or not np.isfinite(float(year))):
        raise FeatureError('model-view year must be finite or absent')
    return ModelPaper(identity, html.unescape(title), html.unescape(venue),
                      None if year is None else float(year), html.unescape(authors))


def checked_views(views, name='papers'):
    views = tuple(views)
    identities = []
    for paper in views:
        if not isinstance(paper, ModelPaper):
            raise FeatureError(f'{name} must contain ModelPaper values')
        identities.append(paper.id)
    if len(identities) != len(set(identities)):
        raise FeatureError(f'duplicate {name} IDs')
    return views


def view_fingerprint(views):
    """Exact ID/title/venue/year/authors identity used by supervised caches."""
    return fingerprint([[p.id, p.title, p.venue, p.year, p.authors]
                        for p in checked_views(views)])


def _sorted_median(values):
    values = sorted(float(value) for value in values if value is not None
                    and np.isfinite(float(value)))
    if not values:
        raise FeatureError('metadata year imputation requires a finite training year')
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2.0


class FittedMetadata:
    """Training-only venue categories, median year and author missingness."""
    def __init__(self, training):
        training = checked_views(training, 'metadata training')
        if not training:
            raise FeatureError('metadata requires nonempty training rows')
        self.venue = OneHotEncoder(
            handle_unknown='ignore', sparse_output=False, dtype=np.float64,
            drop=None, min_frequency=None, max_categories=None)
        self.venue.fit(np.asarray([[p.venue] for p in training], dtype=object))
        self.year_median = _sorted_median(p.year for p in training)
        self.n_features = len(self.venue.get_feature_names_out()) + 2

    def _year(self, paper):
        value = self.year_median if paper.year is None else float(paper.year)
        if not np.isfinite(value):
            raise FeatureError(f'nonfinite year for {paper.id!r}')
        return (value - 2021.0) / 5.0

    def transform(self, views):
        views = checked_views(views)
        if not views:
            return np.zeros((0, self.n_features), dtype=np.float64)
        venues = self.venue.transform(np.asarray([[p.venue] for p in views],
                                                 dtype=object))
        years = np.asarray([self._year(p) for p in views], dtype=np.float64)
        missing = np.asarray([p.authors == '' for p in views], dtype=np.float64)
        return np.column_stack([np.asarray(venues, dtype=np.float64), years, missing])


def _title_vectorizer():
    from .config import TITLE_VECTORIZER
    return TfidfVectorizer(
        input=TITLE_VECTORIZER['input'], encoding=TITLE_VECTORIZER['encoding'],
        decode_error=TITLE_VECTORIZER['decode_error'],
        strip_accents=TITLE_VECTORIZER['strip_accents'],
        lowercase=TITLE_VECTORIZER['lowercase'], analyzer=TITLE_VECTORIZER['analyzer'],
        stop_words=TITLE_VECTORIZER['stop_words'],
        token_pattern=TITLE_VECTORIZER['token_pattern'],
        ngram_range=tuple(TITLE_VECTORIZER['ngram_range']),
        max_df=TITLE_VECTORIZER['max_df'], min_df=TITLE_VECTORIZER['min_df'],
        max_features=TITLE_VECTORIZER['max_features'],
        binary=TITLE_VECTORIZER['binary'], dtype=np.float64,
        norm=TITLE_VECTORIZER['norm'], use_idf=TITLE_VECTORIZER['use_idf'],
        smooth_idf=TITLE_VECTORIZER['smooth_idf'],
        sublinear_tf=TITLE_VECTORIZER['sublinear_tf'])


def _author_vectorizer():
    from .config import AUTHOR_VECTORIZER
    return TfidfVectorizer(
        input=AUTHOR_VECTORIZER['input'], encoding=AUTHOR_VECTORIZER['encoding'],
        decode_error=AUTHOR_VECTORIZER['decode_error'],
        strip_accents=AUTHOR_VECTORIZER['strip_accents'],
        lowercase=AUTHOR_VECTORIZER['lowercase'],
        preprocessor=AUTHOR_VECTORIZER['preprocessor'],
        tokenizer=AUTHOR_VECTORIZER['tokenizer'], analyzer=author_tokens,
        stop_words=AUTHOR_VECTORIZER['stop_words'],
        token_pattern=AUTHOR_VECTORIZER['token_pattern'],
        ngram_range=tuple(AUTHOR_VECTORIZER['ngram_range']),
        max_df=AUTHOR_VECTORIZER['max_df'], min_df=AUTHOR_VECTORIZER['min_df'],
        max_features=AUTHOR_VECTORIZER['max_features'],
        binary=AUTHOR_VECTORIZER['binary'], dtype=np.float64,
        norm=AUTHOR_VECTORIZER['norm'], use_idf=AUTHOR_VECTORIZER['use_idf'],
        smooth_idf=AUTHOR_VECTORIZER['smooth_idf'],
        sublinear_tf=AUTHOR_VECTORIZER['sublinear_tf'])


def _fit_vectorizer(vectorizer, texts, name):
    if not texts:
        raise FeatureError(f'{name} requires nonempty training rows')
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError as exc:
        message = str(exc)
        if 'empty vocabulary' in message.lower():
            raise FeatureError(f'{name}: empty training vocabulary: {message}') from exc
        raise FeatureError(f'{name} fit failed: {message}') from exc
    if matrix.shape[1] == 0:
        raise FeatureError(f'{name}: empty training vocabulary')
    return sparse.csr_matrix(matrix, dtype=np.float64)


def _transform(vectorizer, texts, n_features, name):
    if not texts:
        return sparse.csr_matrix((0, n_features), dtype=np.float64)
    try:
        matrix = vectorizer.transform(texts)
    except ValueError as exc:
        raise FeatureError(f'{name} transform failed: {exc}') from exc
    return sparse.csr_matrix(matrix, dtype=np.float64)


class HistoricalFeatures:
    """Shared fold-local blocks; variants only mask declared evidence sources."""
    def __init__(self, training, prediction, store, *, training_papers=None,
                 prediction_papers=None):
        from .config import FEATURE_VARIANTS
        self.training = checked_views(training, 'training')
        self.prediction = checked_views(prediction, 'prediction')
        self.embedding_training = tuple(training_papers) if training_papers is not None else self.training
        self.embedding_prediction = tuple(prediction_papers) if prediction_papers is not None else self.prediction
        if [p.id for p in self.embedding_training] != [p.id for p in self.training]:
            raise FeatureError('embedding training IDs/order differ from model views')
        if [p.id for p in self.embedding_prediction] != [p.id for p in self.prediction]:
            raise FeatureError('embedding prediction IDs/order differ from model views')
        if not self.training:
            raise FeatureError('feature fitting requires nonempty training rows')
        if set(p.id for p in self.training) & set(p.id for p in self.prediction):
            raise FeatureError('training and prediction views overlap')
        self.variants = FEATURE_VARIANTS
        self.store = store
        store.pool.request(self.embedding_training)
        store.pool.request(self.embedding_prediction)
        self.training_fingerprint = view_fingerprint(self.training)
        self.prediction_fingerprint = view_fingerprint(self.prediction)
        self.metadata = FittedMetadata(self.training)
        self.title = _title_vectorizer()
        self.authors = _author_vectorizer()
        self.title_train = _fit_vectorizer(
            self.title, [clean_text(p.title) for p in self.training], 'title TF-IDF')
        self.title_predict = _transform(
            self.title, [clean_text(p.title) for p in self.prediction],
            self.title_train.shape[1], 'title TF-IDF')
        self.author_train = _fit_vectorizer(
            self.authors, [p.authors for p in self.training], 'author TF-IDF')
        self.author_predict = _transform(
            self.authors, [p.authors for p in self.prediction],
            self.author_train.shape[1], 'author TF-IDF')
        self.metadata_train = self.metadata.transform(self.training)
        self.metadata_predict = self.metadata.transform(self.prediction)
        self.feature_fits = {'metadata': 1, 'title_tfidf': 1, 'author_tfidf': 1}

    def _variant(self, name):
        if name not in self.variants:
            raise FeatureError(f'unknown feature variant {name!r}')
        return self.variants[name]

    def lexical(self, variant):
        """Source-ordered sparse lexical block; no post-concatenation norm."""
        spec = self._variant(variant)
        blocks_train, blocks_predict = [], []
        if spec['lexical_title']:
            blocks_train.append(self.title_train)
            blocks_predict.append(self.title_predict)
        if spec['lexical_authors']:
            blocks_train.append(spec['lexical_authors_scale'] * self.author_train)
            blocks_predict.append(spec['lexical_authors_scale'] * self.author_predict)
        blocks_train.append(spec['lexical_metadata_scale'] * sparse.csr_matrix(self.metadata_train))
        blocks_predict.append(spec['lexical_metadata_scale'] * sparse.csr_matrix(self.metadata_predict))
        train = sparse.hstack(blocks_train, format='csr') if blocks_train else None
        predict = sparse.hstack(blocks_predict, format='csr') if blocks_predict else None
        return sparse.csr_matrix(train, dtype=np.float64), sparse.csr_matrix(predict, dtype=np.float64)

    def semantic(self, encoder, variant):
        """[cached float64 encoder rows, scaled metadata]; no renormalization."""
        spec = self._variant(variant)
        train = np.asarray(self.store.lookup(encoder, self.embedding_training), dtype=np.float64)
        predict = np.asarray(self.store.lookup(encoder, self.embedding_prediction), dtype=np.float64)
        train = np.column_stack([train, self.metadata_train * spec['semantic_metadata_scale']])
        predict = np.column_stack([predict,
                                   self.metadata_predict * spec['semantic_metadata_scale']])
        return train, predict

    def kernel_blocks(self, variant):
        """Unscaled title/author CSR blocks consumed by the BGE mixed kernel."""
        spec = self._variant(variant)
        return {
            'title_train': self.title_train if spec['kernel_title'] else None,
            'title_predict': self.title_predict if spec['kernel_title'] else None,
            'author_train': self.author_train if spec['kernel_authors'] else None,
            'author_predict': self.author_predict if spec['kernel_authors'] else None,
            'title_coefficient': spec['kernel_title_coefficient'],
            'author_coefficient': spec['kernel_author_coefficient'],
        }

    def provenance(self):
        return {
            'training_fingerprint': self.training_fingerprint,
            'prediction_fingerprint': self.prediction_fingerprint,
            'training_ids': [p.id for p in self.training],
            'prediction_ids': [p.id for p in self.prediction],
            'title_vocabulary_size': len(self.title.vocabulary_),
            'author_vocabulary_size': len(self.authors.vocabulary_),
            'metadata_features': self.metadata.n_features,
            'title_feature_fingerprint': fingerprint(
                [[str(key), int(value)] for key, value in sorted(self.title.vocabulary_.items())]),
            'author_feature_fingerprint': fingerprint(
                [[str(key), int(value)] for key, value in sorted(self.authors.vocabulary_.items())]),
            'metadata_year_median': float(self.metadata.year_median),
            'feature_fits': dict(self.feature_fits),
        }
