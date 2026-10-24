"""Selected historical regression heads with source-era numeric settings.

All matrices arrive fold-fitted.  Rating targets are original integer Labels;
inclusion targets are ``1[Label>1]``.  No normalized-gain target, classifier,
probability calibration, clipping, intercept for KRR or kernel centering is
introduced.  Dense matrices are bounded row-by-row Gram matrices only.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR

from ..splits import fingerprint


class ModelError(ValueError):
    """A selected historical head could not be fitted or predicted."""


@dataclass(frozen=True)
class HeadOutput:
    rating: tuple[float, ...] | None
    inclusion: tuple[float, ...] | None
    info: dict

    def validate(self):
        if self.rating is None and self.inclusion is None:
            raise ModelError('head output has no rating or inclusion values')
        if not isinstance(self.info, dict):
            raise ModelError('head output info must be a mapping')
        prediction_ids = self.info.get('prediction_ids')
        if not isinstance(prediction_ids, list) or not prediction_ids:
            raise ModelError('head output lacks prediction IDs')
        for name, values in (('rating', self.rating), ('inclusion', self.inclusion)):
            if values is None:
                continue
            if len(values) != len(prediction_ids):
                raise ModelError(f'{name} output length differs from prediction IDs')
            for value in values:
                if isinstance(value, bool) or not isinstance(value, (int, float)) \
                        or not math.isfinite(float(value)):
                    raise ModelError(f'{name} output contains invalid values')
        if not self.info.get('training_ids') or not self.info.get('training_fingerprint'):
            raise ModelError('head output lacks training boundary provenance')
        return self


def checked_ids(ids, rows, name):
    try:
        ids = tuple(ids)
    except TypeError as exc:
        raise ModelError(f'{name} IDs must be a sequence') from exc
    if len(ids) != rows:
        raise ModelError(f'{name} ID count differs from matrix rows')
    if len(ids) != len(set(ids)) or any(
            not isinstance(identity, str) or not identity.strip() for identity in ids):
        raise ModelError(f'{name} IDs must be unique nonempty strings')
    return ids


def checked_matrix(matrix, rows, name):
    if not isinstance(matrix, np.ndarray):
        if sparse.issparse(matrix):
            raise ModelError(f'{name} must be a bounded dense matrix')
        raise ModelError(f'{name} must be a dense float matrix')
    if matrix.ndim != 2 or matrix.shape[0] != rows or matrix.shape[1] == 0:
        raise ModelError(f'{name} has invalid shape {matrix.shape}')
    matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ModelError(f'{name} contains nonfinite values')
    return matrix


def checked_sparse(matrix, rows, name):
    if not sparse.issparse(matrix):
        raise ModelError(f'{name} must be a sparse CSR block')
    matrix = sparse.csr_matrix(matrix, dtype=np.float64)
    if matrix.shape[0] != rows or matrix.shape[1] == 0:
        raise ModelError(f'{name} has invalid shape {matrix.shape}')
    if not np.isfinite(matrix.data).all():
        raise ModelError(f'{name} contains nonfinite values')
    return matrix


def checked_labels(labels, rows):
    labels = tuple(labels)
    if len(labels) != rows:
        raise ModelError('training labels differ from matrix rows')
    if any(type(label) is not int or label not in range(1, 6) for label in labels):
        raise ModelError('training labels must be integers 1..5')
    return labels


def rating_targets(labels):
    return np.asarray(labels, dtype=np.float64)


def inclusion_targets(labels):
    return np.asarray([1.0 if label > 1 else 0.0 for label in labels], dtype=np.float64)


def two_targets(labels):
    return np.column_stack([rating_targets(labels), inclusion_targets(labels)])


def boundary(train_ids, labels):
    return fingerprint({'train_ids': tuple(train_ids),
                        'labels': tuple(labels)})


def _finite(values, rows, name):
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.shape[0] != rows or not np.isfinite(values).all():
        raise ModelError(f'{name} predictions are nonfinite or misaligned')
    return tuple(float(value) for value in values)


def rbf(left, right, gamma=2.0, row_limit=1898):
    """Source-style RBF similarity on bounded dense row blocks."""
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) \
            or not math.isfinite(gamma) or gamma <= 0:
        raise ModelError('RBF gamma must be explicit finite positive numeric')
    left = checked_matrix(left, left.shape[0] if isinstance(left, np.ndarray) else 0,
                          'RBF left')
    right = checked_matrix(right, right.shape[0] if isinstance(right, np.ndarray) else 0,
                           'RBF right')
    if left.shape[1] != right.shape[1]:
        raise ModelError('RBF feature dimensions differ')
    if left.shape[0] > row_limit or right.shape[0] > row_limit:
        raise ModelError(f'RBF matrix exceeds the declared {row_limit:,}-row boundary')
    try:
        matrix = rbf_kernel(left, right, gamma=float(gamma))
    except (MemoryError, ValueError) as exc:
        raise ModelError(f'RBF kernel failure: {exc}') from exc
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (left.shape[0], right.shape[0]):
        raise ModelError('RBF kernel orientation/shape mismatch')
    if not np.isfinite(matrix).all():
        raise ModelError('RBF kernel contains nonfinite values')
    return matrix


def sparse_gram(left, right, name, row_limit=1898):
    """Bounded n×n Gram matrix; never densify the vocabulary dimension."""
    if left is None or right is None:
        return None
    if left.shape[0] > row_limit or right.shape[0] > row_limit:
        raise ModelError(f'{name} Gram matrix exceeds the {row_limit:,}-row boundary')
    if left.shape[1] != right.shape[1]:
        raise ModelError(f'{name} feature dimensions differ')
    try:
        product = left @ right.T
        matrix = product.toarray() if sparse.issparse(product) else np.asarray(product)
    except (MemoryError, ValueError) as exc:
        raise ModelError(f'{name} Gram failure: {exc}') from exc
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (left.shape[0], right.shape[0]) or not np.isfinite(matrix).all():
        raise ModelError(f'{name} Gram matrix is misaligned or nonfinite')
    return matrix


def _ridge_model(settings):
    try:
        return Ridge(
            alpha=1.0, fit_intercept=settings['fit_intercept'],
            copy_X=settings['copy_X'], max_iter=settings['max_iter'],
            tol=settings['tol'], solver=settings['solver'],
            positive=settings['positive'], random_state=settings['random_state'])
    except (TypeError, ValueError) as exc:
        raise ModelError(f'unsupported Ridge settings: {exc}') from exc


def fit_lexical_ridge(train_matrix, labels, predict_matrix, train_ids, predict_ids,
                      settings):
    """One shared two-target lsqr Ridge; columns 0/1 are rating/inclusion."""
    try:
        train_ids = checked_ids(train_ids, train_matrix.shape[0], 'lexical training')
        predict_ids = checked_ids(predict_ids, predict_matrix.shape[0], 'lexical prediction')
    except AttributeError as exc:
        raise ModelError('lexical matrix is not a matrix') from exc
    if not sparse.issparse(train_matrix) or not sparse.issparse(predict_matrix):
        raise ModelError('lexical Ridge requires CSR matrices')
    train_matrix = checked_sparse(train_matrix, train_matrix.shape[0], 'lexical training')
    predict_matrix = checked_sparse(predict_matrix, predict_matrix.shape[0], 'lexical prediction')
    if train_matrix.shape[1] != predict_matrix.shape[1]:
        raise ModelError('lexical training/prediction feature dimensions differ')
    if len(train_ids) != train_matrix.shape[0] or len(predict_ids) != predict_matrix.shape[0]:
        raise ModelError('lexical IDs differ from matrix rows')
    labels = checked_labels(labels, train_matrix.shape[0])
    if set(train_ids) & set(predict_ids):
        raise ModelError('lexical training and prediction IDs overlap')
    targets = two_targets(labels)
    model = _ridge_model(settings)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            model.fit(train_matrix, targets)
        except (MemoryError, ValueError) as exc:
            raise ModelError(f'lexical Ridge fit failed: {exc}') from exc
        values = np.asarray(model.predict(predict_matrix), dtype=np.float64)
    convergence = [str(item.message) for item in caught
                   if issubclass(item.category, ConvergenceWarning)]
    if convergence:
        raise ModelError(f'lexical Ridge convergence failure: {convergence[0]}')
    if values.ndim != 2 or values.shape != (len(predict_ids), 2):
        raise ModelError('lexical Ridge multi-output prediction shape mismatch')
    info = {
        'head': 'lexical-ridge', 'estimator': 'Ridge',
        'targets': ['Label', '1[Label>1]'], 'parameter': {'alpha': 1.0},
        'settings': dict(settings), 'training_ids': list(train_ids),
        'prediction_ids': list(predict_ids),
        'training_fingerprint': boundary(train_ids, labels),
        'n_features': int(train_matrix.shape[1]),
        'n_iter': None if getattr(model, 'n_iter_', None) is None
        else np.ravel(model.n_iter_).tolist(),
        'postprocessing': 'none (raw rating and regression inclusion score)',
        'dtype': 'float64',
    }
    return HeadOutput(_finite(values[:, 0], len(predict_ids), 'lexical rating'),
                      _finite(values[:, 1], len(predict_ids), 'lexical inclusion'),
                      info)


def fit_mpnet_svr(train_matrix, labels, predict_matrix, train_ids, predict_ids,
                  settings, C=4.0, gamma=2.0, epsilon=0.3):
    """Selected raw-Label SVR; no inclusion output is fabricated."""
    train_matrix = checked_matrix(train_matrix, train_matrix.shape[0], 'SVR training')
    predict_matrix = checked_matrix(predict_matrix, predict_matrix.shape[0], 'SVR prediction')
    train_ids = checked_ids(train_ids, train_matrix.shape[0], 'SVR training')
    predict_ids = checked_ids(predict_ids, predict_matrix.shape[0], 'SVR prediction')
    labels = checked_labels(labels, train_matrix.shape[0])
    if train_matrix.shape[1] != predict_matrix.shape[1]:
        raise ModelError('SVR feature dimensions differ')
    if set(train_ids) & set(predict_ids):
        raise ModelError('SVR training and prediction IDs overlap')
    try:
        model = SVR(
            kernel=settings['kernel'], degree=settings['degree'], gamma=float(gamma),
            coef0=settings['coef0'], tol=settings['tol'], C=float(C),
            epsilon=float(epsilon), shrinking=settings['shrinking'],
            cache_size=settings['cache_size'], verbose=settings['verbose'],
            max_iter=settings['max_iter'])
    except (TypeError, ValueError) as exc:
        raise ModelError(f'unsupported SVR settings: {exc}') from exc
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            model.fit(train_matrix, rating_targets(labels))
        except (MemoryError, ValueError) as exc:
            raise ModelError(f'SVR fit failed: {exc}') from exc
        values = model.predict(predict_matrix)
    convergence = [str(item.message) for item in caught
                   if issubclass(item.category, ConvergenceWarning)]
    if convergence or getattr(model, 'fit_status_', 0) != 0:
        raise ModelError(f'SVR convergence failure; fit_status={getattr(model, "fit_status_", None)}')
    info = {
        'head': 'mpnet-svr', 'estimator': 'SVR',
        'targets': ['Label'], 'parameters': {'C': float(C), 'gamma': float(gamma),
                                             'epsilon': float(epsilon)},
        'settings': dict(settings), 'training_ids': list(train_ids),
        'prediction_ids': list(predict_ids),
        'training_fingerprint': boundary(train_ids, labels),
        'support_vectors': int(len(model.support_)),
        'postprocessing': 'none (raw rating)', 'dtype': 'float64',
    }
    return HeadOutput(_finite(values, len(predict_ids), 'SVR rating'), None, info)


def fit_mpnet_inclusion_krr(train_matrix, labels, predict_matrix, train_ids,
                            predict_ids, settings, alpha=0.1, gamma=2.0,
                            row_limit=1898):
    """Explicit fallback gate: RBF KRR on binary inclusion, no intercept."""
    train_matrix = checked_matrix(train_matrix, train_matrix.shape[0], 'KRR training')
    predict_matrix = checked_matrix(predict_matrix, predict_matrix.shape[0], 'KRR prediction')
    train_ids = checked_ids(train_ids, train_matrix.shape[0], 'KRR training')
    predict_ids = checked_ids(predict_ids, predict_matrix.shape[0], 'KRR prediction')
    labels = checked_labels(labels, train_matrix.shape[0])
    if train_matrix.shape[1] != predict_matrix.shape[1]:
        raise ModelError('KRR feature dimensions differ')
    if set(train_ids) & set(predict_ids):
        raise ModelError('KRR training and prediction IDs overlap')
    train_kernel = rbf(train_matrix, train_matrix, gamma, row_limit=row_limit)
    predict_kernel = rbf(predict_matrix, train_matrix, gamma, row_limit=row_limit)
    try:
        model = KernelRidge(alpha=float(alpha), kernel=settings['kernel'],
                            gamma=settings['gamma'] if 'gamma' in settings else None,
                            degree=settings['degree'], coef0=settings['coef0'])
    except (TypeError, ValueError) as exc:
        raise ModelError(f'unsupported KRR settings: {exc}') from exc
    try:
        model.fit(train_kernel, inclusion_targets(labels))
        values = model.predict(predict_kernel)
    except (MemoryError, ValueError) as exc:
        raise ModelError(f'KRR fit failed: {exc}') from exc
    info = {
        'head': 'mpnet-inclusion-krr', 'estimator': 'KernelRidge',
        'targets': ['1[Label>1]'], 'parameters': {'alpha': float(alpha),
                                                   'gamma': float(gamma)},
        'settings': dict(settings), 'training_ids': list(train_ids),
        'prediction_ids': list(predict_ids),
        'training_fingerprint': boundary(train_ids, labels),
        'fit_intercept': False, 'centering': False,
        'postprocessing': 'none (unbounded regression inclusion score)',
        'dtype': 'float64',
    }
    return HeadOutput(None, _finite(values, len(predict_ids), 'KRR inclusion'), info)


def mixed_kernels(semantic_train, semantic_predict, blocks, gamma=2.0,
                  row_limit=1898):
    """Source-ordered RBF + title Gram + unscaled-author Gram matrices."""
    semantic_train = checked_matrix(semantic_train, semantic_train.shape[0], 'BGE training')
    semantic_predict = checked_matrix(semantic_predict, semantic_predict.shape[0],
                                     'BGE prediction')
    if semantic_train.shape[1] != semantic_predict.shape[1]:
        raise ModelError('BGE semantic feature dimensions differ')
    train_kernel = rbf(semantic_train, semantic_train, gamma, row_limit=row_limit)
    predict_kernel = rbf(semantic_predict, semantic_train, gamma, row_limit=row_limit)
    title_train = blocks['title_train']
    predict_title = blocks['title_predict']
    author_train = blocks['author_train']
    author_predict = blocks['author_predict']
    if (title_train is None) != (predict_title is None):
        raise ModelError('title Gram blocks are incomplete')
    if (author_train is None) != (author_predict is None):
        raise ModelError('author Gram blocks are incomplete')
    title_train_gram = author_train_gram = None
    if title_train is not None:
        title_train_gram = sparse_gram(title_train, title_train, 'title', row_limit=row_limit)
        title_predict_gram = sparse_gram(predict_title, title_train, 'title', row_limit=row_limit)
        train_kernel = train_kernel + float(blocks['title_coefficient']) * title_train_gram
        predict_kernel = predict_kernel + float(blocks['title_coefficient']) * title_predict_gram
    if author_train is not None:
        author_train_gram = sparse_gram(author_train, author_train, 'author', row_limit=row_limit)
        author_predict_gram = sparse_gram(author_predict, author_train, 'author', row_limit=row_limit)
        # The .10 coefficient is on the unscaled author Gram, not (.4)^2.
        train_kernel = train_kernel + float(blocks['author_coefficient']) * author_train_gram
        predict_kernel = predict_kernel + float(blocks['author_coefficient']) * author_predict_gram
    if not (np.isfinite(train_kernel).all() and np.isfinite(predict_kernel).all()):
        raise ModelError('mixed kernel contains nonfinite values')
    return train_kernel, predict_kernel, title_train_gram, author_train_gram


def fit_bge_mixed_krr(semantic_train, labels, semantic_predict, blocks,
                      train_ids, predict_ids, settings, alpha=1.0, gamma=2.0,
                      row_limit=1898):
    """Two-output RBF + .15 title Gram + .10 unscaled-author Gram KRR."""
    semantic_train = checked_matrix(semantic_train, semantic_train.shape[0], 'BGE training')
    semantic_predict = checked_matrix(semantic_predict, semantic_predict.shape[0],
                                     'BGE prediction')
    train_ids = checked_ids(train_ids, semantic_train.shape[0], 'BGE training')
    predict_ids = checked_ids(predict_ids, semantic_predict.shape[0], 'BGE prediction')
    labels = checked_labels(labels, semantic_train.shape[0])
    if semantic_train.shape[1] != semantic_predict.shape[1]:
        raise ModelError('BGE semantic feature dimensions differ')
    if set(train_ids) & set(predict_ids):
        raise ModelError('BGE training and prediction IDs overlap')
    train_title = checked_sparse(blocks['title_train'], len(train_ids), 'title Gram training') \
        if blocks['title_train'] is not None else None
    predict_title = checked_sparse(blocks['title_predict'], len(predict_ids),
                                   'title Gram prediction') \
        if blocks['title_predict'] is not None else None
    train_author = checked_sparse(blocks['author_train'], len(train_ids), 'author Gram training') \
        if blocks['author_train'] is not None else None
    predict_author = checked_sparse(blocks['author_predict'], len(predict_ids),
                                    'author Gram prediction') \
        if blocks['author_predict'] is not None else None
    if (train_title is None) != (predict_title is None):
        raise ModelError('title Gram blocks are incomplete')
    if (train_author is None) != (predict_author is None):
        raise ModelError('author Gram blocks are incomplete')
    train_kernel, predict_kernel, title_train_gram, author_train_gram = mixed_kernels(
        semantic_train, semantic_predict,
        {'title_train': train_title, 'title_predict': predict_title,
         'author_train': train_author, 'author_predict': predict_author,
         'title_coefficient': blocks['title_coefficient'],
         'author_coefficient': blocks['author_coefficient']}, gamma,
        row_limit=row_limit)
    try:
        model = KernelRidge(alpha=float(alpha), kernel=settings['kernel'],
                            gamma=settings['gamma'] if 'gamma' in settings else None,
                            degree=settings['degree'], coef0=settings['coef0'])
    except (TypeError, ValueError) as exc:
        raise ModelError(f'unsupported BGE KRR settings: {exc}') from exc
    targets = two_targets(labels)
    try:
        model.fit(train_kernel, targets)
        values = np.asarray(model.predict(predict_kernel), dtype=np.float64)
    except (MemoryError, ValueError) as exc:
        raise ModelError(f'BGE KRR fit failed: {exc}') from exc
    if values.ndim != 2 or values.shape != (len(predict_ids), 2):
        raise ModelError('BGE KRR multi-output prediction shape mismatch')
    info = {
        'head': 'bge-mixed-krr', 'estimator': 'KernelRidge',
        'targets': ['Label', '1[Label>1]'],
        'parameters': {'alpha': float(alpha), 'gamma': float(gamma),
                       'title_coefficient': float(blocks['title_coefficient']),
                       'author_coefficient': float(blocks['author_coefficient'])},
        'settings': dict(settings), 'training_ids': list(train_ids),
        'prediction_ids': list(predict_ids),
        'training_fingerprint': boundary(train_ids, labels),
        'title_gram': title_train_gram is not None,
        'author_gram': author_train_gram is not None,
        'fit_intercept': False, 'centering': False,
        'postprocessing': 'none (raw rating and regression inclusion score)',
        'dtype': 'float64',
    }
    return HeadOutput(_finite(values[:, 0], len(predict_ids), 'BGE rating'),
                      _finite(values[:, 1], len(predict_ids), 'BGE inclusion'), info)
