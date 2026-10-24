"""Float64 semantic supervised heads; vocabulary matrices stay sparse.

RBF kernels use explicit numeric gamma on normalized row representations and
bounded precomputed Gram matrices, never dense vocabulary-by-paper blocks.

Checked against scikit-learn 1.9.1 documentation: Ridge uses lsqr/intercept,
tol=1e-6 and max_iter=1000. KernelRidge uses precomputed RBF and has no fitted
intercept or centering. SVR uses precomputed RBF, epsilon=.1, tol=1e-6,
max_iter=100000, shrinking=True, cache_size=256 MiB. Its default degree/coef0
are unused for precomputed kernels. Inclusion uses deterministic newton-cg,
L2 via l1_ratio=0, C=1, intercept, no class weights, tol=1e-6/max_iter=1000.
These separate regression/inclusion bundles are not multiclass probabilities.
"""
from __future__ import annotations

import math
from dataclasses import replace
from itertools import product
import warnings

import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR

from .models import (ModelError, Prediction, _fit_ridge, _labels,
                     _validate_prediction, fit_predict)
from .semantic import HEADS, REPRESENTATIONS
from .splits import fingerprint


def checked_matrix(matrix, name):
    if not (sparse.issparse(matrix) or isinstance(matrix, np.ndarray)):
        raise ModelError(f'{name} must be a numeric dense/sparse matrix')
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1]:
        raise ModelError(f'{name} dimensions must be nonempty and two-dimensional')
    matrix = matrix.astype(np.float64, copy=False)
    values = matrix.data if sparse.issparse(matrix) else matrix
    if not np.isfinite(values).all():
        raise ModelError(f'{name} contains nonfinite values')
    return matrix


def rbf_kernel(left, right, gamma):
    """Return left-row × right-row similarities, at most 1,898² float64."""
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or gamma <= 0:
        raise ModelError('RBF gamma must be explicit finite positive numeric')
    left, right = checked_matrix(left, 'kernel left'), checked_matrix(right, 'kernel right')
    if left.shape[1] != right.shape[1]:
        raise ModelError('RBF feature dimensions differ')
    if max(left.shape[0], right.shape[0]) > 1898:
        raise ModelError('RBF Gram matrix exceeds the declared 1,898-row boundary')
    def norms(matrix):
        return (np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
                if sparse.issparse(matrix) else np.einsum('ij,ij->i', matrix, matrix))
    dots = left @ right.T
    if sparse.issparse(dots):
        dots = dots.toarray()  # Bounded Gram matrix, never the vocabulary matrix.
    squared = norms(left)[:, None] + norms(right)[None, :] - 2.0 * np.asarray(dots)
    if not np.isfinite(squared).all():
        raise ModelError('RBF squared distances are nonfinite')
    scale = max(1.0, float(np.max(norms(left))), float(np.max(norms(right))))
    if np.min(squared) < -1e-12 * scale:
        raise ModelError('RBF squared distances negative beyond roundoff')
    np.maximum(squared, 0.0, out=squared)
    np.multiply(squared, -float(gamma), out=squared)
    np.exp(squared, out=squared)
    return squared


def gain_parameters(config, head):
    if head not in HEADS:
        raise ModelError(f'unknown semantic gain head {head!r}')
    grid = config['grids'][head]
    keys = tuple(grid)
    return tuple(dict(zip(keys, values)) for values in product(*(grid[k] for k in keys)))


def checked_boundary(X_train, labels, X_predict, train_ids, predict_ids, representation):
    X_train = checked_matrix(X_train, 'training')
    X_predict = checked_matrix(X_predict, 'prediction')
    labels = _labels(labels, X_train.shape[0], 'training')
    train_ids, predict_ids = tuple(train_ids), tuple(predict_ids)
    for ids, matrix, name in ((train_ids, X_train, 'training'),
                              (predict_ids, X_predict, 'prediction')):
        if len(ids) != matrix.shape[0] or len(ids) != len(set(ids)) or any(
                not isinstance(i, str) or not i.strip() for i in ids):
            raise ModelError(f'{name} matrix/ID identities differ or contain duplicates')
    if set(train_ids) & set(predict_ids):
        raise ModelError('training and prediction IDs overlap')
    if X_train.shape[1] != X_predict.shape[1]:
        raise ModelError('training and prediction feature dimensions differ')
    if representation not in REPRESENTATIONS:
        raise ModelError('unknown semantic representation')
    boundary = fingerprint({'train_ids': train_ids, 'labels': labels})
    return X_train, labels, X_predict, train_ids, predict_ids, boundary


def fit_gain(head, X_train, labels, X_predict, train_ids, predict_ids, *,
             representation, parameters, config):
    """Fit one declared gain regressor; raw extrapolations are never clipped."""
    if parameters not in gain_parameters(config, head):
        raise ModelError(f'undeclared {head} parameter tuple: {parameters}')
    X_train, labels, X_predict, train_ids, predict_ids, boundary = checked_boundary(
        X_train, labels, X_predict, train_ids, predict_ids, representation)
    y = np.asarray([(label - 1) / 4 for label in labels], dtype=np.float64)
    settings = dict(config['estimators'][head])
    if head == 'ridge':
        model = _fit_ridge(X_train, y, parameters['alpha'], settings)
        predict_matrix = X_predict
    else:
        train_kernel = rbf_kernel(X_train, X_train, parameters['gamma'])
        predict_matrix = rbf_kernel(X_predict, X_train, parameters['gamma'])
        if head == 'kernel-ridge':
            model = KernelRidge(alpha=parameters['alpha'], kernel='precomputed')
        else:
            model = SVR(C=parameters['C'], **settings)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                model.fit(train_kernel, y)
            except ValueError as exc:
                raise ModelError(f'{head} fit failed: {exc}') from exc
        if any(issubclass(item.category, ConvergenceWarning) for item in caught) or getattr(model, 'fit_status_', 0) != 0:
            raise ModelError(f'{head} convergence failure')
    values = np.asarray(model.predict(predict_matrix), dtype=np.float64).ravel()
    prediction = Prediction(ids=predict_ids, expected_gain=tuple(float(v) for v in values), info={
        'head': head, 'estimator': type(model).__name__, 'target': '(Label-1)/4',
        'representation': representation, 'training_fingerprint': boundary,
        'training_ids': list(train_ids), 'parameters': dict(parameters),
        'settings': settings, 'dtype': 'float64', 'postprocessing': 'none (raw gain)',
    })
    _validate_prediction(prediction)
    return prediction


def fit_inclusion(X_train, labels, X_predict, train_ids, predict_ids, *, representation, config):
    """One fixed genuine binary head, shared across all gain heads per boundary."""
    X_train, labels, X_predict, train_ids, predict_ids, boundary = checked_boundary(
        X_train, labels, X_predict, train_ids, predict_ids, representation)
    settings = dict(config['estimators']['inclusion'])
    C = settings.pop('C')
    if C != 1:
        raise ModelError('semantic inclusion C is fixed at 1')
    prediction = fit_predict('binary-logistic', X_train, labels, X_predict, predict_ids,
                             hyperparameter=C, estimators={'logistic': settings})
    return Prediction(ids=prediction.ids, p_positive=prediction.p_positive, info={
        **prediction.info, 'head': 'inclusion', 'representation': representation,
        'training_ids': list(train_ids), 'training_fingerprint': boundary,
        'settings': settings, 'dtype': 'float64'})


def bundle_predictions(gain, inclusion):
    """Assemble only matching independently supervised outputs; never refit."""
    _validate_prediction(gain)
    _validate_prediction(inclusion)
    if gain.expected_gain is None or gain.p_positive is not None:
        raise ModelError('gain bundle component must contain raw gain only')
    if inclusion.p_positive is None or inclusion.expected_gain is not None:
        raise ModelError('inclusion bundle component must contain genuine probabilities only')
    if gain.ids != inclusion.ids:
        raise ModelError('semantic bundle prediction IDs/order differ')
    for key in ('representation', 'training_fingerprint', 'training_ids'):
        if not gain.info.get(key) or gain.info[key] != inclusion.info.get(key):
            raise ModelError(f'semantic bundle {key} boundary mismatch')
    if gain.info.get('head') not in HEADS or inclusion.info.get('head') != 'inclusion':
        raise ModelError('unknown semantic bundle head identity')
    model_id = f"semantic-{gain.info['head']}"
    prediction = Prediction(ids=gain.ids, expected_gain=gain.expected_gain,
                            p_positive=inclusion.p_positive, info={
        'model_id': model_id, 'representation': gain.info['representation'],
        'training_fingerprint': gain.info['training_fingerprint'],
        'training_ids': list(gain.info['training_ids']),
        'gain': dict(gain.info), 'inclusion': dict(inclusion.info),
        'blend_gain_transform': 'clip(raw_gain,0,1)', 'ordering': 'raw_gain',
    })
    _validate_prediction(prediction)
    return prediction


def validate_bundle(prediction):
    _validate_prediction(prediction)
    try:
        rebuilt = bundle_predictions(
            Prediction(prediction.ids, expected_gain=prediction.expected_gain,
                       info=prediction.info['gain']),
            Prediction(prediction.ids, p_positive=prediction.p_positive,
                       info=prediction.info['inclusion']))
    except (KeyError, TypeError) as exc:
        raise ModelError('missing explicit semantic dual-head bundle provenance') from exc
    if prediction != rebuilt:
        raise ModelError('semantic bundle provenance does not match component boundaries')
    return prediction


def apply_semantic_policy(prediction, policy_family, **parameters):
    from .selection import apply_policy
    validate_bundle(prediction)
    if policy_family == 'top-blend':
        if parameters.get('alpha') not in (0.25, 0.5, 0.75):
            raise ModelError('semantic blend permits only the three declared interior alphas')
        clipped = {identity: min(1.0, max(0.0, value))
                   for identity, value in zip(prediction.ids, prediction.expected_gain)}
        result = apply_policy(prediction.ids, prediction.utilities(), prediction.info['model_id'],
                              policy_family, blend_gain=clipped, **parameters)
        return replace(result, blend_gain_transform='clip(raw_gain,0,1)')
    return apply_policy(prediction.ids, prediction.utilities(), prediction.info['model_id'],
                        policy_family, **parameters)
