"""Finalizer-scoped kernel adapters retaining the ordinary 1,898 default.

These helpers exist because confirmation and full-data fits legitimately exceed
the development row boundary.  They copy the accepted mathematical operation and
never densify a vocabulary matrix.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR

from ..models import ModelError, Prediction, _fit_ridge, _validate_prediction
from ..semantic_models import checked_boundary, gain_parameters


def rbf_kernel(left, right, gamma, row_limit):
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) \
            or not math.isfinite(gamma) or gamma <= 0:
        raise ModelError('RBF gamma must be explicit finite positive numeric')
    if row_limit not in (2196, 2494):
        raise ModelError('finalizer kernel scope must be 2,196 or 2,494 rows')
    left, right = left.astype(np.float64, copy=False), right.astype(np.float64, copy=False)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ModelError('RBF feature dimensions differ')
    if max(left.shape[0], right.shape[0]) > row_limit:
        raise ModelError(f'RBF matrix exceeds the finalizer {row_limit:,}-row scope')
    def norms(matrix):
        return np.einsum('ij,ij->i', matrix, matrix)
    dots = left @ right.T
    if sparse.issparse(dots):
        dots = dots.toarray()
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


def fit_gain_scoped(head, X_train, labels, X_predict, train_ids, predict_ids, *,
                    representation, parameters, config, row_limit):
    """Fit one declared gain head with an explicit finalizer row scope."""
    if parameters not in gain_parameters(config, head):
        raise ModelError(f'undeclared {head} parameter tuple: {parameters}')
    X_train, labels, X_predict, train_ids, predict_ids, boundary = checked_boundary(
        X_train, labels, X_predict, train_ids, predict_ids, representation)
    if head == 'ridge':
        from ..semantic_models import fit_gain
        return fit_gain(head, X_train, labels, X_predict, train_ids, predict_ids,
                        representation=representation, parameters=parameters,
                        config=config)
    y = np.asarray([(label - 1) / 4 for label in labels], dtype=np.float64)
    settings = dict(config['estimators'][head])
    train_kernel = rbf_kernel(X_train, X_train, parameters['gamma'], row_limit)
    predict_matrix = rbf_kernel(X_predict, X_train, parameters['gamma'], row_limit)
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
    if any(issubclass(item.category, ConvergenceWarning) for item in caught) \
            or getattr(model, 'fit_status_', 0) != 0:
        raise ModelError(f'{head} convergence failure')
    values = np.asarray(model.predict(predict_matrix), dtype=np.float64).ravel()
    prediction = Prediction(ids=predict_ids,
                            expected_gain=tuple(float(value) for value in values),
                            info={'head': head, 'estimator': type(model).__name__,
                                  'target': '(Label-1)/4',
                                  'representation': representation,
                                  'training_fingerprint': boundary,
                                  'training_ids': list(train_ids),
                                  'parameters': dict(parameters),
                                  'settings': settings, 'dtype': 'float64',
                                  'row_limit': row_limit,
                                  'postprocessing': 'none (raw gain)'})
    _validate_prediction(prediction)
    return prediction
