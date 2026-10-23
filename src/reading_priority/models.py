"""Supervised estimator adapters with explicit target and utility semantics.

The feature matrix is always supplied already folded-fitted. Labels are supplied
only for the training rows. Prediction interfaces never receive labels or final
holdout records. Binary Logistic Regression emits P(Label>1); Ridge emits the raw
normalized gain (possibly outside [0,1]); multiclass Logistic Regression aligns
probability columns by class identity and derives both utilities.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import warnings

import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge


MODEL_IDS = ('binary-logistic', 'gain-ridge', 'multiclass-logistic')
UTILITY_FIELDS = ('p_positive', 'expected_gain')


class ModelError(ValueError):
    """An estimator could not produce a valid, complete prediction."""


@dataclass(frozen=True)
class Prediction:
    ids: tuple[str, ...]
    p_positive: tuple[float, ...] | None = None
    expected_gain: tuple[float, ...] | None = None
    class_probabilities: tuple[tuple[float, ...], ...] | None = None
    absent_classes: tuple[int, ...] = ()
    info: dict = field(default_factory=dict)

    def utilities(self):
        result = {}
        if self.p_positive is not None:
            result['p_positive'] = dict(zip(self.ids, self.p_positive))
        if self.expected_gain is not None:
            result['expected_gain'] = dict(zip(self.ids, self.expected_gain))
        return result

    def payload(self):
        return {
            'ids': list(self.ids),
            'p_positive': None if self.p_positive is None else list(self.p_positive),
            'expected_gain': None if self.expected_gain is None else list(self.expected_gain),
            'class_probabilities': (None if self.class_probabilities is None else
                                    [list(row) for row in self.class_probabilities]),
            'absent_classes': list(self.absent_classes),
            'info': dict(self.info),
        }


def prediction_from_payload(payload):
    if not isinstance(payload, dict) or set(payload) != {
            'ids', 'p_positive', 'expected_gain', 'class_probabilities',
            'absent_classes', 'info'}:
        raise ModelError('invalid prediction payload fields')
    ids = tuple(payload['ids'])
    p_positive = payload['p_positive']
    expected_gain = payload['expected_gain']
    class_probabilities = payload['class_probabilities']
    prediction = Prediction(
        ids=ids,
        p_positive=None if p_positive is None else tuple(float(value) for value in p_positive),
        expected_gain=None if expected_gain is None else tuple(float(value) for value in expected_gain),
        class_probabilities=(None if class_probabilities is None else
                             tuple(tuple(float(value) for value in row)
                                   for row in class_probabilities)),
        absent_classes=tuple(payload['absent_classes']), info=dict(payload['info']))
    _validate_prediction(prediction)
    return prediction


def _check_matrix(matrix, rows, name):
    if not sparse.issparse(matrix) and not isinstance(matrix, np.ndarray):
        raise ModelError(f'{name} must be a sparse or dense matrix')
    if matrix.shape[0] != rows:
        raise ModelError(f'{name} has {matrix.shape[0]} rows, expected {rows}')
    values = matrix.data if sparse.issparse(matrix) else matrix
    if values.size and not np.isfinite(values).all():
        raise ModelError(f'{name} contains nonfinite values')


def _labels(labels, count, name):
    values = list(labels)
    if len(values) != count:
        raise ModelError(f'{name} labels do not match training rows')
    result = []
    for label in values:
        if type(label) is not int or label not in range(1, 6):
            raise ModelError(f'{name}: invalid rating {label!r}')
        result.append(label)
    return result


def _key(value):
    return f'{value:g}'


def _fit_logistic(X, y, hyperparameter, settings):
    model = LogisticRegression(
        C=float(hyperparameter), solver=settings['solver'], tol=settings['tol'],
        max_iter=settings['max_iter'], l1_ratio=settings['l1_ratio'],
        class_weight=settings['class_weight'], fit_intercept=settings['fit_intercept'])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            model.fit(X, y)
        except ValueError as exc:
            raise ModelError(f'logistic fit failed: {exc}') from exc
    convergence = [str(item.message) for item in caught
                   if issubclass(item.category, ConvergenceWarning)]
    if convergence:
        raise ModelError(f'logistic convergence failure: {convergence[0]}')
    return model


def _fit_ridge(X, y, hyperparameter, settings):
    model = Ridge(alpha=float(hyperparameter), solver=settings['solver'],
                  tol=settings['tol'], max_iter=settings['max_iter'],
                  fit_intercept=settings['fit_intercept'])
    try:
        model.fit(X, y)
    except ValueError as exc:
        raise ModelError(f'ridge fit failed: {exc}') from exc
    iterations = getattr(model, 'n_iter_', None)
    if iterations is not None and max(np.ravel(iterations)) >= settings['max_iter']:
        raise ModelError(f"ridge convergence failure: n_iter_={np.ravel(iterations).tolist()} "
                         f"reached max_iter={settings['max_iter']}")
    return model


def _validate_prediction(prediction):
    ids = prediction.ids
    if any(not isinstance(identity, str) or not identity.strip() for identity in ids):
        raise ModelError('prediction ids must be nonempty strings')
    if len(ids) != len(set(ids)):
        raise ModelError('duplicate prediction ids')
    fields = [field for field in UTILITY_FIELDS if getattr(prediction, field) is not None]
    if not fields:
        raise ModelError('prediction has no utility output')
    for field in fields:
        values = getattr(prediction, field)
        if len(values) != len(ids):
            raise ModelError(f'{field} length mismatch')
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
                raise ModelError(f'{field} contains a non-numeric value')
            if not math.isfinite(float(value)):
                raise ModelError(f'{field} contains a nonfinite value')
        if field == 'p_positive' and any(not 0.0 <= float(value) <= 1.0 for value in values):
            raise ModelError('p_positive outside [0,1]')
    if prediction.class_probabilities is not None:
        if len(prediction.class_probabilities) != len(ids):
            raise ModelError('class probability length mismatch')
        for row in prediction.class_probabilities:
            if len(row) != 5:
                raise ModelError('class probability rows must cover ratings 1-5')
            if any(isinstance(value, bool) or not math.isfinite(float(value)) or value < 0
                   for value in row):
                raise ModelError('invalid class probability')
            if abs(math.fsum(row) - 1.0) > 1e-6:
                raise ModelError(f'class probabilities do not sum to one: {math.fsum(row)}')


def fit_predict(model_id, X_train, train_labels, X_predict, predict_ids, *,
                hyperparameter, estimators, probability_tolerance=1e-8):
    """Fit one estimator on training rows and predict unlabelled rows."""
    if model_id not in MODEL_IDS:
        raise ModelError(f'unknown model {model_id!r}')
    labels = _labels(train_labels, X_train.shape[0], 'training')
    ids = tuple(predict_ids)
    if len(ids) != X_predict.shape[0]:
        raise ModelError('prediction ids do not match rows')
    _check_matrix(X_train, X_train.shape[0], 'training matrix')
    _check_matrix(X_predict, X_predict.shape[0], 'prediction matrix')
    if X_train.shape[1] == 0 or X_predict.shape[1] != X_train.shape[1]:
        raise ModelError('feature dimensions are empty or inconsistent')

    if model_id == 'binary-logistic':
        settings = estimators['logistic']
        y = np.asarray([1 if label > 1 else 0 for label in labels], dtype=np.int64)
        if len(set(y.tolist())) < 2:
            raise ModelError('insufficient classes for binary logistic: one target class')
        model = _fit_logistic(X_train, y, hyperparameter, settings)
        if tuple(int(value) for value in model.classes_) != (0, 1):
            raise ModelError(f'unexpected binary class identities {model.classes_.tolist()}')
        probabilities = model.predict_proba(X_predict)[:, 1]
        if not np.isfinite(probabilities).all():
            raise ModelError('binary probabilities are nonfinite')
        if (probabilities < 0).any() or (probabilities > 1).any():
            raise ModelError('binary probabilities outside [0,1]')
        prediction = Prediction(
            ids=ids, p_positive=tuple(float(value) for value in probabilities),
            info={'estimator': 'LogisticRegression', 'target': '1[Label>1]',
                  'hyperparameter': float(hyperparameter), 'C': float(hyperparameter),
                  'solver': settings['solver'], 'tol': settings['tol'],
                  'max_iter': settings['max_iter'],
                  'n_iter': np.ravel(model.n_iter_).tolist(),
                  'n_features': int(X_train.shape[1]), 'classes': [0, 1]})
        _validate_prediction(prediction)
        return prediction

    if model_id == 'gain-ridge':
        settings = estimators['ridge']
        y = np.asarray([(label - 1) / 4.0 for label in labels], dtype=np.float64)
        model = _fit_ridge(X_train, y, hyperparameter, settings)
        values = np.asarray(model.predict(X_predict), dtype=np.float64).ravel()
        if values.shape[0] != len(ids) or not np.isfinite(values).all():
            raise ModelError('ridge predictions are nonfinite or misaligned')
        prediction = Prediction(
            ids=ids, expected_gain=tuple(float(value) for value in values),
            info={'estimator': 'Ridge', 'target': '(Label-1)/4',
                  'hyperparameter': float(hyperparameter), 'alpha': float(hyperparameter),
                  'solver': settings['solver'], 'tol': settings['tol'],
                  'max_iter': settings['max_iter'],
                  'n_iter': None if getattr(model, 'n_iter_', None) is None else
                  np.ravel(model.n_iter_).tolist(),
                  'n_features': int(X_train.shape[1])})
        _validate_prediction(prediction)
        return prediction

    settings = estimators['logistic']
    y = np.asarray(labels, dtype=np.int64)
    if len(set(y.tolist())) < 2:
        raise ModelError('insufficient classes for multiclass logistic: one target class')
    model = _fit_logistic(X_train, y, hyperparameter, settings)
    classes = [int(value) for value in model.classes_]
    if any(value not in range(1, 6) for value in classes):
        raise ModelError(f'invalid multiclass identities {classes}')
    raw = model.predict_proba(X_predict)
    if raw.shape != (len(ids), len(classes)):
        raise ModelError('multiclass probability shape mismatch')
    absent = tuple(value for value in range(1, 6) if value not in classes)
    rows, p_positive, expected_gain = [], [], []
    max_sum_error = 0.0
    for raw_row in raw:
        mapped = [0.0] * 5
        for column, rating in enumerate(classes):
            mapped[rating - 1] = float(raw_row[column])
        total = math.fsum(mapped)
        max_sum_error = max(max_sum_error, abs(total - 1.0))
        if not math.isfinite(total) or abs(total - 1.0) > probability_tolerance:
            raise ModelError(f'multiclass probabilities do not sum to one: {total}')
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in mapped):
            raise ModelError('invalid multiclass probability value')
        rows.append(tuple(mapped))
        p_positive.append(math.fsum(mapped[1:]))
        expected_gain.append(math.fsum(mapped[rating - 1] * (rating - 1) / 4.0
                                       for rating in range(1, 6)))
    prediction = Prediction(
        ids=ids, p_positive=tuple(p_positive), expected_gain=tuple(expected_gain),
        class_probabilities=tuple(rows), absent_classes=absent,
        info={'estimator': 'LogisticRegression', 'target': 'Label 1..5',
              'hyperparameter': float(hyperparameter), 'C': float(hyperparameter),
              'solver': settings['solver'], 'tol': settings['tol'],
              'max_iter': settings['max_iter'],
              'n_iter': np.ravel(model.n_iter_).tolist(),
              'n_features': int(X_train.shape[1]), 'classes': classes,
              'absent_classes': list(absent),
              'probability_sum_max_error': max_sum_error})
    _validate_prediction(prediction)
    return prediction
