"""Deterministic inclusion estimators, grouped calibration folds and Platt scaling."""
from __future__ import annotations

from importlib.metadata import version
import math
import random
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

from ..splits import fingerprint, normalize_title
from .config import (BUDGET, CALIBRATION, FAMILIES, InclusionError, REGISTRY,
                     REGISTRY_BY_ID)


SOFTWARE = ('numpy', 'scipy', 'scikit-learn', 'threadpoolctl')


def software_versions():
    return {name: version(name) for name in SOFTWARE}


def candidate(identity):
    try:
        return dict(REGISTRY_BY_ID[identity])
    except (KeyError, TypeError) as exc:
        raise InclusionError(f'undeclared inclusion candidate {identity!r}') from exc


def family(identity):
    return candidate(identity)['family']


def preference_key(identity):
    row = candidate(identity)
    name = row['family']
    index = FAMILIES.index(name)
    parameters = row['parameters']
    if name == 'A':
        return (index, 0, 0.0, 0.0, identity)
    if name == 'B':
        weight = parameters['positive_weight']
        return (index, 0 if weight == 1 else 1, float(parameters['C']), 0.0, identity)
    if name == 'C':
        return (index, 0, float(parameters['C']), 0.0, identity)
    if name == 'D':
        return (index, 0, float(parameters['C']), float(parameters['gamma']), identity)
    return (index, 0, 0.0, 0.0, identity)


def candidate_feasibility(config):
    result = {}
    units = len([row for row in REGISTRY if row['family'] != 'A']) * 40
    base_fits = units * (CALIBRATION['folds'] + 1)
    budget_ok = (units <= BUDGET['max_candidate_boundary_units']
                 and base_fits <= BUDGET['max_base_fits'])
    for row in REGISTRY:
        identity = row['id']
        if row['family'] == 'A':
            result[identity] = {'feasible': True,
                                'reason': 'accepted native probabilities; zero fits'}
        elif row['family'] == 'E':
            minimum = 2 * row['parameters']['min_samples_leaf']
            feasible = budget_ok and min(config['population']['inner_fit'],
                                         config['population']['outer_fit']) >= minimum
            result[identity] = {
                'feasible': feasible,
                'reason': ('single shallow balanced tree within the declared budget'
                           if feasible else
                           'tree cannot satisfy min_samples_leaf in every boundary')}
        else:
            result[identity] = {'feasible': budget_ok,
                                'reason': 'declared estimator and grid within budget'}
    return result


def tree_feasibility(n_train, row):
    if row['family'] != 'E':
        raise InclusionError('tree feasibility is defined only for Candidate E')
    minimum = 2 * int(row['parameters']['min_samples_leaf'])
    if n_train < minimum:
        return {'feasible': False,
                'reason': f'only {n_train} training rows; need at least {minimum}'}
    return {'feasible': True, 'reason': 'sufficient training rows for a shallow tree'}


def calibration_folds(ids, labels, title_by_id, *, folds=3, seed=20261025):
    """Deterministic stratified group folds; repeated titles never split."""
    ids = tuple(ids)
    if len(ids) != len(set(ids)):
        raise InclusionError('duplicate calibration IDs')
    if folds < 2 or len(ids) < folds:
        raise InclusionError('invalid calibration fold count')
    groups = {}
    for identity in ids:
        if identity not in title_by_id:
            raise InclusionError(f'missing title group for calibration id {identity!r}')
        groups.setdefault(title_by_id[identity], []).append(identity)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    order = {key: index for index, key in enumerate(keys)}
    keys.sort(key=lambda key: (-len(groups[key]), order[key]))
    fold_ids = [[] for _ in range(folds)]
    totals = [0] * folds
    positives = [0] * folds

    for key in keys:
        members = sorted(groups[key])
        size = len(members)
        positive = sum(labels[identity] for identity in members)
        # Balance fold size first and positive count second; groups stay intact.
        chosen = min(range(folds),
                     key=lambda index: (totals[index] + size,
                                        positives[index] + positive, index))
        fold_ids[chosen].extend(members)
        totals[chosen] += size
        positives[chosen] += positive
    assignments = {}
    result = []
    for index, members in enumerate(fold_ids):
        members = sorted(members)
        if not members:
            raise InclusionError('empty calibration fold')
        observed = {labels[identity] for identity in members}
        if observed != {0, 1}:
            raise InclusionError('class-sparse calibration fold; no uncalibrated fallback')
        for identity in members:
            if identity in assignments:
                raise InclusionError('calibration ID assigned to multiple folds')
            assignments[identity] = index
        result.append({'fold': index, 'validation_ids': members,
                       'n': len(members),
                       'positive': sum(labels[identity] for identity in members),
                       'negative': sum(1 - labels[identity] for identity in members)})
    if len(assignments) != len(ids):
        raise InclusionError('calibration folds do not cover the training boundary')
    return {'folds': result, 'assignments': assignments,
            'grouping': 'normalized-title', 'stratification': 'binary-label',
            'seed': seed, 'n_folds': folds,
            'identity': fingerprint(result)}


def fit_platt(scores, labels):
    """Fixed one-dimensional Platt sigmoid with target smoothing."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if scores.ndim != 1 or labels.shape != scores.shape or not len(scores):
        raise InclusionError('invalid Platt calibration arrays')
    if not np.isfinite(scores).all() or set(np.unique(labels)) != {0, 1}:
        raise InclusionError('Platt calibration requires finite scores and both classes')
    positive = labels == 1
    n_positive, n_negative = int(positive.sum()), int((~positive).sum())
    target = np.where(positive, (n_positive + 1) / (n_positive + 2),
                      1 / (n_negative + 2))

    def objective(theta):
        a, b = theta
        z = a * scores + b
        return float(np.mean(np.logaddexp(0.0, z) - target * z))

    attempts = [
        ('BFGS', {'method': 'BFGS', 'options': {'maxiter': 10000, 'gtol': 1e-10}}),
        ('L-BFGS-B', {'method': 'L-BFGS-B',
                      'bounds': [(-100.0, 100.0), (-100.0, 100.0)],
                      'options': {'maxiter': 10000, 'ftol': 1e-15, 'gtol': 1e-12}}),
        ('Nelder-Mead', {'method': 'Nelder-Mead',
                         'options': {'maxiter': 20000, 'xatol': 1e-12, 'fatol': 1e-12}}),
    ]
    last = None
    for name, options in attempts:
        last = minimize(objective, np.array([1.0, 0.0]), **options)
        if (last.success and np.isfinite(last.x).all()
                and abs(float(last.x[0])) < 100.0 and abs(float(last.x[1])) < 100.0):
            break
    if last is None or not last.success or not np.isfinite(last.x).all():
        raise InclusionError(
            f'Platt calibration failed: {getattr(last, "message", "no attempt")}')
    a, b = float(last.x[0]), float(last.x[1])
    if a <= 0:
        raise InclusionError('non-monotone Platt slope; raw scores are not positively oriented')
    return {'a': a, 'b': b, 'success': True, 'iterations': int(last.nit),
            'objective': float(last.fun), 'target_smoothing': True,
            'optimizer': name, 'bounds': list(CALIBRATION['bounds']),
            'identity': fingerprint({'a': a, 'b': b})}


def platt_probability(scores, parameters):
    a, b = float(parameters['a']), float(parameters['b'])
    values = expit(a * np.asarray(scores, dtype=np.float64) + b)
    return np.clip(values, 1e-12, 1.0 - 1e-12)


def build_estimator(row):
    name = row['family']
    parameters = dict(row['parameters'])
    if name == 'A':
        raise InclusionError('Candidate A is imported and must never be fitted')
    if name == 'B':
        weight = parameters.pop('positive_weight')
        class_weight = parameters.pop('class_weight')
        if class_weight is not None:
            class_weight = {int(key): int(value) for key, value in class_weight.items()}
        if weight == 1 and class_weight is not None:
            raise InclusionError('unweighted logistic must not declare class weights')
        return LogisticRegression(class_weight=class_weight, **parameters)
    if name == 'C':
        return LinearSVC(**parameters)
    if name == 'D':
        return SVC(**parameters)
    if name == 'E':
        return DecisionTreeClassifier(**parameters)
    raise InclusionError(f'undeclared candidate family {name!r}')


def _raw_scores(estimator, matrix, row):
    if row['raw_output'] == 'probability':
        if not hasattr(estimator, 'predict_proba'):
            raise InclusionError('declared probability estimator lacks predict_proba')
        return np.asarray(estimator.predict_proba(matrix)[:, 1], dtype=np.float64)
    if row['raw_output'] == 'decision_score':
        if not hasattr(estimator, 'decision_function'):
            raise InclusionError('declared score estimator lacks decision_function')
        return np.asarray(estimator.decision_function(matrix), dtype=np.float64).ravel()
    raise InclusionError('undeclared raw output kind')


def fit_scores(row, X_train, y_train, X_predict):
    y_train = np.asarray(y_train, dtype=np.int64)
    if set(np.unique(y_train)) != {0, 1}:
        raise InclusionError('single-class training boundary')
    if row['family'] == 'E':
        feasibility = tree_feasibility(len(y_train), row)
        if not feasibility['feasible']:
            raise InclusionError(feasibility['reason'])
    estimator = build_estimator(row)
    estimator.fit(X_train, y_train)
    scores = _raw_scores(estimator, X_predict, row)
    if not np.isfinite(scores).all():
        raise InclusionError('nonfinite estimator output')
    return scores, estimator


def fit_calibrated(row, X_train, y_train, X_predict, train_ids, folds):
    """Fit calibration folds, Platt map and the final base estimator."""
    if row['calibration'] != 'platt-grouped-3fold':
        raise InclusionError('only declared grouped Platt calibration is permitted')
    y_train = np.asarray(y_train, dtype=np.int64)
    if set(np.unique(y_train)) != {0, 1}:
        raise InclusionError('single-class training boundary')
    train_ids = tuple(train_ids)
    if len(train_ids) != len(y_train):
        raise InclusionError('training IDs and labels differ')
    position = {identity: index for index, identity in enumerate(train_ids)}
    oof = np.empty(len(y_train), dtype=np.float64)
    filled = np.zeros(len(y_train), dtype=bool)
    receipts = []
    for fold in folds['folds']:
        validation = np.asarray([position[identity] for identity in fold['validation_ids']],
                                dtype=np.int64)
        training = np.setdiff1d(np.arange(len(y_train)), validation, assume_unique=True)
        if len(training) == 0:
            raise InclusionError('empty calibration training subset')
        scores, _ = fit_scores(row, X_train[training], y_train[training], X_train[validation])
        oof[validation] = scores
        filled[validation] = True
        receipts.append({'fold': fold['fold'], 'n_train': int(len(training)),
                         'n_validation': int(len(validation)),
                         'positive': int(y_train[validation].sum())})
    if not filled.all():
        raise InclusionError('calibration folds left rows unscored')
    parameters = fit_platt(oof, y_train)
    full_scores, estimator = fit_scores(row, X_train, y_train, X_predict)
    probabilities = platt_probability(full_scores, parameters)
    return {
        'raw_scores': [float(value) for value in full_scores],
        'raw_kind': row['raw_output'],
        'native_probability': ([float(value) for value in full_scores]
                               if row['raw_output'] == 'probability' else None),
        'p_positive': [float(value) for value in probabilities],
        'calibration': parameters,
        'oof_scores': [float(value) for value in oof],
        'fold_receipts': receipts,
        'fit_counts': {'calibration_folds': len(folds['folds']), 'final_fits': 1,
                       'platt_fits': 1, 'base_fits': len(folds['folds']) + 1},
        'estimator': type(estimator).__name__,
    }


def folds_for_boundary(train_ids, labels, records):
    titles = {identity: normalize_title(records[identity].title) for identity in train_ids}
    return calibration_folds(train_ids, labels, titles)
