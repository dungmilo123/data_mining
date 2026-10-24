"""Immutable historical prediction records and aligned ensemble arithmetic.

Ratings and inclusion scores are finite raw regression outputs, never
probabilities.  Components must share ordered IDs and training boundaries;
encoder-specific feature/embedding provenance remains distinct.  No component
selection or clipping occurs before the final historical policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


class PredictionError(ValueError):
    """Invalid historical prediction identity or arithmetic."""


@dataclass(frozen=True)
class HistoricalPrediction:
    ids: tuple[str, ...]
    rating: tuple[float, ...]
    inclusion: tuple[float, ...]
    info: dict = field(default_factory=dict)

    def payload(self):
        return {'ids': list(self.ids), 'rating': list(self.rating),
                'inclusion': list(self.inclusion), 'info': dict(self.info)}

    def validate(self):
        if not isinstance(self.ids, tuple) or not self.ids:
            raise PredictionError('historical prediction requires nonempty IDs')
        if len(self.ids) != len(set(self.ids)) or any(
                not isinstance(identity, str) or not identity.strip()
                for identity in self.ids):
            raise PredictionError('historical prediction IDs must be unique nonempty strings')
        for name, values in (('rating', self.rating), ('inclusion', self.inclusion)):
            if not isinstance(values, tuple) or len(values) != len(self.ids):
                raise PredictionError(f'{name} length/ID alignment differs')
            for value in values:
                if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
                    raise PredictionError(f'{name} contains a non-numeric value')
                if not math.isfinite(float(value)):
                    raise PredictionError(f'{name} contains a nonfinite value')
        if not isinstance(self.info, dict):
            raise PredictionError('historical prediction info must be a mapping')
        for key in ('component', 'training_ids', 'training_fingerprint',
                    'feature_fingerprint', 'embedding_identity', 'provenance'):
            if key not in self.info:
                raise PredictionError(f'historical prediction lacks {key}')
        if list(self.info['training_ids']) == []:
            raise PredictionError('historical prediction training boundary is empty')
        return self


def from_payload(payload):
    if not isinstance(payload, dict) or set(payload) != {
            'ids', 'rating', 'inclusion', 'info'}:
        raise PredictionError('invalid historical prediction payload fields')
    prediction = HistoricalPrediction(
        ids=tuple(payload['ids']),
        rating=tuple(float(value) for value in payload['rating']),
        inclusion=tuple(float(value) for value in payload['inclusion']),
        info=dict(payload['info']))
    return prediction.validate()


def _same_boundary(left, right):
    if list(left.info['prediction_ids']) != list(right.info['prediction_ids']):
        raise PredictionError('component prediction IDs/order differ')
    if (left.info['training_fingerprint'] != right.info['training_fingerprint']
            or list(left.info['training_ids']) != list(right.info['training_ids'])):
        raise PredictionError('component prediction training boundaries differ')


def _blend_vectors(left, right, left_weight, right_weight, name):
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        raise PredictionError(f'{name} component shapes differ')
    values = float(left_weight) * a + float(right_weight) * b
    if not np.isfinite(values).all():
        raise PredictionError(f'{name} blend produced nonfinite values')
    return tuple(float(value) for value in values)


def mpnet_component(svr, inclusion_krr, lexical, *, variant, embedding_identity,
                    embedding_payload, feature_provenance):
    """Equal SVR/lexical rating and KRR/lexical inclusion sub-blends."""
    svr, inclusion_krr, lexical = svr.validate(), inclusion_krr.validate(), lexical.validate()
    if svr.rating is None or svr.inclusion is not None:
        raise PredictionError('MPNet SVR must contain rating only')
    if inclusion_krr.inclusion is None or inclusion_krr.rating is not None:
        raise PredictionError('MPNet inclusion KRR must contain inclusion only')
    if lexical.rating is None or lexical.inclusion is None:
        raise PredictionError('lexical Ridge must contain both outputs')
    for other in (inclusion_krr, lexical):
        _same_boundary(svr, other)
    if svr.info['head'] != 'mpnet-svr':
        raise PredictionError('wrong MPNet SVR head identity')
    if inclusion_krr.info['head'] != 'mpnet-inclusion-krr':
        raise PredictionError('wrong MPNet inclusion head identity')
    if lexical.info['head'] != 'lexical-ridge':
        raise PredictionError('wrong shared lexical head identity')
    rating = _blend_vectors(svr.rating, lexical.rating, 0.5, 0.5, 'MPNet rating')
    inclusion = _blend_vectors(inclusion_krr.inclusion, lexical.inclusion,
                               0.5, 0.5, 'MPNet inclusion')
    info = {
        'component': 'mpnet', 'encoder': 'mpnet', 'variant': variant,
        'training_ids': list(svr.info['training_ids']),
        'training_fingerprint': svr.info['training_fingerprint'],
        'feature_fingerprint': feature_provenance['prediction_fingerprint']
        if 'prediction_fingerprint' in feature_provenance else feature_provenance,
        'feature_provenance': dict(feature_provenance),
        'embedding_identity': embedding_identity,
        'embedding_payload': embedding_payload,
        'targets': ['Label', '1[Label>1]'],
        'sub_blends': {'rating': {'svr': 0.5, 'lexical': 0.5},
                       'inclusion': {'krr': 0.5, 'lexical': 0.5}},
        'provenance': {'svr': dict(svr.info), 'inclusion_krr': dict(inclusion_krr.info),
                       'lexical': dict(lexical.info)},
        'postprocessing': 'none (raw unbounded outputs)',
    }
    return HistoricalPrediction(tuple(svr.info['prediction_ids']), rating, inclusion,
                                info).validate()


def bge_component(krr, *, variant, embedding_identity, embedding_payload,
                  feature_provenance):
    krr = krr.validate()
    if krr.info['head'] != 'bge-mixed-krr':
        raise PredictionError('wrong BGE mixed KRR head identity')
    if krr.rating is None or krr.inclusion is None:
        raise PredictionError('BGE component requires both outputs')
    info = {
        'component': 'bge', 'encoder': 'bge', 'variant': variant,
        'training_ids': list(krr.info['training_ids']),
        'training_fingerprint': krr.info['training_fingerprint'],
        'feature_fingerprint': feature_provenance['prediction_fingerprint']
        if 'prediction_fingerprint' in feature_provenance else feature_provenance,
        'feature_provenance': dict(feature_provenance),
        'embedding_identity': embedding_identity,
        'embedding_payload': embedding_payload,
        'targets': ['Label', '1[Label>1]'],
        'sub_blends': {},
        'provenance': {'mixed_krr': dict(krr.info)},
        'postprocessing': 'none (raw unbounded outputs)',
    }
    return HistoricalPrediction(tuple(krr.info['prediction_ids']), krr.rating,
                                krr.inclusion, info).validate()


def combine(components, weights):
    """Source-ordered final arithmetic over aligned MPNet/BGE components."""
    if set(components) != {'mpnet', 'bge'}:
        raise PredictionError('final combination requires exactly MPNet and BGE')
    if set(weights) != {'mpnet', 'bge'}:
        raise PredictionError('final weights must name MPNet and BGE')
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(float(value)) for value in weights.values()):
        raise PredictionError('final weights must be finite numeric values')
    if not math.isclose(float(weights['mpnet']) + float(weights['bge']), 1.0,
                        abs_tol=0.0):
        raise PredictionError('final component weights must sum to one')
    mpnet, bge = components['mpnet'].validate(), components['bge'].validate()
    if list(mpnet.ids) != list(bge.ids):
        raise PredictionError('final component prediction IDs/order differ')
    if (mpnet.info['training_fingerprint'] != bge.info['training_fingerprint']
            or list(mpnet.info['training_ids']) != list(bge.info['training_ids'])):
        raise PredictionError('final component training boundaries differ')
    if mpnet.info['component'] != 'mpnet' or bge.info['component'] != 'bge':
        raise PredictionError('final component identity mismatch')
    if mpnet.info.get('encoder') != 'mpnet' or bge.info.get('encoder') != 'bge':
        raise PredictionError('encoder-specific provenance is not distinct')
    if mpnet.info['feature_fingerprint'] == bge.info['feature_fingerprint']:
        raise PredictionError('encoder-specific feature provenance is not distinct')
    order = ('mpnet', 'bge')
    rating_terms = [float(weights[name]) * np.asarray(components[name].rating,
                                                      dtype=np.float64)
                    for name in order]
    inclusion_terms = [float(weights[name]) * np.asarray(components[name].inclusion,
                                                         dtype=np.float64)
                       for name in order]
    rating = 0.0 + rating_terms[0] + rating_terms[1]
    inclusion = 0.0 + inclusion_terms[0] + inclusion_terms[1]
    if not (np.isfinite(rating).all() and np.isfinite(inclusion).all()):
        raise PredictionError('final combination produced nonfinite values')
    info = {
        'component': 'final-ensemble', 'variant': mpnet.info['variant'],
        'training_ids': list(mpnet.info['training_ids']),
        'training_fingerprint': mpnet.info['training_fingerprint'],
        'feature_fingerprint': {
            'mpnet': mpnet.info['feature_fingerprint'],
            'bge': bge.info['feature_fingerprint']},
        'embedding_identity': {
            'mpnet': mpnet.info['embedding_identity'],
            'bge': bge.info['embedding_identity']},
        'embedding_payload': {
            'mpnet': mpnet.info['embedding_payload'],
            'bge': bge.info['embedding_payload']},
        'targets': ['Label', '1[Label>1]'],
        'weights': {name: float(weights[name]) for name in order},
        'arithmetic_order': list(order),
        'provenance': {name: dict(components[name].info) for name in order},
        'postprocessing': 'none (raw unbounded outputs)',
    }
    return HistoricalPrediction(tuple(mpnet.ids), tuple(float(v) for v in rating),
                                tuple(float(v) for v in inclusion), info).validate()


def from_saved_classical(row, *, outer_id, role):
    """Convert saved classical utilities into rating/inclusion control inputs."""
    payload = row.get('predictions')
    if not isinstance(payload, dict) or set(payload) != {'ids', 'expected_gain', 'p_positive'}:
        raise PredictionError('saved classical prediction payload differs')
    ids = tuple(payload['ids'])
    gain = payload['expected_gain']
    probability = payload['p_positive']
    if ids != tuple(sorted(ids)):
        raise PredictionError('saved classical IDs are not canonical')
    if gain is None or probability is None:
        raise PredictionError('saved classical utilities are incomplete')
    rating = [1.0 + 4.0 * float(value) for value in gain]
    info = {
        'component': 'classical-historical-policy',
        'variant': None,
        'training_ids': list(row.get('training_ids', [])),
        'training_fingerprint': row.get('training_fingerprint'),
        'feature_fingerprint': 'saved-multiclass-logistic/char',
        'embedding_identity': 'not-applicable-saved-classical',
        'embedding_payload': None,
        'targets': ['saved expected_gain', 'saved P(Label>1)'],
        'source': 'artifacts/change02/results.json',
        'outer_id': outer_id, 'role': role,
        'policy_conversion': 'rating=1+4*expected_gain; inclusion=saved P(Label>1)',
        'provenance': {'saved_classical': {
            'chosen_hyperparameter': row.get('chosen_hyperparameter'),
            'chosen_policy_id': row.get('chosen_policy_id')}},
        'postprocessing': 'none (saved utilities converted once)',
    }
    prediction = HistoricalPrediction(ids, tuple(rating),
                                      tuple(float(value) for value in probability), info)
    if not info['training_ids']:
        raise PredictionError('saved classical row lacks training boundary IDs')
    if not isinstance(info['training_fingerprint'], str) or not info['training_fingerprint']:
        raise PredictionError('saved classical row lacks training fingerprint')
    return prediction.validate()
