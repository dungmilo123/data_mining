"""Fixed candidate adapters: no search, no ablation and no test-label interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import math

import numpy as np
from sklearn.preprocessing import normalize

from ..features import FittedFeatures, resolve_feature_spec
from ..historical_ensemble.features import HistoricalFeatures, view
from ..historical_ensemble.models import (fit_bge_mixed_krr, fit_lexical_ridge,
                                          fit_mpnet_inclusion_krr, fit_mpnet_svr)
from ..historical_ensemble.pipeline import feature_provenance
from ..historical_ensemble.predictions import (bge_component, combine,
                                                mpnet_component)
from ..historical_ensemble.selection import historical_fixed
from ..models import fit_predict, prediction_from_payload
from ..selection import apply_policy
from ..semantic_models import (apply_semantic_policy, bundle_predictions,
                               fit_inclusion)
from .config import FinalizationError, candidate as candidate_config
from .kernels import fit_gain_scoped


@dataclass(frozen=True)
class FitInputs:
    phase: str
    fit_papers: tuple
    predict_papers: tuple
    labels: dict
    vector_store: object | None = None
    vector_identity: str | None = None

    @property
    def train_ids(self):
        return tuple(paper.id for paper in self.fit_papers)

    @property
    def predict_ids(self):
        return tuple(paper.id for paper in self.predict_papers)

    @property
    def label_values(self):
        if set(self.labels) != set(self.train_ids):
            raise FinalizationError('fit labels do not match the exact training boundary')
        return [self.labels[identity] for identity in self.train_ids]


@dataclass
class CandidateOutput:
    candidate_id: str
    phase: str
    train_ids: tuple
    predict_ids: tuple
    utilities: dict
    selection: dict
    info: dict = field(default_factory=dict)

    def payload(self):
        return {
            'candidate_id': self.candidate_id, 'phase': self.phase,
            'training_ids': list(self.train_ids),
            'prediction_ids': list(self.predict_ids),
            'utilities': deepcopy(self.utilities),
            'selection': deepcopy(self.selection),
            'info': deepcopy(self.info),
        }


def _require_store(inputs, encoders):
    if encoders and inputs.vector_store is None:
        raise FinalizationError(
            f'{inputs.phase}: candidate requires encoders {sorted(encoders)}')
    for encoder in encoders:
        has_encoder = getattr(inputs.vector_store, 'has_encoder', None)
        if has_encoder is not None and not has_encoder(encoder):
            raise FinalizationError(
                f'{inputs.phase}: required encoder {encoder!r} is absent from the vector subset')


def _selection_record(result):
    return {
        'policy_family': result.policy_family,
        'config_id': result.config_id,
        'params': deepcopy(result.params),
        'selected_ids': list(result.selected_ids),
        'priority': [[identity, value] for identity, value in sorted(result.priority.items())],
        'selection_fraction': result.selection_fraction,
        'order_field': result.order_field,
        'n_selected': len(result.selected_ids),
    }


def _historical_record(result):
    return {
        'policy_family': result.policy_family,
        'config_id': 'historical-fixed',
        'params': deepcopy(result.params),
        'selected_ids': list(result.selected_ids),
        'priority': [[identity, value] for identity, value in sorted(result.priority.items())],
        'selection_fraction': result.selection_fraction,
        'order_field': result.order_field,
        'n_selected': result.n_selected,
        'gate': {identity: result.gate[identity] for identity in result.selected_ids},
    }


def apply_classical_policy(candidate, ids, utilities):
    policy = candidate['policy']
    return apply_policy(ids, utilities, 'multiclass-logistic', policy['family'],
                        fraction=policy['fraction'], alpha=policy['alpha'])


def apply_semantic_candidate_policy(candidate, bundle):
    policy = candidate['policy']
    return apply_semantic_policy(bundle, policy['family'],
                                 fraction=policy['fraction'], alpha=policy['alpha'])


def apply_historical_candidate_policy(candidate, ids, rating, inclusion):
    policy = candidate['policy']
    return historical_fixed(ids, rating, inclusion,
                            keep=policy['keep'], gain_weight=policy['gain_weight'])


def fit_classical(candidate, inputs, classical_config):
    spec = resolve_feature_spec(candidate['feature_id'], classical_config['features'])
    features = FittedFeatures(spec)
    train_matrix = features.fit_transform_train(inputs.fit_papers)
    predict_matrix = features.transform(inputs.predict_papers)
    prediction = fit_predict(
        candidate['model_id'], train_matrix, inputs.label_values, predict_matrix,
        inputs.predict_ids, hyperparameter=candidate['hyperparameter'],
        estimators={'logistic': classical_config['estimators']['logistic']})
    selection = apply_classical_policy(candidate, prediction.ids, prediction.utilities())
    return CandidateOutput(
        candidate['id'], inputs.phase, inputs.train_ids, inputs.predict_ids,
        prediction.utilities(), _selection_record(selection),
        {'features': spec.definition(), 'feature_fits': 1, 'model_fits': 1,
         'model_info': deepcopy(prediction.info),
         'n_features': int(train_matrix.shape[1]),
         'required_encoders': [], 'vector_identity': None})


def _semantic_matrices(inputs, encoder='bge'):
    matrices = []
    for papers in (inputs.fit_papers, inputs.predict_papers):
        values = inputs.vector_store.lookup(encoder, papers).astype(np.float64)
        matrices.append(normalize(values, norm='l2', copy=True))
    return matrices


def fit_semantic(candidate, inputs, semantic_config):
    _require_store(inputs, candidate['required_encoders'])
    train, predict = _semantic_matrices(inputs, candidate['representation'])
    row_limit = max(train.shape[0], predict.shape[0])
    parameters = candidate['gain_parameters']
    if row_limit <= 1898:
        from ..semantic_models import fit_gain
        gain = fit_gain(candidate['head'], train, inputs.label_values, predict,
                        inputs.train_ids, inputs.predict_ids,
                        representation=candidate['representation'],
                        parameters=parameters, config=semantic_config)
    else:
        gain = fit_gain_scoped(candidate['head'], train, inputs.label_values, predict,
                               inputs.train_ids, inputs.predict_ids,
                               representation=candidate['representation'],
                               parameters=parameters, config=semantic_config,
                               row_limit=row_limit)
    inclusion = fit_inclusion(train, inputs.label_values, predict,
                              inputs.train_ids, inputs.predict_ids,
                              representation=candidate['representation'],
                              config=semantic_config)
    bundle = bundle_predictions(gain, inclusion)
    selection = apply_semantic_candidate_policy(candidate, bundle)
    return CandidateOutput(
        candidate['id'], inputs.phase, inputs.train_ids, inputs.predict_ids,
        bundle.utilities(), _selection_record(selection),
        {'model_id': bundle.info['model_id'], 'representation': candidate['representation'],
         'gain': deepcopy(gain.info), 'inclusion': deepcopy(inclusion.info),
         'gain_fits': 1, 'inclusion_fits': 1, 'feature_fits': 0,
         'required_encoders': list(candidate['required_encoders']),
         'vector_identity': inputs.vector_store.identity,
         'blend_gain_transform': 'clip(raw_gain,0,1)',
         'row_limit': row_limit})


def _historical_inputs(inputs, candidate, ensemble_config):
    views_train = tuple(view(paper) for paper in inputs.fit_papers)
    views_predict = tuple(view(paper) for paper in inputs.predict_papers)
    features = HistoricalFeatures(
        views_train, views_predict, inputs.vector_store,
        training_papers=tuple(inputs.fit_papers),
        prediction_papers=tuple(inputs.predict_papers))
    return features


def fit_historical(candidate, inputs, ensemble_config):
    _require_store(inputs, candidate['required_encoders'])
    features = _historical_inputs(inputs, candidate, ensemble_config)
    row_limit = max(len(inputs.fit_papers), len(inputs.predict_papers))
    heads = ensemble_config['heads']
    labels = inputs.label_values
    variant = candidate['variant']
    if candidate['configuration_id'] == 'bge-only':
        bge_train, bge_predict = features.semantic('bge', variant)
        bge = fit_bge_mixed_krr(
            bge_train, labels, bge_predict, features.kernel_blocks(variant),
            inputs.train_ids, inputs.predict_ids,
            heads['bge_mixed_krr']['settings'],
            alpha=heads['bge_mixed_krr']['alpha'],
            gamma=heads['bge_mixed_krr']['gamma'], row_limit=row_limit)
        bge_provenance = feature_provenance(
            features.training, features.prediction, variant, 'bge', ensemble_config,
            inputs.vector_store)
        bge_component_value = bge_component(
            bge, variant=variant, embedding_identity=inputs.vector_store.identity,
            embedding_payload=inputs.vector_store.payload_identity,
            feature_provenance=bge_provenance)
        prediction = bge_component_value
        fit_counts = {'feature_fits': 3, 'bge_mixed_krr': 1}
        provenance = {'bge': bge_provenance}
    elif candidate['configuration_id'] == 'ensemble-full':
        mpnet_train, mpnet_predict = features.semantic('mpnet', variant)
        bge_train, bge_predict = features.semantic('bge', variant)
        svr = fit_mpnet_svr(
            mpnet_train, labels, mpnet_predict, inputs.train_ids, inputs.predict_ids,
            heads['mpnet_svr']['settings'], C=heads['mpnet_svr']['C'],
            gamma=heads['mpnet_svr']['gamma'], epsilon=heads['mpnet_svr']['epsilon'])
        inclusion = fit_mpnet_inclusion_krr(
            mpnet_train, labels, mpnet_predict, inputs.train_ids, inputs.predict_ids,
            heads['mpnet_inclusion_krr']['settings'],
            alpha=heads['mpnet_inclusion_krr']['alpha'],
            gamma=heads['mpnet_inclusion_krr']['gamma'], row_limit=row_limit)
        lexical_train, lexical_predict = features.lexical(variant)
        lexical = fit_lexical_ridge(
            lexical_train, labels, lexical_predict, inputs.train_ids, inputs.predict_ids,
            heads['lexical_ridge']['settings'])
        bge = fit_bge_mixed_krr(
            bge_train, labels, bge_predict, features.kernel_blocks(variant),
            inputs.train_ids, inputs.predict_ids,
            heads['bge_mixed_krr']['settings'],
            alpha=heads['bge_mixed_krr']['alpha'],
            gamma=heads['bge_mixed_krr']['gamma'], row_limit=row_limit)
        mpnet_provenance = feature_provenance(
            features.training, features.prediction, variant, 'mpnet', ensemble_config,
            inputs.vector_store)
        bge_provenance = feature_provenance(
            features.training, features.prediction, variant, 'bge', ensemble_config,
            inputs.vector_store)
        mpnet_component_value = mpnet_component(
            svr, inclusion, lexical, variant=variant,
            embedding_identity=inputs.vector_store.identity,
            embedding_payload=inputs.vector_store.payload_identity,
            feature_provenance=mpnet_provenance)
        bge_component_value = bge_component(
            bge, variant=variant, embedding_identity=inputs.vector_store.identity,
            embedding_payload=inputs.vector_store.payload_identity,
            feature_provenance=bge_provenance)
        prediction = combine(
            {'mpnet': mpnet_component_value, 'bge': bge_component_value},
            candidate['final_weights'])
        fit_counts = {'feature_fits': 3, 'lexical_ridge': 1, 'mpnet_svr': 1,
                      'mpnet_inclusion_krr': 1, 'bge_mixed_krr': 1}
        provenance = {'mpnet': mpnet_provenance, 'bge': bge_provenance}
    else:
        raise FinalizationError(f'unknown historical candidate {candidate["id"]!r}')
    selection = apply_historical_candidate_policy(
        candidate, prediction.ids, prediction.rating, prediction.inclusion)
    return CandidateOutput(
        candidate['id'], inputs.phase, inputs.train_ids, inputs.predict_ids,
        {'rating': dict(zip(prediction.ids, prediction.rating)),
         'inclusion': dict(zip(prediction.ids, prediction.inclusion))},
        _historical_record(selection),
        {'configuration_id': candidate['configuration_id'], 'variant': variant,
         'fit_counts': fit_counts, 'prediction_info': deepcopy(prediction.info),
         'feature_provenance': deepcopy(provenance),
         'required_encoders': list(candidate['required_encoders']),
         'vector_identity': inputs.vector_store.identity,
         'row_limit': row_limit})


def fit_candidate(candidate, inputs, classical_config, semantic_config,
                  ensemble_config):
    if candidate['adapter'] == 'classical-fixed':
        return fit_classical(candidate, inputs, classical_config)
    if candidate['adapter'] == 'semantic-fixed':
        return fit_semantic(candidate, inputs, semantic_config)
    if candidate['adapter'] == 'historical-fixed':
        return fit_historical(candidate, inputs, ensemble_config)
    raise FinalizationError(f'unknown candidate adapter {candidate["adapter"]!r}')


def _saved_classical(candidate, row):
    if row['chosen_hyperparameter'] != candidate['hyperparameter']:
        return None
    payload = row['predictions']
    if set(payload) != {'ids', 'p_positive', 'expected_gain'}:
        raise FinalizationError('saved classical payload fields differ')
    if payload['p_positive'] is None or payload['expected_gain'] is None:
        raise FinalizationError('saved classical payload is incomplete')
    utilities = {'p_positive': dict(zip(payload['ids'], payload['p_positive'])),
                 'expected_gain': dict(zip(payload['ids'], payload['expected_gain']))}
    selection = apply_classical_policy(candidate, tuple(payload['ids']), utilities)
    return CandidateOutput(
        candidate['id'], 'development', tuple(row['training_ids']),
        tuple(payload['ids']), utilities, _selection_record(selection),
        {'reused': 'accepted-classical-predictions',
         'chosen_hyperparameter': row['chosen_hyperparameter'],
         'source_policy_id': row['chosen_policy_id'],
         'required_encoders': [], 'vector_identity': None})


def _saved_semantic(candidate, row):
    choice = row['choice']
    if choice['parameters'] != candidate['gain_parameters']:
        return None
    bundle = prediction_from_payload(row['predictions'])
    selection = apply_semantic_candidate_policy(candidate, bundle)
    return CandidateOutput(
        candidate['id'], 'development', tuple(row['training_ids']),
        tuple(bundle.ids), bundle.utilities(), _selection_record(selection),
        {'reused': 'accepted-cache-v2-predictions',
         'source_policy_id': choice['policy_id'],
         'source_parameters': deepcopy(choice['parameters']),
         'model_id': bundle.info['model_id'],
         'required_encoders': list(candidate['required_encoders']),
         'vector_identity': None})


def _saved_historical(candidate, row):
    configuration = row['configuration']
    if (configuration['id'] != candidate['configuration_id']
            or configuration['variant'] != candidate['variant']
            or configuration['final_weights'] != candidate['final_weights']):
        raise FinalizationError(
            f'accepted {candidate["configuration_id"]} deployment tuple drift')
    payload = row['predictions']
    utilities = {'rating': dict(zip(payload['ids'], payload['rating'])),
                 'inclusion': dict(zip(payload['ids'], payload['inclusion']))}
    selection = apply_historical_candidate_policy(
        candidate, tuple(payload['ids']),
        tuple(payload['rating']), tuple(payload['inclusion']))
    return CandidateOutput(
        candidate['id'], 'development', tuple(sorted(payload['ids'])),
        tuple(payload['ids']), utilities, _historical_record(selection),
        {'reused': 'accepted-change04-predictions',
         'configuration_id': candidate['configuration_id'],
         'variant': candidate['variant'],
         'required_encoders': list(candidate['required_encoders']),
         'vector_identity': row['predictions']['info'].get('embedding_identity')})


def frozen_development_output(config, candidate_id, accepted):
    candidate = candidate_config(config, candidate_id)
    outputs = {}
    if candidate['adapter'] == 'classical-fixed':
        for row in accepted['classical']['comparator']['outer_results']:
            outputs[row['outer_id']] = _saved_classical(candidate, row)
    elif candidate['adapter'] == 'semantic-fixed':
        for row in accepted['semantic']['outer_results']:
            output = _saved_semantic(candidate, row)
            if output is not None:
                outputs[row['outer_id']] = output
    elif candidate['adapter'] == 'historical-fixed':
        for row in accepted['historical']['streams'][
                candidate['configuration_id']]['outer_results']:
            outputs[row['outer_id']] = _saved_historical(candidate, row)
    else:
        raise FinalizationError(f'unknown candidate adapter {candidate["adapter"]!r}')
    return outputs
