"""Shared fixed-component fitting with exact unit reuse and feature accounting."""
from __future__ import annotations

from copy import deepcopy

from ..splits import fingerprint
from .config import EnsembleError
from .features import HistoricalFeatures, view_fingerprint
from .models import (fit_bge_mixed_krr, fit_lexical_ridge, fit_mpnet_inclusion_krr,
                     fit_mpnet_svr)
from .predictions import bge_component, combine, mpnet_component
from .selection import apply_historical_fixed


VARIANTS = ('full', 'no-authors', 'no-lexical')


def feature_provenance(training, prediction, variant, encoder, config, store):
    """Fitting-free dependency identity for a feature/encoder/variant unit."""
    return {
        'encoder': encoder, 'variant': variant,
        'training_view_fingerprint': view_fingerprint(training),
        'prediction_view_fingerprint': view_fingerprint(prediction),
        'title_definition': fingerprint(config['features']['title']),
        'author_definition': fingerprint(config['features']['authors']),
        'metadata_definition': fingerprint(config['features']['metadata']),
        'variant_definition': deepcopy(config['features']['variants'][variant]),
        'embedding_identity': store.identity,
    }


def _labels_list(outer, labels):
    values = [labels[identity] for identity in outer['train_ids']]
    return values


def _ensure_features(state, training, prediction, store, training_papers=None,
                     prediction_papers=None):
    if state.get('features') is None:
        state['features'] = HistoricalFeatures(
            training, prediction, store, training_papers=training_papers,
            prediction_papers=prediction_papers)
        state['feature_fits'] = {'metadata': 1, 'title_tfidf': 1, 'author_tfidf': 1}
    return state['features']


def fit_all(training, prediction, labels, store, config, *, cache=None, outer=None,
            protected=(), training_papers=None, prediction_papers=None):
    """Fit or load the eight shared units, then assemble three feature variants."""
    training = tuple(training)
    prediction = tuple(prediction)
    train_ids = tuple(paper.id for paper in training)
    predict_ids = tuple(paper.id for paper in prediction)
    if outer is None:
        outer = {'id': 'synthetic', 'role': 'development-matched',
                 'train_ids': list(train_ids), 'validation_ids': list(predict_ids)}
    if tuple(train_ids) != tuple(outer['train_ids']):
        raise EnsembleError('training view IDs/order differ from the cache outer')
    if tuple(predict_ids) != tuple(outer['validation_ids']):
        raise EnsembleError('prediction view IDs/order differ from the cache outer')
    label_values = _labels_list(outer, labels)
    state = {'features': None, 'feature_fits': {}}
    heads = {variant: {} for variant in VARIANTS}
    loaded = {'lexical_ridge': 0, 'mpnet_svr': 0, 'mpnet_inclusion_krr': 0,
              'bge_mixed_krr': 0}
    fitted = {name: 0 for name in loaded}
    provenance = {
        variant: {
            'mpnet': feature_provenance(training, prediction, variant, 'mpnet',
                                        config, store),
            'bge': feature_provenance(training, prediction, variant, 'bge',
                                      config, store),
            'lexical': feature_provenance(training, prediction, variant, 'lexical',
                                          config, store),
        } for variant in VARIANTS}

    def cached_or_fit(component, variant, key, parameters, provenance_value, fit):
        nonlocal state
        if cache is not None:
            output = cache.load(outer, variant, key, parameters, labels,
                               provenance_value, predict_ids)
            if output is not None:
                loaded[component] += 1
                return output
        features = _ensure_features(state, training, prediction, store,
                                    training_papers, prediction_papers)
        output = fit(features)
        output.info['fitted_feature_provenance'] = features.provenance()
        if cache is not None:
            cache.save(outer, variant, key, parameters, labels,
                       provenance_value, predict_ids, output)
        fitted[component] += 1
        return output

    # SVR and MPNet inclusion KRR are variant-independent and shared by all three.
    svr_params = config['heads']['mpnet_svr']
    svr = cached_or_fit(
        'mpnet_svr', 'full', 'mpnet-svr', svr_params, provenance['full']['mpnet'],
        lambda features: _fit_svr(features, label_values, predict_ids, svr_params))
    inclusion_params = config['heads']['mpnet_inclusion_krr']
    inclusion = cached_or_fit(
        'mpnet_inclusion_krr', 'full', 'mpnet-inclusion-krr', inclusion_params,
        provenance['full']['mpnet'],
        lambda features: _fit_inclusion(features, label_values, predict_ids,
                                        inclusion_params))
    for variant in VARIANTS:
        lexical_params = config['heads']['lexical_ridge']
        heads[variant]['lexical'] = cached_or_fit(
            'lexical_ridge', variant, 'lexical-ridge', lexical_params,
            provenance[variant]['lexical'],
            lambda features, variant=variant: _fit_lexical(
                features, variant, label_values, predict_ids, lexical_params))
        bge_params = config['heads']['bge_mixed_krr']
        heads[variant]['bge'] = cached_or_fit(
            'bge_mixed_krr', variant, 'bge-mixed-krr', bge_params,
            provenance[variant]['bge'],
            lambda features, variant=variant: _fit_bge(
                features, variant, label_values, predict_ids, bge_params))
    components = {}
    for variant in VARIANTS:
        mpnet = mpnet_component(
            svr, inclusion, heads[variant]['lexical'], variant=variant,
            embedding_identity=store.identity,
            embedding_payload=store.payload_identity,
            feature_provenance=provenance[variant]['mpnet'])
        bge = bge_component(
            heads[variant]['bge'], variant=variant,
            embedding_identity=store.identity,
            embedding_payload=store.payload_identity,
            feature_provenance=provenance[variant]['bge'])
        final = combine({'mpnet': mpnet, 'bge': bge},
                        config['combinations']['final_weights'])
        components[variant] = {'mpnet': mpnet, 'bge': bge, 'final': final}
    return {
        'heads': heads, 'shared_heads': {'svr': svr, 'inclusion': inclusion},
        'variants': components, 'loaded': loaded, 'fitted': fitted,
        'feature_fits': dict(state['feature_fits']),
        'actual_model_fits': sum(fitted.values()),
        'loaded_model_units': sum(loaded.values()),
        'feature_provenance': provenance,
        'features': state['features'],
    }


def _fit_svr(features, labels, predict_ids, parameters):
    train, test = features.semantic('mpnet', 'full')
    return fit_mpnet_svr(train, labels, test,
                         [p.id for p in features.training], predict_ids,
                         parameters['settings'], C=parameters['C'],
                         gamma=parameters['gamma'], epsilon=parameters['epsilon'])


def _fit_lexical(features, variant, labels, predict_ids, parameters):
    train, test = features.lexical(variant)
    return fit_lexical_ridge(train, labels, test,
                             [p.id for p in features.training], predict_ids,
                             parameters['settings'])


def _fit_inclusion(features, labels, predict_ids, parameters):
    train, test = features.semantic('mpnet', 'full')
    return fit_mpnet_inclusion_krr(train, labels, test,
                                   [p.id for p in features.training], predict_ids,
                                   parameters['settings'], alpha=parameters['alpha'],
                                   gamma=parameters['gamma'])


def _fit_bge(features, variant, labels, predict_ids, parameters):
    train, test = features.semantic('bge', variant)
    return fit_bge_mixed_krr(train, labels, test, features.kernel_blocks(variant),
                             [p.id for p in features.training], predict_ids,
                             parameters['settings'], alpha=parameters['alpha'],
                             gamma=parameters['gamma'])


def selection_for(prediction, config):
    return apply_historical_fixed(prediction, **{
        'keep': config['policy']['keep'],
        'gain_weight': config['policy']['gain_weight']})
