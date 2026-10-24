"""Independent synthetic and bounded real-development equivalence evidence.

The local reference fragment is intentionally source-style and independent of
the production boundaries.  Synthetic evidence exercises the cleaner, all
feature variants, kernels, raw heads, component/final arithmetic and policy.
Bounded real-vector evidence uses only current guarded training labels and the
verified current embedding cache; no historical output or protected final/test
label is read.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy import sparse

from ..data import ROOT, sha256
from ..metric import evaluate
from ..splits import fingerprint
from .config import EnsembleError
from .features import fixture_view, view
from .models import mixed_kernels, rbf, sparse_gram
from .pipeline import fit_all
from .predictions import HistoricalPrediction
from .selection import historical_fixed


class VerificationError(ValueError):
    """Mandatory equivalence evidence failed."""


class _SyntheticPool:
    def request(self, papers):
        ids = tuple(p.id for p in papers)
        if len(ids) != len(set(ids)):
            raise VerificationError('duplicate synthetic embedding request')
        return ids


class _SyntheticStore:
    def __init__(self, mappings):
        self.pool = _SyntheticPool()
        self._mappings = {name: dict(rows) for name, rows in mappings.items()}
        payload = {name: sha256_bytes(name.encode() + b'|' + b'|'.join(
            identity.encode() for identity in sorted(mapping)))
            for name, mapping in self._mappings.items()}
        self.payload_identity = {'format': 'synthetic-fixture', 'encoders': payload}
        self.identity = fingerprint(self.payload_identity)

    def lookup(self, encoder, papers):
        if encoder not in self._mappings:
            raise VerificationError(f'unknown synthetic encoder {encoder!r}')
        return np.vstack([self._mappings[encoder][p.id] for p in papers])


def sha256_bytes(payload):
    import hashlib
    return hashlib.sha256(payload).hexdigest()


def _dense(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


def _compare(left, right, name, atol, rtol, *, exact=False):
    left, right = _dense(left), _dense(right)
    if left.shape != right.shape:
        raise VerificationError(f'{name}: shape {left.shape} != {right.shape}')
    difference = np.abs(left - right)
    maximum = float(np.max(difference)) if difference.size else 0.0
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise VerificationError(f'{name}: nonfinite comparison input')
    if exact:
        passed = bool(np.array_equal(left, right))
    else:
        passed = bool(np.allclose(left, right, atol=atol, rtol=rtol, equal_nan=False))
    if not passed:
        raise VerificationError(
            f'{name}: tolerance failed (max_abs={maximum}, atol={atol}, rtol={rtol}, exact={exact})')
    return {'name': name, 'max_abs_difference': maximum, 'atol': atol,
            'rtol': rtol, 'exact': exact, 'shape': list(left.shape)}


def _compare_ids(left, right, name):
    if tuple(left) != tuple(right):
        raise VerificationError(f'{name}: exact order/membership differs')
    return {'name': name, 'count': len(left), 'exact': True,
            'max_abs_difference': 0.0}


def _reference():
    from tests.fixtures.historical_ensemble import reference
    return reference


def _fixture_rows():
    from tests.fixtures.historical_ensemble import synthetic
    return synthetic


def _frames(rows, labels=True):
    import pandas as pd
    synthetic = _fixture_rows()
    decoded = [synthetic.decoded(row) for row in rows]
    if not labels:
        for row in decoded:
            row.pop('Label', None)
    return pd.DataFrame(decoded)


def synthetic_setup():
    synthetic = _fixture_rows()
    train_views = [fixture_view(row['id'], row['title'], row['venue'], row['year'],
                                row['authors']) for row in synthetic.TRAIN]
    test_views = [fixture_view(row['id'], row['title'], row['venue'], row['year'],
                               row['authors']) for row in synthetic.TEST]
    labels = {row['id']: row['Label'] for row in synthetic.TRAIN}
    mpnet = synthetic.embeddings(synthetic.TRAIN + synthetic.TEST, offset=0)
    bge = synthetic.embeddings(synthetic.TRAIN + synthetic.TEST, offset=1)
    def mapping(matrix):
        return {row['id']: matrix[index].astype(np.float64)
                for index, row in enumerate(synthetic.TRAIN + synthetic.TEST)}
    store = _SyntheticStore({'mpnet': mapping(mpnet), 'bge': mapping(bge)})
    train_frame = _frames(synthetic.TRAIN, labels=True)
    test_frame = _frames(synthetic.TEST, labels=True)
    return {
        'train_views': train_views, 'test_views': test_views, 'labels': labels,
        'store': store, 'train_frame': train_frame, 'test_frame': test_frame,
        'mpnet_train': mpnet[:len(synthetic.TRAIN)],
        'mpnet_test': mpnet[len(synthetic.TRAIN):],
        'bge_train': bge[:len(synthetic.TRAIN)],
        'bge_test': bge[len(synthetic.TRAIN):],
        'test_ids': [row['id'] for row in synthetic.TEST],
        'train_ids': [row['id'] for row in synthetic.TRAIN],
        'test_labels': [row['Label'] for row in synthetic.TEST],
    }


def _selection_parity(production, reference_prediction, test_ids, test_labels, config,
                      name):
    selection = historical_fixed(
        production.ids, production.rating, production.inclusion,
        keep=config['policy']['keep'], gain_weight=config['policy']['gain_weight'])
    ref_priority = reference_prediction['priority']
    ref_gate = reference_prediction['selection_gate']
    ref_selected = tuple(sorted(
        (identity for identity, value in zip(test_ids, ref_priority) if value > 0),
        key=lambda identity: (-ref_priority[list(test_ids).index(identity)], identity)))
    checks = [
        _compare_ids(selection.selected_ids, ref_selected, f'{name}.selected_order'),
        _compare([selection.priority[i] for i in test_ids], ref_priority, f'{name}.priorities',
                 config['tolerances']['source_outputs']['atol'],
                 config['tolerances']['source_outputs']['rtol'], exact=True),
        _compare([selection.gate[i] for i in test_ids], ref_gate, f'{name}.selection_scores',
                 config['tolerances']['source_outputs']['atol'],
                 config['tolerances']['source_outputs']['rtol']),
    ]
    production_metric = evaluate(zip(test_ids, test_labels),
                                 selection.priority.items()).__dict__.copy()
    reference_metric = _reference().metric(test_labels, ref_priority, test_ids)
    checks.append(_compare([production_metric['score'], production_metric['q'],
                            production_metric['r']],
                           list(reference_metric), f'{name}.canonical_metrics',
                           config['tolerances']['source_outputs']['atol'],
                           config['tolerances']['source_outputs']['rtol']))
    return checks, production_metric, reference_metric


def synthetic_parity(config):
    setup = synthetic_setup()
    production = fit_all(setup['train_views'], setup['test_views'], setup['labels'],
                         setup['store'], config)
    reference = _reference()
    checks = []
    max_observation = {'features': 0.0, 'kernels': 0.0, 'source_outputs': 0.0,
                       'decisions_exact': True}
    tolerances = config['tolerances']
    per_variant = {}
    for variant in ('full', 'no-authors', 'no-lexical'):
        ref_mpnet = reference.pipeline(
            setup['train_frame'], setup['test_frame'], setup['mpnet_train'],
            setup['mpnet_test'], variant)
        ref_bge = reference.pipeline(
            setup['train_frame'], setup['test_frame'], setup['bge_train'],
            setup['bge_test'], variant)
        features = production['features']
        # Shared feature blocks and variant masks.
        variant_checks = []
        variant_checks.append(_compare(features.metadata_train, ref_mpnet['ma'],
                                       f'{variant}.metadata_train',
                                       tolerances['features']['atol'],
                                       tolerances['features']['rtol']))
        variant_checks.append(_compare(features.metadata_predict, ref_mpnet['mb'],
                                       f'{variant}.metadata_predict',
                                       tolerances['features']['atol'],
                                       tolerances['features']['rtol']))
        variant_checks.append(_compare(features.title_train, ref_mpnet['tx'],
                                       f'{variant}.title_train',
                                       tolerances['features']['atol'],
                                       tolerances['features']['rtol']))
        variant_checks.append(_compare(features.title_predict, ref_mpnet['tz'],
                                       f'{variant}.title_predict',
                                       tolerances['features']['atol'],
                                       tolerances['features']['rtol']))
        variant_checks.append(_compare(features.author_train, ref_mpnet['ax'],
                                       f'{variant}.author_train',
                                       tolerances['features']['atol'],
                                       tolerances['features']['rtol']))
        variant_checks.append(_compare(features.author_predict, ref_mpnet['az'],
                                       f'{variant}.author_predict',
                                       tolerances['features']['atol'],
                                       tolerances['features']['rtol']))
        lexical_train, lexical_test = features.lexical(variant)
        variant_checks.append(_compare(
            lexical_train, reference.lexical_block(ref_mpnet['ma'], ref_mpnet['tx'],
                                                   ref_mpnet['ax'], variant),
            f'{variant}.lexical_train', tolerances['features']['atol'],
            tolerances['features']['rtol']))
        variant_checks.append(_compare(
            lexical_test, reference.lexical_block(ref_mpnet['mb'], ref_mpnet['tz'],
                                                  ref_mpnet['az'], variant),
            f'{variant}.lexical_test', tolerances['features']['atol'],
            tolerances['features']['rtol']))
        mpnet_train, mpnet_test = features.semantic('mpnet', variant)
        bge_train, bge_test = features.semantic('bge', variant)
        variant_checks.append(_compare(mpnet_train, ref_mpnet['x'],
                                       f'{variant}.mpnet_semantic_train',
                                       tolerances['features']['atol'],
                                       tolerances['features']['rtol']))
        variant_checks.append(_compare(mpnet_test, ref_mpnet['z'],
                                       f'{variant}.mpnet_semantic_predict',
                                       tolerances['features']['atol'],
                                       tolerances['features']['rtol']))
        variant_checks.append(_compare(bge_train, ref_bge['x'],
                                       f'{variant}.bge_semantic_train',
                                       tolerances['features']['atol'],
                                       tolerances['features']['rtol']))
        variant_checks.append(_compare(bge_test, ref_bge['z'],
                                       f'{variant}.bge_semantic_predict',
                                       tolerances['features']['atol'],
                                       tolerances['features']['rtol']))
        # Kernels.
        variant_checks.append(_compare(rbf(mpnet_train, mpnet_train),
                                       ref_mpnet['kfit'], f'{variant}.rbf_train',
                                       tolerances['kernels']['atol'],
                                       tolerances['kernels']['rtol']))
        variant_checks.append(_compare(rbf(mpnet_test, mpnet_train),
                                       ref_mpnet['kpred'], f'{variant}.rbf_predict',
                                       tolerances['kernels']['atol'],
                                       tolerances['kernels']['rtol']))
        blocks = features.kernel_blocks(variant)
        bge_fit, bge_pred, _, _ = mixed_kernels(bge_train, bge_test, blocks)
        variant_checks.append(_compare(bge_fit, ref_bge['mixed_fit'],
                                       f'{variant}.mixed_train',
                                       tolerances['kernels']['atol'],
                                       tolerances['kernels']['rtol']))
        variant_checks.append(_compare(bge_pred, ref_bge['mixed_pred'],
                                       f'{variant}.mixed_predict',
                                       tolerances['kernels']['atol'],
                                       tolerances['kernels']['rtol']))
        # Raw selected heads (reference fits source four-target matrices).
        lexical = production['heads'][variant]['lexical']
        variant_checks.append(_compare(
            [lexical.rating, lexical.inclusion],
            [ref_mpnet['lexical'][:, 0], ref_mpnet['lexical'][:, 1]],
            f'{variant}.lexical_ridge_outputs',
            tolerances['source_outputs']['atol'],
            tolerances['source_outputs']['rtol']))
        shared = production['shared_heads']
        variant_checks.append(_compare(
            shared['svr'].rating, ref_mpnet['svr_rank'], f'{variant}.svr_rating',
            tolerances['source_outputs']['atol'],
            tolerances['source_outputs']['rtol']))
        variant_checks.append(_compare(
            shared['inclusion'].inclusion, ref_mpnet['inclusion'][:, 1],
            f'{variant}.inclusion_krr', tolerances['source_outputs']['atol'],
            tolerances['source_outputs']['rtol']))
        components = production['variants'][variant]
        mpnet = components['mpnet']
        bge = components['bge']
        variant_checks.append(_compare(
            mpnet.rating, ref_mpnet['mpnet_rank'], f'{variant}.mpnet_rating',
            tolerances['source_outputs']['atol'],
            tolerances['source_outputs']['rtol']))
        variant_checks.append(_compare(
            mpnet.inclusion, ref_mpnet['mpnet_gate'], f'{variant}.mpnet_inclusion',
            tolerances['source_outputs']['atol'],
            tolerances['source_outputs']['rtol']))
        variant_checks.append(_compare(
            bge.rating, ref_bge['bge'][:, 0], f'{variant}.bge_rating',
            tolerances['source_outputs']['atol'],
            tolerances['source_outputs']['rtol']))
        variant_checks.append(_compare(
            bge.inclusion, ref_bge['bge'][:, 1], f'{variant}.bge_inclusion',
            tolerances['source_outputs']['atol'],
            tolerances['source_outputs']['rtol']))
        # Final arithmetic uses the encoder-specific MPNet and BGE references.
        ref_final_rank = 0.25 * ref_mpnet['mpnet_rank'] + 0.75 * ref_bge['bge'][:, 0]
        ref_final_gate = 0.25 * ref_mpnet['mpnet_gate'] + 0.75 * ref_bge['bge'][:, 1]
        variant_checks.append(_compare(
            components['final'].rating, ref_final_rank, f'{variant}.final_rating',
            tolerances['source_outputs']['atol'],
            tolerances['source_outputs']['rtol']))
        variant_checks.append(_compare(
            components['final'].inclusion, ref_final_gate, f'{variant}.final_inclusion',
            tolerances['source_outputs']['atol'],
            tolerances['source_outputs']['rtol']))
        ref_prediction = {
            'priority': reference.to_priority(
                ref_final_rank, config['policy']['keep'], np.asarray(setup['test_ids']),
                config['policy']['gain_weight'] * (ref_final_rank - 1) / 4
                + (1 - config['policy']['gain_weight']) * ref_final_gate),
            'selection_gate': (config['policy']['gain_weight'] * (ref_final_rank - 1) / 4
                               + (1 - config['policy']['gain_weight']) * ref_final_gate),
        }
        selection_checks, _, _ = _selection_parity(
            components['final'], ref_prediction, setup['test_ids'],
            setup['test_labels'], config, f'{variant}.selection')
        variant_checks.extend(selection_checks)
        for check in variant_checks:
            key = ('features' if any(token in check['name'] for token in
                                     ('.metadata', '.title', '.author', '.lexical_',
                                      '.semantic'))
                   else 'kernels' if token_kernel(check['name']) else 'source_outputs')
            max_observation[key] = max(max_observation[key],
                                       check['max_abs_difference'])
        per_variant[variant] = {
            'checks': variant_checks, 'passed': True,
            'max_abs_difference': max(
                check['max_abs_difference'] for check in variant_checks)}
        checks.extend(variant_checks)
    return {
        'kind': 'mandatory synthetic parity',
        'passed': True,
        'variants': per_variant,
        'checks': checks,
        'observed_max_abs': max_observation,
        'tolerances': deepcopy(tolerances),
        'rows': {'training': len(setup['train_ids']), 'prediction': len(setup['test_ids'])},
        'notes': 'Reference fits source four-target matrices; production uses the two used '
                 'outputs.  Decisions are compared exactly; numerical outputs use the '
                 'predeclared source-output tolerance.',
    }


def token_kernel(name):
    return any(token in name for token in ('.rbf_', '.mixed_'))


def _real_subset(context, store, config, train_count=64, predict_count=16):
    from ..semantic import development_records
    outer = next(part for part in context.manifest['partitions']
                 if part['id'] == 'development-matched-0')
    train_ids = tuple(outer['train_ids'][:train_count])
    predict_ids = tuple(outer['validation_ids'][:predict_count])
    train_papers = development_records(context, train_ids)
    predict_papers = development_records(context, predict_ids)
    if set(train_ids) & (context.reserved | set(predict_ids)):
        raise VerificationError('real subset crossed a protected/validation boundary')
    labels = context.guard.labels_for(train_ids)
    train_views = tuple(view(paper) for paper in train_papers)
    predict_views = tuple(view(paper) for paper in predict_papers)
    store.pool.request(train_papers)
    store.pool.request(predict_papers)
    import pandas as pd
    def frame(papers, values=None):
        rows = []
        for p in papers:
            decoded = view(p)
            rows.append({'id': decoded.id, 'title': decoded.title,
                         'venue': decoded.venue, 'year': decoded.year,
                         'authors': decoded.authors})
        if values is not None:
            for row in rows:
                row['Label'] = values[row['id']]
        return pd.DataFrame(rows)
    return {
        'outer_id': outer['id'], 'train_ids': train_ids, 'predict_ids': predict_ids,
        'train_views': train_views, 'predict_views': predict_views,
        'labels': labels, 'train_frame': frame(train_papers, labels),
        'test_frame': frame(predict_papers), 'train_papers': train_papers,
        'predict_papers': predict_papers,
    }


def real_development_parity(config, context, store):
    setup = _real_subset(context, store, config)
    production = fit_all(setup['train_views'], setup['predict_views'],
                         setup['labels'], store, config,
                         training_papers=setup['train_papers'],
                         prediction_papers=setup['predict_papers'])
    emb_mpnet_train = store.lookup('mpnet', setup['train_papers']).astype(np.float64)
    emb_mpnet_test = store.lookup('mpnet', setup['predict_papers']).astype(np.float64)
    emb_bge_train = store.lookup('bge', setup['train_papers']).astype(np.float64)
    emb_bge_test = store.lookup('bge', setup['predict_papers']).astype(np.float64)
    reference = _reference()
    ref_mpnet = reference.pipeline(setup['train_frame'], setup['test_frame'],
                                   emb_mpnet_train, emb_mpnet_test, 'full')
    ref_bge = reference.pipeline(setup['train_frame'], setup['test_frame'],
                                 emb_bge_train, emb_bge_test, 'full')
    checks = []
    tolerances = config['tolerances']
    features = production['features']
    checks.append(_compare(features.metadata_train, ref_mpnet['ma'],
                           'real.metadata_train', tolerances['features']['atol'],
                           tolerances['features']['rtol']))
    checks.append(_compare(features.metadata_predict, ref_mpnet['mb'],
                           'real.metadata_predict', tolerances['features']['atol'],
                           tolerances['features']['rtol']))
    checks.append(_compare(features.title_train, ref_mpnet['tx'],
                           'real.title_train', tolerances['features']['atol'],
                           tolerances['features']['rtol']))
    checks.append(_compare(features.title_predict, ref_mpnet['tz'],
                           'real.title_predict', tolerances['features']['atol'],
                           tolerances['features']['rtol']))
    checks.append(_compare(features.author_train, ref_mpnet['ax'],
                           'real.author_train', tolerances['features']['atol'],
                           tolerances['features']['rtol']))
    checks.append(_compare(features.author_predict, ref_mpnet['az'],
                           'real.author_predict', tolerances['features']['atol'],
                           tolerances['features']['rtol']))
    shared = production['shared_heads']
    checks.append(_compare(shared['svr'].rating, ref_mpnet['svr_rank'],
                           'real.svr_rating', tolerances['source_outputs']['atol'],
                           tolerances['source_outputs']['rtol']))
    checks.append(_compare(shared['inclusion'].inclusion,
                           ref_mpnet['inclusion'][:, 1], 'real.inclusion_krr',
                           tolerances['source_outputs']['atol'],
                           tolerances['source_outputs']['rtol']))
    lexical = production['heads']['full']['lexical']
    checks.append(_compare([lexical.rating, lexical.inclusion],
                           [ref_mpnet['lexical'][:, 0], ref_mpnet['lexical'][:, 1]],
                           'real.lexical_ridge_outputs',
                           tolerances['source_outputs']['atol'],
                           tolerances['source_outputs']['rtol']))
    components = production['variants']['full']
    checks.append(_compare(components['mpnet'].rating, ref_mpnet['mpnet_rank'],
                           'real.mpnet_rating', tolerances['source_outputs']['atol'],
                           tolerances['source_outputs']['rtol']))
    checks.append(_compare(components['mpnet'].inclusion, ref_mpnet['mpnet_gate'],
                           'real.mpnet_inclusion', tolerances['source_outputs']['atol'],
                           tolerances['source_outputs']['rtol']))
    checks.append(_compare(components['bge'].rating, ref_bge['bge'][:, 0],
                           'real.bge_rating', tolerances['source_outputs']['atol'],
                           tolerances['source_outputs']['rtol']))
    checks.append(_compare(components['bge'].inclusion, ref_bge['bge'][:, 1],
                           'real.bge_inclusion', tolerances['source_outputs']['atol'],
                           tolerances['source_outputs']['rtol']))
    ref_rank = 0.25 * ref_mpnet['mpnet_rank'] + 0.75 * ref_bge['bge'][:, 0]
    ref_gate = 0.25 * ref_mpnet['mpnet_gate'] + 0.75 * ref_bge['bge'][:, 1]
    checks.append(_compare(components['final'].rating, ref_rank,
                           'real.final_rating', tolerances['source_outputs']['atol'],
                           tolerances['source_outputs']['rtol']))
    checks.append(_compare(components['final'].inclusion, ref_gate,
                           'real.final_inclusion', tolerances['source_outputs']['atol'],
                           tolerances['source_outputs']['rtol']))
    selection = historical_fixed(
        components['final'].ids, components['final'].rating,
        components['final'].inclusion, keep=config['policy']['keep'],
        gain_weight=config['policy']['gain_weight'])
    ref_gate_selection = (config['policy']['gain_weight'] * (ref_rank - 1) / 4
                          + (1 - config['policy']['gain_weight']) * ref_gate)
    ref_priority = reference.to_priority(ref_rank, config['policy']['keep'],
                                         np.asarray(setup['predict_ids']),
                                         ref_gate_selection)
    ref_selected = tuple(sorted(
        (identity for identity, value in zip(setup['predict_ids'], ref_priority)
         if value > 0),
        key=lambda identity: (-ref_priority[list(setup['predict_ids']).index(identity)],
                              identity)))
    checks.append(_compare_ids(selection.selected_ids, ref_selected,
                               'real.selected_order'))
    checks.append(_compare([selection.priority[i] for i in setup['predict_ids']],
                           ref_priority, 'real.priorities',
                           tolerances['source_outputs']['atol'],
                           tolerances['source_outputs']['rtol'], exact=True))
    checks.append(_compare([selection.gate[i] for i in setup['predict_ids']],
                           ref_gate_selection, 'real.selection_scores',
                           tolerances['source_outputs']['atol'],
                           tolerances['source_outputs']['rtol']))
    return {
        'kind': 'bounded real-development vector/text subset',
        'passed': True,
        'checks': checks,
        'observed_max_abs': max(check['max_abs_difference'] for check in checks),
        'tolerances': deepcopy(tolerances),
        'subset': {
            'outer_id': setup['outer_id'],
            'training_ids': list(setup['train_ids']),
            'prediction_ids': list(setup['predict_ids']),
            'training_rows': len(setup['train_ids']),
            'prediction_rows': len(setup['predict_ids']),
            'embedding_identity': store.identity,
            'label_source': 'current guarded development training subset',
            'validation_labels_read': False,
            'protected_final_labels_read': False,
            'historical_outputs_read': False,
        },
        'notes': 'Real vectors/text exercise current tokenization and cache lookup; this is '
                 'not synthetic-only evidence and not a historical-holdout evaluation.',
    }


def selection_boundary_checks(config):
    """Hand-computed masks/order plus source-priority equality."""
    reference = _reference()
    checks = []
    # Empty, singleton and two-row half-up boundary.
    empty = historical_fixed([], [], [], keep=0.65)
    if empty.selected_ids or empty.priority or empty.n_selected:
        raise VerificationError('empty historical selection is not empty')
    singleton = historical_fixed(['a'], [3.0], [0.5], keep=0.65)
    if singleton.selected_ids != ('a',) or singleton.priority != {'a': 10.0}:
        raise VerificationError('singleton historical priority differs')
    two = historical_fixed(['1', '2'], [2.0, 4.0], [0.1, 0.9], keep=0.65)
    if two.selected_ids != ('2',):
        raise VerificationError('two-row half-up count is not one')
    # Lexical tie: 1000 precedes 999; reading and gate ties use the same IDs.
    tie = historical_fixed(['999', '1000'], [3.0, 3.0], [0.5, 0.5], keep=0.65)
    if tie.selected_ids != ('1000',):
        raise VerificationError('lexical string-ID tie is not 1000 before 999')
    # Out-of-range inclusion remains valid.
    unbounded = historical_fixed(['a', 'b'], [3.0, 2.0], [-3.0, 5.0], keep=0.65)
    if not all(math.isfinite(v) for v in unbounded.priority.values()):
        raise VerificationError('unbounded inclusion produced nonfinite priorities')
    # Invalid inputs fail before arithmetic.
    for bad in (
            lambda: historical_fixed(['a', 'a'], [1.0, 2.0], [0.1, 0.2]),
            lambda: historical_fixed(['a'], [float('nan')], [0.1]),
            lambda: historical_fixed(['a'], [1.0], [float('inf')]),
            lambda: historical_fixed(['a'], [True], [0.1]),
            lambda: historical_fixed(['a'], [1.0, 2.0], [0.1, 0.2]),
            lambda: historical_fixed(['a'], [1.0], [0.1], keep=True)):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise VerificationError('invalid historical policy input was accepted')
    # Source-priority equality on larger synthetic arrays.
    for n, expected_count in ((298, 194), (596, 387)):
        rng = np.random.default_rng(20261024 + n)
        ids = [str(10000 + index) for index in range(n)]
        rating = rng.normal(size=n)
        inclusion = rng.normal(size=n)
        selection = historical_fixed(ids, rating, inclusion, keep=0.65)
        gate = 0.8 * (rating - 1) / 4 + (1 - 0.8) * inclusion
        ref = reference.to_priority(rating, 0.65, np.asarray(ids), gate)
        if selection.n_selected != expected_count:
            raise VerificationError(f'{n}-row count {selection.n_selected} != {expected_count}')
        checks.append(_compare([selection.priority[i] for i in ids], ref,
                               f'selection.{n}.priorities',
                               config['tolerances']['source_outputs']['atol'],
                               config['tolerances']['source_outputs']['rtol'],
                               exact=True))
        checks.append(_compare([selection.gate[i] for i in ids], gate,
                               f'selection.{n}.scores',
                               config['tolerances']['source_outputs']['atol'],
                               config['tolerances']['source_outputs']['rtol']))
    return {
        'kind': 'historical policy boundary and source-priority parity',
        'passed': True, 'checks': checks,
        'cases': {'empty': 0, 'singleton': 10.0, 'two_row_count': 1,
                  'lexical_tie': list(tie.selected_ids), 'unbounded_inclusion': True,
                  'counts': {'298': 194, '596': 387}},
    }


def cross_version_status():
    path = os.environ.get('HISTORICAL_ENSEMBLE_CROSS_VERSION_RECEIPT')
    if path and Path(path).is_file():
        from ..semantic import read_json
        receipt = read_json(path)
        return {'status': 'executed', 'passed': receipt.get('passed') is True,
                'receipt_path': str(path), 'receipt_sha256': sha256(Path(path)),
                'summary': receipt}
    return {
        'status': 'not-attempted',
        'passed': None,
        'limitation': 'No isolated source-era environment receipt was supplied. '
                      'Same-environment parity remains mandatory; cross-version '
                      'historical numerics are not claimed.',
    }


def verify_equivalence(config, context, store):
    synthetic = synthetic_parity(config)
    real = real_development_parity(config, context, store)
    policy = selection_boundary_checks(config)
    cross_version = cross_version_status()
    passed = synthetic['passed'] and real['passed'] and policy['passed']
    return {
        'schema_version': config['output_schema']['equivalence'],
        'kind': 'historical ensemble equivalence evidence',
        'passed': passed,
        'mandatory_same_environment_passed': passed,
        'tolerances': deepcopy(config['tolerances']),
        'synthetic': synthetic,
        'real_development_subset': real,
        'selection_boundaries': policy,
        'cross_version': cross_version,
        'classification': {
            'architecture': 'equivalent-implementation for selected heads and policy; '
                            'documented approximations for frozen encoder provenance '
                            'and current validation geometry',
            'numerical': ('exact decisions within declared tolerances'
                           if passed else 'unresolved discrepancy'),
            'identity': 'numerical equivalence does not imply artifact identity',
        },
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
        'historical_outputs_read': False,
        'protected_final_or_test_read': False,
    }
