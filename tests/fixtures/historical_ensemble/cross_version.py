#!/usr/bin/env python3
"""Standalone source-era parity check for an isolated historical environment.

Run with an isolated Python that has the declared source-era numeric packages.
It compares the local source-style reference with the production boundaries on
the shared synthetic fixture and writes a JSON receipt.  It never reads the
historical checkout, historical outputs or protected labels.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from reading_priority.historical_ensemble.config import load_config
from reading_priority.historical_ensemble.features import HistoricalFeatures, fixture_view
from reading_priority.historical_ensemble.models import (fit_bge_mixed_krr,
                                                         fit_lexical_ridge,
                                                         fit_mpnet_inclusion_krr,
                                                         fit_mpnet_svr, rbf)
from reading_priority.historical_ensemble.selection import historical_fixed
from tests.fixtures.historical_ensemble import reference, synthetic


class Pool:
    def request(self, papers):
        return tuple(p.id for p in papers)


class Store:
    def __init__(self, mappings):
        self.pool = Pool()
        self.mappings = mappings
        self.identity = 'synthetic-cross-version'
        self.payload_identity = {'format': 'synthetic-cross-version'}

    def lookup(self, encoder, papers):
        return np.vstack([self.mappings[encoder][p.id] for p in papers])


def compare(name, left, right, atol, rtol, results):
    left = np.asarray(left.toarray() if hasattr(left, 'toarray') else left)
    right = np.asarray(right.toarray() if hasattr(right, 'toarray') else right)
    if left.shape != right.shape:
        raise RuntimeError(f'{name}: shape differs {left.shape} != {right.shape}')
    maximum = float(np.max(np.abs(left - right))) if left.size else 0.0
    if not np.allclose(left, right, atol=atol, rtol=rtol):
        raise RuntimeError(f'{name}: tolerance failed max={maximum}')
    results.append({'name': name, 'max_abs_difference': maximum,
                    'atol': atol, 'rtol': rtol})


def main():
    config, checksum = load_config(ROOT / 'experiments/ensemble.json')
    train_views = [fixture_view(row['id'], row['title'], row['venue'], row['year'],
                                row['authors']) for row in synthetic.TRAIN]
    test_views = [fixture_view(row['id'], row['title'], row['venue'], row['year'],
                               row['authors']) for row in synthetic.TEST]
    labels = {row['id']: row['Label'] for row in synthetic.TRAIN}
    train_ids = [row['id'] for row in synthetic.TRAIN]
    test_ids = [row['id'] for row in synthetic.TEST]
    mpnet = synthetic.embeddings(synthetic.TRAIN + synthetic.TEST, offset=0)
    bge = synthetic.embeddings(synthetic.TRAIN + synthetic.TEST, offset=1)
    def mapping(matrix):
        return {row['id']: matrix[index] for index, row in enumerate(
            synthetic.TRAIN + synthetic.TEST)}
    store = Store({'mpnet': mapping(mpnet), 'bge': mapping(bge)})
    features = HistoricalFeatures(train_views, test_views, store)
    train_frame = reference.pd.DataFrame([synthetic.decoded(row) for row in synthetic.TRAIN])
    test_frame = reference.pd.DataFrame([synthetic.decoded(row) for row in synthetic.TEST])
    ref_mpnet = reference.pipeline(train_frame, test_frame,
                                   mpnet[:len(synthetic.TRAIN)],
                                   mpnet[len(synthetic.TRAIN):], 'full')
    ref_bge = reference.pipeline(train_frame, test_frame,
                                 bge[:len(synthetic.TRAIN)],
                                 bge[len(synthetic.TRAIN):], 'full')
    checks = []
    tolerances = config['tolerances']
    compare('metadata_train', features.metadata_train, ref_mpnet['ma'],
            tolerances['features']['atol'], tolerances['features']['rtol'], checks)
    compare('metadata_predict', features.metadata_predict, ref_mpnet['mb'],
            tolerances['features']['atol'], tolerances['features']['rtol'], checks)
    compare('title_train', features.title_train, ref_mpnet['tx'],
            tolerances['features']['atol'], tolerances['features']['rtol'], checks)
    compare('title_predict', features.title_predict, ref_mpnet['tz'],
            tolerances['features']['atol'], tolerances['features']['rtol'], checks)
    compare('author_train', features.author_train, ref_mpnet['ax'],
            tolerances['features']['atol'], tolerances['features']['rtol'], checks)
    compare('author_predict', features.author_predict, ref_mpnet['az'],
            tolerances['features']['atol'], tolerances['features']['rtol'], checks)
    mp_train, mp_test = features.semantic('mpnet', 'full')
    compare('rbf_train', rbf(mp_train, mp_train), ref_mpnet['kfit'],
            tolerances['kernels']['atol'], tolerances['kernels']['rtol'], checks)
    compare('rbf_predict', rbf(mp_test, mp_train), ref_mpnet['kpred'],
            tolerances['kernels']['atol'], tolerances['kernels']['rtol'], checks)
    bge_train, bge_test = features.semantic('bge', 'full')
    from reading_priority.historical_ensemble.models import mixed_kernels
    mixed_fit, mixed_pred, _, _ = mixed_kernels(
        bge_train, bge_test, features.kernel_blocks('full'))
    compare('mixed_train', mixed_fit, ref_bge['mixed_fit'],
            tolerances['kernels']['atol'], tolerances['kernels']['rtol'], checks)
    compare('mixed_predict', mixed_pred, ref_bge['mixed_pred'],
            tolerances['kernels']['atol'], tolerances['kernels']['rtol'], checks)
    lexical_train, lexical_test = features.lexical('full')
    lexical = fit_lexical_ridge(lexical_train, [labels[i] for i in train_ids],
                                lexical_test, train_ids, test_ids,
                                config['heads']['lexical_ridge']['settings'])
    compare('lexical_rating', lexical.rating, ref_mpnet['lexical'][:, 0],
            tolerances['source_outputs']['atol'], tolerances['source_outputs']['rtol'],
            checks)
    compare('lexical_inclusion', lexical.inclusion, ref_mpnet['lexical'][:, 1],
            tolerances['source_outputs']['atol'], tolerances['source_outputs']['rtol'],
            checks)
    svr = fit_mpnet_svr(mp_train, [labels[i] for i in train_ids], mp_test,
                        train_ids, test_ids,
                        config['heads']['mpnet_svr']['settings'],
                        C=config['heads']['mpnet_svr']['C'],
                        gamma=config['heads']['mpnet_svr']['gamma'],
                        epsilon=config['heads']['mpnet_svr']['epsilon'])
    compare('svr_rating', svr.rating, ref_mpnet['svr_rank'],
            tolerances['source_outputs']['atol'], tolerances['source_outputs']['rtol'],
            checks)
    inclusion = fit_mpnet_inclusion_krr(
        mp_train, [labels[i] for i in train_ids], mp_test, train_ids, test_ids,
        config['heads']['mpnet_inclusion_krr']['settings'],
        alpha=config['heads']['mpnet_inclusion_krr']['alpha'],
        gamma=config['heads']['mpnet_inclusion_krr']['gamma'])
    compare('inclusion_krr', inclusion.inclusion, ref_mpnet['inclusion'][:, 1],
            tolerances['source_outputs']['atol'], tolerances['source_outputs']['rtol'],
            checks)
    bge_krr = fit_bge_mixed_krr(
        bge_train, [labels[i] for i in train_ids], bge_test,
        features.kernel_blocks('full'), train_ids, test_ids,
        config['heads']['bge_mixed_krr']['settings'],
        alpha=config['heads']['bge_mixed_krr']['alpha'],
        gamma=config['heads']['bge_mixed_krr']['gamma'])
    compare('bge_rating', bge_krr.rating, ref_bge['bge'][:, 0],
            tolerances['source_outputs']['atol'], tolerances['source_outputs']['rtol'],
            checks)
    compare('bge_inclusion', bge_krr.inclusion, ref_bge['bge'][:, 1],
            tolerances['source_outputs']['atol'], tolerances['source_outputs']['rtol'],
            checks)
    mpnet_rating = 0.5 * np.asarray(svr.rating) + 0.5 * np.asarray(lexical.rating)
    mpnet_gate = 0.5 * np.asarray(inclusion.inclusion) + 0.5 * np.asarray(lexical.inclusion)
    final_rating = 0.25 * mpnet_rating + 0.75 * np.asarray(bge_krr.rating)
    final_gate = 0.25 * mpnet_gate + 0.75 * np.asarray(bge_krr.inclusion)
    ref_final_rating = 0.25 * ref_mpnet['mpnet_rank'] + 0.75 * ref_bge['bge'][:, 0]
    ref_final_gate = 0.25 * ref_mpnet['mpnet_gate'] + 0.75 * ref_bge['bge'][:, 1]
    compare('final_rating', final_rating, ref_final_rating,
            tolerances['source_outputs']['atol'], tolerances['source_outputs']['rtol'],
            checks)
    compare('final_gate', final_gate, ref_final_gate,
            tolerances['source_outputs']['atol'], tolerances['source_outputs']['rtol'],
            checks)
    selection = historical_fixed(test_ids, final_rating, final_gate, keep=0.65,
                                 gain_weight=0.8)
    gate = 0.8 * (ref_final_rating - 1) / 4 + (1 - 0.8) * ref_final_gate
    ref_priority = reference.to_priority(ref_final_rating, 0.65,
                                         np.asarray(test_ids), gate)
    if [selection.priority[i] for i in test_ids] != list(ref_priority):
        raise RuntimeError('priority decisions differ exactly')
    receipt = {
        'passed': True,
        'schema': 'historical-ensemble-cross-version-v1',
        'configuration_checksum': checksum,
        'environment': {
            'python': platform.python_version(), 'platform': platform.platform(),
            'numpy': __import__('numpy').__version__,
            'scipy': __import__('scipy').__version__,
            'scikit-learn': __import__('sklearn').__version__,
            'pandas': __import__('pandas').__version__,
        },
        'checks': checks,
        'max_abs_difference': max(item['max_abs_difference'] for item in checks),
        'selection_priorities_exact': True,
        'historical_source_read': False,
    }
    destination = Path(sys.argv[1])
    destination.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n',
                           encoding='utf-8')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
