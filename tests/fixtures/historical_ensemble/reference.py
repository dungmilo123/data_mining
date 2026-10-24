"""Attributed source-style reference logic for Change 04 equivalence tests.

Adapted from the read-only historical files identified in
``source-provenance.json`` (``gpt/models/features.py``, ``gpt/strong.py``,
``gpt/ensemble.py``).  Only the inspected cleaner, selected-head, combination
and priority logic is retained.  Search loops, CLI side effects, historical
runtime imports, CatBoost, neural and unused estimator families are removed.
No historical data, prediction payload or fitted estimator is read.

The historical checkout declared no license, so this fragment is attributed
research material rather than a redistribution under a claimed license.  It is
deliberately independent of the production package: direct sklearn/pandas
operations and source arithmetic order are used.
"""
from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVR


def clean_text(value):
    return re.sub(r"\s+", " ", html.unescape(str(value))).strip().lower()


def author_tokens(text):
    return [clean_text(a) for a in text.split(",") if a.strip()]


def meta(train, test):
    venue = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    a, b = venue.fit_transform(train[["venue"]]), venue.transform(test[["venue"]])
    median = train.year.median()
    def numeric(frame):
        return np.column_stack([(frame.year.fillna(median).to_numpy() - 2021) / 5,
                                frame.authors.eq("").to_numpy()])
    return np.column_stack([a, numeric(train)]), np.column_stack([b, numeric(test)])


def to_priority(prediction, frac=0.65, ids=None, gate=None):
    """Source priority function, retained verbatim in behavior."""
    prediction = np.asarray(prediction, dtype=float)
    n = len(prediction)
    ids = np.arange(n).astype(str) if ids is None else np.asarray(ids).astype(str)
    if not 0 <= frac <= 1 or not np.isfinite(prediction).all():
        raise ValueError("Invalid fraction or rank scores")
    gate = prediction if gate is None else np.asarray(gate, dtype=float)
    if gate.shape != prediction.shape or not np.isfinite(gate).all():
        raise ValueError("Invalid gate scores")
    m = int(np.floor(n * frac + 0.5))
    selected = np.lexsort((ids, -gate))[:m]
    selected = selected[np.lexsort((ids[selected], -prediction[selected]))]
    priorities = np.zeros(n)
    priorities[selected] = np.linspace(10, 1, m)
    return priorities


def metric(truth, priorities, ids=None):
    truth, priorities = np.asarray(truth), np.asarray(priorities, dtype=float)
    ids = np.arange(len(truth)).astype(str) if ids is None else np.asarray(ids).astype(str)
    if truth.shape != priorities.shape or not np.isfinite(priorities).all() or (priorities < 0).any():
        raise ValueError("Invalid priorities")
    idx = np.flatnonzero(priorities > 0)
    if not len(idx):
        return 0.0, 0.0, 0.0
    idx = idx[np.lexsort((ids[idx], -priorities[idx]))]
    weight = 1 / np.log2(np.arange(len(idx)) + 2)
    q = float(np.average((truth[idx] - 1) / 4, weights=weight))
    r = float(np.sum(truth[idx] > 1) / max(np.sum(truth > 1), 1))
    return (2 * q * r / (q + r) if q + r else 0.0), q, r


def lexical_block(ma, tx, ax, variant="full"):
    """Source lexical block with only the declared source blocks removed."""
    blocks = []
    if variant in ("full", "no-authors"):
        blocks.append(tx)
    if variant == "full":
        blocks.append(0.4 * ax)
    blocks.append(csr_matrix(0.3 * ma))
    return hstack(blocks, format="csr")


def mixed_kernel(kfit, tx, tz, ax, az, variant="full"):
    fit, pred = kfit
    fit = fit + (0.15 * (tx @ tx.T).toarray() if variant in ("full", "no-authors") else 0)
    pred = pred + (0.15 * (tz @ tx.T).toarray() if variant in ("full", "no-authors") else 0)
    fit = fit + (0.1 * (ax @ ax.T).toarray() if variant == "full" else 0)
    pred = pred + (0.1 * (az @ ax.T).toarray() if variant == "full" else 0)
    return fit, pred


def pipeline(train, test, emb_train, emb_test, variant="full"):
    """Fit only the selected source heads with source-era four-output targets."""
    if not isinstance(train, pd.DataFrame) or not isinstance(test, pd.DataFrame):
        raise TypeError("reference rows must be pandas frames")
    y = train.Label.to_numpy()
    targets = np.column_stack([y, y > 1, y >= 3, ((y - 1) / 4) ** 2])
    ma, mb = meta(train, test)
    x = np.column_stack([emb_train, ma * 0.10])
    z = np.column_stack([emb_test, mb * 0.10])
    title = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                            max_features=24000)
    tx = title.fit_transform(train.title.map(clean_text))
    tz = title.transform(test.title.map(clean_text))
    authors = TfidfVectorizer(analyzer=author_tokens, min_df=2)
    ax = authors.fit_transform(train.authors)
    az = authors.transform(test.authors)
    lexical_train = lexical_block(ma, tx, ax, variant)
    lexical_test = lexical_block(mb, tz, az, variant)
    lexical = Ridge(alpha=1, solver="lsqr").fit(lexical_train, targets).predict(lexical_test)
    svr_rank = SVR(C=4, gamma=2, epsilon=0.3).fit(x, y).predict(z)
    kfit, kpred = rbf_kernel(x, gamma=2), rbf_kernel(z, x, gamma=2)
    inclusion = KernelRidge(alpha=0.1, kernel="precomputed").fit(kfit, targets).predict(kpred)
    mixed_fit, mixed_pred = mixed_kernel((kfit, kpred), tx, tz, ax, az, variant)
    bge = KernelRidge(alpha=1, kernel="precomputed").fit(mixed_fit, targets).predict(mixed_pred)
    mpnet_rank = 0.5 * svr_rank + 0.5 * lexical[:, 0]
    mpnet_gate = 0.5 * inclusion[:, 1] + 0.5 * lexical[:, 1]
    final_rank = 0.25 * mpnet_rank + 0.75 * bge[:, 0]
    final_gate = 0.25 * mpnet_gate + 0.75 * bge[:, 1]
    selection_gate = 0.8 * (final_rank - 1) / 4 + (1 - 0.8) * final_gate
    priority = to_priority(final_rank, 0.65, test.id.to_numpy(), selection_gate)
    if "Label" in test:
        score, q, r = metric(test.Label.to_numpy(), priority, test.id.to_numpy())
    else:
        score, q, r = None, None, None
    return {
        'targets': targets, 'ma': ma, 'mb': mb, 'x': x, 'z': z,
        'tx': tx, 'tz': tz, 'ax': ax, 'az': az,
        'lexical_train': lexical_train, 'lexical_test': lexical_test,
        'lexical': lexical, 'svr_rank': svr_rank,
        'kfit': kfit, 'kpred': kpred, 'inclusion': inclusion,
        'mixed_fit': mixed_fit, 'mixed_pred': mixed_pred, 'bge': bge,
        'mpnet_rank': mpnet_rank, 'mpnet_gate': mpnet_gate,
        'final_rank': final_rank, 'final_gate': final_gate,
        'selection_gate': selection_gate, 'priority': priority,
        'metrics': {'score': score, 'q': q, 'r': r},
        'variant': variant,
    }
