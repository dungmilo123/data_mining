"""SPECTER2 adapter kernel SVR member (idea from another team's repo, own implementation).

Inputs: artifacts/emb_specter2-<adapter>_title.npy for the adapters in the settings (scripts/embed_specter2_adapters.py;
[CLS] title vectors, train rows then test rows), L2-normalized here.
Kernel: one RBF kernel per adapter, gamma = 1 / (d * Var(train vectors)), averaged over the adapters.
Target: g = (y - 1) / 4 plus a bonus for y > 1: (g + bonus * [y > 1]) / (1 + bonus).
Model: SVR(kernel="precomputed", C, epsilon), fitted per cross-fit fold (OOF rows) and on the full train (test rows).
Deterministic and fast (seconds), so the predictions are computed in memory on every run, not cached.
"""
import sys

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR

from reading_priority.data import ARTIFACTS

EMBED_CMD = "uv run --frozen --with adapters==1.3.0 python scripts/embed_specter2_adapters.py"


def load_embeddings(adapters):
    out = {}
    for a in adapters:
        p = ARTIFACTS / f"emb_specter2-{a}_title.npy"
        if not p.exists():
            sys.exit(f"ERROR: {p} not found; build it with: {EMBED_CMD}")
        e = np.load(p).astype(np.float64)
        out[a] = e / np.linalg.norm(e, axis=1, keepdims=True)
    return out


def kernels(emb, a, b):
    """Mean RBF kernel over the adapters: (rows a x rows a, rows b x rows a); gamma from rows a only."""
    ka = kb = 0.0
    for x in emb.values():
        g = 1.0 / (x.shape[1] * x[a].var())
        ka = ka + rbf_kernel(x[a], x[a], gamma=g)
        kb = kb + rbf_kernel(x[b], x[a], gamma=g)
    return ka / len(emb), kb / len(emb)


def target(y, bonus):
    g = (np.asarray(y, float) - 1) / 4.0
    return (g + bonus * (g > 0)) / (1 + bonus)


def fit_predict(emb, a, b, y_a, s):
    ka, kb = kernels(emb, a, b)
    return SVR(kernel="precomputed", C=s["C"], epsilon=s["epsilon"]).fit(ka, target(y_a, s["bonus"])).predict(kb)


def predict(settings, y, folds, test=True):
    """Raw (uncalibrated) scores: (OOF scores for the train rows, test scores or None)."""
    emb = load_embeddings(settings["adapters"])
    n_tr = len(y)
    n_all = len(next(iter(emb.values())))
    oof = np.empty(n_tr)
    for k in np.unique(folds):
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        oof[b] = fit_predict(emb, a, b, y[a], settings)
    te = fit_predict(emb, np.arange(n_tr), np.arange(n_tr, n_all), y, settings) if test else None
    return oof, te
