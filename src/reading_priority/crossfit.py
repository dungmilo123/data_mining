"""Shared cross-fit validation protocol and the artifacts/oof/ prediction cache.

Folds: StratifiedKFold(N_FOLDS=5, shuffle=True, random_state=SEED=42) on the train labels (the
"seed-0 folds" of the experiment notes); fold k is fitted with seed SEED + k, the full-train fit with
SEED. The fold index per train row is cached as artifacts/oof/folds.npy (reading_priority.oof).

crossfit_score(): for each fold k the cutoff is tuned only on the OOF predictions of the other folds
(baseline.best_cutoff) and fold k is scored on 200 random 298-row subsets (baseline.split_score, rng
seed SEED + k). Used by every container's `run.py score`, scripts/eval_blend.py and experiments/.

Ranking scores (reading_priority.rankloss) are not on the 1-5 label scale, so they are calibrated
without leakage:
    OOF rows:  1. z-score within each fold (label-free; every fold's model has its own score scale),
               2. per fold, a linear map score -> label fitted only on the other folds' OOF rows.
    test rows: label-free z-score over the 596 test scores, then the linear map fitted on ALL OOF
               rows (per-fold z-scored OOF scores vs labels). No test labels involved.

Usage in experiments:
    from reading_priority import crossfit as E
    c = E.load_cache(); s, q, r, per_fold = E.crossfit_score(E.blend(c, {"ridge": 1, "ft": 2}), c["y"], c["folds"])
"""
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import baseline as B
from .data import OOF, ROOT  # noqa: F401  (ROOT re-exported for experiments)

SEED = B.SEED
N_FOLDS = 5


def make_folds(tr, y):
    """[(train_idx, val_idx)] of the shared cross-fit folds."""
    return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(tr, y))


def fold_index(folds, n):
    """Fold number (0..N_FOLDS-1) per row from make_folds() output."""
    idx = np.full(n, -1)
    for k, (_, b) in enumerate(folds):
        idx[b] = k
    assert (idx >= 0).all()
    return idx


def load_cache(path=OOF, components=None):
    """Dict with meta, y, folds, ids, is_paper, oof {name: array} and test {name: array} (if cached).
    `components` defaults to the components listed in meta.json."""
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    c = {"meta": meta}
    for k in ("y", "folds", "ids_train", "ids_test", "is_paper_train", "is_paper_test"):
        c[k] = np.load(path / f"{k}.npy")
    names = meta["components"] if components is None else components
    c["oof"] = {n: np.load(path / f"{n}_oof.npy") for n in names}
    c["test"] = {n: np.load(path / f"{n}_test.npy") for n in names
                 if (path / f"{n}_test.npy").exists()}
    return c


def blend(c, weights, part="oof"):
    """baseline.combine() of cached components: weighted mean, non-papers pushed down."""
    suffix = "train" if part == "oof" else "test"
    return B.combine(c[part], weights, {"is_paper": c[f"is_paper_{suffix}"]})


def crossfit_score(oof_pred, y, folds, ids=None, seed=SEED, n_draws=200):
    """Cross-fit CV score. `folds` is the fold index per row.

    Returns (mean score, mean Q, mean R, per-fold scores). `ids` (tie-breaking in the metric)
    default to the cached train ids.
    """
    oof_pred, y, folds = np.asarray(oof_pred, dtype=float), np.asarray(y), np.asarray(folds)
    ids = np.load(OOF / "ids_train.npy") if ids is None else np.asarray(ids)
    rows = []
    for k in np.unique(folds):
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        cut = B.best_cutoff(ids[a], oof_pred[a], y[a], seed)  # tuned without fold k
        rows.append(B.split_score(ids[b], oof_pred[b], y[b], cut,
                                  np.random.default_rng(seed + int(k)), n_draws=n_draws))
    m = np.mean(rows, axis=0)
    return float(m[0]), float(m[1]), float(m[2]), [float(r[0]) for r in rows]


def zscore_per_fold(raw, folds):
    z = np.empty(len(raw))
    for k in np.unique(folds):
        m = folds == k
        z[m] = (raw[m] - raw[m].mean()) / raw[m].std()
    return z


def calibrate_oof(raw, y, folds):
    """Leak-free calibrated OOF ranking scores (see module docstring)."""
    z = zscore_per_fold(raw, folds)
    cal = np.empty(len(z))
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        slope, icpt = np.polyfit(z[a], y[a], 1)
        cal[b] = slope * z[b] + icpt
    return cal


def calibrate_test(raw_oof, raw_te, y, folds):
    """Test ranking scores -> label scale: z-score over the test scores, then the linear map fitted
    on all OOF rows (per-fold z-scored OOF scores vs labels). No test labels involved.
    Returns (calibrated test scores, slope, intercept)."""
    z_oof = zscore_per_fold(raw_oof, folds)
    slope, icpt = np.polyfit(z_oof, y, 1)
    return slope * (raw_te - raw_te.mean()) / raw_te.std() + icpt, slope, icpt


def load_rank(path=OOF):
    """load_cache() plus the calibrated ranking fine-tune as OOF component 'ft_rank' (raw OOF scores
    in c['ft_rank_raw'])."""
    c = load_cache(path)
    c["ft_rank_raw"] = np.load(Path(path) / "ft_rank_oof.npy")
    c["oof"]["ft_rank"] = calibrate_oof(c["ft_rank_raw"], c["y"], c["folds"])
    return c
