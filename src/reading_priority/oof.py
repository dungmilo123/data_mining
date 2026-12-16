"""Cache per-model out-of-fold (OOF) and test predictions of the v1/v2 components in artifacts/oof/.

Same folds, seeds, features and model settings as the cross-fit validation of the v2 container
(_submited_container/mse-ft-minilm_ensemble/mse_ft/train_v2.py): crossfit.make_folds(); fold k is
fitted with seed SEED + k and the full-train fit (test predictions) with seed SEED. Components: the
four baseline models (ridge, svr, knn, logit; baseline.py) and the fine-tuned MiniLM regressor
(ft; finetune.py).

Files written to artifacts/oof/
    folds.npy                 fold index (0..N_FOLDS-1) per train row
    y.npy                     train labels
    ids_train.npy, ids_test.npy, is_paper_train.npy, is_paper_test.npy
    <name>_oof.npy            raw OOF predictions (label scale), train-row order
    <name>_test.npy           raw test predictions from the full-train fit, test-row order
    meta.json                 names of the components built so far, v1/v2 weights, combination rule, seeds
    parts/<group>_<k>.npz     per-fit intermediate results (k = -1: full-train fit), for resuming

Predictions are stored raw, i.e. before baseline.combine() pushes non-papers down.
Finished components and finished single fits are skipped, so build() is resumable.
CLI: uv run --frozen python scripts/oof_cache.py      (DM_WORKERS, at most 2 are used; DM_THREADS)
"""
import json
import os
import time

os.environ.setdefault("DM_WORKERS", "2")  # other jobs may be running on this machine

import numpy as np  # noqa: E402

from . import baseline as B  # noqa: E402
from .crossfit import N_FOLDS, SEED, make_folds  # noqa: E402
from .data import OOF  # noqa: E402
from .finetune import EPOCHS, FT_MODEL, FineTuned  # noqa: E402
from .parallel import N_WORKERS, THREADS, run_parallel  # noqa: E402

OUT = OOF
PARTS = OUT / "parts"
MAX_WORKERS = 2
GROUPS = {"base": list(B.WEIGHTS), "ft": ["ft"]}  # models that come out of one fit together
FITS = [-1] + list(range(N_FOLDS))  # -1 = full-train fit -> test predictions
# Reference blends stored in meta.json (reported by scripts/eval_blend.py; v1 weights are the base of
# every ranking blend in experiments/). The containers keep their own frozen weights in config.json.
V1_WEIGHTS = B.WEIGHTS
V2_WEIGHTS = {**B.WEIGHTS, "ft": 2.5}  # fine-tuned model weighs as much as the other four combined

_DATA = None


def _data():
    global _DATA
    if _DATA is None:
        tr, te, emb = B.load()
        y = tr["Label"].to_numpy()
        folds = make_folds(tr, y)
        _DATA = tr, te, emb, y, folds
    return _DATA


def _job(group, k):
    """Worker job: fit `group` for fold k (or on all train rows if k == -1) and save its predictions."""
    t0 = time.time()
    tr, te, emb, y, folds = _data()
    if k == -1:
        fit_df, fit_y, pred_df, seed = tr, y, te, SEED
    else:
        a, b = folds[k]
        fit_df, fit_y, pred_df, seed = tr.iloc[a], y[a], tr.iloc[b], SEED + k
    if group == "base":
        parts = B.Ensemble(emb).fit(fit_df, fit_y).predict_parts(pred_df)
    else:
        parts = {"ft": FineTuned(seed=seed).fit(fit_df, fit_y).predict(pred_df)}
    PARTS.mkdir(parents=True, exist_ok=True)
    tmp = PARTS / f"{group}_{k}.tmp.npz"
    np.savez(tmp, **{n: np.asarray(v, dtype=np.float64) for n, v in parts.items()})
    os.replace(tmp, PARTS / f"{group}_{k}.npz")
    print(f"{group} fit {k} done ({time.time() - t0:.0f}s)", flush=True)
    return group, k


def _done(names):
    return all((OUT / f"{n}_{s}.npy").exists() for n in names for s in ("oof", "test"))


def missing(names):
    """Names (of `names`) whose <name>_oof.npy / _test.npy or the shared cache files are missing."""
    shared = all((OUT / f"{k}.npy").exists() for k in
                 ("y", "folds", "ids_train", "ids_test", "is_paper_train", "is_paper_test"))
    if not (shared and (OUT / "meta.json").exists()):
        return list(names)
    return [n for n in names if not _done([n])]


def group_of(name):
    return next(g for g, names in GROUPS.items() if name in names)


def build(groups=None):
    """Build (or resume) the cache for `groups` (default: all of GROUPS)."""
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tr, te, emb, y, folds = _data()
    fold_idx = np.full(len(tr), -1)
    for k, (a, b) in enumerate(folds):
        fold_idx[b] = k
    assert (fold_idx >= 0).all()
    np.save(OUT / "folds.npy", fold_idx)
    np.save(OUT / "y.npy", y)
    np.save(OUT / "ids_train.npy", tr["id"].to_numpy().astype(str))
    np.save(OUT / "ids_test.npy", te["id"].to_numpy().astype(str))
    np.save(OUT / "is_paper_train.npy", tr["is_paper"].to_numpy().astype(bool))
    np.save(OUT / "is_paper_test.npy", te["is_paper"].to_numpy().astype(bool))

    groups = list(GROUPS) if groups is None else list(groups)
    todo = [g for g, names in GROUPS.items() if g in groups and not _done(names)]
    # Fine-tuning jobs first (longest); the full-train fit is the longest of each group.
    jobs = [(g, k) for g in sorted(todo, key=lambda g: g != "ft") for k in FITS
            if not (PARTS / f"{g}_{k}.npz").exists()]
    workers = min(N_WORKERS, MAX_WORKERS)
    print(f"components to build: {todo or 'none'}; {len(jobs)} fits, "
          f"{workers} workers x {THREADS} threads", flush=True)
    if jobs:
        run_parallel(_job, jobs, workers=workers, threads=THREADS)

    for g in todo:
        res = {k: np.load(PARTS / f"{g}_{k}.npz") for k in FITS}
        for n in GROUPS[g]:
            oof = np.full(len(tr), np.nan)
            for k, (a, b) in enumerate(folds):
                oof[b] = res[k][n]
            test = res[-1][n]
            assert np.isfinite(oof).all() and test.shape == (len(te),) and np.isfinite(test).all()
            np.save(OUT / f"{n}_oof.npy", oof)
            np.save(OUT / f"{n}_test.npy", test)

    meta = {
        # Only components whose OOF and test files exist (e.g. build(["base"]) has no ft), so that
        # crossfit.load_cache() with the default components never asks for a missing file.
        "components": [n for names in GROUPS.values() for n in names if _done([n])],
        "weights": {"v1": V1_WEIGHTS, "v2": V2_WEIGHTS},
        "combine": "baseline.combine: weighted mean of the raw predictions (label scale 1-5, no "
                   "standardisation), sum(w*p)/sum(w); rows with is_paper == False get -10",
        "n_folds": N_FOLDS,
        "seed": SEED,
        "folds": "StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(train, Label)",
        "fit_seeds": "fold k: seed + k (used by the fine-tune only); full-train fit: seed",
        "ft_model": FT_MODEL,
        "ft_epochs": EPOCHS,
        "knn_model": B.KNN_MODEL,
        "n_train": len(tr),
        "n_test": len(te),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"cache complete -> {OUT}  ({time.time() - t0:.0f}s)", flush=True)


def ensure(names):
    """Build the OOF/test predictions of the cached components in `names` if any is missing."""
    todo = missing(names)
    if todo:
        print(f"artifacts/oof: missing {todo}; building them (resumable)", flush=True)
        build(sorted({group_of(n) for n in todo}))
