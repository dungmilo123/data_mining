"""v2 full training run (no cache): baseline ensemble (reading_priority.baseline) + fine-tuned title
regressor (reading_priority.finetune). The former `train_v2.py`; about 60 min on CPU.

Validation ("cross-fit" CV): one stratified 5-fold OOF run. For each fold k, the cutoff is
tuned only on the OOF predictions of the other four folds and then applied to fold k, which is
scored on random 298-row subsets. The same run also reports v1 (no fine-tuned model) for an
apples-to-apples comparison. The final cutoff is tuned on the full OOF predictions.

Usage:  uv run --frozen python scripts/embed.py && uv run --frozen python _submited_container/mse-ft-minilm_ensemble/run.py train
        Folds run in parallel processes: DM_WORKERS=3 (default) x DM_THREADS=cores/workers.
        DM_WORKERS=1 runs everything sequentially in one process (~60 min).
Output: mse-ft-minilm_ensemble.csv in the model folder (the same file `run.py` builds from the cache);
        with DM_ARTIFACTS set, <DM_ARTIFACTS>/csv/ instead. A result whose md5 differs from expected_md5
        is not written over the committed CSV unless `run.py train --force`: it is saved to
        <ARTIFACTS>/csv/mse-ft-minilm_ensemble.csv instead and the run exits with code 1.
"""
import time

import numpy as np
import pandas as pd

from reading_priority import baseline as B
from reading_priority.crossfit import N_FOLDS, crossfit_score, fold_index, make_folds
from reading_priority.finetune import FineTuned
from reading_priority.parallel import N_WORKERS, THREADS, run_parallel

from .blend import fallback_path, load_config, notice, write_csv

SEED = B.SEED
V1_WEIGHTS = B.WEIGHTS


def fit_parts(tr_df, y, pred_df, emb, seed):
    parts = B.Ensemble(emb).fit(tr_df, y).predict_parts(pred_df)
    parts["ft"] = FineTuned(seed=seed).fit(tr_df, y).predict(pred_df)
    return parts


_DATA = None


def _job(k):
    """Worker job: k in 0..N_FOLDS-1 -> OOF parts for fold k; k == -1 -> full-train fit, test parts."""
    global _DATA
    if _DATA is None:
        tr, te, emb = B.load()
        y = tr["Label"].to_numpy()
        folds = make_folds(tr, y)
        _DATA = tr, te, emb, y, folds
    tr, te, emb, y, folds = _DATA
    if k == -1:
        return k, fit_parts(tr, y, te, emb, SEED)
    a, b = folds[k]
    return k, fit_parts(tr.iloc[a], y[a], tr.iloc[b], emb, SEED + k)


def crossfit_report(name, pred, folds, ids, y):
    s, q, r, per_fold = crossfit_score(pred, y, fold_index(folds, len(y)), ids)
    print(f"{name}: CROSS-FIT CV score={s:.4f} (fold std {np.std(per_fold):.4f})  Q={q:.4f}  R={r:.4f}  "
          f"folds={[round(v, 4) for v in per_fold]}", flush=True)


def train(model_dir, out=None, force=False):
    t0 = time.time()
    cfg = load_config(model_dir)
    note = notice(model_dir, cfg, out, force)
    if note:
        print(note, flush=True)
    v2_weights = cfg["weights"]
    tr, te, emb = B.load()
    y, ids = tr["Label"].to_numpy(), tr["id"].to_numpy()
    folds = make_folds(tr, y)

    # The 5 CV folds and the final full-train fit are independent, so they run in parallel
    # worker processes (DM_WORKERS, default 3); the final fit is queued first because it's the longest.
    results = dict(run_parallel(_job, [(-1,)] + [(k,) for k in range(N_FOLDS)]))
    print(f"all fits done ({time.time() - t0:.0f}s, {N_WORKERS} workers x {THREADS} threads)", flush=True)
    oof = {}
    for k, (a, b) in enumerate(folds):
        for name, v in results[k].items():
            oof.setdefault(name, np.zeros(len(tr)))[b] = v

    crossfit_report("v1 (no fine-tune)", B.combine(oof, V1_WEIGHTS, tr), folds, ids, y)
    pred_oof = B.combine(oof, v2_weights, tr)
    crossfit_report("v2 (+ fine-tune)  ", pred_oof, folds, ids, y)

    cut = B.best_cutoff(ids, pred_oof, y, SEED)
    pred = B.combine(results[-1], v2_weights, te)
    sub = pd.DataFrame({"id": te["id"], "priority": B.to_priority(pred, cut).round(6)})
    out, digest = write_csv(model_dir, cfg, sub, out, force=force, fallback=fallback_path(cfg))
    print(f"final cutoff={cut:.3f}  recommended={(sub.priority > 0).mean():.1%}  -> {out}  md5 {digest} ({'==' if digest == cfg['expected_md5'] else '!='} expected)  "
          f"({time.time() - t0:.0f}s)")
