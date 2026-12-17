"""Experiment: LLM Yes/No question features (experiments/llm_features.py) inside the cross-fit protocol.

Components (both predict the 1-5 label; LLM features are standardised with a StandardScaler fitted
on the training rows of each fit only):
    llm_ridge   Ridge(alpha=--alpha-llm) on the standardised LLM features alone
    ridge_llm   the baseline ridge (features from baseline.Ensemble._feats: embeddings + title
                TF-IDF + metadata one-hot, Ridge(alpha=8.0) as in baseline.Ensemble.fit) with the
                standardised LLM features times --scale appended as extra columns
Folds: artifacts/oof/folds.npy (seed-0 folds of scripts/oof_cache.py). Ridge has no randomness.

Evaluation (reading_priority.crossfit: crossfit_score; calibrate_oof of ft_rank):
    per question: Spearman of the raw feature with the label (train rows)
    single components: Spearman, AUC (label > 1), cross-fit score (non-papers pushed down)
    v3a = ridge 1, svr 0.5, knn 0.5, logit 0.5, ft_rank 2.5 (calibrated)  -> must print 0.6597
    v3a + llm_ridge at 0.25 / 0.5 / 1.0;  v3a with ridge replaced by ridge_llm

Output: artifacts/oof/llm_ridge_oof.npy, artifacts/oof/ridge_llm_oof.npy (raw, label scale, train order)
        --test: full-train fit only -> artifacts/oof/llm_ridge_test.npy, artifacts/oof/ridge_llm_test.npy
        artifacts/oof/llm_exp_meta.json (settings of the last run of each kind)
These files are not added to artifacts/oof/meta.json, so scripts/eval_blend.py is unaffected.

Usage:  uv run --frozen python experiments/exp_llm.py [--scale 1.0] [--alpha-llm 10] [--feats artifacts/llm_q_qwen05.npy]
        uv run --frozen python experiments/exp_llm.py --test
        uv run --frozen python experiments/exp_llm.py --check-ridge   (also refits the plain ridge; must match ridge_oof.npy)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reading_priority import crossfit as E  # noqa: E402
from reading_priority.data import ARTIFACTS  # noqa: E402
from llm_features import QUESTIONS  # noqa: E402

B = E.B
ROOT = E.ROOT
OOF = E.OOF
RIDGE_ALPHA = 8.0  # as in baseline.Ensemble.fit
W_RANK = 2.5
LLM_WEIGHTS = (0.25, 0.5, 1.0)
NAMES = ("llm_ridge", "ridge_llm")


def fit_predict(fit_df, fit_y, pred_df, F, emb, scale, alpha_llm, check_ridge=False):
    """{name: predictions for pred_df}; F is the LLM feature matrix in the shared row space."""
    sc = StandardScaler().fit(F[fit_df["row"].to_numpy()])
    Z_fit = sc.transform(F[fit_df["row"].to_numpy()])
    Z_pred = sc.transform(F[pred_df["row"].to_numpy()])
    out = {"llm_ridge": Ridge(alpha=alpha_llm).fit(Z_fit, fit_y).predict(Z_pred)}
    ens = B.Ensemble(emb)
    X_fit, _ = ens._feats(fit_df, fit=True)
    X_pred, _ = ens._feats(pred_df, fit=False)
    if check_ridge:
        out["ridge_check"] = Ridge(alpha=RIDGE_ALPHA).fit(X_fit, fit_y).predict(X_pred)
    X_fit = sparse.hstack([X_fit, sparse.csr_matrix(scale * Z_fit)]).tocsr()
    X_pred = sparse.hstack([X_pred, sparse.csr_matrix(scale * Z_pred)]).tocsr()
    out["ridge_llm"] = Ridge(alpha=RIDGE_ALPHA).fit(X_fit, fit_y).predict(X_pred)
    return out


def row(label, p, c, base=None):
    y = c["y"]
    s, q, r, pf = E.crossfit_score(p, y, c["folds"], c["ids_train"])
    diff = f"{s - base:+7.4f}" if base is not None else f"{'':>7}"
    print(f"{label:<28} {spearmanr(p, y)[0]:8.4f} {roc_auc_score(y > 1, p):7.4f} {s:8.4f} {q:7.4f} "
          f"{r:7.4f} {diff}  " + " ".join(f"{v:.4f}" for v in pf), flush=True)
    return s


def main():
    ap = argparse.ArgumentParser(description="LLM question features in the cross-fit protocol (see docstring).")
    ap.add_argument("--feats", default=str(ARTIFACTS / "llm_q_qwen05.npy"), help="feature matrix (.npy)")
    ap.add_argument("--scale", type=float, default=1.0, help="factor on the standardised LLM columns in ridge_llm")
    ap.add_argument("--alpha-llm", type=float, default=10.0, help="Ridge alpha of llm_ridge")
    ap.add_argument("--test", action="store_true", help="full-train fit only -> *_test.npy")
    ap.add_argument("--check-ridge", action="store_true", help="refit the plain ridge and compare to ridge_oof.npy")
    args = ap.parse_args()

    t0 = time.time()
    F = np.load(args.feats).astype(np.float64)
    tr, te, emb = B.load()
    assert F.shape == (len(tr) + len(te), len(QUESTIONS)) and np.isfinite(F).all(), F.shape
    y = tr["Label"].to_numpy()
    settings = {"feats": str(args.feats), "scale": args.scale, "alpha_llm": args.alpha_llm,
                "ridge_alpha": RIDGE_ALPHA}
    meta_f = OOF / "llm_exp_meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}

    if args.test:
        p = fit_predict(tr, y, te, F, emb, args.scale, args.alpha_llm)
        for n in NAMES:
            assert p[n].shape == (len(te),) and np.isfinite(p[n]).all()
            np.save(OOF / f"{n}_test.npy", p[n])
        meta["test"] = settings
        meta_f.write_text(json.dumps(meta, indent=2))
        print(f"wrote {', '.join(f'{n}_test.npy' for n in NAMES)} to {OOF}  ({time.time() - t0:.0f}s)")
        return

    c = E.load_rank()  # OOF cache + calibrated ft_rank
    folds = c["folds"]
    assert (c["y"] == y).all() and (c["ids_train"] == tr["id"].to_numpy().astype(str)).all()

    print("per-question Spearman with the label (raw feature, all train rows):")
    for j, q in enumerate(QUESTIONS):
        print(f"  {spearmanr(F[:len(tr), j], y)[0]:+.4f}  {q}")

    oof = {n: np.full(len(tr), np.nan) for n in NAMES + (("ridge_check",) if args.check_ridge else ())}
    for k in np.unique(folds):
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        p = fit_predict(tr.iloc[a], y[a], tr.iloc[b], F, emb, args.scale, args.alpha_llm, args.check_ridge)
        for n in oof:
            oof[n][b] = p[n]
        print(f"fold {k} done ({time.time() - t0:.0f}s)", flush=True)
    for n in NAMES:
        assert np.isfinite(oof[n]).all()
        np.save(OOF / f"{n}_oof.npy", oof[n])
        c["oof"][n] = oof[n]
    meta["oof"] = settings
    meta_f.write_text(json.dumps(meta, indent=2))
    if args.check_ridge:
        print(f"check: max |refit ridge - cached ridge_oof| = {np.abs(oof['ridge_check'] - c['oof']['ridge']).max():.2e}")

    print(f"\nsettings: {settings}")
    print(f"{'config':<28} {'spearman':>8} {'auc>1':>7} {'crossfit':>8} {'Q':>7} {'R':>7} {'diff':>7}  per-fold scores")
    for n in ("ridge",) + NAMES:
        row(n, E.blend(c, {n: 1.0}), c)
    v1 = c["meta"]["weights"]["v1"]
    w_v3a = dict(v1, ft_rank=W_RANK)
    base = row("v3a", E.blend(c, w_v3a), c)
    for w in LLM_WEIGHTS:
        row(f"v3a + llm_ridge {w}", E.blend(c, dict(w_v3a, llm_ridge=w)), c, base)
    w_rep = {("ridge_llm" if n == "ridge" else n): v for n, v in w_v3a.items()}
    row("v3a, ridge -> ridge_llm", E.blend(c, w_rep), c, base)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
