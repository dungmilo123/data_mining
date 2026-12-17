"""Experiment: train the classical components FOR the test mix (experiments/exp_shift.py showed that
test has no iclp and no kr 2024-25 rows; 640 train rows lie in that "absent region").

The baseline's ridge, svr and logit (reading_priority/baseline.py Ensemble: same features, same settings, same
cached folds) are refitted with per-row training weights. Schemes (training-fold rows only; the
held-out rows are always predicted as usual):
  S0  all rows weight 1 (reproduction check against artifacts/oof/<name>_oof.npy)
  S1  absent region 0.5, others 1          S2  absent region 0.25, others 1
  S3  absent region removed, others 1      S4  importance weights of exp_shift.py (0 if absent)
  S5  sqrt(importance weight) for present cells, 0.25 for the absent region
Rows with weight 0 are dropped from the fit (equivalent). The importance weights depend only on
covariates (venue, year bucket, is_paper of train and test rows); no test label is used. The
feature transforms (TF-IDF vocabulary, one-hot) are label-free and are fitted on ALL training-fold
rows in every scheme, as in the baseline, so a scheme only changes the estimators' sample weights.
knn: cached OOF, plus 'knn_r' = neighbours restricted to non-absent training-fold rows (used as
an extra blend row for S3 and S4). ft: cached in every scheme.

Every score uses the test-mix protocol of exp_shift.py (cutoff tuned on the other folds with
weighted subsets, held-out fold scored on weighted subsets; evaluation weights = the importance
weights, whatever the training scheme). fast_scores() computes the same numbers as
exp_shift.w_best_cutoff / w_split_score in one pass per subset; --eval asserts the equality.

Stages (checkpointed; each stops starting new work after --budget seconds):
  --fit     artifacts/oof/tmp_shifttrain_fold<k>.npz -> artifacts/oof/shifttrain_oof.npz
  --eval    items 1, 2, 4 (artifacts/oof/tmp_shifttrain_eval.json)
  --boot    item 3: paired bootstrap of every scheme's v2 blend vs S0 (same resamples as
            exp_shift.py --boot; artifacts/oof/tmp_shifttrain_boot.npy)   [--n-boot 100]
  --report  print the tables
Usage:  uv run --frozen python experiments/exp_shift_train.py --fit | --eval | --boot | --report  [--budget 100]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_shift as X  # noqa: E402  (stubs torch-dependent modules, loads reading_priority.crossfit)

E, B, SEED, OOF, N = X.E, X.B, X.SEED, X.OOF, X.N
SCHEMES = ["S0", "S1", "S2", "S3", "S4", "S5"]
COMPS = ["ridge", "svr", "logit"]
OOF_F, EVAL_F, BOOT_F = OOF / "shifttrain_oof.npz", OOF / "tmp_shifttrain_eval.json", OOF / "tmp_shifttrain_boot.npy"
T0 = time.time()
BUDGET = X._arg("--budget", 100.0)


def train_weights(scheme, w):
    absent = w == 0
    return {"S0": np.ones(len(w)), "S1": np.where(absent, 0.5, 1.0), "S2": np.where(absent, 0.25, 1.0),
            "S3": np.where(absent, 0.0, 1.0), "S4": w, "S5": np.where(absent, 0.25, np.sqrt(w))}[scheme]


# ---------------------------------------------------------------- fitting
def fit_one(comp, Xa, Xb, ya, sw):
    keep = sw > 0
    Xa, ya, sw = Xa[keep], ya[keep], sw[keep]
    sw = None if (sw == 1).all() else sw  # S0: exactly the baseline call
    if comp == "ridge":
        return Ridge(alpha=8.0).fit(Xa, ya, sample_weight=sw).predict(Xb)
    if comp == "svr":
        return SVR(C=1.0, epsilon=0.3).fit(Xa, ya, sample_weight=sw).predict(Xb)
    m = LogisticRegression(C=2.0, max_iter=3000).fit(Xa, ya, sample_weight=sw)
    return m.predict_proba(Xb) @ m.classes_


def exact_weighted_ridge(Xa, Xb, ya, sw, alpha=8.0):
    """Check only: closed-form weighted ridge with unpenalised intercept, dual form."""
    keep = sw > 0
    A, yv, s = Xa[keep].toarray(), ya[keep].astype(float), sw[keep]
    mu, ym = (s[:, None] * A).sum(0) / s.sum(), (s * yv).sum() / s.sum()
    At = np.sqrt(s)[:, None] * (A - mu)
    a = np.linalg.solve(At @ At.T + alpha * np.eye(len(yv)), np.sqrt(s) * (yv - ym))
    return ym + (Xb.toarray() - mu) @ (At.T @ a)


def fit():
    folds, y = np.load(OOF / "folds.npy"), np.load(OOF / "y.npy")
    c = X.load()
    w = c["w"]
    names = [f"{s}_{m}" for s in SCHEMES for m in COMPS] + ["S0_knn", "S3_knn_r"]
    tr = emb = None
    for k in np.unique(folds):
        f = OOF / f"tmp_shifttrain_fold{k}.npz"
        out = dict(np.load(f)) if f.exists() else {}
        todo = [n for n in names if n not in out]
        if not todo:
            continue
        if time.time() - T0 > BUDGET:
            break
        if tr is None:
            tr, _, emb = B.load()
            assert (tr["id"].to_numpy().astype(str) == c["ids_train"]).all()
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        ens = B.Ensemble(emb)
        Xs = {"all": (ens._feats(tr.iloc[a], fit=True), ens._feats(tr.iloc[b], fit=False))}
        (Xa_all, Xa_emb), (Xb_all, Xb_emb) = Xs["all"]
        ya = y[a]
        for n in todo:
            if time.time() - T0 > BUDGET:
                break
            t1 = time.time()
            scheme, comp = n.split("_", 1)
            sw = train_weights(scheme, w)[a]
            if comp.startswith("knn"):
                keep = sw > 0
                ens.knn_E, ens.knn_y = emb[B.KNN_MODEL][tr["row"].to_numpy()[a][keep]], ya[keep].astype(float)
                out[n] = ens._knn(tr.iloc[b])
            else:
                Xa, Xb = (Xa_emb, Xb_emb) if comp == "svr" else (Xa_all, Xb_all)
                out[n] = fit_one(comp, Xa, Xb, ya, sw)
                if n == "S4_ridge" and k == 0:
                    ex = exact_weighted_ridge(Xa, Xb, ya, sw)
                    print(f"  weighted-ridge check (fold 0, S4): sklearn vs closed form "
                          f"max|diff|={np.abs(ex - out[n]).max():.4f} spearman={spearmanr(ex, out[n])[0]:.6f}")
            tmp = OOF / f"tmp_shifttrain_fold{k}.tmp.npz"
            np.savez(tmp, **out)
            tmp.replace(f)
            print(f"fold {k} {n} done ({time.time() - t1:.0f}s, total {time.time() - T0:.0f}s)", flush=True)
    parts = {k: (dict(np.load(OOF / f"tmp_shifttrain_fold{k}.npz")) if (OOF / f"tmp_shifttrain_fold{k}.npz").exists() else {})
             for k in np.unique(folds)}
    missing = sum(n not in p for p in parts.values() for n in names)
    if missing:
        print(f"budget reached: {missing} fits missing; rerun --fit to continue")
        return
    full = {}
    for n in names:
        full[n] = np.full(len(y), np.nan)
        for k, p in parts.items():
            full[n][folds == k] = p[n]
        assert np.isfinite(full[n]).all()
    np.savez(OOF_F, **full)
    repro(full)


def repro(full):
    print("reproduction at S0 (all rows, equal weight) vs the cached OOF files:")
    for m in COMPS + ["knn"]:
        ref, z = np.load(OOF / f"{m}_oof.npy"), full[f"S0_{m}"]
        rho = spearmanr(ref, z)[0]
        print(f"  {m:<6} spearman={rho:.6f}  max|diff|={np.abs(ref - z).max():.2e}")
        assert rho > 0.999, f"{m}: S0 does not reproduce the cached OOF"


# ---------------------------------------------------------------- fast test-mix protocol
def fast_scores(ids, pred, y, cuts, dr):
    """(score, Q, R) of metric.score for every subset in `dr` and every cutoff: array
    [len(dr), len(cuts), 3]. One sort per subset; a cutoff selects a prefix of the sorted order."""
    cuts = np.atleast_1d(np.asarray(cuts, dtype=float))
    pos_w = 1 / np.log2(np.arange(1, N + 1) + 1)
    cw = np.cumsum(pos_w)
    out = np.zeros((len(dr), len(cuts), 3))
    for i, s in enumerate(dr):
        p, ys = pred[s], y[s]
        o = np.lexsort((ids[s], -p))
        p, ys = p[o], ys[o]
        n_worth = (ys > 1).sum()
        m = np.searchsorted(-p, -cuts, side="left")  # rows with pred > cutoff
        ok = (m > 0) & (n_worth > 0)
        j = np.maximum(m, 1) - 1
        q = (np.cumsum(pos_w * (ys - 1) / 4) / cw)[j]
        r = np.cumsum(ys > 1)[j] / max(n_worth, 1)
        q, r = np.where(ok, q, 0.0), np.where(ok, r, 0.0)
        out[i, :, 0] = np.where((q > 0) & (r > 0), 2 * q * r / np.where(q + r > 0, q + r, 1), 0.0)
        out[i, :, 1], out[i, :, 2] = q, r
    return out


def fast_crossfit(pred, y, folds, ids, w):
    """= exp_shift.crossfit(pred, y, folds, ids, w, w)."""
    rows, cuts = [], []
    for k in np.unique(folds):
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        grid = np.quantile(pred[a], np.linspace(0.0, 0.7, 71))
        vals = fast_scores(ids[a], pred[a], y[a], grid, X.draws(len(a), np.random.default_rng(SEED), 100, w[a]))
        cut = float(grid[int(np.argmax(vals[:, :, 0].mean(0)))])
        ev = fast_scores(ids[b], pred[b], y[b], cut, X.draws(len(b), np.random.default_rng(SEED + int(k)), 200, w[b]))
        rows.append(ev[:, 0, :].mean(0))
        cuts.append(cut)
    m = np.mean(rows, axis=0)
    return dict(score=float(m[0]), Q=float(m[1]), R=float(m[2]), folds=[float(r[0]) for r in rows], cuts=cuts)


# ---------------------------------------------------------------- evaluation
def load():
    c = X.load()
    full = dict(np.load(OOF_F))
    repro(full)
    c["st"] = full
    return c


def blend_pred(c, scheme, knn="knn"):
    """v2 blend with ridge, svr, logit from `scheme`; knn cached (or restricted); ft cached."""
    parts = {m: c["st"][f"{scheme}_{m}"] for m in COMPS}
    parts["knn"] = c["oof"]["knn"] if knn == "knn" else c["st"]["S3_knn_r"]
    parts["ft"] = c["oof"]["ft"]
    return B.combine(parts, c["meta"]["weights"]["v2"], {"is_paper": c["is_paper_train"]})


def variants(c):
    V = {}
    for s in SCHEMES:
        for m in COMPS:
            V[f"{s} {m}"] = B.combine({m: c["st"][f"{s}_{m}"]}, {m: 1.0}, {"is_paper": c["is_paper_train"]})
    V["cached knn"] = E.blend(c, {"knn": 1.0})
    V["knn_r (non-absent neighbours)"] = B.combine({"k": c["st"]["S3_knn_r"]}, {"k": 1.0}, {"is_paper": c["is_paper_train"]})
    for s in SCHEMES:
        V[f"{s} v2 blend"] = blend_pred(c, s)
    for s in ("S3", "S4"):
        V[f"{s} v2 blend, knn_r"] = blend_pred(c, s, "knn_r")
    return V


def wstats(c, p):
    """Weighted Spearman (weighted Pearson of the ranks among rows with weight > 0) and weighted
    AUC for Label > 1, overall and within cav, lics, kr."""
    y, w, venue = c["y"], c["w"], c["tr"]["venue"].to_numpy()
    k = w > 0
    rp, ry, wk = rankdata(p[k]), rankdata(y[k]), w[k]
    mp, my = np.average(rp, weights=wk), np.average(ry, weights=wk)
    rho = (wk * (rp - mp) * (ry - my)).sum() / np.sqrt((wk * (rp - mp) ** 2).sum() * (wk * (ry - my) ** 2).sum())
    out = {"rho": float(rho), "auc": float(roc_auc_score(y[k] > 1, p[k], sample_weight=wk))}
    for v in ("cav", "lics", "kr"):
        m = k & (venue == v)
        out[f"auc_{v}"] = float(roc_auc_score(y[m] > 1, p[m], sample_weight=w[m]))
    return out


def evaluate():
    c = load()
    y, folds, ids, w = c["y"], c["folds"], c["ids_train"], c["w"]
    res = json.loads(EVAL_F.read_text()) if EVAL_F.exists() else {}
    V = variants(c)
    if "_check" not in res:  # the fast protocol must equal exp_shift.crossfit
        p = V["S0 v2 blend"]
        slow, fast = X.crossfit(p, y, folds, ids, w, w), fast_crossfit(p, y, folds, ids, w)
        assert slow["cuts"] == fast["cuts"] and np.allclose(slow["folds"], fast["folds"], atol=1e-12), (slow, fast)
        ref = E.blend(c, c["meta"]["weights"]["v2"])
        res["_check"] = {"fast_vs_slow_max_diff": float(np.abs(np.array(slow["folds"]) - fast["folds"]).max()),
                         "S0_blend_vs_cached_v2_max_diff": float(np.abs(p - ref).max()),
                         "cached_v2": fast_crossfit(ref, y, folds, ids, w)}
    for n, p in V.items():
        if n in res:
            continue
        if time.time() - T0 > BUDGET:
            print(f"budget reached ({len(res)} rows done); rerun --eval to continue")
            break
        res[n] = {**fast_crossfit(p, y, folds, ids, w), **wstats(c, p)}
    EVAL_F.write_text(json.dumps(res, indent=1))
    print(f"eval: {len(res) - 1}/{len(V)} rows ({time.time() - T0:.0f}s this call)")


def boot():
    """Same resamples as exp_shift.py --boot (within folds, generator (SEED, i)); every scheme's
    v2 blend is test-mix tuned and evaluated on each resample. Columns = SCHEMES."""
    c = load()
    y, folds, ids, w = c["y"], c["folds"], c["ids_train"], c["w"]
    preds = [blend_pred(c, s) for s in SCHEMES]
    n_boot = X._arg("--n-boot", 100)
    rows = np.load(BOOT_F).tolist() if BOOT_F.exists() else []
    while len(rows) < n_boot and time.time() - T0 < BUDGET:
        rng = np.random.default_rng([SEED, len(rows)])
        idx = np.concatenate([rng.choice(np.where(folds == k)[0], int((folds == k).sum()), replace=True)
                              for k in np.unique(folds)])
        idx.sort()
        rows.append([fast_crossfit(p[idx], y[idx], folds[idx], ids[idx], w[idx])["score"] for p in preds])
        np.save(BOOT_F, np.array(rows))
    print(f"bootstrap: {len(rows)}/{n_boot} resamples done ({time.time() - T0:.0f}s this call)")


def report():
    res = json.loads(EVAL_F.read_text())
    ck = res.pop("_check")
    print(f"checks: fast vs exp_shift.crossfit max|diff|={ck['fast_vs_slow_max_diff']:.1e}; S0 blend vs cached v2 "
          f"prediction max|diff|={ck['S0_blend_vs_cached_v2_max_diff']:.1e}; cached v2 test-mix score={ck['cached_v2']['score']:.4f}")
    print(f"{'row':<32} {'score':>6} {'Q':>6} {'R':>6} {'w-rho':>6} {'w-auc':>6} {'cav':>6} {'lics':>6} {'kr':>6}  per-fold scores")
    for n, r in res.items():
        print(f"{n:<32} {r['score']:6.4f} {r['Q']:6.4f} {r['R']:6.4f} {r['rho']:6.4f} {r['auc']:6.4f} "
              f"{r['auc_cav']:6.4f} {r['auc_lics']:6.4f} {r['auc_kr']:6.4f}  " + " ".join(f"{x:.4f}" for x in r["folds"]))
    if BOOT_F.exists() and len(np.load(BOOT_F)) > 1:
        r = np.load(BOOT_F)
        ref = OOF / "tmp_shift_boot.npy"  # exp_shift.py --boot column 1 = cached v2, test-mix tuned
        if ref.exists():
            m = min(len(r), len(np.load(ref)))
            print(f"paired bootstrap of the v2 blends (n={len(r)}); S0 column vs exp_shift.py bootstrap: "
                  f"max|diff|={np.abs(r[:m, 0] - np.load(ref)[:m, 1]).max():.1e}")
        for j, s in enumerate(SCHEMES):
            d = r[:, j] - r[:, 0]
            print(f"  {s}: mean={r[:, j].mean():.4f} sd={r[:, j].std(ddof=1):.4f}" + (
                f"   diff vs S0: mean={d.mean():+.4f} sd={d.std(ddof=1):.4f} wins {(d > 0).mean():.0%} "
                f"(ties {(d == 0).mean():.0%})" if j else ""))


if __name__ == "__main__":
    for flag, fn in (("--fit", fit), ("--eval", evaluate), ("--boot", boot), ("--report", report)):
        if flag in sys.argv:
            fn()
