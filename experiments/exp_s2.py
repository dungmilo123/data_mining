"""Does public Semantic Scholar metadata (experiments/fetch_s2.py -> artifacts/s2/) add signal beyond
the v3c title models? Offline research: writes no submission.

Candidate signals (train: out-of-fold on the seed-0 folds, artifacts/oof/folds.npy; test: all train
labels). A train row in fold k only ever sees labels of rows in the other folds. NaN = not covered.
    a  log_cites, log_infl, refs, cites_per_year      S2 counts (no labels involved)
    b  graph_mean, graph_n                            mean label / count of labelled corpus neighbours
                                                      (A references B or B references A, both in our
                                                      3,090 papers; references + citations lists)
    c  bibcoup_k10/k20, cocit_k10/k20                 TF-IDF over reference (resp. citing) paperIds,
                                                      cosine kNN among labelled rows, sim-weighted mean
    d  auth_max, auth_mean, auth_n                    S2 author ids: smoothed mean label (m=2 toward the
                                                      fold-train mean) of other labelled papers per author
    e  specter_ridge                                  specter_v2 -> RidgeCV (alphas ALPHAS, GCV) OOF
    f  fields_ridge                                   s2FieldsOfStudy one-hot -> RidgeCV OOF

Evaluation (per signal): coverage; Spearman with the label (covered rows); partial Spearman with the
label given the v3c OOF blend (rank-residual: Pearson of the residuals of rank(signal) and rank(label)
after a linear fit on rank(blend); own numpy/scipy code) on all covered rows and on covered papers;
cross-fit score when the signal is added to the v3c blend at weights WEIGHTS (signal mapped to the label
scale per fold by a linear fit on the other folds' covered rows; uncovered rows get the paper-level v3c
blend itself, i.e. no change). Then Ridge / GBM stackers on [v3c blend, all signals + missing flags],
fitted per fold on the other folds. --boot NAME... runs the paired bootstrap of eval_variants.py
(within-fold resamples, rng [SEED, i], cutoff re-tuned) for the named configurations against v3c;
scores per resample are cached in artifacts/s2/boot_<hash>.npy.

Caveat: features and calibration maps of the other folds' rows are themselves OOF w.r.t. their own fold
and so use fold k's labels (second-order leak, as crossfit.calibrate_oof and every stacker).

Usage:  uv run --frozen python experiments/exp_s2.py [--boot graph_mean@1 stack_ridge] [--nboot 100]
"""
import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reading_priority import baseline as B  # noqa: E402
from reading_priority import crossfit as E  # noqa: E402
from reading_priority.data import ARTIFACTS  # noqa: E402

S2 = Path(ARTIFACTS) / "s2"
V3C = ROOT / "_submited_container" / "rank-ft-3avg_ensemble" / "config.json"  # read only
SEED = E.SEED
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
WEIGHTS = [0.25, 0.5, 1.0, 2.0]  # v3c total weight is 4.5
YEAR_NOW = 2026
M_SMOOTH = 2.0


# ---------------------------------------------------------------- data
def load_v3c():
    cfg = json.loads(V3C.read_text(encoding="utf-8"))
    rank = list(cfg["rank_components"])
    c = E.load_cache(components=[n for n in cfg["weights"] if n not in rank])
    for n in rank:
        raw_oof, raw_te = np.load(E.OOF / f"{n}_oof.npy"), np.load(E.OOF / f"{n}_test.npy")
        c["oof"][n] = E.calibrate_oof(raw_oof, c["y"], c["folds"])
        c["test"][n] = E.calibrate_test(raw_oof, raw_te, c["y"], c["folds"])[0]
    return c, cfg["weights"]


def paper_level(parts, w):
    """Weighted mean without the non-paper push-down (label scale)."""
    return sum(wt * parts[k] for k, wt in w.items()) / sum(w.values())


def load_s2(c):
    meta = json.loads((S2 / "s2_meta.json").read_text(encoding="utf-8"))
    emb_ids = np.load(S2 / "s2_ids.npy")
    ids = np.concatenate([c["ids_train"], c["ids_test"]])
    assert (emb_ids == ids).all()
    emb = np.load(S2 / "s2_specter.npy")
    recs = [meta.get(i) for i in ids]
    years = pd.concat([pd.read_csv(ROOT / "datasets" / f, usecols=["id", "year"]) for f in ("train.csv", "test.csv")])
    assert (years["id"].astype(str).to_numpy() == ids).all()
    return recs, emb, years["year"].to_numpy(dtype=float)


# ---------------------------------------------------------------- features
def neighbour_mean(nbrs, y, folds, n_tr, n_all):
    """nbrs[i] = list of (j, weight) with j any row. Mean label over labelled j (train rows in another
    fold than i; for test rows: all train rows). Returns (weighted mean or NaN, count)."""
    mean, cnt = np.full(n_all, np.nan), np.zeros(n_all)
    for i in range(n_all):
        fi = folds[i] if i < n_tr else -1
        js = [(j, w) for j, w in nbrs[i] if j < n_tr and folds[j] != fi and j != i]
        if js:
            ws = np.array([w for _, w in js])
            mean[i] = np.dot(ws, y[[j for j, _ in js]]) / ws.sum()
            cnt[i] = len(js)
    return mean, cnt


def graph_feature(recs, y, folds, n_tr):
    pid2rows = defaultdict(list)
    for i, r in enumerate(recs):
        if r and r["paperId"]:
            pid2rows[r["paperId"]].append(i)
    nb = [set() for _ in recs]
    for i, r in enumerate(recs):
        if not r:
            continue
        for p in (r["references"] or []) + (r["citations"] or []):
            for j in pid2rows.get(p, []):
                if recs[j]["paperId"] != r["paperId"]:
                    nb[i].add(j)
                    nb[j].add(i)
    nbrs = [[(j, 1.0) for j in s] for s in nb]
    m, n = neighbour_mean(nbrs, y, folds, n_tr, len(recs))
    m[[not r for r in recs]] = np.nan
    n_edges = sum(len(s) for s in nb) // 2
    return m, np.where(n > 0, n, np.nan), n_edges, np.array([len(s) > 0 for s in nb])


def knn_feature(docs, y, folds, n_tr, k):
    """docs[i] = list of tokens (paperIds) or None. TF-IDF cosine kNN among labelled train rows."""
    has = np.array([bool(d) for d in docs])
    out = np.full(len(docs), np.nan)
    if has.sum() < 10:
        return out
    vec = TfidfVectorizer(analyzer=lambda d: d, min_df=1, sublinear_tf=True)
    X = vec.fit_transform([d if d else [] for d in docs])  # rows L2-normalised
    rows = np.where(has)[0]
    S = (X[rows] @ X[np.where(has[:n_tr])[0]].T).toarray()  # covered rows x covered train rows
    tr_idx = np.where(has[:n_tr])[0]
    for a, i in enumerate(rows):
        fi = folds[i] if i < n_tr else -1
        ok = (folds[tr_idx] != fi) & (tr_idx != i)
        s = np.where(ok, S[a], 0.0)
        top = np.argsort(-s)[:k]
        top = top[s[top] > 0]
        if len(top):
            out[i] = np.dot(s[top], y[tr_idx[top]]) / s[top].sum()
    return out


def author_feature(recs, y, folds, n_tr):
    a2rows = defaultdict(list)
    for i, r in enumerate(recs[:n_tr]):
        if r:
            for a in set(r["authors"]):
                a2rows[a].append(i)
    n_all = len(recs)
    fmax, fmean, fn = (np.full(n_all, np.nan) for _ in range(3))
    for i, r in enumerate(recs):
        if not r or not r["authors"]:
            continue
        fi = folds[i] if i < n_tr else -1
        prior = y[folds != fi].mean() if i < n_tr else y.mean()
        vals, co = [], set()
        for a in set(r["authors"]):
            js = [j for j in a2rows.get(a, []) if folds[j] != fi and j != i]
            if js:
                vals.append((y[js].sum() + M_SMOOTH * prior) / (len(js) + M_SMOOTH))
                co.update(js)
        if vals:
            fmax[i], fmean[i], fn[i] = max(vals), float(np.mean(vals)), len(co)
    return fmax, fmean, fn


def ridge_oof(X, has, y, folds, n_tr):
    """RidgeCV (GCV over ALPHAS) per outer fold on covered train rows of the other folds; test: all."""
    out, alphas = np.full(len(X), np.nan), []
    tr_has = has[:n_tr]
    for k in np.unique(folds):
        a = np.where(tr_has & (folds != k))[0]
        b = np.where(tr_has & (folds == k))[0]
        m = RidgeCV(alphas=ALPHAS).fit(X[a], y[a])
        out[b] = m.predict(X[b])
        alphas.append(m.alpha_)
    a = np.where(tr_has)[0]
    te = np.where(has[n_tr:])[0] + n_tr
    m = RidgeCV(alphas=ALPHAS).fit(X[a], y[a])
    out[te] = m.predict(X[te])
    alphas.append(m.alpha_)
    return out, alphas


def build_features(c, recs, emb, years):
    y, folds = c["y"].astype(float), c["folds"]
    n_tr = len(y)
    F, notes = {}, {}
    num = lambda key: np.array([r[key] if r and r[key] is not None else np.nan for r in recs], dtype=float)  # noqa: E731
    cc, icc, rc = num("citationCount"), num("influentialCitationCount"), num("referenceCount")
    F["log_cites"], F["log_infl"], F["refs"] = np.log1p(cc), np.log1p(icc), rc
    F["cites_per_year"] = cc / np.maximum(1.0, YEAR_NOW - years + 1)
    gm, gn, n_edges, has_nb = graph_feature(recs, y, folds, n_tr)
    F["graph_mean"], F["graph_n"] = gm, gn
    notes["graph"] = (f"{n_edges} within-corpus edges; rows with >=1 corpus neighbour: train "
                      f"{has_nb[:n_tr].mean():.1%}, test {has_nb[n_tr:].mean():.1%}; with >=1 labelled "
                      f"(OOF) neighbour: train {np.isfinite(gm[:n_tr]).mean():.1%}, test {np.isfinite(gm[n_tr:]).mean():.1%}")
    refs = [r["references"] if r else None for r in recs]
    cits = [r["citations"] if r and r["citations"] is not None else None for r in recs]
    for k in (10, 20):
        F[f"bibcoup_k{k}"] = knn_feature(refs, y, folds, n_tr, k)
        if any(cits):
            F[f"cocit_k{k}"] = knn_feature(cits, y, folds, n_tr, k)
    F["auth_max"], F["auth_mean"], F["auth_n"] = author_feature(recs, y, folds, n_tr)
    has_e = np.isfinite(emb[:, 0])
    F["specter_ridge"], al = ridge_oof(np.nan_to_num(emb), has_e, y, folds, n_tr)
    notes["specter_ridge"] = f"RidgeCV alphas per fold + full: {al}"
    fields = sorted({f for r in recs if r for f in r["fields"]})
    Xf = np.array([[f in (r["fields"] if r else []) for f in fields] for r in recs], dtype=float)
    F["fields_ridge"], al = ridge_oof(Xf, Xf.sum(1) > 0, y, folds, n_tr)
    notes["fields_ridge"] = f"{len(fields)} fields; RidgeCV alphas per fold + full: {al}"
    return F, notes


# ---------------------------------------------------------------- evaluation
def partial_spearman(s, y, z):
    rs, ry, rz = rankdata(s), rankdata(y), rankdata(z)
    res = lambda v: v - np.polyval(np.polyfit(rz, v, 1), rz)  # noqa: E731
    return pearsonr(res(rs), res(ry))[0]


def calibrate(sig, y, folds, fill):
    """Per-fold linear map signal -> label fitted on the other folds' covered rows; NaN -> fill."""
    out = fill.copy()
    has = np.isfinite(sig)
    for k in np.unique(folds):
        a, b = has & (folds != k), has & (folds == k)
        if a.sum() > 2 and np.ptp(sig[a]) > 0:
            slope, icpt = np.polyfit(sig[a], y[a], 1)
            out[b] = slope * sig[b] + icpt
    return out


def with_signal(c, w, cal, wt):
    parts = dict(c["oof"], sig=cal)
    return B.combine(parts, dict(w, sig=wt), {"is_paper": c["is_paper_train"]})


def report(label, p, c, base=None):
    y = c["y"]
    s, q, r, pf = E.crossfit_score(p, y, c["folds"], c["ids_train"])
    d = "" if base is None else f"{s - base:+.4f}"
    print(f"  {label:<26} sp={spearmanr(p, y)[0]:.4f} auc={roc_auc_score(y > 1, p):.4f} score={s:.4f} "
          f"Q={q:.4f} R={r:.4f} {d:>7}  folds " + " ".join(f"{v:.4f}" for v in pf), flush=True)
    return s


def stack(c, p_paper, F, kind):
    """Ridge or small GBM on [paper-level blend, signals (NaN -> fold-train mean) + missing flags]."""
    y, folds = c["y"].astype(float), c["folds"]
    names = sorted(F)
    X = np.column_stack([p_paper] + [F[n][:len(y)] for n in names])
    miss = ~np.isfinite(X)
    keep_flags = miss.any(0)
    out = np.empty(len(y))
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        Xk = X.copy()
        mu = np.nanmean(Xk[a], axis=0)
        Xk = np.where(miss, mu, Xk)
        Xk = np.column_stack([Xk, miss[:, keep_flags].astype(float)])
        if kind == "ridge":
            sd = Xk[a].std(0) + 1e-9
            Z = (Xk - Xk[a].mean(0)) / sd
            m = Ridge(alpha=10.0).fit(Z[a], y[a])
            out[b] = m.predict(Z[b])
        else:
            m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=SEED)
            out[b] = m.fit(Xk[a], y[a]).predict(Xk[b])
    return np.where(c["is_paper_train"].astype(bool), out, out - 10)


def boot_scores(pred, c, n_boot):
    """Same resampling as experiments/eval_variants.py boot_scores; cached in artifacts/s2/."""
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    h = hashlib.sha1(np.ascontiguousarray(pred, dtype=np.float64).tobytes()).hexdigest()[:10]
    f = S2 / f"boot_{h}.npy"
    rows = np.load(f).tolist() if f.exists() else []
    for i in range(len(rows), n_boot):
        rng = np.random.default_rng([SEED, i])
        idx = np.concatenate([rng.choice(np.where(folds == k)[0], int((folds == k).sum()), replace=True)
                              for k in np.unique(folds)])
        idx.sort()
        rows.append(E.crossfit_score(pred[idx], y[idx], folds[idx], ids[idx])[0])
        np.save(f, np.array(rows))
    return np.array(rows[:n_boot])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boot", nargs="*", default=[], help="configs: SIGNAL@W, stack_ridge or stack_gbm")
    ap.add_argument("--nboot", type=int, default=100)
    args = ap.parse_args()
    t0 = time.time()
    c, w = load_v3c()
    y, folds, n_tr = c["y"].astype(float), c["folds"], len(c["y"])
    paper = c["is_paper_train"].astype(bool)
    v3c = E.blend(c, w)
    p_paper = paper_level(c["oof"], w)
    recs, emb, years = load_s2(c)

    f_cache = S2 / "features.npz"
    F, notes = build_features(c, recs, emb, years)
    np.savez(f_cache, ids=np.concatenate([c["ids_train"], c["ids_test"]]), n_train=n_tr, **F)
    for k, v in notes.items():
        print(f"{k}: {v}")
    print(f"features ({len(F)}) saved to {f_cache} ({time.time() - t0:.0f}s)\n")

    print("v3c reference:")
    base = report("v3c", v3c, c)
    noise = 1.96 / np.sqrt(n_tr)
    print(f"\nsignals (partial = partial Spearman given the v3c OOF blend, rank-residual; 95% noise band "
          f"about +-{noise:.3f} at full coverage)")
    print(f"{'signal':<15} {'cov_tr':>6} {'cov_te':>6} {'spear':>7} {'partial':>7} {'part_pap':>8} "
          + " ".join(f"{'w=' + format(x, 'g'):>8}" for x in WEIGHTS))
    preds = {"v3c": v3c}
    for n, s in F.items():
        st = s[:n_tr]
        h = np.isfinite(st)
        hp = h & paper
        sp = spearmanr(st[h], y[h])[0]
        ps = partial_spearman(st[h], y[h], v3c[h])
        pp = partial_spearman(st[hp], y[hp], v3c[hp])
        cal = calibrate(st, y, folds, p_paper)
        scores = []
        for wt in WEIGHTS:
            p = with_signal(c, w, cal, wt)
            preds[f"{n}@{wt:g}"] = p
            scores.append(E.crossfit_score(p, c["y"], folds, c["ids_train"])[0])
        print(f"{n:<15} {h.mean():6.1%} {np.isfinite(s[n_tr:]).mean():6.1%} {sp:7.4f} {ps:7.4f} {pp:8.4f} "
              + " ".join(f"{x:.4f}" for x in scores) + f"   (n={h.sum()}, papers {hp.sum()})", flush=True)

    print("\nstackers on [v3c paper-level blend, all signals, missing flags], per fold on the other folds:")
    for kind in ("ridge", "gbm"):
        preds[f"stack_{kind}"] = stack(c, p_paper, F, kind)
        report(f"stack_{kind}", preds[f"stack_{kind}"], c, base)
    sub = {k: F[k] for k in ("graph_mean", "graph_n", "auth_max", "auth_n", "bibcoup_k20") if k in F}
    preds["stack_ridge_small"] = stack(c, p_paper, sub, "ridge")
    report("stack_ridge_small", preds["stack_ridge_small"], c, base)

    if args.boot:
        print(f"\npaired bootstrap within folds, {args.nboot} resamples (cutoff re-tuned on each):", flush=True)
        ref = boot_scores(v3c, c, args.nboot)
        print(f"  {'v3c':<26} mean={ref.mean():.4f} sd={ref.std(ddof=1):.4f}")
        for name in args.boot:
            if name not in preds:
                print(f"  {name}: unknown config")
                continue
            d = boot_scores(preds[name], c, args.nboot) - ref
            print(f"  {name:<26} diff vs v3c: mean={d.mean():+.4f} +- {d.std(ddof=1):.4f}  "
                  f"wins {(d > 0).mean():.1%} (ties {(d == 0).mean():.1%})", flush=True)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
