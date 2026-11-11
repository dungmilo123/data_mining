"""Audit of the enriched metadata columns: inventory, univariate signal, and incremental signal
beyond the title embedding.

Usage
    uv run --frozen python experiments/audit_columns.py

Steps
  1. Inventory of every column: kind, fill rate (train/test), number of distinct values.
  2. Univariate signal of every column the baseline does not use, against Label (Spearman) and
     Label > 1 (AUC). Model-based signals are 5-fold out-of-fold.
  3. Incremental check: Ridge on [bge-large title embedding] vs [embedding + column features],
     same folds (KFold, shuffle, random_state=0), alpha tuned the same way for both. Also
     reported against a baseline-like reference [embedding + title TF-IDF + the metadata
     one-hot the baseline uses].
"""
import ast
import json
import sys
import warnings
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reading_priority.data import ARTIFACTS  # noqa: E402  (DM_ARTIFACTS overrides the artifacts root)

DATA = ROOT / "datasets"
EMB = ARTIFACTS / "emb_bge-large-en-v1.5_title.npy"
SEED = 0
# Columns src/reading_priority/baseline.py already uses (see cat_frame and Ensemble._feats).
USED = ["title", "venue", "year", "is_paper", "record_type", "paper_type", "publication_status"]
META = ["venue", "year", "is_paper", "record_type", "paper_type", "publication_status"]
ALPHAS = [0.1, 0.3, 1.0, 3.0, 10.0]
BLOCK_W = [0.3, 1.0, 3.0]
EXTRA_SEEDS = [1, 2]
N_TOP = 6
# Free-text / author columns already known not to help on top of the title (see CLAUDE.md).
SKIP = ["abstract", "tldr", "summary", "keywords", "authors", "authors_verified", "key_contributions"]
FORCE = ["topics", "subtopics", "methods", "research_tasks", "application_domains",
         "needs_review", "enrichment_status", "review_reason", "summary_basis", "abstract_status"]


def parse_list(v):
    if not isinstance(v, str) or not v.strip():
        return []
    s = v.strip()
    for f in (json.loads, ast.literal_eval):
        try:
            out = f(s)
            if isinstance(out, (list, tuple)):
                return [str(x).strip().lower() for x in out if str(x).strip()]
        except Exception:
            pass
    return [x.strip().lower() for x in s.strip("[]").split(",") if x.strip()]


def kind_of(s):
    if s.dtype == bool or pd.api.types.is_numeric_dtype(s):
        return "numeric"
    v = s.dropna().astype(str)
    if len(v) == 0:
        return "empty"
    if v.str.startswith("[").mean() > 0.9:
        return "list"
    if s.nunique() <= 30:
        return "categorical"
    if v.str.match(r"^(https?://|10\.\d+/)").mean() > 0.9:
        return "url/id"
    return "free text" if v.str.len().mean() > 80 else "short text"


def folds(n, seed=SEED):
    return list(KFold(5, shuffle=True, random_state=seed).split(np.arange(n)))


def signal(x, y):
    """Spearman with Label and AUC for Label > 1."""
    if np.nanstd(x) == 0:
        return 0.0, 0.5
    return float(spearmanr(x, y).statistic), float(roc_auc_score(y > 1, x))


def oof_ridge(X, y, alpha, seed=SEED):
    oof = np.zeros(len(y))
    for a, b in folds(len(y), seed):
        oof[b] = Ridge(alpha=alpha).fit(X[a], y[a]).predict(X[b])
    return oof


def best_oof_ridge(X, y, alphas=(1.0, 10.0, 100.0)):
    """Out-of-fold Ridge on one column's features; alpha picked by OOF Spearman (mildly optimistic)."""
    res = [signal(oof_ridge(X, y, a), y) for a in alphas]
    return max(res, key=lambda r: r[0])


def oof_target_encode(levels, y, smooth=10.0):
    oof = np.zeros(len(y))
    for a, b in folds(len(y)):
        g = pd.DataFrame({"l": levels[a], "y": y[a]}).groupby("l")["y"].agg(["sum", "count"])
        m = y[a].mean()
        enc = (g["sum"] + smooth * m) / (g["count"] + smooth)
        oof[b] = pd.Series(levels[b]).map(enc).fillna(m).to_numpy()
    return oof


def zscore(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-9)


def onehot(levels):
    return pd.get_dummies(pd.Series(levels)).to_numpy(dtype=np.float32)


def domain(v):
    if not isinstance(v, str):
        return "NA"
    if v.startswith("10."):
        return v.split("/")[0]
    return urlparse(v).netloc.lower() or "NA"


def main():
    tr = pd.read_csv(DATA / "train_enriched_reviewed_v3.csv")
    te = pd.read_csv(DATA / "test_enriched_reviewed_v3.csv")
    y = tr["Label"].to_numpy(dtype=float)
    n = len(tr)

    # ---- 1. inventory -------------------------------------------------------------------
    print("=== 1. INVENTORY (all columns) ===")
    print(f"{'column':28s} {'kind':11s} {'fill_tr':>7s} {'fill_te':>7s} {'nuniq_tr':>8s} {'nuniq_te':>8s} used")
    kinds = {}
    for c in tr.columns:
        kinds[c] = kind_of(tr[c])
        ft = f"{te[c].notna().mean():7.3f}" if c in te else "      -"
        nt = f"{te[c].nunique():8d}" if c in te else "       -"
        print(f"{c:28s} {kinds[c]:11s} {tr[c].notna().mean():7.3f} {ft} {tr[c].nunique():8d} {nt} "
              f"{'yes' if c in USED else ''}")

    # ---- 2. univariate signal -----------------------------------------------------------
    rows, blocks, shift = [], {}, []
    cat_tables = {}

    def add(name, col, sp, auc, how):
        rows.append({"feature": name, "col": col, "spearman": sp, "auc": auc, "how": how,
                     "fill_tr": tr[col].notna().mean(), "fill_te": te[col].notna().mean()})

    for c in tr.columns:
        if c in USED or c == "Label":
            continue
        k, s = kinds[c], tr[c]
        parts = []
        f_tr, f_te = s.notna().mean(), te[c].notna().mean()
        if abs(f_tr - f_te) > 0.04:
            shift.append(f"{c}: fill rate train {f_tr:.3f} vs test {f_te:.3f}")
        if 0.02 < f_tr < 0.98:
            flag = s.notna().to_numpy(dtype=float)
            add(f"has:{c}", c, *signal(flag, y), "presence flag")
            parts.append(zscore(flag)[:, None])

        if k == "numeric":
            x = s.astype(float)
            x = x.fillna(x.median()).to_numpy()
            add(c, c, *signal(x, y), "raw value")
            parts.append(zscore(x)[:, None])
            if s.nunique() <= 30:
                parts.append(onehot(s.astype(str).to_numpy()))
        elif k == "categorical":
            lv = s.fillna("NA").astype(str).to_numpy()
            add(c, c, *signal(oof_target_encode(lv, y), y), "OOF target enc.")
            cat_tables[c] = pd.DataFrame({"l": lv, "y": y}).groupby("l")["y"].agg(["count", "mean"])
            parts.append(onehot(lv))
            miss = set(te[c].fillna("NA").astype(str)) - set(lv)
            if miss:
                shift.append(f"{c}: test levels not in train: {sorted(miss)[:5]}")
        elif k == "list":
            items = s.map(parse_list)
            cnt = items.map(len).to_numpy(dtype=float)
            add(f"n:{c}", c, *signal(cnt, y), "item count")
            cv = CountVectorizer(analyzer=lambda d: d, binary=True, min_df=3)
            try:
                M = cv.fit_transform(items).astype(np.float32)
                add(c, c, *best_oof_ridge(M, y), f"multi-hot({M.shape[1]})+Ridge OOF")
                parts += [M.toarray(), zscore(np.log1p(cnt))[:, None]]
                vocab = set(cv.vocabulary_)
                te_items = [i for l in te[c].map(parse_list) for i in l]
                if te_items:
                    unseen = np.mean([i not in vocab for i in te_items])
                    if unseen > 0.25:
                        shift.append(f"{c}: {unseen:.0%} of test items not in train vocabulary (min_df=3)")
            except ValueError:
                pass
        elif k == "url/id":
            lv = s.map(domain)
            top = lv.value_counts()
            lv = lv.where(lv.map(top) >= 10, "other").to_numpy()
            add(f"domain:{c}", c, *signal(oof_target_encode(lv, y), y), "OOF target enc. of domain/prefix")
            cat_tables[f"domain:{c}"] = pd.DataFrame({"l": lv, "y": y}).groupby("l")["y"].agg(["count", "mean"])
            parts.append(onehot(lv))
        elif k in ("free text", "short text"):
            txt = s.fillna("").astype(str)
            ln = txt.str.len().to_numpy(dtype=float)
            add(f"len:{c}", c, *signal(ln, y), "char length")
            tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 stop_words="english", max_features=2000)
            M = tf.fit_transform(txt).astype(np.float32)
            add(c, c, *best_oof_ridge(M, y), f"TF-IDF({M.shape[1]})+Ridge OOF")
            parts += [M.toarray(), zscore(np.log1p(ln))[:, None]]
        if parts:
            blocks[c] = np.hstack(parts).astype(np.float32)

    uni = pd.DataFrame(rows)
    uni["strength"] = (uni["auc"] - 0.5).abs()
    uni = uni.sort_values("strength", ascending=False).reset_index(drop=True)
    print("\n=== 2. UNIVARIATE SIGNAL of unused columns (sorted by |AUC-0.5|) ===")
    print(f"{'feature':32s} {'fill_tr':>7s} {'fill_te':>7s} {'spearman':>8s} {'auc':>6s}  how")
    for r in uni.itertuples():
        print(f"{r.feature:32s} {r.fill_tr:7.3f} {r.fill_te:7.3f} {r.spearman:8.3f} {r.auc:6.3f}  {r.how}")
    print(f"\nentries with |AUC-0.5| < 0.03: {(uni.strength < 0.03).sum()} of {len(uni)}")

    print("\n--- per-level mean Label (categoricals, levels with count >= 10) ---")
    for c, t in cat_tables.items():
        t = t[t["count"] >= 10].sort_values("mean")
        print(f"{c}: " + "; ".join(f"{str(i)[:45]} n={int(r['count'])} m={r['mean']:.2f}" for i, r in t.iterrows()))

    # ---- 3. incremental over the title ---------------------------------------------------
    # Ridge is solved in its dual form on precomputed linear kernels (same model, much faster
    # for wide blocks). The intercept is a constant feature (kernel + 100).
    E = np.load(EMB)[:n].astype(np.float64)
    assert E.shape[0] == n
    K_E = E @ E.T + 100.0
    meta = onehot_frame(tr[META]).astype(np.float64)
    tfw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    T = tfw.fit_transform(tr["title"].fillna(""))
    K_B = K_E + meta @ meta.T + (T @ T.T).toarray()   # baseline-like: emb + title TF-IDF + used meta

    def oof_kernel(K, alpha, seed):
        oof = np.zeros(n)
        for a, b in folds(n, seed):
            Ka = K[np.ix_(a, a)]
            Ka[np.diag_indices_from(Ka)] += alpha
            oof[b] = K[np.ix_(b, a)] @ cho_solve(cho_factor(Ka, overwrite_a=True), y[a])
        return oof

    def tune(K0, B):
        """Best (spearman, auc, alpha, w) on seed-0 folds, then the same config on extra seeds."""
        KB = None if B is None else B.astype(np.float64) @ B.astype(np.float64).T
        best = None
        for w in (BLOCK_W if B is not None else [1.0]):
            K = K0 if B is None else K0 + w * w * KB
            for al in ALPHAS:
                sp, auc = signal(oof_kernel(K, al, SEED), y)
                if best is None or sp > best[0]:
                    best = (sp, auc, al, w)
        _, _, al, w = best
        K = K0 if B is None else K0 + w * w * KB
        more = [signal(oof_kernel(K, al, sd), y) for sd in EXTRA_SEEDS]
        return best, np.array([best[:2]] + more)

    ns = len(EXTRA_SEEDS) + 1
    ref_t, ref_t_all = tune(K_E, None)
    ref_m, ref_m_all = tune(K_B, None)
    print("\n=== 3. INCREMENTAL CHECK (Ridge, 5-fold OOF, KFold shuffle seed 0; "
          f"'ms' = mean over {ns} fold seeds with the seed-0 config) ===")
    print(f"title-only (bge-large emb)            : spearman {ref_t[0]:.4f} auc {ref_t[1]:.4f} "
          f"(alpha {ref_t[2]}) | ms mean {ref_t_all[:, 0].mean():.4f} / {ref_t_all[:, 1].mean():.4f}")
    print(f"baseline-like (emb+title tfidf+meta)  : spearman {ref_m[0]:.4f} auc {ref_m[1]:.4f} "
          f"(alpha {ref_m[2]}) | ms mean {ref_m_all[:, 0].mean():.4f} / {ref_m_all[:, 1].mean():.4f}")

    col_rank = uni.groupby("col")["strength"].max().sort_values(ascending=False)
    cands = [c for c in col_rank.index if c in blocks and c not in SKIP][:N_TOP]
    cands += [c for c in FORCE if c in blocks and c not in cands]
    print(f"\n{'column':24s} {'dims':>5s} | {'dSp(title)':>10s} {'dAUC':>7s} {'ms dSp':>7s} {'ms dAUC':>7s} | "
          f"{'dSp(basel.)':>11s} {'dAUC':>7s} {'ms dSp':>7s} {'ms dAUC':>7s} {'ms sd':>6s}  (alpha,w)")
    for c in cands + ["ALL_STRUCTURED"]:
        if c == "ALL_STRUCTURED":
            B = np.hstack([blocks[k] for k in blocks if kinds[k] in ("numeric", "categorical", "list", "url/id")
                           and k not in SKIP + ["editors_verified", "source_urls", "limitations_reported",
                                                "author_keywords", "metadata_conflicts", "id"]])
        else:
            B = blocks[c]
        b1, a1 = tune(K_E, B)
        b2, a2 = tune(K_B, B)
        d1, d2 = a1 - ref_t_all, a2 - ref_m_all
        print(f"{c:24s} {B.shape[1]:5d} | {b1[0] - ref_t[0]:+10.4f} {b1[1] - ref_t[1]:+7.4f} "
              f"{d1[:, 0].mean():+7.4f} {d1[:, 1].mean():+7.4f} | {b2[0] - ref_m[0]:+11.4f} "
              f"{b2[1] - ref_m[1]:+7.4f} {d2[:, 0].mean():+7.4f} {d2[:, 1].mean():+7.4f} {d2[:, 0].std():6.4f}"
              f"  {b1[2:]} {b2[2:]}", flush=True)

    print("\n=== TRAIN/TEST SHIFT NOTES ===")
    for s_ in shift:
        print(" -", s_)


def onehot_frame(df):
    return np.hstack([onehot(df[c].fillna("NA").astype(str).to_numpy()) for c in df.columns])


if __name__ == "__main__":
    main()
