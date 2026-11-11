"""Baseline: ensemble of regressors on title embeddings + title TF-IDF, with a tuned exclusion cutoff.

Pipeline
  1. Features (titles only; abstracts were tested and add noise):
       - cached sentence embeddings of the title from several pretrained models (embed.py)
       - word (1-2) + char_wb (3-5) TF-IDF of the title
       - one-hot metadata: venue, year, is_paper, record_type, paper_type, publication_status
  2. Models, each predicting on the 1-5 label scale:
       Ridge (embeddings + TF-IDF + metadata), RBF SVR (embeddings + metadata),
       similarity-weighted kNN (bge-large), multinomial logistic regression -> expected rating.
  3. Ensemble = weighted mean of the four predictions; non-papers are pushed to the bottom.
  4. Papers with ensemble score <= cutoff get priority 0; the cutoff maximises the competition
     metric on out-of-fold predictions (nested inside each outer fold during validation).

Library module. The v1 submission is built by _submited_container/title-emb_ensemble/run.py
(prefix every command with `uv run --frozen`):
    python scripts/embed.py                                        # once: title embeddings (needs internet)
    python _submited_container/title-emb_ensemble/run.py           # submission from the artifacts/oof cache
    python _submited_container/title-emb_ensemble/run.py fit       # fit on full train (no cache), ~10 min
    python _submited_container/title-emb_ensemble/run.py nested-cv # nested CV report (cross_validate), ~100 min
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVR

from .data import load_frames
from .embed import EMB_MODELS, embed
from .metric import score

SEED = 42
SPLIT_SIZE = 298  # size of each hidden leaderboard split
KNN_MODEL = "BAAI/bge-large-en-v1.5"
WEIGHTS = {"ridge": 1.0, "svr": 0.5, "knn": 0.5, "logit": 0.5}


def load():
    """Train and test frames in a shared row space; column 'row' indexes the embedding matrices."""
    tr, te = load_frames()
    emb = {m: embed(m, "title") for m in EMB_MODELS}
    return tr, te, emb


def cat_frame(df):
    return pd.DataFrame({
        "venue": df["venue"].fillna("NA"),
        "is_paper": df["is_paper"].astype(str),
        "record_type": df["record_type"].fillna("NA"),
        "paper_type": df["paper_type"].fillna("NA"),
        "status": df["publication_status"].fillna("NA"),
        "year": df["year"].astype(str),
    })


class Ensemble:
    def __init__(self, emb):
        self.emb = emb

    def _E(self, df):
        return np.hstack([self.emb[m][df["row"].to_numpy()] for m in EMB_MODELS])

    def _feats(self, df, fit):
        t = df["title"].fillna("")
        if fit:
            self.tf_w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            self.tf_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                        sublinear_tf=True, max_features=60000)
            self.ohe = OneHotEncoder(handle_unknown="ignore")
            w, c, o = self.tf_w.fit_transform(t), self.tf_c.fit_transform(t), self.ohe.fit_transform(cat_frame(df))
        else:
            w, c, o = self.tf_w.transform(t), self.tf_c.transform(t), self.ohe.transform(cat_frame(df))
        E = sparse.csr_matrix(self._E(df))
        return sparse.hstack([E, w, c, o]).tocsr(), sparse.hstack([E, o]).tocsr()

    def fit(self, df, y):
        X_all, X_emb = self._feats(df, fit=True)
        self.ridge = Ridge(alpha=8.0).fit(X_all, y)
        self.svr = SVR(C=1.0, epsilon=0.3).fit(X_emb, y)
        self.logit = LogisticRegression(C=2.0, max_iter=3000).fit(X_all, y)
        self.knn_E = self.emb[KNN_MODEL][df["row"].to_numpy()]
        self.knn_y = np.asarray(y, dtype=float)
        return self

    def _knn(self, df, k=50, temp=20.0):
        S = self.emb[KNN_MODEL][df["row"].to_numpy()] @ self.knn_E.T
        idx = np.argsort(-S, axis=1)[:, :k]
        w = np.exp(temp * np.take_along_axis(S, idx, 1))
        return (w * self.knn_y[idx]).sum(1) / w.sum(1)

    def predict_parts(self, df):
        """Per-model predictions on the 1-5 label scale."""
        X_all, X_emb = self._feats(df, fit=False)
        return {
            "ridge": self.ridge.predict(X_all),
            "svr": self.svr.predict(X_emb),
            "knn": self._knn(df),
            "logit": self.logit.predict_proba(X_all) @ self.logit.classes_,
        }

    def predict(self, df):
        return combine(self.predict_parts(df), WEIGHTS, df)


def combine(parts, weights, df):
    """Weighted mean of per-model predictions; non-papers are pushed below every paper."""
    p = sum(w * parts[k] for k, w in weights.items()) / sum(weights.values())
    # Non-papers (proceedings volumes, prefaces, front matter) are almost always rated 1.
    return np.where(df["is_paper"].astype(bool), p, p - 10)


def oof_predict(df, y, emb, n_splits, seed):
    oof = np.zeros(len(df))
    for a, b in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(df, y):
        oof[b] = Ensemble(emb).fit(df.iloc[a], y[a]).predict(df.iloc[b])
    return oof


def to_priority(pred, cutoff):
    """Map scores above the cutoff into (0, 10]; everything else becomes 0 (excluded)."""
    pri = np.clip((pred - cutoff) / (pred.max() - cutoff + 1e-9), 0, None) * 10
    return np.where(pred > cutoff, np.maximum(pri, 1e-6), 0.0)


def split_score(ids, pred, y, cutoff, rng, n_draws=100):
    """Mean (score, Q, R) over random SPLIT_SIZE-sized subsets, mimicking one leaderboard split."""
    pri = to_priority(pred, cutoff)
    if len(ids) <= SPLIT_SIZE:
        return np.array(score(ids, pri, y))
    draws = [rng.choice(len(ids), SPLIT_SIZE, replace=False) for _ in range(n_draws)]
    return np.mean([score(ids[s], pri[s], y[s]) for s in draws], axis=0)


def best_cutoff(ids, pred, y, seed):
    grid = np.quantile(pred, np.linspace(0.0, 0.7, 71))
    vals = [split_score(ids, pred, y, c, np.random.default_rng(seed))[0] for c in grid]
    return float(grid[int(np.argmax(vals))])


def cross_validate(tr, emb, n_outer=5, n_inner=3, seed=SEED):
    """Nested CV: the cutoff is tuned on inner OOF predictions of each outer-train fold only."""
    y, ids = tr["Label"].to_numpy(), tr["id"].to_numpy()
    rows = []
    for k, (a, b) in enumerate(StratifiedKFold(n_outer, shuffle=True, random_state=seed).split(tr, y)):
        inner = oof_predict(tr.iloc[a], y[a], emb, n_inner, seed + k + 1)
        cut = best_cutoff(ids[a], inner, y[a], seed)
        pred = Ensemble(emb).fit(tr.iloc[a], y[a]).predict(tr.iloc[b])
        s, q, r = split_score(ids[b], pred, y[b], cut, np.random.default_rng(seed + k))
        rows.append((s, q, r))
        print(f"fold {k}: score={s:.4f} Q={q:.4f} R={r:.4f} cutoff={cut:.3f} "
              f"recommended={(pred > cut).mean():.1%}", flush=True)
    m, sd = np.mean(rows, axis=0), np.std([r[0] for r in rows])
    print(f"NESTED CV MEAN: score={m[0]:.4f} (fold std {sd:.4f})  Q={m[1]:.4f}  R={m[2]:.4f}")
    return m
