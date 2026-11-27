"""rater-ceiling (diagnostic, 2026-11-27): how far is v4a from a model that knows the rater's taste, on the official
seed-0 cross-fit protocol? Training labels only; no model is fitted and no submission is made.

Parts
  1. v4a's OOF blend rebuilt from the cache (asserted to reproduce cross-fit 0.6645) and its AUC(y > 1) on papers.
  2. Rater test-retest: rating agreement of training pairs by title-cosine band (mean cosine of the cached bge-large,
     e5-large and mpnet title embeddings; administrative rows excluded) and of exact normalised-title duplicates.
  3. Order effect: within near-duplicate pairs, is the copy listed later (higher id) rated lower ("already read")?
  4. Twin transfer: for each training paper, its most similar paper in the other folds; inclusion accuracy of copying
     that twin's label vs v4a's OOF decision, by cosine band; number of test papers with a training twin.
  5. Oracle curve: ordinal-probit rater, latent t ~ N(0, 1), rating = cut(t + e), e ~ N(0, s^2), cut points matching the
     label shares of papers, s set so that two ratings of one latent correlate r (r = 0.56 / 0.62 / 0.70 as in
     research/findings.md section 2, and 0.80 / 0.85 as measured here on near-identical titles). For every training
     paper t is drawn from p(t | its real label); predictor = t + eta * N(0, 1) (eta = 0: knows the taste exactly).
     Scored with the cross-fit protocol against the REAL labels, 3 latent draws per setting.
  6. One leaderboard-sized split: v4a's OOF priorities (per-fold cutoff tuned on the other folds) on 4,000 random 298-row
     subsets of test-like training rows (venue != iclp, id >= 713), P(split score >= 0.69).

Run from the root of the working copy that holds artifacts/ and _submited_container/ord-rkhs-2ft_ensemble/:
  PYTHONPATH=src uv run --frozen python experiments/exp_rater_ceiling.py
Output: artifacts/experiments/rater-ceiling/receipt.json (about 2 min).
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(os.environ.get("DM_ROOT", ".")).resolve()  # working copy holding artifacts/ and the v4a container
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "_submited_container" / "ord-rkhs-2ft_ensemble"))
sys.path.insert(0, str(ROOT / "experiments"))
from ord_rkhs_2ft import blend as V  # noqa: E402
from reading_priority import baseline as B, crossfit as E  # noqa: E402
from reading_priority.metric import score as metric  # noqa: E402

try:  # exact, ~500x faster re-implementation of baseline.best_cutoff (experiments/exp_bayes_slate_calibration.py)
    from exp_bayes_slate_calibration import fast_best_cutoff as best_cutoff  # noqa: E402
except ImportError:
    best_cutoff = B.best_cutoff

OUT = ROOT / "artifacts" / "experiments" / "rater-ceiling"
OUT.mkdir(parents=True, exist_ok=True)
SIM_MODELS = ("bge-large-en-v1.5", "e5-large-v2", "all-mpnet-base-v2")
ADMIN = re.compile(r"proceedings|front matter|preface|invited talk|\bpart [ivx]+\b|competition|doctoral consortium", re.I)
t0 = time.time()
R = {}

# ---- 1. v4a
cfg = V.load_config(ROOT / "_submited_container" / "ord-rkhs-2ft_ensemble")
c = V.load_components(cfg, test=False)
oof = E.blend(c, cfg["weights"], "oof")
y, folds, ids = c["y"], c["folds"], c["ids_train"]
n = len(y)
paper = c["is_paper_train"].astype(bool)
s, q, r, _ = E.crossfit_score(oof, y, folds, ids)
assert abs(s - 0.6645) < 5e-4, s
auc = roc_auc_score(y[paper] > 1, oof[paper])
R["v4a"] = dict(score=s, Q=q, R=r, auc_papers=auc)
print(f"1. v4a cross-fit {s:.4f} (Q {q:.4f} R {r:.4f}), AUC(y>1) papers {auc:.4f}")


def crossfit(pred):
    rows = []
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        cut = best_cutoff(ids[a], pred[a], y[a], E.SEED)
        rows.append(B.split_score(ids[b], pred[b], y[b], cut, np.random.default_rng(E.SEED + int(k)), n_draws=200))
    return np.mean(rows, axis=0)


# ---- 2. test-retest by cosine band
tr = pd.read_csv(ROOT / "datasets" / "train.csv")
te = pd.read_csv(ROOT / "datasets" / "test.csv")
assert (tr.id.astype(str).to_numpy() == ids).all()
S = 0
for m in SIM_MODELS:
    v = np.load(ROOT / "artifacts" / f"emb_{m}_title.npy").astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    S = S + v @ v.T
S = S / len(SIM_MODELS)
admin = tr.title.str.contains(ADMIN).to_numpy()
iu = np.triu_indices(n, 1)
okp = ~(admin[iu[0]] | admin[iu[1]])
R["bands"] = []
print("2. rater agreement by title-cosine band")
for lo, hi in ((0.97, 1.01), (0.95, 0.97), (0.92, 0.95), (0.90, 0.92), (0.88, 0.90), (0.85, 0.88), (0.80, 0.85)):
    k = (S[iu] >= lo) & (S[iu] < hi) & okp
    a, b = y[iu[0][k]], y[iu[1][k]]
    row = dict(lo=lo, hi=hi, pairs=int(k.sum()), corr=float(np.corrcoef(np.r_[a, b], np.r_[b, a])[0, 1]),
               same=float(np.mean(a == b)), inclusion_agree=float(np.mean((a > 1) == (b > 1))))
    R["bands"].append(row)
    print(f"   cos [{lo:.2f},{hi:.2f}) pairs {row['pairs']:5d} corr {row['corr']:.3f} same {row['same']:.2f} "
          f"inclusion agree {row['inclusion_agree']:.2f}")
normt = (tr.title.str.lower().str.replace(r"\(.*?\)", "", regex=True).str.replace(r"[^a-z0-9 ]", " ", regex=True)
         .str.replace(r"\s+", " ", regex=True).str.strip())
g = pd.DataFrame({"t": normt, "y": y})[~admin & (normt.str.len() > 15)]
pairs = [(ys[i], ys[j]) for _, d in g[g.duplicated("t", keep=False)].groupby("t")
         for ys in [d.y.to_numpy()] for i in range(len(ys)) for j in range(i + 1, len(ys))]
a, b = np.array(pairs).T
R["exact_title_pairs"] = dict(pairs=len(pairs), corr=float(np.corrcoef(np.r_[a, b], np.r_[b, a])[0, 1]),
                              same=float(np.mean(a == b)), inclusion_agree=float(np.mean((a > 1) == (b > 1))))
print(f"   exact normalised-title duplicates: {R['exact_title_pairs']}")

# ---- 3. order effect
R["order_effect"] = []
print("3. order effect (later-listed copy rated lower?)")
for lo in (0.95, 0.92, 0.90, 0.88, 0.85):
    k = (S[iu] >= lo) & okp
    i_, j_ = iu[0][k], iu[1][k]
    early = np.where(ids[i_].astype(int) < ids[j_].astype(int), i_, j_)
    late = np.where(ids[i_].astype(int) < ids[j_].astype(int), j_, i_)
    d = y[early] - y[late]
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    p = float(binomtest(pos, pos + neg).pvalue) if pos + neg else 1.0
    R["order_effect"].append(dict(cos=lo, pairs=int(k.sum()), early_higher=pos, late_higher=neg, p=p,
                                  mean_early=float(y[early].mean()), mean_late=float(y[late].mean())))
    print(f"   cos>={lo}: pairs {k.sum():4d} early>late {pos} late>early {neg} sign-test p {p:.3g}")

# ---- 4. twin transfer
inc = np.zeros(n, bool)
for k in range(5):
    a_, b_ = folds != k, folds == k
    inc[b_] = oof[b_] > best_cutoff(ids[a_], oof[a_], y[a_], E.SEED)
best_s, best_j = np.zeros(n), np.zeros(n, int)
for i in range(n):
    sv = np.where((folds != folds[i]) & paper, S[i, :n], -1)
    best_j[i] = int(np.argmax(sv)); best_s[i] = sv[best_j[i]]
yt = y[best_j]
R["twin"] = []
print("4. twin transfer (inclusion accuracy, OOF)")
for lo, hi in ((0.95, 2), (0.92, 0.95), (0.90, 0.92), (0.88, 0.90), (0.86, 0.88), (0.84, 0.86)):
    m = paper & (best_s >= lo) & (best_s < hi)
    row = dict(lo=lo, n=int(m.sum()), acc_v4a=float(np.mean(inc[m] == (y[m] > 1))),
               acc_copy_twin=float(np.mean((yt[m] > 1) == (y[m] > 1))))
    R["twin"].append(row)
    print(f"   twin cos [{lo},{hi}) n={row['n']:3d} v4a {row['acc_v4a']:.2f} copy-twin {row['acc_copy_twin']:.2f}")
paper_te = np.load(E.OOF / "is_paper_test.npy").astype(bool)
bt = np.where(paper[None, :], S[n:, :n], -1).max(1)
R["test_with_twin"] = {str(lo): int((paper_te & (bt >= lo)).sum()) for lo in (0.95, 0.92, 0.90, 0.88)}
print(f"   test papers with a training twin: {R['test_with_twin']}")

# ---- 5. oracle curve
shares = np.bincount(y[paper], minlength=6)[1:] / paper.sum()
cuts_of = lambda sig: norm.ppf(np.cumsum(shares)[:-1]) * np.sqrt(1 + sig * sig)  # noqa: E731


def class_probs(t, cuts, sig):
    up = norm.cdf((np.r_[cuts, np.inf][None, :] - t[:, None]) / sig)
    lo = norm.cdf((np.r_[-np.inf, cuts][None, :] - t[:, None]) / sig)
    return up - lo


def pair_corr(sig, rng, m=400000):
    t = rng.standard_normal(m); cu = cuts_of(sig)
    a = np.searchsorted(cu, t + sig * rng.standard_normal(m)); b = np.searchsorted(cu, t + sig * rng.standard_normal(m))
    return np.corrcoef(a, b)[0, 1]


def solve_sigma(target, rng):
    lo, hi = 0.05, 3.0
    for _ in range(25):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pair_corr(mid, rng) > target else (lo, mid)
    return (lo + hi) / 2


grid = np.linspace(-5, 5, 2001)
rng = np.random.default_rng(20261127)
R["oracle"] = []
print("5. oracle curve (score vs AUC; eta = 0 knows the latent taste exactly)")
for target in (0.56, 0.62, 0.70, 0.80, 0.85):
    sig = solve_sigma(target, rng)
    post = class_probs(grid, cuts_of(sig), sig) * norm.pdf(grid)[:, None]
    rows = []
    for draw in range(3):
        t = np.empty(n)
        for lab in range(1, 6):
            m = y == lab
            t[m] = rng.choice(grid, size=m.sum(), p=post[:, lab - 1] / post[:, lab - 1].sum())
        for eta in (0.0, 0.3, 0.5, 0.7, 0.9, 1.1):
            pred = t + eta * rng.standard_normal(n)
            pred = np.where(paper, pred, pred - 50)
            sc = crossfit(pred)
            rows.append(dict(pair_corr=target, sigma=sig, draw=draw, eta=eta,
                             auc=float(roc_auc_score(y[paper] > 1, pred[paper])), score=float(sc[0]), Q=float(sc[1]), R=float(sc[2])))
    R["oracle"] += rows
    for eta in (0.0, 0.3, 0.5, 0.7, 0.9, 1.1):
        d = [x for x in rows if x["eta"] == eta]
        print(f"   r {target:.2f} (s {sig:.3f}) eta {eta:.1f}: AUC {np.mean([x['auc'] for x in d]):.4f} "
              f"score {np.mean([x['score'] for x in d]):.4f}", flush=True)

# ---- 6. one leaderboard-sized split
testlike = (tr.venue != "iclp").to_numpy() & (tr.id.to_numpy() >= 713)
pri = np.zeros(n)
for k in range(5):
    a_, b_ = folds != k, folds == k
    cut = best_cutoff(ids[a_], oof[a_], y[a_], E.SEED)
    pri[b_] = np.where(oof[b_] > cut, oof[b_] - oof.min() + 1, 0)
pool = np.where(testlike)[0]
rs = np.random.default_rng(7)
vals = np.array([metric(ids[d], pri[d], y[d])[0] for d in (rs.choice(pool, 298, replace=False) for _ in range(4000))])
R["single_split"] = dict(pool=int(len(pool)), mean=float(vals.mean()), sd=float(vals.std()),
                         p_ge_069=float(np.mean(vals >= 0.69)), q05=float(np.quantile(vals, .05)), q95=float(np.quantile(vals, .95)))
print(f"6. one 298-row split of test-like training rows: {R['single_split']}")
(OUT / "receipt.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
print(f"wrote {OUT / 'receipt.json'} ({time.time() - t0:.0f}s)")
