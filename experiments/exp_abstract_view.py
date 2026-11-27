"""abstract-view, step 2 (main env): does the abstract's content add to v4a? Pre-declared before any score (2026-11-27).

Never tried this way: the earlier tests used title+abstract with v1-era encoders (`abstract-text`, 2026-11-09; the "tabs"
field of reading_priority.embed) or MiniLM on v3c (`title-abstract-ridge`); none used encoders trained on
"title [SEP] abstract" (SciNCL, SPECTER2) or was paired against v4a.
PRIMARY `abs4`: RidgeCV (alphas 10^-1..10^3) on [4 title+abstract embeddings (bge-large, e5-large, SciNCL, SPECTER2-base;
  experiments/exp_abstract_view_embed.py), venue one-hot], OOF on the seed-0 folds, test fitted on all training rows,
  v1-style 4-threshold ordinal calibration (v4a's ordinal_calibrate_oof / _test, zscore off, C = 10), added to v4a at
  weight 0.5 (= v4a's ridge weight). Fine-tunes unchanged (2).
CONTROL `tit4`: the same pipeline on title-only embeddings of the closest cached encoders (bge-large, e5-large, SciNCL,
  allenai-specter), so a gain can be attributed to the abstract. Diagnostics: each encoder alone with and without the
  abstract (member AUC of y > 1 on papers); Spearman of the member with v4a's inclusion residual.
Gate (shared rule): standard cross-fit delta >= +0.003 AND >= 70/100 paired bootstrap wins AND test-mix delta >= 0.
Run from the working-copy root:  PYTHONPATH=src uv run --frozen python experiments/exp_abstract_view.py
Output: artifacts/experiments/abstract-view/receipt.json (about 6 min).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(os.environ.get("DM_ROOT", ".")).resolve()  # working copy holding artifacts/ and the v4a container
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "_submited_container" / "ord-rkhs-2ft_ensemble"))
sys.path.insert(0, str(ROOT / "experiments"))
from ord_rkhs_2ft import blend as V  # noqa: E402
from reading_priority import baseline as B, crossfit as E  # noqa: E402
import exp_shift as XS  # noqa: E402

try:
    from exp_bayes_slate_calibration import fast_best_cutoff as best_cutoff  # noqa: E402  (exact, faster)
except ImportError:
    best_cutoff = B.best_cutoff

ABS = ROOT / "artifacts" / "experiments" / "abstract-view"
NBOOT = 100
t0 = time.time()
cfg = V.load_config(ROOT / "_submited_container" / "ord-rkhs-2ft_ensemble")
c = V.load_components(cfg, test=True)
y, folds, ids = c["y"], c["folds"], c["ids_train"]
n = len(y)
paper = c["is_paper_train"].astype(bool)
ow = np.asarray(cfg["ordinal_utility_weights"])
tr, te = XS.frames()
w_mix, _ = XS.weights(tr, te)
venue = np.asarray(pd.concat([tr.venue, te.venue]).astype(str).to_numpy(), dtype=object)
VEN = (venue[:, None] == np.array(sorted(set(venue)), dtype=object)[None, :]).astype(np.float32)
doi = pd.read_csv(ROOT / "datasets" / "train.csv").doi.fillna("")
realdoi = (doi.str.contains("doi.org/10.") | doi.str.startswith("10.")).to_numpy()
TABS = ["bge-large", "e5-large", "scincl", "specter2"]
TITLE = ["bge-large-en-v1.5", "e5-large-v2", "scincl", "allenai-specter"]


def tabs(names):
    return np.hstack([np.load(ABS / f"tabs_{m}.npy") for m in names])


def titles(names):
    return np.hstack([np.load(ROOT / "artifacts" / f"emb_{m}_title.npy") for m in names])


def member(X):
    X = np.hstack([X, VEN])
    raw = np.zeros(n)
    for k in range(5):
        a, b = folds != k, folds == k
        raw[b] = RidgeCV(alphas=np.logspace(-1, 3, 13)).fit(X[:n][a], y[a]).predict(X[:n][b])
    tst = RidgeCV(alphas=np.logspace(-1, 3, 13)).fit(X[:n], y).predict(X[n:])
    u = 1.0 + V.ordinal_calibrate_oof(raw, y, folds, zscore_per_fold=False, C=10.0) @ ow
    ut = 1.0 + V.ordinal_calibrate_test(raw, tst, y, folds, zscore_per_fold=False, C=10.0) @ ow
    return raw, u, ut


def with_member(name, u, ut, w=0.5):
    cc = {"oof": dict(c["oof"]), "test": dict(c["test"]),
          "is_paper_train": c["is_paper_train"], "is_paper_test": c["is_paper_test"]}
    cc["oof"][name], cc["test"][name] = u, ut
    ww = dict(cfg["weights"]); ww[name] = w
    return E.blend(cc, ww, "oof"), E.blend(cc, ww, "test")


def cf(vec, yy=y, ff=folds, ii=ids, draws=200):
    rows = []
    for k in range(5):
        a, b = ff != k, ff == k
        cut = best_cutoff(ii[a], vec[a], yy[a], E.SEED)
        rows.append(B.split_score(ii[b], vec[b], yy[b], cut, np.random.default_rng(E.SEED + k), n_draws=draws))
    return np.mean(rows, axis=0)


res = {}


def report(tag, raw, vec):
    s, q, r = cf(vec)
    mix = XS.crossfit(vec, y, folds, ids, w_eval=w_mix)["score"]
    res[tag] = dict(score=float(s), Q=float(q), R=float(r), testmix=float(mix),
                    member_auc=float(roc_auc_score(y[paper] > 1, raw[paper])),
                    member_auc_realdoi=float(roc_auc_score(y[paper & realdoi] > 1, raw[paper & realdoi])))
    print(f"{tag:16s} cross-fit {s:.4f} (Q {q:.4f} R {r:.4f}) test-mix {mix:.4f} member AUC {res[tag]['member_auc']:.4f} "
          f"(real DOI {res[tag]['member_auc_realdoi']:.4f})  [{time.time() - t0:.0f}s]", flush=True)


base = E.blend(c, cfg["weights"], "oof")
report("v4a", base, base)
arms = {}
for tag, X in (("abs4", tabs(TABS)), ("tit4", titles(TITLE))):
    arms[tag] = member(X)
    alone = cf(arms[tag][1])
    res[tag + "_alone"] = dict(score=float(alone[0]), Q=float(alone[1]), R=float(alone[2]))
    print(f"{tag} alone cross-fit {alone[0]:.4f} (Q {alone[1]:.4f} R {alone[2]:.4f})")
    report(f"v4a+{tag}", arms[tag][0], with_member(tag, arms[tag][1], arms[tag][2])[0])
res["per_encoder_auc"] = {}
for m, tm in zip(TABS, TITLE):
    a1 = roc_auc_score(y[paper] > 1, member(tabs([m]))[0][paper])
    a2 = roc_auc_score(y[paper] > 1, member(titles([tm]))[0][paper])
    res["per_encoder_auc"][m] = dict(title_abstract=float(a1), title=float(a2))
    print(f"  {m:10s} member AUC title+abstract {a1:.4f}  title only {a2:.4f}")
pinc = np.zeros(n)
for k in range(5):
    a, b = (folds != k) & paper, (folds == k) & paper
    pinc[b] = LogisticRegression().fit(base[a, None], y[a] > 1).predict_proba(base[b, None])[:, 1]
for tag in arms:
    rho = spearmanr(arms[tag][0][paper], ((y > 1) - pinc)[paper])
    res[f"rho_residual_{tag}"] = [float(rho.statistic), float(rho.pvalue)]
    print(f"Spearman({tag} member, v4a inclusion residual) {rho.statistic:+.3f} (p {rho.pvalue:.3g})")

vo = with_member("abs4", arms["abs4"][1], arms["abs4"][2])[0]
d = []
for i in range(NBOOT):
    rng = np.random.default_rng([E.SEED, i])
    ix = np.sort(np.concatenate([rng.choice(np.where(folds == k)[0], int((folds == k).sum()), replace=True) for k in range(5)]))
    d.append(cf(vo[ix], y[ix], folds[ix], ids[ix], 100)[0] - cf(base[ix], y[ix], folds[ix], ids[ix], 100)[0])
d = np.array(d)
res["bootstrap_abs4_vs_v4a"] = dict(mean=float(d.mean()), sd=float(d.std()), wins=float(np.mean(d > 0)))
delta, dmix = res["v4a+abs4"]["score"] - res["v4a"]["score"], res["v4a+abs4"]["testmix"] - res["v4a"]["testmix"]
res["gate_pass"] = bool(delta >= 0.003 and np.mean(d > 0) >= 0.70 and dmix >= 0)
print(f"bootstrap abs4 vs v4a: {d.mean():+.4f} +- {d.std():.4f}, wins {np.mean(d > 0):.0%}; "
      f"delta {delta:+.4f}, test-mix delta {dmix:+.4f} -> gate {'PASS' if res['gate_pass'] else 'FAIL'}  [{time.time() - t0:.0f}s]")
(ABS / "receipt.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
