"""NBSVM-style member and rank fusion of the v3c members (no LLM, no training beyond linear models; seconds).

1. NBSVM (Wang & Manning 2012), title only: binarised word 1-2 gram presence, log-count ratio r for y > 1 (alpha 1),
   features x * r, L2 logistic regression (C 1.0), all fixed beforehand. Fit per seed-0 fold on the other folds;
   its decision function is calibrated like the ranking members (crossfit.calibrate_oof) and added to v3c at
   weights 0.5 / 1.0. A variant with the "<venue> | " prefix tokens is also reported.
2. Rank fusion of the v3c members (same weights): (a) weighted mean of per-member percentile ranks within each fold,
   (b) weighted reciprocal rank fusion, sum w / (60 + rank). Ranks are taken within each fold (the cutoff is tuned on
   the other folds' fused scores, as for v3c). Non-papers are pushed below every paper as in baseline.combine.
Scores: seed-0 cross-fit (v3c_harness.crossfit, exact) and paired bootstrap vs v3c (100 resamples, cutoff re-tuned).

Usage:  DM_THREADS=2 uv run --frozen python experiments/exp_nbsvm_rrf.py [--boot 100]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from reading_priority import baseline as B  # noqa: E402
import v3c_harness as H  # noqa: E402

ALPHA, C = 1.0, 1.0


def nbsvm_oof(texts, y, folds):
    pos = (y > 1).astype(int)
    out = np.empty(len(y))
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        vec = CountVectorizer(ngram_range=(1, 2), binary=True, token_pattern=r"(?u)\b\w+\b")
        Xa = vec.fit_transform(texts[a]).astype(float)
        p = ALPHA + Xa[pos[a] == 1].sum(0)
        q = ALPHA + Xa[pos[a] == 0].sum(0)
        r = np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()
        R = sparse.diags(r)
        clf = LogisticRegression(C=C, max_iter=5000).fit(Xa @ R, pos[a])
        out[b] = clf.decision_function(vec.transform(texts[b]).astype(float) @ R)
    return out


def fold_ranks(p, folds):
    r = np.empty(len(p))
    for k in np.unique(folds):
        m = folds == k
        r[m] = rankdata(-p[m])  # 1 = best
    return r


def push_nonpapers(score, paper):
    return np.where(paper, score, score.min() - 10.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boot", type=int, default=100)
    args = ap.parse_args()
    c, v3c, _ = H.load_v3c()
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    paper = np.asarray(c["is_paper_train"]).astype(bool)
    tr, _, _ = B.load()
    assert (tr["id"].astype(str).to_numpy() == ids).all()
    w = json.loads((H.CONTAINER / "config.json").read_text(encoding="utf-8"))["weights"]
    ref = H.crossfit(v3c, y, folds, ids)
    print(f"v3c {ref['score']:.4f} folds " + " ".join(f"{s:.4f}" for s in ref["per_fold"]))
    rb = H.v3c_boot_reference(v3c, y, folds, ids, args.boot)[0] if args.boot else None

    def report(name, pred):
        r = H.crossfit(pred, y, folds, ids)
        line = (f"{name:<28} {r['score']:.4f} ({r['score'] - ref['score']:+.4f}) Q {r['Q']:.4f} R {r['R']:.4f} "
                f"fold d " + " ".join(f"{a - b:+.4f}" for a, b in zip(r["per_fold"], ref["per_fold"])))
        if args.boot:
            s = H.paired(H.boot(pred, y, folds, ids, args.boot) - rb)
            line += f" | boot {s['mean']:+.4f} +- {s['sd']:.4f} wins {s['win']:.0%}"
        print(line, flush=True)

    titles = tr["title"].fillna("").to_numpy()
    venue_titles = (tr["venue"].fillna("") + " | " + tr["title"].fillna("")).to_numpy()
    for tag, texts in (("nbsvm", titles), ("nbsvm_venue", venue_titles)):
        raw = nbsvm_oof(texts, y, folds)
        cal = H.E.calibrate_oof(raw, y, folds)
        rho = spearmanr(cal, y)[0]
        resid = spearmanr(cal - v3c, y)[0]
        print(f"{tag}: Spearman {rho:.4f} (v3c {spearmanr(v3c, y)[0]:.4f}); corr with v3c {np.corrcoef(cal, v3c)[0, 1]:.3f}"
              f"; Spearman of (member - v3c) {resid:+.4f}")
        report(f"{tag} alone", B.combine({tag: cal}, {tag: 1.0}, {"is_paper": paper}))
        for wt in (0.5, 1.0):
            pool = dict(c["oof"], **{tag: cal})
            ww = dict(w, **{tag: wt})
            report(f"v3c + {tag}@{wt}", B.combine({n: pool[n] for n in ww}, ww, {"is_paper": paper}))

    R = {n: fold_ranks(c["oof"][n], folds) for n in w}
    N = np.array([(folds == k).sum() for k in folds], float)
    tot = sum(w.values())
    pct = sum(w[n] * (1 - (R[n] - 1) / (N - 1)) for n in w) / tot
    rrf = sum(w[n] / (60.0 + R[n]) for n in w) / tot
    for name, s in (("rank-average (percentile)", pct), ("weighted RRF k=60", rrf)):
        fused = push_nonpapers(s, paper)
        print(f"{name}: Spearman with v3c {spearmanr(fused, v3c)[0]:.4f}")
        report(name, fused)


if __name__ == "__main__":
    main()
