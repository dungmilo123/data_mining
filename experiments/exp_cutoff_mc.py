"""Monte Carlo expected-score (DTA/ETU) cutoff for v3c, plus the venue-shift (no iclp in test) diagnostic
(candidates #2 and #3 of reports/Reading priority score improvement ideas.md). Experiment only: OOF cache, no
training, no submission file.

#2 DTA cutoff, for fold k:
   1. proportional-odds ordinal logit P(y <= j | s) = sigmoid(theta_j - beta * z(s)), j = 1..4, fitted by maximum
      likelihood (scipy L-BFGS-B) on the papers of folds != k (s = v3c OOF blend; z = z-score on those rows).
      Non-papers (pushed below every paper) get the empirical label distribution of the non-papers of folds != k
      (add-0.5 smoothing).
   2. from fold k's PREDICTIONS only (never its labels): MC draws of 298-row subsets of fold k, labels sampled from the
      predicted distributions; the exact metric at the 71 quantile cutoffs of baseline.best_cutoff (quantiles of the
      fold-k predictions); the cutoff with the highest mean sampled score is used.
   Variants: "dta" and "avg" (selected shares of the dta and the standard best_cutoff rule averaged, then the cutoff
   at that share of fold k). Reported against v3c (= best_cutoff on the other folds, crossfit.crossfit_score).
   Test: calibrator fitted on all OOF papers, MC on the 596 v3c test predictions -> selected share (no CSV written).
#3 iclp shift: v3c scored on the non-iclp rows of fold k only, with (i) the all-venue cutoff (v3c), (ii) a cutoff
   tuned on the non-iclp rows of the other folds, (iii) the DTA cutoff from fold k's non-iclp predictions; shares
   selected on iclp vs non-iclp rows, the in-sample best share per group, and mean P(y > 1) OOF vs test.

Scoring and bootstrap: experiments/v3c_harness.py (exact crossfit.crossfit_score; eval_variants.py resamples).
Writes artifacts/experiments/exp_cutoff_mc.json.

Usage:  uv run --frozen python -W ignore experiments/exp_cutoff_mc.py [--boot 100] [--mc 1000]
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import v3c_harness as H
from reading_priority.data import EXPERIMENTS, load_train

SEED = H.SEED
N_FOLDS = 5
MC = 1000


# ---------------------------------------------------------------- ordinal-logit calibrator
def fit_ordinal(s, y):
    """Proportional-odds model on scores s, labels 1..5. Returns params dict."""
    s, y = np.asarray(s, float), np.asarray(y, int)
    mu, sd = s.mean(), s.std()
    z = (s - mu) / sd
    cum = np.clip(np.cumsum(np.bincount(y, minlength=6)[1:5]) / len(y), 1e-3, 1 - 1e-3)
    t0 = np.log(cum / (1 - cum))
    x0 = np.r_[t0[0], np.log(np.maximum(np.diff(t0), 1e-2)), 1.0]
    ar = np.arange(len(y))

    def unpack(x):
        return np.cumsum(np.r_[x[0], np.exp(x[1:4])]), x[4]

    def nll(x):
        t, beta = unpack(x)
        cdf = np.c_[np.zeros(len(z)), expit(t[None, :] - beta * z[:, None]), np.ones(len(z))]
        return -np.log(np.clip(cdf[ar, y] - cdf[ar, y - 1], 1e-12, None)).sum()
    res = minimize(nll, x0, method="L-BFGS-B")
    t, beta = unpack(res.x)
    return dict(mu=mu, sd=sd, theta=t, beta=beta, ok=bool(res.success))


def ordinal_proba(m, s):
    z = (np.asarray(s, float) - m["mu"]) / m["sd"]
    cdf = np.c_[np.zeros(len(z)), expit(m["theta"][None, :] - m["beta"] * z[:, None]), np.ones(len(z))]
    return np.diff(cdf, axis=1)


def calibrator(pred, y, paper):
    """(ordinal model on papers, smoothed label distribution of non-papers)."""
    m = fit_ordinal(pred[paper], y[paper])
    cnt = np.bincount(y[~paper], minlength=6)[1:6] + 0.5
    return m, cnt / cnt.sum()


def proba(cal, pred, paper):
    m, nonp = cal
    P = np.tile(nonp, (len(pred), 1))
    if paper.any():
        P[paper] = ordinal_proba(m, pred[paper])
    return P


# ---------------------------------------------------------------- MC expected-score cutoff
def mc_cutoff(ids, pred, P, rng, n_mc=MC):
    """Cutoff on the 71-point quantile grid of `pred` that maximizes the mean metric over n_mc 298-row subsets with
    labels sampled from P (rows x 5). Uses predictions only. Returns (cutoff, grid, mean curve)."""
    n = len(pred)
    rk = H.order_rank(pred, ids)
    size = min(n, H.SPLIT)
    D = np.array([rng.choice(n, size, replace=False) for _ in range(n_mc)]) if n > H.SPLIT else \
        np.tile(np.arange(n), (n_mc, 1))
    Pc = np.cumsum(P, axis=1)[:, :4]
    u = rng.random(D.shape)
    Y = 1 + (u[..., None] > Pc[D]).sum(-1)
    grid = np.quantile(pred, H.GRID_Q)
    vals = H.metric_at(H.curves(pred, None, rk, D, Y), grid)[0].mean(1)
    return float(grid[int(np.argmax(vals))]), grid, vals


def dta_rule(A, a, b, k):
    cal = calibrator(A["pred"][a], A["y"][a], A["paper"][a])
    P = proba(cal, A["pred"][b], A["paper"][b])
    return mc_cutoff(A["ids"][b], A["pred"][b], P, np.random.default_rng([SEED, 1000 + k]), A.get("n_mc", MC))[0]


def avg_rule(A, a, b, k):
    pb = A["pred"][b]
    sh = np.mean([(pb > dta_rule(A, a, b, k)).mean(), (pb > H.eum_rule(A, a, b, k)).mean()])
    return float(np.quantile(pb, 1 - sh))


def rps(P, y):
    """Ranked probability score (mean over rows of the summed squared CDF differences over j = 1..4)."""
    cdf = np.cumsum(P, 1)[:, :4]
    obs = (y[:, None] <= np.arange(1, 5)[None, :]).astype(float)
    return float(((cdf - obs) ** 2).sum(1).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--mc", type=int, default=MC)
    args = ap.parse_args()
    t0 = time.time()
    c, p, pt = H.load_v3c(test=True)
    y, folds, ids = c["y"].astype(int), c["folds"], c["ids_train"]
    paper, paper_te = c["is_paper_train"].astype(bool), c["is_paper_test"].astype(bool)
    tr = load_train(usecols=["id", "venue"])
    assert (tr.id.astype(str).values == ids).all()
    iclp = tr.venue.values == "iclp"
    extra = dict(paper=paper)  # row arrays the rules need (resampled with the rows in the bootstrap)
    ref, diff = H.check_exact(p, y, folds, ids)
    out = {}

    def show(name, ev, b0=None, bcur=None, base=None):
        if base is not None:
            ev["delta"] = ev["score"] - base["score"]
            ev["fold_delta"] = [u - v for u, v in zip(ev["per_fold"], base["per_fold"])]
            ev["folds_better"] = int(sum(d > 0 for d in ev["fold_delta"]))
        if bcur is not None:
            ev["boot"] = H.paired(bcur - b0)
        bs = ev.get("boot")
        print(f"{name:<34} {ev['score']:.4f} Q {ev['Q']:.4f} R {ev['R']:.4f}"
              + (f" d {ev['delta']:+.4f} folds+ {ev['folds_better']}/5 fold d "
                 + " ".join(f"{v:+.4f}" for v in ev["fold_delta"]) if base is not None else "")
              + "  share " + " ".join(f"{v:.3f}" for v in ev["share"])
              + (f"  boot {bs['mean']:+.4f} +- {bs['sd']:.4f} win {bs['win']:.0%}" if bs else ""), flush=True)
        return ev

    # ------------------------------------------------ #2 MC expected-score cutoff
    print(f"== #2 MC expected-score cutoff ({args.mc} draws per fold) ==")
    base = H.crossfit(p, y, folds, ids)
    print(f"v3c crossfit_score {ref:.4f} (harness |diff| {diff:.1e})")
    b0, chk = H.v3c_boot_reference(p, y, folds, ids, args.boot) if args.boot else (None, None)
    show("v3c (best_cutoff, EUM)", base)
    H_MC = args.mc

    def dta(A, a, b, k):
        A = dict(A, n_mc=H_MC)
        return dta_rule(A, a, b, k)

    def avg(A, a, b, k):
        A = dict(A, n_mc=H_MC)
        return avg_rule(A, a, b, k)

    sec2 = dict(v3c=base, v3c_boot_check=chk)
    for name, rule in (("dta", dta), ("avg (dta+eum share)", avg)):
        ev = H.crossfit(p, y, folds, ids, rule, extra=extra)
        bc = H.boot(p, y, folds, ids, args.boot, rule, extra=extra) if args.boot else None
        sec2[name] = show(name, ev, b0, bc, base)
    # calibrator diagnostics (labels of fold k used for the report only)
    diag = []
    for k in range(N_FOLDS):
        a, b = folds != k, folds == k
        cal = calibrator(p[a], y[a], paper[a])
        P = proba(cal, p[b], paper[b])
        clim = np.bincount(y[a], minlength=6)[1:6] / a.sum()
        diag.append(dict(converged=cal[0]["ok"], rps=rps(P, y[b]), rps_climatology=rps(np.tile(clim, (b.sum(), 1)), y[b]),
                         mean_p_gt1=float(1 - P[:, 0].mean()), actual_gt1=float((y[b] > 1).mean())))
    sec2["calibrator"] = diag
    print("calibrator per fold: " + "; ".join(f"RPS {d['rps']:.3f} (clim {d['rps_climatology']:.3f}) "
                                             f"P(y>1) {d['mean_p_gt1']:.3f} vs {d['actual_gt1']:.3f}" for d in diag))
    # reliability of P(y > 1), 10 bins over all cross-fitted rows
    Pall = np.zeros((len(y), 5))
    for k in range(N_FOLDS):
        a, b = folds != k, folds == k
        Pall[b] = proba(calibrator(p[a], y[a], paper[a]), p[b], paper[b])
    pg = 1 - Pall[:, 0]
    edges = np.quantile(pg, np.linspace(0, 1, 11))
    bins = np.clip(np.searchsorted(edges, pg, side="right") - 1, 0, 9)
    sec2["reliability_p_gt1"] = [dict(mean_pred=float(pg[bins == i].mean()), actual=float((y[bins == i] > 1).mean()),
                                      n=int((bins == i).sum())) for i in range(10)]
    print("reliability P(y>1) (pred/actual by decile): " + " ".join(
        f"{r['mean_pred']:.2f}/{r['actual']:.2f}" for r in sec2["reliability_p_gt1"]))
    # test-set share (no submission written)
    cal_all = calibrator(p, y, paper)
    P_te = proba(cal_all, pt, paper_te)
    cut_te, _, _ = mc_cutoff(c["ids_test"], pt, P_te, np.random.default_rng([SEED, 2000]), args.mc)
    cut_eum = H.best_cutoff(ids, p, y)
    sh_dta, sh_eum = float((pt > cut_te).mean()), float((pt > cut_eum).mean())
    sec2["test"] = dict(dta_share=sh_dta, dta_n=int((pt > cut_te).sum()), v3c_share=sh_eum,
                        v3c_n=int((pt > cut_eum).sum()), avg_share=float((sh_dta + sh_eum) / 2),
                        v3c_oof_share=float((p > cut_eum).mean()))
    print(f"test: DTA selects {sec2['test']['dta_n']}/596 ({sh_dta:.1%}); v3c {sec2['test']['v3c_n']}/596 "
          f"({sh_eum:.1%}); avg rule {(sh_dta + sh_eum) / 2:.1%}; v3c OOF share {sec2['test']['v3c_oof_share']:.1%}")
    out["mc_cutoff"] = sec2

    # ------------------------------------------------ #3 iclp shift
    print("\n== #3 venue shift: scored on non-iclp rows of fold k only ==")
    non = ~iclp
    sec3 = dict(n_iclp=int(iclp.sum()), n_non_iclp=int(non.sum()))
    e_all = H.crossfit(p, y, folds, ids, score_mask=non)
    b_all = H.boot(p, y, folds, ids, args.boot, score_mask=non) if args.boot else None
    sec3["all_venue_cutoff"] = show("(i) all-venue cutoff (v3c)", e_all)
    e_non = H.crossfit(p, y, folds, ids, score_mask=non, tune_mask=non)
    b_non = H.boot(p, y, folds, ids, args.boot, score_mask=non, tune_mask=non) if args.boot else None
    sec3["non_iclp_cutoff"] = show("(ii) cutoff tuned on non-iclp", e_non, b_all, b_non, e_all)
    e_dta = H.crossfit(p, y, folds, ids, dta, score_mask=non, extra=extra)
    b_dta = H.boot(p, y, folds, ids, args.boot, dta, score_mask=non, extra=extra) if args.boot else None
    sec3["dta_cutoff"] = show("(iii) DTA on non-iclp fold rows", e_dta, b_all, b_dta, e_all)
    # shares under the all-venue cutoff of the standard cross-fit (cutoffs from #2's base run)
    sh = []
    for k in range(N_FOLDS):
        cut = base["cuts"][k]
        bk = folds == k
        sh.append(dict(iclp=float((p[bk & iclp] > cut).mean()), non_iclp=float((p[bk & non] > cut).mean())))
    sec3["shares_v3c_cutoff_per_fold"] = sh
    print("v3c cutoff, selected share per fold iclp / non-iclp: "
          + "  ".join(f"{d['iclp']:.3f}/{d['non_iclp']:.3f}" for d in sh))
    best = {}
    for nm, m in (("iclp", iclp), ("non_iclp", non), ("all", np.ones(len(y), bool))):
        grid, vals = H.tune_curve(ids[m], p[m], y[m])
        i = int(np.argmax(vals))
        best[nm] = dict(best_share=float((p[m] > grid[i]).mean()), best_score_in_sample=float(vals[i]),
                        share_under_all_venue_cut=float((p[m] > cut_eum).mean()),
                        positive_rate=float((y[m] > 1).mean()), mean_p_gt1_oof=float(pg[m].mean()))
        print(f"   {nm:<9} in-sample best share {best[nm]['best_share']:.3f} (score {vals[i]:.4f}); share under the "
              f"full-OOF v3c cutoff {best[nm]['share_under_all_venue_cut']:.3f}; y>1 rate {best[nm]['positive_rate']:.3f};"
              f" mean cross-fitted P(y>1) {best[nm]['mean_p_gt1_oof']:.3f}")
    best["test_mean_p_gt1"] = float(1 - P_te[:, 0].mean())
    print(f"   test mean P(y>1) (calibrator on all OOF) {best['test_mean_p_gt1']:.3f}")
    sec3["groups"] = best
    out["iclp_shift"] = sec3

    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    f = EXPERIMENTS / "exp_cutoff_mc.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
