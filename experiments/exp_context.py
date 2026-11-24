"""Fold-safe lag-1 residual correction of v3c along the id order (candidate #1 of
reports/Reading priority score improvement ideas.md). Experiment only: OOF cache, no training, no submission.

Geometry   train and test ids form one sequence ordered venue -> year -> table of contents. position = rank of a
           row inside its venue-year block of the COMBINED train+test id order. Neighbours at distance d are the rows
           at position +-d in the same block; only train papers ("sources") carry a residual.
Residual   scenario k (fold k is scored): a_k + b_k * p fitted by least squares on the train papers of folds != k
           (p = v3c OOF blend before the non-paper push); r_j = y_j - a_k - b_k * p_j for train papers j.
Feature    F_i = weighted mean of r_j over the allowed neighbours j (weights by distance), 0 if none.
           fold k rows (scored):         neighbours from folds != k.
           rows i of fold m != k (fit):   neighbours from folds not in {k, m}.
Fit        y ~ 1 + p + F (one or two F columns) on the train papers of folds != k; fold-k papers get
           p + F @ (gamma / beta_p). Non-papers keep the v3c push. Cutoff re-tuned as in crossfit.crossfit_score.
Leak note  fold-k labels never enter fold-k features, but the OOF predictions p_j of fold-m neighbours come from models
           trained on folds != m, which include fold k (second-order leak, the same caveat as calibrate_oof).
           Second-order cutoff leak (found in review): fold k's cutoff is tuned on the corrected predictions of the
           other folds, and those corrections use fold-k residuals as neighbour features and a w fitted with fold-k
           rows. Like the calibrate_oof caveat it is second-order and can only favour a gain; no gain was found, so
           the verdict stands.

Variants   lag1 (d = 1 mean), lag12_fit (d = 1 and d = 2 means, two fitted coefficients), kernel h in {0.5, 1, 2}
           over d <= 2 with weights 0.5 ** (d / h).
Controls   (a) residuals shuffled within venue-year block AND fold (keeps the fold-safety; 10 permutations),
           (b) neighbours at distance s in {3, 4, 5} instead of 1.
           Control (b) at d = 3 passed the screening gate (+0.0024, 5/5 folds, 84% bootstrap wins) with Spearman
           unchanged: cutoff noise alone can pass the "win >= 80%, no fold worse" gate.

Scoring uses experiments/v3c_harness.py (exact, vectorized crossfit.crossfit_score; eval_variants.py bootstrap).
Writes artifacts/experiments/exp_context.json.

Usage:  uv run --frozen python -W ignore experiments/exp_context.py [--boot 100] [--perm 10]
"""
import argparse
import json
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import v3c_harness as H
from reading_priority.data import EXPERIMENTS, load_test, load_train

SEED = H.SEED
N_FOLDS = 5
MAXD = 5
KERNEL_HS = (0.5, 1.0, 2.0)


class Ctx:
    def __init__(self):
        tr, te = load_train(), load_test()
        c, p, _ = H.load_v3c()
        self.y, self.folds, self.ids = c["y"].astype(int), c["folds"], c["ids_train"]
        assert (tr.id.astype(str).values == self.ids).all() and (tr.Label.values == self.y).all()
        self.p = p
        self.paper_tr = c["is_paper_train"].astype(bool)
        self.p_raw = np.where(self.paper_tr, p, p + 10)  # weighted mean before baseline.combine's push
        self.n_tr = len(tr)
        self.n = len(tr) + len(te)
        idn = np.r_[tr.id.values, te.id.values].astype(int)
        assert len(set(idn)) == self.n
        blk = np.char.add(np.r_[tr.venue.values, te.venue.values].astype(str),
                          np.r_[tr.year.values, te.year.values].astype(int).astype(str))
        self.blk = blk
        self.is_tr = np.r_[np.ones(self.n_tr, bool), np.zeros(len(te), bool)]
        self.paper = np.r_[self.paper_tr, te.is_paper.values.astype(bool)]
        self.fold = np.r_[self.folds, -np.ones(len(te), int)]
        self.src = self.is_tr & self.paper
        order = np.lexsort((idn, blk))
        pos = np.empty(self.n, int)
        for b in np.unique(blk):
            m = order[blk[order] == b]
            pos[m] = np.arange(len(m))
        self.pos = pos
        # all (row i, neighbour j, distance d) pairs with d <= MAXD in one block (j any row; labels checked later)
        o = order
        I, J, D = [], [], []
        for d in range(1, MAXD + 1):
            a, b = o[:-d], o[d:]
            same = blk[a] == blk[b]
            a, b = a[same], b[same]
            I += [a, b]
            J += [b, a]
            D += [np.full(len(a), d)] * 2
        self.I, self.J, self.D = map(np.concatenate, (I, J, D))
        assert (np.abs(pos[self.I] - pos[self.J]) == self.D).all()

    def resid(self, k):
        """Scenario-k residual over train rows (NaN for non-papers), line fitted on papers of folds != k."""
        a = self.paper_tr & (self.folds != k)
        s, i0 = np.polyfit(self.p_raw[a], self.y[a], 1)
        return np.where(self.paper_tr, self.y - (i0 + s * self.p_raw), np.nan)

    def feature(self, r, k, wfun, target_rows, perm=None):
        """Weighted neighbour mean of r for the train rows; allowed j: source, fold != k, fold != fold(i).
        r is a train-length array; perm (combined-length index map) relabels which residual a source carries.
        Returns (F over train rows, has-neighbour mask)."""
        I, J, D = self.I, self.J, self.D
        ok = self.src[J] & (self.fold[J] != k) & (self.fold[J] != self.fold[I]) & self.is_tr[I] & target_rows[I]
        wd = wfun(D)
        ok &= wd > 0
        I, J, wd = I[ok], J[ok], wd[ok]
        Jr = J if perm is None else perm[J]
        vals = r[Jr]
        assert np.isfinite(vals).all()
        num = np.bincount(I, wd * vals, minlength=self.n)[:self.n_tr]
        den = np.bincount(I, wd, minlength=self.n)[:self.n_tr]
        return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0), den > 0

    def corrected(self, wfuns, perm=None):
        """Fold-safe corrected OOF prediction; wfuns: list of distance-weight functions (one F column each)."""
        out = self.p.copy()
        coefs, cov = [], []
        allrows = np.ones(self.n, bool)
        for k in range(N_FOLDS):
            r = self.resid(k)
            F = np.column_stack([self.feature(r, k, wf, allrows, perm)[0] for wf in wfuns])
            # fold k features: neighbours from folds != k (fold(i) == k, so the own-fold exclusion is the same)
            a, b = self.paper_tr & (self.folds != k), self.paper_tr & (self.folds == k)
            X = np.c_[np.ones(a.sum()), self.p_raw[a], F[a]]
            beta = np.linalg.lstsq(X, self.y[a], rcond=None)[0]
            w = beta[2:] / beta[1]
            out[b] = self.p[b] + F[b] @ w
            coefs.append(w.tolist())
            cov.append(float((np.abs(F[b]).sum(1) > 0).mean()))
        return out, coefs

    def block_fold_perm(self, rng):
        """Combined-length index map that permutes sources within (venue-year block, fold)."""
        perm = np.arange(self.n)
        rows = np.where(self.src)[0]
        key = np.char.add(self.blk[rows], self.fold[rows].astype(str))
        for g in np.unique(key):
            m = rows[key == g]
            perm[m] = m[rng.permutation(len(m))]
        return perm

    def coverage(self):
        """Share of rows with >= 1 neighbour at distance 1 carrying a usable label, per geometry."""
        d1 = self.D == 1
        I, J = self.I[d1], self.J[d1]

        def share(rows_mask, ok_pair):
            has = np.bincount(I[ok_pair], minlength=self.n) > 0
            return float(has[rows_mask].mean())
        trp = self.src
        tep = ~self.is_tr & self.paper
        te_all = ~self.is_tr
        out = {
            "test_rows_any_train_row_adjacent": share(te_all, self.is_tr[J]),
            "test_papers_train_paper_adjacent": share(tep, self.src[J]),
            "test_papers_two_sided": float((np.bincount(I[self.src[J]], minlength=self.n) >= 2)[tep].mean()),
            "train_papers_scored_fold_k (folds != k)": share(trp, self.src[J] & (self.fold[J] != self.fold[I])),
        }
        fit = []
        for k in range(N_FOLDS):
            rows = trp & (self.fold != k) & np.r_[np.ones(self.n_tr, bool), np.zeros(self.n - self.n_tr, bool)]
            ok = self.src[J] & (self.fold[J] != self.fold[I]) & (self.fold[J] != k)
            fit.append(share(rows, ok))
        out["train_papers_fit_rows (folds not in {k, m})"] = float(np.mean(fit))
        return out

    def acf(self, lags=(1, 2, 3, 4, 5)):
        """Pearson correlation of the (globally calibrated) OOF residual over source pairs at distance d."""
        s, i0 = np.polyfit(self.p_raw[self.paper_tr], self.y[self.paper_tr], 1)
        r = np.r_[self.y - (i0 + s * self.p_raw), np.zeros(self.n - self.n_tr)]
        out = {}
        for d in lags:
            m = (self.D == d) & self.src[self.I] & self.src[self.J] & (self.I < self.J)
            out[d] = dict(r=float(np.corrcoef(r[self.I[m]], r[self.J[m]])[0, 1]), n=int(m.sum()))
        return out


def lag_only(d):
    return lambda D: (D == d).astype(float)


def kernel(h, maxd=2):
    return lambda D: np.where(D <= maxd, 0.5 ** (D / h), 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--perm", type=int, default=10)
    args = ap.parse_args()
    t0 = time.time()
    ctx = Ctx()
    y, folds, ids = ctx.y, ctx.folds, ctx.ids
    ref, diff = H.check_exact(ctx.p, y, folds, ids)
    base = H.crossfit(ctx.p, y, folds, ids)
    base["spearman"], base["auc_y>1"] = float(spearmanr(ctx.p, y)[0]), float(roc_auc_score(y > 1, ctx.p))
    print(f"v3c: score {base['score']:.4f} Q {base['Q']:.4f} R {base['R']:.4f} rho {base['spearman']:.4f} "
          f"auc {base['auc_y>1']:.4f} (crossfit_score {ref:.4f}, "
          f"|diff| {diff:.1e})  folds " + " ".join(f"{v:.4f}" for v in base["per_fold"]))
    b0, chk = H.v3c_boot_reference(ctx.p, y, folds, ids, args.boot) if args.boot else (None, None)
    if args.boot:
        print(f"v3c bootstrap mean {b0.mean():.4f} (eval_variants cache check: max |diff| {chk})")
    out = dict(v3c=base, v3c_boot_mean=None if b0 is None else float(b0.mean()), acf=ctx.acf(),
               coverage=ctx.coverage(), variants={}, controls={})
    print("residual ACF by distance: " + ", ".join(f"d{d} {v['r']:+.3f} (n {v['n']})" for d, v in out["acf"].items()))
    print("coverage (>= 1 labelled neighbour at d = 1): " + ", ".join(f"{k} {v:.3f}" for k, v in out["coverage"].items()))

    def run(name, wfuns, perm=None, do_boot=True, store=None):
        pred, coefs = ctx.corrected(wfuns, perm)
        ev = H.crossfit(pred, y, folds, ids)
        sel_v3c = [ctx.p[folds == k] > base["cuts"][k] for k in range(N_FOLDS)]
        sel_new = [pred[folds == k] > ev["cuts"][k] for k in range(N_FOLDS)]
        ev["switched_rows"] = int(sum((u != v).sum() for u, v in zip(sel_v3c, sel_new)))
        ev["coef_per_fold"] = coefs
        ev["spearman"], ev["auc_y>1"] = float(spearmanr(pred, y)[0]), float(roc_auc_score(y > 1, pred))
        ev["delta"] = ev["score"] - base["score"]
        ev["fold_delta"] = [u - v for u, v in zip(ev["per_fold"], base["per_fold"])]
        ev["folds_better"] = int(sum(d > 0 for d in ev["fold_delta"]))
        if do_boot and args.boot:
            ev["boot"] = H.paired(H.boot(pred, y, folds, ids, args.boot) - b0)
        bs = ev.get("boot")
        print(f"{name:<26} {ev['score']:.4f} Q {ev['Q']:.4f} R {ev['R']:.4f} d {ev['delta']:+.4f} "
              f"folds+ {ev['folds_better']}/5 fold d " + " ".join(f"{v:+.4f}" for v in ev["fold_delta"])
              + f"  w {np.round(np.mean(coefs, 0), 3).tolist()} switched {ev['switched_rows']}"
              + f"  rho {ev['spearman']:.4f} auc {ev['auc_y>1']:.4f}"
              + (f"  boot {bs['mean']:+.4f} +- {bs['sd']:.4f} win {bs['win']:.0%}" if bs else ""), flush=True)
        (store if store is not None else out["variants"])[name] = ev
        return ev

    print("\nvariants:")
    run("lag1", [lag_only(1)])
    run("lag12_fit", [lag_only(1), lag_only(2)])
    for h in KERNEL_HS:
        run(f"kernel_h{h:g}_d<=2", [kernel(h)])

    print("\ncontrols:")
    shuf = []
    for s in range(args.perm):
        perm = ctx.block_fold_perm(np.random.default_rng([SEED, 7, s]))
        assert (ctx.fold[perm] == ctx.fold).all() and (ctx.blk[perm] == ctx.blk).all()
        shuf.append(run(f"(a) lag1 shuffled #{s}", [lag_only(1)], perm, do_boot=(s == 0), store=out["controls"]))
    out["controls"]["(a) summary"] = dict(mean_delta=float(np.mean([e["delta"] for e in shuf])),
                                          min_delta=float(np.min([e["delta"] for e in shuf])),
                                          max_delta=float(np.max([e["delta"] for e in shuf])))
    print(f"(a) shuffled, {args.perm} perms: delta mean {out['controls']['(a) summary']['mean_delta']:+.4f} "
          f"range {out['controls']['(a) summary']['min_delta']:+.4f}..{out['controls']['(a) summary']['max_delta']:+.4f}")
    for s in (3, 4, 5):
        run(f"(b) shift d={s}", [lag_only(s)], store=out["controls"])

    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    f = EXPERIMENTS / "exp_context.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
