"""Label-noise ceiling: how well could ANY title-based model score on these labels? (train labels only)

Sections
  1 repeated titles: label agreement inside groups of rows with the same normalised title
    (norm_title: unicode NFKC -> lower-case -> every run of non-word characters [\\W_]+ -> one space -> strip),
    vs venue-matched random pairs and vs (label, v3c OOF prediction) on the same rows.
  2 near-duplicates: each paper row's nearest train paper neighbour (cosine of a cached title embedding),
    label agreement per similarity bin, linear extrapolation to similarity 1.
  3 implied ceiling: (a) attenuation bound sqrt(r) of the label-label correlation of same-title pairs;
    (b) simulation under a latent-Gaussian ordinal model whose same-title latent correlation rho is the
    polychoric correlation estimated in 1 / 2, scored with crossfit.crossfit_score (baseline.best_cutoff,
    298-row splits) exactly like the project.
  4 v3c and v3c + Qwen3-4B QLoRA next to the ceiling.
  5 structure left in the v3c OOF residual (year, venue, title length, is_paper, id position, lag-1).

All predictions are the cached out-of-fold ones in artifacts/oof/ (v3c = experiments/eval_variants.py --ref v3c).
Writes artifacts/experiments/noise_ceiling.json (numbers only).

Usage:  uv run --frozen python experiments/noise_ceiling.py [--reps 8] [--boot 2000] [--emb bge-large-en-v1.5]
"""
import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
from scipy.stats import beta, multivariate_normal, norm, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reading_priority import crossfit as E  # noqa: E402
from reading_priority.data import ARTIFACTS, EXPERIMENTS, load_train  # noqa: E402

SEED = E.SEED
V3C = [("ft_rank", 2.5 / 3), ("ft_rank_s100", 2.5 / 3), ("ft_rank_bges", 2.5 / 3)]
QLORA = "ft_llm_q4b_qlora16"
BINS = [(0.95, 1.01), (0.90, 0.95), (0.85, 0.90), (0.80, 0.85), (0.75, 0.80), (-1.0, 0.75)]
RHO_GRID = np.round(np.arange(-0.2, 0.9951, 0.005), 3)
OUT = {}


def norm_title(t):
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", str(t)).lower()).strip()


def corr(f, a, b):
    return float(f(a, b)[0]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")


def pair_stats(a, b):
    """Unordered label pairs (a[i], b[i]); correlations on the symmetrised pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    x, z = np.r_[a, b], np.r_[b, a]
    return dict(n=len(a), exact=float(np.mean(a == b)), mad=float(np.mean(np.abs(a - b))),
                bin=float(np.mean((a > 1) == (b > 1))), spearman=corr(spearmanr, x, z), pearson=corr(pearsonr, x, z))


def fmt(s, keys=("exact", "mad", "bin", "spearman", "pearson")):
    return " ".join(f"{s[k]:7.3f}" for k in keys)


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if len(v) else (np.nan, np.nan)


def to_int_labels(p, y):
    """Map predictions to 1-5 by rank so that they have the label marginal of y (quantile matching)."""
    out = np.empty(len(p))
    out[np.argsort(p, kind="stable")] = np.sort(y)
    return out


# ---------- polychoric correlation with thresholds fixed to the paper-row label marginal ----------
def cell_probs(thr):
    """P[g, a, b] = P(label1 = a+1, label2 = b+1) under a bivariate normal with corr RHO_GRID[g]."""
    t = np.r_[-np.inf, thr, np.inf]
    P = np.empty((len(RHO_GRID), 5, 5))
    for g, r in enumerate(RHO_GRID):
        mvn = multivariate_normal([0, 0], [[1, r], [r, 1]])

        def F(x, z):
            if x == -np.inf or z == -np.inf:
                return 0.0
            if x == np.inf:
                return norm.cdf(z)
            if z == np.inf:
                return norm.cdf(x)
            return mvn.cdf([x, z])
        Fm = np.array([[F(t[i], t[j]) for j in range(6)] for i in range(6)])
        P[g] = Fm[1:, 1:] - Fm[:-1, 1:] - Fm[1:, :-1] + Fm[:-1, :-1]
    return np.log(np.clip(P, 1e-300, None))


def polychoric(a, b, logP):
    """Pseudo-ML latent correlation of symmetrised integer pairs (grid search on RHO_GRID)."""
    cnt = np.zeros((5, 5))
    np.add.at(cnt, (np.asarray(a, int) - 1, np.asarray(b, int) - 1), 1)
    cnt = cnt + cnt.T
    return float(RHO_GRID[int(np.argmax((logP * cnt).sum(axis=(1, 2))))])


# ---------- simulation ----------
def sim_world(rho, rng, y_real, paper, thr):
    """Latent model on paper rows: S ~ N(0,1) is everything the title determines, Z = sqrt(rho) S + sqrt(1-rho) e,
    label = cut(Z, thr); a second, independent label of the same title ("twin") uses fresh e. Non-paper rows keep
    their real labels and are pushed to the bottom (as baseline.combine does)."""
    n = len(y_real)
    S = rng.standard_normal(n)
    lab = lambda: np.searchsorted(thr, np.sqrt(rho) * S + np.sqrt(1 - rho) * rng.standard_normal(n)) + 1
    y, twin = np.where(paper, lab(), y_real), np.where(paper, lab(), 1)
    oracle = np.where(paper, S, S - 10)
    return y, oracle, np.where(paper, twin.astype(float), -10.0), S


def score_sim(pred, y, ids):
    folds = E.fold_index(E.make_folds(np.zeros(len(y)), y), len(y))
    s, q, r, _ = E.crossfit_score(pred, y, folds, ids)
    return s, q, r, spearmanr(pred, y)[0], roc_auc_score(y > 1, pred)


def matched_tau(rho, target, y_real, paper, thr, n_rep=20):
    """Noise SD tau such that pred = S + tau * eta has Spearman `target` with the simulated label."""
    rng = np.random.default_rng([SEED, 999])
    worlds = [sim_world(rho, rng, y_real, paper, thr) for _ in range(n_rep)]
    eta = [rng.standard_normal(len(y_real)) for _ in range(n_rep)]

    def sp(tau):
        return np.mean([spearmanr(np.where(paper, w[3] + tau * e, w[3] - 10), w[0])[0] for w, e in zip(worlds, eta)])
    if sp(0.0) < target:
        return None
    lo, hi = 0.0, 5.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sp(mid) > target else (lo, mid)
    return (lo + hi) / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reps", type=int, default=8, help="simulated worlds per configuration")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--perm", type=int, default=2000, help="permutations in section 5")
    ap.add_argument("--emb", default="bge-large-en-v1.5", help="cached title embedding for section 2")
    ap.add_argument("--emb2", default="e5-large-v2", help="cross-check embedding for section 2 ('' = off)")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    tr = load_train()
    c = E.load_rank()
    for n in ("ft_rank_s100", "ft_rank_bges", QLORA):
        c["oof"][n] = E.calibrate_oof(np.load(E.OOF / f"{n}_oof.npy"), c["y"], c["folds"])
    y, ids, folds = c["y"].astype(int), c["ids_train"], c["folds"]
    paper = c["is_paper_train"].astype(bool)
    assert (tr.id.astype(str).values == ids).all() and (tr.Label.values == y).all()
    w_v3c = dict(c["meta"]["weights"]["v1"])
    w_v3c.update({n: w for n, w in V3C})
    p_v3c = E.blend(c, w_v3c)
    p_raw = np.where(paper, p_v3c, p_v3c + 10)  # weighted mean before the non-paper push
    p_int = np.where(paper, 0, 1).astype(float)
    p_int[paper] = to_int_labels(p_raw[paper], y[paper])
    thr = norm.ppf(np.cumsum(np.bincount(y[paper], minlength=6)[1:6])[:4] / paper.sum())
    logP = cell_probs(thr)

    # ---------------- 1 repeated titles ----------------
    print(f"== 1 repeated titles (norm_title: NFKC, lower, [\\W_]+ -> ' ') ==")
    nt = tr.title.map(norm_title).values
    vy_all = tr.venue.astype(str).values + "/" + tr.year.astype(str).values
    groups = {}
    for i, t in enumerate(nt):
        groups.setdefault(t, []).append(i)
    dup = [np.array(g) for g in groups.values() if len(g) >= 2]
    front = [g for g in dup if not paper[g].any()]
    pap = [g for g in dup if paper[g].all()]
    print(f"groups with >=2 rows: {len(dup)} ({sum(map(len, dup))} rows); front matter: {len(front)} group(s), "
          f"{sum(map(len, front))} rows, record_type {sorted(set(tr.record_type.values[np.concatenate(front)]))}, "
          f"labels {sorted(set(y[np.concatenate(front)]))}; mixed: {len(dup) - len(front) - len(pap)}")
    print("paper duplicate groups (ids venue/year label):")
    for g in pap:
        print("   " + " | ".join(f"{ids[i]} {tr.venue[i]}/{tr.year[i]} y={y[i]} pred={p_raw[i]:.2f}" for i in g)
              + f"  [{nt[g[0]][:50]}]")
    same_vy = sum(len({(tr.venue[i], tr.year[i]) for i in g}) == 1 for g in pap)
    print(f"   same venue+year: {same_vy}/{len(pap)}")
    gp = [np.array([(g[i], g[j]) for i in range(len(g)) for j in range(i + 1, len(g))]) for g in pap]
    allp = np.concatenate(gp)
    s_dup = pair_stats(y[allp[:, 0]], y[allp[:, 1]])
    boots = []
    for _ in range(args.boot):
        pp = np.concatenate([gp[k] for k in rng.integers(0, len(gp), len(gp))])
        boots.append(pair_stats(y[pp[:, 0]], y[pp[:, 1]]))
    k_bin = int(round(s_dup["bin"] * s_dup["n"]))
    cp = (beta.ppf(0.025, k_bin, s_dup["n"] - k_bin + 1) if k_bin else 0.0,
          beta.ppf(0.975, k_bin + 1, s_dup["n"] - k_bin) if k_bin < s_dup["n"] else 1.0)
    # venue-matched random pairs: population value and the distribution for len(allp) pairs
    by_venue = {v: np.where(paper & (tr.venue.values == v))[0] for v in tr.venue.unique()}
    a_r = np.repeat(np.where(paper)[0], 20)
    b_r = np.array([rng.choice(by_venue[tr.venue[i]]) for i in a_r])
    keep = a_r != b_r
    s_rand = pair_stats(y[a_r[keep]], y[b_r[keep]])
    rb = []
    for _ in range(args.boot):
        bb = np.array([rng.choice(by_venue[tr.venue[i]]) for i in allp[:, 0]])
        rb.append(pair_stats(y[allp[:, 0]], y[bb]))
    rows_d = np.unique(allp)
    s_mod_dup = pair_stats(y[rows_d], p_int[rows_d])
    s_mod_dup.update(spearman=corr(spearmanr, y[rows_d], p_raw[rows_d]), pearson=corr(pearsonr, y[rows_d], p_raw[rows_d]))
    s_mod_all = pair_stats(y[paper], p_int[paper])
    s_mod_all.update(spearman=corr(spearmanr, y[paper], p_raw[paper]), pearson=corr(pearsonr, y[paper], p_raw[paper]))
    rho_dup = polychoric(y[allp[:, 0]], y[allp[:, 1]], logP)
    rho_dup_b = [polychoric(y[pp[:, 0]], y[pp[:, 1]], logP) for pp in
                 (np.concatenate([gp[k] for k in rng.integers(0, len(gp), len(gp))]) for _ in range(args.boot))]
    print(f"{'pairs':<34} {'n':>4} {'exact':>7} {'|d|':>7} {'agr>1':>7} {'spear':>7} {'pears':>7}")
    print(f"{'same title (papers)':<34} {s_dup['n']:4d} {fmt(s_dup)}")
    print(f"{'  95% CI, bootstrap over groups':<34} {'':4} " + " ".join(
        f"{ci([b[k] for b in boots])[0]:.2f}-{ci([b[k] for b in boots])[1]:.2f}" for k in ("exact", "mad", "bin", "spearman", "pearson")))
    print(f"{'  agr>1 Clopper-Pearson 95%':<34} {'':4} {cp[0]:.2f}-{cp[1]:.2f}")
    print(f"{'venue-matched random (population)':<34} {s_rand['n']:4d} {fmt(s_rand)}")
    print(f"{'  95% range for n random pairs':<34} {'':4} " + " ".join(
        f"{ci([b[k] for b in rb])[0]:.2f}-{ci([b[k] for b in rb])[1]:.2f}" for k in ("exact", "mad", "bin", "spearman", "pearson")))
    print(f"{'(label, v3c) same rows':<34} {s_mod_dup['n']:4d} {fmt(s_mod_dup)}")
    print(f"{'(label, v3c) all paper rows':<34} {s_mod_all['n']:4d} {fmt(s_mod_all)}")
    print("   v3c rows: exact/|d|/agr>1 use the prediction mapped to 1-5 by rank (paper-label marginal); "
          "spear/pears use the raw prediction")
    print(f"polychoric latent rho of same-title pairs: {rho_dup:.3f}, bootstrap 95% CI {ci(rho_dup_b)[0]:.3f}-{ci(rho_dup_b)[1]:.3f}")
    OUT["s1"] = dict(n_groups=len(dup), n_front=len(front), n_paper_groups=len(pap), same_title=s_dup,
                     random=s_rand, v3c_same_rows=s_mod_dup, v3c_papers=s_mod_all, bin_cp=cp,
                     rho_dup=rho_dup, rho_dup_ci=ci(rho_dup_b))

    # ---------------- 2 near-duplicates ----------------
    def nn_section(model):
        emb = np.load(ARTIFACTS / f"emb_{model}_title.npy")[:len(y)]
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        pi = np.where(paper)[0]
        S = emb[pi] @ emb[pi].T
        np.fill_diagonal(S, -2)
        nn = S.argmax(1)
        pairs = {}
        for a, b in zip(pi, pi[nn]):
            key = (min(a, b), max(a, b))
            pairs[key] = float(emb[a] @ emb[b])
        P = np.array(list(pairs))
        sim = np.array(list(pairs.values()))
        ident = nt[P[:, 0]] == nt[P[:, 1]]
        xblk = vy_all[P[:, 0]] != vy_all[P[:, 1]]  # pair from different venue-years (no shared labelling session)

        def bin_stats(Pb, sb, keep):
            rr = []
            for lo, hi in BINS:
                m = (sb >= lo) & (sb < hi) & keep
                st = pair_stats(y[Pb[m, 0]], y[Pb[m, 1]])
                st.update(lo=lo, hi=hi, sim=float(sb[m].mean()) if m.any() else np.nan,
                          rho=polychoric(y[Pb[m, 0]], y[Pb[m, 1]], logP))
                rr.append(st)
            return rr
        res, res_x = bin_stats(P, sim, ~ident), bin_stats(P, sim, ~ident & xblk)
        for st, sx in zip(res, res_x):
            st.update(n_xblk=sx["n"], pearson_xblk=sx["pearson"], rho_xblk=sx["rho"])
        fit_bins = [k for k, (lo, _) in enumerate(BINS) if lo >= 0.75]

        def extrap(rr, key):  # bins with < 10 pairs are left out of the fit
            ks = [k for k in fit_bins if rr[k]["n"] >= 10 and np.isfinite(rr[k][key])]
            x = np.array([rr[k]["sim"] for k in ks])
            v = np.array([rr[k][key] for k in ks])
            w = np.array([rr[k]["n"] for k in ks], float)
            b1, b0 = np.polyfit(x, v, 1, w=np.sqrt(w))
            return float(b0 + b1)
        ex = {k: extrap(res, k) for k in ("bin", "pearson", "spearman", "rho")}
        ex["rho95"] = res[0]["rho"]  # polychoric of the >= 0.95 bin itself (no extrapolation)
        ex.update(pearson_xblk=extrap(res_x, "pearson"), rho_xblk=extrap(res_x, "rho"))
        exb = {k: [] for k in ex}
        for _ in range(args.boot // 4):
            ib = rng.integers(0, len(P), len(P))
            rr = bin_stats(P[ib], sim[ib], ~ident[ib])
            rx = bin_stats(P[ib], sim[ib], ~ident[ib] & xblk[ib])
            for k in exb:
                exb[k].append(rr[0]["rho"] if k == "rho95" else extrap(rx, k[:-5]) if k.endswith("_xblk")
                              else extrap(rr, k))
        return res, ex, {k: ci(v) for k, v in exb.items()}, int(ident.sum()), P, emb

    print(f"\n== 2 nearest train paper neighbour by title cosine ({args.emb}; unordered pairs, identical titles excluded) ==")
    res, ex, exci, n_ident, P_nn, emb_nn = nn_section(args.emb)
    print(f"{'cos bin':<12} {'n':>5} {'meancos':>7} {'exact':>7} {'|d|':>7} {'agr>1':>7} {'spear':>7} {'pears':>7} {'polych':>7}"
          f" | other venue-year: {'n':>4} {'pears':>6} {'polych':>6}")
    for st in res:
        print(f"{max(st['lo'], 0):.2f}-{min(st['hi'], 1):.2f}    {st['n']:5d} {st['sim']:7.3f} {fmt(st)} {st['rho']:7.3f}"
              f" | {'':17} {st['n_xblk']:4d} {st['pearson_xblk']:6.3f} {st['rho_xblk']:6.3f}")
    print(f"linear fit over bins >= 0.75 (weights sqrt n), value at cos = 1 (rho95: polychoric of the >= 0.95 bin, "
          f"not extrapolated) [bootstrap 95% CI over pairs]: "
          + ", ".join(f"{k} {ex[k]:.3f} [{exci[k][0]:.3f}, {exci[k][1]:.3f}]" for k in ex))
    OUT["s2"] = dict(emb=args.emb, bins=res, extrap=ex, extrap_ci=exci, n_identical_pairs=n_ident)
    if args.emb2:
        _, ex2, exci2, *_ = nn_section(args.emb2)
        print(f"cross-check {args.emb2}: " + ", ".join(f"{k} {ex2[k]:.3f} [{exci2[k][0]:.3f}, {exci2[k][1]:.3f}]" for k in ex2))
        OUT["s2"].update(emb2=args.emb2, extrap2=ex2, extrap2_ci=exci2)

    # ---------------- 4 (computed first: the real reference points) ----------------
    real = {}

    def real_row(label, p):
        s, q, r, _ = E.crossfit_score(p, y, folds, ids)
        real[label] = dict(score=s, Q=q, R=r, spearman=float(spearmanr(p, y)[0]), auc=float(roc_auc_score(y > 1, p)))
    real_row("v3c", p_v3c)
    best = max((1.25, 2.5, 5.0), key=lambda w: spearmanr(E.blend(c, {**w_v3c, QLORA: w}), y)[0])
    real_row(f"v3c+q4b_qlora@{best:g}", E.blend(c, {**w_v3c, QLORA: best}))

    # ---------------- 3 implied ceiling ----------------
    print("\n== 3 implied ceiling ==")
    r_dup, r_nn = s_dup["pearson"], ex["pearson"]
    print("(a) attenuation: if rows sharing a title are exchangeable given the title (labels independent given it),")
    print("    corr(y1, y2) = Var(E[y|title]) / Var(y), so the best title-only Pearson is sqrt(corr(y1, y2)):")
    print(f"    same-title pairs r={r_dup:.3f} -> {np.sqrt(max(r_dup, 0)):.3f} [CI {np.sqrt(max(ci([b['pearson'] for b in boots])[0], 0)):.3f}-"
          f"{np.sqrt(max(ci([b['pearson'] for b in boots])[1], 0)):.3f}];  NN-extrapolated r={r_nn:.3f} -> {np.sqrt(max(r_nn, 0)):.3f} "
          f"[CI {np.sqrt(max(exci['pearson'][0], 0)):.3f}-{np.sqrt(max(exci['pearson'][1], 0)):.3f}];  v3c Pearson (papers) {s_mod_all['pearson']:.3f}")
    print(f"(b) simulation: latent-Gaussian ordinal model, thresholds = paper-label marginal, same-title latent corr rho;")
    print(f"    {args.reps} worlds each, crossfit_score on new stratified folds; oracle = latent title score S; twin = 2nd label")
    rhos = {"rho_nn": ex["rho"], "rho_nn_lo": exci["rho"][0], "rho_nn_hi": exci["rho"][1], "rho_nn95": ex["rho95"],
            "rho_dup": rho_dup, "rho_dup_lo": ci(rho_dup_b)[0]}
    grid = [(f"{r:.1f}", r) for r in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)] + [(k, float(np.clip(v, 0.01, 1.0))) for k, v in rhos.items()]
    print(f"{'rho':<16} {'pred':<8} {'score':>13} {'Q':>6} {'R':>6} {'spear':>6} {'auc>1':>6}")
    sim_rows = []
    for label, r in grid:
        preds = ["oracle"] + (["twin", "v3c-like"] if label.startswith("rho_") and not label.endswith(("lo", "hi")) else [])
        tau = matched_tau(r, real["v3c"]["spearman"], y, paper, thr) if "v3c-like" in preds else None
        for pk in preds:
            if pk == "v3c-like" and tau is None:
                print(f"{label}={r:.3f}  v3c-like  n/a (oracle Spearman below v3c's)")
                continue
            vals = []
            for k in range(args.reps):
                g = np.random.default_rng([SEED, k, int(round(r * 1000))])
                ys, orc, twin, S = sim_world(r, g, y, paper, thr)
                pr = {"oracle": orc, "twin": twin,
                      "v3c-like": np.where(paper, S + (tau or 0) * g.standard_normal(len(y)), S - 10)}[pk]
                vals.append(score_sim(pr, ys, ids))
            v = np.array(vals)
            m, sd = v.mean(0), v.std(0, ddof=1) if len(v) > 1 else np.zeros(5)
            sim_rows.append(dict(rho_label=label, rho=r, pred=pk, score=m[0], score_sd=sd[0], Q=m[1], R=m[2],
                                 spearman=m[3], auc=m[4], tau=tau if pk == "v3c-like" else None))
            print(f"{label + '=' + format(r, '.3f'):<16} {pk:<8} {m[0]:.4f}+-{sd[0]:.3f} {m[1]:6.3f} {m[2]:6.3f} {m[3]:6.3f} {m[4]:6.3f}", flush=True)
    OUT["s3"] = dict(attenuation_dup=float(np.sqrt(max(r_dup, 0))), attenuation_nn=float(np.sqrt(max(r_nn, 0))), sim=sim_rows)

    print("\n== 4 where we are (real cross-fit, seed-0 folds) ==")
    for k, v in real.items():
        print(f"   {k:<22} score {v['score']:.4f} (Q {v['Q']:.4f}, R {v['R']:.4f})  spearman {v['spearman']:.4f}  auc>1 {v['auc']:.4f}")
    print("   (q4b weight picked by Spearman on the same rows from {1.25, 2.5, 5}: optimistic)")
    OUT["s4"] = real

    # ---------------- 5 residual structure ----------------
    print("\n== 5 v3c OOF residual structure (papers; resid = y - (a + b * blend), a, b by least squares on papers) ==")
    b1, b0 = np.polyfit(p_raw[paper], y[paper], 1)
    res_all = y - (b0 + b1 * p_raw)
    pr_ = np.where(paper)[0]
    r = res_all[pr_]
    venue, year = tr.venue.values[pr_], tr.year.values[pr_].astype(int)
    idn = tr.id.values[pr_].astype(int)
    vy = np.array([f"{v}/{t}" for v, t in zip(venue, year)])
    tlen = tr.title.str.len().values[pr_]
    nwords = tr.title.str.split().str.len().values[pr_]
    relpos = np.empty(len(pr_))
    for g in np.unique(vy):
        m = np.where(vy == g)[0]
        relpos[m[np.argsort(idn[m])]] = np.linspace(0, 1, len(m)) if len(m) > 1 else 0.5

    def eta2(v, lab):
        tot = ((v - v.mean()) ** 2).sum()
        return sum(len(v[lab == g]) * (v[lab == g].mean() - v.mean()) ** 2 for g in np.unique(lab)) / tot

    def perm_p(stat, obs, n):
        null = np.array([stat(rng.permutation(r)) for _ in range(n)])
        return float((1 + (null >= obs).sum()) / (n + 1)), float(null.mean())
    rows5 = {}
    for name, x in (("year", year), ("title length (chars)", tlen), ("title words", nwords), ("id (global order)", idn),
                    ("relative position in venue-year", relpos)):
        s = spearmanr(r, x)[0]
        p_ = perm_p(lambda rr, x=x: abs(spearmanr(rr, x)[0]), abs(s), 500)[0]
        rows5[name] = (float(s), p_)
        print(f"   spearman(resid, {name:<32}) {s:+.3f}  perm p={p_:.3f}")
    sp_ip = spearmanr(res_all, paper)[0]
    print(f"   spearman(resid, is_paper) over all rows {sp_ip:+.3f} (non-papers are also pushed below every paper in v3c)")
    for name, lab in (("venue", venue), ("venue-year", vy)):
        e2 = eta2(r, lab)
        p_, nm = perm_p(lambda rr, lab=lab: eta2(rr, lab), e2, args.perm // 4)
        rows5[f"eta2 {name}"] = (float(e2), p_)
        print(f"   eta^2(resid ~ {name:<10}) {e2:.4f}  (permutation null mean {nm:.4f}, p={p_:.3f}, {len(np.unique(lab))} groups)")
    # lag-1 within venue-year, in id order (consecutive train paper rows; test rows may sit between them)
    order = np.lexsort((idn, vy))
    ro, go, io = r[order], vy[order], idn[order]
    same = go[:-1] == go[1:]
    adj = same & (io[1:] - io[:-1] == 1)

    def lag1(v, m=same):
        return np.corrcoef(v[:-1][m], v[1:][m])[0, 1]
    obs, obs_adj = lag1(ro), lag1(ro, adj)
    yo = y[pr_][order].astype(float)
    po = p_raw[pr_][order]
    starts = np.r_[0, np.where(~same)[0] + 1, len(ro)]
    null, null_adj = [], []
    for _ in range(args.perm):
        q = ro.copy()
        for s0, s1 in zip(starts[:-1], starts[1:]):
            q[s0:s1] = rng.permutation(q[s0:s1])
        null.append(lag1(q))
        null_adj.append(lag1(q, adj))
    null, null_adj = np.array(null), np.array(null_adj)
    p_lag = float((1 + (null >= obs).sum()) / (len(null) + 1))
    p_adj = float((1 + (null_adj >= obs_adj).sum()) / (len(null_adj) + 1))
    # mean residual of the previous and next train paper row in the same block
    prev =np.r_[np.nan, np.where(same, ro[:-1], np.nan)]
    nxt = np.r_[np.where(same, ro[1:], np.nan), np.nan]
    nb = np.nanmean(np.c_[prev, nxt], axis=1)
    okn = np.isfinite(nb)
    print(f"   lag-1 within venue-year (id order): resid r={obs:+.3f} (n={same.sum()} pairs; within-block permutation null "
          f"{null.mean():+.3f} +- {null.std():.3f}, p={p_lag:.4f}); id gap 1 only: {obs_adj:+.3f} (n={adj.sum()}, p={p_adj:.4f})")
    print(f"   for comparison lag-1 of label {lag1(yo):+.3f}, of prediction {lag1(po):+.3f}; "
          f"spearman(resid, mean resid of the 2 id-neighbours) {spearmanr(ro[okn], nb[okn])[0]:+.3f}")
    rows5.update(lag1=(float(obs), p_lag), lag1_adj=(float(obs_adj), p_adj), lag1_label=float(lag1(yo)),
                 lag1_pred=float(lag1(po)), lag1_null_mean=float(null.mean()), lag1_null_sd=float(null.std()))
    # topic or context? residual correlation of adjacent pairs by their title cosine, and of title-NN pairs that
    # cannot share a labelling session (different venue-year)
    ro_rows = pr_[order]  # train row index of each position in the id-ordered paper arrays
    cos_adj = np.einsum("ij,ij->i", emb_nn[ro_rows[:-1]], emb_nn[ro_rows[1:]])
    tert = np.quantile(cos_adj[same], [1 / 3, 2 / 3])
    parts = []
    for lo, hi in ((-1, tert[0]), (tert[0], tert[1]), (tert[1], 2)):
        m = same & (cos_adj >= lo) & (cos_adj < hi)
        parts.append(f"cos {max(lo, 0):.2f}-{min(hi, 1):.2f}: {lag1(ro, m):+.3f} (n={m.sum()})")
    print("   lag-1 resid by title cosine tertile of the adjacent pair: " + "; ".join(parts))
    rows5["lag1_by_cos_tertile"] = parts
    a_, b_ = P_nn[:, 0], P_nn[:, 1]
    adjset = {(min(ro_rows[i], ro_rows[i + 1]), max(ro_rows[i], ro_rows[i + 1])) for i in np.where(same)[0]}
    blk = tr.venue.astype(str).values + "/" + tr.year.astype(str).values
    for name, m in (("all", np.ones(len(a_), bool)), ("different venue-year", blk[a_] != blk[b_]),
                    ("same venue-year, not id-adjacent", (blk[a_] == blk[b_]) &
                     np.array([(x, z) not in adjset for x, z in zip(a_, b_)]))):
        rr = np.corrcoef(res_all[a_][m], res_all[b_][m])[0, 1]
        rows5[f"nn_resid_corr {name}"] = (float(rr), int(m.sum()))
        print(f"   resid corr of title-NN pairs ({args.emb}), {name:<33}: {rr:+.3f} (n={m.sum()})")
    # how much is the id-neighbour residual worth? v3c + slope * (mean resid of the 2 id-neighbours), slope fitted
    # per fold on the other folds (diagnostic only; neighbours' residuals use their labels, which are train labels)
    nb_row = np.zeros(len(y))
    nb_row[ro_rows[okn]] = nb[okn]
    has = np.zeros(len(y), bool)
    has[ro_rows[okn]] = True
    p_nb = p_v3c.copy()
    for k in np.unique(folds):
        a, b = (folds != k) & has, (folds == k) & has
        slope = np.polyfit(nb_row[a], res_all[a], 1)[0]
        p_nb[b] = p_v3c[b] + slope * nb_row[b]
    s, q, r_, _ = E.crossfit_score(p_nb, y, folds, ids)
    rows5["v3c_plus_neighbour_resid"] = dict(score=s, Q=q, R=r_, spearman=float(spearmanr(p_nb, y)[0]),
                                             auc=float(roc_auc_score(y > 1, p_nb)))
    print(f"   v3c + slope * neighbour resid (slope per fold from other folds): score {s:.4f} (Q {q:.4f}, R {r_:.4f}) "
          f"spearman {rows5['v3c_plus_neighbour_resid']['spearman']:.4f} auc>1 {rows5['v3c_plus_neighbour_resid']['auc']:.4f} "
          f"vs v3c {real['v3c']['score']:.4f}/{real['v3c']['spearman']:.4f}/{real['v3c']['auc']:.4f}")
    OUT["s5"] = rows5

    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    (EXPERIMENTS / "noise_ceiling.json").write_text(json.dumps(OUT, indent=1, default=float))
    print(f"\nwrote {EXPERIMENTS / 'noise_ceiling.json'}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
