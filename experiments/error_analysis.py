"""Error analysis of the v2 OOF blend (train rows only; no test labels, no model fitting).

Sections: 1 per-group performance, 2 label-noise ceiling (duplicates / near-duplicates),
3 residual structure along the id order, 4 error cases, 5 class view, 6 component disagreement.

Usage:  uv run --frozen python experiments/error_analysis.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reading_priority.crossfit import load_cache  # noqa: E402
from reading_priority.data import ARTIFACTS  # noqa: E402

SEED = 42
pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_colwidth", 90)


def auc(yb, p):
    yb = np.asarray(yb)
    return roc_auc_score(yb, p) if 0 < yb.sum() < len(yb) else np.nan


def rho(a, b):
    return spearmanr(a, b)[0] if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else np.nan


def group_table(df, key, min_n=15):
    rows = []
    for g, d in df.groupby(key, dropna=False, observed=True):
        if len(d) < min_n:
            continue
        rows.append(dict(group=g, n=len(d), pos=(d.y > 1).mean(), auc=auc(d.y > 1, d.rank_pred),
                         rho=rho(d.rank_pred, d.y), y=d.y.mean(), pred=d.pred.mean(), resid=d.resid.mean(),
                         sel=d.selected.mean()))
    t = pd.DataFrame(rows).set_index("group").round(3)
    t["flag"] = np.where((t.resid.abs() > 0.2) & (t.n >= 40), "RESID", "")
    return t


def h(s):
    print("\n" + "=" * 100 + "\n" + s + "\n" + "=" * 100)


def lag_corr(r, groups, lag, demean):
    """Correlation of r[i] with r[i+lag] over pairs in the same group (arrays already sorted)."""
    r = np.asarray(r, float)
    if demean:
        r = r - pd.Series(r).groupby(groups).transform("mean").values
    ok = groups[:-lag] == groups[lag:]
    return np.corrcoef(r[:-lag][ok], r[lag:][ok])[0, 1], int(ok.sum())


def main():
    c = load_cache()
    w = c["meta"]["weights"]["v2"]
    raw = sum(v * c["oof"][k] for k, v in w.items()) / sum(w.values())
    is_paper = c["is_paper_train"].astype(bool)
    rank_pred = np.where(is_paper, raw, raw - 10)  # = crossfit.blend(c, w)

    df = pd.read_csv(ROOT / "datasets" / "train_enriched_reviewed_v3.csv")
    assert (df.id.astype(str).values == c["ids_train"].astype(str)).all() and (df.Label.values == c["y"]).all()
    df["y"], df["pred"], df["rank_pred"] = c["y"], raw, rank_pred
    df["resid"] = df.y - df.pred
    df["pct"] = rankdata(rank_pred) / len(df)  # 1 = top
    df["selected"] = df.pct > 0.35
    df["yb"] = df.y > 1
    df["ybin"] = pd.cut(df.year, [2015, 2018, 2021, 2026], labels=["2016-18", "2019-21", "2022-26"])
    df["vy"] = df.venue + " " + df.ybin.astype(str)
    df["ntok"] = df.title.str.split().str.len()
    df["len_q"] = pd.qcut(df.ntok, 4, duplicates="drop").astype(str)
    df["paper_type"] = df.paper_type.fillna("NaN")
    for k in w:
        df["c_" + k] = c["oof"][k]

    h("0. OVERALL")
    print(f"n={len(df)}  AUC(>1)={auc(df.yb, df.rank_pred):.4f}  rho={rho(df.rank_pred, df.y):.4f}  "
          f"mean y={df.y.mean():.3f} mean pred={df.pred.mean():.3f}  papers only AUC="
          f"{auc(df.yb[is_paper], df.pred[is_paper]):.4f} rho={rho(df.pred[is_paper], df.y[is_paper]):.4f}")

    h("1. PER-GROUP (auc = Label>1 within group; resid = label - raw blend; sel = share ranked above bottom 35%)")
    for key in ["venue", "ybin", "year", "vy", "paper_type", "record_type", "is_paper", "len_q",
                "enrichment_status", "needs_review"]:
        print(f"\n-- by {key}")
        print(group_table(df, key).to_string())
    pp = df[is_paper]
    print("\n-- papers only: resid by venue x year (n>=15)")
    t = pp.groupby(["venue", "year"]).agg(n=("y", "size"), y=("y", "mean"), resid=("resid", "mean"),
                                         pos=("yb", "mean")).round(2)
    print(t[t.n >= 15].resid.unstack().to_string())
    print("\n-- papers only: mean label by venue x year")
    print(t[t.n >= 15].y.unstack().to_string())

    h("2. LABEL NOISE")
    norm = df.title.str.lower().map(lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s)).strip())
    df["norm"] = norm
    for name, d in [("all rows", df), ("papers only", pp.assign(norm=norm[is_paper]))]:
        g = d.groupby("norm").filter(lambda x: len(x) > 1).groupby("norm")
        pairs = []
        for _, x in g:
            ys = x.y.values
            for i in range(len(ys)):
                for j in range(i + 1, len(ys)):
                    pairs.append((abs(ys[i] - ys[j]), (ys[i] > 1) != (ys[j] > 1), ys[i], ys[j]))
        pr = np.array(pairs, float)
        ng = g.ngroups
        print(f"(a) exact duplicates [{name}]: groups={ng} rows={sum(len(x) for _, x in g)} pairs={len(pr)}  "
              f"groups with differing labels={np.mean([x.y.nunique() > 1 for _, x in g]):.3f}  "
              f"pair mean|dy|={pr[:, 0].mean():.3f}  pair binary disagree={pr[:, 1].mean():.3f}  "
              f"groups binary-mixed={np.mean([x.yb.nunique() > 1 for _, x in g]):.3f}")
        if name == "papers only":
            print("    same venue in dup group:", np.mean([x.venue.nunique() == 1 for _, x in g]).round(3),
                  " same year:", np.mean([x.year.nunique() == 1 for _, x in g]).round(3))
            print(pd.DataFrame([(k[:70], list(x.venue), list(x.year), list(x.y)) for k, x in g][:15],
                               columns=["title", "venue", "year", "labels"]).to_string())

    emb = np.load(ARTIFACTS / "emb_bge-large-en-v1.5_title.npy")[: len(df)].astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    S = emb @ emb.T
    np.fill_diagonal(S, -1)
    pidx = np.where(is_paper)[0]
    Sp = S[np.ix_(pidx, pidx)]
    nn = Sp.argmax(1)
    sim = Sp.max(1)
    yp, ybp = pp.y.values, pp.yb.values
    predp = pp.pred.values
    bins = pd.cut(sim, [-1, 0.8, 0.85, 0.9, 0.95, 1.01], labels=["<0.8", "0.8-0.85", "0.85-0.9", "0.9-0.95", ">0.95"])
    # chance agreement for reference: independent pairs
    pi = ybp.mean()
    print(f"\n(b) nearest other train paper (bge-large title cosine), papers only n={len(pp)}; "
          f"chance binary agreement={pi * pi + (1 - pi) ** 2:.3f}, chance mean|dy|="
          f"{np.abs(yp[:, None] - yp[None, :]).mean():.3f}")
    nb = pd.DataFrame(dict(bin=bins, agree=ybp == ybp[nn], dy=np.abs(yp - yp[nn]),
                           model_agree=(pp.pct.values > 0.35) == ybp, nn_exact=norm[is_paper].values == norm[is_paper].values[nn]))
    print(nb.groupby("bin", observed=False).agg(n=("agree", "size"), bin_agree=("agree", "mean"), mean_abs_dy=("dy", "mean"),
                                 v2_bin_acc=("model_agree", "mean"), exact_dup=("nn_exact", "mean")).round(3).to_string())
    # 1-NN label as a "predictor": AUC of neighbour label for own binary label, by bin
    for lab in [">0.95", "0.9-0.95", "0.85-0.9"]:
        m = (bins == lab)
        print(f"    bin {lab}: AUC of neighbour's label for own Label>1 = {auc(ybp[m], yp[nn][m]):.3f}; "
              f"v2 AUC on same rows = {auc(ybp[m], predp[m]):.3f}; rho(nn label, own label)={rho(yp[nn][m], yp[m]):.3f}")
    # noise-ceiling arithmetic from the >0.95 bin (treat a near-identical title as a second draw of the label)
    for lab in [">0.95", "0.9-0.95"]:
        m = np.asarray(bins == lab)
        d = 1 - (ybp[m] == ybp[nn][m]).mean()
        e = (1 - np.sqrt(max(0, 1 - 2 * d))) / 2  # symmetric flip rate with 2e(1-e)=d
        # perfect knowledge of the clean class scored against noisy labels -> AUC = 1 - e (balanced flip noise)
        print(f"    bin {lab}: binary disagreement d={d:.3f} -> symmetric flip rate e={e:.3f} -> "
              f"AUC ceiling of a clean-class oracle ~ {1 - e:.3f}")
    # Simulation: k-NN soft target as proxy for p(Label>1 | title); AUC of true p against a fresh Bernoulli draw
    k = 10
    top = np.argsort(-Sp, axis=1)[:, :k]
    p_hat = ybp[top].mean(1)
    rng = np.random.default_rng(SEED)
    sims = [auc(rng.random(len(p_hat)) < p_hat, p_hat) for _ in range(50)]
    print(f"    reference: if P(Label>1) were exactly the 10-NN label share (a smooth-label world), the oracle AUC "
          f"would be {np.mean(sims):.3f}; LOO 10-NN share itself has AUC {auc(ybp, p_hat):.3f}")
    del S, Sp

    h("3. RESIDUAL STRUCTURE ALONG ID ORDER (papers only; residual = label - raw v2 blend)")
    for order_name, key in [("id as number", pp.id.values), ("id as text", pp.id.astype(str).values)]:
        o = np.argsort(key, kind="stable")
        d = pp.iloc[o]
        r, yv, pv = d.resid.values, d.y.values.astype(float), d.pred.values
        one = np.zeros(len(d), int)
        vyr = (d.venue + d.year.astype(str)).values
        print(f"\n-- sorted by {order_name}")
        for lag in (1, 2):
            a = lag_corr(r, one, lag, False)[0]
            b, n = lag_corr(r, vyr, lag, False)
            cc = lag_corr(r, vyr, lag, True)[0]
            ly = lag_corr(yv, vyr, lag, True)[0]
            lp = lag_corr(pv, vyr, lag, True)[0]
            print(f"   lag-{lag}: resid overall={a:.3f} | within venue-year (pairs={n}) raw={b:.3f} demeaned={cc:.3f} "
                  f"| for reference demeaned: label={ly:.3f} pred={lp:.3f}")
        if order_name == "id as number":
            idv = d.id.values
            for k in (2, 4):
                for scope in ("any", "same venue-year"):
                    nm = np.full(len(d), np.nan)
                    ny = np.full(len(d), np.nan)
                    for i in range(len(d)):
                        lo, hi = max(0, i - 6), min(len(d), i + 7)
                        cand = [j for j in range(lo, hi) if j != i and (scope == "any" or vyr[j] == vyr[i])]
                        cand = sorted(cand, key=lambda j: (abs(idv[j] - idv[i]), j))[:k]
                        if len(cand) == k:
                            nm[i], ny[i] = r[cand].mean(), yv[cand].mean()
                    m = ~np.isnan(nm)
                    rd = r - pd.Series(r).groupby(vyr).transform("mean").values
                    # partial: does neighbour residual predict the binary label beyond the prediction?
                    z = rankdata(pv[m]) / m.sum()
                    add = [auc(yv[m] > 1, z + a * rankdata(nm[m]) / m.sum()) for a in (0, 0.1, 0.2, 0.4)]
                    print(f"   neighbour-resid mean k={k} ({scope}, n={m.sum()}): spearman with own resid={rho(nm[m], r[m]):.3f}; "
                          f"with own venue-year-demeaned resid={rho(nm[m], rd[m]):.3f}; AUC(>1) of rank(pred)+a*rank(nbr resid) "
                          f"a=0/.1/.2/.4: " + "/".join(f"{x:.4f}" for x in add))
            # venue-year mean residual (leave-one-out) as a context signal
            gs = pd.Series(r).groupby(vyr)
            loo = (gs.transform("sum").values - r) / (gs.transform("count").values - 1)
            print(f"   leave-one-out venue-year mean residual: spearman with own resid={rho(loo, r):.3f}; "
                  f"std of venue-year mean resid={pd.Series(r).groupby(vyr).mean().std():.3f}")
            # position within the venue-year block (table of contents position)
            pos = pd.Series(idv).groupby(vyr).rank(pct=True).values
            print(f"   position within venue-year (pct): spearman with resid={rho(pos, r):.3f}, with label={rho(pos, yv):.3f}")
            dfp = pd.DataFrame(dict(pos=pd.cut(pos, [0, .1, .25, .5, .75, .9, 1]), r=r, y=yv))
            print(dfp.groupby("pos", observed=False).agg(n=("r", "size"), resid=("r", "mean"), y=("y", "mean")).round(3).T.to_string())

    h("4. ERROR CASES (FN: Label>1 in bottom 35% of v2 ranking; FP: Label 1 in top 40%)")
    fn = df[(df.y > 1) & (df.pct <= 0.35)]
    fp = df[(df.y == 1) & (df.pct > 0.60)]
    tp = df[(df.y > 1) & (df.pct > 0.35)]
    tn = df[(df.y == 1) & (df.pct <= 0.60)]
    print(f"FN={len(fn)} of {int((df.y > 1).sum())} positives ({len(fn) / (df.y > 1).sum():.3f});  "
          f"FP={len(fp)} of {int((df.y == 1).sum())} negatives ({len(fp) / (df.y == 1).sum():.3f})")
    print("FN label distribution:", fn.y.value_counts().sort_index().to_dict(),
          " all positives:", df[df.y > 1].y.value_counts().sort_index().to_dict())
    for key in ["venue", "ybin", "paper_type", "vy"]:
        t = pd.DataFrame({"base": df[key].value_counts(normalize=True),
                          "pos_base": df[df.y > 1][key].value_counts(normalize=True),
                          "FN": fn[key].value_counts(normalize=True),
                          "FN_rate": fn[key].value_counts() / df[df.y > 1][key].value_counts(),
                          "neg_base": df[df.y == 1][key].value_counts(normalize=True),
                          "FP": fp[key].value_counts(normalize=True),
                          "FP_rate": fp[key].value_counts() / df[df.y == 1][key].value_counts(),
                          "n": df[key].value_counts()}).fillna(0).round(3)
        print(f"\n-- by {key}\n{t.to_string()}")
    cv = CountVectorizer(lowercase=True, ngram_range=(1, 2), binary=True, stop_words="english",
                         token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b")
    X = cv.fit_transform(df.title)
    vocab = np.array(cv.get_feature_names_out())
    for name, err, ok in [("FN vs TP (words that make v2 miss relevant papers)", fn, tp),
                          ("FP vs TN (words that make v2 over-rate rating-1 papers)", fp, tn)]:
        ce = np.asarray(X[err.index.values].sum(0)).ravel()
        co = np.asarray(X[ok.index.values].sum(0)).ravel()
        ratio = ((ce + 0.5) / (len(err) + 1)) / ((co + 0.5) / (len(ok) + 1))
        m = ce >= 8
        o = np.argsort(-ratio[m])[:25]
        print(f"\n-- {name}: term (err count/{len(err)}, ok count/{len(ok)}, ratio)")
        print("; ".join(f"{vocab[m][i]} ({ce[m][i]},{co[m][i]},{ratio[m][i]:.1f})" for i in o))
    cols = ["title", "venue", "year", "y", "pred", "pct"]
    print("\n-- 12 largest FN (papers only; highest label, lowest prediction)")
    print(fn[fn.is_paper].sort_values("resid", ascending=False)[cols].head(12).round(2).to_string(index=False))
    print(f"   (FN that are non-papers pushed down: {int((~fn.is_paper).sum())})")
    print("\n-- 12 largest FP (Label 1, highest prediction)")
    print(fp.sort_values("pred", ascending=False)[cols].head(12).round(2).to_string(index=False))

    h("5. CLASS VIEW")
    q = pd.qcut(df.pct, 5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"])
    print(pd.crosstab(df.y, q).to_string())
    print("\nrow-normalised:\n" + pd.crosstab(df.y, q, normalize="index").round(3).to_string())
    print("\nmean v2 percentile / raw pred / share selected (pct>0.35) by label:")
    print(df.groupby("y").agg(n=("pct", "size"), pct=("pct", "mean"), pred=("pred", "mean"), selected=("selected", "mean")).round(3).to_string())
    for t in (1, 2, 3, 4):
        print(f"AUC Label>{t}: {auc(df.y > t, df.rank_pred):.4f}", end="   ")
    print()
    for a in (2, 3, 4, 5):
        m = df.y.isin([1, a])
        print(f"AUC 1 vs {a}: {auc(df.y[m] > 1, df.rank_pred[m]):.4f}", end="   ")
    m = df.y.isin([1, 4, 5])
    print(f"AUC 1 vs 4-5: {auc(df.y[m] > 1, df.rank_pred[m]):.4f}")
    for a, b in ((2, 3), (3, 4), (4, 5), (2, 5)):
        m = df.y.isin([a, b])
        print(f"AUC {a} vs {b}: {auc(df.y[m] == b, df.rank_pred[m]):.4f}", end="   ")
    print(f"\nshare of FN with Label 2: {(fn.y == 2).mean():.3f} (Label 2 share of positives: {(df.y[df.y > 1] == 2).mean():.3f}); "
          f"FN rate by label: " + ", ".join(f"{k}:{(fn.y == k).sum() / (df.y == k).sum():.3f}" for k in (2, 3, 4, 5)))
    gain_lost = ((fn.y - 1) / 4).sum() / ((df.y[df.y > 1] - 1) / 4).sum()
    print(f"share of total gain (y-1)/4 sitting in the FN set: {gain_lost:.3f}")

    h("6. COMPONENT DISAGREEMENT (papers only; std of the five components' rank percentiles)")
    comps = list(w)
    P = np.column_stack([rankdata(pp["c_" + k]) / len(pp) for k in comps])
    sd = P.std(1)
    bl = rankdata(pp.pred) / len(pp)
    ypct = rankdata(pp.y) / len(pp)
    dq = pd.qcut(sd, [0, .5, .8, .9, 1], labels=["low 50%", "50-80%", "80-90%", "top 10%"])
    rows = []
    for g in dq.categories:
        m = np.asarray(dq == g)
        row = dict(group=g, n=m.sum(), sd=sd[m].mean(), pos=pp.yb.values[m].mean(),
                   blend_abs_resid=np.abs(pp.resid.values[m]).mean(),
                   blend_rank_err=np.abs(bl[m] - ypct[m]).mean(),
                   blend_auc=auc(pp.yb.values[m], pp.pred.values[m]), blend_rho=rho(pp.pred.values[m], pp.y.values[m]))
        for k in comps:
            row[f"auc_{k}"] = auc(pp.yb.values[m], pp["c_" + k].values[m])
        v1 = sum(c["meta"]["weights"]["v1"][k] * pp["c_" + k].values for k in c["meta"]["weights"]["v1"])
        row["auc_v1"] = auc(pp.yb.values[m], v1[m])
        row["auc_eqrank"] = auc(pp.yb.values[m], P[m].mean(1))
        rows.append(row)
    print(pd.DataFrame(rows).set_index("group").round(3).T.to_string())
    print("\ncomponent rank correlation (papers):")
    print(pd.DataFrame(P, columns=comps).corr(method="spearman").round(3).to_string())
    # where ft and the classical ensemble disagree most: who is right?
    v1r = rankdata(v1) / len(pp)
    ftr = P[:, comps.index("ft")]
    diff = ftr - v1r
    for name, m in [("ft >> v1 (top 10% of ft-v1 rank gap)", diff >= np.quantile(diff, 0.9)),
                    ("ft << v1 (bottom 10%)", diff <= np.quantile(diff, 0.1)),
                    ("middle 80%", (diff > np.quantile(diff, 0.1)) & (diff < np.quantile(diff, 0.9)))]:
        print(f"{name}: n={m.sum()} pos rate={pp.yb.values[m].mean():.3f} mean label={pp.y.values[m].mean():.3f} "
              f"mean v2 pct={bl[m].mean():.3f} mean ft pct={ftr[m].mean():.3f} mean v1 pct={v1r[m].mean():.3f} "
              f"AUC ft={auc(pp.yb.values[m], ftr[m]):.3f} v1={auc(pp.yb.values[m], v1r[m]):.3f} v2={auc(pp.yb.values[m], bl[m]):.3f}")


if __name__ == "__main__":
    main()
