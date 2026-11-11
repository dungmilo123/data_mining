"""Experiment: covariate shift between train and test (venue / year / is_paper) and its effect on
the priority-0 cutoff and on the model comparison. Only test METADATA is used (no test labels,
no leaderboard information); all scores come from the cached OOF predictions in artifacts/oof/.

Importance weights: w(row) = P_test(cell) / P_train(cell), cells = venue x year bucket x is_paper
(sparse cells merged, see cells()); cells absent from test get weight 0; mean weight = 1.

"Test-mix" protocol = the cross-fit protocol of reading_priority.crossfit with weighted subsets:
  tuning      baseline.best_cutoff's objective (same grid of 71 unweighted quantiles, same seed,
              100 draws of 298 rows), but rows drawn with probability proportional to w;
  evaluation  the held-out fold is scored on 200 draws of 298 rows (rng SEED + k) with
              probability proportional to w.
Weighted draws are WITH replacement (a fold has fewer than 298 distinct rows left once the
zero-weight rows are gone, and sampling without replacement would flatten the weights). The row
"uniform, with replacement" is the control for that change alone.

Stages (results are checkpointed; each stage stops starting new work after --budget seconds):
  --shift   items 1-2: shift tables, weights, effective sample size, domain classifier
  --eval    items 3-5: v2 under the three protocols, model table, cutoff-share curve
            (artifacts/oof/tmp_shift_eval.json)
  --boot    item 6: paired bootstrap, test-mix-tuned vs standard-tuned cutoff, both scored on
            test-mix subsets (artifacts/oof/tmp_shift_boot.npy)   [--n-boot 100]
  --submit  item 7: artifacts/experiments/submission_v2_testmix.csv (never overwrites an existing file)
  --report  print the tables of --eval and --boot from the checkpoints

Usage:  uv run --frozen python experiments/exp_shift.py --shift | --eval | --boot | --submit | --report  [--budget 100]
"""
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
# As in experiments/exp_venue.py: keep torch out of memory (the embeddings are not needed here).
for _name, _attr in (("sentence_transformers", "SentenceTransformer"), ("reading_priority.device", "get_device")):
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        setattr(_m, _attr, None)
        sys.modules[_name] = _m
sys.path.insert(0, str(ROOT / "src"))
from reading_priority import crossfit as E  # noqa: E402
from reading_priority.data import EXPERIMENTS  # noqa: E402
from reading_priority.metric import score  # noqa: E402

B, SEED, OOF = E.B, E.SEED, E.OOF
DATA = ROOT / "datasets"
N = B.SPLIT_SIZE
BUCKETS = [(2016, 2018), (2019, 2021), (2022, 2023), (2024, 2026)]
MIN_TRAIN, MIN_TEST = 10, 3  # a cell below either count (and present in test) is merged
EVAL_F, BOOT_F = OOF / "tmp_shift_eval.json", OOF / "tmp_shift_boot.npy"
OUT = EXPERIMENTS / "submission_v2_testmix.csv"
V2_CSV = ROOT / "_submited_container" / "mse-ft-minilm_ensemble" / "mse-ft-minilm_ensemble.csv"
T0 = time.time()


def _arg(flag, default):
    return type(default)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


BUDGET = _arg("--budget", 100.0)


# ---------------------------------------------------------------- data and weights
def frames():
    cols = ["id", "venue", "year", "is_paper", "record_type", "paper_type"]
    tr = pd.read_csv(DATA / "train_enriched_reviewed_v3.csv", usecols=cols + ["Label"])
    te = pd.read_csv(DATA / "test_enriched_reviewed_v3.csv", usecols=cols)
    assert (tr["id"].astype(str).to_numpy() == np.load(OOF / "ids_train.npy")).all()
    assert (te["id"].astype(str).to_numpy() == np.load(OOF / "ids_test.npy")).all()
    assert (tr["Label"].to_numpy() == np.load(OOF / "y.npy")).all()
    for df in (tr, te):
        df["bucket"] = ""
        for lo, hi in BUCKETS:
            df.loc[df["year"].between(lo, hi), "bucket"] = f"{lo}-{str(hi)[2:]}"
        assert (df["bucket"] != "").all()
        df["paper_type"] = df["paper_type"].fillna("NA")
    return tr, te


def cells(tr, te, by="bucket"):
    """Cell label per row. Papers: venue x year bucket (or venue x year with by='year').
    Non-papers (90 train, 17 test rows) are too few for venue cells: one cell for all venues that
    occur in test, one per venue that does not. A paper cell that occurs in test but has
    < MIN_TRAIN train rows or < MIN_TEST test rows is merged into one 'rest' cell per venue.
    Cells with no test row are left alone: they get weight 0."""
    in_test = set(te["venue"])

    def raw(df):
        nonpaper = "nonpaper|" + df["venue"].where(~df["venue"].isin(in_test), "test venues")
        return np.where(df["is_paper"], df["venue"] + "|" + df[by].astype(str), nonpaper)

    def parent(c):
        return c if c.startswith("nonpaper") else c.split("|")[0] + "|rest"

    ctr, cte = pd.Series(raw(tr)), pd.Series(raw(te))
    ntr, nte = ctr.value_counts(), cte.value_counts()
    assert set(nte.index) <= set(ntr.index), "a test cell has no train rows"
    sparse = {c for c in nte.index if ntr[c] < MIN_TRAIN or nte[c] < MIN_TEST}
    return (ctr.map(lambda c: parent(c) if c in sparse else c).to_numpy(),
            cte.map(lambda c: parent(c) if c in sparse else c).to_numpy())


def weights(tr, te, by="bucket"):
    """Importance weight per train row (mean 1) and the per-cell table."""
    ctr, cte = cells(tr, te, by)
    ntr, nte = pd.Series(ctr).value_counts(), pd.Series(cte).value_counts()
    tab = pd.DataFrame({"n_train": ntr, "n_test": nte}).fillna(0).astype(int)
    tab["w"] = (tab["n_test"] / len(te)) / (tab["n_train"] / len(tr))
    w = tab["w"].reindex(ctr).to_numpy()
    assert abs(w.mean() - 1) < 1e-9
    return w, tab.sort_index()


def ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


def wshare(mask, w=None):
    return float(np.mean(mask)) if w is None else float((w * mask).sum() / w.sum())


def wquantile(x, q, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(int(np.searchsorted(cw, q)), len(x) - 1)])


# ---------------------------------------------------------------- weighted protocol
def draws(n, rng, n_draws, w):
    p = w / w.sum()
    return [rng.choice(n, N, replace=True, p=p) for _ in range(n_draws)]


def w_split_score(ids, pred, y, cutoff, rng, w, n_draws=100):
    """baseline.split_score with subsets drawn with probability proportional to w."""
    pri = B.to_priority(pred, cutoff)
    return np.mean([score(ids[s], pri[s], y[s]) for s in draws(len(ids), rng, n_draws, w)], axis=0)


def w_best_cutoff(ids, pred, y, seed, w):
    """baseline.best_cutoff with weighted subsets (same grid; the generator is re-seeded for
    every grid point there, i.e. every cutoff sees the same subsets, as here)."""
    grid = np.quantile(pred, np.linspace(0.0, 0.7, 71))
    dr = draws(len(ids), np.random.default_rng(seed), 100, w)
    vals = []
    for c in grid:
        pri = B.to_priority(pred, c)
        vals.append(np.mean([score(ids[s], pri[s], y[s])[0] for s in dr]))
    return float(grid[int(np.argmax(vals))])


def crossfit(pred, y, folds, ids, w_tune=None, w_eval=None):
    """Cross-fit CV. w_tune / w_eval = None -> the standard (unweighted) step of crossfit.crossfit_score."""
    rows, cuts, shares = [], [], []
    for k in np.unique(folds):
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        cut = (B.best_cutoff(ids[a], pred[a], y[a], SEED) if w_tune is None
               else w_best_cutoff(ids[a], pred[a], y[a], SEED, w_tune[a]))  # never sees fold k
        rng = np.random.default_rng(SEED + int(k))
        rows.append(B.split_score(ids[b], pred[b], y[b], cut, rng, n_draws=200) if w_eval is None
                    else w_split_score(ids[b], pred[b], y[b], cut, rng, w_eval[b], n_draws=200))
        cuts.append(cut)
        shares.append(wshare(pred[b] > cut, None if w_eval is None else w_eval[b]))
    m = np.mean(rows, axis=0)
    return dict(score=float(m[0]), Q=float(m[1]), R=float(m[2]), folds=[float(r[0]) for r in rows],
                cuts=cuts, share=float(np.mean(shares)))


def load():
    c = E.load_rank()  # OOF cache + calibrated ranking fine-tune 'ft_rank'
    c["oof"]["ridge_pervenue"] = np.load(OOF / "ridge_pervenue_oof.npy")
    tr, te = frames()
    c["tr"], c["te"] = tr, te
    c["w"], c["wtab"] = weights(tr, te, "bucket")
    c["w_year"], _ = weights(tr, te, "year")
    return c


# ---------------------------------------------------------------- items 1-2
def dist(tr, te, col):
    t = pd.DataFrame({"train_n": tr[col].value_counts(), "test_n": te[col].value_counts()}).fillna(0).astype(int)
    t["train_%"] = (100 * t["train_n"] / len(tr)).round(1)
    t["test_%"] = (100 * t["test_n"] / len(te)).round(1)
    return t.sort_index()


def domain_auc(tr, te, w, interaction):
    """5-fold CV AUC of a logistic regression train-vs-test; with w, train rows carry the
    importance weights in the fit and in the AUC (test rows weight 1)."""
    df = pd.concat([tr, te], ignore_index=True)
    cat = pd.DataFrame({"venue": df["venue"], "year": df["year"].astype(str), "is_paper": df["is_paper"].astype(str)})
    if interaction:
        cat["venue_year"] = cat["venue"] + "|" + cat["year"]
    X = OneHotEncoder(handle_unknown="ignore").fit_transform(cat).tocsr()
    d = np.r_[np.zeros(len(tr)), np.ones(len(te))]
    sw = np.ones(len(df)) if w is None else np.r_[w * len(tr) / w.sum(), np.ones(len(te))]
    p = np.zeros(len(df))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, d):
        p[b] = LogisticRegression(C=1.0, max_iter=2000).fit(X[a], d[a], sample_weight=sw[a]).predict_proba(X[b])[:, 1]
    keep = sw > 0
    return float(roc_auc_score(d[keep], p[keep], sample_weight=sw[keep]))


def label_line(name, y, w=None):
    w = np.ones(len(y)) if w is None else w
    return (f"  {name:<34} n={int((w > 0).sum()):5d}  share Label 1={(w * (y == 1)).sum() / w.sum():.3f}  "
            f"mean label={(w * y).sum() / w.sum():.3f}")


def shift():
    c = load()
    tr, te, y, w = c["tr"], c["te"], c["y"], c["w"]
    pd.set_option("display.width", 200)
    for col in ("venue", "year", "bucket", "is_paper", "record_type", "paper_type"):
        print(f"\n-- {col}: train vs test"), print(dist(tr, te, col).to_string())
    print("\n-- venue x year bucket: train n / test n")
    a, b = pd.crosstab(tr["venue"], tr["bucket"]), pd.crosstab(te["venue"], te["bucket"])
    print((a.astype(str) + " / " + b.reindex_like(a).fillna(0).astype(int).astype(str)).to_string())
    print("\n-- venue x year (test n; '.' = venue-year exists in train but not in test)")
    a, b = pd.crosstab(tr["venue"], tr["year"]), pd.crosstab(te["venue"], te["year"]).reindex_like(
        pd.crosstab(tr["venue"], tr["year"])).fillna(0).astype(int)
    print(b.astype(str).where(~((a > 0) & (b == 0)), ".").to_string())
    print("   train n:"), print(a.to_string())

    v2 = c["meta"]["weights"]["v2"]
    oof, pte = E.blend(c, v2), E.blend(c, v2, "test")
    cut = B.best_cutoff(c["ids_train"], oof, y, SEED)
    print(f"\n-- v2 per venue at the v2 cutoff {cut:.3f} (papers only for the mean prediction)")
    print(f"{'venue':<6} {'OOF mean':>8} {'OOF sel':>8} {'test mean':>9} {'test sel':>8} {'train L1':>8} {'mean lab':>8}")
    for v in sorted(tr["venue"].unique()) + ["ALL"]:
        m = (tr["venue"] == v).to_numpy() if v != "ALL" else np.ones(len(tr), bool)
        t = (te["venue"] == v).to_numpy() if v != "ALL" else np.ones(len(te), bool)
        mp, tp = m & c["is_paper_train"], t & c["is_paper_test"]
        tm = f"{pte[tp].mean():9.3f} {(pte[t] > cut).mean():8.1%}" if t.any() else f"{'-':>9} {'-':>8}"
        print(f"{v:<6} {oof[mp].mean():8.3f} {(oof[m] > cut).mean():8.1%} {tm} "
              f"{(y[m] == 1).mean():8.3f} {y[m].mean():8.3f}")
    print(f"OOF share selected under the test-mix weights: {wshare(oof > cut, w):.1%}  "
          f"(test: {(pte > cut).mean():.1%})")

    print("\n-- cells and weights (venue x year bucket x is_paper, after merging)")
    print(c["wtab"].round(3).to_string())
    print(f"weights: min={w.min():.3f} max={w.max():.3f}  zero-weight train rows={int((w == 0).sum())}  "
          f"effective sample size={ess(w):.0f} of {len(w)}")
    wy = c["w_year"]
    print(f"sensitivity (venue x single year cells): zero-weight rows={int((wy == 0).sum())}  "
          f"max={wy.max():.3f}  effective sample size={ess(wy):.0f}")

    print("\n-- train labels: region matching test vs the rest")
    print(label_line("all train", y))
    print(label_line("weight > 0 (cells present in test)", y[w > 0]))
    print(label_line("weight = 0 (cells absent from test)", y[w == 0]))
    for name, m in (("  iclp", tr["venue"] == "iclp"), ("  other zero-weight rows", (tr["venue"] != "iclp") & (w == 0))):
        if m.any():
            print(label_line(name, y[m.to_numpy()]))
    print(label_line("train reweighted to the test mix", y, w))
    print(label_line("  same, venue x year cells", y, wy))

    print("\n-- domain classifier (logistic regression train vs test, 5-fold CV AUC; 0.5 = no shift)")
    for inter in (False, True):
        feats = "venue, year, is_paper" + (" + venue x year" if inter else "")
        print(f"  {feats:<40} unweighted={domain_auc(tr, te, None, inter):.3f}  "
              f"bucket weights={domain_auc(tr, te, w, inter):.3f}  "
              f"venue x year weights={domain_auc(tr, te, wy, inter):.3f}", flush=True)


# ---------------------------------------------------------------- items 3-5
def jobs(c):
    """{row name: (section, function returning a result dict)}; evaluated in this order."""
    y, folds, ids, w, wy = c["y"], c["folds"], c["ids_train"], c["w"], c["w_year"]
    v1, v2 = dict(c["meta"]["weights"]["v1"]), dict(c["meta"]["weights"]["v2"])
    p2 = E.blend(c, v2)
    J = {
        "v2 standard (tune std, eval std)": (3, lambda: crossfit(p2, y, folds, ids)),
        "v2 tune std, eval test-mix": (3, lambda: crossfit(p2, y, folds, ids, None, w)),
        "v2 tune test-mix, eval test-mix": (3, lambda: crossfit(p2, y, folds, ids, w, w)),
        "control: v2 uniform, with replacement": (3, lambda: crossfit(p2, y, folds, ids, np.ones(len(y)), np.ones(len(y)))),
        "sens. venue x year: tune std": (3, lambda: crossfit(p2, y, folds, ids, None, wy)),
        "sens. venue x year: tune test-mix": (3, lambda: crossfit(p2, y, folds, ids, wy, wy)),
    }
    models = {n: {n: 1.0} for n in c["meta"]["components"]}
    models.update({"v1": v1, "v2": v2,
                   "v2 ft->ft_rank 2.5": {**v1, "ft_rank": 2.5},
                   "v2 + ridge_pervenue 1.0": {**v2, "ridge_pervenue": 1.0},
                   "v2 ft=1.5": {**v2, "ft": 1.5}, "v2 ft=4.0": {**v2, "ft": 4.0}})
    for n, wts in models.items():
        p = E.blend(c, wts)
        if n != "v2":
            J[f"std | {n}"] = (4, lambda p=p: crossfit(p, y, folds, ids))
            J[f"mix | {n}"] = (4, lambda p=p: crossfit(p, y, folds, ids, w, w))
    J["curve"] = (5, lambda: curve(c, p2))
    return J


def curve(c, p):
    """Score vs share selected on the full OOF blend: test-mix (weighted share, weighted subsets)
    next to the standard curve of experiments/eval_rank.py --cutoff."""
    y, ids, w = c["y"], c["ids_train"], c["w"]
    rows = []
    for share in np.arange(0.50, 0.801, 0.02):
        cw, cs = wquantile(p, 1 - share, w), np.quantile(p, 1 - share)
        m = w_split_score(ids, p, y, cw, np.random.default_rng(SEED), w, n_draws=200)
        s = B.split_score(ids, p, y, cs, np.random.default_rng(SEED), n_draws=200)
        rows.append([float(share), wshare(p > cw, w), *map(float, m), float((p > cs).mean()), *map(float, s)])
    cw, cs = w_best_cutoff(ids, p, y, SEED, w), B.best_cutoff(ids, p, y, SEED)
    return dict(rows=rows, cut_mix=cw, cut_std=cs,
                mix_share_at_cut_mix=wshare(p > cw, w), mix_share_at_cut_std=wshare(p > cs, w),
                std_share_at_cut_mix=float((p > cw).mean()), std_share_at_cut_std=float((p > cs).mean()))


def evaluate():
    c = load()
    res = json.loads(EVAL_F.read_text()) if EVAL_F.exists() else {}
    J = jobs(c)
    for n, (item, fn) in J.items():
        if n in res:
            continue
        if time.time() - T0 > BUDGET:
            print(f"budget reached ({len(res)}/{len(J)} rows done); rerun --eval to continue")
            return
        res[n] = {"item": item, **fn()}
        EVAL_F.write_text(json.dumps(res, indent=1))
    print(f"eval complete: {len(res)} rows ({time.time() - T0:.0f}s this call)")


def row(n, r):
    return (f"{n:<40} {r['score']:6.4f} {r['Q']:6.4f} {r['R']:6.4f} {r['share']:6.1%}  "
            + " ".join(f"{x:.4f}" for x in r["folds"]) + "  cuts " + " ".join(f"{x:.3f}" for x in r["cuts"]))


def report():
    res = json.loads(EVAL_F.read_text())
    head = f"{'row':<40} {'score':>6} {'Q':>6} {'R':>6} {'share':>6}  per-fold scores, per-fold cutoffs"
    print("== item 3: v2 (share = mean share of held-out rows selected, weighted like the evaluation)")
    print(head)
    for n, r in res.items():
        if r["item"] == 3:
            print(row(n, r))
    print("\n== item 4: models; 'mix' = test-mix tuned and evaluated, 'std' = standard protocol")
    print(head)
    v2 = {"std | v2": res.get("v2 standard (tune std, eval std)"), "mix | v2": res.get("v2 tune test-mix, eval test-mix")}
    for pre in ("mix", "std"):
        rows = {n: r for n, r in {**v2, **res}.items() if r and n.startswith(pre + " |")}
        for n, r in rows.items():
            print(row(n, r))
    if "curve" in res:
        cv = res["curve"]
        print("\n== item 5: v2 score vs share selected, full OOF blend (200 subsets of 298)")
        print(f"{'target':>6} | {'mix shr':>7} {'score':>7} {'Q':>7} {'R':>7} | {'std shr':>7} {'score':>7} {'Q':>7} {'R':>7}")
        for t, ws, m, mq, mr, ss, s, sq, sr in cv["rows"]:
            print(f"{t:6.0%} | {ws:7.1%} {m:7.4f} {mq:7.4f} {mr:7.4f} | {ss:7.1%} {s:7.4f} {sq:7.4f} {sr:7.4f}")
        print(f"full-OOF cutoff: test-mix tuned {cv['cut_mix']:.3f} (selects {cv['mix_share_at_cut_mix']:.1%} of "
              f"the weighted rows, {cv['std_share_at_cut_mix']:.1%} unweighted); standard {cv['cut_std']:.3f} "
              f"({cv['mix_share_at_cut_std']:.1%} weighted, {cv['std_share_at_cut_std']:.1%} unweighted)")
    if BOOT_F.exists():
        boot_summary()


# ---------------------------------------------------------------- item 6
def boot():
    """Rows resampled with replacement within each fold, generator seeded with (SEED, i), as in
    experiments/eval_rank.py noise(). On every resample both cutoffs are re-tuned on the other folds and
    both are scored on the SAME test-mix subsets of the held-out fold."""
    c = load()
    y, folds, ids, w = c["y"], c["folds"], c["ids_train"], c["w"]
    p = E.blend(c, c["meta"]["weights"]["v2"])
    n_boot = _arg("--n-boot", 100)
    rows = np.load(BOOT_F).tolist() if BOOT_F.exists() else []
    while len(rows) < n_boot and time.time() - T0 < BUDGET:
        rng = np.random.default_rng([SEED, len(rows)])
        idx = np.concatenate([rng.choice(np.where(folds == k)[0], int((folds == k).sum()), replace=True)
                              for k in np.unique(folds)])
        idx.sort()
        std = crossfit(p[idx], y[idx], folds[idx], ids[idx], None, w[idx])
        mix = crossfit(p[idx], y[idx], folds[idx], ids[idx], w[idx], w[idx])
        rows.append([std["score"], mix["score"], std["share"], mix["share"]])
        np.save(BOOT_F, np.array(rows))
    print(f"bootstrap: {len(rows)}/{n_boot} resamples done ({time.time() - T0:.0f}s this call)")
    boot_summary()


def boot_summary():
    r = np.load(BOOT_F)
    if len(r) < 2:
        return
    d = r[:, 1] - r[:, 0]
    print(f"\n== item 6: paired bootstrap, v2, both arms scored on test-mix subsets (n={len(r)})")
    print(f"  standard-tuned cutoff: mean={r[:, 0].mean():.4f} sd={r[:, 0].std(ddof=1):.4f}  share={r[:, 2].mean():.1%}")
    print(f"  test-mix-tuned cutoff: mean={r[:, 1].mean():.4f} sd={r[:, 1].std(ddof=1):.4f}  share={r[:, 3].mean():.1%}")
    print(f"  paired diff (test-mix - standard): mean={d.mean():+.4f}  sd={d.std(ddof=1):.4f}  "
          f"wins {(d > 0).mean():.1%} (ties {(d == 0).mean():.1%})")


# ---------------------------------------------------------------- item 7
def check(sub, test_ids):
    assert list(sub.columns) == ["id", "priority"]
    assert len(sub) == len(test_ids) == 596 and sub["id"].is_unique and set(sub["id"]) == set(test_ids)
    pri = sub["priority"].to_numpy()
    assert np.isfinite(pri).all() and (pri >= 0).all() and (pri <= 10).all()
    pos = pri[pri > 0]
    assert len(np.unique(pos)) == len(pos), "positive priorities are not distinct"


def submit():
    c = load()
    y, ids, w = c["y"], c["ids_train"], c["w"]
    v2 = c["meta"]["weights"]["v2"]
    oof, pred = E.blend(c, v2), E.blend(c, v2, "test")
    cut_std, cut_mix = B.best_cutoff(ids, oof, y, SEED), w_best_cutoff(ids, oof, y, SEED, w)
    print(f"full-OOF cutoff: standard {cut_std:.4f} (test share {(pred > cut_std).mean():.1%})   "
          f"test-mix {cut_mix:.4f} (test share {(pred > cut_mix).mean():.1%})")
    if cut_mix == cut_std:
        print("the cutoffs are identical: no file written")
        return
    test_ids = pd.read_csv(DATA / "test.csv")["id"]
    sub = pd.DataFrame({"id": c["te"]["id"], "priority": B.to_priority(pred, cut_mix).round(6)})
    check(sub, test_ids)
    ref = pd.read_csv(V2_CSV).set_index("id")["priority"].reindex(sub["id"]).to_numpy()
    p = sub["priority"].to_numpy()
    a, b = p > 0, ref > 0
    assert ((pred > cut_std) == b).all(), "the cache does not rebuild the positives of the v2 container CSV"
    both = a & b
    assert (np.argsort(-p[both], kind="stable") == np.argsort(-ref[both], kind="stable")).all(), "order differs from v2"
    assert (a <= b).all() or (b <= a).all()  # same ranking, another cutoff: one set contains the other
    print(f"positives={int(a.sum())} ({a.mean():.1%}; v2 container CSV: {int(b.sum())}, {b.mean():.1%})  "
          f"jaccard={(a & b).sum() / (a | b).sum():.4f}  only here={int((a & ~b).sum())}  only in v2={int((b & ~a).sum())}  "
          f"order of the common positives identical")
    if OUT.exists():
        same = pd.read_csv(OUT).equals(pd.read_csv(pd.io.common.StringIO(sub.to_csv(index=False))))
        print(f"{OUT} already exists (identical to this build: {same}); not overwritten")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT, index=False)
    print(f"-> {OUT}")


if __name__ == "__main__":
    for flag, fn in (("--shift", shift), ("--eval", evaluate), ("--boot", boot), ("--submit", submit),
                     ("--report", report)):
        if flag in sys.argv:
            fn()
