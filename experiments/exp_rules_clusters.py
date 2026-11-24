"""Course methods v3c does not use yet: frequent itemsets / class association rules and clustering, as extra
members on top of v3c. Offline research: writes no submission and changes no container. No LLM is used.

Items per paper: lower-case title words (alphanumeric, length >= 3, not an sklearn English stop word, "-" splits
words) plus "venue=<venue>". Everything label-dependent is fitted on the training rows of each fold only (OOF on the
seed-0 5 folds, artifacts/oof/folds.npy); the test member is fitted on all train rows.

Members (hyperparameters fixed before any score was seen):
    rules_cba    Apriori (itemsets of size 1-3, support count >= MIN_COUNT in the training rows) -> class association
                 rules "itemset -> y>1" with m-estimate confidence (m = M toward the prior). CBA-style score: mean
                 smoothed confidence of the TOP_RULES matching rules with the highest confidence; prior if none.
    rules_ridge  Ridge(alpha 4) on 0/1 indicators of the frequent itemsets of size 2-3 (word pairs / triples and
                 word+venue: the interactions a unigram TF-IDF cannot express), mined per fold as above.
    kmeans_te    KMeans(k = K, n_init 10, random_state 0) on the L2-normalised all-MiniLM-L6-v2 title embeddings of
                 all 3,090 rows (label-free); cluster target encoding = m-estimate mean rating of the cluster's
                 training rows (m = M). Other k are reported as a sensitivity check only.

Reports per member: Spearman, AUC(y>1), partial Spearman given the v3c OOF blend; v3c + member at --weights with
the exact cross-fit (v3c_harness), per-fold deltas; paired 100-resample bootstrap vs v3c for the --top members
by partial Spearman (Bonferroni over the blends bootstrapped). Also prints the strongest rules (all train rows).

Usage: DM_THREADS=2 uv run --frozen python experiments/exp_rules_clusters.py [--boot 100] [--top 2]
"""
import argparse
import re
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reading_priority import crossfit as E  # noqa: E402
from reading_priority.data import ARTIFACTS  # noqa: E402
import v3c_harness as H  # noqa: E402
from exp_emb import partial_spearman  # noqa: E402

MIN_COUNT, MAX_LEN, M, TOP_RULES, K = 15, 3, 10.0, 3, 32
K_SENS = (8, 16, 64, 128)
EMB = Path(ARTIFACTS) / "emb_all-MiniLM-L6-v2_title.npy"


def load_rows(c):
    d = pd.concat([pd.read_csv(ROOT / "datasets" / "train.csv"), pd.read_csv(ROOT / "datasets" / "test.csv")])
    ids = np.concatenate([c["ids_train"], c["ids_test"]]).astype(int)
    assert (d.id.astype(int).to_numpy() == ids).all(), "dataset order != cached id order (embedding rows)"
    return d.title.fillna("").astype(str).tolist(), d.venue.fillna("").astype(str).tolist()


def items_of(title, venue):
    words = re.findall(r"[a-z0-9]+", title.lower().replace("-", " "))
    return frozenset([w for w in words if len(w) >= 3 and w not in ENGLISH_STOP_WORDS] + [f"venue={venue}"])


def apriori(rows, min_count=MIN_COUNT, max_len=MAX_LEN):
    """Frequent itemsets (as sorted tuples) of size 1..max_len with support count >= min_count."""
    freq = {}
    cnt = Counter(i for r in rows for i in r)
    level = {(i,): n for i, n in cnt.items() if n >= min_count}
    freq.update(level)
    for size in range(2, max_len + 1):
        items = {i for s in level for i in s}
        cnt = Counter()
        for r in rows:
            cand = sorted(i for i in r if i in items)
            for s in combinations(cand, size):
                if all(sub in level for sub in combinations(s, size - 1)):  # Apriori pruning
                    cnt[s] += 1
        level = {s: n for s, n in cnt.items() if n >= min_count}
        if not level:
            break
        freq.update(level)
    return freq


def match_matrix(rows, itemsets):
    """0/1 sparse matrix rows x itemsets."""
    idx = {s: j for j, s in enumerate(itemsets)}
    by_first = {}
    for s in itemsets:
        by_first.setdefault(s[0], []).append(s)
    r_i, c_i = [], []
    for i, r in enumerate(rows):
        for it in r:
            for s in by_first.get(it, ()):
                if all(x in r for x in s[1:]):
                    r_i.append(i)
                    c_i.append(idx[s])
    return sparse.csr_matrix((np.ones(len(r_i)), (r_i, c_i)), shape=(len(rows), len(itemsets)))


def fit_rules(rows_tr, y_tr):
    itemsets = sorted(apriori(rows_tr), key=lambda s: (len(s), s))
    X = match_matrix(rows_tr, itemsets)
    pos = (y_tr > 1).astype(float)
    prior = pos.mean()
    n = np.asarray(X.sum(0)).ravel()
    conf = (X.T @ pos + M * prior) / (n + M)  # m-estimate confidence of itemset -> y>1
    return itemsets, conf, prior, n


def cba_score(rows, itemsets, conf, prior):
    X = match_matrix(rows, itemsets).tolil()
    out = np.full(len(rows), prior)
    for i, cols in enumerate(X.rows):
        if cols:
            out[i] = np.sort(conf[cols])[-TOP_RULES:].mean()
    return out


def target_encode(lab, y, tr_mask):
    prior = y[tr_mask].mean()
    s = pd.DataFrame({"c": lab[: len(y)][tr_mask], "y": y[tr_mask]}).groupby("c")["y"].agg(["sum", "count"])
    te = (s["sum"] + M * prior) / (s["count"] + M)
    return pd.Series(lab).map(te).fillna(prior).to_numpy()


def members_oof_test(rows, y, folds, emb):
    n_tr = len(y)
    out = {}
    # association rules
    cba, rdg = np.empty(n_tr), np.empty(n_tr)
    for k in [*np.unique(folds), "test"]:
        tr = folds != k if k != "test" else np.ones(n_tr, bool)
        ev = np.where(folds == k)[0] if k != "test" else np.arange(n_tr, len(rows))
        rtr = [rows[i] for i in np.where(tr)[0]]
        rev = [rows[i] for i in ev]
        itemsets, conf, prior, _ = fit_rules(rtr, y[tr])
        p_cba = cba_score(rev, itemsets, conf, prior)
        multi = [s for s in itemsets if len(s) >= 2]
        m = Ridge(alpha=4.0).fit(match_matrix(rtr, multi), y[tr])
        p_rdg = m.predict(match_matrix(rev, multi))
        if k == "test":
            out["rules_cba"], out["rules_ridge"] = (cba, p_cba), (rdg, p_rdg)
            print(f"  rules on all train: {len(itemsets)} frequent itemsets "
                  f"({sum(len(s) == 1 for s in itemsets)}/{sum(len(s) == 2 for s in itemsets)}/"
                  f"{sum(len(s) == 3 for s in itemsets)} of size 1/2/3)", flush=True)
        else:
            cba[ev], rdg[ev] = p_cba, p_rdg
    # clustering
    Z = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    for kk in (K, *K_SENS):
        lab = KMeans(n_clusters=kk, n_init=10, random_state=0).fit_predict(Z)  # label-free, all rows
        oof = np.empty(n_tr)
        for f in np.unique(folds):
            oof[folds == f] = target_encode(lab, y, folds != f)[:n_tr][folds == f]
        te = target_encode(lab, y, np.ones(n_tr, bool))[n_tr:]
        out[f"kmeans_te{'' if kk == K else f'_k{kk}'}"] = (oof, te)
    return out


def show_rules(rows_tr, y):
    itemsets, conf, prior, n = fit_rules(rows_tr, y)
    lift = conf / prior
    order = np.argsort(-lift)
    fmt = lambda j: f"{' & '.join(itemsets[j])} (n={n[j]:.0f}, conf={conf[j]:.2f}, lift={lift[j]:.2f})"  # noqa: E731
    print(f"\nstrongest rules -> y>1 (prior {prior:.3f}), all train rows, m-estimate m={M:g}:")
    print("  high: " + "; ".join(fmt(j) for j in order[:10]))
    print("  low:  " + "; ".join(fmt(j) for j in order[::-1][:10]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    c, v3c, _ = H.load_v3c()
    y, folds, idtr = c["y"], c["folds"], c["ids_train"]
    n_tr = len(y)
    titles, venues = load_rows(c)
    rows = [items_of(t, v) for t, v in zip(titles, venues)]
    emb = np.load(EMB).astype(np.float64)
    assert emb.shape[0] == len(rows)
    show_rules(rows[:n_tr], y)

    print("\nmembers alone (OOF, seed-0 folds); partial = partial Spearman given the v3c OOF blend "
          f"(95% noise band about +-{1.96 / np.sqrt(n_tr):.3f}):")
    print(f"  {'v3c blend':<16} sp={spearmanr(v3c, y)[0]:.4f} auc={roc_auc_score(y > 1, v3c):.4f}")
    mem = members_oof_test(rows, y, folds, emb)
    members = {}
    for n, (oof, te) in mem.items():
        ps = partial_spearman(oof, y, v3c)
        sens = "_k" in n
        print(f"  {n:<16} sp={spearmanr(oof, y)[0]:.4f} auc={roc_auc_score(y > 1, oof):.4f} partial={ps:+.4f}"
              + ("  (sensitivity only)" if sens else ""), flush=True)
        if not sens:
            members[n] = (oof, ps)
            if not args.no_save:
                np.save(E.OOF / f"crs_{n}_oof.npy", oof)
                np.save(E.OOF / f"crs_{n}_test.npy", te)

    base, diff = H.check_exact(v3c, y, folds, idtr)
    rb = H.crossfit(v3c, y, folds, idtr)
    print(f"\nv3c + member at weight W (v3c total weight 5); harness == crossfit_score (max diff {diff:.1e}):")
    print(f"  {'v3c':<18} score={rb['score']:.4f} Q={rb['Q']:.4f} R={rb['R']:.4f} folds "
          + " ".join(f"{v:.4f}" for v in rb["per_fold"]))
    import json
    w = json.loads((H.CONTAINER / "config.json").read_text(encoding="utf-8"))["weights"]
    preds = {}
    for n, (oof, _) in members.items():
        z = 1 + 4 * (oof - oof.min()) / (oof.max() - oof.min()) if n == "rules_cba" else oof  # label scale
        for wt in args.weights:
            p = E.B.combine(dict(c["oof"], **{n: z}), dict(w, **{n: wt}), {"is_paper": c["is_paper_train"]})
            r = H.crossfit(p, y, folds, idtr)
            preds[f"{n}@{wt:g}"] = p
            print(f"  +{n}@{wt:<4g}{'':<3} score={r['score']:.4f} Q={r['Q']:.4f} R={r['R']:.4f} "
                  f"d={r['score'] - rb['score']:+.4f} fold d "
                  + " ".join(f"{a - b:+.4f}" for a, b in zip(r["per_fold"], rb["per_fold"])), flush=True)

    if args.boot > 0:
        top = sorted(members, key=lambda n: -members[n][1])[:args.top]
        keys = [f"{n}@{wt:g}" for n in top for wt in args.weights]
        print(f"\npaired bootstrap within folds, {args.boot} resamples (cutoff re-tuned), top {args.top} by partial "
              f"Spearman; p = share diff<=0, Bonferroni x{len(keys)}:", flush=True)
        ref, chk = H.v3c_boot_reference(v3c, y, folds, idtr, args.boot)
        print(f"  v3c mean={ref.mean():.4f} (eval_variants cache check: {chk})")
        for k in keys:
            d = H.boot(preds[k], y, folds, idtr, args.boot) - ref
            s = H.paired(d)
            print(f"  +{k:<18} diff {s['mean']:+.4f} +- {s['sd']:.4f}  wins {s['win']:.0%}  "
                  f"p_bonf {min(1.0, (d <= 0).mean() * len(keys)):.2f}", flush=True)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
