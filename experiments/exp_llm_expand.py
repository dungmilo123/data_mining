"""Score label-free LLM topic expansions of the titles (experiments/gpu_llm_expand.py) on top of v3c.
Offline research: writes no submission and changes no container.

Input: artifacts/experiments/llm_expand_qwen7b.jsonl (id, description, tags; train + test ids). The expansions were
generated without labels, so they are the same in every fold; only the supervised heads below are fitted per fold.
Rows whose output did not parse fall back to the title as description and no tags.

Members (fixed hyperparameters chosen before scoring; Ridge predictions are on the label scale and enter the blend
uncalibrated, like the baseline components and experiments/exp_emb.py):
    desc_emb   all-MiniLM-L6-v2 embedding (normalised) of the description -> Ridge(alpha 8)
    tdesc_emb  the same for "title. description"                          -> Ridge(alpha 8)
    tags_mh    multi-hot tags with document frequency >= 5 (over all 3,090 rows; label-free) -> Ridge(alpha 4)
    tags_lr    the same multi-hot -> LogisticRegression(C 0.5) on y>1, P(y>1) mapped to 1 + 4p (rank only matters)
    tfidf      TF-IDF (word 1-2 grams, min_df 2, sublinear tf) of description + tags -> Ridge(alpha 2)
OOF on the seed-0 5 folds (artifacts/oof/folds.npy); full-train fit for test. Saved as
artifacts/oof/llmx_<member>_{oof,test}.npy (usable by eval_variants.py --add llmx_<member>.raw:W).

Reports per member: Spearman, AUC(y>1), partial Spearman given the v3c OOF blend; then v3c + member at --weights
(v3c total weight 5) with the exact cross-fit (v3c_harness.crossfit == crossfit.crossfit_score, checked), Q, R,
per-fold deltas, and the paired 100-resample bootstrap vs v3c for the --top members by partial Spearman. The
bootstrap p (share of resamples with diff <= 0) is Bonferroni-corrected over all blends bootstrapped.

Usage: DM_THREADS=4 uv run --frozen python experiments/exp_llm_expand.py [--boot 100] [--top 2]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reading_priority import crossfit as E  # noqa: E402
from reading_priority.data import ARTIFACTS  # noqa: E402
import v3c_harness as H  # noqa: E402
from exp_emb import partial_spearman  # noqa: E402

JSONL = Path(ARTIFACTS) / "experiments" / "llm_expand_qwen7b.jsonl"
EMB_DIR = Path(ARTIFACTS) / "experiments"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
MIN_DF_TAGS = 5


def load_expansions(c, jsonl):
    rows = {}
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[int(r["id"])] = r
    ids = np.concatenate([c["ids_train"], c["ids_test"]]).astype(int)
    missing = [i for i in ids if i not in rows]
    assert not missing, f"{len(missing)} ids missing in {jsonl}"
    return ids, [rows[i] for i in ids]


def titles(ids):
    import pandas as pd
    d = pd.concat([pd.read_csv(ROOT / "datasets" / "train.csv"), pd.read_csv(ROOT / "datasets" / "test.csv")])
    m = dict(zip(d.id.astype(int), d.title.fillna("").astype(str)))
    return [m[i].strip() for i in ids]


def embed(name, txt):
    import hashlib
    h = hashlib.sha1("\n".join(txt).encode("utf-8")).hexdigest()[:10]
    p = EMB_DIR / f"emb_llmx_{name}_{h}.npy"  # keyed by the texts, so a new jsonl is re-embedded
    if p.exists():
        return np.load(p)
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(int(os.environ.get("DM_THREADS", "4")))
    m = SentenceTransformer(MINILM, device="cpu")
    e = m.encode(txt, batch_size=64, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
    np.save(p, e)
    return e


def fit_oof_test(make, X, y, folds, n_tr, proba=False):
    Xtr, Xte = X[:n_tr], X[n_tr:]
    pred = (lambda m, Z: 1 + 4 * m.predict_proba(Z)[:, 1]) if proba else (lambda m, Z: m.predict(Z))
    tgt = (y > 1).astype(int) if proba else y
    oof = np.empty(n_tr)
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        oof[b] = pred(make().fit(Xtr[a], tgt[a]), Xtr[b])
    return oof, pred(make().fit(Xtr, tgt), Xte)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--top", type=int, default=2, help="members (by partial Spearman) to bootstrap")
    ap.add_argument("--jsonl", default=str(JSONL), help="expansions file")
    ap.add_argument("--no-save", action="store_true", help="do not write artifacts/oof/llmx_* (smoke runs)")
    args = ap.parse_args()
    jsonl = Path(args.jsonl)
    t0 = time.time()
    c, v3c, _ = H.load_v3c()
    y, folds, idtr = c["y"], c["folds"], c["ids_train"]
    n_tr = len(y)
    ids, rows = load_expansions(c, jsonl)
    tit = titles(ids)
    ok = np.array([bool(r.get("ok")) for r in rows])
    desc = [r["description"] if r.get("ok") and r["description"] else t for r, t in zip(rows, tit)]
    norm = lambda t: " ".join(t.replace("-", " ").replace("_", " ").split())  # noqa: E731 ("logic-programming")
    tags = [list(dict.fromkeys(norm(t) for t in r["tags"])) if r.get("ok") else [] for r in rows]
    print(f"{jsonl.name}: {len(rows)} rows, parsed {ok.mean():.1%} (train {ok[:n_tr].mean():.1%}, "
          f"test {ok[n_tr:].mean():.1%})", flush=True)

    # members ---------------------------------------------------------------------------------------------
    X_desc = embed("desc", desc).astype(np.float64)
    X_tdesc = embed("tdesc", [f"{t.rstrip('.')}. {d}" for t, d in zip(tit, desc)]).astype(np.float64)
    from collections import Counter
    df_cnt = Counter(t for ts in tags for t in set(ts))
    vocab = sorted(t for t, n in df_cnt.items() if n >= MIN_DF_TAGS)
    vi = {t: j for j, t in enumerate(vocab)}
    X_tags = np.zeros((len(rows), len(vocab)))
    for i, ts in enumerate(tags):
        for t in ts:
            if t in vi:
                X_tags[i, vi[t]] = 1.0
    print(f"tags: {len(df_cnt)} distinct, {len(vocab)} with df>={MIN_DF_TAGS}; rows with >=1 kept tag "
          f"{(X_tags.sum(1) > 0).mean():.1%}; top: {', '.join(t for t, _ in df_cnt.most_common(12))}", flush=True)
    tf_txt = [f"{d} {' ; '.join(ts)}" for d, ts in zip(desc, tags)]
    X_tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(tf_txt)  # label-free

    specs = {
        "desc_emb": (lambda: Ridge(alpha=8.0), X_desc, False),
        "tdesc_emb": (lambda: Ridge(alpha=8.0), X_tdesc, False),
        "tags_mh": (lambda: Ridge(alpha=4.0), X_tags, False),
        "tags_lr": (lambda: LogisticRegression(C=0.5, max_iter=2000), X_tags, True),
        "tfidf": (lambda: Ridge(alpha=2.0), X_tf.tocsr(), False),
    }
    members = {}
    print("\nmembers alone (OOF, seed-0 folds); partial = partial Spearman given the v3c OOF blend "
          f"(95% noise band about +-{1.96 / np.sqrt(n_tr):.3f}):")
    print(f"  {'v3c blend':<10} sp={spearmanr(v3c, y)[0]:.4f} auc={roc_auc_score(y > 1, v3c):.4f}")
    for n, (make, X, proba) in specs.items():
        oof, te = fit_oof_test(make, X, y, folds, n_tr, proba)
        if not args.no_save:
            np.save(E.OOF / f"llmx_{n}_oof.npy", oof)
            np.save(E.OOF / f"llmx_{n}_test.npy", te)
        ps = partial_spearman(oof, y, v3c)
        members[n] = (oof, ps)
        print(f"  {n:<10} sp={spearmanr(oof, y)[0]:.4f} auc={roc_auc_score(y > 1, oof):.4f} partial={ps:+.4f}",
              flush=True)

    # blends ----------------------------------------------------------------------------------------------
    base, diff = H.check_exact(v3c, y, folds, idtr)
    rb = H.crossfit(v3c, y, folds, idtr)
    print(f"\nv3c + member at weight W (v3c total weight 5); harness == crossfit_score (max diff {diff:.1e}):")
    print(f"  {'v3c':<18} score={rb['score']:.4f} Q={rb['Q']:.4f} R={rb['R']:.4f} share="
          f"{np.mean(rb['share']):.3f} folds " + " ".join(f"{v:.4f}" for v in rb["per_fold"]))
    w = json.loads((H.CONTAINER / "config.json").read_text(encoding="utf-8"))["weights"]
    preds = {}
    for n, (oof, _) in members.items():
        for wt in args.weights:
            parts = dict(c["oof"], **{n: oof})
            p = E.B.combine(parts, dict(w, **{n: wt}), {"is_paper": c["is_paper_train"]})
            r = H.crossfit(p, y, folds, idtr)
            preds[f"{n}@{wt:g}"] = p
            print(f"  +{n}@{wt:<4g}{'':<5} score={r['score']:.4f} Q={r['Q']:.4f} R={r['R']:.4f} "
                  f"d={r['score'] - rb['score']:+.4f} fold d " +
                  " ".join(f"{a - b:+.4f}" for a, b in zip(r["per_fold"], rb["per_fold"])), flush=True)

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
            p = min(1.0, (d <= 0).mean() * len(keys))
            print(f"  +{k:<16} diff {s['mean']:+.4f} +- {s['sd']:.4f}  wins {s['win']:.0%}  p_bonf {p:.2f}",
                  flush=True)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
