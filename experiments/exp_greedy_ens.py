"""Greedy forward ensemble selection (Caruana et al. 2004) over all cached non-LLM OOF members, scored honestly.

Pool: every artifacts/oof/<name>_oof.npy except the LLM members (ft_llm_*, llmx_*); every member is mapped to the
rating scale with crossfit.calibrate_oof (z-score per fold, linear map fit on the other folds; the four baseline
members ridge/svr/knn/logit are used as they are, as in v3c). Blends are baseline.combine (weighted mean, non-papers
pushed down), weights = integer unit counts.

Selection: start from the v3c weights in units of 1/6 (ridge 6, svr 3, knn 3, logit 3, ft_rank 5, ft_rank_s100 5,
ft_rank_bges 5 = 30 units), then STEPS times add the one unit (with replacement, any member) that maximises the
objective; the chosen size is the prefix with the best objective (step 0 = v3c itself). Objective = cross-fit score
(v3c_harness.crossfit, exact crossfit_score) on the selection rows.

Honest estimate (nested): for each outer fold k, the selection runs on the other 4 folds only (cross-fit over those 4
folds, fold k's labels unused); fold k gets the blend with the weights chosen there. The assembled OOF is scored with
the standard cross-fit and compared with v3c (paired bootstrap, --boot). The in-sample greedy (selection on all 5
folds, scored on the same rows) is also reported, to show the optimism.

Settings fixed beforehand: STEPS 20, start = v3c. Usage:
    DM_THREADS=2 uv run --frozen python experiments/exp_greedy_ens.py [--steps 20] [--boot 100]
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from reading_priority import crossfit as E  # noqa: E402
import v3c_harness as H  # noqa: E402

BASE = ("ridge", "svr", "knn", "logit")
EXCLUDE_PREFIX = ("ft_llm_", "llmx_")
START = {"ridge": 6, "svr": 3, "knn": 3, "logit": 3, "ft_rank": 5, "ft_rank_s100": 5, "ft_rank_bges": 5}


def load_pool(c):
    pool = {n: c["oof"][n] for n in BASE}
    for f in sorted(E.OOF.glob("*_oof.npy")):
        n = f.name[:-len("_oof.npy")]
        if n in pool or n.startswith(EXCLUDE_PREFIX):
            continue
        raw = np.load(f).astype(float)
        if raw.shape != c["y"].shape or not np.isfinite(raw).all():
            print(f"  skip {n}: shape {raw.shape}")
            continue
        pool[n] = E.calibrate_oof(raw, c["y"], c["folds"])
    return pool


def blend(pool, w, paper, rows=slice(None)):
    """baseline.combine of the pool members with unit-count weights, on the given rows."""
    w = {n: k for n, k in w.items() if k}
    return E.B.combine({n: pool[n][rows] for n in w}, w, {"is_paper": paper[rows]})


def objective(pred, y, folds, ids):
    return H.crossfit(pred, y, folds, ids)["score"]


def greedy(pool, y, folds, ids, paper, steps, rows):
    w = Counter(START)
    names = sorted(pool)
    sub = (y[rows], folds[rows], ids[rows])
    path = [(dict(w), objective(blend(pool, w, paper, rows), *sub))]
    for _ in range(steps):
        best = None
        for n in names:
            w[n] += 1
            s = objective(blend(pool, w, paper, rows), *sub)
            w[n] -= 1
            if best is None or s > best[1]:
                best = (n, s)
        w[best[0]] += 1
        path.append((dict(+w), best[1]))
    i = int(np.argmax([s for _, s in path]))
    return path, i


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--boot", type=int, default=100)
    args = ap.parse_args()
    t0 = time.time()
    c, v3c, _ = H.load_v3c()
    y, folds, ids = c["y"], c["folds"], c["ids_train"]
    paper = np.asarray(c["is_paper_train"])
    pool = load_pool(c)
    print(f"pool ({len(pool)}): {' '.join(sorted(pool))}")
    w0 = blend(pool, Counter(START), paper)
    assert np.allclose(w0, v3c, atol=1e-9), "start blend != v3c"
    ref = H.crossfit(v3c, y, folds, ids)
    print(f"v3c cross-fit {ref['score']:.4f}  folds " + " ".join(f"{s:.4f}" for s in ref["per_fold"]))

    path, i = greedy(pool, y, folds, ids, paper, args.steps, np.ones(len(y), bool))
    added = Counter(path[i][0]) - Counter(START)
    print(f"\nin-sample greedy (selection and score on the same rows, optimistic): best prefix {i} steps, "
          f"score {path[i][1]:.4f} (+{path[i][1] - ref['score']:.4f}); added units {dict(added)}")
    print("  path: " + " ".join(f"{s:.4f}" for _, s in path))

    nested = np.empty(len(y))
    chosen = []
    for k in range(E.N_FOLDS):
        rows = folds != k
        p, j = greedy(pool, y, folds, ids, paper, args.steps, rows)
        wk = p[j][0]
        nested[folds == k] = blend(pool, wk, paper)[folds == k]
        add = dict(Counter(wk) - Counter(START))
        chosen.append({"fold": k, "steps": j, "inner": p[j][1], "inner_v3c": p[0][1], "added": add})
        print(f"  outer fold {k}: inner v3c {p[0][1]:.4f} -> {p[j][1]:.4f} after {j} steps; added {add}", flush=True)
    r = H.crossfit(nested, y, folds, ids)
    print(f"\nnested greedy cross-fit {r['score']:.4f} (Q {r['Q']:.4f} R {r['R']:.4f}) vs v3c {ref['score']:.4f}: "
          f"{r['score'] - ref['score']:+.4f}; fold d " +
          " ".join(f"{a - b:+.4f}" for a, b in zip(r["per_fold"], ref["per_fold"])))
    if args.boot:
        rb, chk = H.v3c_boot_reference(v3c, y, folds, ids, args.boot)
        d = H.boot(nested, y, folds, ids, args.boot) - rb
        s = H.paired(d)
        print(f"paired bootstrap ({args.boot}, cutoff re-tuned; cache check {chk}): diff {s['mean']:+.4f} +- "
              f"{s['sd']:.4f}, wins {s['win']:.0%}")
    out = E.ROOT / "artifacts" / "experiments" / "greedy_ens.json"
    out.write_text(json.dumps({"v3c": ref["score"], "nested": r["score"], "in_sample": path[i][1],
                               "in_sample_added": dict(added), "folds": chosen}, indent=1))
    print(f"done ({time.time() - t0:.0f}s); {out.relative_to(E.ROOT)}")


if __name__ == "__main__":
    main()
