"""Select with one blend, order the selected rows with another, on fold splits 42 / 1 / 2.

For each fold k of a split: cutoff = baseline.best_cutoff of the SELECT blend on the other folds; fold k rows with
SELECT > cutoff are selected and ranked by the ORDER blend (the metric only sees selection + order). Scored with
the same 298-row draws as crossfit.crossfit_score (v3c_harness.split_score). All members are calibrated OOF scores.

Usage: uv run --frozen python experiments/exp_select_order.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3c_harness as H  # noqa: E402
from reading_priority import crossfit as E  # noqa: E402

ART = E.ROOT / "artifacts"
SPLITS = [ART / "oof"] + [ART / f"experiments/multiseed/art_fs{s}/oof" for s in (1, 2)]
WD = json.loads((E.ROOT / "_submited_container/rank-ft-3avg-bgel_ensemble/config.json").read_text())["weights"]
RANK = [n for n in WD if n.startswith("ft_")]
EXTRA = ["spec2ad_mean_b05", "spec2ad_mean_b0", "ref_full"]
BLENDS = {"v3d": {}, "v3g": {"spec2ad_mean_b05": 1}, "v3d+b05@2": {"spec2ad_mean_b05": 2},
          "v3f": {"spec2ad_mean_b0": 2}, "v3d+b05@1+ref_full@1": {"spec2ad_mean_b05": 1, "ref_full": 1}}
PAIRS = [("v3d", "v3d"), ("v3d", "v3g"), ("v3d", "v3d+b05@2"), ("v3d", "v3f"), ("v3d", "v3d+b05@1+ref_full@1"),
         ("v3g", "v3g"), ("v3g", "v3d")]


def score(sel, order, y, folds, ids):
    rows = []
    for k in np.unique(folds):
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        cut = H.best_cutoff(ids[a], sel[a], y[a])
        comp = np.where(sel[b] > cut, 100 + order[b], -100 + order[b])
        rows.append(H.split_score(ids[b], comp, y[b], 0.0, np.random.default_rng(H.SEED + int(k)), 200)[0])
    return float(np.mean(rows))


def main():
    res = {p: [] for p in PAIRS}
    for path in SPLITS:
        c = E.load_cache(path, components=[n for n in WD if n not in RANK])
        y, folds, ids = c["y"], c["folds"], c["ids_train"]
        for n in RANK + EXTRA:
            c["oof"][n] = E.calibrate_oof(np.load(path / f"{n}_oof.npy"), y, folds)
        bl = {t: E.blend(c, {**WD, **w}, "oof") for t, w in BLENDS.items()}
        assert abs(score(bl["v3d"], bl["v3d"], y, folds, ids) - H.crossfit(bl["v3d"], y, folds, ids)["score"]) < 1e-12
        for s, o in PAIRS:
            res[(s, o)].append(score(bl[s], bl[o], y, folds, ids))
    base = np.array(res[("v3d", "v3d")])
    for (s, o), r in res.items():
        r = np.array(r)
        print(f"select {s:5s} order {o:22s} S {' '.join(f'{v:.4f}' for v in r)}  mean {r.mean():.4f} "
              f"dS {(r - base).mean():+.4f} min {(r - base).min():+.4f}")


if __name__ == "__main__":
    main()
