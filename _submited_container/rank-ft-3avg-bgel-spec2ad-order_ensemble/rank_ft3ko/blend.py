"""Model glue of rank-ft-3avg-bgel-spec2ad-order_ensemble (v3h): select with one blend, order with another.

Selection: the v3d blend (config.json "weights"); the priority-0 cutoff is tuned on its full OOF blend, so the
selected set is exactly v3d's. Order: the selected rows are ranked by a second blend ("order_weights": v3d plus the
SPECTER2 adapter kernel SVR spec2ad_mean_b0 at weight 2, the v3f blend) and mapped to (0, 10].

Components (artifacts/oof/):
    ridge, svr, knn, logit   reading_priority.oof (v1 models; label scale)
    ft_rank, ft_rank_s100,   reading_priority.rankloss (pairwise ranking loss; raw scores): MiniLM
    ft_rank_bges             seed offset 0 and 100, bge-small-en-v1.5; 2.5 / 3 each (as v3c)
    ft_rank_bgel_f12         reading_priority.rankloss: bge-large-en-v1.5, first 12 layers frozen; weight 1 (as v3d)
    spec2ad_*                rank_ft3ko.spec2ad: SVR on the mean RBF kernel of SPECTER2 adapter title embeddings
                             (config.json kernel_components; computed in memory, raw scores like a ranking member)
Every ranking and kernel component gets its own calibration map. Ranking scores are mapped to the label scale without test labels (reading_priority.crossfit):
    OOF rows:  calibrate_oof  (z-score per fold, linear map fitted on the other folds)
    test rows: calibrate_test (z-score over the test scores, linear map fitted on all OOF rows)
Missing components are computed first (resumable); a ranking component whose <name>_meta.json
settings differ from config.json is refused.
"""
import json
import sys

import numpy as np
import pandas as pd

from reading_priority import baseline as B
from reading_priority import crossfit
from reading_priority.data import OOF, container_output, load_test, write_container_csv

from . import spec2ad


def load_config(model_dir):
    return json.loads((model_dir / "config.json").read_text(encoding="utf-8"))


def output_path(model_dir, cfg, out=None):
    """Where the CSV goes: `out` if given (run.py --out); else <DM_ARTIFACTS>/csv/<output> when DM_ARTIFACTS
    is set; else <output> of config.json in the model folder (data.container_output)."""
    return container_output(model_dir, cfg["output"], out)


def load_components(cfg, test=True):
    """Cache dict (crossfit.load_cache) with the calibrated ranking and kernel components added."""
    from reading_priority import oof, rankloss  # imported only here: torch, DM_WORKERS default
    rank, kern = cfg["rank_components"], cfg["kernel_components"]
    names = list(dict.fromkeys([*cfg["weights"], *cfg["order_weights"]]))
    base = [n for n in names if n not in rank and n not in kern]
    oof.ensure(base)
    bad = [p for n, expected in rank.items() for p in rankloss.meta_mismatch(n, expected)]
    if bad:
        sys.exit(f"ERROR: ranking component settings differ from config.json: {'; '.join(bad)}")
    for n, expected in rank.items():
        rankloss.ensure(n, expected, test=test)
    c = crossfit.load_cache(components=base)
    for n in rank:
        raw_oof = np.load(OOF / f"{n}_oof.npy")
        assert raw_oof.shape == c["y"].shape and np.isfinite(raw_oof).all(), n
        c["oof"][n] = crossfit.calibrate_oof(raw_oof, c["y"], c["folds"])
        if test:
            raw_te = np.load(OOF / f"{n}_test.npy")
            assert raw_te.shape == c["ids_test"].shape and np.isfinite(raw_te).all(), n
            c["test"][n], slope, icpt = crossfit.calibrate_test(raw_oof, raw_te, c["y"], c["folds"])
            print(f"{n} test calibration: label = {slope:.4f} * z + {icpt:.4f}")
    for n, settings in kern.items():
        raw_oof, raw_te = spec2ad.predict(settings, c["y"], c["folds"], test=test)
        c["oof"][n] = crossfit.calibrate_oof(raw_oof, c["y"], c["folds"])
        if test:
            c["test"][n], slope, icpt = crossfit.calibrate_test(raw_oof, raw_te, c["y"], c["folds"])
            print(f"{n} test calibration: label = {slope:.4f} * z + {icpt:.4f}")
    return c


def build(model_dir, out=None):
    """Write <output> into the model folder (or to `out`, see output_path) from the cache and validate it.
    The committed <output> is never changed: a result with another md5 is refused there
    (data.write_container_csv)."""
    cfg = load_config(model_dir)
    c, w = load_components(cfg), cfg["weights"]
    oof_pred = crossfit.blend(c, w, "oof")
    cut = B.best_cutoff(c["ids_train"], oof_pred, c["y"], crossfit.SEED)
    pred = crossfit.blend(c, w, "test")
    test_ids = load_test(usecols=["id"])["id"]
    assert (test_ids.astype(str).to_numpy() == c["ids_test"]).all()
    sub = pd.DataFrame({"id": test_ids, "priority": select_order_priority(
        pred, crossfit.blend(c, cfg["order_weights"], "test"), cut).round(6)})
    out, digest = write_container_csv(sub, output_path(model_dir, cfg, out), model_dir / cfg["output"],
                                      cfg["expected_md5"], distinct=True)
    n_pos = int((sub["priority"] > 0).sum())
    print(f"{cfg['method']} ({cfg['version']}): cutoff={cut:.3f} (OOF share {(oof_pred > cut).mean():.1%})  "
          f"positives={n_pos} ({n_pos / len(sub):.1%})  -> {out}")
    print(f"md5 {digest}  " + ("== expected" if digest == cfg["expected_md5"] else
                               f"!= expected {cfg['expected_md5']} ({cfg['legacy_name']})"))
    return out


def select_order_priority(select, order, cut):
    """Rows with select > cut get priorities in (0, 10] ranked by `order`; all other rows get 0."""
    sel = select > cut
    return B.to_priority(np.where(sel, 1.0 + order - order[sel].min(), 0.0), 0.0)


def select_order_score(select, order, y, folds, ids, seed=crossfit.SEED, n_draws=200):
    """crossfit.crossfit_score with the cutoff tuned on `select` (other folds) and fold k ranked by `order`."""
    rows = []
    for k in np.unique(folds):
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        cut = B.best_cutoff(ids[a], select[a], y[a], seed)
        pri = select_order_priority(select[b], order[b], cut)
        rows.append(B.split_score(ids[b], pri, y[b], 0.0, np.random.default_rng(seed + int(k)), n_draws=n_draws))
    m = np.mean(rows, axis=0)
    return float(m[0]), float(m[1]), float(m[2]), [float(r[0]) for r in rows]


def score(model_dir):
    """Cross-fit CV score of the select / order rule from the OOF cache (test predictions not needed)."""
    cfg = load_config(model_dir)
    c = load_components(cfg, test=False)
    s, q, r, per_fold = select_order_score(crossfit.blend(c, cfg["weights"], "oof"),
                                           crossfit.blend(c, cfg["order_weights"], "oof"),
                                           c["y"], c["folds"], c["ids_train"])
    print(f"{cfg['method']} ({cfg['version']}): CROSS-FIT CV score={s:.4f} (fold std {np.std(per_fold):.4f})  "
          f"Q={q:.4f}  R={r:.4f}  folds={[round(v, 4) for v in per_fold]}")
    return s, q, r, per_fold
