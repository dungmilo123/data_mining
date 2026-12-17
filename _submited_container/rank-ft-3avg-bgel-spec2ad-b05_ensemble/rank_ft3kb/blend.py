"""Model glue of rank-ft-3avg-bgel-spec2ad-b05_ensemble (v3g): blend the cached component predictions with the
frozen config.json weights, tune the priority-0 cutoff on the full OOF blend, write the submission.

Components (artifacts/oof/):
    ridge, svr, knn, logit   reading_priority.oof (v1 models; label scale)
    ft_rank, ft_rank_s100,   reading_priority.rankloss (pairwise ranking loss; raw scores): MiniLM
    ft_rank_bges             seed offset 0 and 100, bge-small-en-v1.5; 2.5 / 3 each (as v3c)
    ft_rank_bgel_f12         reading_priority.rankloss: bge-large-en-v1.5, first 12 layers frozen; weight 1 (as v3d)
    spec2ad_*                rank_ft3kb.spec2ad: SVR on the mean RBF kernel of SPECTER2 adapter title embeddings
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
    base = [n for n in cfg["weights"] if n not in rank and n not in kern]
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
    sub = pd.DataFrame({"id": test_ids, "priority": B.to_priority(pred, cut).round(6)})
    out, digest = write_container_csv(sub, output_path(model_dir, cfg, out), model_dir / cfg["output"],
                                      cfg["expected_md5"], distinct=True)
    n_pos = int((sub["priority"] > 0).sum())
    print(f"{cfg['method']} ({cfg['version']}): cutoff={cut:.3f} (OOF share {(oof_pred > cut).mean():.1%})  "
          f"positives={n_pos} ({n_pos / len(sub):.1%})  -> {out}")
    print(f"md5 {digest}  " + ("== expected" if digest == cfg["expected_md5"] else
                               f"!= expected {cfg['expected_md5']} ({cfg['legacy_name']})"))
    return out


def score(model_dir):
    """Cross-fit CV score of the frozen blend from the OOF cache (test predictions not needed)."""
    cfg = load_config(model_dir)
    c = load_components(cfg, test=False)
    s, q, r, per_fold = crossfit.crossfit_score(crossfit.blend(c, cfg["weights"], "oof"), c["y"], c["folds"],
                                                c["ids_train"])
    print(f"{cfg['method']} ({cfg['version']}): CROSS-FIT CV score={s:.4f} (fold std {np.std(per_fold):.4f})  "
          f"Q={q:.4f}  R={r:.4f}  folds={[round(v, 4) for v in per_fold]}")
    return s, q, r, per_fold
