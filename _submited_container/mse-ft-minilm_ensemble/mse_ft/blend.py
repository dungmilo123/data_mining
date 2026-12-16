"""Model glue of mse-ft-minilm_ensemble (v2): blend the cached component predictions with the frozen
config.json weights, tune the priority-0 cutoff on the full OOF blend, write the submission.

Components come from artifacts/oof/ (reading_priority.oof: the four baseline models and the MSE
fine-tune, with the same folds, seeds and fits as mse_ft/train_v2.py); missing ones are computed
there first (resumable). This is the cached equivalent of the final step of mse_ft/train_v2.py.
"""
import json

import numpy as np
import pandas as pd

from reading_priority import baseline as B
from reading_priority import crossfit
from reading_priority.data import CSV, container_output, guard_notice, load_test, write_container_csv


def load_config(model_dir):
    return json.loads((model_dir / "config.json").read_text(encoding="utf-8"))


def output_path(model_dir, cfg, out=None):
    """Where the CSV goes: `out` if given (run.py --out); else <DM_ARTIFACTS>/csv/<output> when DM_ARTIFACTS
    is set; else <output> of config.json in the model folder (data.container_output)."""
    return container_output(model_dir, cfg["output"], out)


def fallback_path(cfg):
    """Where `train` saves a result that is refused on the committed CSV: <ARTIFACTS>/csv/<output>."""
    return CSV / cfg["output"]


def notice(model_dir, cfg, out=None, force=False):
    """Up-front line for `train`: whether the committed CSV is the target and what a md5 mismatch does."""
    return guard_notice(output_path(model_dir, cfg, out), model_dir / cfg["output"], cfg["expected_md5"],
                        force=force, fallback=fallback_path(cfg))


def write_csv(model_dir, cfg, sub, out=None, force=False, fallback=None):
    """Validate and write `sub` (positive priorities distinct) to output_path; returns (path, md5). The
    committed <output> is only changed if the md5 equals expected_md5, or with force=True (train --force);
    a refused result is written to `fallback` (train: fallback_path) before the run exits with code 1."""
    return write_container_csv(sub, output_path(model_dir, cfg, out), model_dir / cfg["output"],
                               cfg["expected_md5"], distinct=True, force=force, fallback=fallback)


def load_components(cfg):
    from reading_priority import oof  # imported only here: it sets the DM_WORKERS default
    oof.ensure(cfg["components"])
    return crossfit.load_cache(components=cfg["components"])


def build(model_dir, out=None):
    """Write <output> into the model folder (or to `out`, see output_path) from the cache and validate it.
    The committed <output> is never changed: a result with another md5 is refused there (write_csv)."""
    cfg = load_config(model_dir)
    c, w = load_components(cfg), cfg["weights"]
    oof_pred = crossfit.blend(c, w, "oof")
    cut = B.best_cutoff(c["ids_train"], oof_pred, c["y"], crossfit.SEED)
    pred = crossfit.blend(c, w, "test")
    test_ids = load_test(usecols=["id"])["id"]
    assert (test_ids.astype(str).to_numpy() == c["ids_test"]).all()
    sub = pd.DataFrame({"id": test_ids, "priority": B.to_priority(pred, cut).round(6)})
    out, digest = write_csv(model_dir, cfg, sub, out)
    n_pos = int((sub["priority"] > 0).sum())
    print(f"{cfg['method']} ({cfg['version']}): cutoff={cut:.3f} (OOF share {(oof_pred > cut).mean():.1%})  "
          f"positives={n_pos} ({n_pos / len(sub):.1%})  -> {out}")
    print(f"md5 {digest}  " + ("== expected" if digest == cfg["expected_md5"] else
                               f"!= expected {cfg['expected_md5']}"))
    print(f"legacy {cfg['legacy_name']} md5 {cfg['legacy_md5']}: "
          + ("identical" if digest == cfg["legacy_md5"] else "not identical (see legacy_note in config.json)"))
    return out


def score(model_dir):
    """Cross-fit CV score of the frozen blend from the OOF cache."""
    cfg = load_config(model_dir)
    c = load_components(cfg)
    s, q, r, per_fold = crossfit.crossfit_score(crossfit.blend(c, cfg["weights"], "oof"), c["y"], c["folds"],
                                                c["ids_train"])
    print(f"{cfg['method']} ({cfg['version']}): CROSS-FIT CV score={s:.4f} (fold std {np.std(per_fold):.4f})  "
          f"Q={q:.4f}  R={r:.4f}  folds={[round(v, 4) for v in per_fold]}")
    return s, q, r, per_fold
