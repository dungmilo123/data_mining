"""Fit v1 from scratch (no artifacts/oof/ cache): the former `baseline.py` main.

    fit        cutoff = baseline.best_cutoff on a fresh 5-fold OOF run (seed 42), then the full-train
               fit predicts the test set (~10 min on CPU); writes the same CSV as `run.py` (build).
               The committed CSV is only overwritten with another md5 when force=True (fit --force);
               otherwise such a result is saved to <ARTIFACTS>/csv/ instead and the run exits with code 1.
    nested-cv  nested 5x3 CV report (baseline.cross_validate; cutoff tuned on inner folds only),
               ~100 min on CPU; writes nothing.
Both need the title embeddings in artifacts/ (uv run --frozen python scripts/embed.py).
"""
import pandas as pd

from reading_priority import baseline as B

from .blend import fallback_path, load_config, notice, write_csv


def fit(model_dir, out=None, force=False):
    cfg = load_config(model_dir)
    assert cfg["weights"] == B.WEIGHTS, (cfg["weights"], B.WEIGHTS)  # Ensemble.predict uses B.WEIGHTS
    note = notice(model_dir, cfg, out, force)
    if note:
        print(note, flush=True)
    tr, te, emb = B.load()
    y, ids = tr["Label"].to_numpy(), tr["id"].to_numpy()
    cut = B.best_cutoff(ids, B.oof_predict(tr, y, emb, cfg["n_folds"], cfg["seed"]), y, cfg["seed"])
    pred = B.Ensemble(emb).fit(tr, y).predict(te)
    sub = pd.DataFrame({"id": te["id"], "priority": B.to_priority(pred, cut).round(6)})
    out, digest = write_csv(model_dir, cfg, sub, out, force=force, fallback=fallback_path(cfg))
    print(f"final cutoff={cut:.3f}  recommended={(sub.priority > 0).mean():.1%}  -> {out}  md5 {digest} ({'==' if digest == cfg['expected_md5'] else '!='} expected)")
    return out


def nested_cv(model_dir):
    cfg = load_config(model_dir)
    assert cfg["weights"] == B.WEIGHTS, (cfg["weights"], B.WEIGHTS)
    tr, te, emb = B.load()
    return B.cross_validate(tr, emb)
