"""Ranking-loss fine-tune: the MiniLM title model (finetune.py) trained with a pairwise ranking loss
instead of MSE; caches its out-of-fold and full-train test predictions in artifacts/oof/.

Everything except the loss comes from finetune.py (input text, model, pooling, head, epochs,
lr, batch size, schedule, seeding): RankFineTuned reuses FineTuned.fit() unchanged and only swaps
the loss function that fit() calls.

Loss (per batch): for every pair (i, j) with y_i > y_j
    (y_i - y_j) * softplus(-(s_i - s_j)),   averaged over the valid pairs of the batch,
where s is the model's scalar output. A batch without a valid pair (all labels equal) contributes
a zero loss (zero gradient); such batches are counted and reported.

Folds: artifacts/oof/folds.npy if present (written by reading_priority.oof), otherwise
crossfit.make_folds(). Fold k is fitted with seed SEED + k (+ seed offset).

CLI (scripts/finetune_rank.py; main(argv) here):
        uv run --frozen python scripts/finetune_rank.py            (1 process, DM_THREADS threads, default 4)
        uv run --frozen python scripts/finetune_rank.py --smoke    (tiny run, writes nothing)
        uv run --frozen python scripts/finetune_rank.py --test     (full-train fit only -> artifacts/oof/ft_rank_test.npy)
Output: artifacts/oof/ft_rank_oof.npy             (train-row order; scores, not on the label scale)
        artifacts/oof/tmp_ft_rank_fold<k>.npy     (per-fold predictions, for resuming)
        artifacts/oof/ft_rank_meta.json           (run settings; resume/--test refuse other settings)

Variants (defaults reproduce the run above exactly):
  --tag T            output name ft_rank_<T> (oof, test, tmp and meta files)
  --model HF_NAME    backbone for FineTuned(name=...), default finetune.FT_MODEL
  --seed-offset S    fold k uses seed SEED + k + S, the full-train fit SEED + S
  --boundary B       pair weight (y_i - y_j) + B * [min(y_i, y_j) == 1 and max(y_i, y_j) > 1]:
                     extra weight on pairs that cross the "do not read" boundary (rating 1 vs > 1)
  --text full        input "<venue_full_name> | <title>" (venue if venue_full_name is missing)
                     instead of "<venue> | <title>"
  --freeze N         freeze the embeddings and the first N transformer layers (BERT-style
                     enc.embeddings / enc.encoder.layer); they get no gradients and no AdamW state.
                     0 (default) trains everything, as above. Stored in the meta only when N > 0.
Evaluate variants inside the v3a blend with experiments/eval_variants.py.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from . import finetune
from .crossfit import N_FOLDS, SEED, make_folds
from .data import OOF, TEST_ENRICHED, TRAIN_ENRICHED
from .finetune import FineTuned

THREADS = int(os.environ.get("DM_THREADS", 4))
OUT = OOF
NAME = "ft_rank"  # default output name; --tag T -> ft_rank_<T>
# What a container pins per component. "freeze" is optional: absent (in a config or a meta file) means 0.
SETTING_KEYS = ("model", "seed_offset", "boundary", "text", "freeze")
OPTIONAL_DEFAULTS = {"freeze": 0}


def pairwise_loss(pred, target):
    """Gain-weighted pairwise logistic (RankNet-style) loss over the pairs of one batch.

    With pairwise_loss.boundary = B > 0 the weight of a pair is (y_i - y_j) + B if it crosses the
    rating-1 boundary (y_j == 1 < y_i), else y_i - y_j."""
    dy = target.unsqueeze(1) - target.unsqueeze(0)  # dy[i, j] = y_i - y_j
    ds = pred.unsqueeze(1) - pred.unsqueeze(0)
    valid = dy > 0
    n = int(valid.sum())
    pairwise_loss.batches += 1
    pairwise_loss.pairs += n
    if n == 0:
        pairwise_loss.empty += 1
        return pred.sum() * 0.0
    w = dy
    if pairwise_loss.boundary:
        # For valid pairs y_i > y_j, so min = y_j and max = y_i.
        cross = (target.unsqueeze(0) == 1) & (target.unsqueeze(1) > 1)
        w = dy + pairwise_loss.boundary * cross.to(dy.dtype)
    return (w[valid] * torch.nn.functional.softplus(-ds[valid])).sum() / n


pairwise_loss.boundary = 0.0


def _texts_full(df):
    """'<venue_full_name> | <title>', falling back to the venue code where the full name is missing."""
    venue = df["venue_full_name"].fillna(df["venue"]).fillna("")
    return (venue + " | " + df["title"].fillna("")).tolist()


class RankFineTuned(FineTuned):
    """FineTuned with the MSE loss replaced by pairwise_loss; nothing else differs."""

    def fit(self, df, y):
        F = torch.nn.functional
        mse = F.mse_loss
        pairwise_loss.batches = pairwise_loss.pairs = pairwise_loss.empty = 0
        F.mse_loss = pairwise_loss  # the only loss call inside FineTuned.fit
        try:
            return super().fit(df, y)
        finally:
            F.mse_loss = mse


class _FrozenReg(finetune._Reg):
    """finetune._Reg with the embeddings and the first FREEZE encoder layers frozen. Installed as
    finetune._Reg (looked up there by FineTuned.fit) only when --freeze > 0. Frozen parameters keep
    requires_grad=False, so autograd builds no graph through them (the frozen part runs without
    stored activations) and AdamW, which skips parameters without a gradient, keeps no state."""
    FREEZE = 0

    def __init__(self, name):
        super().__init__(name)
        layers = self.enc.encoder.layer
        assert 0 < self.FREEZE <= len(layers), (self.FREEZE, len(layers))
        for mod in [self.enc.embeddings, *layers[:self.FREEZE]]:
            for p in mod.parameters():
                p.requires_grad_(False)


def metrics(pred, y):
    return spearmanr(pred, y).correlation, roc_auc_score(y > 1, pred)


def z(v):
    return (v - v.mean()) / v.std()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Ranking-loss fine-tune (see reading_priority/rankloss.py).")
    ap.add_argument("--smoke", action="store_true", help="tiny run, writes nothing")
    ap.add_argument("--test", action="store_true", help="full-train fit only -> <name>_test.npy")
    ap.add_argument("--tag", default=None, help="output name ft_rank_<TAG> (default: ft_rank)")
    ap.add_argument("--model", default=finetune.FT_MODEL, help="Hugging Face backbone")
    ap.add_argument("--seed-offset", type=int, default=0, help="added to every fit seed")
    ap.add_argument("--boundary", type=float, default=0.0,
                    help="extra pair weight for rating-1 vs rating>1 pairs")
    ap.add_argument("--text", choices=("venue", "full"), default="venue",
                    help="'full': <venue_full_name> | <title>")
    ap.add_argument("--freeze", type=int, default=0,
                    help="freeze the embeddings and the first N encoder layers (0 = train all)")
    return ap.parse_args(argv)


def settings(args, name):
    """Everything that determines the predictions of one run (stored in <name>_meta.json)."""
    cfg = {"name": name, "model": args.model, "seed_offset": args.seed_offset,
           "boundary": args.boundary, "text": args.text, "loss": "pairwise",
           "epochs": finetune.EPOCHS, "lr": finetune.LR, "batch_size": finetune.BS,
           "max_len": finetune.MAX_LEN}
    if getattr(args, "freeze", 0):  # omitted when 0, so metas of earlier runs still match
        cfg["freeze"] = args.freeze
    return cfg


def check_meta(name, cfg):
    """Refuse to resume from (or add a test file to) outputs produced with other settings."""
    f = OUT / f"{name}_meta.json"
    if f.exists():
        old = json.loads(f.read_text())
        if old != cfg:
            diff = {k: (old.get(k), cfg.get(k)) for k in set(old) | set(cfg) if old.get(k) != cfg.get(k)}
            sys.exit(f"ERROR: {f.name} was written with other settings (stored, requested): {diff}. "
                     f"Use another --tag or delete the {name} files in {OUT}.")
        return
    existing = sorted(p.name for p in OUT.glob(f"tmp_{name}_fold*.npy")) + \
        [p.name for p in (OUT / f"{name}_oof.npy", OUT / f"{name}_test.npy") if p.exists()]
    is_default = (name == NAME and cfg == settings(argparse.Namespace(
        model=finetune.FT_MODEL, seed_offset=0, boundary=0.0, text="venue"), NAME))
    if existing and not is_default:
        sys.exit(f"ERROR: {existing} exist without {f.name}, settings unknown. "
                 f"Use another --tag or delete them.")
    if existing:
        print(f"{f.name} missing: existing {name} files are taken as produced by the default settings")
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(cfg, indent=1))


def meta_mismatch(name, expected):
    """Problems of the stored <name>_meta.json against `expected` ({key: value} of SETTING_KEYS), as a
    list of strings (empty if all match). ft_rank without a meta file counts as the default run, as
    in check_meta; the tagged components must have one."""
    unknown = sorted(set(expected) - set(SETTING_KEYS))
    if unknown:
        raise ValueError(f"{name}: unknown setting keys {unknown} (allowed: {SETTING_KEYS})")
    f = OUT / f"{name}_meta.json"
    if not f.exists():
        return [] if name == NAME else [f"{f.name} missing (settings unknown)"]
    stored = json.loads(f.read_text())
    # Optional keys (freeze) are always compared, with their default when absent on either side.
    keys = [k for k in SETTING_KEYS if k in expected or k in OPTIONAL_DEFAULTS]
    diff = {}
    for k in keys:
        s, e = (stored.get(k, OPTIONAL_DEFAULTS.get(k)), expected.get(k, OPTIONAL_DEFAULTS.get(k)))
        if s != e:
            diff[k] = (s, e)
    return [f"{f.name} (stored, expected): {diff}"] if diff else []


def argv_for(name, expected):
    """CLI arguments that reproduce component `name` with settings `expected` (see SETTING_KEYS)."""
    unknown = sorted(set(expected) - set(SETTING_KEYS))
    if unknown:
        raise ValueError(f"{name}: unknown setting keys {unknown} (allowed: {SETTING_KEYS})")
    argv = [] if name == NAME else ["--tag", name[len(NAME) + 1:]]
    for k in SETTING_KEYS:  # key k is the CLI flag --k with '_' -> '-'; optional keys only if not default
        if k in OPTIONAL_DEFAULTS and expected.get(k, OPTIONAL_DEFAULTS[k]) == OPTIONAL_DEFAULTS[k]:
            continue
        argv += ["--" + k.replace("_", "-"), str(expected[k])]
    return argv


_DEFAULT_TEXTS, _DEFAULT_REG = finetune._texts, finetune._Reg  # import-time values (tests compare with them)


def main(argv=None):
    """One run (see the module docstring). The module state a run changes (the finetune-module patches
    that --text full / --freeze install, the freeze depth, the pair boundary weight and torch's thread
    count) is captured on entry and restored on exit, so repeated calls in one process (ensure(), v3c)
    start clean and leave the caller's settings as they were."""
    saved = (finetune._texts, finetune._Reg, _FrozenReg.FREEZE, pairwise_loss.boundary, torch.get_num_threads())
    try:
        return _run(parse_args(argv))
    finally:
        finetune._texts, finetune._Reg, _FrozenReg.FREEZE, pairwise_loss.boundary, threads = saved
        torch.set_num_threads(threads)


def _run(args):
    t0 = time.time()
    torch.set_num_threads(THREADS)
    smoke = args.smoke
    name = NAME if args.tag is None else f"{NAME}_{args.tag}"
    cfg = settings(args, name)
    pairwise_loss.boundary = args.boundary
    if args.text == "full":
        finetune._texts = _texts_full  # FineTuned.fit/predict look _texts up in the finetune module
    if args.freeze < 0:
        sys.exit("ERROR: --freeze must be >= 0")
    if args.freeze:
        _FrozenReg.FREEZE = args.freeze
        finetune._Reg = _FrozenReg  # FineTuned.fit builds finetune._Reg(name)
    seed0 = SEED + args.seed_offset
    print(f"settings: {cfg}", flush=True)
    tr = pd.read_csv(TRAIN_ENRICHED)  # same frame as baseline.load()
    y = tr["Label"].to_numpy()
    if args.text == "full":
        assert "venue_full_name" in tr.columns
    print(f"input example: {finetune._texts(tr.iloc[:1])[0]!r}", flush=True)
    if (OUT / "folds.npy").exists():
        fold = np.load(OUT / "folds.npy")
        assert (np.load(OUT / "ids_train.npy") == tr["id"].to_numpy().astype(str)).all()
        assert (np.load(OUT / "y.npy") == y).all()
        src = str(OUT / "folds.npy")
    else:
        fold = np.full(len(tr), -1)
        for k, (a, b) in enumerate(make_folds(tr, y)):
            fold[b] = k
        src = "crossfit.make_folds"
    assert fold.shape == (len(tr),) and set(fold) == set(range(N_FOLDS))
    print(f"folds from {src}; {THREADS} threads", flush=True)

    if smoke:
        a, b = np.where(fold != 0)[0][:96], np.where(fold == 0)[0][:64]
        m = RankFineTuned(name=args.model, seed=seed0).fit(tr.iloc[a], y[a])
        p = m.predict(tr.iloc[b])
        print(f"smoke ok: {pairwise_loss.batches} batches, {pairwise_loss.pairs} pairs, "
              f"{pairwise_loss.empty} empty, finite={np.isfinite(p).all()}, sd={p.std():.3f} "
              f"({time.time() - t0:.0f}s)")
        return

    check_meta(name, cfg)
    if args.test:
        # Full-train fit with seed SEED (+ offset), as the full-train MSE fit in reading_priority.oof.
        te = pd.read_csv(TEST_ENRICHED)  # same frame as baseline.load()
        assert (np.load(OUT / "ids_test.npy") == te["id"].to_numpy().astype(str)).all()
        assert args.text != "full" or "venue_full_name" in te.columns
        p = RankFineTuned(name=args.model, seed=seed0).fit(tr, y).predict(te).astype(np.float64)
        assert p.shape == (len(te),) and np.isfinite(p).all()
        np.save(OUT / f"{name}_test.npy", p)
        print(f"{name} test predictions saved: {pairwise_loss.pairs / pairwise_loss.batches:.1f} pairs/batch, "
              f"{pairwise_loss.empty} batches without a pair, sd={p.std():.3f} ({time.time() - t0:.0f}s)")
        return

    oof = np.full(len(tr), np.nan)
    for k in range(N_FOLDS):
        a, b = np.where(fold != k)[0], np.where(fold == k)[0]
        f = OUT / f"tmp_{name}_fold{k}.npy"
        if f.exists():
            p = np.load(f)
            note = "cached"
        else:
            t1 = time.time()
            m = RankFineTuned(name=args.model, seed=seed0 + k).fit(tr.iloc[a], y[a])
            p = m.predict(tr.iloc[b]).astype(np.float64)
            tmp = OUT / f"tmp_{name}_fold{k}.part.npy"
            np.save(tmp, p)
            os.replace(tmp, f)
            note = (f"{time.time() - t1:.0f}s, {pairwise_loss.pairs / pairwise_loss.batches:.1f} pairs/batch, "
                    f"{pairwise_loss.empty} batches without a pair")
        assert p.shape == (len(b),) and np.isfinite(p).all()
        oof[b] = p
        rho, auc = metrics(p, y[b])
        print(f"fold {k}: spearman={rho:.4f}  auc={auc:.4f}  ({note})", flush=True)
    assert np.isfinite(oof).all()
    np.save(OUT / f"{name}_oof.npy", oof)

    rho, auc = metrics(oof, y)
    print(f"{name} OOF: spearman={rho:.4f}  auc={auc:.4f}")
    # Scores of different folds are not on a common scale (the loss is shift-invariant), so also
    # report the pooled numbers after z-scoring within each fold (no labels used).
    zf = oof.copy()
    for k in range(N_FOLDS):
        zf[fold == k] = z(oof[fold == k])
    rho, auc = metrics(zf, y)
    print(f"{name} OOF, z-scored per fold: spearman={rho:.4f}  auc={auc:.4f}")

    mse_f = OUT / "ft_oof.npy"
    if mse_f.exists():
        ft = np.load(mse_f)
        rho, auc = metrics(ft, y)
        print(f"ft (MSE) OOF: spearman={rho:.4f}  auc={auc:.4f}")
        for k in range(N_FOLDS):
            r, a_ = metrics(ft[fold == k], y[fold == k])
            print(f"  ft fold {k}: spearman={r:.4f}  auc={a_:.4f}")
        print(f"spearman({name}, ft) = {spearmanr(oof, ft).correlation:.4f}")
        for label, v in ((f"z({name}) + z(ft)", z(oof) + z(ft)), (f"z per fold({name}) + z(ft)", zf + z(ft))):
            rho, auc = metrics(v, y)
            print(f"{label}: spearman={rho:.4f}  auc={auc:.4f}")
    else:
        print(f"{mse_f} not found: comparison with the MSE fine-tune skipped")
    print(f"done ({time.time() - t0:.0f}s)")


def ensure(name, expected, test=True):
    """Make sure <name>_oof.npy (and, if `test`, <name>_test.npy) exist with settings `expected`:
    returns the problems on a meta mismatch, otherwise computes what is missing (OOF folds resume from
    tmp files; the full-train fit runs only if the test file is missing) and returns []."""
    bad = meta_mismatch(name, expected)
    if bad:
        return bad
    argv = argv_for(name, expected)
    if not (OUT / f"{name}_oof.npy").exists():
        print(f"artifacts/oof: {name}_oof.npy missing -> scripts/finetune_rank.py {' '.join(argv)}", flush=True)
        main(argv)
    if test and not (OUT / f"{name}_test.npy").exists():
        print(f"artifacts/oof: {name}_test.npy missing -> scripts/finetune_rank.py {' '.join(argv)} --test", flush=True)
        main(argv + ["--test"])
    return []
