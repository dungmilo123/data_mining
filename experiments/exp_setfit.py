"""Experiment: SetFit-style two-stage title model as an ensemble component, with cached
out-of-fold predictions on the cross-fit folds.

Stage 1 (contrastive encoder tuning): all-MiniLM-L6-v2 (transformers AutoModel + mean pooling,
as reading_priority/finetune.py _Reg without the head) on '<venue> | <title>' (finetune._texts, MAX_LEN 64).
Every epoch draws --pairs fresh index pairs (i, j), i != j, from the training fold only:
  - half of the pairs have y_i == y_j: i uniform over rows whose label occurs at least twice,
    j uniform over the other rows with the same label (so labels are weighted by frequency),
  - the other half have y_i != y_j: i uniform, j uniform over the rows with another label.
Target similarity t = 1 - |y_i - y_j| / 4; loss = MSE(cosine(e_i, e_j), t) (CosineSimilarityLoss).
AdamW (lr 2e-5, weight decay 0.01), batch 32 pairs (64 texts per step), linear warm-up over 10% of
the steps, then linear decay to 0, --epochs epochs (default 1). Plain torch, no setfit package.

Stage 2 (head): the tuned encoder embeds the training fold and the held-out rows (L2-normalized);
a Ridge (--alpha, default 1.0) fitted on the training fold predicts the 1-5 label. Predictions
are on the label scale.

Folds: the seed-0 5 folds of reading_priority.crossfit / scripts/finetune_rank.py (StratifiedKFold(5, shuffle,
SEED)); artifacts/oof/folds.npy, if present, must equal them. Fold k is fitted with seed SEED + k, the
full-train fit with SEED.

Usage:  uv run --frozen python experiments/exp_setfit.py            (1 process, DM_THREADS threads, default 4)
        uv run --frozen python experiments/exp_setfit.py --smoke    (tiny subset, writes nothing)
        uv run --frozen python experiments/exp_setfit.py --test     (full-train fit only -> artifacts/oof/ft_setfit_test.npy)
Options: --pairs N (20000) --epochs E (1) --alpha A (1.0) --tag T (output name ft_setfit_<T>)
Output: artifacts/oof/ft_setfit_oof.npy             (train-row order, label scale)
        artifacts/oof/tmp_ft_setfit_fold<k>.npy     (per-fold predictions, for resuming)
        artifacts/oof/ft_setfit_meta.json           (run settings; resume/--test refuse other settings)
When the OOF is complete it prints Spearman, AUC(y > 1), the cross-fit score of the component
alone, and v3a blend point estimates (experiments/eval_variants.py) with the component calibrated
(<name>) and on its own label scale (<name>.raw). Bootstrap: uv run --frozen python experiments/eval_variants.py ...
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

THREADS = int(os.environ.get("DM_THREADS", 4))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(THREADS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reading_priority import crossfit as V  # noqa: E402  (N_FOLDS, SEED)
from reading_priority import finetune  # noqa: E402
from reading_priority.data import DATASETS, OOF  # noqa: E402
from reading_priority.finetune import FineTuned  # noqa: E402

torch.set_num_threads(THREADS)
OUT = OOF
NAME = "ft_setfit"  # default output name; --tag T -> ft_setfit_<T>
LR, BS, WD, WARMUP = 2e-5, 32, 0.01, 0.1  # BS = pairs per step
EMB_BS = 64


def sample_pairs(y, n_pairs, rng):
    """n_pairs index pairs (i, j), i != j (see module docstring): n_pairs // 2 with equal labels,
    the rest with different labels, in random order."""
    n = len(y)
    by = {v: np.where(y == v)[0] for v in np.unique(y)}
    assert len(by) > 1, "need at least two labels"
    n_eq = n_pairs // 2
    eligible = np.concatenate([r for r in by.values() if len(r) > 1])
    i_eq = eligible[rng.integers(0, len(eligible), n_eq)]
    j_eq = np.empty_like(i_eq)
    todo = np.arange(n_eq)
    while len(todo):  # redraw j until j != i
        for v, rows in by.items():
            m = todo[y[i_eq[todo]] == v]
            j_eq[m] = rows[rng.integers(0, len(rows), len(m))]
        todo = todo[j_eq[todo] == i_eq[todo]]
    n_ne = n_pairs - n_eq
    i_ne, j_ne = rng.integers(0, n, n_ne), rng.integers(0, n, n_ne)
    todo = np.where(y[j_ne] == y[i_ne])[0]
    while len(todo):  # redraw j until y_j != y_i
        j_ne[todo] = rng.integers(0, n, len(todo))
        todo = todo[y[j_ne[todo]] == y[i_ne[todo]]]
    i, j = np.concatenate([i_eq, i_ne]), np.concatenate([j_eq, j_ne])
    perm = rng.permutation(n_pairs)
    return i[perm], j[perm]


class _Enc(torch.nn.Module):
    """Sentence encoder with mean pooling (finetune._Reg without the head)."""

    def __init__(self, name):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)

    def forward(self, batch):
        h = self.enc(**batch).last_hidden_state
        m = batch["attention_mask"].unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1)


class SetFitModel(FineTuned):
    """Stage 1: contrastive tuning of the encoder; stage 2: Ridge on its normalized embeddings.
    Reuses FineTuned's __init__ (name, seed, device) and _enc (tokenization, MAX_LEN)."""

    def __init__(self, name=finetune.FT_MODEL, seed=0, n_pairs=20000, epochs=1, alpha=1.0):
        super().__init__(name=name, seed=seed)
        self.n_pairs, self.epochs, self.alpha = n_pairs, epochs, alpha

    def fit(self, df, y):
        F = torch.nn.functional
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = _Enc(self.name).to(self.device)
        texts, y = finetune._texts(df), np.asarray(y)
        opt = torch.optim.AdamW(self.model.parameters(), lr=LR, weight_decay=WD)
        steps = self.epochs * int(np.ceil(self.n_pairs / BS))
        warm = WARMUP * steps  # linear warm-up, then linear decay to 0 (as finetune.py)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, s / warm) * max(0.0, (steps - s) / (steps - warm)))
        self.model.train()
        self.losses = []
        for _ in range(self.epochs):
            pi, pj = sample_pairs(y, self.n_pairs, rng)
            t = (1.0 - np.abs(y[pi] - y[pj]) / 4.0).astype(np.float32)
            total = 0.0
            for s in range(0, self.n_pairs, BS):
                a, b = pi[s:s + BS], pj[s:s + BS]
                e = self.model(self._enc([texts[k] for k in a] + [texts[k] for k in b]))
                cos = F.cosine_similarity(e[:len(a)], e[len(a):], dim=-1)
                loss = F.mse_loss(cos, torch.from_numpy(t[s:s + BS]).to(self.device))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                total += float(loss.detach()) * len(a)
            self.losses.append(total / self.n_pairs)
        self.model.eval()
        self.head = Ridge(alpha=self.alpha).fit(self.embed(df), y.astype(np.float64))
        return self

    def embed(self, df):
        """L2-normalized mean-pooled embeddings, n x hidden_size float32."""
        texts, out = finetune._texts(df), []
        with torch.no_grad():
            for i in range(0, len(texts), EMB_BS):
                e = self.model(self._enc(texts[i:i + EMB_BS]))
                out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out)

    def predict(self, df):
        return self.head.predict(self.embed(df))


def metrics(pred, y):
    return spearmanr(pred, y).correlation, roc_auc_score(y > 1, pred)


def parse_args():
    ap = argparse.ArgumentParser(description="SetFit-style two-stage model (see module docstring).")
    ap.add_argument("--smoke", action="store_true", help="tiny subset, writes nothing")
    ap.add_argument("--test", action="store_true", help="full-train fit only -> <name>_test.npy")
    ap.add_argument("--tag", default=None, help="output name ft_setfit_<TAG> (default: ft_setfit)")
    ap.add_argument("--pairs", type=int, default=20000, help="pairs per epoch")
    ap.add_argument("--epochs", type=int, default=1, help="contrastive epochs")
    ap.add_argument("--alpha", type=float, default=1.0, help="Ridge alpha of the head")
    return ap.parse_args()


def settings(args, name):
    """Everything that determines the predictions of one run (stored in <name>_meta.json)."""
    return {"name": name, "model": finetune.FT_MODEL, "loss": "cosine_mse",
            "target": "1-|dy|/4", "pair_sampling": "half_equal_labels", "pairs": args.pairs,
            "epochs": args.epochs, "lr": LR, "batch_pairs": BS, "weight_decay": WD,
            "warmup": WARMUP, "max_len": finetune.MAX_LEN, "head": "ridge_l2norm",
            "alpha": args.alpha, "seed": V.SEED}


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
    if existing:
        sys.exit(f"ERROR: {existing} exist without {f.name}, settings unknown. Use another --tag or delete them.")
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(cfg, indent=1))


def evaluate(name, oof, y, fold):
    """Cross-fit score alone and v3a blend point estimates (experiments/eval_variants.py logic)."""
    if not ((OUT / "meta.json").exists() and (OUT / "ft_rank_oof.npy").exists()):
        print("artifacts/oof/meta.json or ft_rank_oof.npy missing: blend evaluation skipped")
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from reading_priority import crossfit as E
    import eval_variants as EV
    c = E.load_rank()  # OOF cache + calibrated ft_rank
    assert (c["folds"] == fold).all() and (c["y"] == y).all()
    raw = name + EV.RAW
    EV.add_component(c, name)  # calibrated as ft_rank (z per fold + linear map from other folds)
    EV.add_component(c, raw)   # as predicted, label scale
    assert np.allclose(c["oof"][raw], oof)
    s, q, r, pf = E.crossfit_score(E.blend(c, {raw: 1.0}), y, c["folds"], c["ids_train"])
    print(f"{name} alone (non-papers pushed down): crossfit={s:.4f}  Q={q:.4f}  R={r:.4f}  "
          + " ".join(f"{v:.4f}" for v in pf), flush=True)
    configs = [("v3a", [(EV.REF, EV.W_RANK)])]
    for n in (name, raw):
        for w in (0.5, 1.0, 1.5):
            configs.append((f"v3a+{n}@{w:g}", [(EV.REF, EV.W_RANK), (n, w)]))
    for n in (name, raw):
        configs.append((f"{n} replaces {EV.REF}", [(n, EV.W_RANK)]))
    print("\nv3a blends (point estimates; v3a reference 0.6597):", flush=True)
    EV.score_table(c, configs)
    print(f"bootstrap: uv run --frozen python experiments/eval_variants.py --add {name}:1.0 --add {raw}:1.0 ...")


def main():
    t0 = time.time()
    args = parse_args()
    smoke = args.smoke
    name = NAME if args.tag is None else f"{NAME}_{args.tag}"
    cfg = settings(args, name)
    print(f"settings: {cfg}", flush=True)
    tr = pd.read_csv(DATASETS / "train_enriched_reviewed_v3.csv")  # same frame as baseline.load()
    y = tr["Label"].to_numpy()
    print(f"input example: {finetune._texts(tr.iloc[:1])[0]!r}", flush=True)
    fold = np.full(len(tr), -1)
    for k, (_, b) in enumerate(StratifiedKFold(V.N_FOLDS, shuffle=True, random_state=V.SEED).split(tr, y)):
        fold[b] = k
    if (OUT / "folds.npy").exists():
        assert (np.load(OUT / "folds.npy") == fold).all(), "artifacts/oof/folds.npy differs from the seed-0 folds"
        assert (np.load(OUT / "ids_train.npy") == tr["id"].to_numpy().astype(str)).all()
        assert (np.load(OUT / "y.npy") == y).all()
        src = "seed-0 StratifiedKFold, equal to artifacts/oof/folds.npy"
    else:
        src = "seed-0 StratifiedKFold (artifacts/oof/folds.npy not found)"
    assert set(fold) == set(range(V.N_FOLDS))
    print(f"folds: {src}; {THREADS} threads", flush=True)

    def model(seed, n_pairs=args.pairs, epochs=args.epochs):
        return SetFitModel(seed=seed, n_pairs=n_pairs, epochs=epochs, alpha=args.alpha)

    if smoke:
        a, b = np.where(fold != 0)[0][:96], np.where(fold == 0)[0][:64]
        m = model(V.SEED, n_pairs=min(args.pairs, 128), epochs=1).fit(tr.iloc[a], y[a])
        p = m.predict(tr.iloc[b])
        print(f"smoke ok: loss per epoch {[round(v, 4) for v in m.losses]}, finite={np.isfinite(p).all()}, "
              f"mean={p.mean():.3f} sd={p.std():.3f} ({time.time() - t0:.0f}s)")
        return

    check_meta(name, cfg)
    if args.test:
        te = pd.read_csv(DATASETS / "test_enriched_reviewed_v3.csv")  # same frame as baseline.load()
        assert (np.load(OUT / "ids_test.npy") == te["id"].to_numpy().astype(str)).all()
        m = model(V.SEED).fit(tr, y)
        p = m.predict(te).astype(np.float64)
        assert p.shape == (len(te),) and np.isfinite(p).all()
        np.save(OUT / f"{name}_test.npy", p)
        print(f"{name} test predictions saved: loss per epoch {[round(v, 4) for v in m.losses]}, "
              f"mean={p.mean():.3f} sd={p.std():.3f} ({time.time() - t0:.0f}s)")
        return

    oof = np.full(len(tr), np.nan)
    for k in range(V.N_FOLDS):
        a, b = np.where(fold != k)[0], np.where(fold == k)[0]
        f = OUT / f"tmp_{name}_fold{k}.npy"
        if f.exists():
            p = np.load(f)
            note = "cached"
        else:
            t1 = time.time()
            m = model(V.SEED + k).fit(tr.iloc[a], y[a])
            p = m.predict(tr.iloc[b]).astype(np.float64)
            tmp = OUT / f"tmp_{name}_fold{k}.part.npy"
            np.save(tmp, p)
            os.replace(tmp, f)
            note = f"{time.time() - t1:.0f}s, loss per epoch {[round(v, 4) for v in m.losses]}"
            del m
        assert p.shape == (len(b),) and np.isfinite(p).all()
        oof[b] = p
        rho, auc = metrics(p, y[b])
        print(f"fold {k}: spearman={rho:.4f}  auc={auc:.4f}  ({note})", flush=True)
    assert np.isfinite(oof).all()
    np.save(OUT / f"{name}_oof.npy", oof)

    rho, auc = metrics(oof, y)
    print(f"{name} OOF: spearman={rho:.4f}  auc={auc:.4f}", flush=True)
    evaluate(name, oof, y, fold)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
