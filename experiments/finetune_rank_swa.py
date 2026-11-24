"""Weight averaging (SWA) for the MiniLM ranking fine-tune (ft_rank): identical training to
reading_priority.rankloss (same data, input text, pairwise loss, folds, seeds, lr, schedule, 4 epochs);
the only difference is that the predicting model uses the uniform average of the weights at the end
of epochs SWA_EPOCHS = (2, 3, 4) instead of the final weights.

Scheme (fixed before any score was seen): uniform SWA of the three epoch-end snapshots 2, 3, 4.
The schedule decays the lr linearly to 0, so an EMA with a one-epoch horizon would average almost
only epoch-4 iterates taken at lr -> 0 (nearly the final weights); epoch-end snapshots 2-4 span
the low-lr half of training and so differ more. No BatchNorm in the model (LayerNorm only), so the
averaged weights need no statistics update.

Hook: a global torch optimizer step-post hook (registered only during fit, removed afterwards)
counts optimizer steps and adds a float64 copy of all parameters at every epoch end in SWA_EPOCHS.
Copying tensors draws no random numbers, so the training trajectory and the final weights are
exactly those of ft_rank. Check: the final ("plain") weights also predict every fold; their
predictions are saved as tmp_<name>_plain_fold<k>.npy and compared with tmp_ft_rank[_s<S>]_fold<k>.npy.

Usage:  uv run --frozen python experiments/finetune_rank_swa.py [--seed-offset S] [--test] [--smoke]
Output: artifacts/oof/ft_rank_swa[_s<S>]_{oof,test}.npy, _meta.json, tmp_..._fold<k>.npy (never ft_rank's files).
"""
import argparse
import os
import sys
import time
from pathlib import Path

THREADS = int(os.environ.get("DM_THREADS", 4))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(THREADS)  # before numpy / torch are imported

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.optim.optimizer import register_optimizer_step_post_hook  # noqa: E402

from reading_priority import finetune, rankloss  # noqa: E402
from reading_priority.crossfit import N_FOLDS, SEED  # noqa: E402
from reading_priority.data import TEST_ENRICHED, TRAIN_ENRICHED  # noqa: E402
from reading_priority.rankloss import OUT, RankFineTuned, metrics, pairwise_loss, z  # noqa: E402

SWA_EPOCHS = (2, 3, 4)


class SwaRankFineTuned(RankFineTuned):
    """RankFineTuned; after fit() the model holds the SWA average, self.plain the final weights."""

    def fit(self, df, y):
        spe = int(np.ceil(len(df) / finetune.BS))  # optimizer steps per epoch in FineTuned.fit
        state = {"step": 0, "sum": None, "n": 0}

        def hook(opt, args, kwargs):
            state["step"] += 1
            if state["step"] % spe == 0 and state["step"] // spe in SWA_EPOCHS:
                ps = [p.detach() for g in opt.param_groups for p in g["params"]]
                if state["sum"] is None:
                    state["sum"] = [p.to(torch.float64).clone() for p in ps]
                else:
                    for s, p in zip(state["sum"], ps):
                        s.add_(p.to(torch.float64))
                state["n"] += 1

        h = register_optimizer_step_post_hook(hook)
        try:
            super().fit(df, y)
        finally:
            h.remove()
        assert state["step"] == finetune.EPOCHS * spe and state["n"] == len(SWA_EPOCHS), state
        params = list(self.model.parameters())
        assert len(params) == len(state["sum"])
        self.plain = [p.detach().clone() for p in params]
        self.swa = [(s / state["n"]).to(p.dtype) for s, p in zip(state["sum"], params)]
        self.use(self.swa)
        return self

    def use(self, weights):
        with torch.no_grad():
            for p, w in zip(self.model.parameters(), weights):
                p.copy_(w)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--test", action="store_true", help="full-train fit only -> <name>_test.npy")
    ap.add_argument("--smoke", action="store_true", help="tiny run, writes nothing")
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(THREADS)
    tag = "swa" if args.seed_offset == 0 else f"swa_s{args.seed_offset}"
    ref = "ft_rank" if args.seed_offset == 0 else f"ft_rank_s{args.seed_offset}"
    name = f"{rankloss.NAME}_{tag}"
    cfg = rankloss.settings(argparse.Namespace(model=finetune.FT_MODEL, seed_offset=args.seed_offset,
                                               boundary=0.0, text="venue", freeze=0), name)
    cfg.update(averaging="swa_uniform_epoch_end", swa_epochs=list(SWA_EPOCHS), paired_with=ref)
    seed0 = SEED + args.seed_offset
    print(f"settings: {cfg}; {THREADS} threads", flush=True)
    tr = pd.read_csv(TRAIN_ENRICHED)
    y = tr["Label"].to_numpy()
    fold = np.load(OUT / "folds.npy")  # the folds ft_rank used (written by reading_priority.oof)
    assert (np.load(OUT / "ids_train.npy") == tr["id"].to_numpy().astype(str)).all()
    assert (np.load(OUT / "y.npy") == y).all()
    assert fold.shape == (len(tr),) and set(fold) == set(range(N_FOLDS))

    if args.smoke:
        a, b = np.where(fold != 0)[0][:96], np.where(fold == 0)[0][:64]
        m = SwaRankFineTuned(seed=seed0).fit(tr.iloc[a], y[a])
        p = m.predict(tr.iloc[b])
        m.use(m.plain)
        q = m.predict(tr.iloc[b])
        print(f"smoke ok: finite={np.isfinite(p).all()}, sd swa={p.std():.3f} plain={q.std():.3f}, "
              f"corr={np.corrcoef(p, q)[0, 1]:.4f} ({time.time() - t0:.0f}s)")
        return

    rankloss.check_meta(name, cfg)
    if args.test:
        te = pd.read_csv(TEST_ENRICHED)
        assert (np.load(OUT / "ids_test.npy") == te["id"].to_numpy().astype(str)).all()
        m = SwaRankFineTuned(seed=seed0).fit(tr, y)
        p = m.predict(te).astype(np.float64)
        m.use(m.plain)
        q = m.predict(te).astype(np.float64)
        assert p.shape == (len(te),) and np.isfinite(p).all()
        np.save(OUT / f"{name}_test.npy", p)
        np.save(OUT / f"tmp_{name}_plain_test.npy", q)
        rf = OUT / f"{ref}_test.npy"
        chk = f"plain vs {rf.name}: max|diff|={np.abs(q - np.load(rf)).max():.2e}" if rf.exists() else ""
        print(f"{name} test saved: sd={p.std():.3f}; {chk} ({time.time() - t0:.0f}s)", flush=True)
        return

    oof = np.full(len(tr), np.nan)
    for k in range(N_FOLDS):
        a, b = np.where(fold != k)[0], np.where(fold == k)[0]
        f, fp = OUT / f"tmp_{name}_fold{k}.npy", OUT / f"tmp_{name}_plain_fold{k}.npy"
        if f.exists() and fp.exists():
            p, q, note = np.load(f), np.load(fp), "cached"
        else:
            t1 = time.time()
            m = SwaRankFineTuned(seed=seed0 + k).fit(tr.iloc[a], y[a])
            p = m.predict(tr.iloc[b]).astype(np.float64)
            m.use(m.plain)
            q = m.predict(tr.iloc[b]).astype(np.float64)
            for arr, dst in ((q, fp), (p, f)):
                tmp = dst.with_name(dst.stem + ".part.npy")
                np.save(tmp, arr)
                os.replace(tmp, dst)
            note = f"{time.time() - t1:.0f}s, {pairwise_loss.empty} batches without a pair"
        assert p.shape == (len(b),) and np.isfinite(p).all()
        oof[b] = p
        ref_k = np.load(OUT / f"tmp_{ref}_fold{k}.npy")
        rho, auc = metrics(p, y[b])
        rho0, auc0 = metrics(ref_k, y[b])
        print(f"fold {k}: swa spearman={rho:.4f} auc={auc:.4f} | {ref} spearman={rho0:.4f} auc={auc0:.4f} | "
              f"plain vs {ref} max|diff|={np.abs(q - ref_k).max():.2e} ({note})", flush=True)
    assert np.isfinite(oof).all()
    np.save(OUT / f"{name}_oof.npy", oof)
    base = np.load(OUT / f"{ref}_oof.npy")
    for label, v in ((name, oof), (ref, base)):
        zf = v.copy()
        for k in range(N_FOLDS):
            zf[fold == k] = z(v[fold == k])
        print(f"{label:<18} OOF spearman/auc raw={metrics(v, y)[0]:.4f}/{metrics(v, y)[1]:.4f}  "
              f"z-scored per fold={metrics(zf, y)[0]:.4f}/{metrics(zf, y)[1]:.4f}")
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
