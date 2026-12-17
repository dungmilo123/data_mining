# rank-ft-3avg-bgel-spec2ad-b05_ensemble (v3g, candidate)

**Method.** v3d (`rank-ft-3avg-bgel_ensemble`) unchanged, plus one kernel member at weight 1.0:

- v1 part: Ridge 1.0, SVR 0.5, kNN 0.5, logistic regression 0.5 (title embeddings + TF-IDF + metadata),
- `ft_rank`, `ft_rank_s100` (all-MiniLM-L6-v2, seed offsets 0 / 100), `ft_rank_bges` (bge-small-en-v1.5): 2.5 / 3 each,
- `ft_rank_bgel_f12`: bge-large-en-v1.5 ranking fine-tune, first 12 of 24 layers frozen, weight 1,
- `spec2ad_mean_b05` (new): SVR (`C=3`, `epsilon=0.01`, precomputed kernel) on the mean of two RBF kernels, one per SPECTER2
  task adapter (`allenai/specter2` proximity and `allenai/specter2_regression` on `allenai/specter2_base`, Apache-2.0).
  Inputs are L2-normalized [CLS] title embeddings; `gamma = 1 / (d * Var(train vectors))` per adapter.
  Target `(g + b * [y > 1]) / (1 + b)` with `g = (y - 1) / 4` and bonus `b = 0.5`. Fitted per cross-fit fold and on the
  full train; computed in memory on every run (seconds). Weight 1.0.

Every ranking and kernel component gets its own calibration map (`crossfit.calibrate_oof` / `calibrate_test`).

**Origin of the idea.** The SPECTER2 adapter kernel and the y > 1 target bonus come from another team's repository
(public 0.67610). Our code, embeddings and protocol are our own: `scripts/embed_specter2_adapters.py` recomputes the
embeddings (cosine 0.998 median with theirs), `rank_ft3kb/spec2ad.py` implements the member. Their full model scored
0.6565 / 0.6553 / 0.6537 on our three fold splits vs v3d 0.6620 / 0.6600 / 0.6577 (`experiments/exp_ref_specter2.py`).

**Selection policy.** Cutoff for priority 0 tuned on the full 5-fold OOF blend (`baseline.best_cutoff`, seed 42;
cutoff 1.955, 390 of 596 selected); the rest mapped to (0, 10] in score order, all positive priorities distinct.

**Course technique.** Regression (Ridge, SVR, kernel SVR, kNN, fine-tuned scorers) and classification
(logistic regression).

## Files

| File | Purpose |
|---|---|
| `run.py` | Entry point. No arguments: build and validate `rank-ft-3avg-bgel-spec2ad-b05_ensemble.csv` from the `artifacts/oof/` cache and the SPECTER2 adapter embeddings. |
| `config.json` | Frozen recipe: weights, ranking component settings (checked against `artifacts/oof/<name>_meta.json`), kernel component settings, `expected_md5`. |
| `rank_ft3kb/` | Model code: `blend.py` (calibration, blend, cutoff, CSV), `spec2ad.py` (kernel SVR member), `cli.py`. |
| `tests/` | Config, documented weights, kernel member units, meta-mismatch refusal, CSV contract, md5 reproduction. Nothing is trained. |
| `score.json` | Recorded scores and their status. |
| `rank-ft-3avg-bgel-spec2ad-b05_ensemble.csv` | The submission (596 rows, `id,priority`). |

## Run

```
uv sync --frozen
uv run --frozen --with adapters==1.3.0 python scripts/embed_specter2_adapters.py   # once, ~7 min CPU, needs internet
uv run --frozen python _submited_container/rank-ft-3avg-bgel-spec2ad-b05_ensemble/run.py              # CSV from the cache
uv run --frozen python _submited_container/rank-ft-3avg-bgel-spec2ad-b05_ensemble/run.py score        # cross-fit score
uv run --frozen python -m unittest discover -s _submited_container/rank-ft-3avg-bgel-spec2ad-b05_ensemble/tests -v
```

The other components come from the v3d chain (see `rank-ft-3avg-bgel_ensemble/abstract.md`); missing ones are fitted
by `run.py` (fit bge-large on Colab).

## Status

Candidate (round 4, 2026-12-11). Cross-fit 0.6644 (Q 0.5485, R 0.8429) vs v3d 0.6620; paired bootstrap vs v3d +0.0026 ± 0.0023 (wins 87%);
three fold splits (42 / 1 / 2) 0.6644 / 0.6582 / 0.6573 vs v3d 0.6620 / 0.6600 / 0.6577 (mean -0.0000). Verdict: within noise: best seed-42 result recorded (+0.0024, 1 fold worse, bootstrap win 87%) and the other team's target recipe, but the gain vanishes on fold splits 1 and 2 (mean delta 0.0000). Public LB: not submitted yet.
