# rank-ft-minilm_ensemble (v3a, fallback; previous main submission)

**Method.** The v1 ensemble (Ridge 1.0, SVR 0.5, kNN 0.5, logistic regression 0.5 on title
embeddings + title TF-IDF + metadata one-hot) plus a MiniLM title model fine-tuned with a ranking
loss, at weight 2.5. It is v2 with the MSE fine-tune replaced by the ranking fine-tune.

- **Ranking fine-tune (`ft_rank`).** `sentence-transformers/all-MiniLM-L6-v2` on
  `"<venue> | <title>"`, same architecture and schedule as the v2 regressor (4 epochs, lr 3e-5,
  batch 16), but trained with a gain-weighted pairwise logistic loss: for every pair with
  y_i > y_j in a batch, `(y_i - y_j) * softplus(-(s_i - s_j))` (`reading_priority.rankloss`).
- **Calibration without test labels.** Ranking scores have no label scale. OOF rows: z-score per
  fold, then a linear map to the label fitted on the other folds. Test rows: z-score over the 596
  test scores, then the linear map fitted on all OOF rows (`crossfit.calibrate_oof` /
  `calibrate_test`).
- Blend: weighted mean on the label scale; non-papers pushed below every paper.

**Selection policy.** Cutoff for priority 0 tuned on the full 5-fold OOF blend
(`baseline.best_cutoff`, seed 42); the rest mapped to (0, 10] in score order, all positive priorities
distinct.

**Course technique.** Regression (Ridge, SVR, kNN, fine-tuned scorer) and classification (logistic
regression).

## Files

| File | Purpose |
|---|---|
| `run.py` | Entry point. No arguments: build and validate `rank-ft-minilm_ensemble.csv` from the `artifacts/oof/` cache. |
| `config.json` | Frozen recipe: weights, ranking-component settings (checked against `artifacts/oof/ft_rank_meta.json`), output name, `expected_md5`. |
| `rank_ft/` | Model code: `blend.py` (calibration, blend, cutoff, CSV), `cli.py`. |
| `tests/` | Config, documented weights, stored fine-tune settings, md5 reproduction from the cache. |
| `score.json` | Recorded scores and their status. |
| `rank-ft-minilm_ensemble.csv` | The submission (596 rows, `id,priority`). |

Shared inputs: `src/reading_priority/` (`data`, `metric`, `baseline`, `crossfit`, `oof`, `finetune`,
`rankloss`), `datasets/`, `artifacts/`. `notebooks/pipeline_v3a.ipynb` runs the whole chain.

## Run

```
uv sync --frozen
uv run --frozen python _submited_container/rank-ft-minilm_ensemble/run.py              # CSV from the cache
uv run --frozen python _submited_container/rank-ft-minilm_ensemble/run.py score        # cross-fit score
uv run --frozen python _submited_container/rank-ft-minilm_ensemble/run.py --out PATH   # write the CSV elsewhere
uv run --frozen python -m unittest discover -s _submited_container/rank-ft-minilm_ensemble/tests -v
```

A missing component is fitted first: the v1 models via `reading_priority.oof`, `ft_rank` via
`scripts/finetune_rank.py` (OOF ~34 min, test ~11 min on CPU, measured in the 2026-11-12 uv reproduction). A stored `ft_rank_meta.json` with other
settings is refused.

## Status

From-scratch reproduction finished 2026-11-12 (empty `DM_ARTIFACTS=artifacts_uv`, uv env): cross-fit score identical per fold, 363 positives, same selection and order; fresh md5 `704a9e591d4e84452d909e53094b6f34` differs only by float noise (20 rows, max 1e-6), see `score.json` → `reproduction`.

Re-run from the artifacts cache on 2026-11-11 under the uv environment: md5
`8594aa09088733a40d5db5ac42bcc5a3` (= `expected_md5`, identical to the uploaded
`submission_v3a.csv`). Main submission until 2026-11-11; since then the fallback, with v3c
(`rank-ft-3avg_ensemble`, public 0.67141) as the main submission.

| Evidence | Score | Q | R | Notes |
|---|---:|---:|---:|---|
| Cross-fit CV (5 folds, seed-0 folds, cutoff tuned on the other 4) | 0.6597 | 0.5561 | 0.8115 | per fold 0.6534 / 0.6644 / 0.6607 / 0.6611 / 0.6588; at least equal to v2 on all 5 folds |
| Paired bootstrap vs v2 | +0.0022 ± 0.0030 | | | wins 76% of 100 within-fold resamples, cutoff re-tuned; copied from the project notes, not re-run |
| Public LB (298 rows) | 0.66804 | | | external feedback, not used for tuning |

The gain over v2 is within noise (SD of one cross-fit score on 2,494 rows ≈ 0.007, of one public
score on 298 rows ≈ 0.02; seed choice alone moves it
~0.002). Test selection: 363 of 596 papers (60.9%).
