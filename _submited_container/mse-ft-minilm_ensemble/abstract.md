# mse-ft-minilm_ensemble (v2)

**Method.** The v1 ensemble (Ridge 1.0, SVR 0.5, kNN 0.5, logistic regression 0.5 on title
embeddings + title TF-IDF + metadata one-hot; see `title-emb_ensemble`) plus a fine-tuned title
regressor at weight 2.5, as much as the other four together.

- **Fine-tuned regressor.** `sentence-transformers/all-MiniLM-L6-v2` + mean pooling + a linear head,
  trained with MSE on `"<venue> | <title>"` -> Label (4 epochs, lr 3e-5, batch 16, max length 64,
  linear warm-up/decay; `reading_priority.finetune`). Fold k is fitted with seed 42 + k, the
  full-train fit with seed 42.
- Blend: weighted mean on the label scale; non-papers pushed below every paper.

**Selection policy.** Cutoff for priority 0 tuned on the full 5-fold OOF blend
(`baseline.best_cutoff`, seed 42); the rest mapped to (0, 10] in score order.

**Course technique.** Regression (Ridge, SVR, kNN, fine-tuned regressor) and classification
(logistic regression).

## Files

| File | Purpose |
|---|---|
| `run.py` | Entry point. No arguments: build and validate `mse-ft-minilm_ensemble.csv` from the `artifacts/oof/` cache. |
| `config.json` | Frozen recipe: components, weights, seeds, output name, `expected_md5`, `legacy_md5` + `legacy_note`. |
| `mse_ft/` | Model code: `blend.py` (cache blend, cutoff, CSV), `train_v2.py` (full run without the cache), `cli.py`. |
| `tests/` | Config, documented weights, md5 reproduction from the cache. |
| `score.json` | Recorded scores and their status. |
| `mse-ft-minilm_ensemble.csv` | The submission (596 rows, `id,priority`). |

Shared inputs: `src/reading_priority/{data,metric,baseline,embed,finetune,parallel,crossfit,oof}.py`,
`datasets/`, `artifacts/`. `notebooks/colab_v2.ipynb` runs `run.py train` on Colab.

## Run

```
uv sync --frozen
uv run --frozen python _submited_container/mse-ft-minilm_ensemble/run.py              # CSV from the cache
uv run --frozen python _submited_container/mse-ft-minilm_ensemble/run.py score        # cross-fit score
uv run --frozen python _submited_container/mse-ft-minilm_ensemble/run.py train        # full run, ~60 min on CPU
uv run --frozen python _submited_container/mse-ft-minilm_ensemble/run.py --out PATH   # write the CSV elsewhere
uv run --frozen python -m unittest discover -s _submited_container/mse-ft-minilm_ensemble/tests -v
```

## Status

From-scratch reproduction finished 2026-11-12 (empty `DM_ARTIFACTS=artifacts_uv`, uv env): cross-fit score identical per fold, 377 positives, same selection and order; fresh md5 `b3604a649d0e34b4cd5db6cda1bba544` differs only by float noise (177 rows, max 4e-6), see `score.json` → `reproduction`.

Re-run from the artifacts cache on 2026-11-11 under the uv environment: md5
`f22381f29d36dc9b66e5cdc2f77cbcbe` (= `expected_md5`).

**The CSV is the cache rebuild, not the uploaded file.** The uploaded `submission_v2.csv`
(`legacy_md5` `7314ca057015e8f9b94bb8f4ee18c4b6`, public LB 0.66478) came from an earlier
`train_v2.py` run; `artifacts/oof/` comes from a later run whose predictions differ by float noise.
Both files select the same 377 papers in the same order (Spearman 1.0 over all 596 rows; priorities
within 4e-6). `run.py train` refits everything (about 60 min), but its md5 is not expected to match
either value exactly, so it does not replace this CSV: a result with another md5 is refused here,
saved to `<ARTIFACTS>/csv/mse-ft-minilm_ensemble.csv` instead, and the run exits with code 1 (with
`--out PATH` or `DM_ARTIFACTS` set it goes there directly). Only `run.py train --force` overwrites the
committed CSV.

| Evidence | Score | Q | R | Notes |
|---|---:|---:|---:|---|
| Cross-fit CV (5 folds, seed-0 folds, cutoff tuned on the other 4) | 0.6565 | 0.5500 | 0.8151 | per fold 0.6513 / 0.6644 / 0.6582 / 0.6547 / 0.6542; better than v1 (0.6518) on all 5 folds |
| Public LB (298 rows) | 0.66478 | | | uploaded `submission_v2.csv`; external feedback, not used for tuning |

Test selection: 377 of 596 papers (63.3%). Superseded by v3a.
