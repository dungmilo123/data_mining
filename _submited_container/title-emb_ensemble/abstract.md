# title-emb_ensemble (v1, baseline)

**Method.** Four regressors predict the rating (1-5 scale) from the title; their predictions are
averaged with weights Ridge 1.0, SVR 0.5, kNN 0.5, logistic regression 0.5.

- **Features.** Title embeddings from six pretrained sentence models (all-MiniLM-L6-v2,
  all-mpnet-base-v2, allenai-specter, bge-base-en-v1.5, bge-large-en-v1.5, e5-large-v2), word (1-2)
  and char_wb (3-5) TF-IDF of the title, and a one-hot of venue, year, `is_paper`, `record_type`,
  `paper_type`, `publication_status`.
- **Models.** Ridge (alpha 8, all features), RBF SVR (C 1, epsilon 0.3, embeddings + one-hot),
  similarity-weighted kNN on bge-large (k 50), multinomial logistic regression (C 2) used as an
  expected rating.
- Non-papers (`is_paper == False`: proceedings, front matter) are pushed below every paper.

**Selection policy.** Papers whose blended score is at or below a cutoff get priority 0. The cutoff
maximises the competition metric on the 5-fold out-of-fold blend (`baseline.best_cutoff`, seed 42).
The rest are mapped to (0, 10] in score order.

**Course technique.** Regression (Ridge, SVR, kNN) and classification (logistic regression).

## Files

| File | Purpose |
|---|---|
| `run.py` | Entry point. No arguments: build and validate `title-emb_ensemble.csv` from the `artifacts/oof/` cache. |
| `config.json` | Frozen recipe: components, weights, seed, folds, output name, `expected_md5`. |
| `title_emb/` | Model code: `blend.py` (cache blend, cutoff, CSV), `fit.py` (refit and nested CV without the cache), `cli.py`. |
| `tests/` | Config, documented weights, md5 reproduction from the cache. |
| `score.json` | Recorded scores and their status. |
| `title-emb_ensemble.csv` | The submission (596 rows, `id,priority`). |

Shared inputs: `src/reading_priority/{data,metric,baseline,embed,crossfit,oof}.py`, `datasets/`, and
`artifacts/` (title embeddings, `artifacts/oof/` component predictions).

## Run

```
uv sync --frozen
uv run --frozen python _submited_container/title-emb_ensemble/run.py              # CSV from the cache
uv run --frozen python _submited_container/title-emb_ensemble/run.py score        # cross-fit score
uv run --frozen python _submited_container/title-emb_ensemble/run.py fit          # refit without the cache, ~10 min
uv run --frozen python _submited_container/title-emb_ensemble/run.py nested-cv    # nested 5x3 CV, ~100 min
uv run --frozen python _submited_container/title-emb_ensemble/run.py --out PATH   # write the CSV elsewhere
uv run --frozen python -m unittest discover -s _submited_container/title-emb_ensemble/tests -v
```

Missing cache components are fitted first (`reading_priority.oof`, resumable). `DM_ARTIFACTS=<dir>`
uses another cache folder.

## Status

From-scratch reproduction finished 2026-11-12 (empty `DM_ARTIFACTS=artifacts_uv`, uv env): cross-fit score identical per fold, 373 positives, same selection and order; fresh md5 `d5c82307775e6f96c3bfa94e53f87aa4` differs only by float noise (29 rows, max 1e-6), see `score.json` → `reproduction`.

Re-run from the artifacts cache on 2026-11-11 under the uv environment: the CSV has md5
`e2cea76b9e91262917360ca2884db314` (= `expected_md5`, identical to the earlier
`submission_baseline.csv`), and `run.py score` gives the cross-fit numbers below.

| Evidence | Score | Q | R | Notes |
|---|---:|---:|---:|---|
| Cross-fit CV (5 folds, seed-0 folds, cutoff tuned on the other 4) | 0.6518 | 0.5443 | 0.8155 | per fold 0.6486 / 0.6617 / 0.6516 / 0.6457 / 0.6513 |
| Nested 5x3 CV | 0.652 | 0.554 | 0.794 | fold std 0.002; copied from the project notes, not re-run (~100 min) |
| Public LB (298 rows) | 0.66185 | | | external feedback, not used for tuning |

Test selection: 373 of 596 papers (62.6%) get a positive priority. Superseded by v2 and v3a.
