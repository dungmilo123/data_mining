# rank-ft-3avg_ensemble (v3c, main submission)

**Method.** v3a (`rank-ft-minilm_ensemble`) with its single ranking fine-tune replaced by the
average of three ranking fine-tunes, each calibrated separately and weighted 2.5 / 3:

- `ft_rank`: all-MiniLM-L6-v2, seed offset 0 (the v3a component),
- `ft_rank_s100`: all-MiniLM-L6-v2, seed offset 100,
- `ft_rank_bges`: BAAI/bge-small-en-v1.5, seed offset 0.

All three use `"<venue> | <title>"` and the gain-weighted pairwise loss of `reading_priority.rankloss`;
the v1 part (Ridge 1.0, SVR 0.5, kNN 0.5, logistic regression 0.5) is unchanged. Calibration
(`crossfit.calibrate_oof` / `calibrate_test`), blend and cutoff as in v3a. Rationale: variance
reduction over seeds and backbones, not a measured gain. The candidate was fixed before any
public-LB feedback; that feedback was not used to build or tune it.

**Selection policy.** Cutoff for priority 0 tuned on the full 5-fold OOF blend
(`baseline.best_cutoff`, seed 42); the rest mapped to (0, 10] in score order, all positive priorities
distinct.

**Course technique.** Regression (Ridge, SVR, kNN, fine-tuned scorers) and classification
(logistic regression).

## Files

| File | Purpose |
|---|---|
| `run.py` | Entry point. No arguments: build and validate `rank-ft-3avg_ensemble.csv` from the `artifacts/oof/` cache. |
| `config.json` | Frozen recipe: weights, settings of the three ranking components (checked against their `artifacts/oof/<name>_meta.json`), `expected_md5`. |
| `rank_ft3/` | Model code: `blend.py` (calibration, blend, cutoff, CSV), `cli.py`. |
| `tests/` | Config, documented weights, stored fine-tune settings, md5 reproduction from the cache. |
| `score.json` | Recorded scores and their status. |
| `rank-ft-3avg_ensemble.csv` | The submission (596 rows, `id,priority`). |

## Run

```
uv sync --frozen
uv run --frozen python _submited_container/rank-ft-3avg_ensemble/run.py              # CSV from the cache
uv run --frozen python _submited_container/rank-ft-3avg_ensemble/run.py score        # cross-fit score
uv run --frozen python _submited_container/rank-ft-3avg_ensemble/run.py --out PATH   # write the CSV elsewhere
uv run --frozen python -m unittest discover -s _submited_container/rank-ft-3avg_ensemble/tests -v
```

Missing components are fitted first, one after the other in one process
(`scripts/finetune_rank.py --tag s100 --seed-offset 100`, `--tag bges --model BAAI/bge-small-en-v1.5`;
measured 31 + 60 min OOF and 9 + 15 min test on CPU on top of v3a in the 2026-11-12 uv reproduction).

## Status

From-scratch reproduction finished 2026-11-12 (empty `DM_ARTIFACTS=artifacts_uv`, uv env): cross-fit score identical per fold, 355 positives, same selection and order; fresh md5 `a575fd59e72b3cf5763f3056db235455` differs only by float noise (19 rows, max 1e-6), see `score.json` → `reproduction`.

Re-run from the artifacts cache on 2026-11-11 under the uv environment: md5
`03e6108d7b5453f440449e30cd54def4` (= `expected_md5`, identical to `submission_v3c.csv`).
Uploaded to Kaggle; public score 0.67141 (user-reported 2026-11-11). **Main submission** since
2026-11-11; v3a (`rank-ft-minilm_ensemble`) is kept as the fallback.

| Evidence | Score | Q | R | Notes |
|---|---:|---:|---:|---|
| Cross-fit CV (5 folds, seed-0 folds, cutoff tuned on the other 4) | 0.6604 | 0.5571 | 0.8118 | per fold 0.6514 / 0.6661 / 0.6618 / 0.6622 / 0.6606; worse than v3a on fold 0 |
| Paired bootstrap vs v3a | +0.0012 ± 0.0026 | | | wins 65% of 100 within-fold resamples; Spearman 0.6651 vs 0.6609, AUC(y>1) 0.8246 vs 0.8223; copied from the project notes, not re-run |
| Public LB (298 rows) | 0.67141 | | | user-reported 2026-11-11, not used for tuning; private unknown; v3a 0.66804 (+0.0034) |

Indistinguishable from v3a (noise): cross-fit +0.0007, bootstrap +0.0012 ± 0.0026 (wins 65%), and the
public +0.0034 points the same way but is within noise (one public score on 298 rows has SD ≈ 0.02;
one cross-fit score on 2,494 rows has SD ≈ 0.007). Chosen as main for lower variance across seeds and
backbones, not for a measured gain; public feedback only confirmed a candidate fixed beforehand. Test selection: 355 of 596 papers (59.6%); vs v3a: Spearman 0.985,
349 shared selections, 6 only here, 14 only in v3a.

Caveat (all ranking blends): each fold's OOF calibration map is fitted on the other folds, which
include the fold being scored in the cross-fit score: a tiny second-order leak, the same for all
variants.
