# rank-ft-3avg-bgel_ensemble (v3d, candidate / second pick)

**Method.** v3c (`rank-ft-3avg_ensemble`) unchanged, plus one extra ranking fine-tune at weight 1:

- v1 part: Ridge 1.0, SVR 0.5, kNN 0.5, logistic regression 0.5 (title embeddings + TF-IDF + metadata),
- `ft_rank`: all-MiniLM-L6-v2, seed offset 0, weight 2.5 / 3,
- `ft_rank_s100`: all-MiniLM-L6-v2, seed offset 100, weight 2.5 / 3,
- `ft_rank_bges`: BAAI/bge-small-en-v1.5, seed offset 0, weight 2.5 / 3,
- `ft_rank_bgel_f12` (new): BAAI/bge-large-en-v1.5 with the embeddings and first 12 of 24 layers
  frozen (`freeze 12`), seed offset 0, weight 1.

All ranking fine-tunes use `"<venue> | <title>"` and the gain-weighted pairwise loss of
`reading_priority.rankloss` (4 epochs, lr 3e-5, batch 16, max_len 64). Each ranking component gets its
own calibration map (`crossfit.calibrate_oof` / `calibrate_test`), as in v3c.

**Selection policy.** Cutoff for priority 0 tuned on the full 5-fold OOF blend
(`baseline.best_cutoff`, seed 42; cutoff 2.044); the rest mapped to (0, 10] in score order, all
positive priorities distinct.

**Course technique.** Regression (Ridge, SVR, kNN, fine-tuned scorers) and classification
(logistic regression).

## Files

| File | Purpose |
|---|---|
| `run.py` | Entry point. No arguments: build and validate `rank-ft-3avg-bgel_ensemble.csv` from the `artifacts/oof/` cache. |
| `config.json` | Frozen recipe: weights, settings of the four ranking components (checked against their `artifacts/oof/<name>_meta.json`, including `freeze`), `expected_md5`. |
| `rank_ft3l/` | Model code: `blend.py` (calibration, blend, cutoff, CSV), `cli.py`. |
| `tests/` | Config, documented weights, meta-mismatch refusal, stored fine-tune settings, CSV contract, md5 reproduction from the cache. Nothing is trained. |
| `score.json` | Recorded scores and their status. |
| `rank-ft-3avg-bgel_ensemble.csv` | The submission (596 rows, `id,priority`). |

## Run

```
uv sync --frozen
uv run --frozen python _submited_container/rank-ft-3avg-bgel_ensemble/run.py              # CSV from the cache
uv run --frozen python _submited_container/rank-ft-3avg-bgel_ensemble/run.py score        # cross-fit score
uv run --frozen python _submited_container/rank-ft-3avg-bgel_ensemble/run.py --out PATH   # write the CSV elsewhere
uv run --frozen python -m unittest discover -s _submited_container/rank-ft-3avg-bgel_ensemble/tests -v
```

Missing components are fitted first, as in v3c (`oof.ensure`, `rankloss.ensure`; a component whose
stored settings differ from `config.json` is refused). To build all components explicitly (prerequisites
first: title embeddings and the v1 part's OOF cache; then `ft_rank`, `ft_rank_s100`, `ft_rank_bges`,
`ft_rank_bgel_f12`, each OOF and full-train `--test` fit):

```
uv run --frozen python scripts/embed.py
uv run --frozen python scripts/oof_cache.py
uv run --frozen python scripts/finetune_rank.py
uv run --frozen python scripts/finetune_rank.py --test
uv run --frozen python scripts/finetune_rank.py --tag s100 --seed-offset 100
uv run --frozen python scripts/finetune_rank.py --tag s100 --seed-offset 100 --test
uv run --frozen python scripts/finetune_rank.py --tag bges --model BAAI/bge-small-en-v1.5
uv run --frozen python scripts/finetune_rank.py --tag bges --model BAAI/bge-small-en-v1.5 --test
# Colab T4 (~2 min/fold), > 2 GB RAM:
uv run --frozen python scripts/finetune_rank.py --tag bgel_f12 --model BAAI/bge-large-en-v1.5 --freeze 12
uv run --frozen python scripts/finetune_rank.py --tag bgel_f12 --model BAAI/bge-large-en-v1.5 --freeze 12 --test
uv run --frozen python _submited_container/rank-ft-3avg-bgel_ensemble/run.py
```

`ft_rank_bgel_f12` was trained on a Colab T4.

`run.py` would fit it on CPU if `ft_rank_bgel_f12_oof.npy` / `_test.npy` were missing, but this is not
advised on the 8 GB CPU machine: bge-large needs more than 2 GB RAM and at least 1 GB must stay free.
Fit it on Colab and copy the files into `artifacts/oof/`.

## Status

Built from the `artifacts/` cache on 2026-11-25 under the uv environment: md5
`1afc9b00adc0ca4da500a7a9551d64b4` (= `expected_md5`), identical to
`artifacts/experiments/candidates/v3c_bgelf12.csv` from `experiments/make_candidates.py`, which was
uploaded to Kaggle: public score 0.67252 (v3c 0.67141). **Candidate / second pick**: v3c
(`rank-ft-3avg_ensemble`) stays the main submission unless the user decides otherwise.

| Evidence | Score | Q | R | Notes |
|---|---:|---:|---:|---|
| Cross-fit CV (5 folds, seed-0 folds, cutoff tuned on the other 4) | 0.6620 | 0.5540 | 0.8237 | per fold 0.6564 / 0.6653 / 0.6658 / 0.6616 / 0.6611; v3c 0.6604; re-run 2026-11-25 |
| Fold-seed robustness (StratifiedKFold seeds 42 / 1 / 2) | 0.6620 / 0.6600 / 0.6577 | | | v3c 0.6604 / 0.6576 / 0.6568; mean +0.0017, corrected t 1.08; copied from the project notes |
| Paired bootstrap vs v3c | +0.0004 ± 0.0023 | | | wins 61% of 100 within-fold resamples; copied from the project notes |
| Paired 298-row subsets vs v3c | SD of difference 0.0041 | | | candidate ahead in 63%; copied from the project notes |
| Public LB (298 rows) | 0.67252 | | | user-reported, not used for tuning; v3c 0.67141; private unknown |

**Verdict: within noise.** The sign is consistent (≥ v3c on all three fold splits), but every gain is
below the project's +0.005 switching bar and the bootstrap / paired subsets cannot separate it from
v3c; the public +0.0011 is far inside public noise (SD ≈ 0.02 on 298 rows). The weight 1 and the
component were picked on the same training rows (optimistic). Test selection: 350 of 596 papers
(58.7%); vs v3c: Spearman 0.988, 342 shared selections, 8 only here, 13 only in v3c.

Not reproduced from scratch: v3d was not part of the 2026-11-12 from-scratch reproduction, and its
`expected_md5` is tied to the recorded `artifacts/` cache (a fresh run would match only up to float
noise, as for v3c). This container was created after the candidate's public score was known; the
candidate itself (component and weight 1) was fixed on cross-fit evidence before the upload and was not
tuned on public feedback. Caveat (all ranking blends): each fold's OOF calibration
map is fitted on the other folds, which include the fold being scored: a tiny second-order leak, the
same for all variants.
