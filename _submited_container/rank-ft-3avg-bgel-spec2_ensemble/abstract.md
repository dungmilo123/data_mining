# rank-ft-3avg-bgel-spec2_ensemble (v3e, candidate)

**Method.** v3d (`rank-ft-3avg-bgel_ensemble`) unchanged, plus one extra ranking fine-tune at weight 1:

- v1 part: Ridge 1.0, SVR 0.5, kNN 0.5, logistic regression 0.5 (title embeddings + TF-IDF + metadata),
- `ft_rank`: all-MiniLM-L6-v2, seed offset 0, weight 2.5 / 3,
- `ft_rank_s100`: all-MiniLM-L6-v2, seed offset 100, weight 2.5 / 3,
- `ft_rank_bges`: BAAI/bge-small-en-v1.5, seed offset 0, weight 2.5 / 3,
- `ft_rank_bgel_f12`: BAAI/bge-large-en-v1.5 with the embeddings and first 12 of 24 layers frozen
  (`freeze 12`), seed offset 0, weight 1,
- `ft_rank_spec2` (new): allenai/specter2_base (Apache-2.0), not frozen, seed offset 0, weight 1.

All ranking fine-tunes use `"<venue> | <title>"` and the gain-weighted pairwise loss of
`reading_priority.rankloss` (4 epochs, lr 3e-5, batch 16, max_len 64). Each ranking component gets its
own calibration map (`crossfit.calibrate_oof` / `calibrate_test`), as in v3c and v3d.

**Selection policy.** Cutoff for priority 0 tuned on the full 5-fold OOF blend
(`baseline.best_cutoff`, seed 42; cutoff 1.987); the rest mapped to (0, 10] in score order, all
positive priorities distinct.

**Course technique.** Regression (Ridge, SVR, kNN, fine-tuned scorers) and classification
(logistic regression).

## Files

| File | Purpose |
|---|---|
| `run.py` | Entry point. No arguments: build and validate `rank-ft-3avg-bgel-spec2_ensemble.csv` from the `artifacts/oof/` cache. |
| `config.json` | Frozen recipe: weights, settings of the five ranking components (checked against their `artifacts/oof/<name>_meta.json`, including `freeze`), `expected_md5`. |
| `rank_ft3s/` | Model code: `blend.py` (calibration, blend, cutoff, CSV), `cli.py`. |
| `tests/` | Config, documented weights, meta-mismatch refusal, stored fine-tune settings, CSV contract, md5 reproduction from the cache. Nothing is trained. |
| `score.json` | Recorded scores and their status. |
| `rank-ft-3avg-bgel-spec2_ensemble.csv` | The submission (596 rows, `id,priority`). |

## Run

```
uv sync --frozen
uv run --frozen python _submited_container/rank-ft-3avg-bgel-spec2_ensemble/run.py              # CSV from the cache
uv run --frozen python _submited_container/rank-ft-3avg-bgel-spec2_ensemble/run.py score        # cross-fit score
uv run --frozen python _submited_container/rank-ft-3avg-bgel-spec2_ensemble/run.py --out PATH   # write the CSV elsewhere
uv run --frozen python -m unittest discover -s _submited_container/rank-ft-3avg-bgel-spec2_ensemble/tests -v
```

Missing components are fitted first, as in v3c and v3d (`oof.ensure`, `rankloss.ensure`; a component
whose stored settings differ from `config.json` is refused). To build all components explicitly
(prerequisites first: title embeddings and the v1 part's OOF cache; then `ft_rank`, `ft_rank_s100`,
`ft_rank_bges`, `ft_rank_bgel_f12`, `ft_rank_spec2`, each OOF and full-train `--test` fit):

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
# Colab T4 (~5.5 min OOF + 1.5 min test):
uv run --frozen python scripts/finetune_rank.py --tag spec2 --model allenai/specter2_base
uv run --frozen python scripts/finetune_rank.py --tag spec2 --model allenai/specter2_base --test
uv run --frozen python _submited_container/rank-ft-3avg-bgel-spec2_ensemble/run.py
```

`ft_rank_bgel_f12` and `ft_rank_spec2` were trained on a Colab T4. `run.py` would fit them on CPU if
their `_oof.npy` / `_test.npy` files were missing, but this is not advised on the 8 GB CPU machine (at
least 1 GB RAM must stay free). Fit them on Colab and copy the files into `artifacts/oof/`.

## Status

Built from the `artifacts/` cache on 2026-11-26 under the uv environment: md5
`abb2bddf61f77afe337a8e5c820a722d` (= `expected_md5`), identical to
`artifacts/experiments/candidates/v3d_spec2.csv` from `experiments/make_candidates_r3.py`, which was
uploaded to Kaggle: public score 0.66215 (user-reported 2026-11-26). **Candidate, not the main
submission**: v3c (`rank-ft-3avg_ensemble`) stays main. This container was added on the user's request.

| Evidence | Score | Q | R | Notes |
|---|---:|---:|---:|---|
| Cross-fit CV (5 folds, seed-0 folds, cutoff tuned on the other 4) | 0.6626 | 0.5537 | 0.8256 | per fold 0.6600 / 0.6611 / 0.6671 / 0.6645 / 0.6604; v3d 0.6620 (0.6564 / 0.6653 / 0.6658 / 0.6616 / 0.6611), v3c 0.6604; re-run 2026-11-26 |
| Paired bootstrap vs v3d | +0.0007 ± 0.0027 | | | wins 67% of 100 within-fold resamples; copied from `artifacts/experiments/colab_round3/score_all.log`, not re-run |
| Fold-seed robustness (StratifiedKFold seeds 1 / 2) | pending | | | not run: no Colab T4 was available (`artifacts/experiments/multiseed/spec2_robustness.log`) |
| Public LB (298 rows) | 0.66215 | | | user-reported 2026-11-26, not used to build or tune it; v3d 0.67252, v3c 0.67141; private unknown |

**Verdict: within noise.** Cross-fit +0.0006 vs v3d, but 2 of 5 folds are worse (folds 1 and 4), so it
fails the pre-declared rule (at most 1 fold worse); the bootstrap cannot separate it from v3d, and the
gain is far below the project's +0.005 switching bar. The public scores (0.66215 vs v3d 0.67252 and
v3c 0.67141) all lie within public noise (SD ≈ 0.02 on 298 rows). The component and weight 1 were
picked on the same training rows (optimistic). Test selection: 372 of 596 papers (62.4%); vs v3d:
Spearman 0.987, 348 shared selections, 24 only here, 2 only in v3d.

Not reproduced from scratch: v3e was not part of the 2026-11-12 from-scratch reproduction, and its
`expected_md5` is tied to the recorded `artifacts/` cache (a fresh run would match only up to float
noise). This container was created after the candidate's public score was known; the candidate itself
(component and weight 1) was fixed on cross-fit evidence before the upload and was not tuned on public
feedback. Caveat (all ranking blends): each fold's OOF calibration map is fitted on the other folds,
which include the fold being scored: a tiny second-order leak, the same for all variants.
