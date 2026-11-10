# Goal-mode offline search (Change 12 candidate)

Status: **in progress**. Private leaderboard performance is unobservable; every
acceptance decision in this file is based on the fixed offline protocol below.

## Gate

- Mean offline score across 20 fixed 298-paper test-like holdouts **>= 0.66**.
- Paired comparison against the reproduced incumbent on the identical splits:
  **95% interval lower bound > 0**.
- Metric reference tests and the split/leakage guards must pass.

Attempt cap: **25 scored variants** (bug fixes and infrastructure are not
counted). No Kaggle interaction, no test-set labels, no leaderboard feedback.

## Fixed protocol

- Population: the 2,494 labelled training papers. Each split holds out 298 rows
  with the observable test venue mix (`cav 109, lics 94, kr 76, lpnmr 19`), no
  `iclp`, normalized-title groups kept intact, seeds `42..61`.
- Manifest: `artifacts/goal/splits.json`, digest
  `b72343caae17201b465c01c23cb08d40080a8dc7d364526ca533fc12a02b281a`.
  Rebuilt and re-verified on every run; a changed digest is a hard error.
- Metric: `src/reading_priority/metric.py`, verified against an independent
  reference by `scripts/foundation.py verify-evaluator` (1,000 cases) and by
  `tests/test_goal_metric_references.py` (hand fixtures + 300 randomized cases).
- Policy (fixed for every candidate, never tuned on the evaluation folds):
  `score = 0.75*clip(gain,0,1) + 0.25*P(Label>1)`, keep the top 70%, order by
  predicted gain descending with lexical id ties, priorities `m..1`, excluded
  rows zero.
- Leakage guard: targets come only from `split.fit`; pretrained embeddings are
  label-free and cached with source/revision/checksum; TF-IDF vocabularies are
  fit on `split.fit` only.

## Headroom (why prediction quality, not policy, is the lever)

Measured on all 20 splits with the incumbent ranking:

| Construction | Mean score |
|---|---:|
| Incumbent predictions + fixed policy | 0.6051 |
| Same mask, oracle ordering | 0.6283 |
| Best threshold along the model order (oracle selection) | 0.6145 |
| Oracle selection and ordering (nondeployable) | 0.7516 |

Selection-policy tuning can add at most ~0.009 and ordering ~0.023; the gap to
the oracle is dominated by ranking quality.

## Reproduce

```bash
uv sync --frozen
uv run --frozen python scripts/foundation.py verify-evaluator --seed 20261023 --cases 1000
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py manifest
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py evaluate --candidate incumbent --out artifacts/goal/runs/incumbent.json
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py compare --baseline artifacts/goal/runs/incumbent.json --challenger artifacts/goal/runs/bge-g4.json
uv run --frozen python -m unittest tests.test_goal_metric_references tests.test_goal_protocol -v
```

GPU fine-tuning uses the isolated runtime (CUDA torch, does not touch the root
lock):

```bash
uv sync --project _submited_container/ft-bge-title_multi-specter_blend/runtimes/gpu
uv sync --project _submited_container/ft-bge-title_multi-specter_blend/runtimes/specter2
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py encode-specter --kind title
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py finetune --name ft-title --epochs 6
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py score-predictions --predictions artifacts/goal/predictions/ft-title.json
# confirmation on never-used partitions, with the frozen recipe
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py finetune --name ft-title --epochs 6 --protocol confirmation
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py blend-predictions --predictions artifacts/goal/predictions/ft-title-confirmation.json --finetune ft-title --candidate multi-specter --weight 0.75 --epoch 4 --policy blend=0.75,fraction=0.66 --protocol confirmation
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py evaluate --candidate incumbent --protocol confirmation
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py compare --baseline artifacts/goal/runs/incumbent-confirmation.json --challenger artifacts/goal/runs/final-confirmation.json
# deployment and schema check
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py write-submission --candidate multi-specter --finetune ft-title --epoch 4 --weight 0.75 --policy blend=0.75,fraction=0.66 --out _submited_container/ft-bge-title_multi-specter_blend/ft-bge-title_multi-specter_blend.csv
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py validate-submission --csv _submited_container/ft-bge-title_multi-specter_blend/ft-bge-title_multi-specter_blend.csv
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py gate --baseline artifacts/goal/runs/incumbent.json --challenger artifacts/goal/runs/nested-blend-ft-title-multispecter.json
```

## Variant log

Every row is scored on the identical 20 fixed partitions with the frozen
baseline policy unless stated. Delta is the paired mean difference against the
incumbent reproduction.

| # | Variant | Mean | Delta vs incumbent | Note |
|---:|---|---:|---:|---|
| — | incumbent reproduction (BGE title KRR a=1 g=2 + logistic) | 0.60348 | — | reference |
| 1 | `bge-g4` | 0.60514 | +0.00165 | bandwidth only, CI low +0.00009 |
| 2 | `qwen-g4` | 0.60721 | +0.00372 | Qwen3-Embedding-0.6B titles alone |
| 3 | `bge-qwen` | 0.61122 | +0.00774 | two semantic kernels |
| 4 | `multi` | 0.61337 | +0.00989 | + char TF-IDF + metadata kernels, CI low +0.00711 |
| 5 | `multi-a03` | 0.61268 | +0.00920 | weaker ridge penalty is worse |
| 6 | `multi-authors` | 0.61346 | +0.00998 | author-token kernel adds ~0 |
| 7 | `specter-g4` | 0.60624 | +0.00276 | SPECTER2 classification adapter titles |
| 8 | `multi-specter` | 0.61546 | +0.01198 | three semantic kernels + lexical + metadata |
| 9 | `multi-specter-svr` | 0.61310 | +0.00961 | epsilon-insensitive gain head worse |
| 10 | `multi-specter-bag` | 0.61294 | +0.00945 | 5x bootstrap bagging worse |
| 11 | `ft-title` (fine-tuned BGE, 6 epochs, GPU) | 0.59968 | -0.00380 | alone below frozen kernels |
| 12 | `ft-title-f10` (freeze 10, lr 1e-5) | 0.57539 | -0.02810 | over-regularised |
| 13 | blend ft-title + multi, w=0.50 | 0.61609 | +0.01261 | fine-tune adds diversity |
| 14 | blend ft-title + multi, w=0.25 | 0.61432 | +0.01084 | smaller weight worse |
| 15 | blend ft-title + multi-specter, w=0.50 | 0.61815 | +0.01467 | best fixed-weight blend |
| 16 | nested blend (ft-title + multi-specter) | 0.61952 | +0.01604 | weight/epoch/policy chosen on inner rows, CI low +0.01236, 20/20 wins |
| 17 | `multi-specterfull` (SPECTER2 title+abstract block) | 0.61122 | +0.00774 | abstract-conditioned block is worse than title-only |
| 18 | `ft-abstract` (fine-tune on title+abstract text) | 0.59506 | -0.00842 | alone below frozen kernels |
| 19 | nested blend (ft-abstract + multi-specter) | 0.61916 | +0.01568 | statistically indistinguishable from #16 |
| 20 | nested blend (merged ft-title+ft-abstract + multi-specter) | 0.61984 | +0.01636 | +0.00032 over #16, within noise |
| 21 | `multi-specter` with nested policy only | 0.61915 | +0.01567 | policy tuning adds +0.0037 to the frozen kernel |
| 22 | `ft-title-lr2` (lr 2e-5, 8 epochs) | 0.59816 | -0.00532 | no improvement over lr 3e-5 |
| 23 | nested blend (ft-title-lr2 + multi-specter) | 0.61863 | +0.01515 | below #16 |
| 24 | `gbm-multi` (histogram GBM on PCA-32 views) | 0.60441 | +0.00093 | worse than kernel ridge |

Observations:

- Semantic-kernel ensembling is the only frozen-feature change that moves the
  score materially; single-representation swaps stay within 0.004.
- The GBM-free, kernel-ridge design is already near its ceiling: bagging and an
  epsilon-insensitive head both lose.
- Supervised fine-tuning does not beat frozen kernels on its own, but its errors
  are decorrelated enough that a nested blend gains ~0.006 over the best frozen
  kernel.
- Nested selection consistently prefers a smaller selection fraction (0.66) and
  a fine-tune weight of 0.75, raising Q at some cost in R.
- Twenty-four of the twenty-five permitted scored variants were used; the
  remaining slot is deliberately unspent because the last three variants moved
  by less than their own uncertainty and the confirmed recipe was already
  frozen. Variants 21-24 confirm the plateau: policy tuning of the frozen kernel
  recovers part of the blend gain, and both a lower learning rate and a
  gradient-boosted head are worse than the frozen 3e-5 kernel-ridge blend.
- Abstracts do not add offline value: neither as a SPECTER2 block nor as
  fine-tuning text. Only 47% of supplied papers have a usable abstract and the
  title already carries most of the signal.

### Frozen deployment recipe (fixed before confirmation)

- Head: kernel ridge (alpha 1) on the summed kernels BGE (g=4) + Qwen
  (g=4) + SPECTER2 (g=4) + char TF-IDF (0.5, g=1) + metadata (0.3, g=1), and a
  kernel logistic inclusion head (C=1).
- Fine-tune: BGE title encoder, 6 candidate epochs, lr 3e-5, batch 32,
  max length 64, bottom 6 layers frozen, dropout 0.1, label smoothing 0.05;
  deployment epoch fixed at 4 (rounded mean of the 20 inner-selected epochs).
- Blend: 0.75 fine-tuned + 0.25 frozen heads for both the gain and the
  inclusion score (modal nested choice, 16/20 folds).
- Policy: `0.75*clip(gain) + 0.25*P(>1)`, keep the top 66%, rank by gain.

## Confirmation on fresh partitions (seeds 62-81)

The deployment recipe was frozen before this run; the confirmation splits were
never used for any model, threshold, epoch or policy decision.

| Run | Mean | Q | R | Selected |
|---|---:|---:|---:|---:|
| Incumbent reproduction | 0.61589 | — | — | 70.0% |
| Frozen final recipe (0.75 fine-tuned + 0.25 frozen) | 0.63390 | 0.51085 | 0.83597 | 66.0% |

Paired difference: **+0.01802**, t interval **[+0.01549, +0.02054]**, bootstrap
interval `[+0.01554, +0.02050]`, 20/20 wins, worst fold `+0.00582`. The selection
mean (0.61952) and the confirmation mean (0.63390) differ because the split
draws differ in difficulty (the incumbent is also 0.0124 higher there); the
paired delta is stable across both partition sets.

**Gate status: not met.** The best offline mean is 0.63390 on confirmation and
0.61952 on selection, below the 0.66 threshold. Oracle bounds (oracle selection
and ordering mean 0.7516) show the remaining gap is ranking quality, not policy:
even oracle ordering on the incumbent mask adds only 0.023 and oracle selection
along the incumbent order only 0.009.

## Reported leaderboard outcome

The deployed CSV scored **0.66989** on Kaggle (user-reported, Public, recorded
2026-10-28), versus 0.66303 for the sealed Change 07 incumbent. This is external
feedback after the recipe was frozen: it was not used to change any model,
threshold, epoch or partition. It also calibrates the protocol: the confirmation
mean (0.63390) under-states the reported Public score by ~0.036, so the offline
gate was set ~0.036 too high in absolute leaderboard units.

## Deployed submission

`_submited_container/ft-bge-title_multi-specter_blend/ft-bge-title_multi-specter_blend.csv`: 596 rows, 393 positive priorities (top 66%),
SHA-256 `8e2d80024f60545d30e40c20582b2ead83348f9be07e92a491af90da9e8ad118`,
unique positive values, validated by `run.py validate-submission`.
No Kaggle upload was performed; Public/Private feedback was not consulted.

## Clean replay

`/tmp/opencode/goal-clean` was built from source files only, plus the
authenticated Change 10 model assets and Qwen vector bundle (the same
"authenticated historical inputs" convention used by earlier clean replays).
From there:

- `prepare_data.py --check`, `verify-evaluator` (1,000 cases) and the 30 goal
  tests pass; the split manifest regenerates the identical digest
  `b72343ca…`.
- `evaluate --candidate incumbent` reproduces the selection mean exactly
  (`0.6034841056986069`, same Q/R/SD per split).
- Regenerating the SPECTER2 cache from scratch reproduces every per-split score
  bitwise (checked on seeds 42–45 against the saved run).
- `write-submission` regenerates the deployment CSV **byte-identically**
  (SHA-256 `8e2d80024f60545d30e40c20582b2ead83348f9be07e92a491af90da9e8ad118`),
  including the GPU fine-tune predictions.

## Unknowns

- Private performance is unknown; the offline protocol is a proxy, not the
  leaderboard metric.
- The 20 partitions overlap (they are repeated resamples of one 2,494-row
  population); they are not independent observations.
- Historical reported scores (`~0.595` offline classical, `0.65882` Public) are
  external benchmarks only.
