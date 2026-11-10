# Goal-mode offline search (Change 12 candidate)

Status: **search active; 0.66 offline gate not met**. Private leaderboard
performance is unobservable; every acceptance decision in this file is based on
the unchanged offline protocol below. The original goal run's caps, policy and
candidate registry are historical records, not current search limits.

## Gate (current user requirement)

- Mean offline score across the same 20 fixed 298-paper test-like holdouts
  **>= 0.66**.
- Metric reference tests and the split/leakage guards must pass.
- The metric, split manifest and 0.66 threshold are not changed by widening the
  model search; only constraints on candidate design are relaxed.
- The original run additionally predeclared a paired 95% interval lower bound
  > 0 against the reproduced incumbent on identical splits. That interval is
  descriptive for overlapping resamples, not proof of independent significance,
  and it is not part of the current gate or a substitute for the 0.66 mean. Do
  not lower or recalibrate the gate from Public feedback.
- The executable `scripts/goal.py gate` checks all 20 unique fixed seeds, the
  selection manifest and consistency of the reported mean with fold scores,
  then independently re-scores each fold from its stored priorities with the
  canonical metric (receipts without priorities cannot pass; review
  2026-11-06). It has no threshold-override option. Optional baseline intervals are
  descriptive only; confirmation, broader validation and reproduction remain
  separate completion evidence.

Historical attempt cap: the original run counted at most 25 scored variants.
That cap belonged to that run; it is **not** a current search limit. Current
practice is attempt logging plus adaptive-overfit disclosure (below).

No Kaggle interaction, no test-set labels, no leaderboard feedback, no hidden
ratings, no Public/Private membership recovery, no manual test answers and no
solution exchange.

## Source hierarchy and unresolved official wording

Three kinds of statements are deliberately kept separate:

1. **Competition provisions as recorded in this repository.** `README.md` and
   `AGENTS.md` are the intended saved sources. `experiments/change01.md:3-5`
   records that the live competition page was not independently verified.
   Completeness and current live wording of the saved sources are unverified.
2. **Current user requirements** — exact metric, original data, grouped splits,
   provenance, no hidden-label recovery, no external LLM rating/prediction
   pipeline, resource caps, no automatic Kaggle upload.
3. **Historical experiment choices** — fixed policy, inductive preprocessing,
   closed registries, attempt caps. These describe what earlier runs did; they
   are evidence and defaults, not universal competition law or current search
   bans.

Current data-source constraint: external LLM/API ratings, externally generated
pseudo-labels and remote prediction outputs remain forbidden. The user now permits
**pseudo-labels generated entirely local**: teachers fit only the relevant stage's
fitting labels, and confidence filters/weights/epochs remain inner-selected.
Declare the unlabeled population; query/test-pool use retains the conditional
transductive requirements. Pseudo-labels are not researcher ratings or a license
to alter originals. Published OpenAlex Topics/Keywords remain approved metadata.
Local pretrained embedding/fine-tuning is not an external prediction service.
One heavy job at a time still runs under the finite systemd cgroup
(`MemoryMax=6G`, no swap, `CPUQuota=200%`, `TasksMax=32`) and GPU cap.

Transductive/unsupervised use of visible test metadata is permitted by the
current user only where official rules do not prohibit it; any such simulation
must declare its query pool locally and must not use pool labels. Because the
full official wording is unverified here, this file neither asserts permission
nor prohibition and does not infer approval from silence. The existing
inductive implementation remains the current default, not a proven universal
requirement.

## Attempt accounting and adaptive risk

- Log every observed score with candidate, protocol, split/seed set and result.
  Distinguish infrastructure/correctness smokes from model-selection attempts;
  scored smokes are exposure, not independent candidate evidence.
- Artifact-backed ledger: `artifacts/goal3/attempt-ledger.json` records 24
  distinct renewed-search fixed-20 configurations plus 30 pilot/smoke configurations,
  four confirmation receipts and four separate five-fold screening receipts.
  Screening receipts contain multiple configurations. These are **minimum
  artifact-backed counts**, not lifetime commands or statistically
  independent trials: control/export-only replays, infrastructure smokes,
  failed runs and citation/ID diagnostics are additional exposure not fully
  counted. Historical logs separately record 24 first-round and 12 round-2
  variants; do not sum those as unique families or independent trials.
- Selection20 is also a development surface: it may be used to develop and tune
  model hypotheses, but each additional look increases selection exposure.
  Report cumulative attempts and any adaptive choices, and treat reported
  selection means as optimistic when many configurations were compared.
- Small pilots may screen hypotheses; they are not gate evidence.
- Freeze the final candidate before confirmation, then report confirmation and
  broader venue generalization separately.
- Overlapping resamples are not independent observations; paired intervals are
  descriptive, not significance proofs. No attempt cap applies.

## Evaluation protocol (unchanged)

- Population: the 2,494 labelled training papers. Each split holds out 298 rows
  with the observable test venue mix (`cav 109, lics 94, kr 76, lpnmr 19`), no
  `iclp`, normalized-title groups kept intact, seeds `42..61`.
- Manifest: `artifacts/goal/splits.json`, digest
  `b72343caae17201b465c01c23cb08d40080a8dc7d364526ca533fc12a02b281a`.
  Rebuilt and re-verified on every run; a changed digest is a hard error.
- Metric: `src/reading_priority/metric.py`, verified against an independent
  reference by `scripts/foundation.py verify-evaluator` (1,000 cases) and by
  `tests/test_goal_metric_references.py` (hand fixtures + 300 randomized cases).
- Control policy for paired ablation: `score = 0.75*clip(gain,0,1) +
  0.25*P(Label>1)`, keep the top 70%, order by predicted gain descending with
  lexical id ties, priorities `m..1`, excluded rows zero. This is the
  historical control recipe, not a mandate. Candidates may learn thresholds,
  selection fraction or ordering on inner validation rows and carry that policy
  as part of the candidate; learning a policy on the 20 evaluation folds is
  leakage.
- Leakage guard: targets come only from `split.fit`; no held-out label may
  inform any model, feature, epoch or threshold choice for its own fold;
  pretrained embeddings are label-free and cached with
  source/revision/checksum. Inductive-control TF-IDF fits `split.fit` only;
  transductive alternatives must satisfy the conditional rule/query-pool
  requirements above. Normalized-title groups never span fit and evaluation.

## Headroom (original counterfactual; corrected by round 2)

Measured on all 20 splits with the incumbent ranking:

| Construction | Mean score |
|---|---:|
| Incumbent predictions + fixed policy | 0.6051 |
| Same mask, oracle ordering | 0.6283 |
| Best threshold along the model order (oracle selection) | 0.6145 |
| Oracle selection and ordering (nondeployable) | 0.7516 |

The original run read this as "selection-policy tuning can add at most ~0.009
and ordering ~0.023, so ranking quality is binding". Round 2 corrected the
counterfactual: those bounds are ordering-on-a-fixed-mask; a perfect inclusion
mask with the current ordering adds much more (~0.114). Inclusion-mask quality,
not ordering alone, is the larger lever. Both decompositions are descriptive for
the historical model and neither is a ceiling on new representations or heads.

## Reproduce

```bash
uv sync --frozen
uv run --frozen python scripts/foundation.py verify-evaluator --seed 20261023 --cases 1000
uv run --frozen python scripts/goal.py manifest
uv run --frozen python scripts/goal.py evaluate --candidate incumbent --out artifacts/goal/runs/incumbent.json
uv run --frozen python scripts/goal.py compare --baseline artifacts/goal/runs/incumbent.json --challenger artifacts/goal/runs/bge-g4.json
uv run --frozen python -m unittest tests.test_goal_metric_references tests.test_goal_protocol -v
```

GPU fine-tuning uses the isolated runtime (CUDA torch, does not touch the root
lock):

```bash
uv sync --project runtimes/gpu
uv sync --project runtimes/specter2
uv run --frozen python scripts/goal.py encode-specter --kind title
uv run --frozen python scripts/goal.py finetune --name ft-title --epochs 6
uv run --frozen python scripts/goal.py score-predictions --predictions artifacts/goal/predictions/ft-title.json
# confirmation on partitions frozen before the historical deployment (since viewed)
uv run --frozen python scripts/goal.py finetune --name ft-title --epochs 6 --protocol confirmation
uv run --frozen python scripts/goal.py blend-predictions --predictions artifacts/goal/predictions/ft-title-confirmation.json --finetune ft-title --candidate multi-specter --weight 0.75 --epoch 4 --policy blend=0.75,fraction=0.66 --protocol confirmation
uv run --frozen python scripts/goal.py evaluate --candidate incumbent --protocol confirmation
uv run --frozen python scripts/goal.py compare --baseline artifacts/goal/runs/incumbent-confirmation.json --challenger artifacts/goal/runs/final-confirmation.json
# deployment and schema check
uv run --frozen python scripts/goal.py write-submission --candidate multi-specter --finetune ft-title --epoch 4 --weight 0.75 --policy blend=0.75,fraction=0.66 --out artifacts/goal/submission.csv
uv run --frozen python scripts/goal.py validate-submission --csv artifacts/goal/submission.csv
uv run --frozen python scripts/goal.py gate --baseline artifacts/goal/runs/incumbent.json --challenger artifacts/goal/runs/nested-blend-ft-title-multispecter.json
```

## Variant log (historical, original run)

Every row was scored on the identical 20 fixed partitions with the historical
control policy unless stated. Delta is the paired mean difference against the
incumbent reproduction. The list is the original run's 25-slot ledger; it is not
a closed candidate registry and not a retry ban. "CI low" values in the note
column are that run's paired bootstrap/t interval lower bounds; they are
descriptive for overlapping resamples, not proof of independent significance.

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

Observations (historical, tested families only):

- Semantic-kernel ensembling was the only frozen-feature change in this ledger
  that moved the score materially; single-representation swaps stayed within
  0.004.
- Within the tested kernel-ridge design, bagging and an epsilon-insensitive
  head both lost. This is evidence about those heads, not proof that the design
  family is globally exhausted.
- Supervised fine-tuning did not beat frozen kernels on its own, but its errors
  were decorrelated enough that a nested blend gained ~0.006 over the best
  frozen kernel.
- Nested selection in this run preferred a smaller selection fraction (0.66) and
  a fine-tune weight of 0.75, raising Q at some cost in R. Those are historical
  inner choices, not required policy values.
- The original run scored twenty-four of its twenty-five permitted variants;
  the last slot was left unspent because the final three moves were smaller
  than their own uncertainty and the recipe was already frozen. That cap is
  historical.
- In the tested configurations, abstracts did not add offline value: neither as
  a SPECTER2 block nor as fine-tuning text. Only 47% of supplied papers have a
  usable abstract and the title already carried most of the signal. This is
  evidence, not a prohibition on new abstract-based representations.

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

## Historical confirmation on partitions seeds 62-81

The deployment recipe was frozen before this historical run; these partitions
were not used for that deployment's model, threshold, epoch or policy choices.
They have since been viewed, and they are drawn from the same 2,494-paper
population, so they are neither label-disjoint nor independent evidence for a
new search. A new final candidate must be frozen before any confirmation run and
reported together with broader venue generalization.

| Run | Mean | Q | R | Selected |
|---|---:|---:|---:|---:|
| Incumbent reproduction | 0.61589 | — | — | 70.0% |
| Frozen final recipe (0.75 fine-tuned + 0.25 frozen) | 0.63390 | 0.51085 | 0.83597 | 66.0% |

Paired difference: **+0.01802**, t interval **[+0.01549, +0.02054]**, bootstrap
interval `[+0.01554, +0.02050]`, 20/20 wins, worst fold `+0.00582`. These
intervals are descriptive for overlapping resamples, not proof of independent
significance. The selection mean (0.61952) and the confirmation mean (0.63390)
differ because the split draws differ in difficulty (the incumbent is also
0.0124 higher there).

**Gate status: not met.** The best offline mean is 0.63390 on confirmation and
0.61952 on selection at the time of this run. Later measurements reached
0.62280 selection / 0.63529 confirmation with a four-member prediction ensemble
and 0.62308 selection with its six-member variant (see `goal-lessons.md`), still
below the 0.66 threshold. The exact non-deployable bound (perfect selection and
ordering, per-split count) is 0.7516 on these 298-row splits, so policy alone
cannot explain the gap; the mask decomposition identifies inclusion-mask quality
as the larger lever.

`scripts/goal_ceiling.py` quantifies the requirement
(`artifacts/goal3/ceiling-analysis.json`): with a perfect inclusion mask but the
existing gain ordering the mean is **0.7343**, and reaching 0.66 with the fixed
0.75/0.66/gain policy needs inclusion **AUC ~= 0.905**. The strongest measured
single family is 0.8035 (`tabicl-five`) and the six-member ensemble is 0.8129.
That gap, not policy, is what blocks the gate.

## Reported leaderboard outcomes

| Submission | Offline mean (40 splits) | Public (user-reported) |
|---|---:|---:|
| Sealed Change 07/08 incumbent | 0.61096 | 0.66303 |
| Deployed fine-tune blend (0.75) | 0.62782 | **0.66989** |
| Four-member ensemble | 0.62905 | 0.65353 |

The ensemble's offline ordering contradicts its leaderboard ordering, so an
offline margin of ~+0.001 does not predict a leaderboard gain. Full paired table
in `artifacts/goal3/paired40.json`; the deployed CSV is unchanged.

### The 0.66989 observation

The deployed CSV scored **0.66989** on Kaggle (user-reported, Public, recorded
2026-10-28), versus 0.66303 for the sealed Change 07 incumbent. This is a single
external observation after the recipe was frozen; it was not used to change any
model, threshold, epoch or partition, and it is not a calibration measurement.
The gap to the offline confirmation mean (0.63390) is one difference between
different populations, not a stable offline/Public offset. It neither lowers the
0.66 gate nor predicts Private performance.

## Deployed submission

`artifacts/goal/submission.csv`: 596 rows, 393 positive priorities (top 66%),
SHA-256 `8e2d80024f60545d30e40c20582b2ead83348f9be07e92a491af90da9e8ad118`,
unique positive values, validated by `scripts/goal.py validate-submission`.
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
  population); they are not independent observations, and neither are the
  seeds 62-81 partitions.
- The single reported Public score (0.66989) is one external observation, not a
  stable offline/Public calibration offset.
- The complete official competition wording is not available in this
  repository; `experiments/change01.md:3-5` records that the live page was not
  independently verified. Transductive/unsupervised test-metadata use is
  therefore unresolved here: neither asserted nor prohibited.
- Historical reported scores (`~0.595` offline classical, `0.65882` Public) are
  external benchmarks only.
- Current search state and measured follow-up candidates are logged in
  `experiments/goal-lessons.md`; no follow-up candidate has met the gate and the
  deployed CSV is unchanged.
