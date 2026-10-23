# Change 02: classical baselines and selection optimization

This log records measured local evidence for
`classical-ml-baselines-and-selection-optimization`. It is a development
comparison, not a final-holdout result. **Final performance is unmeasured and
Private performance is unknown.** No test priority, submission, Kaggle action,
external dataset or pretrained embedding was produced. Public feedback was not
used.

## Scope and boundaries

- Reused the Change 01 strict loader, canonical evaluator, grouped splitter and
  saved manifest without changing their memberships or semantics.
- The ten existing development partitions are the outer reporting sets. Each
  has 298 unlabelled validation papers and a 1,898-paper training complement.
- Each outer training complement has three shared inner partitions: 1,600
  training and 298 validation papers. Inner seeds are
  `300000 + 100*outer_index + j` for `j=0,1,2`.
- Matched outers reuse the foundation quotas CAV/LICS/KR/LPNMR/ICLP =
  109/94/76/19/0. General outers use no quota. All available ICLP training rows
  remain in training (456 in each matched inner training complement).
- Reserved-final IDs only enforce exclusion. They never enter fitting, tuning,
  prediction, scoring, examples or recommendation. All analytical label reads
  go through a guard that raises for reserved IDs.
- All learned transformations and models are fitted inside the current inner or
  outer training boundary. No vocabulary, venue category or scaler is fitted on
  validation metadata.

Inner partitions overlap each other (validation overlap 28–74, mean 44.3), and
the ten outer holdouts overlap (28–63 papers per pair, as recorded by Change 01).
These are repeated resamples, not independent observations.

## Frozen configuration

`experiments/classical.json` pins:

- 15 families: binary Logistic Regression, Ridge and multiclass Logistic
  Regression crossed with `word`, `char`, `word-char`, `metadata` and
  `char-metadata`.
- Logistic `C` grid `{0.1, 1, 10}`; Ridge `alpha` grid `{1, 10, 100}`.
- Keep fractions `0.50, 0.55, …, 1.00`; blend alphas `{0, 0.25, 0.50, 0.75, 1}`;
  probability thresholds `0.00, 0.05, …, 1.00`.
- Policy compatibility: `all` for all models; `top-gain` for Ridge/multiclass;
  `top-probability` and `probability-threshold` for binary/multiclass;
  `top-blend` for multiclass only.
- Tie rule: highest mean inner canonical harmonic score; within `1e-12` prefer
  a chosen `all` policy family, then the larger mean selection fraction, then
  lexical configuration ID.
- One numerical/BLAS/OpenMP thread.

Feature defaults follow design D3: word TF-IDF unigrams+bigrams, `min_df=2`,
30,000 features, L2; `char_wb` n-grams 2–5, `min_df=2`, 50,000 features, L2;
metadata venue one-hot plus standardized year and title character count.
Title length is `len(title)` on the original validated Unicode title. Unseen
venues become an all-zero venue block. IDs, authors and DOIs are not features.

The locked environment is scikit-learn 1.9.1, NumPy 2.5.4, SciPy 1.18.1 and
pandas 3.1.0. Estimator options were checked against the current 1.9.1
documentation. In 1.9.1 the `penalty` argument is deprecated (1.8+), so L2 is
selected with `l1_ratio=0.0`; multinomial `newton-cg` is used for deterministic
sparse L2 fitting with `tol=1e-6` and `max_iter=1000`. Ridge uses the sparse
`lsqr` solver with `tol=1e-6` and `max_iter=1000`. Convergence warnings and
Ridge iteration exhaustion are explicit candidate failures; there is no silent
estimator substitution. Binary output is `P(Label>1)`, Ridge output is raw
`(Label-1)/4` (possibly outside [0,1]), and multiclass maps class identities to
ratings 1–5, gives absent classes zero mass, and derives both utilities.

Selection and ordering are separate. Policies consume saved ID-aligned
utilities and never fit. Top-k uses `k=ceil(fraction*n)` with decimal-safe
fractions. Default ordering is expected gain when available, otherwise
`P(Label>1)`, with ascending string-ID ties. Priorities are distinct positive
integers in reading order and zero for exclusions, so negative Ridge gains never
become negative priorities.

## Verified commands

All commands below were executed from the repository root and in a separate
temporary source snapshot with a fresh environment restored by
`uv sync --frozen` (see acceptance evidence):

```bash
uv run --frozen python -m unittest discover -s tests -t . -v
uv run --frozen python scripts/classical.py prepare-protocol \
  --config experiments/classical.json \
  --out artifacts/change02/inner-splits.json
uv run --frozen python scripts/classical.py run \
  --config experiments/classical.json \
  --inner-splits artifacts/change02/inner-splits.json \
  --out artifacts/change02/results.json
uv run --frozen python scripts/classical.py summarize \
  --config experiments/classical.json \
  --results artifacts/change02/results.json \
  --out artifacts/change02/comparison.md \
  --recommendation-out artifacts/change02/recommendation.json
uv run --frozen python scripts/classical.py decompose \
  --config experiments/classical.json \
  --results artifacts/change02/results.json \
  --recommendation artifacts/change02/recommendation.json \
  --out artifacts/change02/decomposition.json
uv run --frozen python scripts/classical.py analyze-errors \
  --config experiments/classical.json \
  --results artifacts/change02/results.json \
  --recommendation artifacts/change02/recommendation.json \
  --out artifacts/change02/errors.json
```

`run` also accepts `--no-resume` to refit explicitly. Default resume rejects a
cache document whose training/validation IDs, input/foundation/config/lock
checksums, implementation fingerprint or feature/model settings changed. The
fresh run performed 1,350 inner model fits, 150 outer refits, 450 inner feature
fits, 150 outer feature fits and 60 model + 60 feature fits for the six
title-length controls. A cache-backed replay performed zero fits and reproduced
all stable result fields exactly.

## Measured development comparison

Values are means over five overlapping outer holdouts per geometry; `SD` is the
sample standard deviation across those holdouts. All families use independently
inner-tuned settings. No pooled cross-split official score is computed because
the metric's ranks and worthwhile denominator restart in every 298-paper split.

### Matched geometry (primary)

| Family | Score mean | SD | Q mean | R mean | Selected |
|---|---:|---:|---:|---:|---:|
| binary-logistic/word | 0.549469 | 0.016147 | 0.415828 | 0.812923 | 72.1% |
| binary-logistic/char | 0.577475 | 0.016074 | 0.444280 | 0.829369 | 70.1% |
| binary-logistic/word-char | 0.573990 | 0.022953 | 0.436403 | 0.840564 | 72.1% |
| binary-logistic/metadata | 0.514204 | 0.010601 | 0.352221 | 0.952325 | 93.0% |
| binary-logistic/char-metadata | 0.572059 | 0.017830 | 0.438350 | 0.825787 | 70.7% |
| gain-ridge/word | 0.566090 | 0.013458 | 0.442763 | 0.788074 | 68.1% |
| gain-ridge/char | 0.573622 | 0.019418 | 0.444342 | 0.812072 | 71.1% |
| gain-ridge/word-char | 0.582510 | 0.018875 | 0.459883 | 0.797362 | 67.1% |
| gain-ridge/metadata | 0.518356 | 0.011385 | 0.357127 | 0.946375 | 91.3% |
| gain-ridge/char-metadata | 0.570120 | 0.012309 | 0.446297 | 0.793416 | 69.1% |
| multiclass-logistic/word | 0.571522 | 0.020488 | 0.442660 | 0.806578 | 69.1% |
| **multiclass-logistic/char** | **0.586131** | **0.012441** | **0.455506** | **0.823170** | **69.1%** |
| multiclass-logistic/word-char | 0.574245 | 0.018972 | 0.455443 | 0.778482 | 66.1% |
| multiclass-logistic/metadata | 0.516123 | 0.010368 | 0.356639 | 0.933770 | 90.3% |
| multiclass-logistic/char-metadata | 0.577735 | 0.014765 | 0.444657 | 0.826985 | 70.6% |
| nested-winner (inner-selected) | 0.575704 | 0.019205 | 0.450420 | 0.799178 | 68.1% |

### General geometry (diagnostic)

| Family | Score mean | SD | Q mean | R mean | Selected |
|---|---:|---:|---:|---:|---:|
| binary-logistic/word | 0.620583 | 0.030141 | 0.496977 | 0.828560 | 72.3% |
| binary-logistic/char | 0.633342 | 0.033657 | 0.502880 | 0.861011 | 73.0% |
| binary-logistic/word-char | 0.636463 | 0.028813 | 0.519779 | 0.821016 | 68.1% |
| binary-logistic/metadata | 0.557757 | 0.018372 | 0.391702 | 0.971239 | 94.4% |
| binary-logistic/char-metadata | 0.625876 | 0.029449 | 0.494885 | 0.852844 | 72.6% |
| gain-ridge/word | 0.634714 | 0.029945 | 0.520614 | 0.817806 | 69.1% |
| gain-ridge/char | 0.634473 | 0.030003 | 0.525675 | 0.803606 | 67.1% |
| gain-ridge/word-char | 0.642859 | 0.025062 | 0.520643 | 0.843219 | 71.1% |
| gain-ridge/metadata | 0.561223 | 0.020118 | 0.402524 | 0.934751 | 90.3% |
| gain-ridge/char-metadata | 0.634781 | 0.022537 | 0.511171 | 0.839365 | 71.1% |
| multiclass-logistic/word | 0.631915 | 0.031178 | 0.525173 | 0.794846 | 67.1% |
| multiclass-logistic/char | 0.640852 | 0.029323 | 0.518683 | 0.844115 | 71.1% |
| multiclass-logistic/word-char | 0.643596 | 0.027835 | 0.534047 | 0.812958 | 67.1% |
| multiclass-logistic/metadata | 0.560243 | 0.027569 | 0.394442 | 0.971239 | 94.5% |
| multiclass-logistic/char-metadata | 0.634120 | 0.024968 | 0.507332 | 0.845727 | 72.1% |
| nested-winner (inner-selected) | 0.640981 | 0.029285 | 0.525691 | 0.826844 | 69.1% |

Selected policies vary by outer fold and are listed in
`artifacts/change02/comparison.md`; for the recommended family all five matched
folds chose `C=1` and a `top-blend` configuration, but keep fraction/blend alpha
differ (three `f=0.70,a=1.00`, one `f=0.70,a=0.00`, one `f=0.65,a=0.75`). No
single global outer policy is asserted.

Selection is consistently useful against the same-fit all-selected policy. In
matched geometry the recommended family improves from 0.549488 all-selected to
0.586131, a paired mean delta of `+0.036644` (sample SD `0.008703`, min
`+0.025287`, max `+0.045008`). The same-family paired delta in general geometry
is `+0.039657` (sample SD `0.007633`). Against the Change 01 venue-mean
diagnostic on the same matched splits the recommended family's paired delta is
`+0.077870` (sample SD `0.007235`, min `+0.066098`, max `+0.084819`). These are
descriptive paired differences over overlapping holdouts, not an independent
significance test.

## Development-selected recommendation

`artifacts/change02/recommendation.json` recommends
**`multiclass-logistic/char`**:

- Matched mean score `0.586131 ± 0.012441` (min `0.571742`, max `0.598651`).
- General diagnostic mean `0.640852 ± 0.029323`.
- Inner procedure: select hyperparameter/policy by mean inner canonical score
  over three shared inner splits, freeze settings, refit on all 1,898 outer
  training papers, then score the outer holdout.
- Chosen matched settings: `C=1` in 5/5 folds; `top-blend` in 5/5 folds.

This family was chosen **after** comparing outer development results, so
`0.586131` is optimistically selected, not an independent estimate. The
`nested-winner` row answers the different question of complete inner-only family
selection and scores `0.575704 ± 0.019205` on matched geometry. Final performance
stays unmeasured; no final refit or prediction was created.

## Title-length controls

Six predeclared controls remove only title character count from `metadata` and
`char-metadata`, reuse the parent fold's hyperparameter, policy and training
boundaries, and are not candidates in the search. Deltas are control minus full
model on the matched/general splits; negative means removing title length lowers
the score.

| Control | Matched Δ score (SD) | General Δ score (SD) | Changed inclusions (matched) |
|---|---:|---:|---:|
| binary-logistic/metadata | −0.006971 (0.008595) | −0.003820 (0.014079) | 27.0 |
| binary-logistic/char-metadata | +0.000146 (0.004115) | +0.000300 (0.004065) | 18.2 |
| gain-ridge/metadata | −0.009753 (0.011885) | −0.005587 (0.009585) | 29.6 |
| gain-ridge/char-metadata | +0.001995 (0.005607) | −0.000842 (0.001081) | 8.0 |
| multiclass-logistic/metadata | −0.006638 (0.008967) | −0.001740 (0.010598) | 42.4 |
| multiclass-logistic/char-metadata | −0.001380 (0.002296) | −0.002631 (0.007227) | 18.4 |

The clearest observed association is for metadata-only models, where removing
title length lowers the matched mean in all three model types by roughly
0.007–0.010. For character+metadata models the paired changes are small and
mixed relative to their sample SD; the evidence does not support claiming a
universal benefit or harm of title length.

## Selection/ordering decomposition

`decompose` uses the recommended family's saved outer predictions and frozen
decisions. Oracle results are conditional, nondeployable upper bounds and were
computed only after the recommendation was saved. The dynamic program considered
2,980 outer papers and 83,978,645 states in total; terminal states are recorded
in `artifacts/change02/decomposition.json`.

| Condition | Matched score | General score |
|---|---:|---:|
| model order, all selected | 0.549488 | 0.601195 |
| model order, model-selected mask | 0.586131 | 0.640852 |
| random order, same mask (mean of 10 seeds) | 0.532202 | 0.597111 |
| oracle order, same mask | 0.614000 | 0.667551 |
| oracle selection, fixed model order | 0.726545 | 0.761531 |

Paired conditional deltas:

| Comparison | Matched Δ score | General Δ score |
|---|---:|---:|
| selection effect (model mask − all selected) | +0.036644 | +0.039657 |
| model ordering − random order mean | +0.053929 | +0.043741 |
| oracle-ordering headroom (fixed mask) | +0.027869 | +0.026699 |
| oracle-selection headroom (fixed order) | +0.140413 | +0.120679 |

The random-order condition holds exactly the model-selected IDs and therefore
has the same R and selected count; the oracle-order condition does the same. The
oracle-selection condition changes the mask, selects fewer papers (about 59% vs
69% matched), and recovers slightly more worthwhile papers. These bounds are
conditional and interacting; they are not summed into a global improvement
claim and are not attainable predictions.

## Global true-gain oracle

`global-oracle` sorts every paper in an outer split by decreasing true gain
(ties by ascending string ID), evaluates every prefix `k=0..298` with the
canonical evaluator and keeps the highest score. For a fixed `k`, that prefix
maximizes both Q and R, so the sweep is the absolute nondeployable upper bound
over all subsets and orderings, not merely a subsequence of a fixed model order.
It reads development labels only and produces no prediction.

```bash
uv run --frozen python scripts/classical.py global-oracle \
  --config experiments/classical.json \
  --out artifacts/change02/global-oracle.json
```

| Geometry | Q mean | R mean | Score mean ± SD | Score range | Selected mean |
|---|---:|---:|---:|---:|---:|
| matched | 0.595976 | 1.000000 | 0.746799 ± 0.008784 | 0.737311–0.757761 | 181.8 (61.0%) |
| general | 0.639977 | 1.000000 | 0.780396 ± 0.010629 | 0.769043–0.797964 | 193.2 (64.8%) |

The winning prefix always recovered every worthwhile paper (R=1), so the oracle
excludes only rating-1 papers; its remaining freedom is ordering those positives
by gain. It exceeds the conditional fixed-order oracle-selection bound
(0.726545 matched, 0.761531 general), as it must. Per-split curves and mean
curves by `k` are in `artifacts/change02/global-oracle.json`.

## Development error analysis

For the recommended family's frozen outer decisions:

- 2,980 split appearances correspond to 1,651 unique papers; repeated
  appearances are not independent evidence.
- 312 false exclusions (label > 1 but excluded): 186/649 label-2 papers
  (28.7%), 78/528 label-3 (14.8%), 41/430 label-4 (9.5%), 7/268 label-5 (2.6%).
  Mean per-split false-exclusion rate is 0.1664 (SD 0.0408).
- 527 rating-1 false inclusions among 2,980 appearances; mean rating-1
  inclusion rate 0.4736 (SD 0.0822).
- By venue (all ten splits): CAV selection 64.5%, worthwhile recall 81.2%;
  LICS selection 54.6%, recall 65.3%; KR selection 83.0%, recall 90.5%; LPNMR
  selection 86.5%, recall 95.1%; ICLP (general only) selection 87.7%, recall
  96.9%. LICS is the largest observed source of false exclusions and lowest
  worthwhile recall in this development sample.
- Exact years are sparse but recorded in `errors.json`; fixed decade bins show
  selection 64.3% and recall 80.0% for the 2010s, versus 73.4% and 85.0% for the
  2020s. These are descriptive stratum results with explicit denominators, not
  causal effects.
- Binary versus Ridge decisions on the same outer split and the same `char`
  feature disagree on 31–63 inclusions per split, with 2,830–4,038 pairwise rank
  disagreements among commonly selected papers. Multiclass probability and gain
  rankings disagree in about 281–291 of 298 papers per split, so the dual utility
  choice is material.

## Matched/general investigation

General holdouts score higher for every family. This is consistent with the
observable geometry difference rather than evidence that the model transfers
better to the hidden test: general holdouts admit ICLP papers (absent from
matched validation and from the test venues), and their venue mix differs from
the matched quotas that approximate the visible test mix. Per-venue results
above show high ICLP selection/recall and lower LICS selection/recall. The
matched result is therefore the primary recommendation evidence, but neither
geometry is treated as an independent estimate or as a substitute for the
unmeasured final holdout.

## Observed failures and hypotheses

Observed (not used to retune this change):

- Metadata-only models select about 90–95% of papers and have the weakest scores;
  title length is their most visible metadata-dependent component in the paired
  controls.
- Character and character+metadata models outperform word-only representations
  in every model family, but several matched family differences are within
  roughly one sample SD.
- False exclusions concentrate on label 2, while false inclusions are common for
  rating 1; selection improves Q enough to offset the recall loss under the
  harmonic score in these development calculations.
- LICS has the lowest selection fraction and worthwhile recall; ICLP is selected
  aggressively but appears only in general holdouts.

Hypotheses for later, separate work (not tested or used here):

- A representation-aware selection policy or a better LICS-specific feature
  might reduce the observed LICS false-exclusion rate.
- Calibration or a two-stage selection rule might separate rating-1 false
  inclusions from worthwhile papers, but neither is part of the frozen search.
- Semantic title embeddings may improve the lexical ceiling, but they require a
  separate, documented, reproducible change and cannot be inferred from these
  results.

## Reproducibility and resource evidence

- The fresh real-data run completed the required 150 family/outer evaluations,
  six controls and canonical 1,500 model fits; all 15 families are complete.
- `artifacts/change02/predictions/` contains 210 schema-versioned cache documents.
  A cache-backed replay performed zero model/feature fits and reproduced all
  stable memberships, choices, priorities and metrics exactly (not merely within
  `1e-12`); only runtime, provenance and fit-count execution fields differed.
- The complete unittest suite passes: 91 tests in the current repository (the
  87 Change 02 tests plus the global-oracle tests) and 87 in the original clean
  snapshot; totals, commands and the clean-checkout evidence are recorded in
  `artifacts/change02/acceptance.json`.
- Original datasets, the foundation manifest/configuration/evaluator and the
  reserved-final memberships were not modified. No submission or test-priority
  artifact exists.
