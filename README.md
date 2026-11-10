# Reading-Priority Ranking for a Researcher's Paper Collection

HCMUT **Data Mining (CO3029)** course assignment. Given **2,494 papers rated 1–5 by one researcher**, predict reading priorities for **596 unrated papers**. A higher score means the researcher should read that paper sooner; this is about **personal reading interest**, not an objective measure of scientific quality.

> **Project status (2026-10-30): renewed offline search is active; no candidate has met the fixed offline gate.** Change 11's retain decision is a completed historical milestone, not the current state. The fixed goal remains a **mean >= 0.66 over the 20 fixed selection splits** (seeds 42–61, digest `b72343ca…`). The deployed blend measured `0.61952` on selection and `0.63390` on confirmation; later candidates have not qualified. The prior goal round wrote its best local candidate despite the unmet gate. The deployed goal CSV (local; no automatic upload) from that round remains `artifacts/goal/submission.csv` — **596 rows, 393 positive priorities**, SHA-256 `8e2d80024f60545d30e40c20582b2ead83348f9be07e92a491af90da9e8ad118`. The older sealed Change 07 CSV (`85c26d8b…`, 418 selected, user-reported Public `0.66303`) is retained as history, not the current deployment. The goal CSV's user-reported Public `0.66989` is external post-freeze feedback only, not a gate. Private performance is unknown; no automatic Kaggle upload occurs. See [Current policy and source status](#current-policy-and-source-status).

## Current policy and source status

This section is authoritative for current work. The Change 01–11 sections and the completed parts of the goal-mode records below are historical: their approval gates, sealed/closed registries, caps, fixed policies and stop conditions were **run-specific**, not project-wide law. The active renewed search is current work.

### Sources and verification status

- The intended saved sources are this README and `AGENTS.md` (user clarification). The detailed Evaluation transcription in `AGENTS.md` ("Exact metric") and this README ("Exact evaluation") is the metric authority used by the implementation and tests. The recorded Rules/Overview text is in "Competition objective" and "Course deliverables and integrity".
- The live competition page has **not been independently verified** (`experiments/change01.md:3-5`). The saved Overview/Rules wording includes stale 60/40 and title-similarity-coverage references that conflict with the Evaluation transcription. Do not claim a separately verified official page and do not invent rules.
- Where full official wording is unclear — notably the complete/live clause and transductive use of visible test metadata — the status is **unverified**: neither permission nor prohibition is asserted. Silence in the saved sources is not official approval.

### Competition provisions as recorded (unverified against the live page)

- One `id,priority` CSV with all and only the 596 test IDs (no duplicates), finite nonnegative priorities; zero excludes; positive values define selection and order only.
- Hidden Public/Private splits of 298 each; the exact per-split metric is the Q/R harmonic mean below. Private rank determines the course ranking grade.
- The saved sources record a requirement for at least one substantive course technique; public external data, pretrained models and third-party code may be used with clear sourcing.
- The saved sources record these as forbidden: hidden labels, Public/Private membership recovery, manual test answer keys, leaderboard feedback used to infer labels, and solution/submission exchange. The saved README also records: "Disclose unsupervised use of visible test metadata" (see "Course deliverables and integrity").

### Current user requirements (authoritative)

- No hidden ratings, Public/Private recovery, leaderboard label inference, manual test answers, or solution exchange.
- No held-out label may inform any model, feature, epoch or threshold choice for its own fold.
- Preserve normalized-title grouping, the exact metric and immutable original data. Submissions contain exactly the 596 test IDs once each, with finite nonnegative **priorities** and unique positive values; IDs remain strings. Record provenance, license, revision, checksum, seed and commands; never upload automatically.
- Run one heavy job at a time under the systemd cgroup guard: `MemoryMax=6G`, `MemorySwapMax=0`, `CPUQuota=200%`, `TasksMax=32`, finite `RuntimeMaxSec`, `TimeoutStopSec=5`, and GPU memory fraction at most `0.6`.
- No external LLM/API rating inference, externally generated pseudo-labels or remote prediction-service outputs. **User-approved update: pseudo-label generation is allowed when teacher inference runs entirely local.** Teachers fit only the corresponding inner/outer fitting labels; confidence filters, weights and other model-selection settings remain inner-only. Declare the unlabeled pool, preserve provenance and separate pseudo-labels from original ratings. Visible query/test-pool fitting still follows the conditional transductive rules below. Published **OpenAlex Topics/Keywords metadata** remains explicitly permitted; coding-assistant outputs are not experiment ratings.

### Transductive use (conditional; official wording unresolved)

- The saved README records a disclosure requirement for unsupervised use of visible test metadata; the `AGENTS.md` fold-local preprocessing rule is a **prior/user inductive policy**, not a proven competition ban.
- Current user permission is conditional: transductive/unsupervised use of visible test metadata is allowed **only if the official rules do not prohibit it**. It requires a declared local query-pool simulation and must use no pool labels. Do not infer official approval from silence; the complete/live clause remains unverified.
- The existing fold-local inductive implementation may remain the current default. It is not universal law; a transductive experiment is allowed only under the declared condition above.

### Search freedom and evaluation discipline

- No architecture, encoder, loss, head, ensemble or policy is locked. Historical failures (author/abstract negatives, plateaus) are evidence only; a new hypothesis with a controlled ablation may retry them. Historical attempt caps and "closed" registries are **not** current search limits.
- Inner validation may learn thresholds, selection fraction and order. Top-66% and top-70% are old control recipes, not required policies. Small pilots are allowed but do not prove the goal.
- The fixed goal is unchanged: mean **>= 0.66** over exactly the 20 fixed selection splits, seeds 42–61, digest `b72343caae17201b465c01c23cb08d40080a8dc7d364526ca533fc12a02b281a`; candidates are also compared pairwise against the reproduced incumbent on identical splits. The metric and splits are unchanged.
- Selection-20 may develop and tune model hypotheses with attempt logging and explicit adaptive-overfit disclosure: record every scored variant, its hypothesis and outcome, and disclose when choosing among many attempts makes the reported result optimistic. Bug fixes and infrastructure work are not scored attempts. The current search log is `experiments/goal-lessons.md`.
- `python scripts/goal.py gate --challenger RUN.json [--baseline BASELINE.json]`
  accepts only complete receipts with each fixed seed exactly once, the current
  selection manifest and a mean consistent with the 20 fold scores. It then
  re-scores every fold from the receipt's stored per-fold `priorities` with the
  canonical metric against the manifest split's IDs and labels; a mismatched ID
  set or score is an error, and a legacy receipt without priorities reports
  `rescored: false` and cannot pass. `goal.py evaluate` and `score-predictions`
  receipts store these priorities. The target is fixed at 0.66 (`--threshold`
  is no longer a goal-gate option); optional paired intervals are descriptive
  only. Passing that score gate does not replace confirmation, broader
  validation, leakage checks or reproduction.
- Freeze the final candidate before confirmation and broader venue-generalization checks; record the confirmation protocol before viewing its results. Historical confirmation used seeds 62–81 (digest `c4fe5c92…`), whose labels have since been viewed: these are not disjoint paper populations, untouched labels or independent observations, and those seed numbers are not a current confirmation lock. Do not calibrate the gate with Public feedback.

### Historical experiment choices

- The completed Changes 01–11 and the completed goal-round records used run-specific publication/approval gates, sealed/closed configs, caps (for example 25 scored variants in a goal round and 135 predictive fits in Change 11), fixed policies (top 66%/70%, blend 0.75, KRR alpha/gamma) and stop-for-review states. These govern only the run that recorded them; the fixed 0.66 goal gate is separate and remains current.
- "Authorized" runs and CSV identities in Changes 07–10 are historical evidence. The current deployed goal CSV (local; no automatic upload) is the `8e2d800…` submission above; the Change 07 `85c26d8b…` CSV is retained as history. Change 11's accepted run remains `artifacts/change11/main-v3/`; its retain-incumbent decision applied to its candidate set at that time and was later followed by the goal-mode deployment. It is not a current lock.

## Competition objective

Submit exactly one nonnegative, finite `priority` per test `id`. `priority=0` excludes a paper; positive priorities determine reading order. The test set is split into fixed hidden **Public (298)** and **Private (298)** subsets, scored independently. **Private leaderboard rank** determines the course ranking grade.

The saved detailed **Evaluation** transcription defines the exact score used here. The live competition page has **not been independently verified** (`experiments/change01.md:3-5`); the saved Overview/Rules wording contains stale references to a 60/40 combination and title-similarity coverage that contradict that transcription. We follow the precise formulas below and record the unverified status rather than claiming an official clarification.

### Exact evaluation

Within each hidden split:

1. Drop papers with `priority == 0`.
2. Sort by descending `priority`, then by ascending `id` compared **as text** (`"1000" < "999"`). Recommended positions start at `r=1`.
3. Compute relevance over only the `m` recommended papers:

   \[
   g_r=\frac{y_r-1}{4},\quad w_r=\frac{1}{\log_2(r+1)},\quad
   Q=\frac{\sum_{r=1}^{m}w_rg_r}{\sum_{r=1}^{m}w_r}.
   \]

   Gains for labels 1–5 are respectively 0, 0.25, 0.50, 0.75, 1. An empty list has `Q=0`. This is **not** normalized against an ideal ranking.

4. Compute coverage as recall over worthwhile papers (label > 1):

   \[
   R=\frac{\#\{\text{recommended papers with }y>1\}}{\#\{\text{all papers in split with }y>1\}}.
   \]

   The denominator includes excluded worthwhile papers. If no worthwhile papers exist, `R=0`. **Title similarity is not part of coverage.**

5. The final score is the harmonic mean:

   \[
   S=\begin{cases}\frac{2QR}{Q+R},&Q>0\text{ and }R>0,\\0,&\text{otherwise.}\end{cases}
   \]

**Important modeling implication:** recommending every paper gives `R=1` (when worthwhile papers exist) but can depress `Q`, since rating-1 papers contribute zero gain while increasing Q's denominator. Excluding predicted low-value papers can improve the overall score, even though false exclusions reduce coverage. **Selection and ordering must both be evaluated**, with selection often the higher-leverage decision; that claim still needs validation for new models.

## Data

| Field | Meaning |
|---|---|
| `id` | Unique identifier; string for sorting and joining |
| `title` | Paper title |
| `venue` | Conference venue |
| `year` | Publication year |
| `authors` | Author list; may be missing |
| `doi` | DOI or external paper URL; not a trustworthy unique join key |
| `Label` | Researcher's rating 1–5; **training only** |

Training label distribution:

| Rating | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Count | 903 | 514 | 438 | 367 | 272 |

Observed venue distribution:

| Venue | Train | Test | Mean train label |
|---|---:|---:|---:|
| `kr` | 661 | 151 | 2.73 |
| `cav` | 657 | 221 | 2.12 |
| `lics` | 604 | 187 | 1.94 |
| `iclp` | 456 | 0 | 2.94 |
| `lpnmr` | 116 | 37 | 3.14 |

Train contains 192 missing author values; test contains 41. The absence of `iclp` and overrepresentation of `cav`/`lics` in test create **observable covariate shift**. Naive random validation may overestimate competition performance. Venue does not equal relevance, however; retain transferable title information across venues and verify empirically.

### Data preparation warning

`datasets/Test.csv` is **Rich Text Format (RTF), not CSV**. The existing preparation script should strip its RTF wrapper and correctly decode non-ASCII titles into `datasets/test_formatted.csv`, validating 596 unique IDs and the six input columns. **Never pass the raw `Test.csv` directly to `pandas.read_csv`.** Do not modify original datasets.

## Approach and experiment roadmap

The course requires a substantive technique from **classification, regression, clustering, or itemset-based recommendation**. Regression/classification trained on the ratings will satisfy this; pretrained models and public external data are also allowed if cited, explained, and reproducible.

### Phase A — Reliable foundations

- Canonical scorer reproducing the saved detailed Evaluation transcription, tested against a simple independent reference.
- Deterministic preprocessing and submission validation.
- Shared splits: group repeated normalized titles; for the current inductive default, fit preprocessing inside each training fold (transductive use is conditional; see [Current policy and source status](#current-policy-and-source-status)); model the visible test venue distribution with 298-paper evaluation samples, plus broad generalization checks.
- Track both `Q` and `R`, selection count, metric variability, and errors. Tune on development data and assess on separate folds/holdout.

### Phase B — Classical baselines

Implemented in Change 02 (see the verified section below).

- Venue-only prior, word/character TF-IDF, and metadata (`venue`, `year`, title length).
- Logistic Regression for `P(Label>1)`; Ridge Regression for expected gain `(Label-1)/4`.
- Compare recommend-all, model-ranked all, and select-then-rank policies, with top-k and threshold tuning on out-of-fold predictions.

### Phase C — Semantic challengers

- Fixed pretrained title embeddings (e.g. MPNet and BGE), compared fairly with lexical baselines.
- Supervised Ridge, Kernel Ridge, or SVR on learned features; optional author features and controlled ensembles.
- Ablate lexical, semantic, author and metadata features, as well as selection versus ordering; don't equate more complex models with better results.
- Explore public abstracts only if provenance, runtime, coverage and reproducibility are manageable. External data must not reveal or approximate hidden test labels.

### Phase D — Selection policy and finalization

- Predict inclusion utility and ordering score; tune the proportion selected using the official harmonic metric.
- Report score versus selection fraction, Q/R tradeoff, and false inclusion/exclusion examples.
- Freeze model, exact artifact versions and policy **before** final submission. A few Public leaderboard results are sanity checks, not repeated target feedback.

Previous work outside this fresh repository reported roughly **0.595** on test-like classical-ML offline validation and **0.65882** Kaggle Public for an MPNet/BGE-based ensemble. These are **historical, not reproduced or directly comparable local results**. No Private score is known.

## Repository layout and reproducibility

Current layout:

```text
.
├── datasets/
│   ├── train.csv
│   ├── Test.csv                 # RTF wrapper; not parseable CSV
│   ├── test_formatted.csv       # generated clean test
│   └── Submission.csv          # original all-zero template
├── scripts/
│   ├── prepare_data.py
│   ├── foundation.py
│   ├── classical.py
│   ├── semantic.py
│   ├── semantic_acceptance.py
│   ├── abstracts.py            # Change 05 dispatcher
│   ├── abstracts_acceptance.py # Change 05 proof/certificate driver
│   ├── enriched_pilot.py       # Change 06 limited Phase 4 dispatcher
│   ├── finalize.py             # Change 07 finalization dispatcher
│   ├── selection.py            # Change 08 frozen-BGE policy dispatcher
│   ├── inclusion.py            # Change 09 inclusion-head dispatcher
│   ├── representations.py     # Change 10 fixed-head representation dispatcher
│   ├── representations_acceptance.py
│   ├── reliability.py           # Change 11 validation/conditional-priority dispatcher
│   └── representation_*worker.py # phase-specific local-only encoder workers
├── runtimes/specter2/          # separately locked Adapters/Transformers extraction runtime
├── reproduction/               # authorized clean replay wrapper with asset-copy handling
├── src/reading_priority/      # data/scorer/splits, models/caches, selection, inclusion/representation heads, validation_reliability, conditional_priority, reports
├── tests/                     # foundation/classical/semantic/enriched/finalization, content identity, invalidation, replay, reporting, inclusion-head and CLI
├── experiments/               # per-run configs, inclusion/representation authorization and measured change01–11.md
├── artifacts/change01/        # data report, split manifest, baseline JSON
├── artifacts/change02/        # inner splits, cached predictions, comparison, recommendation, decomposition, global oracle, errors
├── artifacts/change03/        # preserved pre-fix semantic outputs and blocker evidence
│   └── cache-v2/              # content-bound vectors/predictions, full comparison/errors, proof receipts and acceptance
├── artifacts/change04/final/  # historical ensemble replication, proofs and acceptance
├── artifacts/change05/        # abstract acquisition cache, frozen snapshot, audit, feasibility and acceptance
├── artifacts/change06/        # enriched pilot references, embeddings, results, analysis, acceptance and replay proof
├── artifacts/change07/        # finalization comparison, sealed decision, confirmation receipt, submission, reproduction and acceptance
├── artifacts/change08/main-v2/ # policy comparison, negative qualification, incumbent replay, clean proof and acceptance
├── artifacts/change09/main-v1/ # inclusion-head units, nested comparison, recommendation, refusal, clean proof and acceptance
├── artifacts/change10/smoke-v2/ # the one authorized corrective preflight; smoke-v1 is preserved
├── artifacts/change10/main-v1/  # vector/fit/choice/diagnostic evidence, qualification, refusal, reproduction and acceptance
├── artifacts/change10/authorized-v1/ # explicitly authorized D/Qwen CSV, vectors, independent validation, clean replay and acceptance
├── artifacts/change11/partitions-v3/ # accepted label-blind audit, 5 outer/15 inner manifests and freeze
├── artifacts/change11/main-v3/  # conditional comparison, retain decision, diagnostics, report, clean proof and acceptance
├── artifacts/change11/repair-*/ # preservation of earlier main-v1/v2 and partition attempts
├── pyproject.toml
├── uv.lock
├── AGENTS.md
└── README.md
```

The project uses [`uv`](https://docs.astral.sh/uv/) with the existing lock. Verified setup:

```bash
uv sync --frozen
uv run --frozen python scripts/prepare_data.py --check
```

Implemented commands appear below as per-change receipts; they are not a current search mandate. Change 07 final selection, one-time confirmation and local submission generation are implemented and accepted; no Kaggle upload occurred. Dependency/model pins, seeds, hardware/runtime, provenance and input/artifact hashes are recorded for the verified experiments. The uncommitted Change 03 source snapshot is identified by its production source fingerprint; no final CSV or new commit is implied.

## Submission format

```csv
id,priority
1488,9.25
2524,0
2344,7.12
997,8.50
```

- Exactly **596** rows with two columns, `id,priority`.
- All and only test IDs, with no duplicates.
- Priorities are finite and `>= 0`; distinct positive values ensure deterministic ranking.
- Zero excludes; positive values only define selection/order, **not** predicted labels.
- Validate against `datasets/test_formatted.csv` before upload.

## Course deliverables and integrity

1. Valid Kaggle CSV and selected final submission(s).
2. GitHub repository with reproducible source, README, environment, commands, data provenance, seeds, artifacts and relevant hardware/runtime details.
3. Report with team members and contributions, team name, repo URL, final commit hash and submission identifiers. Required narrative: **domain → data → insights → hypotheses/design → implementation → evaluation/error analysis/fairness → conclusions**.

Course grade: **60% leaderboard ranking grade (from Private rank bands) + 40% report grade**; it is not the raw Kaggle metric multiplied by ten. The report rubric prioritizes justified insights, reproducibility, and fair comparisons. Read the full Rules page for deadlines and integrity requirements; this repository has not independently verified it.

Public external data, pretrained models, and third-party code may be used with clear sourcing. **Forbidden:** acquiring hidden labels, reconstructing Public/Private membership, hand-labeling the test answer key, exploiting leaderboard feedback to infer hidden labels, or exchanging another team's solution/submission. Disclose unsupervised use of visible test metadata; avoid leakage and leaderboard overfitting.

These are competition provisions as recorded in the saved sources, not independently verified against a live page (see [Current policy and source status](#current-policy-and-source-status)). The disclosure sentence is not a blanket ban on transductive use: transductive/unsupervised use of visible test metadata is conditionally permitted under the current user policy above, with a declared local query-pool simulation and no pool labels.

## Results

| Run | Validation Q | Validation R | Validation score | Kaggle Public | Private |
|---|---:|---:|---:|---:|---:|
| Non-ML development diagnostics | See table below | 1.0 | See table below | Not used | Unknown |
| Classical nested development (matched, primary) | 0.455506 | 0.823170 | 0.586131 ± 0.012441 | Not used | Unknown |
| Classical nested development (general, diagnostic) | 0.518683 | 0.844115 | 0.640852 ± 0.029323 | Not used | Unknown |
| Semantic development-selected KRR/BGE (matched, primary) | 0.468351 | 0.818357 | 0.595542 ± 0.019373 | Not used | Unknown |
| Semantic development-selected KRR/BGE (general, diagnostic) | 0.547559 | 0.822554 | 0.655119 ± 0.026418 | Not used | Unknown |
| Change 06 title-only BGE, fixed policy (matched, diagnostic) | 0.462236 | 0.831331 | 0.594040 ± 0.018742 | Not used | Unknown |
| Change 06 title+abstract BGE, fixed policy (matched, diagnostic) | 0.455798 | 0.820558 | 0.585898 ± 0.020127 | Not used | Unknown |
| Change 06 title+abstract TF-IDF/Ridge, fixed policy (matched, diagnostic) | 0.431099 | 0.794242 | 0.558604 ± 0.021775 | Not used | Unknown |
| Change 07 confirmatory primary `semantic-krr-bge` (final 298) | 0.420586 | 0.841772 | 0.560914 | 0.66303 (user-reported Public) | Unknown |
| Change 07 confirmatory fallback `classical-char` (final 298) | 0.420175 | 0.867089 | 0.566052 | Not used | Unknown |
| Change 08 incumbent fixed tuple (matched, reused development) | 0.462680 | 0.834750 | 0.595254 ± 0.017672 | Historical feedback only | Unknown |
| Change 08 nested cutoff-only F (matched) | 0.471774 | 0.795301 | 0.592049 ± 0.016199 | Not used | Unknown |
| Change 08 nested alternative-score S (matched) | 0.469566 | 0.801115 | 0.591604 ± 0.016758 | Not used | Unknown |
| Change 08 nested count-adaptive A (matched) | 0.471132 | 0.801803 | 0.593161 ± 0.013893 | Not used | Unknown |
| Change 09 incumbent inclusion head (matched, reused development) | 0.462680 | 0.834750 | 0.595254 ± 0.017672 | Historical feedback only | Unknown |
| Change 09 nested RBF SVM D (matched) | 0.464873 | 0.840228 | 0.598497 ± 0.017554 | Not used | Unknown |
| Change 09 fixed deployment RBF SVM D (matched) | 0.464682 | 0.841391 | 0.598618 ± 0.017410 | 0.66083 (user-reported Public) | Unknown |
| Change 10 fixed-head Qwen D (matched, reused development) | 0.465794 | 0.843524 | 0.600077 ± 0.018808 | Not queried; publication refused | Unknown |
| Change 10 fixed-head Qwen D (general, diagnostic) | 0.537903 | 0.860094 | 0.661308 ± 0.027979 | Not queried | Unknown |
| Change 10 nested representation selector (matched) | 0.465992 | 0.843519 | 0.600244 ± 0.017682 | Not queried | Unknown |
| Change 10 authorized D/Qwen (final 596) | — | — | — | 0.65700 (user-reported Public) | Unknown |
| Change 11 incumbent A (test-aware sensitivity) | 0.484751 | 0.836617 | 0.613586 ± 0.017462 | Not queried | Unknown |
| Change 11 B1, conditional ordering only (test-aware) | 0.482922 | 0.836617 | 0.612090 | Not queried | Unknown |
| Change 11 B2, conditional selection only (test-aware) | 0.482370 | 0.831365 | 0.610251 | Not queried | Unknown |
| Change 11 B3, combined (test-aware) | 0.480545 | 0.831365 | 0.608764 | Not queried | Unknown |

Change 11 rows use a new observable-population sensitivity construction, not an independent holdout or a directly comparable replacement for historical matched/general results. The test-aware partitions overlap; all qualification uses paired variants on identical boundaries. The frozen decision for that run was **retain-incumbent**.

The user-reported Change 07 Public score is external feedback only; it was not used to alter the sealed primary/fallback decision. The Change 09 RBF SVM challenger's user-reported Public score is `0.66083`, below the incumbent's `0.66303`; the incumbent remained the selected submission in those runs. The authorized Change 10 Qwen CSV's user-reported Public score is `0.65700`, also below the incumbent; it is external feedback only and did not alter the sealed representation choices, thresholds or incumbent selection. The classical rows are the development-selected `multiclass-logistic/char` family;
they are optimistic development comparisons over overlapping 298-paper holdouts,
not independent or final estimates. Final-holdout performance is unmeasured and
Private performance is unknown.

The semantic rows are likewise post-hoc development-selected on reused,
overlapping holdouts. Their matched paired delta against the frozen classical
comparator is +0.009411 (sample SD 0.017776), within observed variability; this
does not establish an improvement. Separate semantic inner-only nested-winner
scores are 0.589994 ± 0.023304 matched and 0.651605 ± 0.025316 general.

The Results rows and the Change 01–11 sections below are **historical run records**. The goal-mode sections are run-specific records of the prior deployment and the active renewed search. Their approval gates, caps, sealed/closed registries, "selected/retained" outcomes and stop conditions are not current project-wide rules. See [Current policy and source status](#current-policy-and-source-status).

## Implemented Change 01 foundation

Strict data loading and read-only preparation verification are implemented.
The report records observed counts, missingness, repeated DOI/title diagnostics,
checksums, and differences against the documented descriptive expectations.

Verified from the repository root:

```bash
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/foundation.py validate-data --config experiments/foundation.json --out artifacts/change01/data-validation.json
```

See `experiments/change01.md` for measured evidence and scope.

The exact evaluator is implemented with hand-calculated fixtures and an
independent reference; its verification command checks 1,000 deterministic cases:

```bash
uv run --frozen python scripts/foundation.py verify-evaluator --seed 20261023 --cases 1000
```

Grouped split generation reserves a 298-paper final holdout first, then creates
five matched and five general development partitions with 1,898 training rows
each. Final records are excluded from every development fit and evaluation.
Matched quotas approximate the observable test venue mix; repeated development
holdouts overlap and are not independent observations.

```bash
uv run --frozen python scripts/foundation.py generate-splits --config experiments/foundation.json --out artifacts/change01/splits.json
```

The baseline runner compares three all-selected, non-ML ordering diagnostics on
the same development partitions. It rejects reserved-final evaluation. These
results describe five overlapping holdouts per geometry; variation is descriptive.

```bash
uv run --frozen python scripts/foundation.py run-baselines --config experiments/foundation.json --splits artifacts/change01/splits.json --out artifacts/change01/baselines.json
```

| Geometry | Policy | Q mean ± sample SD | R mean | Score mean ± sample SD | Selected |
|---|---|---:|---:|---:|---:|
| matched | recommend-all | 0.328207 ± 0.016671 | 1.000000 | 0.494022 ± 0.018727 | 100% |
| matched | random | 0.316477 ± 0.016763 | 1.000000 | 0.480594 ± 0.019596 | 100% |
| matched | venue-mean | 0.340771 ± 0.009521 | 1.000000 | 0.508261 ± 0.010617 | 100% |
| general | recommend-all | 0.367721 ± 0.020391 | 1.000000 | 0.537450 ± 0.022031 | 100% |
| general | random | 0.359802 ± 0.023592 | 1.000000 | 0.528836 ± 0.026037 | 100% |
| general | venue-mean | 0.387726 ± 0.026388 | 1.000000 | 0.558370 ± 0.027876 | 100% |

Final-holdout performance is unmeasured and Private performance is unknown. Full
precision results, paired comparisons, overlap counts and representative errors
are saved in `artifacts/change01/baselines.json`. No predictive model or
competitive submission was created in Change 01.

## Implemented Change 02 classical comparison

Three supervised model families are crossed with five fold-fitted sparse
representations: binary Logistic Regression for `P(Label>1)`, Ridge for raw
normalized gain `(Label-1)/4`, and multiclass Logistic Regression for rating
probabilities and both utilities. Features are word TF-IDF, character `char_wb`
TF-IDF (n-grams 2–5), word+character, metadata (venue, year, title length), and
character+metadata. All vocabularies, encoders, scalers and models are fitted
inside each inner or outer training complement; reserved-final labels are never
read analytically. ICLP training rows are retained.

Each of the ten existing 298-paper development partitions is an outer reporting
set. Three shared inner partitions (1,600 training / 298 validation) per outer
perform inner-only hyperparameter and policy selection with the canonical
harmonic score. Policies are recommend-all, top-k gain/probability/blend, and an
inclusive probability threshold. Only the recommended family's development
evidence is promoted here; full 15-family, paired, policy-row, length-ablation
and error evidence is in `experiments/change02.md`,
`artifacts/change02/comparison.md`, `artifacts/change02/decomposition.json` and
`artifacts/change02/errors.json`.

Verified commands:

```bash
uv run --frozen python scripts/classical.py prepare-protocol --config experiments/classical.json --out artifacts/change02/inner-splits.json
uv run --frozen python scripts/classical.py run --config experiments/classical.json --inner-splits artifacts/change02/inner-splits.json --out artifacts/change02/results.json
uv run --frozen python scripts/classical.py summarize --config experiments/classical.json --results artifacts/change02/results.json --out artifacts/change02/comparison.md --recommendation-out artifacts/change02/recommendation.json
uv run --frozen python scripts/classical.py decompose --config experiments/classical.json --results artifacts/change02/results.json --recommendation artifacts/change02/recommendation.json --out artifacts/change02/decomposition.json
uv run --frozen python scripts/classical.py analyze-errors --config experiments/classical.json --results artifacts/change02/results.json --recommendation artifacts/change02/recommendation.json --out artifacts/change02/errors.json
uv run --frozen python scripts/classical.py global-oracle --config experiments/classical.json --out artifacts/change02/global-oracle.json
```

Development-selected recommendation: **`multiclass-logistic/char`**, matched
Q/R/score `0.455506 / 0.823170 / 0.586131 ± 0.012441`, general diagnostic
`0.640852 ± 0.029323`. The paired matched score gain against the same-fit
all-selected policy is `+0.036644` (sample SD `0.008703`) and against the
Change 01 venue-mean diagnostic `+0.077870` (sample SD `0.007235`). These are
descriptive paired differences across overlapping holdouts, not independent
significance claims. The family was selected using the same development
comparison, so the score is optimistic; the inner-only `nested-winner` procedure
instead scores `0.575704 ± 0.019205` matched/`0.640981 ± 0.029285` general.

Conditional decomposition of the recommended family (matched): all-selected
`0.549488`, model-selected `0.586131`, random-order same-mask `0.532202`,
oracle-order same-mask `0.614000`, oracle-selection fixed-order `0.726545`.
Selection effect is `+0.036644`; model ordering over random is `+0.053929`;
oracle-ordering headroom is `+0.027869`; oracle-selection headroom is
`+0.140413`. Oracle conditions are nondeployable, conditional upper bounds and
are not additive. An unconditional global true-gain oracle that sorts all 298
split papers by gain and sweeps every prefix `k=0..n` scores `0.746799 ±
0.008784` matched and `0.780396 ± 0.010629` general (Q `0.595976`/`0.639977`,
R `1.0`, selected 61.0%/64.8%); this is the absolute upper bound, not attainable
performance (`artifacts/change02/global-oracle.json`). Title-length controls
show the largest matched declines for
metadata-only models (about −0.007 to −0.010) and small/mixed effects for
character+metadata.

Final-holdout performance remains unmeasured, Private performance is unknown,
and no test prediction, submission, final refit or Kaggle action exists.

Run the automated suite:

```bash
uv run --frozen python -m unittest discover -s tests -t . -v
```

Change 02 acceptance recorded 91 passing tests. Its full command sequence was reproduced from a separate
clean temporary checkout with a fresh environment restored by `uv sync --frozen`.
Data reports and split manifests matched byte for byte; complete baseline result
fields matched exactly. Change 02's inner memberships, predictions, choices,
priorities and metrics also reproduced from the clean snapshot. Acceptance logs
are in `artifacts/change01/clean-reproduction.json` and
`artifacts/change02/acceptance.json`.

## Implemented Change 03 semantic comparison and content-bound caches

The real offline matrix contains **150 tuned cells and 50 fixed controls** over
the original ten outer/thirty inner partitions. Five title representations are
crossed with Ridge, RBF Kernel Ridge and RBF SVR, plus fixed-C binary inclusion
heads and inner-selected policies. Encoders are pinned MPNet/BGE snapshots;
hybrids are fixed equal-weight, normalized single-encoder+character blocks.
No authors, DOI, new metadata predictors, abstracts or encoder fine-tuning enter
this change. ICLP training records are retained.

**The cache-identity defect is resolved.** Schema 2 hashes exact vector values
with canonical dtype/shape/ordered-ID headers and C-order little-endian bytes,
then binds both encoder payload hashes and extraction provenance into the store
identity. Supervised roots/components carry that digest and its verifiable
descriptor. A `1e-7` change now invalidates dependent prediction caches even though
the vectors are numerically close. Numerical tolerances never define cache
identity. Immutable storage prevents mutation after hashing; stale/corrupt caches
fail explicitly. Schema-1 artifacts are preserved and are not silently upgraded.

New accepted outputs are under **`artifacts/change03/cache-v2/`**. The old measured
scores remain valid: all 200 old cells reproduce exactly after the repair. The
2,431-file preservation inventory confirms that old artifacts were not overwritten.
See `experiments/change03.md` for the complete matrix, controls, paired effects,
LICS/high-value examples, resource costs and precise serialization design.

Verified core commands (these paths are already completed; substitute a new
namespace for fresh reproduction). Original data and historical Change 01/02
evidence must be restored at their registered checksums first:

```bash
uv sync --frozen
uv run --frozen python scripts/semantic.py prepare --config experiments/semantic.json --out artifacts/change03/cache-v2/references.json
uv run --frozen python scripts/semantic.py acquire-models --config experiments/semantic.json --model-dir artifacts/change03/model-assets --out artifacts/change03/cache-v2/models.json
uv run --frozen python scripts/semantic.py encode --config experiments/semantic.json --models artifacts/change03/cache-v2/models.json --out artifacts/change03/cache-v2/embeddings/index.json --fresh
uv run --frozen python scripts/semantic.py run --config experiments/semantic.json --references artifacts/change03/cache-v2/references.json --embeddings artifacts/change03/cache-v2/embeddings/index.json --cache artifacts/change03/cache-v2/predictions --out artifacts/change03/cache-v2/results.json --fresh
uv run --frozen python scripts/semantic.py summarize --config experiments/semantic.json --results artifacts/change03/cache-v2/results.json --out artifacts/change03/cache-v2/comparison.md --json-out artifacts/change03/cache-v2/comparison.json --recommendation-out artifacts/change03/cache-v2/recommendation.json
uv run --frozen python scripts/semantic.py analyze-errors --config experiments/semantic.json --results artifacts/change03/cache-v2/results.json --out artifacts/change03/cache-v2/errors.json
uv run --frozen python scripts/semantic.py verify --config experiments/semantic.json --results artifacts/change03/cache-v2/results.json --out artifacts/change03/cache-v2/acceptance.json
```

`prepare` requires a new output path. Acquisition is the explicit restoration/
network stage; `encode` uses verified local assets, excludes final/test titles and
resumes validated 256-record shards. `run` is vector-cache-only; downstream
policies/reports cannot encode or fit. CPU PyTorch and the numerical environment
are pinned. Source/lock/software/content drift requires an explicit fresh cache
destination, not an overwrite of prior complete outputs.

`verify` additionally requires actual test/reproduction receipts, not just a model
result. `scripts/semantic_acceptance.py` records command arrays, working directories,
exits, logs and proofs. Its `offline -- scripts/semantic.py ...` mode prohibits
sockets/address lookup, and `offline --cache-only` also forbids fitting/encoding.
The verified `clean`, `fresh-fit`, `replay`, `proofs` and `certify` actions complete
the acceptance sequence; exact executed commands are in
`artifacts/change03/cache-v2/execution-evidence.json`.

**160 tests pass.** Fresh locked-environment extraction, full fresh fitting,
planned interruption/resume, and guarded unchanged replay pass; observed vector
and utility differences are zero, and all choices/masks/priorities/metrics match.
Both main and clean verification report complete acceptance. Extraction produces
4,392 vectors in 18 shards (~142–145 seconds), full fresh matrices take ~1,234–1,246
stage seconds, and unchanged replay takes ~94 seconds with zero fits/encodes.
Final holdout remains unmeasured, Private unknown; no test-priority/Kaggle output
or automatic next change exists.

## Implemented Change 04 historical ensemble replication

Change 04 independently reimplements the selected historical MPNet/BGE ensemble
heads under that run's leakage-safe protocol. The additive package is
`src/reading_priority/historical_ensemble/` with `scripts/ensemble.py` and
`scripts/ensemble_acceptance.py`; the closed protocol is
`experiments/ensemble.json`. No original data, accepted Change 01–03 artifact,
historical source byte, or main dependency lock was changed.

The frozen matrix is six configurations × ten outer partitions = 60 primary
cells, plus the two original accepted reference streams × ten = 20 reference
rows. Eight unique supervised fits run per outer (80 total): SVR and MPNet
inclusion KRR are shared, while lexical Ridge and BGE mixed KRR each have three
feature variants. The selected heads use original `Label` and `1[Label>1]`
targets, the source .25/.75 final blend, unbounded `.8*(rating-1)/4+.2*inclusion`
selection, half-up 65% count, raw-rating order, lexical ID ties and
`linspace(10,1,m)` priorities. No historical search, inner tuning, clipping,
probability calibration or component filter is replayed.

Measured matched results (`artifacts/change04/final/comparison.json`) are:
classical fixed-policy control `0.585145`, BGE-only `0.599813`, MPNet-only
`0.591144`, full ensemble `0.600569`, no-author `0.600432` and no-lexical
`0.601911` mean score. The accepted original references remain distinct at
classical `0.586131` and KRR/BGE `0.595542` matched. The full ensemble has the
highest matched mean, but its paired advantage over classical (`+0.014438`) and
KRR/BGE (`+0.005027`) is within observed partition variation. The advisory
recommendation for that run was therefore to **retain accepted classical and keep the full
ensemble as a development challenger**; this is reused-development evidence,
not a final or independent estimate.

Equivalence evidence covers synthetic features/kernels/heads/selection (max
observed error `1.11e-16`), a bounded real-development subset with verified
vectors and guarded labels (`2.22e-16`), and an isolated source-era environment
(Python 3.12.3, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.6.1, pandas 2.2.3;
max `2.78e-17`). Decisions, masks and priorities are exact. Fresh fit,
interruption/resume (10 preserved, 70 remaining fits), zero-fit replay, report
replay and a clean locked-environment reproduction all match exactly. The clean
snapshot also re-extracted the pinned encoders: 4,392 records in 18 shards,
149.668 s wall, with byte-identical vectors and identical content identity. The
main fresh run used 16.086 s wall, 15.045 s CPU, 505,904 KiB peak RSS and
17,370,128 bytes of supervised cache.

**239 tests pass.** `artifacts/change04/final/acceptance.json` reports complete
acceptance with 44 checks; the 6,724-file preservation inventory is unchanged.
Final-holdout performance is **unmeasured**, Private is **unknown**, and no test
priority, submission, Kaggle action or Change 05 was created. See
`experiments/change04.md` for the full mapping, audit, ablations, paired
variability, LICS/high-value errors and exact command sequence.

Verified core commands (substitute a new `<run>` namespace for fresh work):

```bash
uv sync --frozen
uv run --frozen python scripts/ensemble.py prepare --config experiments/ensemble.json --out artifacts/change04/<run>/references.json
uv run --frozen python scripts/ensemble.py verify-equivalence --config experiments/ensemble.json --out artifacts/change04/<run>/equivalence.json
uv run --frozen python scripts/ensemble.py run --config experiments/ensemble.json --references artifacts/change04/<run>/references.json --embeddings artifacts/change03/cache-v2/embeddings/index.json --cache artifacts/change04/<run>/predictions --out artifacts/change04/<run>/results.json --fresh
uv run --frozen python scripts/ensemble.py summarize --config experiments/ensemble.json --results artifacts/change04/<run>/results.json --out artifacts/change04/<run>/comparison.md --json-out artifacts/change04/<run>/comparison.json --recommendation-out artifacts/change04/<run>/recommendation.json
uv run --frozen python scripts/ensemble.py analyze-errors --config experiments/ensemble.json --results artifacts/change04/<run>/results.json --out artifacts/change04/<run>/errors.json
uv run --frozen python scripts/ensemble.py audit --config experiments/ensemble.json --equivalence artifacts/change04/<run>/equivalence.json --results artifacts/change04/<run>/results.json --out artifacts/change04/<run>/replication-audit.json --markdown-out artifacts/change04/<run>/replication-audit.md
uv run --frozen python -m unittest discover -s tests -t . -v
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/foundation.py verify-evaluator --seed 20261023 --cases 1000
uv run --frozen python scripts/ensemble.py verify --config experiments/ensemble.json --results artifacts/change04/<run>/results.json --out artifacts/change04/<run>/acceptance.json
```

`run` is cache-only and never encodes; `--fresh` requires a new destination and
resume reuses only verified compatible units. `scripts/ensemble_acceptance.py`
records the executed acceptance actions, offline socket guards, fit/encode
replay guards, interruption proof, clean snapshot, isolated cross-version
receipt and proof hashes. Reports regenerate from frozen outputs without fitting.

## Implemented Change 05 external-abstract feasibility

Change 05 asks whether trustworthy public abstracts are worth a later modeling
experiment. It does **not** fit, encode or score an enriched model. The isolated
package is `src/reading_priority/abstract_enrichment/`, with
`scripts/abstracts.py`, `scripts/abstracts_acceptance.py` and the closed
configuration `experiments/abstracts.json`.

The pipeline attempts all 2,494 train and 596 formatted-test papers, using DOI
only as a candidate hint and treating non-DOI URLs as invalid for lookup. It
applies versioned title/year/venue/author rules, bounded inverted-index
reconstruction, placeholder/title-copy/length screens, cross-title reuse
quarantine, exact title fallback and separate snapshot/feature identities.
Reserved-final labels are never looked up; development labels enter only the
protected coverage/bias report.

Verified command surface:

```bash
uv sync --frozen
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/abstracts.py prepare --config experiments/abstracts.json --out artifacts/change05/<run>/references.json
uv run --frozen python scripts/abstracts.py acquire --config experiments/abstracts.json --references artifacts/change05/<run>/references.json --cache artifacts/change05/main/acquisition --resume
uv run --frozen python scripts/abstracts.py freeze --config experiments/abstracts.json --references artifacts/change05/main-v5/references.json --cache artifacts/change05/main-v5/acquisition --out artifacts/change05/main-v5/snapshot/index.json
uv run --frozen python scripts/abstracts.py analyze --config experiments/abstracts.json --snapshot artifacts/change05/main-v5/snapshot/index.json --out artifacts/change05/main-v5/quality.json --audit-out artifacts/change05/main-v5/audit.json
uv run --frozen python scripts/abstracts.py report --config experiments/abstracts.json --snapshot artifacts/change05/main-v5/snapshot/index.json --quality artifacts/change05/main-v5/quality.json --out artifacts/change05/main-v5/feasibility.md --json-out artifacts/change05/main-v5/feasibility.json
uv run --frozen python scripts/abstracts.py replay --config experiments/abstracts.json --snapshot artifacts/change05/main-v5/snapshot/index.json --out artifacts/change05/<replay>/snapshot/index.json
uv run --frozen python scripts/abstracts_acceptance.py proofs --run artifacts/change05/main-v5 --snapshot artifacts/change05/main-v5/snapshot/index.json --references artifacts/change05/main-v5/references.json --quality artifacts/change05/main-v5/quality.json --report artifacts/change05/main-v5/feasibility.json --full
uv run --frozen python scripts/abstracts_acceptance.py certify --run artifacts/change05/main-v5 --snapshot artifacts/change05/main-v5/snapshot/index.json --report artifacts/change05/main-v5/feasibility.json --out artifacts/change05/main-v5/acceptance.json
```

Measured accepted run (`artifacts/change05/main-v5/`):

| Population | Usable abstracts / papers | Coverage |
|---|---:|---:|
| All train (label-free) | 1,167 / 2,494 | 46.79% |
| Development (labels only) | 1,028 / 2,196 | 46.81% |
| Test (label-free) | 284 / 596 | 47.65% |

Three bounded invocations produced 1,902 adopted/complete response units and
cumulative recorded usage of USD 0.108; the observed source remaining at the
last probe was USD 0.0009 and no payment was used. The comma-encoding fix made
8 retried queries return HTTP 200, but all returned zero candidate works, so
coverage did not change and nothing was silently promoted. Two question-mark
titles still failed under the first fix; the encoder now handles them, but no
allowance remained to verify those or 11 other priority queries live.

Missingness by cause (unique train+test): 1,196 not yet queried; 265 queried
but unmatched/unresolved; 176 matched works without abstracts; 2 matched works
with rejected/invalid content; 1,451 usable. LICS coverage is strong (73.14%
development, 74.33% test); LPNMR is 0% because confirmed works returned no
abstracts. No content was quarantined; the two reused abstract groups are
same-normalized-title duplicate submissions.

Updated recommendations (`feasibility-review.json`): **further acquisition —
conditional-proceed** only with a free key or explicit multi-day allowance
(about USD 1.46 estimated for 1,461 deferred papers; roughly 15 anonymous days
or 2 days with a free USD 1/day key), otherwise stop at this snapshot; and
**bounded modeling pilot — stop** because current coverage is venue/content
biased and cannot support a general ranking-improvement claim, even though the
exact title-only fallback makes partial enrichment engineering-viable.

Engineering acceptance is complete: `artifacts/change05/main-v5/acceptance.json`
has all checks passing. Offline replay from the portable snapshot reproduces the
same provenance/feature identities and sidecar bytes; clean reproduction from a
relocated source checkout reproduces quality and report JSON exactly; content or
state changes invalidate the dependency identity; and interruption/resume does
not duplicate completed units. The Change 05 acceptance suite (324 tests),
`prepare_data.py --check` and the 1,000-case evaluator verification passed.

**No enriched feature fitting, embedding extraction, prediction, submission,
Kaggle action or automatic Change 06 was performed by Change 05.** A separately
authorized limited Phase 4 pilot is documented below as Change 06; broad Phase 4
search remains unapproved. See `experiments/change05.md` for the full rules,
audit notes, resource accounting and limitations.

## Implemented Change 06 limited Phase 4 enriched-reading pilot

The user authorized a bounded exploratory Phase 4 pilot on the immutable
`main-v5` snapshot after accepting the Change 05 feasibility review. No API
acquisition, final-holdout access, Kaggle action, external model, encoder
fine-tuning, ensemble-weight search or automatic follow-up was performed. The
frozen feature-input identity is
`a5ac711d6b23cadc80ac5cb8860851f6fd3d31cb8eb0bff9466953220e7502c9`.

The isolated package is `src/reading_priority/enriched_pilot/`, with
`scripts/enriched_pilot.py` and the closed configuration
`experiments/enriched_pilot.json`. Three fixed representations use identical ten
outer partitions, a fixed `top-gain` 0.70 selection/ordering policy and the
official Q/R harmonic score:

| ID | Representation | Estimator |
|---|---|---|
| `title_bge` | accepted title-only BGE | accepted Change 03 KRR/BGE saved predictions; same per-outer alpha/gamma |
| `enriched_bge` | exact title+abstract for usable text, exact title otherwise | KRR, same per-outer alpha/gamma |
| `enriched_tfidf_ridge` | same frozen enriched text | word TF-IDF fit inside each training fold + Ridge alpha 1 |

The primary representation-only comparison is `enriched_bge - title_bge`.
The title-only baseline's fixed-policy matched score is `0.594040`; its saved
original-policy matched context is `0.595542`. Enriched BGE scores
`0.585898 ± 0.020127`, and TF-IDF/Ridge scores `0.558604 ± 0.021775`. Enriched BGE
is negative in `0/5` matched and `0/5` general folds: matched score delta
`-0.008142` (Q `-0.006438`, R `-0.010773`), general delta `-0.014201`. The
TF-IDF/Ridge challenger is also negative in every fold.

Development usable coverage is `1,028/2,196 = 46.81%`; `1,168` papers use the
exact title fallback. Only two BGE inputs were truncated by the 512-token limit.
The enriched representation lost `0.017184` usable-abstract Q contribution while
gaining `0.008416` on the fallback stratum. LICS Q contribution fell by
`0.005807`, LICS recovered worthwhile papers fell by 16, and rating-1 LICS
inclusions rose by 11; CAV lost 15 recovered worthwhile papers. KR and LPNMR had
small positive changes that did not offset the losses. These are conditional
stratum diagnostics within the global decisions, not independent competition
scores.

Predeclared outcome rules classify the primary result as **negative**; the
secondary TF-IDF/Ridge result is also negative. Additional abstract acquisition
is **not justified by this pilot**. Final performance is unmeasured and Private
performance is unknown.

Verified commands:

```bash
uv sync --frozen
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/enriched_pilot.py prepare --config experiments/enriched_pilot.json --out artifacts/change06/pilot/references.json
uv run --frozen python scripts/enriched_pilot.py encode --config experiments/enriched_pilot.json --references artifacts/change06/pilot/references.json --out artifacts/change06/pilot/enriched/embeddings/index.json --fresh
uv run --frozen python scripts/enriched_pilot.py run --config experiments/enriched_pilot.json --references artifacts/change06/pilot/references.json --embeddings artifacts/change06/pilot/enriched/embeddings/index.json --out artifacts/change06/pilot/results.json
uv run --frozen python scripts/enriched_pilot.py report --config experiments/enriched_pilot.json --results artifacts/change06/pilot/results.json --embeddings artifacts/change06/pilot/enriched/embeddings/index.json --out artifacts/change06/pilot/report.md --json-out artifacts/change06/pilot/analysis.json
uv run --frozen python scripts/enriched_pilot.py verify --config experiments/enriched_pilot.json --references artifacts/change06/pilot/references.json --results artifacts/change06/pilot/results.json --embeddings artifacts/change06/pilot/enriched/embeddings/index.json --report artifacts/change06/pilot/report.md --json-out artifacts/change06/pilot/analysis.json --out artifacts/change06/pilot/acceptance.json
```

`encode` forces local-only pinned BGE loading; `run`, `report` and `verify` are
vector-cache-only. `verify` fresh-fits both enriched configurations and replays
the analysis/report. Enriched vector content is bound to exact text fingerprints,
the snapshot/feature identities, encoder assets and inference profile; a changed
abstract or state invalidates the dependent cache. A second fresh-process
extraction to `artifacts/change06/replay/` reproduced all nine shard bytes and the
BGE content identity exactly; stable outer results/analysis matched, with only
volatile runtime counters differing. The proof is
`artifacts/change06/replay/proof.json`. This is a same-host, same-locked-
environment replay with pinned local assets, not a cold-network or cross-hardware
claim.

Engineering acceptance is complete at
`artifacts/change06/pilot/acceptance.json`. The full suite has **337 passing
tests**. Change 06 stops for review and creates no automatic Change 07. See
`experiments/change06.md` for the full protocol, tables, failure analysis,
resource accounting and limitations.

## Implemented Change 07 finalization and local submission

Change 07 closes the candidate set to four frozen deployment tuples and executes
one bounded development comparison, one sealed primary/fallback decision, one
2,196→298 confirmatory event, and a full 2,494→596 training/prediction run with
independent structural validation and clean locked-environment reproduction. The
primary is `semantic-krr-bge`; the distinct fallback is `classical-char`. The
higher fallback final score was reported but did not promote the fallback.

| Item | Measured result |
|---|---|
| Frozen matched leader | `historical-full` `0.600569` |
| Primary development mean | `semantic-krr-bge` `0.595254 ± 0.017672` |
| Fallback development mean | `classical-char` `0.589344 ± 0.015454` |
| Confirmatory primary score | `0.560914` (Q `0.420586`, R `0.841772`, 209 selected) |
| Confirmatory fallback score | `0.566052` (Q `0.420175`, R `0.867089`, 209 selected) |
| Material audit | passed for both; no flag |
| Published CSV | 596 rows, 418 selected, SHA-256 `85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec` |
| Structural validation | all checks passed |
| Clean reproduction | byte-identical CSV; zero new final evaluations |
| Private performance | unknown; no Kaggle action |

This `85c26d8b…` CSV is the historical sealed Change 07 candidate, not the current deployed goal CSV (`8e2d800…`; see [Current policy and source status](#current-policy-and-source-status)).

The exact command sequence, decisions, development tables, diagnostics, costs,
source-correction disclosure and limitations are in `experiments/change07.md`
and `artifacts/change07/main-v3/`. Execution stops at `awaiting-human-review`;
no upload or automatic follow-up change is performed.

### Verified Change 07 commands

```bash
uv sync --frozen
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/foundation.py verify-evaluator --seed 20261023 --cases 1000
uv run --frozen python -m unittest discover -s tests -t . -v
uv run --frozen python scripts/finalize.py prepare --config experiments/finalization.json --run artifacts/change07/main-v3
uv run --frozen python scripts/finalize.py compare --config experiments/finalization.json --run artifacts/change07/main-v3
uv run --frozen python scripts/finalize.py decide --config experiments/finalization.json --run artifacts/change07/main-v3
uv run --frozen python scripts/finalize.py evaluate-final --config experiments/finalization.json --run artifacts/change07/main-v3
uv run --frozen python scripts/finalize.py generate --config experiments/finalization.json --decision artifacts/change07/main-v3/decision.json --final-receipt artifacts/change07/main-v3/final/receipt.json --out artifacts/change07/main-v3/submission
uv run --frozen python scripts/finalize.py validate-submission --config experiments/finalization.json --bundle artifacts/change07/main-v3/submission
uv run --frozen python scripts/finalize.py reproduce --config experiments/finalization.json --run artifacts/change07/main-v3 --workdir /tmp/opencode/change07-clean
uv run --frozen python scripts/finalize.py verify --config experiments/finalization.json --run artifacts/change07/main-v3
uv run --frozen python scripts/finalize.py report --config experiments/finalization.json --run artifacts/change07/main-v3
```

`artifacts/change07/main-v3/submission/submission.csv` is the local candidate
for human review. No Kaggle submission was made.

## Implemented Change 08 BGE selection-policy optimization

The additive `src/reading_priority/selection_optimization/` package and
`scripts/selection.py` compare **48 deduplicated policies** on the unchanged BGE
KRR alpha=1/gamma=2 and C=1 genuine inclusion classifier. Nine fixed fractions
(.58–.74 by .02), five inclusion scores, and three inclusion-mass adaptive
multipliers (.90/1.00/1.10) vary selection only; raw-gain reading order and textual
ID ties are fixed. Adaptive counts are a model-implied heuristic, without a
calibration or optimality claim. Diagnostics include count/equal-count contrasts,
all-selected and a conditional nondeployable cutoff oracle.

The ten/thirty outer/inner memberships remain unchanged. All **80 development
head components** were imported through read-only verified Change 03/07 bridges,
with zero fresh development fits or encodes. Inner-only F/S/A/global choices and
modal deployment policies were sealed before outer scoring. Development excludes
reserved IDs/title groups; full-data labels are available only in audited sealed
deployment fitting. No additional final evaluation occurred.

**Outcome: the incumbent was retained; zero challengers qualified.** Nested matched score
deltas are F `-0.003205`, S `-0.003650`, A `-0.002093`, global `-0.002265`.
Both nested and exact deployment evidence fail the frozen qualification rubric;
no fraction, weight or safeguard was revised after the outcomes. The .64 fixed
deployment replay scores `0.594379` matched, while adaptive 1.10 scores `0.593009`;
these are descriptive development-selected replays, not fresh final estimates.
Reused holdouts overlap and the predictor has historical selection exposure.

### Final evidence and human-review file

- Run: `artifacts/change08/main-v2/`; acceptance is complete and state is
  `awaiting-human-review`.
- Local CSV: `artifacts/change08/main-v2/submissions/incumbent-v1/submission.csv`.
  It is byte-identical to the original Change 07 CSV, with 596 rows and 418
  selected. All candidate-specific validation checks pass.
- Evidence: `protocol.json`, `inner-choices.json`, `comparison.json/.md`,
  `policy-sensitivity.json`, `errors.json`, `recommendation.json`,
  `submission-manifest.json`, `clean-reproduction.json`, `execution-evidence.json`,
  `acceptance.json`, and `report.md`.
- Clean reproduction restores a fresh `uv sync --frozen` environment, independently
  extracts all **3,090 BGE title vectors**, freshly fits both heads, reruns the
  development decision procedure without copied Change 08 caches/decisions,
  and matches utilities, choices, paired results, validations and CSV bytes exactly.
- A deliberate interruption after ten complete utility units resumes safely;
  unchanged prediction/tuning/comparison/decision replay passes with
  fit/encode/network guards. All 22,542 protected historical files and the final
  consumption journal remain unchanged.
- **425 tests**, data preparation verification and 1,000 independent-reference
  evaluator cases pass. Exact commands/log hashes are retained in `checks/`.

### Executed Change 08 commands

The paths below contain completed immutable outputs. For a fresh run, use a new
run/workdir namespace and restore the checksum-verified original datasets,
Change 01–07 reference artifacts and pinned local model assets first.

```bash
uv sync --frozen
uv run --frozen python scripts/selection.py prepare --config experiments/selection.json --run artifacts/change08/main-v2
uv run --frozen python scripts/selection.py replay-incumbent --config experiments/selection.json --run artifacts/change08/main-v2
uv run --frozen python scripts/selection.py predict --config experiments/selection.json --run artifacts/change08/main-v2
uv run --frozen python scripts/selection.py tune --config experiments/selection.json --run artifacts/change08/main-v2
uv run --frozen python scripts/selection.py compare --config experiments/selection.json --run artifacts/change08/main-v2
uv run --frozen python scripts/selection.py recommend --config experiments/selection.json --run artifacts/change08/main-v2
uv run --frozen python scripts/selection.py generate --config experiments/selection.json --run artifacts/change08/main-v2
uv run --frozen python scripts/selection.py validate-submissions --config experiments/selection.json --run artifacts/change08/main-v2
uv run --frozen python scripts/selection.py reproduce --config experiments/selection.json --run artifacts/change08/main-v2 --workdir /tmp/opencode/change08-clean-main-v2
PYTHONPATH=src uv run --frozen python -m reading_priority.selection_optimization.checks --run artifacts/change08/main-v2
uv run --frozen python scripts/selection.py verify --config experiments/selection.json --run artifacts/change08/main-v2
uv run --frozen python scripts/selection.py report --config experiments/selection.json --run artifacts/change08/main-v2
```

The checks helper executes the full unittest, data-check and evaluator commands
listed earlier and retains their actual logs. `experiments/change08.md` records
the full protocol, measured Q/R effects, rejection reasons, source identities,
resource scope and development/Public/Private limitations. The previously
submitted incumbent was retained; these results justified no additional challenger upload.
Human review was required for that run. No Kaggle action, automatic replacement or commit
was performed by this workflow.

## Implemented Change 09 bounded inclusion-head modeling

The additive `src/reading_priority/inclusion_head/` package, `scripts/inclusion.py`
and `experiments/inclusion.json` test whether the accepted unweighted logistic
inclusion head is the remaining bottleneck. The BGE encoder, float64 L2 features,
KRR `alpha=1`/`gamma=2` gain on `(Label-1)/4`, selection score
`.75*clip(gain,0,1)+.25*P(Label>1)`, `ceil(.70*N)` count, and raw-gain order are
frozen. Only the inclusion classifier, class weighting, nonlinearity, and grouped
training-only Platt calibration vary.

The sealed registry contains 24 configurations: A (accepted native C=1 logistic,
zero fits), B (cost-sensitive logistic), C (squared-hinge linear SVM), D (RBF SVM),
and E (one shallow balanced tree). All forty Change 08 gain units were imported
read-only; no candidate refits KRR or encodes. The 960 units and 3,680 base fits are
inside the sealed 1,000-unit/5,000-fit caps.

**Measured outcome: one promotion recommendation.** Nested
inner-selected Candidate D `D:C0.1:g2` scores `0.598497` matched (delta `+0.003243`,
median `+0.003512`, 4/5 positive, worst `-0.000746`); fixed deployment D scores
`0.598618` (delta `+0.003364`). General nested delta is `-0.001285`, within the
`-0.003` safeguard. CAV/LICS recall and combined rating-4/5 false-exclusion
safeguards pass in both layers. B, C and E are rejected. D's ROC-AUC/F1 are not
uniformly better than A, so the gain is a selection effect under the fixed policy,
not evidence of a better global classifier.

The original sealed run (`artifacts/change09/main-v1`) correctly refused publication
because the Change 07 audit covers the original predictive tuple only. After explicit
user authorization, the separate authorized run (`artifacts/change09/authorized-v1`,
`experiments/inclusion-authorized.json`) fitted the full-data RBF SVM inclusion head
and published the validated challenger CSV. The incumbent CSV remains byte-identical
with SHA-256 `85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec`.

### Executed Change 09 commands

```bash
uv sync --frozen
uv run --frozen python scripts/inclusion.py prepare --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py replay-incumbent --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py fit-inclusion --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py tune --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py compare --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py recommend --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py generate --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py validate-submissions --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py reproduce --config experiments/inclusion.json --run artifacts/change09/main-v1 --workdir /tmp/opencode/change09-clean-main-v1
PYTHONPATH=src uv run --frozen python -m reading_priority.inclusion_head.checks --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py verify --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py report --config experiments/inclusion.json --run artifacts/change09/main-v1
```

Authorized deployment (explicit user authorization for the changed inclusion head):

```bash
uv run --frozen python scripts/inclusion.py prepare --config experiments/inclusion-authorized.json --run artifacts/change09/authorized-v1
uv run --frozen python scripts/inclusion.py replay-incumbent --config experiments/inclusion-authorized.json --run artifacts/change09/authorized-v1
uv run --frozen python scripts/inclusion.py fit-inclusion --config experiments/inclusion-authorized.json --run artifacts/change09/authorized-v1
uv run --frozen python scripts/inclusion.py tune --config experiments/inclusion-authorized.json --run artifacts/change09/authorized-v1
uv run --frozen python scripts/inclusion.py compare --config experiments/inclusion-authorized.json --run artifacts/change09/authorized-v1
uv run --frozen python scripts/inclusion.py recommend --config experiments/inclusion-authorized.json --run artifacts/change09/authorized-v1
uv run --frozen python scripts/inclusion.py generate --config experiments/inclusion-authorized.json --run artifacts/change09/authorized-v1
uv run --frozen python scripts/inclusion.py validate-submissions --config experiments/inclusion-authorized.json --run artifacts/change09/authorized-v1
uv run --frozen python scripts/inclusion.py reproduce --config experiments/inclusion-authorized.json --run artifacts/change09/authorized-v1 --workdir /tmp/opencode/change09-clean-authorized-v1
PYTHONPATH=src uv run --frozen python -m reading_priority.inclusion_head.checks --run artifacts/change09/authorized-v1
uv run --frozen python scripts/inclusion.py verify --config experiments/inclusion-authorized.json --run artifacts/change09/authorized-v1
```

The published challenger CSV is
`artifacts/change09/authorized-v1/submissions/d-0f1d6750ee9b-v1/submission.csv`,
SHA-256 `ac0de402ae370efbf4a68faf97eb278d01cc1c37c4155ea30535683d82c0ba1d`,
596 rows and 418 selected. Its independent validation covers exact IDs, header,
finite/nonnegative priorities, distinct positives, mask, order, and checksum; clean
reproduction matches the bytes exactly. The user-reported Public score is `0.66083`,
below the incumbent's `0.66303`, so the incumbent remained the selected submission for that run.

Clean reproduction independently refits all inclusion heads and calibration in a
fresh locked environment, matches inner choices, deployment configurations,
calibrated probabilities, paired masks/results, the recommendation and refusal, and
the incumbent CSV exactly, and demonstrates interruption/resume after ten complete
units. The full suite has **478 passing tests**; data preparation and the 1,000-case
canonical-evaluator checks pass. See `experiments/change09.md` for the sealed
protocol, full tables, diagnostic definitions, error analysis, resource measurements,
and limitations. The workflow performed no upload; the user-reported Public score is
external feedback, and the incumbent remains selected. No automatic replacement was
performed.

## Implemented Change 10 scientific inclusion representations

The additive `src/reading_priority/representation_inclusion/` package and
`experiments/representations.json` isolate **only the inclusion representation**:
A is accepted BGE; B is SPECTER2 Classification; C is SPECTER2 Proximity; D is
full-dimensional Qwen3-Embedding-0.6B without instructions. All model/base/adapter
revisions, tokenizer assets, cards, weight hashes and extraction profiles are
pinned. SPECTER2 runs in `runtimes/specter2/` with Adapters 1.3.0 and Transformers
4.57.6; the accepted root manifest and lock are unchanged.

The genuine unweighted native logistic head remains C=1/newton-cg on float64-L2
features. All forty accepted KRR gain/native-A units are imported read-only;
gains, 70% selection, `.75*clip(gain,0,1)+.25*p`, raw-gain order and lexical
ties are fixed. Each representation uses the same 2,196 development titles,
ten grouped outer and thirty inner boundaries. Reserved-final and test titles
are excluded from challenger development, and eligible ICLP training rows remain.

The original preflight is preserved. After explicit human approval, one
corrective retry fixed set-valued adapter identity/composition validation and
fail-closed error classification, adding exactly **48 Qwen smoke rows** (96
cumulative); B/C used their unspent original allowances. All checks passed in
the new `smoke-v2` seal without changing extraction methods or thresholds.

Measured score results:

| Stream | Matched mean ± SD | General mean ± SD | Outcome |
|---|---:|---:|---|
| A, accepted incumbent | 0.595254 ± 0.017672 | 0.659206 ± 0.026064 | Qualified, reference-only |
| B, SPECTER2 Classification | 0.600959 ± 0.017476 | 0.659438 ± 0.022566 | Rejected: worst general loss and LICS high-value safeguard |
| C, SPECTER2 Proximity | 0.595442 ± 0.019213 | 0.657827 ± 0.025562 | Rejected: score/consistency/error safeguards |
| D, no-instruction Qwen | 0.600077 ± 0.018808 | 0.661308 ± 0.027979 | Qualified |
| Nested representation selector | 0.600244 ± 0.017682 | 0.661589 ± 0.027745 | Qualified |

Qwen's paired matched/general deltas are **+0.004823 / +0.002102**. Its matched
folds are 5/5 positive; general folds are 3/5 positive. All venue/high-value
gates pass. The recommendation follows the presealed inner preference
**B → C → D → A**, after rejecting B/C; it is not chosen by maximum outer mean.
Singleton fixed-head and fixed-deployment replay share predictions and are not
independent evidence. These reused, overlapping development folds provide no
guarantee of better Private performance.

Classification/calibration, blocked cosine/neighbor geometry and fixed-window
disagreement reports are reporting-only. They preserve cases where improved
classification diagnostics worsen the competition score and distinguish paper
appearances from unique papers. Predictive calibration, instructed Qwen,
regularization sensitivity and expanded model search do not run.

### Reproduction, acceptance, and authorization outcome

- Scientific run: `artifacts/change10/main-v1/`; original publication outcome
  `submission-refusal.json` is preserved because that run had no representation
  authorization.
- Qualified procedure: **D**. A later explicit user instruction authorized one
  local D submission in the fresh `artifacts/change10/authorized-v1/` namespace.
- Published local CSV:
  `artifacts/change10/authorized-v1/submissions/d-37d1febf1986-v1/submission.csv`
  — SHA-256 `4ea8b9c78d2d839bf4952112b7fff2b5a711a4df9121c935f59646fa3fbf200e`,
  596 rows, **418 selected**, 178 zeros, unique positive priorities.
- Authorization `61f2700f…` binds the user instruction to the sealed scientific
  protocol, qualification, recommendation, frozen Qwen model/profile, fixed
  head/policy, accepted gain lineage and 2,494-training/596-test populations.
- Deployment made **one** fresh Qwen extraction over all 3,090 titles and **one**
  fixed full-data C=1/newton-cg logistic fit; accepted KRR gains were reused
  read-only. No gain or calibration fit ran, and no test labels were used.
- Independent on-disk validation reconstructed the mask, raw-gain order,
  priorities and lexical serialization without the producer. A separate clean
  replay freshly extracted Qwen and freshly fitted the head, reproducing the
  CSV **byte-for-byte** (`4ea8b9c7…`). Clean new storage was **2.79 GiB**.
- Main development evidence remains: three 2,196-title extractions, 120 new
  logistic fits and forty A imports; clean scientific reproduction matched
  probabilities, choices, masks/order, metrics and diagnostics exactly.
- **537 tests** pass with one main-environment skip; all **9** isolated tests
  pass. Preparation, 1,000 evaluator-reference cases and strict OpenSpec
  validation pass; actual commands/log hashes are retained.
- The original refusal, all **24,968 protected historical files**, incumbent CSV
  (`85c26d8b…`) and final-consumption journal (`fa5514aa…`) remain unchanged.
  No commit, Kaggle upload or automatic incumbent replacement occurred.

The challenger was ready for human review only at that point. The incumbent remained the submitted leaderboard entry for that run; changed-representation final and Private performance are unknown.

### Executed Change 10 commands

The paths below contain completed immutable outputs. The single corrective
retry is already spent; these are execution records, not permission for another
smoke pass or overwrite. Restore the registered accepted references and exact
source/assets/locks before any separately authorized reproduction.

```bash
uv sync --frozen --project runtimes/specter2
uv run --frozen python scripts/representations.py acquire-models --config experiments/representations.json --run artifacts/change10/assets-v1
uv run --frozen python scripts/representations.py prepare-retry --config experiments/representations.json --run artifacts/change10/smoke-v2
uv run --frozen python scripts/representations.py preflight --config experiments/representations.json --run artifacts/change10/smoke-v2 --models artifacts/change10/assets-v1/models.json
uv run --frozen python scripts/representations.py prepare-development --config experiments/representations.json --run artifacts/change10/main-v1 --preflight artifacts/change10/smoke-v2/protocol.json --models artifacts/change10/assets-v1/models.json
uv run --frozen python scripts/representations.py encode --config experiments/representations.json --run artifacts/change10/main-v1 --candidate B
uv run --frozen python scripts/representations.py encode --config experiments/representations.json --run artifacts/change10/main-v1 --candidate C
uv run --frozen python scripts/representations.py encode --config experiments/representations.json --run artifacts/change10/main-v1 --candidate D
uv run --frozen python scripts/representations.py fit-inclusion --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py choose --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py compare --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py report --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py diagnose --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py reproduce --config experiments/representations.json --run artifacts/change10/main-v1 --workdir /tmp/opencode/change10-clean-v1
uv run --frozen python scripts/representations.py qualify --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py generate --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py validate-submission --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python scripts/representations_acceptance.py checks --run artifacts/change10/main-v1
PYTHONPATH=src uv run --frozen python -m reading_priority.representation_inclusion.technical_report --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py verify --config experiments/representations.json --run artifacts/change10/main-v1
```

Authorized D publication (this explicit instruction; no upload):

```bash
uv run --frozen python scripts/representations.py authorize --config experiments/representations.json --scientific-run artifacts/change10/main-v1 --instruction "<explicit D/Qwen publication instruction>" --out experiments/representation-authorized.json
uv run --frozen python scripts/representations.py generate --config experiments/representations.json --run artifacts/change10/authorized-v1 --scientific-run artifacts/change10/main-v1 --authorization experiments/representation-authorized.json
uv run --frozen python scripts/representations.py validate-submission --config experiments/representations.json --run artifacts/change10/authorized-v1
uv run --frozen python reproduction/change10_authorized_clean.py --deployment-run artifacts/change10/authorized-v1 --workdir /tmp/opencode/change10-authorized-clean
uv run --frozen python scripts/representations.py report-deployment --config experiments/representations.json --run artifacts/change10/authorized-v1
```

The scientific report is `artifacts/change10/main-v1/report.md`; the authorized
publication report is `artifacts/change10/authorized-v1/report.md`. Exact
distributions, diagnostic definitions, per-fold effects, criterion evidence,
resource costs, provenance, correction history, commands and limitations are in
`experiments/change10.md`. Stop for human review; there is no automatic archive,
Kaggle access, further final evaluation or incumbent replacement.

## Implemented Change 11 validation reliability and conditional priority

The additive `validation_reliability/` and `conditional_priority/` packages,
`scripts/reliability.py`, and closed `experiments/reliability.json` implement a
label-blind train/test shift audit, five test-aware 298-paper outer partitions,
three 298-paper inner partitions per outer, and a bounded positive-only KRR
experiment. Training complements remain 1,898 outer / 1,600 inner papers;
normalized-title groups stay intact. Exact venue/year quotas require no merge.
ICLP remains in training. Accepted BGE vectors and historical A utilities are
reused read-only, with **zero new encoder runs**.

The domain AUCs are venue `0.634368`, metadata `0.647201`, metadata+BGE `0.654137`;
density ESS is `1,459.32/2,196`. Frozen test-aware partitions cover 1,007 unique
papers in 1,490 appearances, with pairwise overlaps 58–65. These are overlapping
sensitivity analyses. Matching observable X does not establish equal `P(Label|X)`
or guarantee Private performance.

Conditional KRR trains only on `Label>1`, estimates normalized gain `c`, and forms
`e=p*clip(c,0,1)` with the unchanged native logistic inclusion head. Inner-only B3
tuning seals **alpha=1/gamma=1** before outer scoring. B1 preserves A's mask and
orders by `e`; B2 selects with `e` but retains raw-g order; B3 does both. All keep
209/298 papers. The primary test-aware deltas are **−0.001496 / −0.003336 /
−0.004822**. All three improve only 1/5 primary partitions and fail the frozen
`+0.008` materiality gate. **Outcome: retain-incumbent for that run; zero qualifiers.**

Raw conditional gain has slightly higher positive-only Spearman on test-aware
partitions (`0.573109` vs g `0.554558`), but multiplying by p reduces it to
`0.539494`; the deployed two-part quantity worsens both ordering and selection.
High-value recall falls from `0.954418` to `0.939264`, with CAV falling from
`0.939752` to `0.898913`. Detailed calibration, venue/cluster/support errors,
paired variability, grouped-bootstrap diagnostics and nondeployable oracle bounds
are in the report. Added model complexity is not justified by this experiment.

### Accepted evidence and reproduction

- Run: `artifacts/change11/main-v3/`; partitions:
  `artifacts/change11/partitions-v3/`; state: `awaiting-human-review`.
- Protocol `9e782251ca46db542c8c889a339224791ab5b9bf54e538db6dd9a8704c3a71fa`;
  scientific configuration bytes remain unchanged through the authorized repairs.
- **133 unique predictive fits per complete run**, within the 135-fit cap.
  Inner boundaries fit only p/c; exact duplicate nested/deployment components share caches.
- Fresh relocated locked-environment replay matches **170 scientific artifacts
  byte-for-byte**, including freshly fitted components, and matches the report
  (`d8050929c09783167a0b98d045216c6b371e2ff09c6345b0fda4aa03512eccec`).
- Interruption/resume preserves committed bytes and runs only the missing 19
  partitions / 104 inner units. No Change 11 prediction, partition or decision
  cache is copied into the clean scientific run.
- **584 tests**, one skip, no failures; preparation and 1,000 evaluator-reference
  cases pass. Strict OpenSpec validation passes.
- All **25,395 historical files** and **406 earlier-attempt files** are preserved.
  Both reference-envelope defects and their user-authorized repairs are documented;
  failed artifacts are retained. No numerical tolerance replaces exact cache identity.
- `acceptance.json`, `recommendation.json`, `qualification.json`,
  `clean-reproduction.json`, `report.md`, `checks/` and `execution/` contain the
  checked identities, decision and actual command/log receipts.

The following records the accepted run. Use fresh run, partition and workdir
names for another reproduction. Restore the checksum-verified original datasets
and accepted Change 01–10 reference bundle first; the source/lock alone does not
recreate those frozen assets.

```bash
uv sync --frozen
RUN=artifacts/change11/main-v3
PARTITIONS=artifacts/change11/partitions-v3
uv run --frozen python scripts/reliability.py prepare --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py audit-shift --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py build-partitions --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py audit-partitions --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py freeze-partitions --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py fit-conditional --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py tune-conditional --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py reliability --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py compare --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py diagnose --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py reproduce --run "$RUN" --partitions "$PARTITIONS" --workdir /tmp/opencode/change11-clean-v3
uv run --frozen python scripts/reliability.py qualify --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py report --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py verify --run "$RUN" --partitions "$PARTITIONS"
```

The technical report regenerates from saved evidence with zero predictive fits
and zero encodes. See `experiments/change11.md` for the full outcome, calibration
and error interpretation, repair history, hashes and exact commands. No CSV,
Kaggle action, final-holdout reopening, automatic incumbent replacement or
automatic Change 12 occurred. Private performance remains **unknown**.

## Change 12 — goal-mode offline search (implemented)

A fixed, label-blind offline protocol was added to search for a stronger model
without touching the leaderboard: 20 holdouts of 298 papers with the observable
test venue mix (`cav 109, lics 94, kr 76, lpnmr 19`, no `iclp`), normalized-title
groups kept intact, seeds 42–61, manifest digest
`b72343caae17201b465c01c23cb08d40080a8dc7d364526ca533fc12a02b281a`.
A second confirmation protocol uses seeds 62–81
(digest `c4fe5c92c531a37a7b288a0bc6c7cdeb1091a3c5b3ee69223367f1259a24e503`).
The recipe was frozen before that historical run and those seeds were not used
for its selection decisions, but their labels have since been viewed: they are
not an untouched, disjoint or independent holdout.
Every candidate is scored with the exact canonical metric, the fixed policy and a
paired interval against the reproduced incumbent on identical splits.

| Run | Selection mean | Confirmation mean | Paired delta (confirmation) |
|---|---:|---:|---:|
| Incumbent reproduction (BGE title KRR) | 0.60348 | 0.61589 | — |
| Best frozen kernel ensemble (`multi-specter`) | 0.61546 | not run | — |
| **Final: 0.75 fine-tuned + 0.25 frozen blend** | **0.61952** | **0.63390** | **+0.01802 [0.01549, 0.02054], 20/20 wins** |

Reported leaderboard outcome: the deployed CSV scored **0.66989** (user-reported
Public, 2026-10-28) against 0.66303 for the sealed Change 07 incumbent. That is
external feedback received after the recipe was frozen and was not used for any
model, threshold or partition decision. The difference from the historical
offline confirmation mean is one observation on different populations, not a
calibrated offline/Public offset, evidence that the offline gate was too high,
or a prediction of Private performance. The 0.66 offline target is unchanged;
Public feedback is not used to recalibrate it.

The final head sums five kernels — BGE title (gamma 4), Qwen3-Embedding-0.6B
title (gamma 4), SPECTER2 classification-adapter title (gamma 4), character
TF-IDF (0.5), and venue/year metadata (0.3) — fits kernel ridge (alpha 1) for the
expected gain and a kernel logistic head (C=1) for `P(Label>1)`, and blends it
with a BGE title encoder fine-tuned on the labelled rows (lr 3e-5, 6 candidate
epochs, bottom 6 layers frozen). Selection keeps the top 66% by
`0.75*clip(gain)+0.25*P(>1)` and ranks by predicted gain.

The **0.66 offline gate was not met** (best confirmation mean 0.63390;
`scripts/goal.py gate` therefore exits 1). 24 of the 25 permitted scored variants
were used; the remaining slot is unspent because the last variants moved by less
than their own uncertainty. The deployed CSV
(`artifacts/goal/submission.csv`) has 596 rows and 393 positive priorities and
passes `validate-submission`. Nothing was uploaded to Kaggle; Public/Private
feedback was not consulted. External
components are the pinned local assets already audited in Change 05 (abstract
snapshot) and Change 10 (Qwen and SPECTER2 weights); abstracts did not help.

```bash
uv sync --frozen
uv sync --project runtimes/gpu          # isolated CUDA runtime, root lock untouched
uv sync --project runtimes/specter2     # isolated SPECTER2 runtime
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/foundation.py verify-evaluator --seed 20261023 --cases 1000
uv run --frozen python scripts/goal.py encode-specter --kind title
uv run --frozen python scripts/goal.py manifest
uv run --frozen python scripts/goal.py evaluate --candidate incumbent --out artifacts/goal/runs/incumbent.json
uv run --frozen python scripts/goal.py evaluate --candidate multi-specter --out artifacts/goal/runs/multi-specter.json
uv run --frozen python scripts/goal.py finetune --name ft-title --epochs 6
uv run --frozen python scripts/goal.py blend-predictions --predictions artifacts/goal/predictions/ft-title.json --finetune ft-title --candidate multi-specter --weight 0.75 --epoch 4 --policy blend=0.75,fraction=0.66 --protocol confirmation
uv run --frozen python scripts/goal.py write-submission --candidate multi-specter --finetune ft-title --epoch 4 --weight 0.75 --policy blend=0.75,fraction=0.66 --out artifacts/goal/submission.csv
uv run --frozen python scripts/goal.py validate-submission --csv artifacts/goal/submission.csv
uv run --frozen python -m unittest tests.test_goal_metric_references tests.test_goal_protocol tests.test_goal_finetune tests.test_goal_submission -v
```

See `experiments/goal.md` for the full variant log, oracle headroom, negative
results and the frozen deployment recipe. Private performance remains **unknown**.

### Continued offline search and runtime safety (2026-10-29)

The renewed search keeps the **0.66 offline gate** and the same selection
manifest; Public feedback does not change that target. Neither challenger below
qualifies, and the deployed CSV remains unchanged.

| Challenger | Selection mean | Q | R | Inclusion AUC |
|---|---:|---:|---:|---:|
| TabICLv2 on fold-fitted PCA-24 views of BGE/Qwen/SPECTER plus venue/year | 0.61537 | 0.49037 | 0.82684 | 0.80348 |
| Supervised residual multiview adapter, inner-selected epoch | 0.60244 | 0.47990 | 0.80979 | 0.75564 |

Both use the fixed 66% selection policy; the adapter selects epochs inside each
outer fit partition and then refits on the full outer fit. Results are
`artifacts/goal3/tabicl-five.json` and `artifacts/goal3/adapter-selection.json`.
These overlapping resamples are not independent measurements.

TabICLv2 is synthetic-data pretrained, with no competition labels in its
pretraining input. Source: [TabICL](https://github.com/soda-inria/tabicl),
[paper](https://arxiv.org/abs/2602.11139), BSD-3-Clause checkpoint
`jingang/TabICL` revision `4dcd344ece2c00be9e831fdd35bed57b5ad83e19`,
`tabicl-classifier-v2-20260212.ckpt`. The experiment records the checkpoint
SHA-256 and fits every PCA inside its training fold.

An infrastructure bug was also fixed: the SPECTER NPZ loader retained a full
embedding matrix per paper. The bounded reproduction exceeded 6 GiB before
inference; after reading the array once, the same end-to-end probe used peak
process RSS 1.41 GiB. The allocation-budget regression test is
`tests/test_goal_specter_memory.py`.

Run **one compute job at a time**, isolated from the terminal. For example:

```bash
# Experimental add-ons stay outside both existing locked environments.
uv pip install --python runtimes/gpu/.venv/bin/python \
  --target artifacts/goal3/vendor --no-deps \
  tabicl==2.2.0 einops==0.8.1 psutil==7.2.2

systemd-run --user --wait --pipe --collect \
  -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=200% -p TasksMax=32 \
  -p RuntimeMaxSec=180 -p TimeoutStopSec=5 \
  -p WorkingDirectory="$PWD" \
  /usr/bin/env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  "$PWD/runtimes/gpu/.venv/bin/python" -u scripts/goal_tabular.py \
  --out artifacts/goal3/tabicl-five.json
```

The checkpoint must already be cached for `HF_HUB_OFFLINE=1`; an initial
single-fold run may omit that variable to acquire the pinned model. For the
adapter, use the same systemd limits with `.venv/bin/python scripts/goal_adapter.py
--seeds full --threads 2 --epoch-policy blend=0.75,fraction=0.66,order=gain
--out artifacts/goal3/adapter-selection.json
--export-predictions artifacts/goal3/adapter-predictions.json`.
Systemd enforces the deadline even if the terminal client disconnects.

Four screening/diagnostic tools added on 2026-10-30 (all reuse the unchanged
selection manifest and the fixed policy; none changes the gate):

```bash
# 5 venue-stratified grouped folds over the 2,494 labelled rows: a screen whose
# canonical score is NOT comparable to the gate. Use its AUC only.
uv run --frozen python scripts/goal_screen.py --out artifacts/goal3/screen-clean.json

# scenario-specific score-vs-AUC curve, not a necessary inclusion-AUC requirement
# fraction curve and the perfect-mask-with-existing-ordering bound
uv run --frozen python scripts/goal_ceiling.py

# combine already-scored fold-local prediction bundles (no label is read)
uv run --frozen python scripts/goal_ensemble.py --protocol selection --mode raw \
  --members frozen-kernel,bge-finetune,tabicl-binary,tabicl-five \
  --out artifacts/goal3/ensemble4-raw-selection.json

# deployment: fit every labelled row, write test bundles, average, validate
systemd-run --user --scope --quiet -p MemoryMax=6G -p MemorySwapMax=0 \
  -p CPUQuota=200% -p TasksMax=32 -p RuntimeMaxSec=900 -p TimeoutStopSec=5 \
  env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  uv run --project runtimes/gpu python scripts/goal_tabular.py --binary \
  --deploy artifacts/goal3/deploy/tabicl-binary.json
uv run --project runtimes/gpu python scripts/goal_tabular.py \
  --deploy artifacts/goal3/deploy/tabicl-five.json
uv run --project runtimes/gpu python scripts/goal_ensemble_deploy.py
```

Measured outcome: the four-member equal-weight average is the best point
estimate on both protocols (0.62280 selection, 0.63529 confirmation) but its
paired advantage over the deployed 0.75/0.25 fine-tune blend is +0.0017 / +0.0007
with 13/20 and 11/20 wins, i.e. inside paired noise. `goal_ceiling.py` shows the
gate needs inclusion AUC ~= 0.905 while the strongest measured family reaches
0.8035 and the six-member ensemble 0.8129. `artifacts/goal3/submission-ensemble4.csv`
(SHA-256 `b4cbd773bed657140d59178c1b952344ce2d11728aebd542ac8cf7e7c517423a`, 596
rows, 393 positive, reproducible byte-for-byte) is a reviewed candidate, **not**
an upload. The deployed submission is unchanged.

Additional completed controls and their exact scores are in
`experiments/goal-lessons.md`: binary-first BGE, true RKHS logistic inclusion,
joint semantic kernels, bibliographic coupling, and a local Qwen4B embedding
swap. None passed the gate. The baseline at the identical 66% policy is recorded
separately in `artifacts/goal3/frozen-fixed66.json`; do not compare a changed
representation at 66% against the historical 70% policy as an ablation.

2026-11-06 additions (same systemd limits; results in `experiments/goal-lessons.md`,
none passed the gate):

```bash
# offline-vs-Public level/composition diagnostic (label-free on test)
uv run --frozen python artifacts/goal3/offline_public_gap.py
# typicality residual screen, then TabICL binary with typicality features (GPU)
uv run --frozen python artifacts/goal3/typicality_screen.py
runtimes/gpu/.venv/bin/python scripts/goal_tabular.py --binary --typicality \
  --out artifacts/goal3/tabicl-binary-typ.json
# per-fold policy chosen on cross-fitted OOF kernel predictions of split.fit
uv run --frozen python scripts/goal_crossfit_policy.py \
  --out artifacts/goal3/crossfit-policy.json
```

Round 3 (`experiments/goal-round3.md`): a second, test-like instrument and a
registered "better than deployed" rule. `shift20` (seeds 100–119) keeps the venue
quotas and matches each venue's year mix to the visible test metadata. The user
confirmed on 2026-11-06 that unsupervised use of test metadata is valid for this
competition; round-3 transductive steps use titles/venue/year only, never labels.

```bash
uv run --frozen python scripts/goal.py manifest --protocol shift   # artifacts/goal/shift-splits.json
sh scripts/goal_round3_baselines.sh      # kernel, incumbent, ft-title, TabICL on shift20
sh scripts/goal_round3_chain.sh          # 2a shift weights, 4a self-training, 2b no-year TabICL, 3a seeds
sh scripts/goal_round3_chain_4b.sh       # 4b SimCSE adaptation on all titles + ft-title recipe
sh scripts/goal_round3_chain_3b.sh       # 3b bge-large fine-tune, six trainable layers
uv run --frozen python scripts/goal_decision.py --challenger 3a-ft-bag3 \
  --out artifacts/goal4/decision-3a-ft-bag3.json   # paired vs deployed on both instruments
```

No round-3 challenger met the rule (best: 3-seed fine-tune bag, +0.0010 / +0.0013);
its CSV (`artifacts/goal4/submission-3a-ft-bag3.csv`, `a4bf8dc3…`) scored a
user-reported Public 0.66408 versus 0.66989 for the deployed CSV, which remains
the selected submission.

Round 4 (`experiments/goal-round4.md`): Qwen3-Embedding-4B QLoRA member, one
guarded service and one worker process per fold (a single process ran out of GPU
memory on its second fold under the 0.6 cap). `goal_binary.py` now accepts
`--protocol shift` and defaults to `--memory-fraction 0.6`.

```bash
sh scripts/goal_round4_chain.sh   # per-fold runs + scripts/goal_round4_merge.py; selection20, then shift20
uv run --frozen python scripts/goal_decision.py --challenger 5b-qwen4-bge --protocols selection \
  --out artifacts/goal4/decision-5b-qwen4-bge-selection.json
```

Rejected on selection20 (5a −0.0020, 5b +0.0001 vs deployed); its shift20 pass was
stopped because the rule outcome was already fixed. The deployed CSV is unchanged.

External LLM/API rating inference, externally generated pseudo-labels and remote
prediction-service outputs remain **not allowed**. The user now explicitly permits
**local-only pseudo-label generation**, with fold-local teachers, inner-only
confidence/weight selection and declared unlabeled populations. This does not
relax held-out-label, grouping, provenance or conditional query-pool restrictions.
**Published OpenAlex Topics/Keywords** remain permitted metadata. Coding-assistant
outputs remain separate from experiment data.

The implemented reference extractor, `scripts/goal_references.py`, uses only
confirmed identities from the already-frozen Change 05 OpenAlex snapshot
([OpenAlex](https://openalex.org/), CC0). It performs no network request and emits
`artifacts/goal3/references.json`; `multi-specter-references` fits reference-ID
TF-IDF vocabulary/IDF inside each training fold.

`runtimes/gpu/encode_qwen4.py` performs **local, non-generative** embedding
extraction with [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B)
(Apache-2.0), revision `5cf2132abc99cad020ac570b19d031efec650f2b`,
NF4/double quantization and BF16 compute. Its 3,090 × 2,560 title-vector cache is
`artifacts/goal/embeddings/qwen4-instruct.npz`; metadata binds the fixed
instruction, source/title digest, pooling, seed, package versions and source.
The measured peak allocated GPU memory was 2.60 GiB. Install its optional
packages into the existing add-on directory, not either locked environment:

```bash
uv pip install --python runtimes/gpu/.venv/bin/python \
  --target artifacts/goal3/vendor --no-deps \
  bitsandbytes==0.50.2 accelerate==1.15.0
```

Run the encoder under the same systemd guard above with `RuntimeMaxSec=900`,
using `runtimes/gpu/.venv/bin/python -u runtimes/gpu/encode_qwen4.py`.
Then use the CPU runtime under that guard:

```bash
python scripts/goal.py evaluate --candidate multi-qwen4 \
  --policy blend=0.75,fraction=0.66 --out artifacts/goal3/qwen4-selection.json
python scripts/goal.py evaluate --candidate multi-specter-rkhs \
  --policy blend=0.75,fraction=0.66 --out artifacts/goal3/rkhs-selection.json
python scripts/goal_references.py
python scripts/goal.py evaluate --candidate multi-specter-references \
  --policy blend=0.75,fraction=0.66 --out artifacts/goal3/references-selection.json
```

`scripts/goal_binary.py` also implements locally supervised binary/conditional-
ordinal encoder training and optional rank-8 QLoRA on the same embedding model.
It never calls text generation or external prediction services. Each worker
fold receives exactly that fold's fitting labels. Grouped inner rows select the
epoch; held-out outer labels are only used for scoring. All epochs and fold
requests are cached with source, model, manifest and GPU/add-on runtime identity.
Raw QLoRA has been exercised for three epochs on one split; that pilot did not
qualify and is not a 20-split result.

The additional local training dependency is `peft==0.21.2`, installed into
`artifacts/goal3/vendor` with the same `uv pip install --target ... --no-deps`
pattern. A smoke command to run **inside the systemd guard**, using the CPU
dispatcher (which starts the isolated GPU worker), is:

```bash
python scripts/goal_binary.py --name qwen4-lora \
  --model Qwen/Qwen3-Embedding-4B --revision 5cf2132abc99cad020ac570b19d031efec650f2b \
  --seeds 42 --epochs 1 --freeze 0 --pooling last \
  --lora-rank 8 --lora-alpha 16 --lora-dropout 0.05 \
  --lr 0.0001 --head-lr 0.001 --batch-size 4 --max-length 96 \
  --memory-fraction 0.6 \
  --instruction "Represent the research topics and technical methods of a scientific paper for classifying a researcher's reading interests." \
  --out artifacts/goal3/qlora-smoke.json
```

Use `RuntimeMaxSec=900` for that smoke. Keep the host's 6 GiB/no-swap cgroup
limit; GPU allocation is separately capped at fraction 0.6. Decoder pooling
selects the actual last unmasked position, including left-padded batches;
`tests/test_goal_pooling.py` guards that boundary.

Supervised-vector transfer is also implemented. `goal_binary.py
--export-embeddings` writes atomic per-fold/per-epoch NPZs containing the 2,494
paper IDs, normalized float32 vectors and source/model/fitting-fold metadata
(no labels). `goal_refit.py` inherits the export flag and emits corresponding
features from a fresh full-outer-fit model. Missing, stale or mismatched exports
invalidate that fold's cache.

`scripts/goal_encoder_kernel.py` replaces the frozen BGE block with those
fine-tuned vectors while retaining Qwen/SPECTER/lexical/metadata kernels and the
existing KRR/logistic heads. Inner-only kernel predictions select the epoch;
only then are the full-fit encoder's outer predictions computed. It verifies
the current fitting-data digest and source identity and aligns vectors by ID,
not file order. The following complete one-epoch, one-split path has been run
under the guard above; each command fits within `RuntimeMaxSec=180`:

```bash
python scripts/goal_binary.py --name bge-embed-smoke --seeds 42 --epochs 1 \
  --export-embeddings --memory-fraction 0.6 --out artifacts/goal3/bge-embed-smoke.json
python scripts/goal_refit.py --predictions artifacts/goal3/bge-embed-smoke.json \
  --seeds 42 --out artifacts/goal3/bge-embed-refit-smoke.json
python scripts/goal_encoder_kernel.py \
  --inner-predictions artifacts/goal3/bge-embed-smoke.json \
  --refit-predictions artifacts/goal3/bge-embed-refit-smoke.json \
  --seeds 42 --out artifacts/goal3/encoder-kernel-smoke.json
```

That kernel smoke scored 0.63377 on seed 42, versus the paired frozen 0.63430;
it proves the training/export/refit/kernel path, not an improvement or the
20-split gate. `tests/test_goal_encoder_kernel.py` guards supervised-fold
identity and paper-ID alignment. The export-enabled neural predictions exactly
match the prior non-export one-epoch BGE smoke (0.6073222876675674).

### Architecture-level search: rated references (implemented; pilot only)

The old encoder-feature/kernel branch finished its already-running evaluation
at 0.61330 over the fixed 20 splits and is closed as a component-ablation chain.
The new selected architecture is **query/reference token cross-attention with
training-fold ratings in memory values**, not a replacement kernel or head.
The inductive paper/author/topic/citation graph is also implemented and piloted
on two splits, not promoted to fixed20; it is not another encoder/head/kernel swap.

`scripts/goal_retrieval.py` retrieves 32 fitting-only candidates using frozen
title vectors, excludes the query's entire normalized-title group (including
training episodes), deduplicates reference groups and samples eight supports.
`runtimes/gpu/retrieval_worker.py` learns a two-block, four-head, width-128
classifier over frozen BGE tokens and reference-rating embeddings. An inner
298-paper evaluation selects the epoch; a fresh outer-fit model uses that
epoch before any outer truth is scored. `--mode query-only` retains the matched
query path with no reference-memory contribution. The 66% policy is a control,
not a search-wide restriction.

Actual title-only results on seeds 42/43:

| Method | Mean score | Mean Q | Mean R | Status |
|---|---:|---:|---:|---|
| Paired frozen control | 0.62909 | 0.51446 | 0.80945 | Reference |
| Rated-reference cross-attention | 0.61448 | 0.49919 | 0.79905 | Two-split pilot |
| Matched query-only control | 0.59550 | 0.48641 | 0.76767 | Two-split pilot |

Memory improves its matched control on both splits but not the strong frozen
reference. **No retrieval architecture has a full-20 result or has passed
the unchanged >=0.66 gate.** These resamples overlap; no independence or
family-ceiling claim follows. Receipts and inner epoch choices are under
`artifacts/goal3/rated-memory*`; all scored variants are logged in
`artifacts/goal3/attempt-ledger.json`.

Run these commands sequentially **inside the systemd guard above**, with the
same BLAS/thread limits, finite `RuntimeMaxSec=600`, and no other heavy job.
Use the GPU interpreter for encoding and the root CPU interpreter for the
dispatcher/report; the dispatcher starts its GPU worker:

```bash
runtimes/gpu/.venv/bin/python runtimes/gpu/encode_memory_tokens.py \
  --out artifacts/goal3/memory-tokens.npz --memory-fraction 0.6
.venv/bin/python scripts/goal_retrieval.py --seeds 42,43 --epochs 20 \
  --out artifacts/goal3/rated-memory-pilot.json
.venv/bin/python scripts/goal_retrieval.py --seeds 42,43 --epochs 20 \
  --mode query-only --out artifacts/goal3/rated-memory-query-control.json
.venv/bin/python scripts/goal_retrieval_report.py \
  --receipt artifacts/goal3/rated-memory-pilot.json \
  --receipt artifacts/goal3/rated-memory-query-control.json \
  --out artifacts/goal3/rated-memory-diagnostics.json
```

The report command has run and records representative false inclusions and
exclusions plus covered/missing strata. It fits/tunes nothing; those strata
are descriptive and cannot establish the causal benefit of abstracts.
The pinned BGE revision/MIT license and ordered title fingerprints are in the
token cache. Default encoding is title-only/max64; token cache metadata now
declares its sequence length, which the worker checks against actual arrays.

### Abstract coverage: acquisition evidence, not a model verdict

The actual frozen-snapshot audit found **1,451/3,090 usable abstracts (46.96%)**:
1,167/2,494 train and 284/596 test. Of the 1,639 missing rows, **1,461 had not
been attempted**, 176 had a null abstract in the accepted source, and two
failed quality screens. Missingness is non-random by venue/year, including
LPNMR 0%, CAV 37.13% and LICS 72.44%. Neither this coverage nor the historical
enriched pilot establishes that abstracts are unhelpful.

The implemented audit/recovery drivers preserve the original snapshot and
use public source text only. Run inside the same finite cgroup guard with
`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2` even for metadata
jobs; the CPU quota alone does not cap BLAS thread creation:

```bash
.venv/bin/python scripts/goal_metadata_recovery.py
.venv/bin/python scripts/goal_metadata_acquire.py \
  --input artifacts/goal3/metadata-audit.json \
  --out artifacts/goal3/metadata-acquisition --limit 10 --max-papers 2000
# Independent provider only; this does not retry a rate-limited S2 request.
.venv/bin/python scripts/goal_metadata_acquire.py \
  --input artifacts/goal3/metadata-audit.json \
  --out artifacts/goal3/metadata-acquisition --provider openalex \
  --limit 100 --max-papers 2000 --max-seconds 120
```

Observed: one cached abstract recovered, then 124 new source-accepted S2
abstracts (96 train/28 test); the next S2 batch returned 429 and stopped.
The corpus compiler has now verified **1,576/3,090 (51.00%)**, with zero
cross-source merge rejections. Ten and then 100 bounded OpenAlex DOI calls
added no accepted abstracts. Responses and accepted records are immutable;
the first-pass summary is preserved as `summary-s2-first-pass.json`.
Identity/version conflicts and provider-null abstracts remain recorded,
not silently counted as “no abstract exists”.

All acquisition is label-blind; no LLM summary, TLDR, rating inference or
pseudo-label enters it. OpenAlex's CC0 metadata notice is not a claim that
every underlying abstract is CC0; per-source rights uncertainty is retained.
Verified abstract content has now been exercised within rated memory with title
fallback and matched controls. The completed 256-token pilots are below; none
passed its registered screening rule. Corpus v1 stays frozen for those results.
See `experiments/goal-lessons.md` for provenance, coverage and the fixed-20
qualification boundary.


### Controlled abstract pilot (completed; not promoted)

All three registered 256-token configurations completed on seeds 42/43 with
inner-only epoch choice, fresh outer-fit refits and the same 197/298 selection:

| Configuration | Mean score | Mean Q | Mean R | Inclusion AUC |
|---|---:|---:|---:|---:|
| Rated-memory title256 | 0.61143 | 0.49724 | 0.79370 | 0.77812 |
| Rated-memory title+abstract256 | 0.60714 | 0.49674 | 0.78062 | 0.77009 |
| Query-only title+abstract256 | 0.59746 | 0.48805 | 0.77014 | 0.72509 |

The primary loses to the same-length title control on both splits and is below
the paired frozen reference (0.62909). No full-20 run was started for it.
This is a limited-coverage, particular-model result, not evidence of an
abstract/author/retrieval-family ceiling. The three controlled runs used the
unchanged 51.00% corpus; later recovered text is not retroactively credited.
GNU `time` measured about 2.60–2.61 GiB peak RSS for the memory runs, zero swaps,
inside the unchanged 6 GiB/no-swap/GPU-fraction-0.6 guards.

These commands have actually run, sequentially inside the guard above:

```bash
.venv/bin/python scripts/goal_metadata_corpus.py \
  --out artifacts/goal3/metadata-corpus.json
runtimes/gpu/.venv/bin/python runtimes/gpu/encode_memory_tokens.py \
  --corpus artifacts/goal3/metadata-corpus.json --max-length 256 \
  --out artifacts/goal3/memory-tokens-abstracts.npz --memory-fraction 0.6
runtimes/gpu/.venv/bin/python runtimes/gpu/encode_memory_tokens.py \
  --max-length 256 --out artifacts/goal3/memory-tokens-title256.npz \
  --memory-fraction 0.6
.venv/bin/python scripts/goal_retrieval.py \
  --token-cache artifacts/goal3/memory-tokens-title256.npz --seeds 42,43 --epochs 20 \
  --out artifacts/goal3/rated-memory-title256-pilot.json
.venv/bin/python scripts/goal_retrieval.py \
  --token-cache artifacts/goal3/memory-tokens-abstracts.npz --seeds 42,43 --epochs 20 \
  --out artifacts/goal3/rated-memory-abstract256-pilot.json
.venv/bin/python scripts/goal_retrieval.py \
  --token-cache artifacts/goal3/memory-tokens-abstracts.npz --seeds 42,43 --epochs 20 \
  --mode query-only --out artifacts/goal3/rated-memory-abstract-query-control.json
```

Use finite `RuntimeMaxSec=900` for these larger-context model runs, one heavy
job at a time, with the same CPU/RAM/no-swap/GPU limits. The report command
supports `--corpus artifacts/goal3/metadata-corpus.json` and now emits
covered/missing **venue/year** recall, selection and error strata. The combined
report is `artifacts/goal3/rated-memory-abstract-diagnostics.json`; it fits or
tunes nothing and is not a new scored candidate.

Further label-blind acquisition followed verified S2-paper-ID → DOI → OpenAlex
bridges for matched records with null S2 abstracts. Original dataset identity
and match/content gates are preserved, not rewritten to fit a provider.
Fifty-two actual requests added 11 abstracts. A separate validated
`artifacts/goal3/metadata-corpus-v2.json` contains **1,587/3,090 (51.36%)**
usable abstracts with zero merge rejections; the pilot v1 input is unchanged.
The rate-limited S2 request was not retried and no paid endpoint/LLM summary
or pseudo-rating was used.

The **inductive typed rating graph** is implemented and piloted:
four relations (semantic/full-name author/published aboutness/bibliographic
coupling), fitting-only transformations and label messages, whole-query-title-
group masking before all training message layers, and strictly fitting-to-query
inference with no query feedback. Its matched label-channel-off control retains
the same modules and graph. Both remain below the paired frozen reference.
The >=0.66 fixed-20 goal, frozen confirmation and broader checks are unchanged.

### Typed-graph pilot (completed; not promoted)

| Pilot seeds 42/43 | Mean score | Mean Q | Mean R | Selected |
|---|---:|---:|---:|---:|
| Fitting-only rated graph | 0.61463 | 0.50148 | 0.79374 | 66.11% |
| Label-channel-off graph control | 0.60919 | 0.49843 | 0.78326 | 66.11% |
| Paired frozen reference | 0.62909 | 0.51446 | 0.80945 | 66.11% |

`scripts/goal_graph.py` performs inner-only epoch selection, freezes choices,
then refits fresh full-fit models before outer scoring. `graph_data.py` creates
fold-fitted, label-free graph arrays; `runtimes/gpu/graph_worker.py` receives
only that stage's fitting labels. The current width/layers/epochs/policy are
declared pilot settings, not repository-wide architecture restrictions.

The dense aggregation backend passed an actual deterministic CUDA comparison
with the preserved gather implementation: forward/gradient errors below 1e-6,
identical one-epoch canonical score and query-batch independence. Actual
two-split runs used at most 1.50 GiB host RSS and no swap; the GPU fraction cap
remained 0.6. Forty-eight graph boundary regressions passed. This is runtime
and leakage-boundary evidence, not evidence that the score gate was reached.

The current worker additionally excludes each training query's entire title
group from **all reference-source columns** before message passing and
renormalizes remaining relation edges. A real CUDA counterfactual verified
that query-feature changes no longer affect fitting-reference hidden states
(zero change after correction). This fixes a train/inference topology
mismatch; it is not evidence that held-out labels leaked before the correction.

| Topology-aligned seeds 42/43 | Mean score | Mean Q | Mean R |
|---|---:|---:|---:|
| Fitting-rating graph | 0.61458 | 0.50142 | 0.79374 |
| Label-channel-off control | 0.61413 | 0.50185 | 0.79115 |

Neither qualifies for fixed20 promotion. These current commands reproduce the
topology-aligned procedure; original scored code is retained in
`artifacts/goal3/source-snapshots/` with checksum/original-path manifests.

Run these **sequentially** under the existing cgroup wrapper, with
`RuntimeMaxSec=900`, `MemoryMax=6G`, `MemorySwapMax=0`, `CPUQuota=200%`,
`TasksMax=32`, BLAS/OpenMP threads 2 and the offline GPU runtime:

```bash
.venv/bin/python scripts/goal_graph.py --seeds 42,43 --epochs 20 \
  --mode rated-graph --out artifacts/goal3/rated-graph-episodic-rated-pilot.json
.venv/bin/python scripts/goal_graph.py --seeds 42,43 --epochs 20 \
  --mode unrated-graph --out artifacts/goal3/rated-graph-episodic-unrated-pilot.json
.venv/bin/python scripts/goal_retrieval_report.py \
  --receipt artifacts/goal3/rated-graph-episodic-rated-pilot.json \
  --receipt artifacts/goal3/rated-graph-episodic-unrated-pilot.json \
  --corpus artifacts/goal3/metadata-corpus-v2.json \
  --out artifacts/goal3/rated-graph-episodic-diagnostics.json
```

Current metadata supports published aboutness for 1,274/2,494 training papers
and reference lists for 1,101. Neither these coverage-limited graph results nor
the ~51% abstract pilot establish that richer metadata or abstracts cannot help.
Further label-blind OpenAlex and original-publisher recovery has run and produced
separate verified corpora; frozen model inputs were not overwritten.

### Joint relative-rating cross-encoder (implemented; four matched pilots complete)

Next architectural hypothesis: a locally fine-tuned pretrained Transformer
jointly processes query/reference text, then predicts relative grade logits
anchored to a known **fitting-fold** reference rating. Predictions are decoded
to five valid absolute grades and averaged equally per reference paper.
This differs from the frozen token-memory attention and typed-message graph
already piloted. A fixed-origin control removes the reference-rating channel.
Title-only architecture evidence will remain separate from richer-abstract
evidence; incomplete coverage cannot establish that abstracts are useless.
Actual CUDA smoke and 40 focused CPU regressions passed. The one-epoch,
seed-42 infrastructure smoke scored 0.60896949; it is not gate evidence.
Peak process RSS was 1,721,176 KiB; CUDA allocated/reserved peaks were
990,060,032/1,444,937,728 bytes, with no swap. Proper six-epoch title-only
rated/fixed-origin pilots scored 0.61909840/0.61736347 on seeds 42–43;
both underperform the paired frozen reference 0.62909207. Their inner-selected
epochs were 4/4 and 5/4. Matched richer-text rated/fixed-origin pilots scored
0.61267289/0.61110714 using the same 384-token pair limit and frozen corpus-v4;
inner-selected epochs were 6/3 and 4/4. None justifies promotion to fixed20.
`pair-complete-diagnostics.json` reports same-paper covered/missing and
venue/year errors; incomplete, non-random coverage is not a source-wide verdict.
The integrated affected suite passed 251 tests; actual CUDA pilots verified
the training/refit path. No cross-encoder has fixed20 qualification.

The public metadata acquirer now supports `--openalex-route title` and
`--openalex-route work-id --references artifacts/goal3/references.json`.
Forty-four acquisition/corpus regressions passed; two real exact-ID batches
returned all 178 requested works but added no usable text. Twenty initial
title requests also produced no accepted text; identity conflicts were not
relaxed. Source HTTP 200 alone is neither identity nor abstract coverage.
Current-missing-only request views preserve original metadata and exclude
already-covered corpus-v2 papers. Bounded CAV title recovery accepted 21 new
originals, then OpenAlex returned HTTP 429 and stopped without retry/bypass.
The independent KR publisher adapter passed 21 contracts and recovered 26
originals from official proceedings HTML, retaining copyright/rights uncertainty.
After checksum/identity/content/reuse validation, the separate
`artifacts/goal3/metadata-corpus-v4-publisher.json` contains **1,634/3,090
(52.88%)** usable originals, zero merge rejections, 1,309 train/325 test.
SHA-256: `2f50d53bde77da12d555ce6bbcb3fe01a42ca9cbeca8149b58de4900a309cbf3`.
This is metadata recovery, not model-score evidence; coverage remains especially
low for LPNMR (4/153). Previous pilots retain their original frozen inputs.


### Offline two-source identity recovery (implemented and verified)

`scripts/goal_metadata_corroboration.py` recovers abstracts from existing raw
caches only: no API calls, provider retries, ratings or manual ID whitelist.
The new explicit confidence tier requires the original exact S2 paper hash,
bound source lookups, exact title/year, matching valid DOI and canonical-source
author corroboration. Original author errors are disclosed, never overwritten.
The corpus compiler independently replays the raw proof; version conflicts,
ambiguous works, text tampering and cross-title reuse remain rejected.

Forty-eight focused recovery/corpus regressions passed. The actual offline
builder accepted **19** previously missing originals (17 train/2 test), not
all 23 feasibility-probe records. A fresh corpus compilation had zero merge
rejections; the actual model corpus consumer validated all 3,090 rows and
all abstract provenance. Frozen v5 has **1,653/3,090 (53.50%)** usable
abstracts: 1,326/2,494 train and 327/596 test. Coverage remains non-random:
CAV 428/878, ICLP 139/456, KR 479/812, LICS 603/791, LPNMR 4/153.
All original metadata and all 1,634 existing v4 abstracts are unchanged.

Under the documented resource guard:

```bash
.venv/bin/python scripts/goal_metadata_corroboration.py \
  --base-corpus artifacts/goal3/metadata-corpus-v4-publisher.json \
  --acquisition artifacts/goal3/metadata-acquisition \
  --acquisition artifacts/goal3/metadata-acquisition-title \
  --acquisition artifacts/goal3/metadata-acquisition-workid \
  --out artifacts/goal3/metadata-id-corroboration
.venv/bin/python scripts/goal_metadata_corpus.py \
  --acquisition artifacts/goal3/metadata-acquisition \
  --acquisition artifacts/goal3/metadata-acquisition-title \
  --acquisition artifacts/goal3/metadata-acquisition-workid \
  --acquisition artifacts/goal3/metadata-acquisition-kr \
  --acquisition artifacts/goal3/metadata-id-corroboration \
  --out artifacts/goal3/metadata-corpus-v5-id-corroborated.json
```

The builder refuses populated output; use a clean reproduction directory,
not the existing accepted-record directory. V5 SHA-256:
`a492516ef6a745bd29c966f73de525383fd26c0803adba161fedcaaedbc4de83`.
Source commit `1640b5fa…` plus the 15-file working-tree source snapshot
`artifacts/goal3/source-snapshots/53da5a187933ac8c3935a3e2a3c7d43746b7754858e096261b7642c88be7e53e/`
preserve the implementation beyond that older commit. Existing pair pilots
retain corpus-v4; no score is attributed to v5 before a model run uses it.

### Autoregressive slate decoder (initial pilots completed; rejected)

`scripts/goal_slate.py` learns an ordered paper selection plus STOP, rather
than attaching a fixed top-fraction policy to pointwise scores. The local
pointer/GRU decoder uses the existing frozen title views and fold-fit-only
venue/year scaling. Teacher actions are derived only from fitting-episode
ratings and the canonical metric; they are not external/pseudo researcher
ratings. The self-critical mode additionally trains on sampled-versus-greedy
canonical reward, with an identical imitation-only decoder as its control.
Both validation epoch selection and fresh full-fit refits preserve the existing
normalized-title and held-out-label boundaries.

Sixty-nine focused tests passed in the actual PyTorch runtime. The real
two-epoch seed-42 CUDA smoke exercised teacher and policy-gradient backward
passes, inner selection and fresh full refit: score 0.46863823, 104/298 selected,
15.39 s elapsed, peak RSS 1,679,644 KiB, zero swaps, full-fit CUDA reserved
268,435,456 bytes. This is infrastructure evidence, not a competitive pilot.
The proper 20-epoch/eight-episode pilots ran **sequentially** under the same
cgroup/GPU guard. Self-critical/imitation means were 0.28149306/0.30482055,
with only 34/43 and 36/52 papers selected in the two splits. Recall collapsed;
neither is promoted to fixed20. These commands reproduce the historical run
only after restoring its scored source snapshot below:

```bash
.venv/bin/python scripts/goal_slate.py --seeds 42,43 --epochs 20 \
  --episodes 8 --warmup-epochs 5 --mode self-critical \
  --out artifacts/goal3/slate-self-critical-pilot.json
.venv/bin/python scripts/goal_slate.py --seeds 42,43 --epochs 20 \
  --episodes 8 --warmup-epochs 5 --mode imitation \
  --out artifacts/goal3/slate-imitation-pilot.json
```

Source SHA `e67eb1a964585055b52a1e87208087fb2c8aef8b986bcb28d0ebf96b6080f706`;
all 16 recorded source files were checksum-verified and snapshotted under
`artifacts/goal3/source-snapshots/` before the pilot. Receipts contain actual
slates/priorities, not fabricated probability forecasts. Local pseudo-labeling
is separately permitted by the latest user update but is not used in these runs.

#### Factorized continue/STOP correction (implemented; matched pilots rejected)

The flat-action model above is historical, not the current decoder.
The current law separates a Bernoulli continue/STOP decision from conditional
paper selection: STOP compares its energy with the best remaining paper,
independent of the number of tied alternatives. Teacher grade-mass losses and
stochastic trajectories use this same law; hierarchical greedy retains the
original energy decision. No forced count, threshold or fraction is added.

Seventy-one focused tests and the actual teacher/self-critical CUDA smoke
passed. The two-epoch seed-42 smoke scored 0.56892232 with 255/298 selected;
it is not gate evidence. Source snapshot:
`0a07e54cd4fcf891e503551f15b16cd53cc19913b47186ee1d894bfa310ad5f3`.
The unchanged 20-epoch/eight-episode/five-warmup matched pilots completed
sequentially on seeds 42/43 under the mandatory resource guards. Both scored
0.40616552 mean, with 72/91 selected; inner selection chose epoch 1 in both
modes, before policy-gradient training, so their chosen refits are identical.
Their receipts are `slate-factorized-self-critical-pilot.json` and
`slate-factorized-imitation-pilot.json` under `artifacts/goal3/`.
The matched frozen control is 0.62909207. No promotion, corrected fixed20
qualification or submission replacement is claimed. The source family is not
declared exhausted; further small changes need a new strong hypothesis.

### Local instruction-conditioned teacher (registered; not yet piloted)

The next architecture reads each query title jointly with twelve nearest
fitting-only rated reference titles in a frozen instruction model. It tests
textual preference semantics, rather than another small embedding head.
Registered model: `Qwen/Qwen3-4B-Instruct-2507`,
revision `cdbee75f17c01a7cc42f958dc650907174af0554`, Apache-2.0,
NF4 double-quantized local inference. Model-card benchmark/LLM-judge results
are not model-selection evidence. The matched neutral-rating control keeps
the same context titles but replaces every reference rating with 3.

Implementation is underway; **no teacher score, distillation result or gate
claim exists yet**. The isolated `runtimes/local_teacher` dependency environment
is installed, leaving `runtimes/gpu` unchanged. Public-weight acquisition is
separate from offline prediction, uses pinned remote LFS/Git checksums and
does not upload paper data or query an inference endpoint.

The planned seed-42/43 pilot chooses selection fraction and ordering weight
only on inner validation, then conditions on full-outer-fit references before
outer scoring. Normalized-title grouping and original partitions remain
unchanged. Query predictions will not be fitted back into a student in this
pilot; any later pseudo-label training population requires a separate declared
recipe. Resource guards remain one heavyweight service, 6G RAM/no swap,
200% CPU, 32 tasks, finite deadline and GPU fraction <=0.6.
Exact preregistration and provenance links are in `experiments/goal-lessons.md`.

