# Reading-Priority Ranking for a Researcher's Paper Collection

HCMUT **Data Mining (CO3029)** course assignment. Given **2,494 papers rated 1–5 by one researcher**, predict reading priorities for **596 unrated papers**. A higher score means the researcher should read that paper sooner; this is about **personal reading interest**, not an objective measure of scientific quality.

> **Project status: Change 11 implemented and accepted — retain the BGE/KRR incumbent.** Label-blind test-aware validation and the bounded conditional-KRR experiment are complete. Ordering-only, selection-only and combined challengers all lose on the primary comparison; none qualifies. The accepted run is `artifacts/change11/main-v3/`, with byte-identical clean replay of 170 scientific artifacts and the report, **584 tests (one skip)**, and preservation of all 25,395 historical files plus earlier Change 11 attempts. Change 11 produced **no CSV or Kaggle action**. The selected Change 07 incumbent remains unchanged at SHA-256 `85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec` (user-reported Public `0.66303`). Private performance is unknown. See [Change 11 evidence and commands](#implemented-change-11-validation-reliability-and-conditional-priority).

## Competition objective

Submit exactly one nonnegative, finite `priority` per test `id`. `priority=0` excludes a paper; positive priorities determine reading order. The test set is split into fixed hidden **Public (298)** and **Private (298)** subsets, scored independently. **Private leaderboard rank** determines the course ranking grade.

The detailed **Evaluation** page defines the exact score. The Overview and Rules also contain stale references to a 60/40 combination and title-similarity coverage; those contradict the Evaluation page. We follow the precise formulas below and will document any official clarification.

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

- Canonical scorer reproducing the detailed Evaluation page, tested against a simple independent reference.
- Deterministic preprocessing and submission validation.
- Shared splits: group repeated normalized titles; fit preprocessing inside each training fold; model the visible test venue distribution with 298-paper evaluation samples, plus broad generalization checks.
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
├── experiments/               # closed configs, inclusion/representation authorization and measured change01–11.md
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

Implemented commands appear below. Change 07 final selection, one-time confirmation and local submission generation are implemented and accepted; no Kaggle upload occurred. Dependency/model pins, seeds, hardware/runtime, provenance and input/artifact hashes are recorded for the verified experiments. The uncommitted Change 03 source snapshot is identified by its production source fingerprint; no final CSV or new commit is implied.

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

Course grade: **60% leaderboard ranking grade (from Private rank bands) + 40% report grade**; it is not the raw Kaggle metric multiplied by ten. The report rubric prioritizes justified insights, reproducibility, and fair comparisons. Read the full Rules page for deadlines and integrity requirements.

Public external data, pretrained models, and third-party code may be used with clear sourcing. **Forbidden:** acquiring hidden labels, reconstructing Public/Private membership, hand-labeling the test answer key, exploiting leaderboard feedback to infer hidden labels, or exchanging another team's solution/submission. Disclose unsupervised use of visible test metadata; avoid leakage and leaderboard overfitting.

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

Change 11 rows use a new observable-population sensitivity construction, not an independent holdout or a directly comparable replacement for historical matched/general results. The test-aware partitions overlap; all qualification uses paired variants on identical boundaries. The frozen decision is **retain-incumbent**.

The user-reported Change 07 Public score is external feedback only; it was not used to alter the sealed primary/fallback decision. The Change 09 RBF SVM challenger's user-reported Public score is `0.66083`, below the incumbent's `0.66303`; the incumbent remains the selected submission. The authorized Change 10 Qwen CSV's user-reported Public score is `0.65700`, also below the incumbent; it is external feedback only and did not alter the sealed representation choices, thresholds or incumbent selection. The classical rows are the development-selected `multiclass-logistic/char` family;
they are optimistic development comparisons over overlapping 298-paper holdouts,
not independent or final estimates. Final-holdout performance is unmeasured and
Private performance is unknown.

The semantic rows are likewise post-hoc development-selected on reused,
overlapping holdouts. Their matched paired delta against the frozen classical
comparator is +0.009411 (sample SD 0.017776), within observed variability; this
does not establish an improvement. Separate semantic inner-only nested-winner
scores are 0.589994 ± 0.023304 matched and 0.651605 ± 0.025316 general.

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
heads under the current leakage-safe protocol. The additive package is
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
recommendation is therefore to **retain accepted classical and keep the full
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

**Outcome: retain the incumbent; zero challengers qualify.** Nested matched score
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
resource scope and development/Public/Private limitations. Retain the previously
submitted incumbent; these results justify no additional challenger upload.
Human review remains required. No Kaggle action, automatic replacement or commit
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
below the incumbent's `0.66303`, so the incumbent remains the selected submission.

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

The challenger is ready for human review only. The incumbent remains the
submitted leaderboard entry; changed-representation final and Private
performance are unknown.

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
`+0.008` materiality gate. **Outcome: retain-incumbent; zero qualifiers.**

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
A second, never-used-for-selection confirmation protocol uses seeds 62–81
(digest `c4fe5c92c531a37a7b288a0bc6c7cdeb1091a3c5b3ee69223367f1259a24e503`).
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
model, threshold or partition decision. It also shows the offline protocol
under-states the reported Public score by about 0.036, so the 0.66 offline gate
was too high in absolute leaderboard units; see `experiments/goal-lessons.md`.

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
