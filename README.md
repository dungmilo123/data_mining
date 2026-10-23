# Reading-Priority Ranking for a Researcher's Paper Collection

HCMUT **Data Mining (CO3029)** course assignment. Given **2,494 papers rated 1–5 by one researcher**, predict reading priorities for **596 unrated papers**. A higher score means the researcher should read that paper sooner; this is about **personal reading interest**, not an objective measure of scientific quality.

> **Project status: Change 02 classical baselines implemented.** Strict data validation, the exact evaluator, grouped partitions, non-ML diagnostics, and the classical nested comparison are verified below. Semantic challengers and submission generation remain planned. Historical experiments are background, not this repository's validated results.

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

Current layout (semantic challengers and submission generation remain planned):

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
│   └── classical.py
├── src/reading_priority/      # data, metric, splits, features, models, selection, nested runner, diagnostics
├── tests/                     # data, metric/reference, splits, baselines, features, models, selection, classical, diagnostics, reporting, CLI
├── experiments/               # foundation.json, classical.json, measured change01.md/change02.md
├── artifacts/change01/        # data report, split manifest, baseline JSON
├── artifacts/change02/        # inner splits, cached predictions, comparison, recommendation, decomposition, global oracle, errors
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

Implemented commands appear below. Semantic challengers, final-model selection and submission generation remain planned and must be added **after implementation and verification**. Record dependency versions, pretrained model identifiers and exact revisions, random seeds, hardware, runtime, any external sources, and input/artifact hashes. Keep the exact final CSV and Git commit hash.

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

The classical rows are the development-selected `multiclass-logistic/char` family;
they are optimistic development comparisons over overlapping 298-paper holdouts,
not independent or final estimates. Final-holdout performance is unmeasured and
Private performance is unknown.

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

All 91 tests pass. The full command sequence was also reproduced from a separate
clean temporary checkout with a fresh environment restored by `uv sync --frozen`.
Data reports and split manifests matched byte for byte; complete baseline result
fields matched exactly. Change 02's inner memberships, predictions, choices,
priorities and metrics also reproduced from the clean snapshot. Acceptance logs
are in `artifacts/change01/clean-reproduction.json` and
`artifacts/change02/acceptance.json`.
