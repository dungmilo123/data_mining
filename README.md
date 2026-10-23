# Reading-Priority Ranking for a Researcher's Paper Collection

HCMUT **Data Mining (CO3029)** course assignment. Given **2,494 papers rated 1–5 by one researcher**, predict reading priorities for **596 unrated papers**. A higher score means the researcher should read that paper sooner; this is about **personal reading interest**, not an objective measure of scientific quality.

> **Project status: Change 01 foundation implemented.** Strict data validation, the exact evaluator, grouped partitions, and non-ML diagnostics are verified below. Predictive modeling and submission generation remain planned. Historical experiments are background, not this repository's validated results.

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

Current layout (predictive features, models and selection policies remain planned):

```text
.
├── datasets/
│   ├── train.csv
│   ├── Test.csv                 # RTF wrapper; not parseable CSV
│   ├── test_formatted.csv       # generated clean test
│   └── Submission.csv          # original all-zero template
├── scripts/
│   ├── prepare_data.py
│   └── foundation.py
├── src/reading_priority/      # data, metric, grouped splits, non-ML baselines, CLI
├── tests/                     # unittest data, metric/reference, splits, baselines, CLI
├── experiments/               # fixed configuration and measured change01.md
├── artifacts/change01/        # data report, split manifest, baseline JSON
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

Implemented diagnostic commands appear below. Training and submission commands remain planned and must be added **after implementation and verification**. Record dependency versions, pretrained model identifiers and exact revisions, random seeds, hardware, runtime, any external sources, and input/artifact hashes. Keep the exact final CSV and Git commit hash.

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

Populate this table only with verified experiments from this repository. Historical numbers belong in the context above, not as fresh results.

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

Run the automated suite:

```bash
uv run --frozen python -m unittest discover -s tests -t . -v
```

All 35 tests pass. The full command sequence was also reproduced from a separate
clean temporary checkout with a fresh environment restored by `uv sync --frozen`.
Data reports and split manifests matched byte for byte; complete baseline result
fields matched exactly. Acceptance logs are in
`artifacts/change01/clean-reproduction.json`.
