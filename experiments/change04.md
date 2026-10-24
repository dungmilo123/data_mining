# Change 04 — Historical ensemble replication and controlled comparison

## Status — measured and accepted

The frozen comparison executed in `artifacts/change04/final/`. All 60 primary
cells and 20 original reference rows are present, the expected 80 unique
supervised fits executed, and `acceptance.json` reports `complete: true` with
44 checks. Final-holdout performance remains **unmeasured** and Private remains
**unknown**. No test priorities, submission or Kaggle action exists.

The historical architecture is associated by the user with a **0.65882 Public**
score. That number is external context only: it is never a target, a tuning
signal or a comparable local holdout. The inspected historical README does not
itself contain a Public receipt, and no upload identity is inferred.

## Frozen question and protocol

Does the selected historical ensemble architecture offer useful development
performance under this repository's established protocol, and what do its
components and feature blocks contribute in a controlled comparison?

The frozen protocol is `historical-ensemble-fixed-v1` in
`experiments/ensemble.json`. It declares, before any outer result:

- Six configurations × ten outer partitions = 60 primary cells.
- Two preserved original reference streams × ten partitions = 20 reference rows.
- Eight unique supervised fits per outer, 80 total, with SVR and MPNet
  inclusion KRR shared across all feature variants.
- Final weights 0.25 MPNet / 0.75 BGE for both rating and inclusion.
- MPNet equal sub-blends: 0.5 SVR + 0.5 lexical Ridge for rating, and 0.5 RBF
  KRR + 0.5 lexical Ridge for inclusion.
- Historical policy `0.8*(rating-1)/4 + 0.2*inclusion`, keep fraction 0.65,
  `floor(n*0.65+0.5)` count, raw-rating reading order, ascending lexical
  string-ID ties and `linspace(10,1,m)` priorities.
- Original integer `Label` and `1[Label>1]` targets. No normalized-gain target,
  clipping, calibration, classifier substitution, component filter or inner
  tuning.
- Source-era estimator defaults pinned explicitly: Ridge lsqr with
  intercept/tol=1e-4/max_iter=None/positive=false; SVR RBF degree=3/coef0=0/
  tol=1e-3/shrinking=true/cache_size=200/max_iter=-1; KRR precomputed with
  degree=3/coef0=1 and no intercept/centering.
- Fixed one-thread numeric/BLAS/OpenMP profile and seed declaration.
- Predeclared feature ablation semantics: no-author removes only the author
  TF-IDF block and .10 author Gram term; no-lexical removes title/author
  TF-IDF, retains metadata-only Ridge and the RBF semantic kernel; neither
  redistributes kernel weights, and both retain the author-missing indicator.

## Source-to-target mapping

The read-only historical checkout was inspected at HEAD
`879274a33234b3799cf702dbc0d032ed17e0c1ec` with its pre-existing
` M .gitignore` state preserved. Inspected source hashes are recorded in
`tests/fixtures/historical_ensemble/source-provenance.json` and the Change 04
reference document. No historical prediction, fitted-estimator, embedding
payload or submission was read for modeling.

| Historical component | Source | Replication decision |
|---|---|---|
| Input decoding | `gpt/data_io.py:9–37,40–52` | Strict current loader remains authoritative; a model-only view applies one loader-style HTML decode. |
| Text cleaner | `gpt/models/features.py:10–11` | Historical cleaner tested separately from split normalization. |
| Author tokenizer | `gpt/strong.py:26–27,64–65` | Comma split, pre-clean nonblank filter, full-name cleaning, `min_df=2`. |
| Metadata | `gpt/strong.py:30–37` | Training venue one-hot, training median year, `(year-2021)/5`, author-missing flag. |
| Title vocabulary | `gpt/strong.py:62–63` | Word 1–2 grams, `min_df=1`, sublinear TF, 24,000 features, pinned defaults. |
| Encoders | `gpt/prepare_embeddings.py:19–35,38–55` | Current pinned MPNet/BGE assets and exact embedding titles; historical vectors are not available or claimed. |
| Semantic matrix | `gpt/strong.py:44–46` | `[embedding, .10*metadata]` with no post-concatenation renormalization. |
| Lexical Ridge | `gpt/strong.py:62–71` | `[title, .4*authors, .3*metadata]`, alpha=1, lsqr, rating/inclusion outputs. |
| MPNet rating | `gpt/strong.py:88–90,117–120` | SVR C=4/gamma=2/epsilon=.3 on original ratings, equal blend with lexical Ridge. |
| MPNet inclusion | `gpt/strong.py:75–80,117–121` | RBF KRR gamma=2/alpha=.1 fallback gate, equal blend with lexical binary output. |
| BGE mixed kernel | `gpt/strong.py:75–87` | RBF + .15 title Gram + .10 unscaled-author Gram, KRR alpha=1, both outputs. |
| Component choice | `gpt/ensemble.py:22–49`; selected policy | MPNet `svr_c4+lexical_authors_a1`; BGE `mixed_g2_a1`; no source search. |
| Final combination | `gpt/ensemble.py:53–57` | .25/.75 for both outputs; selection `.8*(rank-1)/4+.2*gate`. |
| Count/ties/priorities | `gpt/models/features.py:54–69` | Half-up count, lexical ties, raw-rating order, linspace priorities. |
| Metric | `gpt/models/features.py:72–85` | Existing canonical evaluator; historical formula only a reference fixture. |
| Validation/search | `gpt/strong.py:146–187`; `gpt/train.py:127–159`; `gpt/ensemble.py:60–85` | Historical adaptive fivefold search is documented, not replayed; current ten outer partitions are used. |
| Reservation | `gpt/train.py:243–251,305–307`; `gpt/APPROACH_065.md:50–62` | Current 2,196 development pool, 1,898/298 outer boundaries, 1,600/298 inner boundaries; no old memberships imported. |
| Dependencies | `gpt/requirements.txt`; `gpt/requirements-strong.txt` | Source-era estimator defaults resolved explicitly; production keeps the accepted lock. |

## Default-resolution findings

The source calls leave several estimator/vectorizer arguments implicit. The
resolved profile is recorded in `experiments/ensemble.json` and tested against
the current locked scikit-learn parameter dictionaries. It matches the
documented scikit-learn 1.6.1 release profile: Ridge `tol=1e-4`,
`max_iter=None`; SVR `tol=1e-3`, `shrinking=True`, `cache_size=200`,
`max_iter=-1`, `degree=3`, `coef0=0`; KernelRidge `degree=3`, `coef0=1` with no
intercept. The production lock is newer, so cross-version numerical parity is
attempted in an isolated environment and is never claimed without an executed
receipt. No main dependency or lock is changed.

Two documented approximations remain explicit: the historical extraction used
unpinned encoder revisions/tokenizer/pooling and HTML-decoded titles, while the
current accepted vectors are content-bound pinned assets over exact validated
titles; and the current validation geometry intentionally differs from the
historical adaptive 2,000/494 procedure. Neither is used to excuse a
same-environment parity failure.

## Provenance and claim boundaries

- Historical development score: `0.6539919148675517` (source summary).
- Historical previously observed holdout: `0.6432149586702406` (source summary).
- User-reported Public: `0.65882` (external context only).
- Current reused development references: accepted classical matched
  `0.586131302208175`, cache-v2 KRR/BGE matched `0.595542032781113`.
- Current Change 04 results: **not yet measured**.
- Final holdout: **unmeasured**; Private: **unknown**.

The historical and current numbers have different sample sizes, venue mixes,
grouping, overlap and adaptive selection. They are not subtracted, pooled or
treated as independent observations. Model attribution requires the controlled
matched-policy and feature-ablation evidence produced by this change.

## Planned command surface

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

Measured tables, resource costs, equivalence classifications, error examples and
the advisory retain-classical/KRR-BGE/ensemble recommendation are appended only
after these commands have executed and their receipts have been verified.


## Measured results

Run namespace: `artifacts/change04/final/`. The structured comparison is
`comparison.json`; the tables below trace to its full-precision fields.

### Matched geometry (primary)

| Configuration | Q | R | Score ± sample SD | Selected | Paired vs accepted classical | Paired vs accepted KRR/BGE |
|---|---:|---:|---:|---:|---:|---:|
| classical-historical-policy | 0.465666 | 0.787875 | 0.585145 ± 0.013380 | 65.10% | −0.000987 ± 0.006746 | −0.010397 ± 0.016287 |
| bge-only | 0.480027 | 0.799737 | 0.599813 ± 0.017205 | 65.10% | +0.013682 ± 0.012823 | +0.004271 ± 0.010043 |
| mpnet-only | 0.471356 | 0.793264 | 0.591144 ± 0.015895 | 65.10% | +0.005013 ± 0.014219 | −0.004398 ± 0.011472 |
| ensemble-full | 0.480559 | 0.801010 | 0.600569 ± 0.015283 | 65.10% | +0.014438 ± 0.013584 | +0.005027 ± 0.010936 |
| ensemble-no-authors | 0.480401 | 0.801038 | 0.600432 ± 0.013298 | 65.10% | +0.014300 ± 0.012234 | +0.004890 ± 0.011577 |
| ensemble-no-lexical | 0.480301 | 0.806441 | 0.601911 ± 0.014232 | 65.10% | +0.015779 ± 0.011069 | +0.006369 ± 0.010016 |

### General geometry (diagnostic)

| Configuration | Q | R | Score ± sample SD | Selected | Paired vs accepted classical | Paired vs accepted KRR/BGE |
|---|---:|---:|---:|---:|---:|---:|
| classical-historical-policy | 0.539196 | 0.796919 | 0.642768 ± 0.028514 | 65.10% | +0.001916 ± 0.005081 | −0.012350 ± 0.011554 |
| bge-only | 0.555690 | 0.810135 | 0.658697 ± 0.030872 | 65.10% | +0.017845 ± 0.010846 | +0.003579 ± 0.008628 |
| mpnet-only | 0.553193 | 0.811536 | 0.657479 ± 0.024168 | 65.10% | +0.016626 ± 0.011386 | +0.002360 ± 0.011593 |
| ensemble-full | 0.557761 | 0.813405 | 0.661252 ± 0.027102 | 65.10% | +0.020400 ± 0.011818 | +0.006133 ± 0.009006 |
| ensemble-no-authors | 0.557125 | 0.814420 | 0.661125 ± 0.028200 | 65.10% | +0.020273 ± 0.010963 | +0.006007 ± 0.008597 |
| ensemble-no-lexical | 0.556699 | 0.814655 | 0.660780 ± 0.025737 | 65.10% | +0.019928 ± 0.009772 | +0.005661 ± 0.006397 |

Preserved original references: accepted classical matched `0.586131 ± 0.012441`,
general `0.640852 ± 0.029323`; accepted KRR/BGE matched
`0.595542 ± 0.019373`, general `0.655119 ± 0.026418`. Their original policies and
metrics are unchanged; paired differences versus them are system-level and
policy-confounded, except the classical same-utility control.

### Controlled contrasts (matched)

- Same-utility classical policy control: historical policy minus original
  decisions `−0.000987 ± 0.006746`. Only the policy changes.
- `ensemble-no-authors − ensemble-full`: `−0.000138 ± 0.003401`.
- `ensemble-no-lexical − ensemble-full`: `+0.001341 ± 0.004686`.
- `bge-only − mpnet-only`: `+0.008669 ± 0.004309`.
- `ensemble-full − bge-only`: `+0.000756 ± 0.003807`.
- `ensemble-full − mpnet-only`: `+0.009425 ± 0.003633`.

The feature ablations do not establish a gain; both differences are small
relative to partition variation. The full ensemble is above both single
components on average, but the BGE-only advantage over the full ensemble is
also within observed variation.

### Inclusion, ordering and LICS diagnostics

For `ensemble-full` matched geometry, rating-1 inclusions are 242/581 split
appearances (167 unique papers / 398 unique denominator papers). Worthwhile
exclusions are: rating 2, 108/344; rating 3, 52/270; rating 4, 21/183; rating 5,
0/112. Rating-4 recovery is 162/183, rating-5 112/112 and combined 4–5 274/295.
Matched LICS rescue/loss versus accepted classical: rescued worthwhile 28,
lost worthwhile 34, rescued high-value 9, lost high-value 5; new rating-1
inclusions 18, avoided 48. Same-fit all-selected and ten same-mask random-order
diagnostics are conditional/nonadditive: mean selection effect
`+0.045769 ± 0.007547` and ordering effect `+0.053482 ± 0.007172` score points.
General geometry shows the same qualitative pattern. Full per-split
denominators, examples, venue strata and appearance-versus-unique counts are in
`errors.json`.

### Equivalence, fit accounting and resources

- Synthetic parity: features/kernels max error `0.0`, source outputs
  `1.11e-16`, exact masks/order/priorities.
- Bounded real-development subset (64 train/16 predict, current guarded labels
  and verified vectors): max error `2.22e-16`; no validation/final labels or
  historical outputs read.
- Selection boundaries: exact source-priority equality, 194 selected at 298,
  387 at 596, lexical `1000` before `999`, unbounded inclusion accepted.
- Isolated source-era environment (Python 3.12.3, NumPy 2.2.6, SciPy 1.15.3,
  scikit-learn 1.6.1, pandas 2.2.3): parity passed; max absolute difference
  `2.78e-17`; priorities exact. Main lock unchanged.
- Fit accounting: 8 unique fits per outer, 80 total: lexical Ridge 30,
  BGE mixed KRR 30, MPNet SVR 10, MPNet inclusion KRR 10. Feature fits:
  metadata/title/author 10 each. Zero inner tuning.
- Main fresh run: 16.086 s wall, 15.045 s CPU, 505,904 KiB process-lifetime peak
  RSS, 17,370,128 bytes of compressed supervised cache. Fresh fit, planned
  interruption/resume (10 preserved, 70 remaining fits) and zero-fit replay all
  match exactly; replay performs zero fits/encodes.
- Clean temporary checkout: fresh locked environment, no historical checkout
  (source root redirected to a nonexistent path), copied accepted embeddings but
  no supervised caches; all 60 cells and 20 reference rows match exactly and
  equivalence passes. A fresh pinned extraction also ran in the clean checkout:
  4,392 records in 18 shards, 149.668 s wall / 149.191 s CPU / 1,494,496 KiB
  peak RSS. The fresh vectors are byte-identical to the accepted cache (exact
  vectors, identity and material; max difference `0.0` at the `1e-6`
  comparison tolerance). The supervised clean comparison itself used the
  independently verified copied vectors, not copied supervised caches.

### Acceptance and preservation

**239 tests pass** in the recorded suite. Read-only preparation verifies 596
formatted test records; the independent evaluator passes 1,000 cases at seed
20261023. The 6,724-file preservation inventory is unchanged, including original
data, Change 01–03 evidence, current source/lock and the inspected historical
files (with the pre-existing `.gitignore` change). `acceptance.json` is complete
with 44 checks; `execution-evidence.json` records command arrays, cwd, exits and
log hashes.

### Advisory recommendation

**Retain the accepted classical comparator and keep the full replicated
ensemble as a development challenger.** The full ensemble has the highest
matched mean (`0.600569`) but its paired advantage over accepted classical
(`+0.014438`) and KRR/BGE (`+0.005027`) is not established beyond observed
partition variation; the KRR/BGE reference remains a viable challenger. This is
a reused-development, post-hoc advisory conclusion, not an independent final
estimate. No weight, threshold or policy change follows automatically.

### Audit classification

Architecture/numerical status: exact architectural match or equivalent
implementation for the selected heads, features, kernels and policy; documented
approximation for current validation geometry and frozen encoder provenance;
unresolved items are the unavailable byte-identical historical vectors and the
external Public provenance. The historical development score
`0.6539919148675517` and user-reported Public `0.65882` are not subtracted from
local scores; geometry, adaptive selection, software and encoder differences are
tabulated before any model attribution. See `replication-audit.json`/`.md`.

### Reproduced command sequence

The exact executed sequence is in `artifacts/change04/final/execution-evidence.json`.
The main commands are the planned surface above with `<run>` =
`artifacts/change04/final`; `scripts/ensemble_acceptance.py` additionally records
the full suite, fresh-fit, interruption/resume, zero-fit replay, report replay,
cache-invalidation blocker, clean reproduction, cross-version receipt and final
`verify`. Final holdout remains unmeasured, Private unknown, and no Change 05 or
submission was started.
