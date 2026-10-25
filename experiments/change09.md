# Change 09 — Bounded inclusion-head modeling

## Status

**Complete engineering run; authorized challenger CSV published; human review
required.** The sealed experiment compared the accepted Change 07 unweighted logistic
inclusion head against a bounded registry of cost-sensitive logistic, linear SVM, RBF
SVM, and shallow-tree heads while holding the BGE representation, KRR gain model,
gain target, selection policy, selected count, and raw-gain reading order fixed.

**Outcome: one promotion recommendation, and an authorized challenger CSV.** Candidate
D (`D:C0.1:g2`, RBF SVM with `C=0.1`, `gamma=2`, grouped Platt calibration) passes the
sealed nested and fixed-deployment promotion criteria on the reused development
complements. The original sealed run correctly refused publication because the Change
07 audit covers the original predictive tuple only. After explicit user authorization
for this changed inclusion head, a separate authorized run fitted the full-data RBF
SVM head and published a validated challenger CSV. The accepted incumbent CSV remains
byte-identical at SHA-256
`85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec`. The
challenger's user-reported Public score is `0.66083`, below the incumbent's
`0.66303`; the human decision is to retain `semantic-krr-bge`. The challenger CSV
remains a local candidate.

Private performance is unknown. The workflow performed no upload; the user-reported
Public score is external feedback. The incumbent remains selected.

## Sealed protocol

- Configuration: `experiments/inclusion.json`, SHA-256
  `50e888af43ec3212eea75ee61d58091f8f89edc3885fd892c736e86a0f9dd0d2`.
- Protocol identity: `bfda7d9ab5687b9b324b205e18a598d09698bfa9e96534af13202b701dbcf724`;
  references SHA-256 `086ca980f7b3a89fcf3283c3ccdc9d5f9bbe48e4f2204604c12735c2e9f05fba`.
- Input checksums: `train.csv` `d591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a`;
  `test_formatted.csv` `d114e625fc0003c717d421bb4b2c90097fe2b4b141319394b8bacb6553edc032`;
  `Test.csv` `735631a93b61a10947716bd1ad9eb61bd4ec25eeb4f946adc6e6de5e80413cb8`;
  `Submission.csv` `88a1d0ff0b3b00b8a380fe87d1b353e6cdf2045ef06a571c1149e2ffb8e38816`.
- Source fingerprint: `3ca1bb30e87bfbbe85e1ad78034b5eaa34987dba3d6a787e281b05a64fab9956`;
  lock SHA-256 `c15cc2d40c7dd0dc7772abb0d2e9dbf68138af52270fa5bd5eb33f7685f64af9`.
- Change 07 incumbent: `artifacts/change07/main-v3/submission/submission.csv`;
  final journal SHA-256 `fa5514aa5c67f83056e163bf10095dd870071a16d04ca179f3deffe0eed601b7`.
- Change 08 utility index: `artifacts/change08/main-v2/predictions/index.json`,
  SHA-256 `e8811369c9c60caf66cd4977424887d91403359881b6d09fe977518e6301cf10`,
  identity `64483b1c4b80bb0337be399fdae964c6ef8195bb0d7eb572a6bd87251acb9a95`,
  protocol identity `4ec2567bc9adef8ad43f513b720d0402f9b40bce8c73fe58491e5a12687afb1b`.
  All forty gain/inclusion units were read-only imports; their gain components were
  reused and the native C=1 inclusion component is the Candidate A reference.
- Membership manifests: `artifacts/change01/splits.json`
  `f34d8f700d7db2e8a74de4bcb0675fbf8174b3eaefd5e665a620c06bd2de97fd` and
  `artifacts/change02/inner-splits.json`
  `2bdb3cb9d0b6b5d91cf55b26e7e784a3fc5925318504d9889ccf3f85436f9ef7`.
- Frozen policy: `.75*clip(gain,0,1)+.25*P(Label>1)`, `ceil(.70*N)` selected,
  raw-gain descending order, string-ID ascending tie-break, integer priorities
  `m..1` with zero exclusions.
- Population: ten outer and thirty inner development boundaries; 298 prediction
  rows per boundary; 1,898 outer and 1,600 inner training rows; 2,196 development
  papers; 298 reserved-final papers excluded from fitting, calibration, selection,
  scoring, and examples.
- Candidate registry: exactly 24 configurations (A plus 23 non-incumbent):
  - A: accepted unweighted logistic `C=1`, `newton-cg`, native probability, zero fits.
  - B: cost-sensitive logistic, `C ∈ {0.01,0.1,1,10}` × positive weight `r ∈ {1,2,5}`.
  - C: squared-hinge linear SVM, `C ∈ {0.001,0.01,0.1,1}`.
  - D: RBF SVM, `C ∈ {0.1,1,10}` × `gamma ∈ {1,2}`.
  - E: one shallow tree, `max_depth=3`, `min_samples_leaf=20`, `gini`, balanced,
    seed `20261025`.
- Calibration: fixed Platt sigmoid with target smoothing, three deterministic
  stratified folds grouped by normalized title, seed `20261025`, fitted only inside
  each training boundary. Class-sparse folds fail explicitly; there is no
  uncalibrated fallback. Candidate A is never recalibrated. B and E retain native
  probabilities for diagnostics; C and D retain raw decision scores.
- Budget: 960 candidate-boundary units and 3,680 base fits, within the sealed caps
  of 1,000 units and 5,000 base fits. No candidate refits KRR or encodes.
- Selection: mean canonical inner score; ties within `1e-12` prefer unweighted over
  weighted, stronger regularization (`C` ascending), `gamma=1` over `gamma=2`, then
  canonical configuration ID. Deployment configurations are the mode of the five
  matched inner-only winners, with aggregate matched-inner score and the same tie
  rules; they are sealed before any outer label is read.
- Qualification: promotion requires matched mean delta `>= +0.003`, paired median
  `> 1e-12`, at least `4/5` positive matched deltas, worst matched delta
  `>= -0.005`, general mean delta `>= -0.003`, CAV/LICS worthwhile recall decline
  `<= 0.03`, and combined rating-4/5 false-exclusion increase `<= 0.02`, in both the
  nested and fixed-deployment layers. Exploratory requires nonnegative matched mean,
  at least `3/5` positive, the same safeguards, and deployment Jaccard `<= 0.98`.
  Null denominators are unresolved, not passed. Complexity prefers A, then B, C, D,
  E; a more complex candidate needs at least `0.003` extra matched mean and a
  positive paired median. At most one promotion recommendation is produced.

The protocol, registry, budget, policy, calibration, qualification, and authorization
constants above are the values stored in `protocol.json`; the configuration validator
rejects any undeclared model, parameter, calibration, stage, or family.

## Verified references and incumbent replay

Executed from the repository root:

```bash
uv sync --frozen
uv run --frozen python scripts/inclusion.py prepare \
  --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py replay-incumbent \
  --config experiments/inclusion.json --run artifacts/change09/main-v1
```

`prepare` verified the Change 07 bundle, accepted audit, final journal, input
checksums, membership manifests, Change 08 index identity, Change 08 protocol
identity, and all forty Change 08 units before writing `protocol.json`,
`references.json`, `preservation.json`, and `preservation-check.json`. Tampered
reference or split hashes fail before fitting.

`replay-incumbent` re-applied the accepted saved utilities and the exact policy and
serializer. All checks passed: 596 unique IDs, 418 selected, exact mask and
raw-gain order, exact priorities, exact CSV bytes, and CSV SHA-256
`85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec`. This is
**saved-utility policy/serialization evidence**, not a fresh model fit. Change 09
never refits the frozen KRR gain model (`fresh_gain_fits = 0`, `encodes = 0`); the
distinction between saved-utility replay and a fresh model is recorded in
`incumbent-replay.json`.

## Candidate fitting and calibration

```bash
uv run --frozen python scripts/inclusion.py fit-inclusion \
  --config experiments/inclusion.json --run artifacts/change09/main-v1
```

Measured: 40 boundaries × 24 candidates = 960 units; 920 fitted non-incumbent units;
40 imported Candidate A units; 3,680 base-estimator fits; 920 Platt fits; zero gain
fits; zero encodes. Wall time 401.55 s, CPU 387.31 s, peak RSS 839,076 KiB, new cache
291,379,850 bytes. Every unit binds the exact vector identity/payload, Change 08 gain
identity, ordered training/prediction IDs, training-label fingerprint, estimator and
calibration settings, fold assignment, source, lock, software, and protocol identity.
A `1e-7` vector change, label change, gain change, configuration change, fold change,
source change, or lock change invalidates the dependent unit.

## Inner-only selection

```bash
uv run --frozen python scripts/inclusion.py tune \
  --config experiments/inclusion.json --run artifacts/change09/main-v1
```

All 24 configurations were scored on the three inner partitions of each outer using
only inner labels. The five matched inner winners produced the sealed deployment
configurations:

| Family | Deployment configuration | Matched inner frequency |
|---|---|---:|
| A | `A` | 5/5 |
| B | `B:C0.01:r2` | modal tie 1/5; aggregate-inner tie-break |
| C | `C:C0.1` | 4/5 |
| D | `D:C0.1:g2` | 4/5 |
| E | `E` | 5/5 |

`inner-choices.json` was written and sealed before `compare` read any outer label.
The per-outer choices, all inner scores, and the deployment derivation are retained.

## Paired outer comparison

```bash
uv run --frozen python scripts/inclusion.py compare \
  --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py recommend \
  --config experiments/inclusion.json --run artifacts/change09/main-v1
```

The ten unchanged 298-paper outer partitions were scored with the canonical Q/R
evaluator. Selection count and raw-gain order are fixed, so every Q/R change comes
from which papers enter the mask.

| Stream | Matched Q | Matched R | Matched score | Delta vs A | General delta | Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| incumbent | 0.462680 | 0.834750 | 0.595254 | +0.000000 | +0.000000 | 1.0000 |
| nested:B | 0.461054 | 0.832604 | 0.593358 | -0.001895 | -0.002727 | 0.9588 |
| nested:C | 0.462294 | 0.836936 | 0.595489 | +0.000235 | -0.002765 | 0.9737 |
| nested:D | 0.464873 | 0.840228 | 0.598497 | **+0.003243** | -0.001285 | 0.9318 |
| nested:E | 0.460883 | 0.828145 | 0.592096 | -0.003158 | -0.005389 | 0.9140 |
| deployment:B | 0.462158 | 0.836977 | 0.595377 | +0.000123 | -0.004459 | 0.9569 |
| deployment:C | 0.462475 | 0.835843 | 0.595367 | +0.000114 | +0.000436 | 0.9829 |
| deployment:D | 0.464682 | 0.841391 | 0.598618 | **+0.003364** | +0.000366 | 0.9336 |
| deployment:E | 0.460883 | 0.828145 | 0.592096 | -0.003158 | -0.005389 | 0.9140 |

Candidate D's matched paired deltas are `+0.003512`, `+0.006716`, `+0.005250`,
`-0.000746`, `+0.001484` (nested; median `+0.003512`, 4/5 positive) and
`+0.003512`, `+0.006716`, `+0.005855`, `-0.000746`, `+0.001484` (deployment;
median `+0.003512`, 4/5 positive). The worst matched loss is within the `-0.005`
safeguard. The general nested delta is `-0.001285`, within the `-0.003` safeguard;
the general deployment delta is `+0.000366`.

Candidate D's nested matched Q/R gains are `+0.002193`/`+0.005478`; the deployment
gains are `+0.002002`/`+0.006641`. The score improvement therefore comes from
recovering additional worthwhile papers and improving the selected-set Q, not from a
new reading order. Selected-set Jaccard versus A is `0.9318` nested and `0.9336`
deployment, so the masks are meaningfully different.

### Qualification

Only Candidate D passes both layers. B and C fail the material mean/consistency
criteria (B also fails the deployment general safeguard); E fails the worst-loss and
general safeguards. Candidate D passes every safeguard in both layers: CAV recall
nested `+0.005578`, LICS recall nested `+0.013043`, combined rating-4/5
false-exclusion change nested `-0.007080`; deployment CAV recall `+0.001874`, LICS
`+0.013043`, combined high-value change `0.0`. Null denominators were not needed.

The complexity rule selects `D:C0.1:g2` as the single promotion recommendation.
The recommendation is sealed in `recommendation.json`; no threshold, safeguard, or
candidate was added after outer results.

### Diagnostics versus the competition objective

Candidate D does not dominate the incumbent on classification discrimination.
Across the five matched folds, A's ROC-AUC is `0.785/0.718/0.755/0.742/0.734` and
D's is `0.765/0.701/0.770/0.740/0.720`; A's F1 is
`0.805/0.778/0.735/0.767/0.761` and D's is `0.769/0.732/0.747/0.746/0.755`.
Brier scores are similarly mixed. The competition-score gain is therefore a
selection effect under the fixed policy, not evidence that D is a better global
classifier. This is exactly the divergence the experiment was designed to expose;
AUC/F1/Brier alone would not justify promotion.

## Diagnostic definitions

- **Classification target**: `1[Label>1]` on the 298 outer prediction papers.
  Precision, recall, and F1 use a fixed `0.5` calibrated-probability threshold.
  ROC-AUC and PR-AUC are rank-based and are reported for raw outputs as well as
  calibrated probabilities. Log loss and Brier score use calibrated probabilities.
  Calibration slope/intercept are a reporting-only logistic recalibration of
  `logit(p)`; they are never used for selection. ECE uses ten equal-width
  probability bins and weights each bin by its share of papers. A and B/E have
  probability-native raw outputs; C/D have raw decision scores, so their raw log
  loss/Brier are not reported and their raw rank metrics are score-based.
- **Raw versus calibrated**: `raw_rank_equivalent` checks whether the raw and
  calibrated orderings are identical. A monotone Platt map preserves ROC-AUC and
  PR-AUC, but can still change the selected mask because the fixed policy blends
  the probability with gain; the report exposes both effects separately.
- **Selection**: intersection, union, Jaccard, additions, removals, and
  `boundary_changes = additions + removals`; rating-1 inclusions and rates;
  ratings 2–5 exclusions and rates; combined rating-4/5 false-exclusion rate;
  CAV/LICS worthwhile recall with explicit worthwhile denominators; CAV/LICS
  high-value exclusion rates; and per-venue Q contribution. Excluded worthwhile
  papers remain in the R denominator.
- **Error examples**: recovered worthwhile papers, new false inclusions,
  high-value exclusions, CAV/LICS selection differences, and raw-versus-calibrated
  changes without mask changes. Each example records ID, title, venue, label, gain,
  raw score/kind, calibrated probability, incumbent/candidate selection, and the
  local Q/R/score effect of toggling that paper in the fixed mask. Examples contain
  only non-reserved outer IDs. The calibration-only category is computed on the
  stored raw output; for C/D the raw output is a decision score, so that category is
  a raw-scale diagnostic rather than a probability change.
- **Appearance versus unique**: error categories and paper IDs are counted across
  fold appearances and as distinct papers; overlapping development folds can show
  the same paper more than once.

## Error analysis highlights

For Candidate D's nested stream, the matched folds recover additional worthwhile
papers (for example 6 recovered and 2 new rating-1 inclusions in
`development-matched-0`; 7 recovered and 3 new rating-1 inclusions in
`development-matched-1`). High-value exclusions remain small relative to the
incumbent, and the combined rating-4/5 false-exclusion safeguard passes. The
`classification_without_score` flag is false for the reported folds: D's score gain
is not accompanied by a uniform AUC/F1 improvement. The full deterministic examples
are in `errors.json`.

## Recommendation and authorization

`recommendation.json` reports `promotion_recommendation: true`, recommends
`D:C0.1:g2`, and records `deployment_status: refused-no-authorization`. The accepted
Change 07 audit covers the original predictive tuple; it does not transfer to a
different inclusion estimator. The existing authorization is policy-only, so
`generate` refuses to fit full-data test predictions or publish a challenger CSV and
writes `submission-refusal.json` instead:

```bash
uv run --frozen python scripts/inclusion.py generate \
  --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py validate-submissions \
  --config experiments/inclusion.json --run artifacts/change09/main-v1
```

The refusal receipt records the recommendation identity, protocol identity,
authorization scope, unchanged incumbent CSV hash, zero new final evaluations, and no
Kaggle action. The incumbent CSV and all Change 01–08 artifacts remain byte-identical.

## Reproduction, interruption/resume, and checks

```bash
uv run --frozen python scripts/inclusion.py reproduce \
  --config experiments/inclusion.json --run artifacts/change09/main-v1 \
  --workdir /tmp/opencode/change09-clean-main-v1
PYTHONPATH=src uv run --frozen python -m reading_priority.inclusion_head.checks \
  --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py verify \
  --config experiments/inclusion.json --run artifacts/change09/main-v1
uv run --frozen python scripts/inclusion.py report \
  --config experiments/inclusion.json --run artifacts/change09/main-v1
```

Clean reproduction restored a fresh `uv sync --frozen` environment, copied only
datasets, source, tests, configurations, and Change 01–08 artifacts, and ran the
whole procedure without copying Change 09 caches or decisions. It independently
refitted all inclusion heads and calibration and reproduced inner choices, deployment
configurations, calibrated-probability identities, paired masks/results, the
recommendation, the refusal receipt, and the incumbent CSV exactly. The clean run also
performed a deliberate interruption after ten complete units; the resumed run reused
those ten units without duplicate fits and completed all 960 units. Guarded zero-fit,
zero-encode replay of `fit-inclusion`, `tune`, `compare`, `recommend`, `generate`, and
`validate-submissions` left all stable scientific outputs unchanged. Volatile
timings/resources are kept outside the scientific comparison.

The mandated checks passed: the full test suite (**478 tests**),
`prepare_data.py --check`, and the 1,000-case canonical-evaluator verification. Logs
and hashes are retained in `checks/`; acceptance is complete at `acceptance.json`
with state `awaiting-human-review`.

## Authorized challenger deployment

The user explicitly authorized creating the submission CSV for the sealed RBF SVM
promotion candidate. That authorization is recorded in
`experiments/inclusion-authorized.json` (configuration checksum
`31aa6c664e12ed3cea7d43caace761f20a34ded93ac4bac6a497cc0276b22874`), whose only
scientific difference from the sealed configuration is the deployment authorization
block. The original sealed run and its refusal receipt are preserved unchanged.

Executed authorized run:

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

Published challenger CSV:

- Path: `artifacts/change09/authorized-v1/submissions/d-0f1d6750ee9b-v1/submission.csv`
- SHA-256: `ac0de402ae370efbf4a68faf97eb278d01cc1c37c4155ea30535683d82c0ba1d`
- 596 rows, 418 selected, header `id,priority`.
- Independent validation passed: exact test IDs, unique IDs, lexical rows, finite
  nonnegative priorities, distinct positive priorities, exact mask, raw-gain order,
  integer priorities, canonical bytes, and checksum.
- Full-data deployment fitted only the qualified inclusion head: 4 base fits and 1
  Platt fit, zero KRR refits, zero encodes, and zero final evaluations.
- Clean locked-environment reproduction independently refitted the inclusion head and
  reproduced the challenger CSV bytes exactly.
- The incumbent CSV remains byte-identical at
  `85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec`.

Acceptance for the authorized run is complete at
`artifacts/change09/authorized-v1/acceptance.json` with state
`awaiting-human-review`. The workflow performed no upload; the user-reported Public
score is external feedback.

## Public feedback and retention decision

The authorized RBF SVM challenger was evaluated by the user on the Public leaderboard
and scored `0.66083`. The historical `semantic-krr-bge` incumbent Public score is
`0.66303`. The challenger therefore did not improve on the incumbent by the observed
Public feedback (`-0.00220`).

The human decision is to **retain `semantic-krr-bge` as the incumbent** and keep the
RBF SVM CSV as a local candidate only. This Public feedback arrived after the sealed
Change 09 decision; it did not change the sealed protocol, candidate registry,
thresholds, qualification, or recommendation. It is external feedback, not an
independent holdout or a basis for further candidate search. Private performance
remains unknown.

## Limitations

- The development holdouts are reused and overlapping; they are not independent
  observations and do not support significance or Private-uplift claims.
- The incumbent and candidate selection has historical exposure to these partitions.
- Candidate D's advantage is small (`+0.003243` nested, `+0.003364` deployment
  matched mean), one matched fold is negative, and the general nested mean is
  negative. The qualification rubric was fixed before outcomes, but the evidence is
  still development evidence.
- The authorized challenger's user-reported Public score (`0.66083`) is below the
  incumbent's (`0.66303`), so the incumbent remains selected. Public feedback is
  external and was not used to alter the sealed protocol or candidate registry; it is
  not an independent holdout.
- Private performance remains unknown.

## Artifacts

`artifacts/change09/main-v1/` contains the original sealed run (`protocol.json`, `references.json`,
`preservation.json`, `preservation-check.json`, `incumbent-replay.json`,
`inclusion/index.json` and 960 units, `inner-choices.json`, `comparison.json`,
`comparison.md`, `diagnostics.json`, `calibration.json`, `errors.json`,
`recommendation.json`, `submission-refusal.json`, `clean-reproduction.json`,
`checks/`, `execution/`, `execution-evidence.json`, `acceptance.json`, and
`report.md`). It records the no-publication refusal. `artifacts/change09/authorized-v1/`
contains the authorized deployment run, including `submissions/incumbent-v1/`,
`submissions/d-0f1d6750ee9b-v1/`, `submission-manifest.json`, clean reproduction,
checks, execution evidence, acceptance, and `report.md`. The structural CSV comparison
is in `experiments/change09-csv-comparison.md`.
