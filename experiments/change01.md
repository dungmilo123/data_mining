# Change 01: data and evaluation foundation

This log records measured local evidence for `establish-data-evaluation-foundation`.
The metric authority is the detailed Evaluation transcription in AGENTS.md and
README.md; the live competition page has not been independently verified.
Historical ML/Public scores remain external context. No final or Private score
is measured here. The policies in this change are non-ML diagnostics.

## Data findings and preparation

The strict loader separates immutable unlabelled `Paper` metadata from the
training label mapping. Column sets and row widths are exact; column order may
vary. IDs retain exact string text, years and labels use integer tokens, labels
must be 1–5, and only blank authors become empty strings. DOI is not identity.

`artifacts/change01/data-validation.json` records 2,494 training and 596 test
records, 596 agreeing template IDs, no train/test ID overlap, no normalized-title
train/test overlap, and no differences from the README descriptive expectations.
Labels 1/2/3/4/5: 903/514/438/367/272. Missing authors: 192 train, 41 test.
Repeated DOI excess: 38 train, 1 test; all records are preserved.
Six repeated normalized training-title groups contain 16 rows.

The hardened existing RTF decoder supports the supplied TextEdit export, tested
CP1252 hex, Unicode including surrogate pairs, escaped braces/backslashes, and
paragraph controls. It rejects malformed/unsupported escapes rather than silently
replacing text. `--check` compares decoded fields without writing. Writes validate
first, use a temporary file and atomic replacement, and refuse raw/train/template
paths and symlink/hardlink aliases. This is not a general RTF parser.

Verified commands:

```bash
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/foundation.py validate-data --config experiments/foundation.json --out artifacts/change01/data-validation.json
```

Preparation tests decoded twice to temporary outputs: 596 identical records,
byte-identical repeated output, agreement with the existing formatted test and
template. Simulated replacement failure preserved existing output. All four
supplied dataset SHA-256 hashes match design inspection:

```text
train.csv          d591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a
Test.csv           735631a93b61a10947716bd1ad9eb61bd4ec25eeb4f946adc6e6de5e80413cb8
test_formatted.csv d114e625fc0003c717d421bb4b2c90097fe2b4b141319394b8bacb6553edc032
Submission.csv     88a1d0ff0b3b00b8a380fe87d1b353e6cdf2045ef06a571c1149e2ffb8e38816
```

## Evaluator evidence

`reading_priority.metric.evaluate` accepts sequences of `(id, label)` and
`(id, priority)`, detects duplicate/missing/extra identities before joining, and
rejects invalid IDs, boolean/noninteger labels, and boolean/nonfinite/negative
priorities. Equal positive priorities are legal and break by lexical string ID.
Zero exclusions consume no rank. The frozen result has exactly `score`, `q`, `r`,
`n_selected`, `selection_fraction`, and `n_worthwhile_recovered`.

Hand-calculated tests cover perfect/reverse ordering, selected-only Q, full-split
R, compressed ranks, lexical ties, all/none/partial selection, rating-1 removal,
empty input, no worthwhile papers, shuffled IDs, and errors. Independent
insertion sorting and loop arithmetic in `tests/reference_metric.py` agree over
1,000 synthetic cases at absolute and relative tolerance 1e-12 (integer counts
exact). Deliberate scorer disagreement produces a failing CLI exit.

```bash
uv run --frozen python scripts/foundation.py verify-evaluator --seed 20261023 --cases 1000
```

Repeated verification reproduces case SHA-256
`202343033f560d4dd55100c6c9127e96431128a9701ceb26a0e07a85b18533b8`.
The formula source is the supplied Evaluation transcription, not a live-page
verification or standard NDCG implementation.

## Grouped protocol evidence

Normalization is `nfkc-casefold-wordspace-v1`: Unicode NFKC, casefold, replace
non-word/non-whitespace characters with spaces, collapse whitespace; empty
normalized titles fail. The manifest records Unicode database version
`15.0.0`. Grouping spans venues and uses no labels or DOI identity.

Fixed configuration: final matched seed 10000; development matched seeds 0–4;
general seeds 100–104; random policy seed offset 200000; search budget 100000.
Matched quotas CAV/LICS/KR/LPNMR/ICLP = 109/94/76/19/0 approximate the observable
221/187/151/37/0 test mix; they do not estimate hidden membership. Final reservation
occurs first; each development training complement contains 1,898 rows, excludes
all 298 final records/groups, and preserves every other available row. All 456
ICLP records remain in matched training. General holdouts allow ICLP.

All six repeated groups touch ICLP: four ICLP pairs, one ICLP/LPNMR pair, and one
group of two ICLP plus four CAV records. Matched validation excludes those groups,
including five otherwise eligible non-ICLP records. No group was divided.

Two complete CLI generations to separate paths produced byte-identical manifests.
All eleven holdouts contain exactly 298 unique IDs. Final/development ID and title
overlap is zero. Pairwise development validation overlaps range from
28 to 63 records, so variation across resamples is descriptive,
not independent evidence. Raw source/configuration changes reject manifest replay;
metadata-row permutations and changed/absent labels preserve regenerated membership.

```bash
uv run --frozen python scripts/foundation.py generate-splits --config experiments/foundation.json --out artifacts/change01/splits.json
```

## Measured non-ML development diagnostics

All three policies recommend every paper, producing 298 distinct positive
priorities per split. `recommend-all` orders lexical IDs; `random` shuffles
canonical IDs with split seed + 200000; `venue-mean` ranks by training-only venue
mean with lexical ties and training-global fallback. Ten shared persisted
partitions were evaluated, five per geometry. Final labels are not accessed and
final evaluation is rejected. No oracle, predictive training, selection tuning,
external data, submission or Kaggle action exists in these commands.

```bash
uv run --frozen python scripts/foundation.py run-baselines --config experiments/foundation.json --splits artifacts/change01/splits.json --out artifacts/change01/baselines.json
```

Values below are formatted directly from the saved runner output; SD is sample
standard deviation across five overlapping holdouts, with no independence or
significance claim. Every split has R=1, selection=100%, and zero false exclusions.
Full precision, min/max, recovered worthwhile counts, paired per-split deltas,
error examples, all priorities and overlap counts remain in the JSON.

| Geometry | Policy | Q mean ± sample SD | R mean | Score mean ± sample SD | Selected |
|---|---|---:|---:|---:|---:|
| matched | recommend-all | 0.328207 ± 0.016671 | 1.000000 | 0.494022 ± 0.018727 | 100% |
| matched | random | 0.316477 ± 0.016763 | 1.000000 | 0.480594 ± 0.019596 | 100% |
| matched | venue-mean | 0.340771 ± 0.009521 | 1.000000 | 0.508261 ± 0.010617 | 100% |
| general | recommend-all | 0.367721 ± 0.020391 | 1.000000 | 0.537450 ± 0.022031 | 100% |
| general | random | 0.359802 ± 0.023592 | 1.000000 | 0.528836 ± 0.026037 | 100% |
| general | venue-mean | 0.387726 ± 0.026388 | 1.000000 | 0.558370 ± 0.027876 | 100% |

Example highest-priority rating-1 false inclusions on `development-matched-0`:

- recommend-all: ID `1014`, venue `kr`, title “Evaluation of the ECDSA IHP Hardware Accelerator.”, label 1, priority 297.
- random: ID `2067`, venue `cav`, title “IEEE 2nd Connected and Automated Vehicles Symposium, CAVS 2019, Honolulu, HI, USA, September 22-23, 2019”, label 1, priority 298.
- venue-mean: ID `1284`, venue `lpnmr`, title “A Sequent Calculus for Generalized Inductive Definitions.”, label 1, priority 298.

These examples describe this researcher's interests, not scientific quality.
Venue ranking's mean score is higher under this fixed protocol, but these
small, overlapping diagnostic samples do not establish a reliable ML gain.
General and matched metrics differ materially; historical scores from other
training sizes/protocols cannot be compared directly. Final performance remains
unmeasured, Public feedback was not used, and Private performance is unknown.

Repeated runs to separate output paths produce identical complete `results`
(including priorities and metrics). `provenance` records exact arguments,
input/config/lock/manifest hashes, all seeds, Python/dependency/platform versions,
Git revision and dirty state. Timestamps and durations live separately under
`runtime`. Original dependency and lock files are unchanged.

## End-to-end acceptance and review handoff

All **35 unittest tests** pass, including real dispatcher integration, temporary
outputs, failed exits, checksum preservation, replay rejection, and deterministic
reports. The complete command sequence below succeeded in a separate clean
checkout of a temporary source snapshot (`d702bb35d562866722ca7b6078d838999a6dab8e`), with
a fresh `.venv` created by `uv sync --frozen`. The original repository was not
committed or staged. Dependency restoration was the only network-permitted step;
subsequent commands used `UV_OFFLINE=1` and a Python audit hook rejected socket
connections and address lookup. No runtime network activity was required.

```bash
uv sync --frozen
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/foundation.py validate-data --config experiments/foundation.json --out artifacts/change01/data-validation.json
uv run --frozen python scripts/foundation.py verify-evaluator --seed 20261023 --cases 1000
uv run --frozen python scripts/foundation.py generate-splits --config experiments/foundation.json --out artifacts/change01/splits.json
uv run --frozen python scripts/foundation.py run-baselines --config experiments/foundation.json --splits artifacts/change01/splits.json --out artifacts/change01/baselines.json
uv run --frozen python -m unittest discover -s tests -t . -v
```

Saved command stdout/stderr/exit codes and clean reproduction details:
`artifacts/change01/clean-reproduction.json`. Both data reports and split manifests
were byte-identical across checkouts. Complete baseline `results` were exactly
equal (stronger than the 1e-12 tolerance); only provenance/runtime reflected the
separate checkout. Dataset, dependency and lock checksums remain unchanged.

Actual added/modified files (generated cache files omitted):

```text
README.md                                  modified after preserving user edits
scripts/prepare_data.py                    hardened existing decoder
scripts/foundation.py                      new dispatcher wrapper
src/reading_priority/
  __init__.py  data.py  metric.py  splits.py  baselines.py  cli.py
tests/
  __init__.py  reference_metric.py  test_data.py  test_prepare_data.py
  test_metric.py  test_splits.py  test_baselines.py  test_cli.py
experiments/
  foundation.json  change01.md
artifacts/change01/
  data-validation.json  splits.json  baselines.json
  clean-reproduction.json  acceptance.json
openspec/changes/establish-data-evaluation-foundation/tasks.md   checked evidence
```

`AGENTS.md` has pre-existing user modifications and was not edited by this apply.
Its working bytes equal the initial snapshot. README changes preserve the user's
problem specification, metric, roadmap and historical-result distinctions, while
updating implemented status, verified commands and measured diagnostics.
`pyproject.toml`, `uv.lock`, `.gitignore`, original datasets and unrelated OpenSpec
plans were not changed. OpenSpec artifacts remain ignored; nothing is staged.
Strict change validation and diff whitespace validation passed.

Review limitations: the evaluator follows the supplied transcription, not a live
competition-page verification; normalization can miss semantic duplicates or
merge generic titles; matched quotas approximate the visible mix; joint-ICLP
groups restrict matched validation; development training uses only 1,898 rows;
overlapping holdouts do not justify independent-observation inference. All
policies select everything, so selection tradeoffs remain untested by baselines
(the metric itself has exclusion tests). Final remains unmeasured and Private
unknown. No model result, competitive submission, upload or historical-score
reproduction is claimed.

Proposed **Change 02**: first reconcile any stale submission-pipeline planning,
then propose a controlled supervised lexical baseline (character/word TF-IDF,
venue/year metadata, Logistic Regression for worthwhile probability and Ridge for
expected gain). Fit every learned transform within each training partition;
compare recommend-all versus selection policies using development validation and
paired ablations. Keep final evaluation reserved until a model/policy is frozen.
This is a recommendation only: Change 02 has not begun. Review Change 01 before
separately requesting commit, spec sync or archive.
