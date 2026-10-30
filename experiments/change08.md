# Change 08 — frozen BGE selection-policy optimization

> **Historical scope.** The closed `selection.json` declaration, its bounded
> function set and the "retain incumbent by default" acceptance rule governed
> this change only. They are not current model/policy locks and not a ban on new
> hypotheses or retries. See `experiments/goal.md` for the active gate and
> search policy.

## Status and evidence boundaries

Implementation and acceptance complete. The bounded experiment is negative:
retain the incumbent; no challenger qualifies. The final versioned incumbent
bundle is generated, independently validated and clean-reproduced.
`artifacts/change08/main-v2/acceptance.json` is complete; execution stops at
`awaiting-human-review`.

The competition incumbent is the immutable Change 07 `semantic-krr-bge` CSV:
`artifacts/change07/main-v3/submission/submission.csv`, SHA-256
`85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec`.
The submitted copy reconciles exactly, including configuration, predictions,
provenance and validation. Preparation verifies the accepted Change 02–07 chains
and distinguishes fixed deployment from Change 03 fold-selected model/policy
choices. Neither that historical procedure nor Change 06's fixed-policy control
is substituted for the deployed tuple.

## Frozen protocol

`experiments/selection.json` is a closed declaration. Preparation expands it into
`protocol.json` with **48 unique eligible functions**: **45 fixed** score/fraction
pairs and **3 adaptive** rules. F's 9 functions are also S functions, with one
execution/identity and both analysis labels. Diagnostics are ineligible.

- Encoder: `BAAI/bge-base-en-v1.5` at
  `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`; exact original titles, CLS pooling,
  512 tokens, empty prompt, normalized float32 CPU embeddings, float64 L2 features.
- Gain: RBF KRR alpha=1, gamma=2, target `(Label-1)/4`, raw outputs.
- Inclusion: binary Logistic C=1, newton-cg, tol=1e-6, max_iter=1000,
  l1_ratio=0, intercept, no class weighting; target `1[Label>1]`.
- Fixed fractions: `0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72, 0.74`.
- Scores: raw gain, inclusion, and clipped-gain blends with weights
  `0.25, 0.50, 0.75`. Incumbent: `.75*clip(g,0,1)+.25*p`, ceiling .70.
- Adaptive multipliers: `0.90, 1.00, 1.10`; ceiling of multiplier times
  lexical-ID `math.fsum(p)`, bounded 0..n. This is a **model-implied heuristic**,
  without demonstrated calibration or expected-score optimality.
- All primary masks restrict raw-gain-descending/string-ID-ascending reading
  order. Integer priorities m..1, zero exclusions; lexical CSV rows, UTF-8, LF,
  final newline. Fixed fractions use exact decimal ceiling.
- Thresholds omitted: no validated nested training-only calibration. Venue
  cutoffs are outside the closed registry. The optional best-prefix oracle is
  conditional and nondeployable, not a global optimal-mask bound.

Ten outer and thirty inner memberships are unchanged. Outer/inner split hashes:
`f34d8f700d7db2e8a74de4bcb0675fbf8174b3eaefd5e665a620c06bd2de97fd` /
`2bdb3cb9d0b6b5d91cf55b26e7e784a3fc5925318504d9889ccf3f85436f9ef7`.
Five matched and five general outer sets each predict 298 papers; inner fits
contain 1,600 and outer fits 1,898 papers. Matched CAV/LICS/KR/LPNMR/ICLP quotas
are 109/94/76/19/0; eligible ICLP training rows remain. At most 80 fresh development
head fits, with zero fits per policy sweep.

Inner-only mean canonical score chooses F/S/A/global procedures. Ties within
1e-12 prefer reference, F, S, A, then larger mean selected fraction and canonical
ID. Before outer reporting, complete deployment policies derive from the mode
of five matched inner-only winners, with aggregate fifteen-inner score and the
same tie preferences. Outer sensitivity rows cannot revise the tuple.

### Frozen D6 engineering gates

Both nested procedure and exact descriptive deployment replay must pass:

- Promotion: matched mean delta >= **+0.003**, median > **1e-12**, at least
  **4/5** positive paired deltas.
- Shared: worst matched loss >= **-0.005**; general mean delta >= **-0.003**.
- Matched CAV and LICS each: worthwhile recall decline <= **0.03** and combined
  rating-4/5 false-exclusion increase <= **0.02**. Null rates omitted from means;
  no evaluable required diagnostic means unresolved eligibility.
- Exploratory: matched mean >= **0**, at least **3/5** positive, shared guards,
  and descriptive tuple mean Jaccard <= **0.98** versus incumbent.
- Complexity preference within **0.001** matched nested score: F, S, A, canonical
  ID. Adaptive can lead a simpler eligible fixed policy only for >= **0.003**
  extra mean and positive paired median.
- At most one F and one S/A challenger; omit duplicate functions/test mask-order.
  Retain incumbent by default; exploratory status never justifies replacement.

### Truth scopes and immutability

All development fitting, tuning, metrics and error examples exclude the original
reserved 298 IDs/title groups. Existing final/Public scores are historical only.
The explicit full-data exception permits formerly reserved targets **only as
ordinary fit targets** in the original-sealed incumbent preflight, or after a
new qualified policy is sealed for generation/reproduction. It grants no tuning,
calibration or evaluation access and authorizes **zero new final evaluations**.

All datasets, original experiment configurations and Change 01–07 artifacts are
inventoried before/after preparation and must recheck at acceptance. The consumed
`artifacts/change07/final-consumption.json` is pinned at SHA-256
`fa5514aa5c67f83056e163bf10095dd870071a16d04ca179f3deffe0eed601b7`.
Output publication is atomic/no-replace, run-local and alias-aware. A changed
implementation requires a fresh run instead of repairing a complete seal.

## Commands and measured preparation

Executed from repository root:

```bash
uv run --frozen python -m unittest tests.test_selection_optimization -v
uv run --frozen python scripts/selection.py prepare --config experiments/selection.json --run artifacts/change08/main
uv run --frozen python -m unittest tests.test_selection_optimization.PreservationTests -v
uv run --frozen python scripts/selection.py prepare --config experiments/selection.json --run artifacts/change08/preflight-v2
```

The initial `main` preparation passed under its recorded source snapshot. It is
an early preparation proof, not a completed experiment; later implementation
changes require a fresh versioned namespace. Focused tests verify the exact
registry/config, forbidden CLI requests, estimator/reference/split tampering,
protected aliases, immutable outputs and preservation inventory changes.
`preflight-v2` additionally records equal before/after inventory identities and
the journal hash in `preservation-check.json`.

The original **planned** stage contract below is now fully implemented and
executed, including reproduction, reporting and certification:

```text
prepare
replay-incumbent
predict
tune
compare
recommend
generate
validate-submissions
reproduce
report
verify
```

Verified usage: `uv run --frozen python scripts/selection.py <stage> --config
experiments/selection.json --run artifacts/change08/<new-run>`. `reproduce` also
requires `--workdir /tmp/opencode/change08-clean-<new-run>`.

## Executed incumbent replay (tasks 2.1–2.4)

```bash
uv run --frozen python scripts/selection.py prepare --config experiments/selection.json --run artifacts/change08/replay-v2
uv run --frozen python scripts/selection.py replay-incumbent --config experiments/selection.json --run artifacts/change08/replay-v2
uv run --frozen python -m unittest tests.test_selection_optimization.IncumbentReplayTests -v
```

`replay-v1` is a prior successful preflight with a less detailed receipt, preserved
unchanged. `replay-v2/incumbent-replay.json` binds both distinct checks:

1. **Saved-utility replay:** zero fits/encodes; verifies all 596 IDs, the 418-paper
   mask, raw-gain order, integer priorities and byte-identical 4,834-byte CSV.
2. **Fresh-model replay:** a separate deployment-target process fits KRR and
   inclusion once each using verified accepted vectors; utilities are exactly
   equal to main-v3 and the same policy/serialization reproduces exact CSV bytes.
   This is fresh fitting, not new extraction. No confirmatory model is refitted,
   no final metrics are recomputed, and **zero new final evaluations** occur.

The executed isolated command is stored verbatim in
`artifacts/change08/replay-v2/incumbent/fresh/command.json` (exit 0, 27.221 s wall):

```text
/home/milo/workspace/project/data_mining_hcmut/.venv/bin/python3 -m reading_priority.selection_optimization.deployment --scope incumbent-replay --config /home/milo/workspace/project/data_mining_hcmut/experiments/selection.json --run /home/milo/workspace/project/data_mining_hcmut/artifacts/change08/replay-v2
```

Recorded identities:

| Identity | SHA-256 / fingerprint |
|---|---|
| Change 08 source | `8a2e3be25fb10d2212cc5babff69884c6db6ea8d63827b4f44991e6eb19ee89f` |
| Accepted legacy source | `a4a427cb9a780dece9f0c7b2d48f09c8d2f2d96cc9425d589a8cf610a1c1fad2` |
| Lock | `c15cc2d40c7dd0dc7772abb0d2e9dbf68138af52270fa5bd5eb33f7685f64af9` |
| Change 08 config | `2d14576984552aa7e32dd8ff2354db32f5c70f9cbda196ca668da55e73f6c158` |
| Accepted config | `0d31900a9214c1be8ee4708bcf8b51f31aedae17718afafff07dba5d2203b45f` |
| Sealed replay-v2 protocol | `9811dc6d67aced7d0fdfca1be245a752ad27c3503a753fe86189cd2a626b9a2b` |
| Train input | `d591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a` |
| Formatted test input | `d114e625fc0003c717d421bb4b2c90097fe2b4b141319394b8bacb6553edc032` |
| BGE weights (accepted provenance) | `c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7` |

The receipt records every BGE asset hash and all four original input checksums.
`references.json` records each historical fold-selected choice alongside the
fixed deployment parameters/policy; `incumbent/fresh/predictions.json` records
the fresh gain/inclusion provenance and vector identity. Protected before/after
inventory fingerprints equal
`1f5c66e00399fe1c47cbd3472e323eeacceea56f8c678905436eb92fe141be8f`
over 22,542 files. Replay also rechecked preservation before declaring success.
Source-sealed preflights remain historical once later implementation changes;
later experimental stages require a newly prepared versioned run.

## Executed fixed utilities (task 3.4)

```bash
uv run --frozen python scripts/selection.py prepare --config experiments/selection.json --run artifacts/change08/utilities-v2
uv run --frozen python scripts/selection.py replay-incumbent --config experiments/selection.json --run artifacts/change08/utilities-v2
uv run --frozen python scripts/selection.py predict --config experiments/selection.json --run artifacts/change08/utilities-v2
uv run --frozen python -m unittest tests.test_selection_optimization.UtilityImportTests -v
uv run --frozen python -m unittest tests.test_selection_policies -v
```

All forty frozen 298-ID boundaries resolved: **80 imported head components**, zero
fresh development head fits, zero encodes, zero reused new units on this run.
Read-only schema-2 components supply thirty inners and eight outers; two remaining
outers use verified Change 07 fixed utilities. Every unit includes original
root/material/payload hashes, exact IDs/targets and an import receipt; no old cache
is relabelled or written. New utility storage is 9,289,136 bytes. The bounded
prediction/import loop records 4.405 s wall, 4.157 s CPU and 817,928 KiB process
peak RSS; complete CLI resources, including reference verification, are separately
recorded in immutable `execution/*-predict.json`.

`development-v1` was interrupted by a 120-second **combined command** time limit
after preparing/replaying and completing all forty utility units, before index
publication. Resuming validated and reused all forty units without a model fit
or encode. Its resumed index records 3.602 s bounded-loop wall time; this excludes
the preceding reference checks and is not the total original invocation runtime.
The stable utility index binds all ordered boundaries. Pure sweeps cover all
48 policies under fitting/encoding guards and leave utility payloads unchanged.

## Pure policy implementation (tasks 4.1–4.4)

`selection_optimization/policies.py` independently declares fixed-fraction ceiling
counts and the inclusion-mass model-implied heuristic. A blend is
`a*clip(g,0,1)+(1-a)*p`; pure gain uses raw g. Selection and reading order remain
separate. Full identities bind formula/weight/transformation, count rule and
fraction/multiplier, summation, rounding, ordering, textual ties and encoding.
The 48-function registry is deduplicated while retaining F/S analysis labels.
All-selected and the conditional best-prefix oracle cannot be requested as
eligible policies. Count-only contrasts fix the incumbent score; equal-count
score contrasts compare each fixed policy with the incumbent score at its own
fraction. No calibrated threshold or venue cutoff is registered.

Executed regression check:

```bash
uv run --frozen python -m unittest tests.test_selection tests.test_semantic_selection tests.test_historical_selection -v
```

All **21 unchanged legacy selection tests** passed. The seven new policy tests
cover all fractions/blends, raw extrapolation, empty/full/adaptive bounds,
lexical ties, permutations, invalid and regression-only probability inputs,
no-fit sweeps, full recall denominators and post-filter ranks.

## Executed inner-only tuning (task 5.4)

```bash
uv run --frozen python scripts/selection.py prepare --config experiments/selection.json --run artifacts/change08/nested-v1
uv run --frozen python scripts/selection.py replay-incumbent --config experiments/selection.json --run artifacts/change08/nested-v1
uv run --frozen python scripts/selection.py predict --config experiments/selection.json --run artifacts/change08/nested-v1
uv run --frozen python scripts/selection.py tune --config experiments/selection.json --run artifacts/change08/nested-v1
uv run --frozen python -m unittest tests.test_selection_tuning -v
```

All ten F/S/A/global inner decisions and complete deployment tuples exist in
`nested-v1/inner-choices.json` before any new outer comparison. Matched frequencies:

| Procedure | Five matched inner winners | Sealed deployment policy |
|---|---|---|
| F | blend .75 at .64: 2; .66: 1; .68: 2 | blend .75 at .64 (aggregate-inner modal tie) |
| S | blend .75 at .64: 2; .66: 1; .68: 1; blend .50 at .72: 1 | blend .75 at .64 |
| A | multiplier 1.10: 4; 1.00: 1 | incumbent score, multiplier 1.10 |
| global | each once: F .64/.66/.68, blend .50 at .72, adaptive 1.10 | blend .75 at .64 (aggregate-inner tie) |

The F .64 and .68 aggregate matched-inner means are 0.620127 and 0.619666;
these are **tuning scores**, not outer/generalization evidence. Original pairwise
outer validation overlaps range from 28 to 63 IDs (`change01/splits.json`);
training complements and their inner subsets also overlap. Zero reserved ID/title
group overlap remains verified. No memberships were regenerated or replaced.
The predictor has historical development model-selection exposure; these reused
overlapping complements do not provide independent observations or a new final
estimate.

`nested-v1` protocol identity:
`4b34b93d9ff6c9fed129a7d6cdcf7d6bd2ea6708c6397adca6dadfd630c67d0f`;
prediction identity:
`d44b9e65efc2d4bd3c234eef84d2fd781521af6fbc54fa69c05463a55f6d0cad`;
inner-choice seal:
`d8379cc6f497a47bdcb952e95a67b20081c6a54f5c8e34fffa151886cb2caba3`.

## Measured paired policy evidence (tasks 6.4–6.5)

Executed `prepare → replay-incumbent → predict → tune → compare → recommend` with
`--config experiments/selection.json --run artifacts/change08/compare-v1` using
`uv run --frozen python scripts/selection.py <stage>`. `compare` and `recommend`
were then executed again unchanged under the same fit/encode/network guards.
All outputs replayed identically. Executed argv arrays and resource receipts are
in `compare-v1/execution/`.

### Primary nested procedures (five matched outer sets)

| Procedure | Q | R | Score ± sample SD | Paired ΔQ | Paired ΔR | Paired Δscore |
|---|---:|---:|---:|---:|---:|---:|
| Incumbent | 0.462680 | 0.834750 | 0.595254 ± 0.017672 | 0 | 0 | 0 |
| F | 0.471774 | 0.795301 | 0.592049 ± 0.016199 | +0.009094 | -0.039449 | -0.003205 |
| S | 0.469566 | 0.801115 | 0.591604 ± 0.016758 | +0.006886 | -0.033635 | -0.003650 |
| A | 0.471132 | 0.801803 | 0.593161 ± 0.013893 | +0.008452 | -0.032947 | -0.002093 |
| Global selector | 0.467963 | 0.810951 | 0.592989 ± 0.016833 | +0.005283 | -0.023799 | -0.002265 |

Higher Q did not offset lost recall. A has the best challenger nested matched
mean, but its paired gain is negative; no superiority claim is warranted.
General nested scores are F 0.659233, S/global 0.655373, A 0.657591, versus
incumbent 0.659206. The S/general mean delta -0.003833 fails its frozen guard.

### Descriptive fixed deployment replay

F/S/global all derive `.75*clip(g)+.25*p` at .64: matched Q/R/score
0.479460 / 0.782108 / 0.594379 (paired ΔQ +0.016780, ΔR -0.052642,
Δscore -0.000875); general score 0.655006, Δscore -0.004200. A's multiplier
1.10 gives matched Q/R/score 0.467000 / 0.812853 / 0.593009 (ΔQ +0.004320,
ΔR -0.021897, Δscore -0.002244); general 0.658107, Δscore -0.001099.
These fixed-tuple numbers are descriptive development-selected replays, not
substitutes for nested evidence or independent final estimates.

### Qualification and decision

All required matched/general rows and venue denominators were evaluable; none
was omitted as unresolved. Every family failed both promotion and exploratory
qualification:

| Family/layer | Failed criteria |
|---|---|
| F nested | material mean, positive median, promotion consistency, exploratory nonnegative mean/consistency, worst loss, CAV recall/high-value exclusion, LICS recall/high-value exclusion |
| F deployment | same failures, plus general mean safeguard |
| S nested | same failures as F nested, plus general mean safeguard |
| S deployment | same as F deployment (identical complete policy) |
| A nested | material mean, positive median, promotion consistency, exploratory nonnegative mean/consistency, worst loss, CAV recall/high-value exclusion, LICS recall/high-value exclusion |
| A deployment | material mean, positive median, promotion consistency, exploratory nonnegative mean/consistency, worst loss, LICS recall/high-value exclusion; CAV/general safeguards pass |

All tuple Jaccards pass the meaningful-difference test, but that does not rescue
failed score/venue criteria. `recommendation.json` seals **zero challengers** and
`fixed:blend-0.75:0.70` as the upload recommendation. No operating point or
threshold was revised from outer outcomes. Full paired vectors, SD/median/range,
direction counts, per-venue global-Q contributions, rating errors, deterministic
CAV/LICS examples and appearance-versus-unique counts are retained in
`comparison.json` and `errors.json`. `policy-sensitivity.json` contains the
descriptive deduplicated sweep, equal-count contrasts, all-selected control and
**conditional nondeployable** best-prefix cutoff oracle. The oracle is not a
global optimal-mask bound and cannot enter candidate generation.

Previously reported Public scores remain historical disclosure only. These
negative, overlapping development results do not identify hidden membership or
establish any Private-score prediction. Private remains unknown.

## Versioned full-data deployment (tasks 7.1–7.4)

The completed generation run is **`artifacts/change08/main-v1/`**. It repeats the
same preparation/replay/prediction/tuning/comparison/recommendation sequence under
one source identity; its measured policy outcomes and no-challenger decision
match `compare-v1`. Then these commands executed successfully:

```bash
uv run --frozen python scripts/selection.py generate --config experiments/selection.json --run artifacts/change08/main-v1
uv run --frozen python scripts/selection.py validate-submissions --config experiments/selection.json --run artifacts/change08/main-v1
```

The isolated generation process freshly fitted the unchanged KRR and classifier
on all 2,494 targets (including ICLP and formerly reserved training targets),
without a new final evaluation. Its single 596-ID utility bundle is stored at
`generation/predictions.json`; exact raw-gain ordering, mask and priorities
reproduce the original incumbent. Zero challengers were published because none
passed the sealed rubric; no alternative operating point was substituted.

| File relative to `main-v1/` | Evidence/status |
|---|---|
| `submissions/incumbent-v1/submission.csv` | 596 rows, 418 selected, incumbent replay |
| `submissions/incumbent-v1/validation.json` | Passed independent on-disk structural/policy/byte validation |
| `submissions/incumbent-v1/provenance.json` | Frozen model, utilities/vectors, source/lock/config/inputs, exact command and policy evidence |
| `submission-manifest.json` | Sealed candidate mapping and qualification/validation identities |
| `generation/command.json` | Actual fresh-fit command receipt (exit 0) |

The CSV checksum remains
`85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec`,
identical to the original Change 07 file. Generation rechecked all original
protected bytes and the consumed journal. Independent validation supports both
fixed and adaptive counts, with fixtures rejecting malformed/duplicate/missing
IDs, columns, nonfinite/negative values, tied positives, mask/order changes and
stale CSV/manifest hashes.

**Human-review recommendation:** retain the previously submitted Change 07
incumbent. The new incumbent file is a reproducible byte-identical local copy,
not a new competitive challenger or evidence of Private uplift. No additional
upload is justified by these results. No upload or automatic replacement occurs.

## Final acceptance and authoritative handoff (tasks 8.1–8.5)

**Authoritative completed run: `artifacts/change08/main-v2/`.** `main-v1` is a
preserved successful generation/reproduction checkpoint. Before certification,
acceptance was hardened to reject missing clean-execution receipts even if flags
claim success; a new fixture verifies this. The complete pipeline, independent
extraction/reproduction and mandatory checks were then rerun under the final
`main-v2` source. Model, grids, inner choices, paired results and no-challenger
decision did not change.

Final source fingerprint:
`a21868d12eae6a4ceea6b2e5b3a872dbf1660531306cbb574f7e3280b490baee`;
protocol identity:
`4ec2567bc9adef8ad43f513b720d0402f9b40bce8c73fe58491e5a12687afb1b`;
utility index identity:
`64483b1c4b80bb0337be399fdae964c6ef8195bb0d7eb572a6bd87251acb9a95`.
The legacy source and lock retain their earlier accepted identities.

Executed final sequence: every stage listed above, in order, under
`--run artifacts/change08/main-v2`; the exact shell commands are in README and
executed argv arrays in `execution-evidence.json`. Reproduction uses
`--workdir /tmp/opencode/change08-clean-main-v2`. Mandatory-check driver:

```bash
PYTHONPATH=src uv run --frozen python -m reading_priority.selection_optimization.checks --run artifacts/change08/main-v2
```

The `PYTHONPATH` prefix is required for direct package-module invocation in this
source-layout repository (script entry points configure their own source path).
It executes these unchanged commands and retains logs/checksums under `checks/`:

```bash
uv run --frozen python -m unittest discover -s tests -t . -v
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/foundation.py verify-evaluator --seed 20261023 --cases 1000
```

All three exit 0. **425 tests pass** (385.821 s recorded suite time), data checks
pass, and all 1,000 independent-reference metric cases pass.

### Clean environment and integration proofs

The clean snapshot copies source/data and verified immutable Change 01–07
references/local assets, with no environment, new supervised caches or Change 08
choices/decisions. Fresh `uv sync --frozen` succeeds (0.193 s). The clean worker
then repeats preparation, incumbent replay, development imports, inner choices,
outer comparison and qualification independently, extracts **3,090** BGE vectors
from the pinned local assets, fits both heads freshly, regenerates all admitted
CSVs and validates them. Worker wall time is 457.971 s. No final truth is scored.

Exact comparisons pass for vector content identity, utilities, all own inner
choices, complete deployment policies, paired result streams, qualification,
candidate versions, structural validation and CSV bytes. The scope is same-host,
same-lock/profile reproduction, not cross-hardware numerical equivalence.
Relocated-root protocol seals and volatile counters are distinguished from
stable scientific equality.

The planned interruption lands immediately after **10 atomically completed
utility units**; no completed index is published. Resume verifies their hashes,
reuses those 10 units and imports the remaining 60 head components, with zero new
head fits/encodes. Subsequent prediction/tuning/comparison/recommendation replay
passes with fit/encode/network guards. Before/after hashes of all seven stable
products are identical; `clean-reproduction.json` embeds this integration proof.

Final bounded import loop: 80 imported head components, zero fresh development
fits/encodes; 9,289,136 cache bytes, 4.541 s wall, 4.205 s CPU, 817,900 KiB process
peak RSS. Fresh main generation's two-head fitting records 0.388 s wall/CPU and
587,700 KiB process peak RSS, excluding preceding gates/reference verification.
CLI-stage wall/CPU/RSS counters are separately recorded in execution receipts.

### Certification and review package

`main-v2/acceptance.json` reports all seven checks true: mandatory check receipts,
clean reproduction, every CSV validation, executed stages, no failed stages,
historical preservation and unchanged final journal. Tests reject absent/empty
proofs, missing clean commands, failing exits and missing log bytes.

The protected inventory remains exactly **22,542 files**, identity
`1f5c66e00399fe1c47cbd3472e323eeacceea56f8c678905436eb92fe141be8f`;
the original consumption journal remains
`fa5514aa5c67f83056e163bf10095dd870071a16d04ca179f3deffe0eed601b7`.
There are **zero new final evaluations**.

Final human-review CSV:
`artifacts/change08/main-v2/submissions/incumbent-v1/submission.csv` — **incumbent
replay**, 596 rows, 418 selected, SHA-256
`85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec`.
Its validation/provenance and `submission-manifest.json` are adjacent in the
versioned run. `report.md` is the receipt-only handoff. **Retain the already
submitted incumbent; no challenger/upload is recommended from this experiment.**
Public feedback remains historical; Private performance is unknown. No upload,
automatic replacement, follow-up change or commit is performed.

## Interpretation and handoff

The incumbent model and overlapping development complements have prior selection
history. Nested policy evidence is not an independent final estimate; paired
variation is descriptive. Previously user-reported Public observations (BGE
0.66303, historical-full 0.65797, classical-char 0.62652) are external historical
feedback, not tuning inputs. Private performance remains unknown. Candidate
files, new measured results and upload order await executed evidence and human
review.
