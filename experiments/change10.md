# Change 10 — scientific inclusion-representation ablation

> **Historical scope.** The closed protocol, fixed-head matrix and
> "no changed-representation deployment authority" outcome below governed this
> change only. They are not current representation locks, not a ban on further
> model hypotheses and not competition rules. See `experiments/goal.md` for the
> active gate and search policy.

## Status and observed baseline

The explicitly authorized corrective preflight is complete. B/C/D development
extraction, the 160-unit fixed-head matrix, inner-only choices, paired outer
comparison, bounded diagnostics and clean reproduction have executed.
Qualification recommends D (no-instruction Qwen), with a separately passed
nested-selector safeguard. The completed publication outcome is a verified
refusal: there is no changed-representation deployment authority. Engineering
acceptance passes; the final report/certificate stop at human review. Private
performance is unknown.

### Preflight blocker and nonauthoritative smoke seal

`artifacts/change10/smoke-v1/` preserves the attempted preflight. **Do not use
its `protocol.json` or B/C Infeasible statuses for scientific execution.** The
worker classified every nonzero exit as infeasible, which incorrectly includes
implementation failures. Adapters 1.3.0's `active_adapters.flatten()` returns a
`Set[str]` (`adapters/composition.py:46`); the new encoder guard compares it to a
list. The toy test also returns a list and missed this real-runtime behavior.
Task 2.3 has been reopened. Correcting the guard and distinguishing integrity/
implementation failures from demonstrated compatibility/resource infeasibility
are required before proceeding.

B/C stopped before any smoke inference. D encoded exactly 48 rows over the
sealed 16 distinct titles (two batch-4 runs and one batch-2 run). Its checks
passed: identical same-profile bytes, smaller-batch maximum absolute difference
`1.9371509552001953e-7`, peak RSS `4,138,954,752` bytes, total worker wall
`13.213845` seconds, and estimated 2,196-title extraction `429.410427` seconds.
The estimate is not measured full-pass performance. New model/runtime/run
storage was `2,626,906,484` bytes; the preflight observed 24 logical CPUs,
`19,090,100,224` available-memory bytes and `71,472,443,392` free-disk bytes.

A source correction required a fresh seal. The user explicitly approved one
corrective retry with exactly 48 additional D smoke rows; that authorization and
its execution are recorded below. The original failure evidence remains intact.

### Authorized corrective preflight — completed

`artifacts/change10/smoke-v2/` is the sole corrective retry. The active-adapter
guard checks both the actual set-valued flattened identity and the exact plain
single-adapter `Stack` structure, rejecting duplicates, nested stacks, fusion,
parallel execution, wrong names and later activation drift. Regression tests
exercise the real Adapters 1.3.0 compositions in the isolated runtime. Unknown
nonzero exits and failed smoke integrity checks now stop preflight; only the
supervisor's measured RSS/time-limit breach can automatically establish resource
infeasibility. No exception text is treated as compatibility evidence.

The new plan identity is
`c594f5fed426dbcbdacdf53ad295a2e5f4672b5770b34d0416fc21f4d0446e7a`;
the scientific preflight protocol identity is
`7342d66dc05ae5a7c32935c04b6496898a4575a3f834a4c0eb8c0e735ad294cf`.
The independent authorization identity is
`1525f9b1a2557ae06642e785bae9695fd1220f0b8e28f6c215179e035bb0a28d`.
The sealed configuration, registry, extraction methods, evaluation definitions
and qualification thresholds are unchanged. `retry-consumption.json` records
48 new smoke rows each for B/C/D, using B/C's unspent original allowance and
exactly 48 additional D rows (96 cumulative D rows). A encodes zero rows.

| Candidate | Worker wall s | CPU s | Peak RSS bytes | Estimated bulk s | Repeat max abs | Smaller-batch max abs |
|---|---:|---:|---:|---:|---:|---:|
| B | 3.504908 | 3.484885 | 796,663,808 | 89.486852 | 0 | 1.9073486e-6 |
| C | 3.505411 | 3.471479 | 790,798,336 | 89.234752 | 0 | 6.5565109e-7 |
| D | 14.446497 | 15.008715 | 4,137,914,368 | 471.516673 | 0 | 1.9371510e-7 |

All three pass the unchanged combined `atol=1e-6, rtol=1e-6` repeat/smaller-batch
checks, finite/nonzero/nondegenerate/alignment validation and frozen-parameter
checks. Scientific vectors are native unnormalized CLS; their absolute smaller-
batch error must be interpreted with the declared relative term as well.
Extraction ran with sockets/address lookup prohibited and local-only loading.
Worker wall includes model verification/loading and three 16-title passes;
command receipts additionally include process startup. Bulk times are estimates,
not measured full-pass performance. Shared-base-aware model/runtime/run storage
was 2,633,530,055 bytes, below 8 GiB; measured free memory/disk and hardware are
in `hardware.json`. No BGE recomputation occurred.

`prior-evidence.json` verifies all 59 previous Change 10 evidence files unchanged;
the original preservation inventory verifies all 24,968 protected historical
files unchanged, including original data, incumbent CSV, root lock and final
journal. This approval is corrective-preflight-only and grants no deployment,
extra model exploration, further retry, protected-final or Kaggle authority.

The baseline is the immutable Change 07 `semantic-krr-bge`, not the Change 09
RBF-SVM challenger. The read-only bridge verifies the registered outer/inner
manifests, accepted BGE development vectors, forty Change 08 gain/native-logistic
units, and Change 07 accepted bundle and consumption journal. Every boundary
replays the independent legacy policy path; ten fixed outer selections also
match saved Change 07 gains, probabilities, masks, reading order and priorities.
Each 298-row development unit selects 209. Saved submission replay matches
596 rows and 418 selected with SHA-256
`85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec`.
This is saved-utility replay, with zero new fits, encodes or final evaluations.

Baseline evidence is under `artifacts/change10/baseline-v1/`: `references.json`,
`incumbent-replay.json`, `preservation.json`, `authority-finding.json`, and
`preflight-plan.json`. This initial audit namespace is not a bulk-extraction run.
Its source seal predates subsequent implementation and must not be reused for
scientific execution after source changes.

## Closed protocol

The implementation configuration is `experiments/representations.json`:

| Candidate | Frozen representation | Revision |
|---|---|---|
| A | accepted BGE, cache-only | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` |
| B | SPECTER2 base + classification adapter | base `3447645e1def9117997203454fa4495937bfbd83`; adapter `d843816b414a856d9a5268d5865f188bb589e6e1` |
| C | same base + distinct proximity adapter | adapter `2081559630a80fc5851d8f798a05ba81e9468089` |
| D | Qwen3-Embedding-0.6B, 1024 dimensions, no instruction | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |

Only the inclusion representation varies. The accepted unweighted native
logistic head stays C=1/newton-cg, float64 row-L2 features, intercept, tolerance
1e-6 and 1,000 iterations. Accepted KRR alpha=1/gamma=2 utilities are reused;
no gain or predictive calibration fit is permitted. Selection stays
`.75*clip(gain,0,1)+.25*p`, exact ceiling 70%, raw-gain reading order and lexical
string-ID ties. Eligible ICLP training papers remain available. Reserved-final
and test titles/labels are excluded from development.

The existing ten outer and thirty grouped inner memberships remain unchanged.
Three-inner representation winners and a fifteen-matched-inner deployment
preference must be sealed before scoring new outer predictions. Candidates
within 0.001 of the best inner mean use simplicity order A/B/C/D. Fixed-head
singleton and fixed-deployment replays share predictions; they are not two
independent successes. The genuinely nested selector is a separate stream.

Resource limits are CPU-only, one worker, 8 GiB RSS and 8 GiB new storage,
48 smoke rows per challenger, two hours bulk extraction per candidate/six hours
per pass, and at most 120 new inclusion fits per development pass. A separate
clean extraction/fitting pass is required. The isolated SPECTER2 runtime must
preserve the root lock. These are declared limits, not measured feasibility.

Qualification requires matched mean delta >=0.003, positive median, >=4/5
positive folds and worst loss >=-0.005; general mean >=0, nonnegative median
within 1e-12, >=3/5 positive folds and worst loss >=-0.005. Both geometries
require CAV/LICS recall deltas >=-0.03 and overall/CAV/LICS high-value exclusion
increases <=0.02, with five valid denominators and completed reproduction.
The nested selector must pass the same safeguards. Recommendation follows the
sealed inner preference, not the largest outer mean.

## Measured frozen-head development comparison

Run: `artifacts/change10/main-v1/`. Execution protocol identity:
`7eb1ce648da1b667a47082b64899eafae7d6456faa26e472177570f12daa037b`.
The successful preflight remains immutable; the new orchestration has its own
source/dependency seal and checks that the smoke-verified encoder, profile,
asset validators and main/worker locks are unchanged. No further smoke ran.

Each challenger extracted all 2,196 eligible titles into eighteen native shards.
Extraction command wall times were B 95.187 s, C 92.232 s, D 367.687 s, totaling
555.106 s. Supervising peak RSS was respectively 887,484,416 / 885,780,480 /
3,627,040,768 bytes. These are measured bulk costs, unlike smoke extrapolations.
All are below the individual and aggregate time/RSS limits. The supervised pass
made exactly 120 new inclusion fits in 14.157 s and imported all forty A units;
it made zero KRR or calibration fits. All boundaries contain 298 predictions and
209 selections, with identical gain bytes and common-selected reading order.

The three-inner winners for matched folds 0–4 are B/C/B/D/B; general folds
100–104 are D/B/A/D/D. Before any new outer scoring, the fifteen matched inners
sealed deployment preference **B, C, D, A**. No outer mean reranks that order.

| Geometry | Stream | Score mean | Median | Sample SD | Range |
|---|---|---:|---:|---:|---:|
| matched | A | 0.595253653 | 0.589904955 | 0.017672084 | 0.047387293 |
| matched | B | 0.600959023 | 0.599837223 | 0.017476008 | 0.048775300 |
| matched | C | 0.595441976 | 0.592534561 | 0.019213127 | 0.049518209 |
| matched | D | 0.600076532 | 0.594333850 | 0.018808228 | 0.048590313 |
| matched | nested selector | 0.600244267 | 0.599444540 | 0.017681773 | 0.048775300 |
| general | A | 0.659205582 | 0.671648478 | 0.026064238 | 0.061132963 |
| general | B | 0.659437798 | 0.665506283 | 0.022566194 | 0.055939369 |
| general | C | 0.657826852 | 0.666191485 | 0.025562436 | 0.061185448 |
| general | D | 0.661307918 | 0.674068318 | 0.027979024 | 0.067020313 |
| general | nested selector | 0.661589250 | 0.674068318 | 0.027744697 | 0.066279865 |

Paired score deltas versus A (matched 0–4 or general 100–104, in that order):

| Geometry | Stream | Mean delta | Per-fold deltas |
|---|---|---:|---|
| matched | B | +0.005705370 | +0.004358020, +0.010232571, +0.002970014, +0.008661709, +0.002304534 |
| matched | C | +0.000188323 | +0.002136472, +0.009539586, +0.000005556, −0.005741872, −0.004998127 |
| matched | D | +0.004822879 | +0.008650761, +0.002193166, +0.007447742, +0.005780917, +0.000041809 |
| matched | nested | +0.004990614 | +0.004358020, +0.009539586, +0.002970014, +0.005780917, +0.002304534 |
| general | B | +0.000232216 | +0.002207598, +0.005267176, +0.008043419, −0.008559546, −0.005797566 |
| general | C | −0.001378729 | +0.002209980, +0.001668161, −0.000005586, −0.007874344, −0.002891858 |
| general | D | +0.002102336 | +0.007309983, +0.004600963, −0.000740448, +0.000002488, −0.000661305 |
| general | nested | +0.002383668 | +0.007309983, +0.005267176, 0.000000000, +0.000002488, −0.000661305 |

All whole-fold Q/R/score values, distributions, rate denominators and paired
contrasts are in `comparison.json`; `comparison.md` includes the Q/R tables
and paired medians, SDs, minima/maxima and positive-fold counts. These reused,
overlapping folds do not establish an independent improvement or higher Private
performance. Fixed-head singleton and fixed-deployment replay are identical
predictions, not separate confirmations; the nested representation selector is
genuinely inner-selected and is qualified separately. B's favorable matched
mean does not override its general worst-fold loss or any other frozen gate.

Report regeneration recomputes all paired results from saved predictions under
fit/encode/network/child-process guards, after resolving read-only platform
metadata. `comparison-replay.json` records the successful zero-predictive-work
replay. A fresh-process regression verifies that platform metadata is readable
while predictive worker launches remain blocked.

## Measured development diagnostics

The guarded diagnostic pass saved `classification.json`,
`representation-diagnostics.json` and `selection-disagreements.json`, each with
forty candidate/outer rows. `diagnostic-summary.json` derives reporting tables
from those sealed receipts without predictive work. Diagnostic logit calibration
is reporting-only: native candidate probabilities and all scientific choices
remain unchanged. Threshold 0.5, tied-group average precision, log-loss clipping
1e-15, Brier, slope/intercept, ten equal-width reliability bins and ECE follow
the predeclared conventions, with explicit undefined reasons.

| Geometry | Candidate | ROC-AUC | Average precision | F1 at 0.5 | Standardized separation | Positive-query k=10 purity |
|---|---|---:|---:|---:|---:|---:|
| matched | A | 0.746678 | 0.819841 | 0.769237 | 0.102631 | 0.725037 |
| matched | B | 0.737058 | 0.799367 | 0.775049 | 0.069336 | 0.732709 |
| matched | C | 0.717068 | 0.784265 | 0.774561 | 0.086983 | 0.725469 |
| matched | D | 0.750040 | 0.819391 | 0.774466 | 0.079602 | 0.749828 |
| general | A | 0.797561 | 0.873529 | 0.815514 | 0.094960 | 0.774950 |
| general | B | 0.783318 | 0.858869 | 0.812506 | 0.064960 | 0.760036 |
| general | C | 0.769044 | 0.855622 | 0.811211 | 0.079747 | 0.764246 |
| general | D | 0.788612 | 0.865015 | 0.816120 | 0.074421 | 0.786906 |

Each geometry entry is the arithmetic mean of five fold diagnostics, not an
independent pooled sample. Cosines use the common float64 row-L2 features at
full native dimension. Class-pair statistics are over all unordered training
paper pairs from distinct normalized-title groups, calculated in blocks; within
similarity equally weights positive-positive and negative-negative means.
Separation subtracts positive-negative mean and is standardized by the square
root of the mean of the three population variances. Neighbor ties use lexical
string IDs, same-title-group neighbors are excluded, and positive-query and
venue denominators are explicit. These interpretable within-space summaries do
not make raw similarities or distances interchangeable across encoders and do
not constitute a learned probe or projection.

B improves matched score with lower average ROC-AUC/AP than A, illustrating a
fixed-policy selected-set effect rather than uniformly superior discrimination.
D improves matched ROC-AUC and positive-neighbor purity, but its general AUC/AP
are below A even as canonical score is higher. Six per-fold classification-
improves/score-decreases cases are retained: C matched 3/4, C general 102/104,
D general 102 (AUC/AP), and B general 104 (F1). Classification metrics alone
cannot qualify any representation.

Disagreement receipts distinguish fold appearances from unique papers, include
recovered/lost worthwhile and rating-4/5 papers, CAV/LICS effects, deterministic
examples, and the fixed ten-in/ten-out boundary windows with incumbent overlap.
Every common-selected ID sequence is invariant. Membership changes compress
recommended ranks, changing Q's discounts and denominator without changing raw
KRR reading order; recall still uses the entire split's worthwhile denominator.

Scientific encoders were trained with scientific document inputs that generally
include abstracts. This experiment deliberately supplies the exact title plus
separator and an empty abstract, so it tests this title-only fixed-head setup,
not the encoders' broader scientific-document quality. Change 09's seven test
swaps and −0.00220 user-reported Public difference remain aggregate historical
context only; their test identities are not diagnostic inputs. No instructed
Qwen, C sensitivity, new encoder, normalization variant or follow-up search ran.

## Clean reproduction, resume and qualification

`clean-reproduction.json` reports every check passed. A relocated source snapshot
at `/tmp/opencode/change10-clean-v1` restored fresh main and SPECTER2 environments
with both frozen locks and verified accepted references/assets. It copied no
new challenger vectors, predictive units, choices or comparison results. All
three representations were freshly extracted and all 120 inclusion fits were
fresh, with zero KRR/calibration fits and zero additional smoke rows.

The clean procedure interrupted after one complete native B shard, resumed the
remaining work, then interrupted after ten newly fitted B inclusion units
(the forty A imports were already complete). Resume preserved every recorded
completed byte and performed only the remaining 110 fresh inclusion fits.
Native/feature content identities, all probabilities, inner choices/preference,
masks/order, paired metrics and complete classification/geometry/disagreement
receipts match the uninterrupted main run exactly. A guarded unchanged replay
of fitting orchestration, choice, comparison, diagnostics and report ran with
zero predictive fits/encodes/network calls. `resume-proof.json` contains the
actual committed-unit hashes and before/after output hashes.

The clean worker command took 1,138.335 s including extraction, fitting, checks
and replay; installed-environment restoration used the local package cache.
Total clean source/input/model/runtime/run storage was 7,354,949,186 bytes
(6.85 GiB), below its declared 8-GiB envelope. This is same-host locked-runtime
reproduction, not a cold-network, cross-version or cross-hardware guarantee.
Some accepted legacy reference receipts contain absolute path locators: the
clean bridge first validates each file at its relocated physical path, then
rebases only receipt `path` fields to their logical origin. It does not change
data, labels, utilities, mathematical methods, source/lock hashes or model bytes.
Execution counters and physical paths are kept outside stable scientific results.

Qualification/recommendation are in `qualification.json`, `recommendation.json`
and guarded receipt-only `qualification.md`:

| Procedure | Outcome | Criterion-backed reason |
|---|---|---|
| A | Qualified, reference-only | exact accepted lineage; never a challenger |
| B | Rejected | general worst delta −0.008559546 < −0.005; general LICS high-value exclusion increase +0.025 > +0.02 |
| C | Rejected | sub-material matched gain, matched/general consistency and worst-loss failures, negative general mean, and general LICS high-value exclusion +0.025 |
| D | Qualified | every score/error/completeness/reproduction criterion passes |
| nested selector | Qualified | every corresponding procedure-level safeguard passes |

D's matched delta is +0.004822879, median +0.005780917, 5/5 positive, worst
+0.000041809; general delta is +0.002102336, median +0.000002488, 3/5 positive,
worst −0.000740448. D worthwhile-recall deltas for CAV/LICS are
+0.018519169/+0.017193676 matched and −0.015734093/+0.025807452 general.
High-value exclusion deltas overall/CAV/LICS are
−0.007017544/−0.011764706/+0.015384615 matched and 0/0/0 general, all within
the sealed gates. Every required rate has five valid full-stratum denominators.

The nested selector's matched/general mean deltas are +0.004990614/+0.002383668
and its score/error safeguards also pass. Among individually qualified challengers,
D is first in the presealed B/C/D/A preference because B and C are rejected.
Thus the recommendation is **D, Qwen3-Embedding-0.6B without instruction**, not
the largest outer mean (which belongs to B). It remains a historically reused-
development recommendation, not an independent confirmation or a Private-score
guarantee. Historical Public feedback has not changed any threshold or choice.
Absent matching separate changed-representation human authorization at the
scientific-run stage, the workflow recorded a refusal and retained the original
incumbent. A later explicit instruction supplied matching authority and produced
one local challenger, documented below; it does not rewrite that refusal.

## Publication refusal and integrated acceptance

`submission-refusal.json` records reason **matching explicit changed-representation
authorization is absent**, bound to scientific protocol, qualification and
recommendation identities. Its identity is
`036a4450c87c09535de9e2bed0e6befe68352026cccbb36f4e40a2cbd9330ee1`.
`submission-validation.json` independently verifies the refusal's consistency,
zero challenger outputs, incumbent checksum and journal. Actual full-data target
access, test extraction, deployment fits and challenger CSVs are all zero. The
corrective approval and prior policy-only/RBF-SVM permissions are not transferred.

The authorized branch is implemented and fixture-tested for exactly one
recommended encoder, one fixed full-data native logistic fit, read-only accepted
gain reuse and independent 596-row/418-positive/178-zero validation. Rejected
or unauthorized candidates cannot reach full-data services or emit test-priority
artifacts. Corruption fixtures cover header/ID, duplicate, nonfinite/negative/
duplicate priorities, wrong mask/order/count, canonical serialization,
provenance and checksums. The scientific-run outcome at this stage was refusal;
the later explicit authorization and execution are recorded separately below.

The recorded acceptance driver ran **537 tests** successfully (one expected
main-environment skip) and all **9 isolated-worker tests**, data preparation
verification, all 1,000 independent-reference evaluator cases, and strict
OpenSpec validation. Actual command arrays, working directories, exits,
wall times and log hashes are retained in `checks/`. `engineering-acceptance.json`
passes every engineering gate; `report.md` provides the final technical narrative
and `acceptance.json` certifies the complete evidence package at human review.

Original data and all 24,968 protected Change 01–09 evidence/configuration files,
both older authorization configurations, root manifest/lock, incumbent CSV and
consumed-final journal remain unchanged. All earlier Change 10 namespaces,
including the erroneous original preflight, remain intact. The source parent
commit is `625ea9017c8fcfac10b923c071aa299bc98fdc67`; the uncommitted implementation
identity is `ddfed6e5d9b8869624f169ec8a94d9fb4df0b22780ef8aac59a9cc93beb51dc3`.
No commit was created. The full source descriptor, two locks, pinned assets,
seeds and hardware/resource receipts permit auditing the uncommitted snapshot.

Qwen costs about 368 bulk CPU seconds versus 95 for Classification and uses
about 3.38 GiB supervising RSS. That extra bounded one-time feature cost is
defensible for the only individually qualified challenger; it does not establish
a deployment-speed advantage or guarantee a Private-score gain. No real test
extraction cost has been measured. The most informative future axis, if separately
approved, is gain/selection supervision under a new protocol rather than adding
more prompts/classifiers to this fixed-head result. No future experiment runs.

## Post-acceptance authorized D publication

A later explicit user instruction — *"create the suibmission version of the D,
Qwen"* — supplied the missing changed-representation authority. It is recorded
as sealed authorization
`61f2700fb5e481b4fdd119e6dc63c80c30cbbb0ee7fce5a1c4555e25a3f3bb39`
in `experiments/representation-authorized.json`, bound to the unchanged
scientific protocol, qualification, recommendation, D model/profile, fixed
head/policy and 2,494-training/596-test populations. It is not the corrective
preflight approval, and it is not transferable to another candidate.

Publication ran in the fresh namespace `artifacts/change10/authorized-v1/`:

| Item | Value |
|---|---|
| Candidate | D — `Qwen/Qwen3-Embedding-0.6B`, no instruction, 1024 dimensions |
| CSV | `artifacts/change10/authorized-v1/submissions/d-37d1febf1986-v1/submission.csv` |
| SHA-256 | `4ea8b9c78d2d839bf4952112b7fff2b5a711a4df9121c935f59646fa3fbf200e` |
| Rows / selected / zero | 596 / 418 / 178 |
| Authorization | `61f2700fb5e481b4fdd119e6dc63c80c30cbbb0ee7fce5a1c4555e25a3f3bb39` |
| Vector content identity | `37d1febf198668a3e1bd7811ca39d2de17822204e59dc4a2b948fcb41019261c` |
| Clean-reproduction identity | `c3d5b8a1c59a9940bcc92c5b74b7aa7c05120afda7508881ff17ecb6b1170c56` |
| Clean new storage | 3,000,086,528 bytes (2.79 GiB) |
| User-reported Public score | `0.65700` (below incumbent `0.66303`) |

The deployment extracted Qwen fresh for all 2,494 training and 596 supplied test
titles, fitted one unweighted native C=1/newton-cg logistic head on all training
ratings, and reused the accepted BGE KRR gain utilities read-only. Selection and
raw-gain order were unchanged. No test labels, final-holdout evaluation, gain
refit, calibration fit or policy search entered this run.

Independent validation reconstructed the 70% mask, raw-gain order, integer
priorities and canonical lexical rows from saved utilities without calling the
producer's selection function. A separate clean replay restored fresh locked
main/isolated environments, freshly extracted Qwen for 3,090 titles and freshly
fitted the head; its CSV is **byte-identical** to the published CSV. Accepted
immutable references/assets were verified at their registered identities; model
assets were copied normally because the asset verifier correctly rejects
hardlinked aliases. The first replay attempt failed before extraction on exactly
that alias guard, and its logs remain under
`authorized-v1/clean-attempt-failed-01/`. The successful replay used
`reproduction/change10_authorized_clean.py`, which performs the same clean
orchestration but copies `assets-v1` normally instead of hardlinking it; its
receipt is `authorized-clean-reproduction.json` with all twelve checks passing.
This wrapper is outside the sealed source set and does not alter development
or deployment source identities.

The user reported the authorized Qwen CSV's **Public score as `0.65700`**,
below the incumbent's `0.66303`. This is aggregate leaderboard feedback only:
it did not enter extraction, selection, thresholds, qualification or the sealed
recommendation, and it does not establish a Private-score change. The incumbent
remains the selected submission; no automatic promotion or upload occurred.
Changed-representation final and Private performance remain unknown.

The original `main-v1/submission-refusal.json`, incumbent CSV
`85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec`
and final-consumption journal
`fa5514aa5c67f83056e163bf10095dd870071a16d04ca179f3deffe0eed601b7`
remain unchanged. The previously submitted incumbent remains the selected
leaderboard entry. The local challenger is ready for human review only:
**no Kaggle upload, leaderboard query or automatic promotion occurred**, and
changed-representation final/Private performance is unknown. The full regression
after this source snapshot ran **537 tests** successfully (one isolated-only
skip); all **9** isolated tests pass.

Publication evidence is in `artifacts/change10/authorized-v1/`:
`authorization.json`, `procedure.json`, `generation/predictions.json`,
`submission-vectors/`, `submissions/d-37d1febf1986-v1/`,
`submission-validation.json`, `authorized-clean-reproduction.json`,
`deployment-acceptance.json`, `publication-state.json`, and `report.md`.

## Executed commands

From the repository root:

```bash
uv run --frozen python -m unittest tests.test_representation_references -v
uv run --frozen python -m unittest tests.test_representation_config -v
uv run --frozen python -m unittest tests.test_representation_io -v
uv run --frozen python -m unittest tests.test_representation_population -v
uv run --frozen python scripts/representations.py prepare --config experiments/representations.json --run artifacts/change10/baseline-v1
uv run --frozen python scripts/representations.py replay-incumbent --config experiments/representations.json --run artifacts/change10/baseline-v1
uv lock --project runtimes/specter2
uv run --frozen python -m unittest tests.test_representation_exchange -v
uv run --frozen python scripts/representations.py restore-runtime --config experiments/representations.json --run artifacts/change10/runtime-v1
uv run --frozen python -m unittest tests.test_representation_assets -v
uv run --frozen python scripts/representations.py acquire-models --config experiments/representations.json --run artifacts/change10/assets-v1
uv run --frozen python -m unittest tests.test_representation_encoders -v
uv run --frozen python -m unittest tests.test_representation_vectors -v
uv run --frozen python scripts/representations.py prepare --config experiments/representations.json --run artifacts/change10/smoke-v1
uv run --frozen python scripts/representations.py preflight --config experiments/representations.json --run artifacts/change10/smoke-v1 --models artifacts/change10/assets-v1/models.json
uv run --frozen python -m unittest tests.test_representation_encoders tests.test_representation_preflight -v
uv run --frozen --project runtimes/specter2 python -m unittest tests.test_representation_encoders -v
uv run --frozen python -m unittest discover -s tests -t . -v
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/foundation.py verify-evaluator --seed 20261023 --cases 1000
openspec validate scientific-embedding-selection-ablation --strict --json
uv run --frozen python -m unittest tests.test_representation_retry tests.test_representation_preflight tests.test_representation_config -v
uv run --frozen python scripts/representations.py prepare-retry --config experiments/representations.json --run artifacts/change10/smoke-v2
uv run --frozen python scripts/representations.py preflight --config experiments/representations.json --run artifacts/change10/smoke-v2 --models artifacts/change10/assets-v1/models.json
uv run --frozen python -m unittest tests.test_representation_cache tests.test_representation_predictions tests.test_representation_selection tests.test_representation_comparison -v
uv run --frozen python scripts/representations.py prepare-development --config experiments/representations.json --run artifacts/change10/main-v1 --preflight artifacts/change10/smoke-v2/protocol.json --models artifacts/change10/assets-v1/models.json
uv run --frozen python scripts/representations.py encode --config experiments/representations.json --run artifacts/change10/main-v1 --candidate B
uv run --frozen python scripts/representations.py encode --config experiments/representations.json --run artifacts/change10/main-v1 --candidate C
uv run --frozen python scripts/representations.py encode --config experiments/representations.json --run artifacts/change10/main-v1 --candidate D
uv run --frozen python scripts/representations.py fit-inclusion --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py choose --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py compare --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python -m unittest tests.test_representation_guards -v
uv run --frozen python scripts/representations.py report --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python -m unittest tests.test_representation_classification -v
uv run --frozen python -m unittest tests.test_representation_geometry -v
uv run --frozen python -m unittest tests.test_representation_disagreements -v
uv run --frozen python scripts/representations.py diagnose --config experiments/representations.json --run artifacts/change10/main-v1
PYTHONPATH=src uv run --frozen python -m reading_priority.representation_inclusion.diagnostic_summary --run artifacts/change10/main-v1
uv run --frozen python -m unittest tests.test_representation_reproduction -v
uv run --frozen python scripts/representations.py reproduce --config experiments/representations.json --run artifacts/change10/main-v1 --workdir /tmp/opencode/change10-clean-v1
uv run --frozen python -m unittest tests.test_representation_qualification -v
uv run --frozen python scripts/representations.py qualify --config experiments/representations.json --run artifacts/change10/main-v1
PYTHONPATH=src uv run --frozen python -m reading_priority.representation_inclusion.qualification_report --run artifacts/change10/main-v1
uv run --frozen python -m unittest tests.test_representation_publication tests.test_representation_submission tests.test_representation_authorization -v
uv run --frozen python scripts/representations.py generate --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py validate-submission --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python -m unittest tests.test_representation_acceptance -v
uv run --frozen python scripts/representations_acceptance.py checks --run artifacts/change10/main-v1
PYTHONPATH=src uv run --frozen python -m reading_priority.representation_inclusion.technical_report --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py verify --config experiments/representations.json --run artifacts/change10/main-v1
uv run --frozen python scripts/representations.py authorize --config experiments/representations.json --scientific-run artifacts/change10/main-v1 --instruction "<explicit D/Qwen publication instruction>" --out experiments/representation-authorized.json
uv run --frozen python scripts/representations.py generate --config experiments/representations.json --run artifacts/change10/authorized-v1 --scientific-run artifacts/change10/main-v1 --authorization experiments/representation-authorized.json
uv run --frozen python scripts/representations.py validate-submission --config experiments/representations.json --run artifacts/change10/authorized-v1
uv run --frozen python reproduction/change10_authorized_clean.py --deployment-run artifacts/change10/authorized-v1 --workdir /tmp/opencode/change10-authorized-clean
uv run --frozen python scripts/representations.py report-deployment --config experiments/representations.json --run artifacts/change10/authorized-v1
```

The initial twenty focused tests missed the runtime composition issue. The
corrective full regression ran 505 tests successfully with one expected main-
environment skip; all five encoder tests pass in the isolated runtime, including
the real-composition case. A later preparation wiring correction was caught
before any retry artifact or inference and covered by an additional regression;
the resulting nine retry/preflight/config tests pass. Data verification and all
1,000 independent-reference evaluator cases pass. Final Change 10 engineering
checks subsequently ran 537 tests and all nine isolated tests successfully;
the original skip is covered by the isolated run.
`prepare` and saved-utility replay verify accepted references read-only.
Completed outputs are immutable; fresh audit execution requires a new namespace.

The isolated installation/import receipt records Adapters 1.3.0, Transformers
4.57.6, PyTorch 2.14.1+cpu, and the exact transitive closure. The root manifest
and lock remain SHA-256 `0395ede4abd2819510419b73da5fea1884e2f80e694d2575e29bd5bb424eb511`
and `c15cc2d40c7dd0dc7772abb0d2e9dbf68138af52270fa5bd5eb33f7685f64af9`.
All pinned model/tokenizer/card assets verified; their shared-base-aware payload
total is `1,655,391,341` bytes. Acquisition is not proof of extraction feasibility.

The orchestrator restored the isolated environment with
`uv sync --frozen --project runtimes/specter2`. Its worker manifests, exact command
arrays, exits, stdout/stderr, runtime package versions and source/lock hashes are
retained under `smoke-v2/runtime/` and `smoke-v2/execution/`. The actual encode
invocations included the commands below (C uses its corresponding request/result
paths). These are records of completed single-use execution, not permission to
rerun smoke or overwrite outputs:

```bash
runtimes/specter2/.venv/bin/python runtimes/specter2/worker.py --request artifacts/change10/smoke-v2/smoke/B/request.json --result artifacts/change10/smoke-v2/smoke/B/result.json --run artifacts/change10/smoke-v2
.venv/bin/python scripts/representation_worker.py --request artifacts/change10/smoke-v2/smoke/D/request.json --result artifacts/change10/smoke-v2/smoke/D/result.json --run artifacts/change10/smoke-v2
```

## Completion boundary

The tracked experiment implementation, the scientific-run refusal, and the later
explicitly authorized D publication are complete. One local challenger CSV was
generated, independently validated and clean-reproduced byte-for-byte. There is
no automatic archive, new model exploration, Kaggle access, protected-final
evaluation or incumbent replacement. The incumbent remains selected; review the
challenger before any upload decision.

## Historical evidence and authorization boundary

Changes 08/09 and their Public scores are historical context. The Change 09
user-reported Public score 0.66083 versus incumbent 0.66303 is not an independent
holdout and does not select a Change 10 candidate. Development holdouts overlap
and have historical selection exposure. No independent-observation significance
claim or assurance of higher Private performance follows from this experiment.

The saved authority finding records the existing Change 07 audited tuple,
policy-only permission and Change 09 changed-head permission. None authorizes a
changed encoder. Initial Change 10 authority was development-only and produced
the preserved refusal. A later explicit instruction supplied matching
changed-representation authority and produced one local D challenger. No prior
permission or corrective-preflight approval was treated as transferable. The
consumed final holdout and journal remain closed; execution ends at human review
without upload or automatic incumbent replacement.
