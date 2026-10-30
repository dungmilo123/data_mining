| Historical evidence layer | Matched development score | Other observed evidence | Interpretation |
|---|---:|---|---|
| Change 08 frozen incumbent A | 0.595254 ± 0.017672 | General 0.659206 ± 0.026064; user-reported Public 0.66303 | Fixed-policy replay on reused, overlapping development partitions |
| Change 08 nested F / S / A selection policies | 0.592049 / 0.591604 / 0.593161 | No qualifier | Historical inner-selected procedures; not independent estimates |
| Change 09 nested RBF SVM D | 0.598497 | Matched paired delta +0.003243 | Inner-selected inclusion-head sensitivity |
| Change 09 fixed deployment D | 0.598618 | User-reported Public 0.66083 | Development-selected replay, not a new holdout |
| Change 10 fixed-head Qwen D | 0.600077 | General 0.661308; user-reported Public 0.65700 | Reused development; representation-only change |
| Change 10 nested selector | 0.600244 | General 0.661589 | Overlapping inner-selected representation sensitivity |
| Change 07 consumed confirmation, incumbent / fallback | — | 0.560914 / 0.566052 on the reserved 298 | Consumed confirmatory evidence; not a Change 11 selection input |

**Caveats.** Public values are user-reported external context. They do not identify hidden labels or membership and never enter Change 11 configuration, matching, tuning, or gates. Development partitions overlap and have historical selection exposure. Fixed deployment and nested streams are different evidence layers, not independent confirmations. Private performance is unknown.

Historical sources: `experiments/change08.md`, `experiments/change09.md`, `experiments/change10.md`, their accepted `main-v2`/`main-v1` comparison artifacts, and the already-published Change 07 confirmation summary in README. The Public observations are documented user feedback, not locally reproduced scores.

# Change 11 — Validation reliability and conditional priority

> **Historical scope.** The 135-fit cap, closed registry and
> "no additional confirmation" statement below were approved for this change
> only. They are not current attempt limits, not a closed candidate search and
> not competition rules. See `experiments/goal.md` for the active gate and
> search policy.

## Historical audit: observed facts and hypotheses

Observed: the small Change 09/10 development advantages did not preserve the same ordering in the three reported Public values. This does not prove worse generalization: the Public population is hidden, small, and different. Hypothesis: observable validation composition could be large relative to +0.003–+0.005 gains. A second hypothesis is that positive-only conditional gain contains ordering or selection information beyond unconditional gain. Neither hypothesis is a measured Change 11 result yet.

Reusable material is restricted to the accepted development BGE cache (2,196 rows; identity `7c82c81f…`), test-side rows of the accepted submission BGE cache (`4ee8db43…`), the forty Change 08 gain/native-logistic utility units, and the Change 01/02 membership manifests. The ten historical outer A units are reference evaluations. Their thirty inner units are authenticated for lineage, not reused to tune the new conditional grid. Historical Change 08–10 challengers are not retrained, avoiding a new model/head/representation search.

The reserved-final 298 IDs/title groups are excluded from analytical requests. The final-consumption journal (`fa5514aa…`) is already consumed; no additional confirmation is available. The incumbent CSV is `85c26d8b…`. Reference authentication checks these bytes without creating a new final evaluation.

## Approved protocol clarification

The user approved **135 predictive fits maximum**, with only `p` and `c` on inner boundaries. All new outer scoring follows the inner-only choice seal. The A-only reliability report precedes conditional outer results. Duplicate nested/deployment components can share an exact boundary/configuration cache. Diagnostic calibration-line estimation is reporting-only, never predictive calibration.

## Implemented foundation

`validation_reliability/references.py` authenticates the accepted references, exact populations, every historical unit, and all 2,196 overlapping vector rows at `atol=rtol=1e-6`. That tolerance verifies same-profile repeatability; cache identities remain exact-byte identities and phase sources are never substituted. `config.py`, `io.py`, `guards.py`, `protocol.py`, and `scripts/reliability.py` implement the closed registry, immutable namespaces, and stage seals. Executed scientific stages and measured results follow below.

Verified foundation commands:

```bash
uv run --frozen python -m unittest tests.test_reliability_references tests.test_reliability_config tests.test_reliability_guards -v
uv run --frozen python scripts/foundation.py verify-evaluator --seed 20261023 --cases 1000
uv run --frozen python -m unittest tests.test_metric -v
```

Initial foundation verification recorded six reference tests and five configuration/guard tests; the canonical scorer has ten focused tests and passes 1,000 independent-reference cases. Later repair regression coverage is included in the final 584-test result below. No alternative metric implementation is introduced.

## Executed label-blind audit and partition construction

Protocol `19cb27910e09ef7a55cc953820c739798cb7246ed84b8d7c85fd09b9ac2ffbf1` was sealed before outcomes, with an inventory of **25,395 protected historical files**. The shift audit covers exactly 2,196 development and 596 test papers. Two fresh-process executions produced the same shift identity `ff909a23944281514cc3a76f4f68b07af5a7d514fd1f73e27120257ef0ea7c2e`.

| Label-free domain diagnostic | Grouped OOF AUC |
|---|---:|
| Venue-only | 0.634368 |
| Metadata | 0.647201 |
| Metadata + 32 BGE components | 0.654137 |

The clipped, mean-one diagnostic density weights have ESS **1,459.32 / 2,196**. These values measure observable covariate shift, not `P(Label|X)`. Author tokens, title length, exact year, missingness, venue-year counts, semantic clusters, nearest support and domain-C sensitivity are preserved in `shift.json`; none becomes an additional predictive feature or training weight.

All **five outer and fifteen inner partitions** were constructed with the exact declared venue/year targets, with **no year-bucket merge**. Outer boundaries are exactly 1,898/298; inner boundaries exactly 1,600/298. Repeated-title groups remain intact, including cross-venue/year groups. Every available ICLP paper remains in the corresponding training complement.

The five outer validation populations have **1,490 appearances / 1,007 unique papers**, pairwise overlaps **58–65**, and **631 papers appearing exactly once**. All twenty selected-vs-test matching AUCs fall in the predeclared **strong** band (`<0.60`); the first outer AUC is 0.480845. Bands are descriptive, not qualification gates. Exact matching still cannot establish semantic or conditional-label equivalence. `matching.json` contains all 36 SMDs per partition, both domain comparisons, nearest support, target/achieved counts and overlap details.

The immutable freeze is `a410af22eaf67f50145b3ae8fbe0e8cd3cb428d8f80d2585847b3a793ea06341`. It binds the protocol, shift, generation plan, index, twenty manifests and matching diagnostics. Each manifest links to its matching-report entry. Three real-metadata integration tests verify exact geometry, byte-identical membership under reversed metadata order, no label lookup, and failure on changed metadata/source fingerprints. These are overlapping sensitivity partitions, **not independent holdouts**. Neither labels nor Public feedback revised any target, seed, weight, or membership.

Executed commands:

```bash
uv run --frozen python scripts/reliability.py prepare
uv run --frozen python scripts/reliability.py audit-shift
uv run --frozen python scripts/reliability.py audit-shift
uv run --frozen python scripts/reliability.py build-partitions
uv run --frozen python scripts/reliability.py audit-partitions
uv run --frozen python scripts/reliability.py freeze-partitions
uv run --frozen python -m unittest tests.test_reliability_protocol_integration -v
```

The commands use `artifacts/change11/main-v1/` and `partitions-v1/` by default. A fresh reproduction uses fresh namespaces; changing raw source bytes, metadata, weights, settings or source code invalidates a seal rather than regenerating it silently.

## Inner seal, then A-only reliability (before conditional outer evidence)

The 105 inner units (15 native logistic `p`, 90 positive-only KRR `c`) were freshly fitted. Inner-only B3 tuning selected deployment **alpha=1, gamma=1**, sealed as `e818fc34133ec79d2182b33e34693b80c97814632584b509700fdd1e96121d58` before new outer scoring. No inner `g` fit ran.

| A-only geometry | Mean score | Sample SD | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Test-aware | 0.613586 | 0.017462 | 0.594083 | 0.635695 |
| Historical matched reference | 0.595254 | 0.017672 | 0.576445 | 0.623832 |
| Historical general reference | 0.659206 | 0.026064 | 0.612933 | 0.674066 |

These are fifteen overlapping population sensitivities, not a pooled official estimate or independent confirmations. Historical +0.003–+0.005 differences are smaller than A's observed test-aware composition SD (0.017462); this contextual comparison alone is **not** a test of a paired challenger effect. A-only model-ranking consistency is undefined because there is only one model. The later paired analysis reports Kendall/mode stability across A/B1/B2/B3.

Representative **test-aware-0** A diagnostics (`reliability.json`, first partition): Q=0.484517, R=0.822917, score=0.609923, 209 selected, 158/192 worthwhile recovered. There are **51 rating-1 inclusions**; excluded ratings 2/3/4/5 are **21/9/4/0**. High-value recall is **63/67 = 0.940299**. CAV worthwhile recall is 57/69 (0.826087), LICS 30/49 (0.612245), KR 57/60 (0.95), and LPNMR 14/14. These are rates conditional on the global mask, not separate competition scores. Semantic cluster 1 recovers 19/31 worthwhile papers, while clusters 2 and 3 recover 15/15 and 32/32; small strata must not be overinterpreted. All venue, cluster and density-support-tercile rates, rating-wise errors, undefined-denominator reasons, Q/R/score dispersion and leave-one-partition-out summaries are preserved for every partition in the JSON.

The optional 596-paper simulation is **omitted**, with `simulation-omission.json` recording the observed 0.017462 spread and the reduced-training-size confound. The primary 298-paper study already measures composition sensitivity without changing training geometry. The decision does not affect qualification.

```bash
uv run --frozen python scripts/reliability.py fit-conditional
uv run --frozen python scripts/reliability.py tune-conditional
uv run --frozen python scripts/reliability.py reliability
```

This section was written after the A-only study and before computing conditional outer results. It cannot revise the sealed deployment configuration, grid, partitions, or gates.

## First attempt: conditional comparison and preserved portability blocker

The sealed alpha=1/gamma=1 deployment stream produced negative primary test-aware deltas:

| Variant | Purpose | Mean paired test-aware score delta |
|---|---|---:|
| B1 | Ordering only, exact A mask | -0.001496334 |
| B2 | Selection only, raw-g order | -0.003335666 |
| B3 | Combined | -0.004822136 |

There were **133 unique predictive fits**, within the 135-fit cap; identical nested/deployment components were shared. All 15 outer partitions and the five nested sensitivity partitions are saved in `comparison.json` and `predictions/index.json`. Diagnostics completed for all fifteen primary partitions with zero additional predictive fits/encodes, including calibration, ordering, error strata, nondeployable oracles and the 2,000-replicate paired grouped bootstrap.

```bash
uv run --frozen python scripts/reliability.py compare
uv run --frozen python scripts/reliability.py diagnose
uv run --frozen python scripts/reliability.py reproduce --workdir /tmp/opencode/change11-clean-v1
```

**The first attempt paused at the strict clean-reproduction check.** All child stages completed in a fresh relocated locked environment, including fresh predictive fits and interruption/resume. The reported domain AUCs, ESS, A-only scores, conditional deltas, and projected qualification/decision matched. Committed partition/model bytes survived both interruptions. However, exact artifact comparison failed, so that attempt published no clean acceptance, qualification or final recommendation.

The read-only reference diff pinpoints a portability defect: after normalizing checkout paths, the Change 11 bridge retains the legacy bridge's identity computed **before** normalization. The normalized reference receipts differ only in that legacy identity and their downstream receipt identity. Those differences propagate into protocol, freeze and component material hashes. Main and clean source/software/configuration/preservation identities match. This is not evidence of a changed model or permission to weaken cache-identity checks.

Failure evidence is preserved at `artifacts/change11/main-v1/clean-reproduction-failure.json`, with actual command arrays, exits, logs and checksums in `reproduction/`; the clean snapshot is `/tmp/opencode/change11-clean-v1/`. A later explicit user instruction authorized canonicalizing the imported receipt before deriving its Change 11 identity, a relocation regression test, and a fresh rerun. No failed artifact was overwritten.

Full integration checks completed successfully: **576 tests, one skip, no failures** (502.018 seconds), data preparation verification, and all 1,000 evaluator-reference cases. Exact commands/log hashes are in `checks/index.json`. A post-run read-only preservation check confirms all **25,395** protected files unchanged, identity `cf87c9ede8518f787f5cfb58a2a1a5f1d251f8ffd9939cf57a3e3d1530bb5a38`.

No CSV, Kaggle action, final-holdout reopening, incumbent replacement or automatic follow-up was performed. Private performance is unknown. The later authorized repairs and accepted run below complete the work that remained at this pause.

## Authorized repairs and accepted main-v3 run

The path-canonicalization repair produced `main-v2` / `partitions-v2`. Its fresh clean replay matched 170 scientific artifacts and the full report exactly, with 583 tests (one skip) passing. Final acceptance then exposed a second **representation-only** defect: the native receipt contained tuple-valued title fingerprints while persisted JSON contained lists. Native equality was false even though both serialized SHA-256 values were exactly `9728e9e450d624a7ca4b00b89f8cb8030bed1deb990281e6d7ed0d533f4c184c`. The checker correctly withheld acceptance rather than accepting an exception.

The user explicitly approved JSON-native normalization and a fresh rerun. The bridge now authenticates the original legacy identity, canonicalizes checkout paths and JSON containers, then derives its portable envelope identity. All accepted asset/component identities stay unchanged. Regression tests cover relocation, immutability, exact payload hashes, JSON round-trip equality, and rejection of tampered inputs. A non-publishing acceptance preflight exercises the preserved v2 fixture with publication mocked; it cannot certify or modify that old run.

The final namespaces are **`artifacts/change11/main-v3/`** and **`artifacts/change11/partitions-v3/`**. Both earlier attempts are preserved under independent checksum inventories (`repair-v2/prior-evidence.json`: 199 files; `repair-v3/prior-evidence.json`: 406 files, including both attempts and the earlier inventory).

| Accepted identity | Value |
|---|---|
| Scientific configuration SHA-256, unchanged across all attempts | `616eb5c5b93b6f56f0430731da56586b421e8ce44f01a23b23f4cab5af83c53b` |
| Protocol | `9e782251ca46db542c8c889a339224791ab5b9bf54e538db6dd9a8704c3a71fa` |
| Source-content identity | `6007d92cb7d57ed4a9abfaaeb4c873fbc2332b5dd11aa569a87f2ae61b251049` |
| Partition freeze | `5a979080d346a62d35a4fe71d2dcef98eac7f6870d518d77d4a21c161f5bd517` |
| Inner choices | `aa6efd695f124f3ac8ff1f0e07b24a94b6985fcfb54a8e156c3f426bcb07b4fc` |
| Report SHA-256 | `d8050929c09783167a0b98d045216c6b371e2ff09c6345b0fda4aa03512eccec` |
| Acceptance identity | `5a9919d490173921454a61b910a1b74fe0bf9dd92110eac763ea6fd6748b37ef` |

The source identity describes the exact working-tree bytes, not a newly created Git commit. Runtime is Python 3.12.3 with the root frozen dependency lock and one numerical thread. Original data, accepted BGE vectors, title groups, seeds, year targets, conditional grid, policy, budget and gates were unchanged throughout the repairs. Fresh runs reproduce the same memberships and scientific results; new envelope/source identities explain the different artifact hashes.

### Final qualification and conditional interpretation

**Sole outcome: `retain-incumbent`, variant A; zero eligible challengers.** Every test-aware challenger improves only 1/5 partitions, below the required 4/5, and has a negative paired mean instead of the required +0.008.

| Geometry | Variant | Q | R | Score | Paired delta vs A |
|---|---|---:|---:|---:|---:|
| Test-aware | A | 0.484751 | 0.836617 | 0.613586 | — |
| Test-aware | B1 | 0.482922 | 0.836617 | 0.612090 | -0.001496 |
| Test-aware | B2 | 0.482370 | 0.831365 | 0.610251 | -0.003336 |
| Test-aware | B3 | 0.480545 | 0.831365 | 0.608764 | -0.004822 |
| Matched reference | A | 0.462680 | 0.834750 | 0.595254 | — |
| Matched | B1 | 0.460119 | 0.834750 | 0.593128 | -0.002125 |
| Matched | B2 | 0.459914 | 0.825837 | 0.590715 | -0.004539 |
| Matched | B3 | 0.457423 | 0.825837 | 0.588653 | -0.006600 |
| General reference | A | 0.537172 | 0.854997 | 0.659206 | — |
| General | B1 | 0.534551 | 0.854997 | 0.657222 | -0.001983 |
| General | B2 | 0.534118 | 0.850087 | 0.655373 | -0.003832 |
| General | B3 | 0.531373 | 0.850087 | 0.653295 | -0.005911 |

The test-aware paired SDs are B1 `0.001691`, B2 `0.004416`, B3 `0.005765`; medians are `-0.001051 / -0.004325 / -0.005371`. B3's worst loss is `-0.014933` in a matched partition. B2/B3 also breach the matched/general mean safeguards. The per-outer nested sensitivity stream is negative too: B1 `-0.002027`, B2 `-0.004379`, B3 `-0.006383` test-aware mean deltas; it is nonqualifying.

**Predictive signal is not the same as policy value.** On test-aware positives, raw c has mean Spearman `0.573109`, slightly above unconditional g `0.554558`. But the prescribed two-part e falls to `0.539494`; its all-paper MAE is `0.216137` versus g `0.207357`, and distinct-label pair accuracy is `0.756075` versus g `0.766481`. Conditional c MAE `0.170024` is measured only on positives and is not directly comparable with those all-paper MAEs. This does not show that c contains no information; it shows that this fixed two-part policy does not improve the exact objective.

**Ordering-only:** B1 keeps every A selection error and R value unchanged but loses Q, so conditional ordering does not help. Fixed-mask B1/A rank Spearman is `0.938800`. **Selection-only:** B2 changes an average 7.2 papers per primary partition (mean mask Jaccard `0.933451`) and loses both Q and R. B2/B3 rating-1 inclusions rise from 267 to 272 appearances; rating-4 exclusions rise from 15 to 20. High-value recall drops from `0.954418` to `0.939264`. Counts are appearances across overlapping partitions, not unique papers.

**Venue/support effects:** test-aware CAV high-value recall falls from `0.939752` to `0.898913`, breaching the +0.02 high-value-exclusion safeguard. LICS worthwhile recall rises from `0.668351` to `0.675922`, but its high-value recall falls from `0.891818` to `0.875152`. Mid-support worthwhile recall drops `0.848993→0.832198`; high-support high-value recall drops `0.977182→0.959769`. Cluster 0 high-value recall falls `0.984615→0.912564`. These are descriptive strata conditional on global masks; sparse-region rates are not independent scores. The complete counts, denominators, reasons and residuals are saved in comparison/diagnostics JSON.

The p head is shared: its test-aware AUC/log loss/Brier/ECE are `0.759929 / 0.564706 / 0.191794 / 0.070334`; no predictive recalibration is performed. Deterministic example exclusions in test-aware-0 include 1154 and 1878 (rating 4) for both A/B3, with B3 additionally excluding 1942 (rating 4). Oracle order on A's mask averages `0.633597`, while oracle selection on fixed g order averages `0.735326`: these are nondeployable, conditional, nonadditive bounds, never qualification evidence.

### What validation adds, and what remains unknown

The test-aware construction adds a controlled, label-blind view of population sensitivity: older venue-specific year mass and semantic density are matched without changing training sizes or discarding ICLP. Domain separability decreases under the selected populations, but this is not independent confirmation or proof of equal `P(Label|X)`. Development/test mean year is `2020.887067 / 2020.134228`; test author-token overlap with development is `0.894295`. Mean distinct-title nearest distance is `0.156902` within development versus `0.164458` test-to-development; 10.91% of test papers exceed the development p90 support distance. Density median/p90/p99/max is `0.923736 / 1.942997 / 3.152811 / 3.152821` with about 1% clipped.

The +0.003–+0.005 historical gains are small relative to A's 0.017462 composition SD, but that fact is not a paired significance test and cannot establish a Private confidence interval. Cross-partition mean Kendall tau is `0.314286`; the mode A > B1 > B2 > B3 occurs in 8/15 populations. Paired bootstrap sets average about 188 distinct papers per replicate and retain the original priority vector; percentile intervals are within-partition composition diagnostics only. The optional 596 simulation remains omitted with its explicit reason. No threshold, seed, weight, partition or representation is revised from any of these observations. Added conditional-model complexity is not justified. **Private performance is unknown.**

### Final verification, preservation and exact commands

`main-v3/acceptance.json` is complete and state is **`awaiting-human-review`**. All **584 tests** complete with one skip and no failures (534.043 seconds); data preparation and 1,000 independent-reference metric cases pass. Strict OpenSpec validation passes with no issues. Logs and exact command arrays are in `checks/index.json`, `execution/`, and `clean-reproduction.json`.

Clean reproduction at `/tmp/opencode/change11-clean-v3` restores a fresh locked environment, recomputes every partition and freshly fits every new component, reusing only authenticated historical scientific inputs. It copies no Change 11 partition/prediction/decision cache. All **170 compared scientific artifacts are byte-identical**, and the full report has the same SHA-256. Partition interruption preserves one committed file then runs 19 missing partitions; model interruption preserves one unit then runs 104 missing inner components. Reports replay with zero predictive fits and encodes.

Each complete main/clean run makes **133 unique predictive fits**, within 135. The accepted pair therefore makes 266. The two preserved earlier main/clean pairs each made 266 too: **798 recorded predictive fits across all six executions**, all repetitions of the same closed procedure, with zero encoder runs and no grid/search expansion. This repetition is engineering repair/reproduction, not additional validation evidence.

All **25,395 original/accepted historical files**, incumbent CSV `85c26d8b…`, and final journal `fa5514aa…` pass preservation verification. The additional 406-file inventory protects earlier Change 11 attempts; their files and failed receipts remain intact. No CSV, Kaggle action, final-holdout reopening, automatic incumbent replacement or automatic Change 12 occurs.

The following records the accepted immutable namespaces; use new names for fresh replay, after restoring the registered original data and Change 01–10 reference bundle:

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
uv run --frozen python scripts/reliability.py report --run "$RUN" --partitions "$PARTITIONS"
uv run --frozen python scripts/reliability.py verify --run "$RUN" --partitions "$PARTITIONS"
```

Actual integration commands (retained by the checks helper):

```bash
uv run --frozen python -m unittest discover -s tests -t . -v
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/foundation.py verify-evaluator --seed 20261023 --cases 1000
openspec validate validation-reliability-and-conditional-priority --strict --json
```

The technical report is `artifacts/change11/main-v3/report.md`; the recommendation, qualification, acceptance and clean proof are adjacent. Stop at human review with the existing incumbent retained.
