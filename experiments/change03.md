# Change 03 — Semantic representation and controlled ablation

## Accepted outcome — cache schema 2

**The cache defect is resolved. Main and clean-environment `verify` both report
`complete: true`.** Accepted outputs are in `artifacts/change03/cache-v2/`.
The old Change 03 outputs remain preserved in their original locations; the
2,431-file pre-fix inventory verifies unchanged bytes. Change 01/02's 232
registered data/configuration/manifest/evidence files also remain unchanged.
Final-holdout performance is **unmeasured**, Private is **unknown**, and no
test priorities, Kaggle submission or Change 04 work was performed.

### Domain → hypothesis → implementation

The target is one researcher's personalized reading preference, not scientific
quality. The predeclared question was whether frozen title embeddings or fixed
single-encoder lexical hybrids help under the established venue-shift-aware
development protocol. Five representations × three gain heads were compared on
the identical ten outer and thirty inner partitions. Learned lexical state and
all supervised heads remain fold-local; the fixed encoders never see assignment
labels. ICLP training rows are retained, while matched reporting reflects the
observable test venue mix. The protected final set is excluded throughout.

The substantive course methods are normalized-gain regression and a genuine
binary `Label>1` classifier. The grids, policies, thresholds, hybrid weights,
encoder settings and split memberships were not expanded or retuned during the
cache repair. Only the embedding/prediction cache schema fields changed 1→2;
the driver verifies equality of the remaining scientific configuration.

### Root cause and exact identity/invalidation design

Previously, shards had checksums, but `EmbeddingStore.identity` was only a hash
of extraction material (source/model/tokenizer/settings/software). Two valid
extractions with different vector bytes could therefore expose the same identity
to supervised caches. The failed reproducer used a difference of approximately
1e-7, inside the 1e-6 extraction comparison tolerance. This was a dependency-key
correctness defect, not a numerical tolerance or modeling problem.

`vector_payload_sha256(matrix, ids)` now hashes this unambiguous serialization:

1. UTF-8 domain `reading-priority-vector-payload-v1` followed by NUL.
2. The header length as an unsigned eight-byte **big-endian** integer.
3. Compact, sorted-key UTF-8 JSON (`ensure_ascii=False`, no NaN) containing
   `format`, logical `dtype` (`<f4` or `<f8`), exact two-dimensional `shape`,
   `order="C"`, and the exact **ordered string IDs**.
4. The vector values as C-order, **little-endian IEEE floating-point bytes**.

Only storage layout and byte order are canonicalized. Precision, shape, row
ordering, IDs and every value bit remain part of identity: there is no rounding,
renormalization, approximate equality or tolerance in hashing. The production
cache still requires finite unit-normalized 768-dimensional float32 vectors;
other shapes/dtypes fail validation. Explicit ID alignment can restore an
identical original row representation before hashing. A reordered representation
otherwise has a different digest. Per-shard archive SHA-256 remains a separate
transport/integrity check, independent of NPZ compression details.

The aggregate descriptor has format `reading-priority-embedding-content-v2`,
the canonical material SHA-256, the ordered exact-title fingerprint SHA-256,
and a fixed MPNet-then-BGE list of encoder names and canonical payload digests.
Its SHA-256 uses the project's canonical compact sorted-key ASCII-escaped JSON
serialization. The loader recomputes this descriptor from validated **actual
arrays**, compares it with the index, and exposes its digest as store identity.
The store owns immutable byte-backed arrays and returns detached descriptors,
preventing caller mutation after identity construction.

Supervised cache roots and every component carry both this identity and its
descriptor, along with source/lock/software/configuration/protocol/reference,
exact training labels/IDs, prediction IDs, representation and parameter identity.
The descriptor-to-digest chain is checked, and a changed embedding identity rejects
an existing root or in-memory fit boundary. Legacy schema-1 entries and stale or
corrupt payloads fail explicitly; no in-place upgrade or silent repair occurs.
`verify` independently reloads the vector files and validates the dependency
chain, referenced input hashes, model assets and report recomputation.

**Numerically close is not artifact-identical.** The 1e-6 extraction comparison
and 1e-12 same-vector utility/metric comparison tolerances were not changed.

### Changed files

The full change adds `scripts/semantic.py`, `scripts/semantic_acceptance.py`,
`embeddings.py`, `semantic.py`, `semantic_cli.py`, `semantic_io.py`,
`semantic_features.py`, `semantic_models.py`, `semantic_reporting.py`, the semantic
configuration, report and focused tests/fixtures. It narrowly extends
`selection.py`, pins compatible dependencies in `pyproject.toml`/`uv.lock`, and
updates README. The follow-up repair changes `embeddings.py`, `semantic.py`,
`semantic_cli.py`, `semantic_reporting.py`, `experiments/semantic.json`,
`tests/test_embeddings.py`, `tests/test_semantic.py`, `tests/test_semantic_cli.py`,
the acceptance driver and documentation. The canonical evaluator, original data,
classical models/configurations, partitions and earlier reports were not edited.

Accepted configuration SHA-256:
`e8fc48346e2fd40ce4cb4b7ef5ddd09d0f679667b34e171ee81bf05ea6a008b7`.
Production source fingerprint:
`ecb94bc3d274e25dd8589f1959252210cf9e6c71470e68ad2c1cd67638b2dd9b`.
Lock SHA-256 remains
`c15cc2d40c7dd0dc7772abb0d2e9dbf68138af52270fa5bd5eb33f7685f64af9`.
The source is an authorized uncommitted snapshot, identified by these hashes;
no new commit or archive is implied.

### Tests and fresh acceptance

- **160 unittests pass** in 168.002 seconds, including Change 01/02 and the
  canonical scorer. The seven added cases cover canonical dtype/shape/order/
  layout hashing, the 1e-7 reproducer and identical replay, immutable storage,
  stale/falsified manifests, dependency invalidation, tiny in-place corruption
  even after lower-level hashes are refreshed, and verify output protection.
- The initial affected subset passed 21 tests. The corrected standalone
  reproducer now gives different identities to the two close payloads and the
  same identity to byte-identical payloads (`cache-identity-fix.json`).
- Read-only preparation verifies 596 formatted test records; independent
  evaluator verification passes 1,000 cases at seed 20261023.
- A planned real interruption after ten complete supervised components leaves
  no completed result index. Resume preserves all ten units and performs only
  the remaining **2,032** fits. Each complete matrix uses **2,042** distinct
  supervised fits (eight identical control fits reused from a 2,050 logical
  maximum), 150 tuned cells and 50 controls.
- A separate full fresh fit on the original cached vectors matches all 200
  reporting cells, utilities, choices, masks, priorities and metrics exactly.
- A new temporary Git clone at `/tmp/opencode/change03-cache-v2-clean` was
  overlaid with the exact uncommitted implementation snapshot. No environment,
  Change 03 predictions or vector caches were copied. A fresh 45-package locked
  environment and checksum-verified local pinned model snapshots were restored.
  Subsequent preparation, extraction, fitting, both reports and verification
  succeeded with sockets and address lookup prohibited. Fresh vectors and all
  200 reported cells match exactly, with observed maximum differences **0**.
- Guarded replay patches fitting, feature fitting and encoding to raise. It
  reuses 2,042 components, performs **zero fits/encodes**, and reproduces stable
  result fields exactly. Extraction replay reuses 18 shards without changing
  any complete cache bytes.
- Ten proof receipts link actual commands, exits, log hashes, configuration and
  source identity. Both main and clean `acceptance.json` files are complete.
  Verification-command receipts are separate, so finalizing verification does
  not invalidate the command journal hash it certifies.

The identity/source/schema changes deliberately invalidate old cache keys, so
fresh versioned extraction and supervised runs were required to certify the
fixed implementation. **The original scores remain valid:** the original matrix
was fresh-fit, and `prior_results_comparison-proof.json` confirms exact vectors,
utilities, decisions and canonical scores against all 200 preserved old cells.
No old accepted artifact was overwritten to achieve this.

### Full representation × estimator results

Five overlapping holdouts per geometry; sample SD is descriptive. Q/R and selected
fractions are means. Complete per-split fields, SD/min/max for all six canonical
fields, chosen settings, policy tables and contrasts remain at full precision in
`comparison.json`. Delta is split-paired against saved multiclass/char.

#### Matched geometry (primary)

| Family | Q | R | Score ± sample SD | Selected | Paired score delta ± SD |
|---|---:|---:|---:|---:|---:|
| ridge/char | 0.452478 | 0.802224 | 0.577090 ± 0.019543 | 68.12% | -0.009041 ± 0.011916 |
| ridge/mpnet | 0.463055 | 0.775441 | 0.578304 ± 0.026511 | 65.10% | -0.007827 ± 0.019862 |
| ridge/bge | 0.465488 | 0.811390 | 0.591428 ± 0.015283 | 68.12% | +0.005297 ± 0.010848 |
| ridge/mpnet-char | 0.485259 | 0.753728 | 0.589597 ± 0.024047 | 61.07% | +0.003465 ± 0.016198 |
| ridge/bge-char | 0.480190 | 0.773001 | 0.591374 ± 0.022146 | 63.09% | +0.005243 ± 0.014410 |
| kernel-ridge/char | 0.457439 | 0.795939 | 0.580386 ± 0.015210 | 67.11% | -0.005746 ± 0.008202 |
| kernel-ridge/mpnet | 0.473207 | 0.764079 | 0.583889 ± 0.028783 | 63.09% | -0.002242 ± 0.022324 |
| kernel-ridge/bge | 0.468351 | 0.818357 | 0.595542 ± 0.019373 | 68.12% | +0.009411 ± 0.017776 |
| kernel-ridge/mpnet-char | 0.486681 | 0.754833 | 0.591148 ± 0.024741 | 61.07% | +0.005016 ± 0.016068 |
| kernel-ridge/bge-char | 0.480762 | 0.770745 | 0.591629 ± 0.021231 | 63.09% | +0.005498 ± 0.014085 |
| svr/char | 0.446849 | 0.815531 | 0.576559 ± 0.015974 | 70.13% | -0.009572 ± 0.006599 |
| svr/mpnet | 0.461662 | 0.799295 | 0.584741 ± 0.026943 | 67.11% | -0.001391 ± 0.018687 |
| svr/bge | 0.469632 | 0.799045 | 0.590488 ± 0.016398 | 67.11% | +0.004356 ± 0.010946 |
| svr/mpnet-char | 0.486570 | 0.758272 | 0.592682 ± 0.025985 | 61.07% | +0.006551 ± 0.017506 |
| svr/bge-char | 0.473463 | 0.774901 | 0.587312 ± 0.023979 | 64.09% | +0.001180 ± 0.016443 |
| control/char | 0.453786 | 0.825384 | 0.585348 ± 0.014392 | 70.13% | -0.000783 ± 0.004132 |
| control/mpnet | 0.450126 | 0.816703 | 0.580231 ± 0.025536 | 70.13% | -0.005901 ± 0.017604 |
| control/bge | 0.449506 | 0.819401 | 0.580416 ± 0.016746 | 70.13% | -0.005715 ± 0.008842 |
| control/mpnet-char | 0.457391 | 0.827065 | 0.588874 ± 0.019814 | 70.13% | +0.002743 ± 0.012052 |
| control/bge-char | 0.455778 | 0.830529 | 0.588390 ± 0.016684 | 70.13% | +0.002258 ± 0.010729 |

#### General geometry (diagnostic)

| Family | Q | R | Score ± sample SD | Selected | Paired score delta ± SD |
|---|---:|---:|---:|---:|---:|
| ridge/char | 0.522383 | 0.827678 | 0.638608 ± 0.030673 | 69.13% | -0.002244 ± 0.003239 |
| ridge/mpnet | 0.526659 | 0.800412 | 0.634547 ± 0.016287 | 66.11% | -0.006305 ± 0.018058 |
| ridge/bge | 0.526208 | 0.846395 | 0.648469 ± 0.028472 | 71.14% | +0.007617 ± 0.007034 |
| ridge/mpnet-char | 0.530992 | 0.843199 | 0.650702 ± 0.020292 | 69.13% | +0.009849 ± 0.014557 |
| ridge/bge-char | 0.534223 | 0.842021 | 0.653222 ± 0.027987 | 69.13% | +0.012369 ± 0.008727 |
| kernel-ridge/char | 0.528198 | 0.808056 | 0.637583 ± 0.025605 | 67.11% | -0.003269 ± 0.005072 |
| kernel-ridge/mpnet | 0.552807 | 0.809693 | 0.656202 ± 0.023134 | 65.10% | +0.015350 ± 0.009382 |
| kernel-ridge/bge | 0.547559 | 0.822554 | 0.655119 ± 0.026418 | 67.11% | +0.014266 ± 0.007607 |
| kernel-ridge/mpnet-char | 0.536971 | 0.831983 | 0.650446 ± 0.019243 | 68.12% | +0.009594 ± 0.011754 |
| kernel-ridge/bge-char | 0.535101 | 0.844253 | 0.654055 ± 0.026852 | 69.13% | +0.013203 ± 0.012386 |
| svr/char | 0.524086 | 0.818127 | 0.637731 ± 0.026105 | 68.12% | -0.003121 ± 0.005719 |
| svr/mpnet | 0.543972 | 0.811425 | 0.649710 ± 0.026399 | 66.11% | +0.008858 ± 0.008080 |
| svr/bge | 0.528132 | 0.843451 | 0.647518 ± 0.022736 | 71.14% | +0.006666 ± 0.008105 |
| svr/mpnet-char | 0.549668 | 0.819288 | 0.656528 ± 0.019224 | 65.10% | +0.015675 ± 0.011755 |
| svr/bge-char | 0.532046 | 0.850273 | 0.653484 ± 0.024919 | 70.13% | +0.012631 ± 0.012757 |
| control/char | 0.517659 | 0.831170 | 0.637517 ± 0.027054 | 70.13% | -0.003335 ± 0.006588 |
| control/mpnet | 0.520941 | 0.830323 | 0.639795 ± 0.020375 | 70.13% | -0.001058 ± 0.013361 |
| control/bge | 0.522976 | 0.839835 | 0.643904 ± 0.022974 | 70.13% | +0.003052 ± 0.007556 |
| control/mpnet-char | 0.527656 | 0.838684 | 0.647302 ± 0.020643 | 70.13% | +0.006450 ± 0.009734 |
| control/bge-char | 0.528188 | 0.846811 | 0.650003 ± 0.026152 | 70.13% | +0.009150 ± 0.006644 |

Controls hold Ridge alpha=10, inclusion C=1, keep fraction .70 and raw-gain
ordering fixed. Matched fixed-control deltas versus char are MPNet −0.005118
(SD .016903), BGE −0.004932 (.006889), MPNet-char +0.003526 (.010061), and BGE-char
+0.003041 (.008837). Hybrid-minus-single-encoder deltas are +0.008643 (.008391)
and +0.007974 (.002616). Thus a tuned KRR/BGE lead cannot be called a universal
representation-only gain. Tuned settings differ; controls identify only the
declared fixed operating point.

### Selection, ordering, LICS and high-value observations

The descriptive matched leader is `kernel-ridge/bge`, Q/R/score
**0.468351 / 0.818357 / 0.595542 ± 0.019373**. Its paired delta versus saved
multiclass/char is +0.009411 (sample SD .017776); the difference is within observed
variability. General score is .655119 ± .026418. The saved comparator remains
.586131 matched with post-outer-comparison selection bias; classical nested-winner
is separately .575704 ± .019205. Semantic inner-only nested-winner is
.589994 ± .023304 matched and .651605 ± .025316 general. These are reused,
overlapping development comparisons, not independent final estimates. The
external .65882 Public result is not reproduced or used for selection.

For KRR/BGE, matched same-fit all-selected scores .554016; selection adds
.041526 ± .008147. Ten shared random orders on its saved mask score .538421;
model ordering adds .057121 ± .004562. Recall and mask stay fixed under ordering.
These are conditional, nonadditive effects. Diagnostic top-50 recovery is 154/295
label-4/5 split appearances; it was never a tuning objective.

| Geometry/stratum | KRR/BGE | Frozen comparator | Denominator |
|---|---:|---:|---:|
| Matched rating-1 inclusions | 271 (188 unique) | 282 (203 unique) | 581 appearances |
| Matched label-4 recovery | 164 | 162 | 183 appearances |
| Matched label-5 recovery | 112 (82 unique) | 107 (80 unique) | 112 appearances |
| Matched label-4/5 recovery | 276 | 269 | 295 appearances |
| General rating-1 inclusions | 206 | 245 | 524 appearances |
| General label-4/5 recovery | 389 | 381 | 403 appearances |
| Matched LICS worthwhile recovery | 166 | 167 | 238 appearances |
| Matched LICS label-4/5 recovery | 54 | 50 | 63 appearances |
| Matched LICS rating-1 inclusions | 96 | 107 | 232 appearances |
| General LICS worthwhile recovery | 101 | 108 | 183 appearances |
| General LICS label-4/5 recovery | 27 | 25 | 36 appearances |
| General LICS rating-1 inclusions | 46 | 68 | 171 appearances |

Matched LICS rescues 30 positive appearances (22 unique) but loses 31 (24 unique).
It rescues nine high-value appearances (five unique), loses five (four unique),
avoids 43 rating-1 appearances and newly includes 32. General LICS rescues 20
positives and loses 27. This is mixed behavior, not uniformly improved LICS
coverage. Undefined zero-positive venue recalls remain null; whole-split
canonical R is unchanged. All rating-2/3/4/5 exclusions, venue denominators, ranks,
utilities and deterministic examples are persisted in `errors.json`.

Representative **development** errors: matched-2 ID `639`, “MTLearn: Extracting
Temporal Rules Using Datalog Rule Learners.”, is rating 1 but included at rank
12 (gain .685924, inclusion probability .897302). Matched-1 ID `2609`, “Symbolic
Time and Space Tradeoffs for Probabilistic Verification.”, is rating 1 but ranked
16. Matched-2 ID `1015`, “Methodology Design for Dynamic Test Method Generation
via Existing Module Tests.”, is rating 4 but excluded (gain .132779, probability
.571260); the comparator includes it at rank 52. ID `1154`, “Universal
Composability: A Comparison of Different Models.”, is rating 4 and excluded by
both methods. These are observations about this reader's labels, not judgments
of paper quality. Potential LICS/selection improvements are hypotheses for a
separately authorized change; no follow-up tuning was run here.

### Measured reproduction cost and commands

Linux x86_64 / CPython 3.12.3, pinned CPU float32 encoders and float64 supervised
heads, one numeric/PyTorch thread. RSS is process-lifetime Linux
`getrusage(RUSAGE_SELF).ru_maxrss` in KiB; accelerator memory is not applicable.

| Stage | Wall seconds (stage) | CPU seconds | Peak RSS KiB | Fits |
|---|---:|---:|---:|---:|
| Fresh extraction, 4,392 vectors | 141.761 | 141.463 | 1534456 | — |
| Main resumed matrix | 1231.649 | 1204.615 | 579516 | 2032 + 10 before interruption |
| Separate fresh-fit matrix | 1246.356 | 1218.800 | 583052 | 2042 |
| Clean fresh extraction | 145.220 | 144.655 | 1511692 | — |
| Clean fresh matrix | 1234.106 | 1206.941 | 576612 | 2042 |
| Guarded unchanged replay | 94.437 | 93.647 | 362992 | 0 |

Each compressed vector cache occupies 12,745,776 shard bytes, excluding its
index. Pinned model payloads total 877,717,137 bytes. Clean asset restoration
used verified local snapshots (3.991 seconds); fresh dependency restoration used
the package cache. These are not cold-network download measurements. Recorded
command wall times sum to 4,496.579 seconds, excluding orchestration between
commands and the final verification commands. Per-command exits/timings/log hashes
are in `execution-evidence.json`; both verification commands have separate receipts.

Verified core sequence (use a new namespace to repeat; existing completed paths
are intentionally retained):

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

`verify` additionally requires the executed acceptance receipts/proofs; it does
not infer reproduction from a successful training command. The actual offline
commands wrap `scripts/semantic.py` with `scripts/semantic_acceptance.py --run-dir
<namespace> offline -- ...`, prohibiting sockets and address lookup. The driver
also exposes verified `snapshot`, `blocker`, `freeze`, `record`, `clean`,
`fresh-fit`, `replay`, `proofs`, `certify` and `report-facts` actions. Exact argv,
working directories, ordering and exit codes for the complete run are preserved
in the command journal, including the intentional interruption and subsequent
resume. Clean reproduction ran the core sequence through verification.

### Conclusion and next-change recommendation

Cache schema 2 provides content-bound identity and safe invalidation without
changing model behavior. Preserve KRR/BGE as a development challenger and retain
the frozen classical benchmark pending independent evidence: the matched lead
is small relative to variability, fixed controls are mixed, and semantic inference
adds assets and runtime. A separate change could investigate the observed tradeoff
between high-value recovery and lower-rated LICS recall under a newly frozen
protocol. This report authorizes no such work. Final remains unmeasured, Private
unknown, and Change 03 stops at review/handoff.

## Historical implementation log

The sections below retain stage-local observations and then-current status text
from before acceptance. The accepted cache-v2 result above supersedes earlier
“pending” or “paused” statements; preserved old outputs were not rewritten.

## Frozen protocol

`experiments/semantic.json` declares five representations, three gain heads,
eleven gain parameter candidates per representation, a shared fixed-C inclusion
head, four policy families, and fifty fixed-control cells. The semantic path is
separate from the Change 02 runner. Commands become operational as their
implementation and verification are completed; CLI help alone does not establish
that an experiment command has run.

The primary classical comparator remains the saved `multiclass-logistic/char`
matched score **0.586131**. It was selected after outer development comparison
and has selection bias. The classical inner-selected `nested-winner` procedure
is distinct evidence (**0.575704** matched). The **0.65882 Public** score is an
external historical result, neither reproduced evidence nor a tuning target.

## Dependency restoration (task 1.2)

Preserved numerical versions with exact declarations: NumPy 2.5.4, SciPy 1.18.1,
pandas 3.1.0 and scikit-learn 1.9.1. Encoder runtime pins: Sentence Transformers
6.2.0, PyTorch 2.14.1 (resolved 2.14.1+cpu on Linux x86_64), Transformers 5.20.2,
tokenizers 0.23.3, huggingface-hub 2.3.0 and safetensors 0.8.0. PyTorch uses an
explicit CPU-only index; all other packages use PyPI. No numerical compatibility
change was required.

Verified commands (exit 0):

```bash
uv lock
uv sync --frozen
UV_PROJECT_ENVIRONMENT=/tmp/opencode/change03-dependency-env uv sync --frozen
uv run --frozen python -m unittest tests.test_semantic tests.test_semantic_cli -v
```

Fresh restoration created a new environment using CPython 3.12.3 and installed
45 packages. Direct imports of torch, sentence_transformers, transformers and
tokenizers succeeded. The six initial configuration/CLI tests passed. This is
dependency restoration evidence, not the later clean-checkout experiment replay.

All installed distribution versions in the verified Linux environment:

```json
{
  "Jinja2": "3.1.6", "MarkupSafe": "3.0.4", "PyYAML": "6.0.3",
  "Pygments": "2.21.0", "annotated-doc": "0.0.5", "anyio": "4.15.1",
  "click": "8.5.0", "cloudpickle": "3.1.2", "filelock": "4.2.4",
  "fsspec": "2026.9.0", "h11": "0.16.0", "hf-xet": "1.7.0",
  "httpcore2": "2.16.0", "httpx2": "2.16.0", "huggingface_hub": "2.3.0",
  "idna": "3.20", "joblib": "1.6.0", "markdown-it-py": "4.2.0",
  "mdurl": "0.1.2", "mpmath": "1.3.0", "narwhals": "2.27.1",
  "networkx": "3.7", "numpy": "2.5.4", "packaging": "26.3",
  "pandas": "3.1.0", "python-dateutil": "3.0.0", "regex": "2026.9.29",
  "rich": "15.0.0", "safetensors": "0.8.0", "scikit-learn": "1.9.1",
  "scipy": "1.18.1", "sentence-transformers": "6.2.0", "setuptools": "84.2.1",
  "shellingham": "1.5.4", "six": "1.17.0", "sympy": "1.14.0",
  "threadpoolctl": "3.7.0", "tokenizers": "0.23.3", "torch": "2.14.1+cpu",
  "tqdm": "4.70.1", "transformers": "5.20.2", "truststore": "0.10.5",
  "typer": "0.27.3", "typing_extensions": "4.16.0", "tzdata": "2026.5"
}
```

Dependency/API sources consulted during implementation: Context7
`/huggingface/sentence-transformers` installation documentation and
`/astral-sh/uv` PyTorch CPU index integration; release metadata from PyPI and
the explicit PyTorch CPU wheel index. Installed-release inference options will
also be checked when the encoder adapter is implemented.

## Historical protocol and reference preparation (tasks 1.3–1.5)

Implemented read-only replay under the original `classical.json`, hash-checked
before loading its saved inner manifest. Validated ten outer complements
(1,898/298), thirty inner complements (1,600/298), intact normalized-title groups,
the 2,196-paper development pool, reserved-final exclusion, and retained ICLP
training records in all forty boundaries. No new partition was written.

All ten saved multiclass/char decisions, ID-aligned predictions, masks/priorities,
same-fit policy metrics and canonical metrics reproduce exactly. Classical
nested-winner choices reproduce the original inner-only tie rule and their own
saved metrics. Mutated memberships, roles, priorities, policy identities, metrics
and reference checksums fail.

Verified (exit 0):

```bash
uv run --frozen python scripts/semantic.py prepare --config experiments/semantic.json --out artifacts/change03/references.json
uv run --frozen python -m unittest tests.test_semantic tests.test_semantic_cli -v
```

The 13 focused tests pass. `references.json` records checksums of the four dataset
inputs, both prior evidence trees (including prediction caches), both original
configurations/reports, and exact referenced files. The dispatcher writes only
new reference metadata and rejects reuse of an existing reference destination.
It protects historical paths, symlink/ancestor aliases and hardlinks, and failed
atomic publication preserves old bytes. Whole-change acceptance remains pending.

## Frozen assets and development extraction (tasks 2.1–2.5)

Added `embeddings.py` for native frozen CPU inference, exact title/ID lookup,
checksum-verified assets, atomic 256-record shards and cache-only vector reads.
Both pins were acquired successfully; upstream git blob/LFS SHA-256 metadata
matches every downloaded file. Apache-2.0 MPNet and MIT BGE attribution is in the
pinned cards; neither downloaded snapshot contains a standalone LICENSE file.
No standalone BGE license download is claimed. MPNet's `data_config.json` and
both complete model cards are preserved as upstream training provenance.

Sentence Transformers 6.2.0 exposes `get_embedding_dimension()` and represents
live pooling as `pooling_mode='mean'/'cls'`. These installed-release interfaces
were checked directly in addition to Context7 documentation. The native saved
older-format pooling configurations are checked independently. Actual loaded
tokenizers are `MPNetTokenizer` and `BertTokenizer`. Inference uses float32 CPU,
one intra-op/inter-op thread, seed 20261024, batch 32, explicit empty prompt,
native truncation 384/512, eager attention and L2 normalization.

Verified commands (exit 0):

```bash
uv run --frozen python scripts/semantic.py acquire-models --config experiments/semantic.json --model-dir artifacts/change03/model-assets --out artifacts/change03/models.json
uv run --frozen python scripts/semantic.py encode --config experiments/semantic.json --models artifacts/change03/models.json --out artifacts/change03/embeddings/index.json
uv run --frozen python -m unittest tests.test_embeddings tests.test_semantic tests.test_semantic_cli -v
```

The full real extraction also ran under a temporary bootstrap that patches
`socket.socket`, `socket.create_connection` and `socket.getaddrinfo` to raise.
The 2,196 development titles per encoder produced 18 validated shards, 4,392
vectors total. Deterministic checks on canonical development IDs `0,1,10`
produced shape 3×768 for each encoder; repeat max absolute difference was 0 for
both (required atol/rtol 1e-6). Maximum smoke-vector norm errors were 5.96e-8
(MPNet) and 0 (BGE); all cached rows pass 1e-5 norm tolerance. Offline replay and
the ordinary CLI replay reused all 18 shards with zero encodes. Twenty-two
focused tests pass, including synthetic interrupted extraction/resume.

Measured on Linux x86_64, CPython 3.12.3, canonical CPU profile:

| Stage | Wall seconds | CPU seconds | Process peak RSS (KiB) | Payload bytes |
|---|---:|---:|---:|---:|
| Model acquisition | 78.449225 | 4.075111 | 532172 | 877717137 |
| Real extraction including loading/smoke checks | 145.832581 | 145.504474 | 1526592 | 12745784 |

Throughput was 30.116727 encoded records/second, excluding protocol validation
and asset-fingerprint preparation. RSS is Linux `getrusage(RUSAGE_SELF).ru_maxrss`,
a process-lifetime high-water mark; stage measurements are not incremental RSS.
Accelerator memory is not applicable. Asset bytes count verified payloads;
cache bytes count NPZ shards, excluding index/Hub download metadata. Full values,
hardware/software/profile identities and checksums are saved in `models.json`
and `embeddings/index.json`. These are extraction observations, not preference
scores; source changes invalidate this intermediate cache as designed.

## Fold-local representations and supervised heads (tasks 3.1–3.5)

Added `semantic_features.py` and `semantic_models.py`. Character-only features
retain the exact Change 02 definition. One training-fitted character transformer
is shared across char and both fixed equal-weight, row-normalized sparse hybrids;
embedding-only matrices are normalized float64 copies of cached vectors. A zero
lexical validation row is permitted. Bare title/ID fixture objects verify that
authors, DOI, venue, year and length are not read as predictors.

Supervised settings checked against the installed scikit-learn 1.9.1 and its
versioned Context7 documentation:

| Head | Fixed estimator behavior | Inner grid |
|---|---|---|
| Ridge | lsqr, fitted intercept, tol 1e-6, max_iter 1000 | alpha 1/10/100 |
| Kernel Ridge | precomputed RBF, no fitted intercept/centering | alpha .1/1 × gamma .5/2 |
| SVR | precomputed RBF, epsilon .1, tol 1e-6, max_iter 100000, cache 256 MiB, shrinking | C 1/10 × gamma .5/2 |
| Inclusion Logistic Regression | newton-cg, L2 via l1_ratio=0, C=1, intercept, tol 1e-6, max_iter 1000, no class weighting/calibration | none |

RBF computes float64 distances from sparse/dense norms and dot products and only
densifies a bounded row×row Gram matrix (at most 1,898²). Tiny-matrix results agree
with an independent calculation; a 100,000-column fixture verifies that the
vocabulary matrix stays sparse. Regression targets are `(Label-1)/4`; finite raw
extrapolations are retained. Inclusion targets are `1[Label>1]`; the classifier
is reusable across gain heads with matching IDs, representation and training-label
fingerprint. One-class and nonconvergent fits fail rather than substitute a head.

This differs from the frozen multiclass comparator: probabilities are supplied
by a separately fitted binary model, not rating-probability sums. Kernel Ridge
has no intercept, unlike Ridge; comparisons across heads cannot isolate only
representation. All fifteen representation×head combinations run on bounded
fold-local fixtures. Verified command (exit 0):

```bash
uv run --frozen python -m unittest tests.test_semantic_features tests.test_semantic_models -v
```

## Semantic selection compatibility (tasks 4.1–4.4)

The policy registry additionally accepts explicit `semantic-ridge`,
`semantic-kernel-ridge` and `semantic-svr` dual-head bundles for `all`, `top-gain`,
`top-probability` and `top-blend`. The closed classical model/configuration
schemas are retained. Semantic bundle components must match exact prediction
IDs/order, representation and training fingerprint/IDs. Missing inclusion
probabilities or provenance fail rather than impersonate a multiclass model.

Semantic blending uses only alphas .25/.5/.75 and clips gains to [0,1] **only**
for blend selection. The optional bounded-gain mapping is validated by identity,
finiteness and bounds. Policy outputs record the transformation; reading order
always uses raw gain. Classical callers omit the mapping and preserve their
existing endpoint semantics. Semantic clipped blends make no endpoint-equivalence
claim. Eleven decimal-string keep fractions use exact ceiling counts and lexical
string-ID ties; encoded positive priorities remain unique even for negative gains.

Verified commands:

```bash
uv run --frozen python -m unittest tests.test_semantic_selection tests.test_selection tests.test_models tests.test_semantic_models -v
uv run --frozen python -m unittest tests.test_semantic.SemanticProtocolTests.test_all_saved_classical_policy_rows_replay_after_semantic_extension -v
```

Thirty focused model/selection tests pass. Historical replay checks all 150
classical primary rows against exact saved priorities/metrics, and all 500 saved
same-fit policy rows against canonical metrics. Repeated semantic policy execution
also passes with fitting and analytical label access patched to raise.

## Nested execution and supervised resume (tasks 5.1–5.6)

The additive `run` dispatcher now validates registered historical evidence and
loads complete frozen vector shards only. It has no encoder acquisition/inference
fallback. `--resume` (default) validates and reuses completed components;
`--fresh` requires a new cache destination. Source/lock/software/config/protocol/
reference/embedding identities bind a cache root. Each component additionally
binds exact ordered training labels/IDs, prediction IDs, representation and
parameters, with payload checksums. Invalid or partial units fail visibly;
missing units resume explicitly without replacing prior complete bytes.

Each outer's three inner boundaries share lexical fits and inclusion heads.
Full hyperparameter/policy surfaces select by mean canonical score, with the
predeclared 1e-12 tie rule. Every family's choices and semantic nested-winner are
copied/fingerprinted and persisted before outer fitting; policy-family comparisons
reuse the chosen gain settings. All masks/priorities are constructed before
outer truth is joined. A per-outer reporting-label perturbation changes reporting
metrics only. A raising reserved-label mapping completes a full synthetic outer
procedure; explicit reserved IDs/title groups fail before analytical access.
Diagnostic metadata joins use the same `development_records` boundary.

The dispatcher publishes a result index plus `representation-controls.json` and
`resources.json`. Scientific fields stay separate from volatile executed/reused
counts, wall/CPU time and Linux process-lifetime peak RSS. No pooled official
score, final/test/submission mode or downstream encoder call is exposed. All
write destinations are checked before execution, including supplied inputs and
symlink/hardlink/ancestor aliases. Failed atomic publication preserves previous
file bytes; interrupted fitting retains completed cache components for resume.

Verified synthetic execution (exit 0 for the test command; intentional interrupted
dispatcher call returns 1 inside the test):

```bash
uv run --frozen python -m unittest tests.test_semantic.SupervisedCacheTests tests.test_semantic.SemanticInnerTests -v
uv run --frozen python -m unittest tests.test_semantic_cli.SemanticCliTests.test_real_dispatcher_synthetic_interrupt_resume_and_zero_fit_replay tests.test_semantic_cli.SemanticCliTests.test_supplied_input_cache_and_output_aliases_fail_before_loading -v
```

The real dispatcher executes a synthetic ten-outer protocol (150 tuned/50 control
cells), resumes after an injected interruption, and reproduces stable outputs
with fits/encoding patched to raise. Synthetic scores are not semantic evidence.
Same-profile fresh supervised fixtures match exactly (stronger than required
1e-12 utility tolerance). A full real-encoder model comparison is still pending;
the earlier intermediate vector cache must be rebuilt into a fresh destination
after source changes before that run.

## Controlled comparison reports (tasks 6.1–6.5)

`semantic_reporting.py` validates every tuned/control cell, its split ID/role,
ID-aligned comparator and canonical metrics before building tables. Every family
must cover five matched and five general partitions. Tables retain all six
canonical fields and mean/sample SD/min/max, per-split choices and paired deltas.
Matched and general results remain separate; no pooled official score exists.

Controls use fixed Ridge alpha 10, inclusion C=1, top-gain keep .70 and same-fit
all-selected. Their predictors differ only by representation; identical chosen
Ridge fits are reused with prediction/embedding/training/settings fingerprints.
Controls stay outside the fifteen-family nested search. Each geometry includes
six fixed representation contrasts, eighteen explicitly qualified independently
tuned within-estimator contrasts, and twenty conditional same-fit selection effects.

`summarize` writes Markdown, a full-precision structured comparison and a separate
development-selected semantic recommendation. The structured report preserves
frozen comparator, classical nested-winner and semantic nested-winner identities.
The descriptive leader uses the frozen matched-mean tie rule; historical Public
scores do not participate. Selection bias and overlapping holdouts are explicit.
The run dispatcher already writes control/resource sidecars. Reports never fit
or encode. Full real-result summary commands will be promoted after execution.

Verified bounded-fixture command:

```bash
uv run --frozen python -m unittest tests.test_semantic_reporting -v
```

All five reporting tests pass, including real-dispatcher summary regeneration,
exact JSON/Markdown traceability and missing/misaligned/failed-cell rejection.

## Frozen error and ordering analysis (tasks 7.1–7.4)

`analyze-errors` regenerates `errors.json` from frozen outputs and guarded
development metadata/labels only. Every family, control and comparator has
rating-1 inclusion counts/rates, worthwhile false exclusions by labels 2–5,
label-4/5/combined recovery, venue selection and positive recall. Denominators
and undefined zero-positive strata are explicit; no canonical metric is changed.
Both geometries retain split-appearance and unique-paper counts separately.

LICS receives paired recovery/loss and rating-1-inclusion analysis with
deterministically sorted examples, utilities, choices, metadata and both ranks.
Representative all-venue false inclusions/exclusions are also saved. Examples
join through `development_records` and cannot include reserved/test records.

Ordering compares the model against ten shared seeded random orders on exactly
the same selected mask, while selection compares against same-fit all-selected.
R/mask remain invariant under ordering. Top-50 high-value recovery and selected
rank summaries are diagnostics only; conditional effects are not additive causal
contributions. Nothing in error reporting encodes, fits, retunes or expands search.

Verified command (bounded synthetic fixtures):

```bash
uv run --frozen python -m unittest tests.test_semantic_reporting -v
```

All ten tests pass, including byte-exact error-report regeneration and unchanged
source choices with fit/tune/encode patched to raise. These fixture observations
verify behavior; they are not real-model findings. Real LICS/high-value outcomes
and future hypotheses remain unmeasured until the full frozen matrix is run.

## Real execution and acceptance blocker (historical; resolved in cache-v2)

The complete existing/new suite passed **153 tests** (169.234 seconds in unittest;
171.063 seconds including process startup). Read-only preparation verifies all
596 formatted test records; the independent evaluator check passes 1,000 cases
at seed 20261023. The **232 registered historical files** remain byte-identical.
Exact command arrays, exits, timings and log checksums are recorded in
`artifacts/change03/execution-evidence.json`; earlier acceptance files were not
changed.

Resolved configuration was frozen before real outer reporting:

- Configuration SHA-256: `345d5c07387053e2b03d1747e60da47675b234fbdacbfb066ecb50e6f6814d45`.
- Source fingerprint: `fca7219f964af55465be7bf810e4522a41fb6b87fa286235dc6cf164fac5e48c`.
- Lock SHA-256: `c15cc2d40c7dd0dc7772abb0d2e9dbf68138af52270fa5bd5eb33f7685f64af9`.

Fresh offline vectors were written to `artifacts/change03/frozen-embeddings/`.
The full offline matrix completed with **150 tuned and 50 control cells**.
Actual supervised fits: 1,650 inner gain, 150 inner inclusion, 192 outer gain and
50 outer inclusion = **2,042**, including eight exact fixed-control fit reuses
against the 2,050 logical maximum. Lexical fits: 30 inner and 10 outer. There
were zero encoder calls during `run`. Measured runner wall/CPU time:
1,243.621196/1,215.836482 seconds; process peak RSS 574,688 KiB. The outer command
including preflight took 1,255.869 seconds. See `matrix-proof.json` and
`resources.json` for full precision and measurement methods.

Real `summarize` and `analyze-errors` completed offline, producing `comparison.md`,
`comparison.json`, `recommendation.json` and `errors.json`. The descriptive
matched leader is `kernel-ridge/bge`: Q/R/score
**0.468351 / 0.818357 / 0.595542 ± 0.019373**, selected fraction 0.681208.
Its paired score delta against the frozen comparator is +0.009411 (sample SD
0.017776). This reused, post-hoc development comparison does **not** establish a
scientific improvement; it remains subject to selection-bias and overlap
qualifications. No final/Private estimate or final model is selected.

A fresh temporary Git clone was created at `/tmp/opencode/change03-clean` and
overlaid with the exact authorized uncommitted source snapshot. No environment,
model assets or Change 03 outputs were copied. A fresh 45-package environment
and both pinned model snapshots were restored; subsequent prepare, extraction,
full matrix and both reports succeeded with sockets/address lookup prohibited.
The clean matrix command took 1,297.349 seconds. This execution is recorded, but
**clean reproduction acceptance is incomplete**: stable-field comparisons and
the final verification sequence have not been certified.

### Reproduced cache-identity defect

An additional acceptance check failed (exit 1), beyond the 153 passing unittest
cases. Two independently published, valid normalized vector caches with the
same source/model/tokenizer/settings/software material, but distinct float32
vector payloads, expose the **same `EmbeddingStore.identity`**. The reproducer's
maximum vector difference is 1.0000000116860974e-7, inside the predeclared 1e-6
extraction tolerance. Payload SHA-256 differs, yet the exposed identity is only
the material fingerprint. `prediction_identity` therefore cannot distinguish
those valid vector contents when deciding supervised-cache reuse.

The existing shard checksums do detect corruption of an existing indexed cache;
the defect concerns distinct valid extraction outputs sharing a supervised cache
identity. This fails task 5.4's exact embedding-cache binding contract, so that
checkbox was reopened. Evidence:

- `artifacts/change03/cache-identity-blocker.json`.
- Command receipt `cache-content-identity-check` and its failure log under
  `artifacts/change03/execution/`.
- Reproducer: `/tmp/opencode/change03-cache-identity-check.py`.

Implementation is paused per the apply guardrail. The proposed correction is to
include canonical vector-payload checksums in the identity exposed to supervised
caching, add a regression test for this case, and repeat affected acceptance
checks in explicit fresh destinations after the source fingerprint changes.
Existing complete artifacts are preserved. Fresh-fit/extraction/resume acceptance,
complete `verify`, final measured report/handoff and strict final review are not
marked complete. No exception to content-bound cache identity is accepted.
