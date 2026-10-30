# Goal lessons — offline model search (2026-10-28)

Read this before starting a new offline-search goal on this dataset. Everything
below was measured on this repository's fixed protocol (see `goal.md`); numbers
are paired means on identical splits, not independent observations. The
headings and findings are **evidence and prior art, not retry bans**: a new
hypothesis with a controlled ablation may revisit any of them.

Reported outcome: the deployed CSV scored **0.66989** on Kaggle (user-reported,
Public; recorded 2026-10-28). The sealed Change 07 incumbent scored 0.66303.
The offline confirmation mean for the deployed recipe was 0.63390. These are
different evaluation populations; their observed gap of ~0.036 does **not**
establish a stable offline/Public offset or predict Private performance.

Source hierarchy used in this file: (1) competition provisions as recorded in
`README.md`/`AGENTS.md` (the intended saved sources; `experiments/change01.md:3-5`
records that the live competition page was not independently verified);
(2) current user requirements; (3) historical experiment choices. Where official
wording is incomplete, this file marks the point unverified rather than
asserting permission or prohibition.

## What worked historically (reusable starting points, not requirements)

| Change | Effect on the offline protocol |
|---|---|
| Sum of semantic kernels: BGE title (g=4) + Qwen3-Embedding-0.6B title (g=4) + SPECTER2 title (g=4) | single-representation → +0.012 |
| Adding character TF-IDF (0.5) and venue/year (0.3) kernels | +0.002 |
| Kernel ridge alpha=1 for gain plus kernel logistic C=1 for `P(Label>1)` | baseline head |
| Fine-tuned BGE title encoder blended 0.75 with the frozen heads | +0.006 over the frozen ensemble |
| Nested (inner-fold) choice of blend weight, epoch and top-fraction | +0.001–0.004, removes hand tuning |

## What did not work in the historical runs (evidence, not a retry ban)

- Kernel bandwidth 2 → 4 (+0.0016) and alpha 0.3 → 1.0: flat surface in the
  tested setup.
- 5× bootstrap bagging of the kernel ridge: −0.0025.
- SVR epsilon-insensitive gain head: −0.0024. Histogram-GBM on PCA-32 views: −0.011.
- Author-token cosine kernel: +0.0001 (noise).
- Dropping the `iclp`-only training rows: no gain.
- **Abstracts**: SPECTER2 title+abstract block −0.0043 vs title-only; fine-tuning
  on title+abstract −0.0046 vs title-only. Only ~47% of supplied papers have a
  usable abstract. This only tests that recipe under that snapshot's coverage
  and quality; it does not show abstracts are useless. Improved coverage/source
  quality, new conditioning or a new architecture are valid new hypotheses.
- Fine-tune recipes: freeze-10/lr-1e-5 0.575; lr-2e-5/8-epochs 0.598; merged
  title+abstract fine-tunes +0.0003. The 3e-5/6-epoch/title recipe was the local
  optimum among those tried.
- Policy-only tuning: best possible threshold along the incumbent order adds
  +0.009 (oracle) and +0.0037 in a nested run; ordering oracle on the same mask
  adds +0.023. This was ordering-on-a-fixed-mask; see the round-2 correction.
- **Round 2 correction**: with the deployed blend, oracle ordering on the fixed
  mask adds +0.021, but a perfect `Label>1` mask with the current ordering adds
  **+0.114**. Inclusion quality (AUC of `P(Label>1)`) carries more of the
  headroom than ordering alone. Ordering-only heads are weak evidence, not a
  closed direction.
- Round 2 (2026-10-28, see `goal-round2.md`): none of the following beat the
  frozen kernel on the 20-split selection protocol — adding BGE-large/E5-large
  title kernels (−0.0025 for the full sum), cumulative-ordinal inclusion head
  (+0.004 AUC, flat score), supervised word+char TF-IDF logistic (AUC 0.762),
  k-means topic priors (AUC 0.740), author/venue-year target encoding (AUC
  0.63/0.61), Semantic Scholar citations/TLDR (AUC ≈0.50), venue-specific
  inclusion models (AUC 0.777), pairwise kernel ranker (ρ 0.455), rank-target
  KRR (score 0.6136), abstracts on covered rows (AUC −0.010). The tried content
  heads were near AUC ≈ 0.80 / ρ ≈ 0.63; this is not an irreducible ceiling.
- One simulation associated the 0.66 offline score with AUC ≈ 0.88 and
  ρ ≈ 0.78 under its assumptions. Those are scenario-specific, not necessary
  gate conditions.

## Protocol notes (current requirements)

- Keep the user-requested 0.66 offline gate on the same 20 fixed splits; never
  calibrate it with Public feedback and never lower it to fit a candidate.
- Twenty splits drawn from one 2,494-row population overlap. Seeds 62–81 were
  frozen before the historical deployment, but they have since been viewed and
  different seeds do not create disjoint paper populations or independent
  observations. A new final candidate must be frozen before confirmation and
  reported with broader venue generalization.
- Only paired differences on identical splits are interpretable; the split-draw
  effect alone moved the incumbent mean from 0.60348 to 0.61589. Paired
  bootstrap/t intervals are descriptive for overlapping resamples, not proof of
  independent significance.
- Selection20 may develop and tune model hypotheses, including inner-learned
  thresholds, selection fraction and ordering. Log every scored attempt and
  disclose cumulative adaptive exposure; a policy chosen on the 20 evaluation
  folds is leakage.
- Small pilots may screen a hypothesis but are not gate evidence.
- No architecture/encoder/loss/head/ensemble/policy lock: historical choices
  are evidence and defaults. Historical attempt caps and closed registries are
  not current limits.
- Current user requirements: no hidden ratings, Public/Private recovery,
  leaderboard label inference, manual test answers or solution exchange; no
  held-out labels for a fold's own model/features/epoch/threshold; preserve
  normalized-title grouping, the exact metric and original data; submission
  contains all 596 test IDs exactly once, with finite nonnegative priorities;
  record provenance, license, revision, checksum, seed and commands; no automatic Kaggle upload.
- One heavy job at a time under the finite systemd cgroup
  (`MemoryMax=6G`, no swap, `CPUQuota=200%`, `TasksMax=32`) and the GPU cap.
- No external LLM rating/pseudo-label/prediction pipeline. Explicit exception:
  published OpenAlex Topics/Keywords metadata may be used. Local pretrained
  embedding/fine-tuning runs are not external LLM prediction.
- `artifacts/` is git-ignored, so the deployed CSV must be identified by hash:
  `8e2d80024f60545d30e40c20582b2ead83348f9be07e92a491af90da9e8ad118`
  (596 rows, 393 positive priorities). It reproduces byte-identically from a
  clean checkout plus the authenticated Change 10 assets.

## Official wording and transductive scope

- `README.md` and `AGENTS.md` are the intended saved sources for competition
  provisions. `experiments/change01.md:3-5` records that the live competition
  page was not independently verified, so the complete official wording is not
  available here.
- The old all-preprocessing-inside-train rule is a user/prior inductive policy,
  not a proven competition ban. Existing inductive implementation remains the
  current default.
- Transductive/unsupervised use of visible test metadata is permitted by the
  current user only where official rules do not prohibit it. It requires a
  declared local query-pool simulation and no pool labels. Because the official
  wording is unresolved here, do not infer approval from silence; mark the
  point unverified and neither assert permission nor prohibition.
- `README.md` ("Course deliverables and integrity") records the disclosure
  requirement for unsupervised use of visible test metadata; `AGENTS.md`
  ("Conditional transductive/unsupervised use") states the same condition. Any
  such use must be disclosed.

## Cost notes (RTX 4060 Laptop, 8 GiB; CPU-only main lock)

- 20-fold title fine-tune, 6 epochs: ~13 min GPU; deploy fine-tune 4 epochs: ~27 s.
- Kernel-ridge evaluation, 20 splits, 1 block: ~1 min; 5 blocks: ~2 min.
- GBM candidate: ~6 min. Full 613-test suite: ~11 min (run once, not per edit).
- **2026-10-29 OOM fix:** the SPECTER loader in `goal/runner.py` previously
  evaluated `cached['vectors']` once per paper. Each NPZ access materialized the
  entire array, and retained row views kept those allocations alive. Read the
  matrix once, then index it. A bounded pre-fix probe was OOM-killed at 6 GiB
  during bundle loading; after the fix, the same probe completed bundle loading,
  PCA and 298-paper TabICLv2 inference in 4.0 s, with process peak RSS 1.41 GiB.
- Schedule only one compute job at a time in a separate `systemd-run --user`
  service with `MemoryMax=6G`, `MemorySwapMax=0`, `CPUQuota=200%`,
  `TasksMax=32`, `RuntimeMaxSec` and `TimeoutStopSec=5`. A client timeout alone
  does not stop a systemd service. Keep fold-level caches and bound output.

## Reusable assets and commands

- `artifacts/goal/splits.json` (selection, digest `b72343ca…`) and
  `artifacts/goal/confirmation-splits.json` (digest `c4fe5c92…`).
- Cached vectors: `artifacts/goal/embeddings/{bge-titles,bge-all,specter-title,specter-full}.npz`;
  Qwen vectors from `artifacts/change10/authorized-v1/submission-vectors`.
- `uv run --frozen python scripts/goal.py {manifest,evaluate,compare,gate,nested-blend,blend-predictions,finetune,encode-specter,write-submission,validate-submission}`.

## Continued search (2026-10-29; active)

The user explicitly retained the **0.66 offline target**. The previous plateau
does not establish an irreducible label-noise ceiling, and the simulated AUC
requirements above are scenario-specific, not necessary conditions for the gate.
A single reported Public score also does not identify a stable offline/Public
calibration offset.

`artifacts/goal3/attempt-ledger.json` is the artifact-backed ledger for the
renewed search: 20 distinct fixed-20 configurations plus 23 pilot/smoke
configurations, each with artifact, candidate, fold count and mean. These are
minimum configuration counts, not lifetime command counts or independent
trials. Control/export-only replays, infrastructure smokes, failed runs and
citation/ID diagnostics are additional exposure not fully counted. Historical
logs separately record 24 first-round and 12 round-2 variants; do not sum those
as unique families. There is no attempt cap; append new scored configurations
to the ledger and disclose that repeated selection-20 tuning makes the reported
mean optimistic.

Measured on the unchanged selection manifest, fixed top-66% policy:

| Candidate | Mean score | Q | R | Inclusion AUC |
|---|---:|---:|---:|---:|
| Frozen baseline, same top-66% policy | 0.61869 | 0.49300 | 0.83141 | 0.79815 |
| TabICLv2, fold-local PCA-24 per semantic view + venue/year | 0.61537 | 0.49037 | 0.82684 | 0.80348 |
| Supervised residual multiview adapter, inner-selected epoch | 0.60244 | 0.47990 | 0.80979 | 0.75564 |
| Frozen semantic/lexical/meta kernels + NLI concept kernel | 0.61707 | 0.49082 | 0.83170 | 0.79456 |
| Binary-first BGE + conditional ordinal gain, inner-selected epoch | 0.61029 | 0.48666 | 0.81897 | 0.79013 |
| True RKHS logistic inclusion + frozen gain head | 0.61904 | 0.49343 | 0.83144 | 0.80036 |
| Public OpenAlex reference-ID kernel | 0.61798 | 0.49219 | 0.83119 | 0.79845 |
| Qwen4B NF4 instruction-aware vectors replacing Qwen0.6B | 0.61778 | 0.49230 | 0.82999 | 0.79852 |
| Joint semantic RBF instead of additive semantic kernels | 0.61812 | 0.49242 | 0.83097 | — |
| TabICLv2 binary inclusion, frozen gain, PCA-24 | 0.62164 | 0.49475 | 0.83704 | 0.79439 |
| Binary BGE refitted on all outer.fit after inner epoch choice | 0.61226 | 0.48830 | 0.82147 | — |
| Frozen kernels + legacy author-word tokens | 0.61916 | 0.49330 | 0.83220 | — |
| Frozen kernels + complete author-person names | 0.61867 | 0.49296 | 0.83143 | — |
| TabICLv2 binary inclusion, PCA-96 | 0.62029 | 0.49363 | 0.83542 | 0.79282 |
| Public OpenAlex Topics/Keywords kernel | 0.61853 | 0.49270 | 0.83165 | — |
| Legacy OpenAlex concepts kernel | 0.61880 | 0.49312 | 0.83138 | — |
| Calibrated SVM inclusion, single semantic scale | 0.61757 | 0.49222 | 0.82951 | 0.79563 |
| Calibrated SVM inclusion, multiscale semantics | 0.61789 | 0.49265 | 0.82945 | 0.80116 |
| Fine-tuned BGE vectors replacing frozen BGE in the kernel | 0.61330 | 0.48981 | 0.82105 | 0.79489 |

The NLI representation is 36 fixed scientific-topic hypotheses evaluated by
`MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c` at revision
`bddf8c5411c34ac3565e16e04384fd68b2618dda` (MIT). It contains no researcher labels;
all 3,090 title rows were extracted in 157 s, with atomic resumable shards.
See `runtimes/gpu/encode_concepts.py` and `scripts/goal_concept_eval.py`.
These are new observations, not gate-qualifying improvements; no confirmation
or submission replacement was made.

Further measured negatives:
- Nested binary-BGE + RKHS blend: 0.61856, below the historical nested blend.
- DeBERTa-v3-base binary fine-tune: two-fold pilot 0.59611, inclusion AUC 0.75328;
  not promoted beyond that pilot. Batch 32 hit the configured GPU cap; batch 8 ran.
- Direct citation-neighbour labels: only 848 supplied-paper edges; undirected
  fit-label mean AUC 0.52324 at 22.8% evaluation-row coverage. Not promoted.
- Training-only numeric-ID/venue/year locality diagnostic: best AUC 0.63906;
  ID is not used as a model or submission feature.

The reference cache was extracted **without network access** from the frozen,
audited Change 05 OpenAlex responses (CC0): 1,629 confirmed identities, 1,417
papers with references, 43,565 reference IDs. Ambiguous/quarantined matches are
excluded; TF-IDF vocabulary and IDF fit inside each training fold.
`scripts/goal_references.py` reproduces `artifacts/goal3/references.json`, SHA-256
`1b3f0a4f30880f9b668edeefd4a12d1d84acdc4c6ff03e2fd1049727a5a64fec`.
Earlier Semantic Scholar probes were rate-limited and are not model inputs.

Local Qwen4 extraction used model revision
`5cf2132abc99cad020ac570b19d031efec650f2b`, NF4/double quantization with BF16
compute, a fixed label-free instruction, and last-token pooling. It produced
3,090 × 2,560 normalized vectors in 98.6 s, peak allocated GPU memory 2.60 GiB.
Four repeated smoke/full rows are bit-identical. The vector cache SHA-256 is
`9eaaa4020ba2d803f9553149ccb1e846d473fa463874f0ca224e1f80b00265fa`.
This is **local embedding extraction**, not text generation or external LLM
prediction. None of the scored changes qualifies against the unchanged gate.

### Data-source restriction reaffirmed by the user

External LLM rating inference, pseudo-labels, predictions and model-selection
evidence remain excluded by current user requirements. **Explicit user-approved
exception: published OpenAlex Topics/Keywords may be used as metadata.** That
exception does not permit querying LLMs for researcher ratings. Coding-assistant
models remain separate from experiment inputs. An unused eight-query external-LLM
pilot was removed before any held-out-label scoring; it did not enter a model,
ensemble, comparison or submission. The removed pilot stays out of scope under
the current requirement, not because of a historical retry ban.

### Local QLoRA pilots and full-fit correction

These pilots use only locally loaded pretrained weights and supplied fitting
labels, never external LLM outputs or text generation. Qwen3-Embedding-4B uses
the revision above, NF4/double BF16, rank-8 q_proj/v_proj LoRA, lr 1e-4,
head lr 1e-3, batch 4, max length 96, and a fixed label-free instruction.

| Seed-42 pilot only | Epoch budget | Inner-chosen outer score | Outer inclusion AUC |
|---|---:|---:|---:|
| Raw last-token vectors | 3 | 0.59202 | 0.74420 |
| L2-normalized last-token vectors | 3 | 0.63029 | 0.82364 |
| Frozen baseline at the same 66% policy | — | 0.63430 | 0.81555 |

Normalization repairs this pilot's optimization geometry but is **not evidence
of beating the baseline**, and one split is not the 20-split gate. The normalized
three-epoch run took 586 s. Left-padding last-token pooling is regression-tested;
select the largest unmasked *position*, not `attention_mask.sum()-1`.

`scripts/goal_refit.py` freezes each epoch on the original honest inner
predictions, then fits a fresh local model on all `outer.fit`, retaining the
original inner predictions for nested comparisons. This recovers the 298 fitting
rows held back during epoch selection without training on outer evaluation
labels. BGE six-epoch seed-42 smoke completed in 34 s, score 0.62008; the full
20-split refit scored 0.61226 (Q 0.48830, R 0.82147), below the same-policy frozen
baseline. Predictions, exact fitting-label requests and source identities are
atomically cached; subset invocations retain separate raw request/result records
instead of overwriting the earlier smoke provenance.

The corresponding nested BGE-fullfit/frozen blend scored 0.61992 (Q 0.49265,
R 0.83705, 66.71% selected), not a material improvement over historical 0.61952.

Additional local pilots:
- Qwen3-Embedding-0.6B, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`
  (Apache-2.0), same normalized rank-8 three-epoch recipe: seed 42 score 0.62738,
  AUC 0.81101, 196 s. Smaller is faster but did not beat the paired baseline.
- [SciNCL](https://huggingface.co/malteos/scincl), revision
  `ebc5348d184ba2fc9beee69b4e394263fce57b2e` (MIT), scientific citation-neighbour
  pretraining followed by the same six-epoch binary/ordinal fine-tune: seeds
  42–43 mean 0.62740, AUC 0.80116, versus paired frozen mean 0.62909. Not promoted.

TabICL binary PCA-24 finished all 20 splits in 71 s on GPU. An earlier CPU
invocation hit its 300 s cgroup deadline after three completed folds; this was
not an OOM or a complete run. Device and GPU memory fraction are now explicit
cache identity, preventing mixed CPU/GPU numerical results. The script caps
both torch/BLAS workers at two and CUDA allocation at fraction 0.6 by default.

### Closing the component-ablation chain

The table above includes the completed post-policy-refresh SVM experiments and
the already-running encoder-feature experiment. Source artifacts are
`svm-single-selection.json`, `svm-multiscale-selection.json` and
`encoder-kernel-selection.json` under `artifacts/goal3/`. Each has all 20 fixed
splits. No candidate passes 0.66.

The BGE six-epoch export completed in 832 s; the independent full-outer-fit
export completed in 881 s. Their neural predictions exactly reproduce the
original binary/full-fit heads. The final kernel-transfer evaluation is now
complete, not merely its earlier one-epoch seed-42 smoke. The SVM probabilities
use three grouped, fold-local calibrations; held calibration rows never fit that
member's TF-IDF vocabulary/scaling or SVC.

The regenerated approved OpenAlex aboutness cache has 1,592/3,090 covered
papers, 2,046 legacy concepts and 5,073 topic/keyword features. Its SHA-256 is
`bf44f6ff0fb1e20e4b7e09494e835f21827272e6c3a49361671fd119dbea8521`.
This is **aboutness coverage, not abstract coverage**. Original dataset hashes
still match the Change 01 receipt; the deployed CSV hash remains unchanged.

### Architecture-level search and metadata coverage

User-directed pivot: do not continue minor substitutions without a strong new
hypothesis. Two genuinely different architectures were proposed:

- **Rated-reference retrieval with token cross-attention:** implemented and
  **piloted on two splits**, not verified on all 20. Query and reference tokens
  interact; reference ratings come only from the fitting fold. Every training
  episode excludes the query's entire normalized-title group. The matched
  query-only control has also been piloted.
- **Inductive paper/author/keyword/citation graph:** implemented and
  **piloted on two splits; not promoted to fixed20**. It targets multi-hop relationships omitted
  by the pointwise model. Sparse citation/metadata coverage is a risk, not a
  rejection of the architecture or a reason to avoid enrichment.

The first retrieval pilot uses universally available titles to isolate the
architecture. It cannot decide whether abstracts or richer metadata help.
The historical ~47% abstract-coverage pilot does not establish a source-wide
negative conclusion. Missingness is being audited by dataset/venue/year and
failure reason, followed by identity-checked cached/public-source recovery.
Acquisition must be label-blind and preserve licensing/provenance. Compare
covered/missing groups and the same-paper intersection across data versions;
higher coverage alone is not evidence of better preference predictions.

The title-only retrieval pilot is below the paired frozen control. No retrieval
architecture has a full-20 result yet; the deployed CSV is untouched.

#### Retrieval pilot registration (before its first model run)

- Fixed pilot seeds: 42 and 43. Their paired frozen-control mean is 0.62909;
  neither this reference nor a two-split win is the 20-split goal.
- Frozen local BGE-base tokens, max length 64. Learned width 128, two
  four-head query/reference attention blocks, dropout 0.2. Reference keys use
  content; values also receive a learned training-rating embedding.
- Retrieve 32 nearest training-only candidates, excluding the query's complete
  normalized-title group and repeated reference groups. Sample eight for
  training episodes; use the nearest eight deterministically for evaluation.
- Five-class cross-entropy, label smoothing 0.05, AdamW lr 0.001 and weight decay
  0.01, batch 16, at most 20 epochs, seed 20261030. Inner rows alone choose the
  epoch; refit a fresh model on full outer.fit before outer scoring.
- Matched query-only control retains the query path/head but has zero
  cross-memory contribution. This tests the architecture, not another encoder
  or kernel replacement.
- The first comparison uses the existing 66%/blend-0.75/gain-order **control
  policy**, not a new global policy restriction. Further policy learning must
  be inner-only.
- Report learning curves, paired exact Q/R/score, inclusion AUC, selected
  fraction and errors. A mixed pilot is inconclusive, not evidence of a family
  ceiling. Only a full fixed-20 run can establish the unchanged >=0.66 score
  gate, followed by frozen confirmation and broader validation.
- Token caches and reference retrieval are label-free per-item operations;
  reference ratings and query training targets are supplied only from that
  stage's fitting IDs. No external LLM rating call or query-pool-label fitting.

#### Observed title-only retrieval pilot

Receipts: `artifacts/goal3/rated-memory-pilot.json`,
`rated-memory-query-control.json`, and paired seeds 42/43 from
`frozen-fixed66.json`. All use 197/298 selected (66.1%); these are overlapping
local training-data holdouts, not independent observations.

| Method | Status | Mean score | Mean Q | Mean R | Inclusion AUC |
|---|---|---:|---:|---:|---:|
| Frozen control | Paired 2-split reference | 0.62909 | 0.51446 | 0.80945 | Not stored in this receipt |
| Rated-reference cross-attention | 2-split pilot | 0.61448 | 0.49919 | 0.79905 | 0.77569 |
| Matched query-only control | 2-split pilot | 0.59550 | 0.48641 | 0.76767 | 0.75491 |

Memory exceeds its matched control on both splits but remains below the frozen
reference on both. This is evidence for investigating the memory mechanism,
not an improvement claim over the incumbent or a reason to run this title-only
configuration on all 20. Inner selection chose epochs 3/4 for memory and 1/4
for query-only; no outer label chose those epochs. Memory training loss fell
from 1.477/1.486 to 0.773/0.738 across the 20-epoch inner fits, without a later
inner-score win. This is consistent with overfitting, not a proven family limit.

Actual guarded runtimes: full token corpus 9.6 s, memory pilot 78.3 s,
query-only 25.4 s. The 1-epoch seed-42 smoke scored 0.60323 and is separately
logged; it is not another two-split result. The token content checksum is
`f32766752b0b8204d1ae94b1abb3c9f37c2640f5ca91d43ff5c07f8ca344535c`.
The cgroup-reported tiny memory peaks are not credible process-RSS measures;
do not quote them as real RAM peaks. Caps remained 6 GiB/no swap/2 CPUs,
GPU fraction 0.6, finite deadlines, one heavy job at a time.

`scripts/goal_retrieval_report.py` actually produced
`artifacts/goal3/rated-memory-diagnostics.json`: representative false
inclusions/exclusions and covered/missing strata on the frozen 46.96% metadata
version. Examples include false inclusion of “Context-Based Belief Revision.”
(local id 530, label 1) and false exclusion of “Higher Lenses.” (id 2605,
label 4), both missing baseline abstracts; “Curry and Howard Meet Borel.”
(id 2521, label 4) is excluded despite an available abstract that the title-only
model never read. Coverage strata are descriptive, not an abstract ablation.

#### Observed metadata audit and first recovery

The actual audit command found 1,451/3,090 usable abstracts (46.96%):
train 1,167/2,494 (46.79%), test 284/596 (47.65%). Of 1,639 missing rows,
1,461 were **not attempted**, 176 had a null abstract in the accepted provider
record, and two failed content gates. None establishes that the original
paper has no abstract on the web. Baseline coverage by venue ranges from
LPNMR 0% through CAV 37.13% to LICS 72.44%; by year, 2016 is 24.73% versus
2020 69.00%. Missingness is strongly non-random.

`goal_metadata_recovery.py` verified 1,902 existing response units and recovered
one additional abstract (id 23). `goal_metadata_acquire.py` then accepted 124
new original abstracts from a 500-ID Semantic Scholar batch: 96 train/28 test,
including CAV 56, ICLP 17, KR 18, LICS 29 and LPNMR 4. The next batch returned
429 and the job stopped without retry. The combined usable count is therefore
1,576/3,090 (51.00%), not full coverage. The first-pass receipt is preserved as
`artifacts/goal3/metadata-acquisition/summary-s2-first-pass.json`; immutable
responses and accepted records retain source URLs, hashes, identity evidence
and rights notes. No TLDR or generated abstract is used.

Provider-only mode permits querying OpenAlex without retrying stopped S2;
its state transition was exercised by a focused regression. Ten and then
100 bounded OpenAlex DOI requests added no accepted abstracts. This is a
provider/identity/content result, not evidence that abstracts cannot help.
For example, id 28's DOI resolves to a 2026 AAAI version while the dataset says
ICLP 2025; author/title agreement alone does not resolve that version mismatch.
Id 22's exact S2 hash returns a different author and no abstract; stable-looking
IDs alone are not sufficient reason to weaken identity checks.

Next registered hypothesis: use verified original title+abstract content in
the **same rated-memory architecture**, preserving title fallback, fitting-only
ratings and the matched query-only control. The corpus compiler, 256-token
encoder and all registered enriched pilots have now run. **No enriched
configuration passed pilot promotion.** Coverage is not a model gain or ceiling.


#### Verified corpus and abstract-pilot registration (before model training)

`scripts/goal_metadata_corpus.py` passed its 14 focused contracts and actually
compiled all 3,090 ordered metadata rows with 1,576 source-verified abstracts,
1,514 missing, zero merge rejections and provenance for every covered row.
The frozen input `artifacts/goal3/metadata-corpus.json` is SHA-256
`8f490b6e188b20fe2d26106e0f43b5d172581025c19d0ce1c617dc4e54c7762d`.
Coverage remains limited and uneven:

| Stratum | Usable abstracts | Papers | Coverage |
|---|---:|---:|---:|
| Train | 1,264 | 2,494 | 50.68% |
| Test | 312 | 596 | 52.35% |
| CAV | 382 | 878 | 43.51% |
| ICLP | 136 | 456 | 29.82% |
| KR | 452 | 812 | 55.67% |
| LICS | 602 | 791 | 76.11% |
| LPNMR | 4 | 153 | 2.61% |

Frozen BGE encoding actually produced `[3090,256,768]` float16 states and
matching masks in 34 s under the same guard. Content checksum:
`54a25adddb02ddd370cabb1e075fbb58ead7d41eea4d3e9deb43ef2e52a1addd`.
Covered rows encode exact source title, two newlines and original abstract;
missing rows keep the exact title. No generated summary or corpus fitting.
The worker's former hardcoded 64-token check is replaced by a bounded
metadata-declared length check. A cache claiming 256 with 64-token states
was accepted before the fix and rejected after; 12 worker/encoder guards pass.
An initial metadata-test command omitted BLAS thread variables and hit the
32-task cap; with explicit thread limits the tests and actual compilation
passed. This was not an OOM and no limit was loosened.

The following three configurations are registered **before their supervised
pilot runs**, all on fixed seeds 42/43 with the existing 20-epoch inner-only
selection, fresh outer-fit refits, same architecture/optimizer/seed/reference
pool and the same 66% control policy:

1. Rated-memory, **title-only at 256 tokens**: length/truncation control.
2. Rated-memory, **verified title+abstract at 256 tokens**: primary hypothesis.
3. Matched query-only, **verified title+abstract at 256 tokens**: memory control.

Nearest-candidate retrieval remains frozen title cosine to isolate the effect
of query/reference content. Do not compare 256-token enriched input only to the
64-token title pilot and attribute every difference to abstracts. Promotion
to all 20 needs a promising paired result: the primary must exceed the
same-length title control on both pilot splits and its mean must reach the
paired frozen reference (0.62909). This is a screening rule, not the goal
gate. A failed pilot cannot establish an abstract-family ceiling at 51%
coverage, especially with LPNMR still almost entirely missing.


#### Observed 256-token controls and next architecture

All three registered configurations completed on seeds 42/43 with 197/298
selected. The corpus and token cache stayed frozen at the registered 51.00%
coverage; later acquisition is **not** retroactively attributed to these runs.

| Configuration | Mean score | SD across 2 overlapping splits | Q | R | AUC |
|---|---:|---:|---:|---:|---:|
| Rated-memory title256 control | 0.61143 | 0.00636 | 0.49724 | 0.79370 | 0.77812 |
| Rated-memory title+abstract256 | 0.60714 | 0.00742 | 0.49674 | 0.78062 | 0.77009 |
| Query-only title+abstract256 | 0.59746 | 0.01791 | 0.48805 | 0.77014 | 0.72509 |

Primary is lower than the same-length title control on both splits and below
the frozen reference 0.62909. It fails the pre-registered promotion rule;
no full-20 run is claimed or started for it. Inner-selected epochs are 3/3
(title), 2/3 (abstract memory), 7/1 (abstract query-only). No outer truth selects
those epochs. The limited corpus and this representation/loss cannot establish
that abstracts, authors or the entire retrieval family are unhelpful.

Actual command runtimes: 451.5 s, 438.6 s and 55.6 s respectively. GNU `time`
reported process peak RSS 2,728,252 / 2,731,744 / 2,564,492 KiB, with zero swaps;
the 6 GiB/no-swap/CPU/GPU/deadline guards were unchanged.
`rated-memory-abstract-diagnostics.json` records covered/missing and venue/year
recall/selection/error strata plus representative errors using the frozen
corpus. Those are descriptive post-choice diagnostics, not independent tests.

Metadata acquisition continued label-blind without retrying stopped S2.
Fifty-two strict-identity-matched S2 records lacked an abstract but exposed a
valid DOI. The acquisition driver previously skipped their OpenAlex lookup
because the dataset's DOI field contained an S2 URL. It now follows a verified,
checksummed identifier bridge **without rewriting original metadata or
weakening title/year/author/venue checks**. The regression failed before the
fix, then all 30 acquisition/corpus contracts passed. Fifty-two actual OpenAlex
requests added 11 original abstracts. A separate verified
`metadata-corpus-v2.json` has **1,587/3,090** usable abstracts and zero merge
rejections. The original pilot corpus remains unchanged.

The next selected direction was the previously proposed **inductive typed
paper graph**, now piloted rather than another token-attention ablation.
Registration before its first model run:

- Three existing frozen title-vector blocks (BGE/Qwen/SPECTER), fold-fitted
  venue/year features and four graph relations: semantic neighbors, full-name
  authorship, published OpenAlex Topics/Keywords, bibliographic coupling.
- Vocabulary/IDF/year scaling and support graph fit on fitting rows only.
  Query nodes receive fitting-node messages only; they never update the
  fitting graph or other queries. This does not use an unlabeled query pool
  transductively.
- Two width-64 typed gated message layers, dropout 0.2, five-class CE with
  smoothing 0.05, AdamW lr 0.001/weight decay 0.01, gradient-norm clip 1.0,
  batch 16, max 20 epochs, seed 20261030, at most 32 positive unique-title-group
  neighbors per relation. These are pilot choices, not repository limits.
- Rating input 0 means unknown, 1–5 are fitting ratings. For each training
  minibatch, mask **every member of each query's normalized-title group before
  any graph layer** and recompute fit hidden states. Masking after propagation
  would leak the query label back through a two-hop path.
- Matched label-channel-off control has the same graph/modules but all context
  ratings unknown. Pilot seeds 42/43, same inner-only epoch choice and fresh
  outer-fit refits, same 66% control policy.
- Consider promotion only after a promising paired result against both the
  label-off control and the frozen reference. The fixed goal remains >=0.66
  over all 20 unchanged splits, then frozen confirmation and broader validation.

Actual implementation smoke: seed 42, one inner-training epoch and a fresh
one-epoch full-fit refit, CUDA, score **0.6116277158**, Q **0.4970957544**,
R **0.7947368421**, 197/298 selected. Receipt:
`artifacts/goal3/rated-graph-smoke.json`. Forty-seven graph boundary tests passed.
GNU time observed 50.05 s wall, peak RSS 1,490,652 KiB, zero swaps. This is
infrastructure evidence, not a two-split pilot or a qualification result.
The scored code was preserved under `artifacts/goal3/source-snapshots/` with
original-path/checksum manifest before changing the aggregation backend.

The real seed-42 inner graph has 1,898 fitting, 298 inner and 298 outer rows,
2,566 input features and positive fitting edges:
semantic 60,736; authors 7,329; aboutness 28,985; coupling 15,458.
Current metadata supports 1,274/2,494 training papers with published aboutness
and 1,101 with reference lists; this remains a coverage-limited graph.

Before the paired pilot, replace repeated indexed-gradient aggregation with
equivalent dense adjacency GEMM. Four full-fit matrices need about 95 MiB at
2,494 nodes, within the unchanged GPU/RAM guards; construction is label-blind
and once per pool. Verify forward/gradient equivalence, absent-relation and
index-zero padding behavior, query-batch independence and actual CUDA runtime
before using it. No change to model parameters, folds, epoch selection or gate.

#### Observed typed-graph pilot

Dense aggregation passed a real deterministic CUDA forward/gradient comparison
against the preserved gather implementation: max absolute errors 1.19e-7 and
5.96e-8; query-batch error 1.49e-7; changing masked title-group labels changed
no hidden state. Receipt: `graph-backend-verification.json`. The one-epoch
canonical score remained exactly equal. Dense smoke completed in 9.68 s with
peak RSS 1,484,348 KiB and no swaps. Forty-eight graph regressions passed.

| Two-split procedure | Seed 42 score | Seed 43 score | Mean | Mean Q | Mean R |
|---|---:|---:|---:|---:|---:|
| Typed graph, fitting ratings | 0.61163 | 0.61762 | 0.61463 | 0.50148 | 0.79374 |
| Same graph, all context ratings unknown | 0.60494 | 0.61344 | 0.60919 | 0.49843 | 0.78326 |
| Frozen paired reference | 0.63430 | 0.62388 | 0.62909 | 0.51446 | 0.80945 |

All use 197/298 selected. Rated/unrated inner-selected epochs were 1/4 and 3/4.
Rated graph mean inclusion AUC was 0.77706. These two overlapping resamples
do not establish significance. Neither graph procedure meets promotion against
the frozen reference, and neither has a fixed20 qualification result.
Receipts: `rated-graph-rated-pilot.json`, `rated-graph-unrated-pilot.json`.
Actual rated/unrated runs completed in 34.21/35.72 s, with peak RSS
1,569,560/1,552,812 KiB and zero swaps under the unchanged resource guards.
Source snapshots retain both scored backends. Post-choice covered/missing,
venue/year and false-inclusion/exclusion diagnostics are in
`rated-graph-diagnostics.json`, stratified with separately pinned corpus v2.
The graph did not read these abstracts or their availability as a feature.

Coverage expansion now has two independent implementation slices: explicit
OpenAlex title/work-ID acquisition and original KR publisher abstracts.
Current primary documentation supports exact work-ID retrieval and OR batches;
the KR paper/index surfaces expose original abstract and citation metadata.
Every new item must retain raw provenance and pass existing identity/content
gates. Publisher copyright and abstract redistribution uncertainty are not CC0.
No new acquisition result is claimed until the parent executes and validates it.

#### Topology-matched graph training correction (registered)

An actual CUDA counterfactual reproduced a training/inference mismatch:
changing only the masked training query group's **features**, with all its
ratings still unknown, changed other fitting-reference hidden states by
0.1151125431. Inference never lets a query update those states. This is feature
feedback, **not evidence of held-out-label leakage**; the rating mask remained
effective.

Before another model run, exclude every minibatch target's whole title group
from graph **source columns**, renormalize surviving relation edges, then run
all message layers. Keep the same module tree, hyperparameters, seeds,
inner-only epoch selection and control policy. The label-off control must keep
the same eligible reference nodes despite all rating inputs being zero.
Verify reference-state counterfactual invariance, then run paired seeds 42/43.
This corrects a demonstrated topology mismatch, not an encoder/head ablation;
it does not change the fixed20 gate or imply an expected score improvement.

The correction passed the same 48 boundary tests and actual CUDA counterfactual:
reference-state change fell from 0.1151125431 to **0**. Both scored source
versions remain preserved; `graph-topology-verification.json` records the
observed check, not a label-leakage claim.

| Topology-matched pilot | Mean score | Mean Q | Mean R | Inner epochs 42/43 |
|---|---:|---:|---:|---|
| Fitting-rating anchors | 0.61458 | 0.50142 | 0.79374 | 1 / 4 |
| Label-channel off | 0.61413 | 0.50185 | 0.79115 | 5 / 4 |

Both select 197/298; neither beats the paired frozen reference. The rating
channel advantage is mixed across the two overlapping splits and too small to
claim improvement. No fixed20 promotion and no further small graph ablation
without a new strong hypothesis. The graph/metadata family is not prohibited.
Receipts: `rated-graph-episodic-rated-pilot.json` and
`rated-graph-episodic-unrated-pilot.json`; post-choice error/venue/year/coverage
report: `rated-graph-episodic-diagnostics.json`. Actual runs completed in
41.50/45.17 s, peak RSS 1,550,424/1,549,660 KiB, zero swaps.

#### Third architecture: joint relative-rating cross-encoder (implemented)

The next hypothesis is **pretrained joint attention over a query/reference
paper pair**, with a relative-grade head anchored only to a fitting reference.
The baseline's pointwise prediction and the earlier frozen-vector/token
interactions do not fine-tune pretrained cross-paper interactions. Equal
paper-level probability averaging also avoids flat token-memory length mass.

Proposed pilot: pinned local BGE-base, final two Transformer layers trainable,
CLS plus reference-rating embedding, nine relative-grade logits, valid absolute
class decoding from the known fitting anchor. A matched fixed-origin control
uses anchor 3 and unknown-rating embedding, never the actual reference rating.
Two random references from 32 per training query; nearest eight for evaluation;
whole normalized-title-group exclusion throughout. Parent-defined interfaces:
`local://relative-pair-crossencoder-contract.json`.

Declared pilot settings: at most six epochs, batch 8, max pair length 384,
encoder/head learning rates 2e-5/1e-3, weight decay 0.01, dropout 0.2,
smoothing 0.05, gradient clip 1.0 and seed 20261030. Initial title-only smoke
and matched architecture pilot are separate from richer-abstract tests. Corpus
must be frozen/checksummed before each run; no source-wide negative inference
from incomplete coverage. Actual CUDA smoke is now verified; proper matched
title-only pilots are running sequentially.

Infrastructure smoke: 40 focused pair-dispatcher/worker regressions passed;
the actual one-epoch title-only rated run on seed 42 scored 0.6089694926,
Q 0.4935934957, R 0.7947368421, selecting 197/298. Elapsed 39.95 s,
peak RSS 1,721,176 KiB, CUDA allocated/reserved peaks
990,060,032/1,444,937,728 bytes, zero swaps. This is an infrastructure smoke,
not a two-split comparison or fixed20 evidence. Receipt:
`pair-title-rated-smoke.json`; source SHA
`38a32133f5bc9cd5d503d85696e66590564f45c33ffd032f319758a3ab7a8435`.
All 15 recorded source inputs were checksum-verified and saved under the
matching `source-snapshots/` directory before subsequent changes.

Proper title-only pair pilots completed on seeds 42/43. Rated mean
0.6190983983 (Q 0.5053527643, R 0.7989228252), fixed-origin mean
0.6173634658 (Q 0.5051210567, R 0.7937414780). Inner-selected epochs
were 4/4 and 5/4 respectively. The rating-channel difference changes sign
between splits; both underperform paired frozen mean 0.6290920701.
No fixed20 promotion is justified by this title pilot. Rated/control receipts
are `pair-title-rated-pilot.json` and `pair-title-fixed-origin-pilot.json`.
Elapsed 286.53/298.72 s, peak RSS 2,080,960/2,080,620 KiB, zero swaps.

**Richer-text pilot registration, before execution:** rerun the same rated
and fixed-origin architecture on seeds 42/43 with `--text-mode title-abstract`,
unchanged six-epoch budget, pair length 384, retrieval, optimization and
control policy. Use frozen corpus-v4 SHA `2f50d53b…`, never overwrite earlier
corpora. Missing abstracts fall back to the exact original title. This tests
whether pretrained joint query/reference interactions exploit available
original abstracts; it does not test universal-coverage abstract utility.
Report same-paper paired differences, covered/missing and venue/year
diagnostics after inner-only selection and fresh full-fit refits. Stop on
resource failure rather than silently change the architecture or query pool.

#### Further original-metadata acquisition (observed)

Forty-four acquisition/corpus contracts passed after adding explicit OpenAlex
title/work-ID routes and correcting an invalid cross-namespace comparison
between OpenAlex IDs and original S2 hashes. Actual S2 hash lookup and real
DOI/title/year/author contradictions remain guarded.

Two real exact-ID OR requests returned HTTP 200 and all 178 requested works,
with no missing, unbound or conflicting IDs; **zero new usable abstracts**.
This refreshes already-known missing-content records, not the unqueried
population. Receipt: `metadata-acquisition-workid/summary.json`. Published
Topics/Keywords/reference lists were preserved verbatim in the new raw units.

A metadata-only request view excludes the 1,587 already-covered corpus-v2
papers after checking unchanged six-field/dataset identity. Twenty initial
title-route requests returned HTTP 200 but no accepted text: observed title,
author/venue and DOI conflicts remain rejected. Original receipt:
`metadata-acquisition-title/summary-first20.json`.
The next bounded title pass targets the 486 still-missing CAV papers, a
large low-coverage test-like venue. This is acquisition prioritization, not
removal of ICLP training examples or label/error-driven source selection.
Original audits, v1/v2 corpora, raw responses and model receipts are unchanged.

#### Expanded original-abstract corpus (verified; not yet a model result)

The CAV-only OpenAlex title passes accepted **21** new originals (14 train,
7 test). After 50 requests, the next pass made 30 new requests and stopped on
HTTP 429. No OpenAlex retry, key change or alternate output-directory bypass
was attempted. `metadata-acquisition-title/summary-cav50.json` preserves the
first CAV receipt; `summary.json` records the final rate-limit stop.

The independent original KR publisher adapter passed **21** focused contracts.
Its actual 2020 smoke accepted eight abstracts, including id 906 with canonical
publisher URL, all five authors and the full Abstract section. The broader
2016–2025 pass accepted **26 total** originals (21 train/5 test) in 38 new
requests plus two cache reuses, without a provider stop. Older archive coverage
is limited: 257 pending papers had unavailable index pages, and 50 had no index
title match. Missing pages are not evidence that original abstracts do not exist.
Rights records retain observed IJCAI copyright and do not claim CC0.

| Frozen corpus | Usable originals | Total | Coverage |
|---|---:|---:|---:|
| Historical baseline | 1,451 | 3,090 | 46.96% |
| v2, verified DOI bridges | 1,587 | 3,090 | 51.36% |
| v3, expanded OpenAlex | 1,608 | 3,090 | 52.04% |
| v4, plus original KR publisher | 1,634 | 3,090 | 52.88% |

Actual v4 compilation passed all source/identity/content/reuse checks with
**zero merge rejections**, 1,309/2,494 train and 325/596 test covered. The file
`artifacts/goal3/metadata-corpus-v4-publisher.json` is SHA-256
`2f50d53bde77da12d555ce6bbcb3fe01a42ca9cbeca8149b58de4900a309cbf3`.
CAV is 413/878, KR 478/812, LICS 603/791, ICLP 136/456 and LPNMR only 4/153.
This remains incomplete/non-random coverage, not an abstract-utility verdict.
No old model score is attributed to the new corpus.

A separate offline feasibility probe found 23 potential missing-paper
recoveries using exact original S2 IDs, exact title/year and DOI corroboration
between cached independent sources. At least one original author field differs
from the authors returned for that exact ID and DOI. The probe does not accept
these records into any corpus, override existing policy or train a model.
Its result is `metadata-id-corroboration-probe.json`; publication-version/DOI
conflicts remain unresolved rather than guessed.


#### Offline identity-corroboration recovery registration

The cached 23-record feasibility probe is not accepted metadata. A separate
recovery tier will require the exact original S2 paper hash, a real cached
lookup bound to that paper, exact normalized title and year, and a valid DOI
shared with an independently cached OpenAlex work bound to the same paper.
Canonical source authors must agree under the existing identity matcher.
This can resolve an erroneous/missing original author field only through
explicit two-source identity evidence; original metadata stays unchanged.
DOI/version conflicts, unbound responses, ambiguous candidates and content or
cross-title reuse failures remain rejected. No new HTTP requests or retries.
The corpus consumer must replay the raw proof, not trust the accepted-record
claims. Only a new versioned corpus may contain successful recoveries.

Publisher feasibility observation (not a corpus addition): the official
[Springer chapter page](https://link.springer.com/chapter/10.1007/978-3-031-74209-5_29)
contains a full original abstract for missing LPNMR id 1270. Its online date
is 2024 but book/citation year is 2025; those fields must not be conflated.
The [Crossref DOI record](https://api.crossref.org/works/10.1007%2F978-3-031-74209-5_29)
corroborates title/authors and the two publication dates but contains no
abstract. The observed [publisher robots file](https://link.springer.com/robots.txt)
allows chapters for the generic agent but explicitly disallows ChatGPT-User
and GPTBot. No automated publisher crawler, bot-identity substitution or bulk
acquisition was started; this observation adds no accepted text or model input.

The first richer-text rated command reached its **1,800-second cgroup
deadline**, not an observed OOM. Both six-epoch inner folds completed
(776.96/776.55 s), choosing epochs 6/3. The first fresh full-fit fold was
interrupted after two epochs, before a complete receipt; no outer score is
reported for this interrupted run. CUDA allocated/reserved peaks during
inner fitting were 1,869,622,784/3,674,210,304 bytes. The identical command
resumes its complete inner-fold caches in a separate 1,800-second service;
no hyperparameter, metric or query-pool change. Subsequent control jobs will
be sharded by seed to keep each deadline finite and reuse atomic fold caches.

The resumed richer-text rated pilot completed: mean **0.6126728915**,
Q 0.4999321922, R 0.7910689937, inclusion AUC 0.7741428088; seed scores
0.6069001572/0.6184456257, inner-selected epochs 6/3, 197/298 selected.
It underperforms its matched title-only rated pilot on both splits.
Receipt: `pair-abstract-rated-pilot.json`. Resume elapsed 992.84 s,
peak RSS 2,086,912 KiB, zero swaps; CUDA allocated/reserved maxima
1,869,622,784/3,969,908,736 bytes. This result covers the frozen v4
52.88%-available corpus, not a complete-abstract population. The
fixed-origin richer-text control is running as separate seed shards.

#### Observed offline identity recovery and corpus-v5

The strict replay helper and compiler integration passed **48** focused
regressions after fixing a positive-test fixture that accidentally had no
author disagreement. The actual cached-only builder scanned 266 source units,
skipped both recorded HTTP-429 units without retry and accepted **19**
new originals (17 train/2 test; CAV 15, ICLP 3, KR 1). It did not accept
the feasibility probe's entire 23-record set. Remaining 1,437 candidates
retain explicit missing/identity/version/content reasons; no generated text.

Actual compilation from all five acquisition directories produced **1,653**
usable originals, **zero merge rejections**, in 3.80 s, peak RSS 332,836 KiB,
zero swaps. The model's pure corpus consumer then validated all 3,090 rows,
1,653 covered/1,437 missing, zero missing abstract provenance.
Corpus: `metadata-corpus-v5-id-corroborated.json`, SHA-256
`a492516ef6a745bd29c966f73de525383fd26c0803adba161fedcaaedbc4de83`.
Coverage is 53.50% overall, 53.17% train (1,326) and 54.87% test (327).
CAV 428/878, ICLP 139/456, KR 479/812, LICS 603/791, LPNMR 4/153.
The label-blind year audit is stored in `coverage.after.by_year`; 2016
remains 27.24% versus 2020 74.77%, so missingness is not random.

An explicit same-paper comparison verified all six original metadata fields
plus dataset unchanged for all 3,090 rows and all 1,634 pre-existing v4
abstracts byte-identical. Original train/test-formatted hashes still match
`d591c126…`/`d114e625…`; v4 hash still `2f50d53b…`. Current model pilots
continue using v4, not the new v5. The metadata feature is verified but no
model improvement is claimed for it. Source commit `1640b5fa…` is supplemented
by the 15-file source snapshot `53da5a187933ac8c3935a3e2a3c7d43746b7754858e096261b7642c88be7e53e`;
manifest and exact runnable commands are retained in the snapshot/README.
