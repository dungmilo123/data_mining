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
- External LLM/API ratings, externally generated pseudo-labels and remote
  prediction services remain forbidden. **The latest user update permits
  local-only pseudo-label generation**, with fold-local teachers and inner-only
  selection; conditional query-pool rules are unchanged. Published OpenAlex
  Topics/Keywords remain approved metadata; coding-assistant ratings are not.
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
renewed search: 24 distinct fixed-20 configurations plus 30 pilot/smoke
configurations, with four confirmation receipts and four separate five-fold
screening receipts. Each screening receipt can contain multiple configurations;
these are minimum artifact-backed counts, not lifetime commands or independent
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

That run excluded external LLM ratings, pseudo-labels and prediction evidence.
**The latest user update now permits locally generated pseudo-labels** under
the fold-local/local-only rules recorded below; external LLM/API outputs remain
excluded. Published OpenAlex Topics/Keywords remain an approved metadata source.
Coding-assistant outputs remain separate from experiment inputs. An unused
eight-query external-LLM pilot was removed before any held-out-label scoring;
it did not enter a model, ensemble, comparison or submission and remains
outside the external-service boundary, not a general historical retry ban.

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

## 2026-10-30: how far the gate is, and why the search plateaued

Status: **search active; 0.66 offline gate not met.** Nothing below lowers or
reinterprets the gate. This round adds an oracle/truth-mixing diagnostic,
screened low-cost representation variants, and an ensemble with the best
reported point estimate in that round. It does not prove an information
ceiling or exhaust the architecture space; resample variability is descriptive.

### Truth-mixing AUC scenario and non-deployable oracle bounds

`scripts/goal_ceiling.py` writes `artifacts/goal3/ceiling-analysis.json` from the
unchanged selection manifest (`b72343ca…`). Two independent quantities:

1. **Non-deployable oracle.** Perfect inclusion mask *and* perfect gain ordering
   inside each 298-paper split, swept over the selected fraction:

   | Fraction | 0.50 | 0.55 | 0.60 | 0.638 | 0.66 | 0.70 | 0.80 | 1.00 |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | Oracle mean score | 0.7307 | 0.7425 | **0.7456** | 0.7335 | 0.7213 | 0.7010 | 0.6570 | 0.5836 |

   A fixed fraction caps at **0.7456** (fraction 0.60). Allowing the selection
   count to be chosen per split gives the exact non-deployable maximum
   **0.7516** at a mean of 180.7 selected rows (0.606, range 169–193), which
   reproduces the historical round-2 figure. The split positive rate is 60.6%.
2. **Perfect inclusion with the existing ordering**: **0.7343**. Against the
   frozen baseline (0.6187), this conditional mask intervention adds +0.1156.
   The remaining oracle gap depends on ordering and count jointly. These
   counterfactual differences do not prove that ordering/count are solved,
   nor that inclusion AUC alone determines the canonical score.

The required-AUC curve (mix the true label indicator into a measured bundle at a
calibrated share, then apply the fixed 0.75/0.66/gain policy):

| Inclusion AUC | 0.80 | 0.82 | 0.84 | 0.86 | 0.88 | 0.90 | 0.92 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean score | 0.6192 | 0.6257 | 0.6334 | 0.6412 | 0.6487 | 0.6570 | 0.6642 |

**This particular truth-mixing scenario crosses the gate around AUC 0.905.**
Reported fixed20 inclusion AUCs were 0.8129 for the six-member ensemble and
0.8035 for `tabicl-five`; neither number is an information-theoretic limit.
The simulated crossing is not a necessary or sufficient AUC requirement.

### What was measured this round (all on the unchanged protocol)

**Screening harness.** `scripts/goal_screen.py` runs 5 venue-stratified grouped
folds over the 2,494 labelled rows; it is a screening tool, so its canonical
score is not gate-comparable and only its AUC is used. An earlier revision
stratified folds on label as well and was corrected: that inflates AUC by
balancing the held-out label mix. All rows below come from one run of
`artifacts/goal3/screen-clean.json`.

| Screen configuration | Inclusion AUC |
|---|---:|
| single frozen encoder alone (bge / qwen0.6B / specter2 / bge-large / e5-large / qwen4B) | 0.775–0.796 |
| word TF-IDF (1–2 gram) alone | 0.7239 |
| char 3–5 gram TF-IDF alone | 0.6058 |
| venue+year alone | 0.6215 |
| three semantic kernels + word + metadata, g=4 | 0.8101 |
| same, g=8 | **0.8107** |
| same, g=12 | 0.8058 |
| same at g=4 with char instead of word | 0.8099 |
| same at g=8 without the metadata kernel | 0.8071 |
| eight-view nested stacking (inner-fold base predictions) | 0.8090 |
| SVM member blended into the inclusion head | 0.8080 |
| self-tuning local bandwidth instead of a global γ | 0.7244 |
| alpha query expansion (top-3, alpha 0.5) | 0.7952 |
| label propagation over the fitting graph | 0.7123 |

Two facts worth keeping: the 0.6B and 4B Qwen encoders are indistinguishable
(0.7775 vs 0.7752 here; 0.7876 vs 0.7878 at g=4), so encoder capacity is not the
binding constraint; and the kernel sum adds only +0.015 AUC over the best single
view (0.7959). Bandwidth beyond g=8 starts to hurt.

**Abstracts, third independent check.** On the 1,326 labelled rows with a
verified original abstract, a fold-local SPECTER2 kernel scores **0.685** on
title+abstract versus **0.757** on title alone, and title+abstract mixtures do
not recover it (0.753/0.755). A word TF-IDF control agrees (title 0.690,
title+abstract 0.644, abstract-only 0.631). Three representations and four
earlier architectures now agree that the available abstracts *reduce* the
target's signal; this is about this label, not about abstracts in general.

**Pool-level and venue-aware policies all lose** to the global ranking on the
frozen bundle: prob-only selection 0.6135, gain-only 0.6172, within-venue
z-normalisation 0.6007, venue-conditional quota from the fitting base rates
0.6148, tuned venue quota 0.6165, versus the global 0.75 blend at 0.6187.

**Metadata/ID structure.** A within-venue-year proceedings-order rank (the only
residual form of the numeric id, which remains unused as a feature) reaches
**AUC 0.5633**; overall id correlates −0.284 with the label but only −0.006 within
venue, so the apparent id signal is a venue confound.

### Multi-family ensemble (best measured candidate)

`scripts/goal_ensemble.py` combines already-scored, fold-local prediction
bundles from independently implemented families. Members and the combination
rule were fixed before scoring; the policy stays 0.75 / 0.66 / gain.

| Candidate | Selection mean | AUC | Confirmation mean |
|---|---:|---:|---:|
| Frozen multi-specter kernel | 0.61869 | 0.7982 | 0.63108 |
| TabICL binary (previous best) | 0.62164 | 0.7944 | 0.63430 |
| Four members, equal-weight raw average | **0.62280** | 0.8091 | **0.63529** |
| Same four, within-pool rank average | 0.62189 | 0.8121 | — |
| Six members (adds SVM-multiscale, bge-binary-fullfit), rank | 0.62308 | 0.8129 | — |
| Two historically deployable members only | 0.61906 | 0.8088 | — |
| Deployed recipe (fixed 0.75/0.25 fine-tune blend) | 0.62109 | — | 0.63456 |

Paired against the deployed recipe on identical splits: **+0.00171 selection**
(sd 0.0061, 13/20 wins) and **+0.00073 confirmation** (sd 0.0057, 11/20 wins).
These intervals are descriptive for overlapping resamples; the honest reading is
that the ensemble is the best point estimate on both protocols and **not
distinguishable from the deployed recipe**. No submission replacement is claimed.

Deployment path added and exercised: `goal_tabular.py --deploy` fits all 2,494
labelled rows and writes the 596-row test bundle for both TabICL variants;
`scripts/goal_ensemble_deploy.py` averages the four members and validates the
CSV (`artifacts/goal3/submission-ensemble4.csv`, SHA-256 `b4cbd773…`, 596 rows,
393 positive, `validate-submission` clean, byte-identical on a second run). The
two TabICL members agree at Spearman 0.97 on probability and 0.91 on gain over
the test rows, matching their fold-time 0.97/0.92; their deploy probability means
(0.611/0.585) sit within 0.02 of the fold-time values (0.593/0.569). That is the
available check against a row-alignment or feature-order error, not a leaderboard
result: the CSV is a candidate for human review, not an upload. It shares 374 of
393 selections with the deployed file (Jaccard 0.908, rank Spearman 0.959).

### Interpretation, stated narrowly

- The observed models have not met the gate. The oracle shows considerable
  conditional selection headroom; it does not establish that only a new
  representation can help or that head/policy improvements cannot matter.
- The listed title, lexical, venue/year, author, OpenAlex metadata, abstract,
  graph and citation-retrieval configurations were tried. This is a finite
  record at incomplete/non-random coverage, not exhaustion of all permitted
  information sources or architectures. The 0.813/0.905 comparison is between
  a measured result and a conditional simulation, not a binding impossibility.
- Not established by any of this: that the *competition* target is out of reach.
  The deployed recipe scored a user-reported 0.66989 Public with a 0.63390
  confirmation mean, so the offline proxy is not a leaderboard estimate in
  either direction. The 0.66 offline number is the user-defined criterion and is
  left untouched.

### Leaderboard transfer test of the ensemble (negative) and the 40-split table

The four-member ensemble CSV was submitted by the user and scored **0.65353**
Public, against **0.66989** for the deployed fine-tune blend. That is **−0.01636
on the leaderboard** for a candidate whose offline point estimate was **+0.00122**
higher on the 40 splits. Both are single external observations on different
submissions, not a calibration measurement, but the sign and the size of the
discrepancy are decisive for the practical question: an offline margin of ~+0.001
does not predict a leaderboard gain, and the ensemble is not an enhancement.

`scripts/goal_paired40.py` writes `artifacts/goal3/paired40.json`: every candidate
re-scored from its own fold-local bundle with one fixed policy
(blend 0.75, fraction 0.66, order by gain) on all 40 splits — selection seeds
42–61 and confirmation seeds 62–81. The confirmation draw was viewed by earlier
rounds and both draws resample one 2,494-paper population, so this is a
robustness count, not 40 independent trials.

| Challenger | Base | Wins | Δ mean | t |
|---|---|---:|---:|---:|
| tabicl-binary | incumbent (BGE g=2 KRR) | **40/40** | +0.01700 | +17.96 |
| ensemble4 | incumbent | **40/40** | +0.01808 | +18.92 |
| deployed recipe (0.75 ft blend) | incumbent | **40/40** | +0.01686 | +13.64 |
| multi-specter kernel | incumbent | 38/40 | +0.01392 | +11.00 |
| tabicl-binary | multi-specter kernel | 31/40 | +0.00308 | +3.46 |
| ensemble4 | multi-specter kernel | 31/40 | +0.00416 | +4.84 |
| deployed recipe | multi-specter kernel | 24/40 | +0.00294 | +2.59 |
| tabicl-binary | deployed recipe | 16/40 | −0.00014 | −0.15 |
| ensemble4 | deployed recipe | 24/40 | +0.00122 | +1.32 |
| ft-title alone | incumbent | 14/40 | −0.00314 | −2.09 |
| ft-title alone | multi-specter kernel | 1/40 | −0.01706 | −9.66 |

Absolute 40-split means: incumbent 0.61096, tabicl-five 0.62205,
multi-specter 0.62488, deployed recipe 0.62782, tabicl-binary 0.62797,
ensemble4 0.62905.

Two conclusions, stated narrowly:

1. **TabICL binary is a real improvement over the sealed Change 07/08 head**:
   it wins all 40 splits with a mean +0.01700 (selection +0.0173 20/20,
   confirmation +0.0167 20/20, worst split +0.0052). It is also better than the
   frozen multi-specter kernel on 31/40 (+0.00308). It is *indistinguishable*
   from the deployed fine-tune blend (deployed wins 24/40, Δ −0.00014).
2. **"Wins on all 40 splits" is neither necessary nor sufficient** for the
   current goal, which remains mean >=0.66 on fixed selection20 plus the
   required confirmation/generalization/reproduction checks. The deployed
   recipe and ensemble4 both beat the old incumbent on 40/40, yet their Public
   order reversed. One observed pair cannot estimate leaderboard noise or
   justify a universal 0.02 replacement threshold; Private remains unknown.

Action taken: the deployed CSV is unchanged
(`8e2d80…`, Public 0.66989). `artifacts/goal3/submission-ensemble4.csv` is
recorded as a candidate whose offline gain did not transfer, and is not
recommended for upload.

#### Correction: AUC is diagnostic, not a universal gate requirement

An actual canonical-metric counterexample on the unchanged fixed20 scored
**0.7213318393 with inclusion AUC 0.5**: probability was constant 0.5 and
gain was the true normalized rating, under the unchanged 0.75/0.66/gain
control. This is explicitly a non-deployable oracle; no labels entered a
candidate pipeline. Artifact: `auc-requirement-counterexample.json`.
It disproves universal necessity of AUC 0.905 without claiming any model can
achieve oracle gains. Historical simulation numbers remain historical.

The diagnostic's custom AUC also mishandled tied scores: actual reproduction
on two constant scores returned 0.0 or 1.0 depending on row order instead of
0.5. The helper now reuses the project's existing sklearn AUC implementation.
This fixes the diagnostic, not the canonical metric or any scored model.

Post-fix verification: three AUC tie/row-order/single-class regressions passed.
The actual CLI wrote a separate `ceiling-analysis-tie-corrected.json` in
8.81 s, peak RSS 151,312 KiB, zero swaps. Its baseline remains 0.6186895756,
exact non-deployable oracle 0.7515701444 and fixed-66% oracle 0.7213318393.
Historical `ceiling-analysis.json` was not overwritten; neither artifact is
a deployable candidate or a reason to stop the open architecture search.

#### Joint pair-crossencoder pilots completed; no promotion

All four matched seed-42/43 pilots are complete. Each uses 197/298 selected,
inner-only epoch choice and fresh full-fit refits, source SHA `38a32133…`.

| Pair input / reference anchor | Mean score | Q | R | Inclusion AUC |
|---|---:|---:|---:|---:|
| Title / fitting rating | 0.61909840 | 0.50535276 | 0.79892283 | 0.78944070 |
| Title / fixed origin | 0.61736347 | 0.50512106 | 0.79374148 | 0.78922446 |
| Title + available abstract / fitting rating | 0.61267289 | 0.49993219 | 0.79106899 | 0.77414281 |
| Title + available abstract / fixed origin | 0.61110714 | 0.49786071 | 0.79110990 | 0.77040388 |

The abstract control chose epochs 4/4. Its interrupted dispatch retained the
complete seed-42 receipt and seed-43 inner cache; resume completed the fresh
seed-43 refit in 446.14 s (peak RSS 1,730,020 KiB, zero swaps), then the
two-split receipt aggregated cached folds in 2.22 s without training.
All four trails are below paired frozen mean 0.62909207; none is promoted
to fixed20, and no model-family/coverage ceiling follows.

The same-paper post-choice report `pair-complete-diagnostics.json` includes
all four receipts, covered/missing, venue/year and representative errors.
For rated title -> rated abstract, covered positive recall changes
0.7850 -> 0.7196 on seed 42 but 0.7685 -> 0.7963 on seed 43; missing-query
recall changes 0.8072 -> 0.8675 and 0.8471 -> 0.8000. Missing queries can
still read covered references, so those strata are not pure source ablations.
Corpus-v4 remains frozen at 52.88%; the newly verified v5 was not used.

Integrated verification after these changes: **251 tests passed**, including
pair/graph/retrieval leakage, metadata proofs, metric/split/gate and submission
contracts, in 2.68 s, peak RSS 347,560 KiB, zero swaps. These tests supplement
the actual CUDA pilots and metadata-builder/consumer smokes; they do not
replace fixed20 qualification. No submission was changed or uploaded.

#### Next architecture registration: autoregressive slate construction

Hypothesis: previous models learn per-paper ratings and attach a fixed
selection policy; they do not learn a sequential choose/stop decision from the
canonical Q/R objective. The next model is a small pointer/GRU slate decoder
over frozen title features, not another encoder/kernel substitution.
It selects unique papers in order and emits a learned STOP, with no fixed
66% requirement or minimum-count fallback.

Planned matched pilot: seeds 42/43, hidden 64, dropout 0.1, AdamW 0.001,
weight decay 0.01, gradient clip 1, at most 20 inner-selected epochs and
eight fitting-only episodes/epoch. Episode sizes alternate 298/596; a
four-episode cycle alternates test-like venue quotas and uniform fitting-group
pools, preserving ICLP training exposure. Whole normalized-title groups are
unique per episode. Feature scaling remains fold-fit-only; there is no
unsupervised fitting on test/query metadata.

Teacher plans use only each training episode's labels and canonical metric:
best true-grade prefix, with set-valued targets for equal-grade candidates.
After five warmup epochs, self-critical training adds 0.1 times exact-metric
policy-gradient loss; the matched imitation-only decoder omits that term.
The stochastic/greedy reward difference never reads inner/outer labels.
Inner labels choose the earliest best epoch, then a fresh full-fit model is
trained before outer scoring. Query decoding sees features, never labels.
Shared implementation contract: `local://slate-decoder-contract.md`.
This is **proposed, not yet implemented or piloted**. A small actual CUDA
smoke must exercise both teacher and policy-gradient paths before the pilot.

Method provenance: the new implementation uses the pointer-selection idea of
[Vinyals et al., Pointer Networks (2015)](https://arxiv.org/abs/1506.03134)
and a sampled-versus-greedy reward baseline from
[Rennie et al., Self-critical Sequence Training (2016)](https://arxiv.org/abs/1612.00563).
No paper-provided code, model predictions or external rating outputs are
pipeline inputs; this is a local implementation trained on fitting labels.
The primary PyTorch 2.14 GRUCell and sample/log_prob REINFORCE documentation
was checked; the existing pinned runtime/lockfiles remain the dependency source.

A metadata-only sampler preflight verified both pilot seeds' inner/full fit
pools have 1,888/2,186 distinct title groups, enough for every 596-paper
test-like quota (CAV 218, LICS 188, KR 152, LPNMR 38). ICLP retains 449
distinct fitting groups for the uniform-pool episodes. No episode size or
venue quota had to be silently reduced. Receipt: `slate-episode-feasibility.json`.

#### User update: local-only pseudo-labels permitted

The user explicitly allowed pseudo-labels with **local-only** inference.
This supersedes any earlier blanket exclusion of pseudo-label generation,
not the ban on external LLM/API ratings, remote prediction services or
coding-assistant-generated experiment ratings. Each stage's teacher must fit
only its fitting labels; filters, weights and epoch/policy choices remain
inner-only. Declare/checksum the unlabeled pool, teacher revision/configuration,
local inference outputs and provenance. Keep synthetic labels separate from
researcher ratings and original data. Visible test/query-pool use still needs
the existing conditional transductive basis and exact local pool simulation.
No prior score is retroactively evidence for a pseudo-label model.

#### Slate implementation and exercised infrastructure smoke

Both implementation slices delivered. Parent integration corrected original-row
oracle indices, the exact-manifest guard and actual command provenance, removed
an unnecessary two-size API restriction and copy/wiring-only tests. Actual
CPU-model replays exposed an in-place autograd mask error and a teacher loss
that normalized only over candidates, omitting STOP. Both were fixed before
pilot scoring. The STOP regression failed-before (0.0 versus expected
2.5789643) and passed-after; 69 focused tests passed using the actual PyTorch
runtime, including real teacher/self-critical backward passes.

Actual CUDA smoke: seed 42, two epochs, two episodes/epoch, warmup zero,
self-critical mode. This deliberately exercises both gradient paths; it is
not the registered 20-epoch/eight-episode pilot. Inner chose epoch 2, then a
fresh full-fit refit scored **0.4686382321**, Q 0.4985592923, R 0.4421052632,
104/298 selected. Receipt: `slate-self-critical-smoke.json`.
Elapsed 15.39 s, peak RSS 1,679,644 KiB, zero swaps; actual full-fit CUDA
allocated/reserved maxima 262,635,520/268,435,456 bytes.
Source SHA `e67eb1a964585055b52a1e87208087fb2c8aef8b986bcb28d0ebf96b6080f706`,
all 16 source inputs checksum-verified and snapshotted under that digest.
The matching proper self-critical/imitation-only pilots now proceed with the
registered 20 epochs, eight episodes and five warmup epochs. No local
pseudo-label dataset is used by these pilots; that new permission is a
separate available search direction, not retroactive evidence.

Local-only pseudo-label data feasibility (no teacher inference or model score):
fit-bound cached OpenAlex title searches provide only **27 inner / 28 full**
new normalized titles per pilot split after excluding every original
train/test title. Cached exact-ID/title/year-bound S2 reference shards provide
**428 single-ID titles**, but their subjects are ICLP-only and the old shard
files lack HTTP/license snapshots. These are candidate-pool audits, not
accepted pseudo-label datasets or evidence of a useful student.
Receipts: `local-pseudo-pool-feasibility.json` and
`local-pseudo-reference-pool-feasibility.json`. No held-out/test-bound queries,
network calls or source ratings were used by either audit.

Broader public-title acquisition remains a proposal, not another active model
run. DBLP documentation returned an anti-bot challenge and its robots file
disallows search/JSON; no bypass/API crawl was attempted. Crossref's
[public API access documentation](https://www.crossref.org/documentation/retrieve-metadata/rest-api/access-and-authentication/)
explicitly permits anonymous metadata access, with public concurrency 1 and
rate-limit response headers. Its
[metadata terms](https://www.crossref.org/documentation/retrieve-metadata/rest-api/)
permit bibliographic reuse but distinguish abstract rights. One five-record
title-only CAV query returned matching container metadata; its fuzzy query's
330,602 total-results is **not** an exact CAV corpus count. A future pool must
post-filter actual container/year metadata, freeze raw responses/checksums,
exclude original normalized-title groups, record selection bias and use only
local fold-fitted teachers. Existing S2/OpenAlex 429 stops remain in force.

#### Initial flat-action slate pilots (completed; rejected)

The registered two-split runs completed without a resource failure. Neither
is promoted; canonical score is far below paired frozen 0.62909207.

| Training mode | Mean score | Q | R | Selected, seed 42/43 | Inner epochs |
|---|---:|---:|---:|---:|---:|
| Self-critical | 0.28149306 | 0.65655964 | 0.18006545 | 34 / 43 | 18 / 20 |
| Imitation only | 0.30482055 | 0.65152451 | 0.20083174 | 36 / 52 | 18 / 17 |

Elapsed 355.42/297.38 s, peak RSS 1,700,944/1,538,600 KiB, zero swaps.
Receipts: `slate-self-critical-pilot.json`, `slate-imitation-pilot.json`;
source remains `e67eb1a9…`. Post-choice `slate-pilot-diagnostics.json`
records venue/year, covered/missing and representative errors. False
exclusions are 158/156 and 157/149: learned early stopping loses recall.
There is no minimum-count/fraction override and no submission change.

One concrete optimization hypothesis remains to diagnose before abandoning
this model: summed probability mass of many tied-grade candidates can be high
while a single STOP action still outranks every individual paper. A low
teacher event loss therefore need not agree with greedy continuation. This
is a hypothesized explanation of the real collapse, not yet a proven causal
attribution for the trained weights. A cardinality-independent continue/stop
factorization must pass a controlled regression and a fresh matched pilot
before any improvement claim; it will not enforce a selected count.

#### Cardinality-aligned STOP correction (registered before new scoring)

A controlled real-CPU-model regression reproduced the mismatch without
using any real paper/held-out labels: all candidates had identical features
and grade 5, with a fixed positive STOP margin. The per-continue-step teacher
penalty fell from **0.92684237 to 0.26102704** when the tied candidate count
grew from 3 to 30, although greedy would stop immediately in both cases.
This demonstrates the loss/decode mismatch, not its causal share in the
trained pilot's errors.

The cutover uses a two-stage law:
`P(STOP)=sigmoid(stop_energy - max_remaining_paper_energy)` and
`P(paper)=(1-P(STOP))*softmax(remaining_paper_energies)`.
Teacher grade-mass and STOP losses, and stochastic trajectories, use this
same law. Greedy first takes the continue/STOP mode, then the conditional
paper mode, preserving the original energy-based greedy decision without
forcing a count. When no paper remains, STOP is the sole legal action.

No new hyperparameter, score threshold, selected fraction, encoder or data
change. Re-run the same registered 20-epoch/eight-episode/five-warmup
self-critical and imitation controls on seeds 42/43 after a failing-before/
passing-after cardinality test and real CUDA smoke. The original `e67eb1a9…`
sources/receipts remain immutable; new candidate names and source/cache hashes
separate the corrected model. No pseudo-labels are introduced by this fix.

The correction is implemented. **71 focused tests passed** in the actual
PyTorch runtime, including the failing-before/passing-after tied-pool teacher
penalty and STOP probability/gradient invariants, exhausted-pool STOP and actual
teacher/self-critical backward paths. A real seed-42 CUDA smoke (two epochs,
two episodes, zero warmup) completed inner selection plus fresh full refit:
score **0.5689223184**, Q 0.4115727443, R 0.9210526316, **255/298 selected**.
This is only infrastructure/scored exposure, not a competitive result.
GNU time: 13.40 s, peak RSS 1,677,080 KiB, zero swaps; full-fit peak CUDA
allocated 173,716,992 bytes. The registered matched pilots subsequently
completed sequentially, each within its 1800-second service deadline and the
unchanged 6G/no-swap/200%-CPU/32-task/0.6-GPU guard.

Receipt: `artifacts/goal3/slate-factorized-smoke.json`. All 16 scored source
files were checksum-verified and preserved under source snapshot
`0a07e54cd4fcf891e503551f15b16cd53cc19913b47186ee1d894bfa310ad5f3`,
with source commit `1640b5fa4d549949938cfaf8ca1c52cc02b9ab88`.

Both corrected matched pilots completed. Their **identical selected refits**
score 0.4061655237 mean, Q 0.5210485663, R 0.3340605400; seed-42/43
scores are 0.3996055425/0.4127255049 with 72/91 selected. Inner validation
chose epoch **1 for both seeds/modes**, before self-critical warmup ended;
therefore the chosen full refits contain no policy-gradient episodes. This
does not isolate an effect of reinforcement learning in the selected models.
The two-split frozen control remains 0.6290920701. Neither corrected mode is
promoted; no further small slate ablation is registered without a new strong
hypothesis. The correction's invariant is verified, but under-selection persists.

Self-critical/imitation GNU time: 199.74/184.61 seconds, peak RSS
1,673,316/1,610,820 KiB, zero swaps. Same `0a07e54c…` source snapshot as the
smoke. `artifacts/goal3/slate-factorized-pilot-diagnostics.json` records
post-selection venue/year/abstract-coverage summaries and representative errors.
The two chosen refits exclude 130/125 worthwhile papers; these are scoring-only
observations, not a new ordering policy or training inputs. Title inputs cover
all rows; this negative result says nothing about abstract utility.

### Fully local instruction-conditioned teacher (registered, piloted 2026-11-06; rejected)

After finishing and rejecting the registered slate pilots, the next
architecture is a frozen instruction-model classifier that jointly reads a
query title and twelve fitting-only rated reference titles. Hypothesis:
pretrained textual/instruction semantics may add information that the previous
frozen-vector/small-head models did not learn from roughly two thousand
ratings. This is not another encoder/head substitution within those models.

Use `Qwen/Qwen3-4B-Instruct-2507`, revision
`cdbee75f17c01a7cc42f958dc650907174af0554`, published Apache-2.0 weights.
The selection basis is native compatibility with the installed Qwen3 runtime,
public pinned provenance and a 4B NF4 memory budget, **not model-card benchmark
or LLM-judge results**. Primary sources:
[pinned model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/README.md),
[pinned license](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/LICENSE).

The latest user permission authorizes local-only pseudo-labels. All teacher
inference will be local and offline; downloading public weights is separate
from prediction and sends no experiment data. Coding subagents use
`opencode-go/deepseek-v4.1-flash` as explicitly requested and independently
confirmed by both children; those assistants never supply experiment ratings.
Two incorrectly routed generic agents were cancelled before replacement;
the existing `osf-apply` DeepSeek override is used without changing settings.

Registered pilot: frozen BGE cosine retrieval, canonical minimum-string-ID
representative per fitting title group, twelve label-blind neighbors, fixed
generic personal-preference prompt, title-only inputs, batch one, max 2048
tokens, no silent truncation, no free-text generation. Five digit next-token
logits yield conditional grade probabilities; unconditional digit probability
mass is retained as a diagnostic. NF4 double quantization/bf16 inference,
no KV reuse across queries, GPU fraction <=0.6. Same-context neutral control
replaces all reference labels with constant 3. Fit/query normalized-title
groups remain disjoint in every separate stage request.

The inner-only policy grid uses selected fractions
`[.4,.5,.6,.66,.7,.75,.8,.9,1]` and existing ordering weights
`[0,.5,.75,1]`, with canonical evaluation and deterministic first-best ties.
Save the choice before fresh full-outer-fit reference conditioning and outer
scoring. Screen seeds42/43, not a gate claim. Query titles are inference
targets only; no query pseudo-label is fitted back into a student and no
transductive fitting population is introduced in this pilot. A student or
independent unlabeled training pool is **not implemented/used yet**.

An isolated `runtimes/local_teacher` environment is installed: torch
2.14.1+cu126, transformers5.20.2, bitsandbytes0.50.2, accelerate1.15.0,
with generated `uv.lock`. The existing GPU environment is unchanged.
Bootstrap completed in 4.97 s, peak RSS 66,232 KiB, zero swaps.
`scripts/goal_local_teacher_download.py` streams checksum verification against
the pinned remote LFS/Git identities; it never reads researcher data or
queries an inference endpoint. Acquisition completed within its finite
1800-second service guard: **12 files / 8,060,915,998 bytes**, all matched the
pinned remote LFS SHA256 or ordinary Git blob identity. Manifest:
`artifacts/goal3/local-teacher-model.json`, SHA256
`972d96adf05b4392b0bb2c7808bc018c9e3bbd1c37ef35e6f44a15fb24f89940`.
GNU time: 773.02 s, peak RSS 115,412 KiB, zero swaps. Two same-length
weight/config tampering regressions passed. Acquisition source/lock snapshot:
`4d4df9965581b5f4ea7d54c6dc21ffe40ca2afe448c1f70a3c673c1e57c3669c`.

Unused SciPy/scikit-learn dependencies were then removed from this isolated
inference environment; the acquisition snapshot preserves its original lock.
The existing root/GPU environments remain unchanged. A fully offline NF4
runtime forward completed under the 0.6 CUDA fraction: peak allocated/reserved
2,736,731,648 / 2,757,754,880 bytes, last-position logits `[1,1,151936]`,
five single-token class IDs `[16,17,18,19,20]`. GNU time: 14.12 s, peak
RSS 6,343,700 KiB (includes file-backed/mapped pages), zero swaps. Report this
actual RSS, not the misleading tiny systemd peak summary. The enforced 6G
cgroup/no-swap/200%-CPU/32-task/finite-deadline settings were separately checked.
The toy runtime prompt's unconditional digit mass was 0.0000634603; this is a
format diagnostic, not a researcher-prediction score or useful teacher evidence.
No course-label model score or student result exists yet.

Integration review caught a substantive leakage risk **before teacher scoring**:
the delivered dispatcher pooled inner scores across outer folds to select one
global policy. Another fold's inner labels may include the current fold's outer
papers. A synthetic regression failed before the correction (no rejection of
two fold pools). Policy selection now accepts exactly one fold, receives only
that fold's inner labels, and saves a separate choice before full conditioning.
Per-fold request/cache identities remain separate while the enclosing cache
recipe no longer depends on which seed shard is dispatched. No scored receipt
from the pooled-policy implementation was produced.

#### Observed rated-teacher pilot (2026-11-06; rejected)

A pre-existing test helper passed raw query IDs to `build_request`; it was
fixed to build query rows (65 teacher/worker/download tests pass in the
teacher runtime). The registered rated pilot then ran once, seeds 42/43,
inside `systemd-run` (6G/no-swap/200% CPU/32 tasks/3600 s), GPU fraction 0.6:

| Seed | Score | Q | R | Selected | Inner-chosen policy |
|---:|---:|---:|---:|---:|---|
| 42 | 0.55822 | 0.39755 | 0.93684 | 268/298 | blend 0.5, fraction 0.9 |
| 43 | 0.53804 | 0.40322 | 0.80829 | 224/298 | blend 0.75, fraction 0.75 |
| **Mean** | **0.54813** | 0.40038 | 0.87257 | 82.6% | — |

Paired two-split frozen control: 0.62909. Elapsed 8:44, peak RSS 6,231,228 KiB
(mostly mapped weights), zero swaps. Receipt
`artifacts/goal3/local-teacher-rated-pilot.json`; cache
`artifacts/goal/local-teacher/eb9e78882ef6dbd8f2de`.

Post-scoring diagnostic (scoring-only, not a model input): on the outer rows
the teacher's `1-P(grade 1)` AUC is 0.657/0.676, while the plain mean of the
**same twelve retrieved reference ratings** it was shown reaches 0.766/0.730
(inner rows: teacher 0.660/0.683 vs reference mean 0.747/0.737; a rank blend
of the two only lowers the reference mean). The 4B instruction model reads
the rated neighbours worse than an unweighted average of them, so it adds no
usable signal here. The neutral constant-3 control was not run: it can only
attribute an effect whose rated arm is already far below both the frozen
kernel and its own reference average. Not promoted; no student was trained.

## 2026-11-06: evaluation review, data-volume and test-shift diagnostics

Status: **search active; 0.66 offline gate not met.** No model candidate in
this round beat the frozen bundle; the deployed CSV (`8e2d80…`) is unchanged
and nothing was uploaded.

### Evaluation-code review

- `metric.py` re-read against the AGENTS transcription: zero exclusion,
  descending priority with lexical-ID ties, Q over selected ranks only with
  `1/log2(r+1)`, R denominator counted before exclusion, zero-safe F1. No
  defect found; 18 metric-reference/protocol tests pass.
- `policy.apply` mask/order/priority construction and `validate` match the
  submission rules. No defect found.
- **Defect fixed: the gate trusted self-reported fold scores.** `goal.py gate`
  checked seed set, manifest digest and mean-vs-fold consistency, but a
  receipt with edited fold scores would have passed. `goal.py evaluate` and
  `score-predictions` now store each fold's `priorities`; the gate re-scores
  every fold with the canonical metric against the manifest split's IDs and
  labels, errors on ID-set or score mismatch, and reports `rescored: false`
  (cannot pass) for legacy receipts lacking priorities. `tests/test_goal_gate.py`
  now drives the CLI gate with a rescorable label-oracle receipt (passes at
  ~0.72 despite a higher baseline), a +1e-6 fold-score edit, a missing split
  ID and a priority-less 0.9 receipt; the earlier fixture that passed on
  self-reported 0.66 scores was replaced (327 goal tests pass). Smoke:
  `goal.py evaluate --candidate multi-specter` reproduced
  **0.61546** (historical row #8) in 3:05, peak RSS 466,204 KiB; its gate
  output was `rescored: true, passed: false`; the historical
  `runs/multi-specter.json` reports `rescored: false`. Threshold, metric and
  split manifest unchanged.

### Learning curve (multi-specter kernel, seeds 42–49, fixed 0.75/0.66/gain)

Whole normalized-title groups subsampled from each `split.fit`; outer rows
unchanged. `artifacts/goal3/learning_curve.py` → `learning-curve.json`
(2:20, peak RSS 479,596 KiB).

| Fit rows | Score | Q | R | AUC |
|---:|---:|---:|---:|---:|
| 548 | 0.5972 | 0.4771 | 0.7991 | 0.7604 |
| 1,099 | 0.6099 | 0.4867 | 0.8177 | 0.7801 |
| 1,648 | 0.6143 | 0.4910 | 0.8211 | 0.7927 |
| 2,196 | 0.6177 | 0.4934 | 0.8266 | 0.7978 |

The last doubling adds **+0.0078 score / +0.018 AUC**. If that per-doubling
rate held (it is already falling), closing the ~0.04 gap would need several
more doublings of same-distribution researcher ratings. More labels of this
kind help, but neither a few hundred locally pseudo-labelled titles nor the
+298-row deployment refit can plausibly bridge the gate. This is an
extrapolation, not a measured bound.

### Test venue×year shift (metadata only; descriptive)

The test pool is not year-random within venue: KR test rows are 2016–2021
(+7 in 2023, none 2024/25) while KR training is dominated by 2023–2025; LPNMR
test rows are 2017/2019/2022/2024 only. The fixed protocol matches venue
quotas only. `artifacts/goal3/year-matched-diagnostic.json` re-scored existing
fold-local bundles (40 viewed splits) on ~118-row subsamples drawn to the test
venue×year proportions (20 draws/split), against venue-count-only controls:

| Candidate | Year-matched | Venue-only control |
|---|---:|---:|
| incumbent | 0.6209 | 0.6147 |
| multi-specter | 0.6318 | 0.6278 |
| tabicl-binary | 0.6348 | 0.6304 |
| ensemble4 | **0.6373** | 0.6323 |
| deployed recipe | 0.6357 | 0.6316 |

Matching raises every candidate by ~0.004–0.006 but preserves their order;
ensemble4 stays +0.0016 above the deployed recipe. The year shift therefore
does **not** explain the Public reversal (0.65353 vs 0.66989), which is
consistent with Public noise on one 298-row half. Absolute levels are not
comparable to 298-row scores (smaller sets).

Qualitative error review of ensemble4 (selection-fold averages; development
surface only): the most confident false inclusions are mainstream on-topic
tool/theory titles rated 1, and the worst misses are niche titles rated 4–5.
No venue, year, title-form or paper-type pattern was visible that a further
feature could target.

### Ensemble4 with per-fold inner-selected policy (fixed20; rejected)

Hypothesis: averaging four members changes score spread/calibration, so the
best operating point may differ from the 0.75/0.66 control. `scripts/goal_nested_ensemble.py`
keeps the equal-weight ensemble4 members and, per outer fold, picks
(fraction 0.50–0.90 step 0.02) × (blend 0, .25, .5, .75, 1), order by gain,
on that fold's grouped 298-row inner holdout. Inner member predictions come from
models fitted on inner-fit labels only: new `goal_tabular.py --inner` runs for
both TabICL members (`tabicl-{binary,five}-inner.json`, GPU, 2+2 threads
after an OpenBLAS thread-limit failure under `TasksMax=32` was fixed by
`OPENBLAS/OMP/MKL_NUM_THREADS=2`), a cached inner kernel fit
(`kernel-inner-predictions.json`) and the fine-tune member's existing inner
predictions at its inner-chosen epoch (mildly optimistic; disclosed).

| | Mean | Q | R | Selected |
|---|---:|---:|---:|---:|
| ensemble4, fixed control | 0.62280 | — | — | 66.1% |
| ensemble4, inner-selected policy | **0.61806** | 0.52704 | 0.75375 | 57.3% |

Paired −0.00474 (t interval −0.0082/−0.0012, descriptive), 7 wins/12 losses.
The gate re-scored the receipt (`rescored: true, passed: false`). Inner
selection on 298 rows systematically prefers too-small fractions (mean 0.57)
and trades R for Q; a post-hoc kernel-only replay shows the same (0.61560,
fraction 0.585 vs fixed 0.61869), so it is the noisy single-inner policy
search, not the ensemble members. A fixed operating point remains better
than per-fold policy search at this inner size. Receipt
`artifacts/goal3/ensemble4-nested-policy.json`.

### Venue-coupled multitask kernel (fixed20; rejected)

Hypothesis: topic preferences differ by venue, so add `b·(K_sem ∘ same-venue)`
to the multi-specter kernel (shared topic effects plus venue-specific ones,
without the data loss of separate per-venue models).
`artifacts/goal3/venue_coupled_kernel.py` → `venue-coupled-kernel.json`
(10:57, peak RSS 474,296 KiB), fixed 0.75/0.66/gain policy:

| b | Mean | AUC |
|---:|---:|---:|
| 0 (reproduces frozen) | 0.61869 | 0.7982 |
| 0.5 | 0.61568 | 0.7917 |
| 1.0 | 0.61374 | 0.7878 |

Monotonically worse: the rater's topic preference looks shared across venues,
and localizing similarity by venue only removes effective training data.

### Confident-learning label-noise pruning (fixed20; rejected)

Hypothesis: rater noise in the fitting labels hurts the kernel heads. Inside
each outer fold, five grouped folds over `split.fit` give out-of-fold
`P(Label>1)`; the fitting rows with the largest `|1[Label>1] − P|` are dropped
before the usual multi-specter fit (outer labels never used).
`artifacts/goal3/confident_learning.py` → `confident-learning.json`
(13:36, peak RSS 459,604 KiB):

| Dropped | Mean | AUC |
|---:|---:|---:|
| 0% (frozen) | 0.61869 | 0.7982 |
| 5% | 0.61904 | 0.7995 |
| 10% | 0.61674 | 0.7937 |

5% is +0.00035 with 10/20 wins: noise. 10% hurts. The "noisy" rows behave
like real, if idiosyncratic, preference rather than removable errors, which
matches the qualitative error review above.


## 2026-11-06 (later): is the offline proxy wrong? Typicality and cross-fit policy

Status: **search active; 0.66 offline gate not met.** Deployed CSV (`8e2d80…`)
unchanged; nothing uploaded. Public numbers below are user-reported feedback,
printed next to offline numbers only; none entered a fit or a choice.

### Offline-vs-Public level and ranking (`artifacts/goal3/offline_public_gap.py`)

Receipt `offline-public-gap.json`. On the 40 viewed splits:

| Submission | Offline mean40 (sd) | Best offline split | Public | Public − mean |
|---|---:|---:|---:|---:|
| Change 07 incumbent | 0.6110 (0.0158) | 0.6416 | 0.66303 | +0.052 (z 3.3) |
| Deployed recipe | 0.6278 (0.0180) | 0.6605 | 0.66989 | +0.042 (z 2.3) |
| Ensemble4 | 0.6290 (0.0163) | 0.6658 | 0.65353 | +0.024 (z 1.5) |

- **Level:** every Public score sits at or above the best of 40 offline splits.
  All submissions are scored on the *same* 298 Public papers, so this common
  offset is close to one observation, not three. Label-free explanations
  measured here are small: estimated test `Label>1` rate 0.620 vs offline
  0.605 (score is uncorrelated with that rate, r=0.01); estimated test mean
  grade +0.03 → about +0.005 score (split score correlates 0.85 with the mean
  grade of a split's positives); the year-matched diagnostic gave +0.004–0.006;
  the +298-row deployment refit is worth roughly +0.003 by the learning curve.
  The remaining ~+0.03 is consistent with a favourable Public half and/or
  unobserved `P(Label|X)` shift; neither can be separated without labels.
  [INFERENCE] Private, the other half, may well score below Public.
- **Ranking:** offline orders small differences poorly. Change 07–10 CSVs
  (Change 08 protocol: historical-full 0.6006, Qwen 0.6001, SVM 0.5986, KRR
  0.5953, classical-char 0.5893) have Public order KRR > SVM > historical-full
  > Qwen > char, Spearman ≈ 0.1; only the large classical-char deficit agrees.
  Ensemble4 − deployed is +0.0012 offline (paired sd 0.0059) but −0.0164 on
  Public. Public itself is one 298-paper draw, so Public differences of
  ~0.01–0.02 between near-equivalent submissions are also not resolvable.
- **Ensemble4's Public drop is a paired effect, not the common offset.** Its
  test disagreement with the deployed CSV matches offline (9.5 vs 8.9
  selection swaps per 298 rows; priority Spearman 0.959 vs 0.958), so no
  deployment-path anomaly is visible. Offline, ensemble4 − deployed on
  selection20 is +0.0017 (sd 0.0061, worst split −0.0094); Public −0.0164 is
  beyond every offline split. Against the Change 07 KRR anchor, every Public
  advantage is below its offline advantage: historical-full +0.005→−0.005,
  SVM +0.003→−0.002, Qwen +0.005→−0.006, classical-char −0.006→−0.037,
  deployed +0.017→+0.007, ensemble4 +0.018→−0.010 (offline protocols differ
  between Change 08 and goal rows; Public points share one half and are
  correlated). Consistent with winner's-curse shrinkage from repeated selection
  on the same splits and/or a test shift hitting newer members (TabICL reads
  raw year); six correlated points cannot separate these.
- Consequence: the offline mean is a biased-low absolute proxy for the Public
  number and resolves only differences of roughly ≥0.01. The gate is unchanged;
  offline 0.66 is not "Public 0.66", and a third party's Public 0.682
  (user-reported) does not translate into any offline score.

### Prior-session stacked TabICL (fixed20; rejected)

`goal_tabular.py --stack` (OOF multi-specter gain/prob appended to the PCA
views; launched by an earlier session, completed here): binary **0.61985**
(AUC 0.8083) and five-class **0.61883** (AUC 0.8093) vs unstacked binary
0.62164 / five 0.61537. Higher AUC, lower canonical score for the binary head.

### Typicality ("niche vs mainstream") features (fixed20; rejected)

Hypothesis from the ensemble4 error review: false inclusions are mainstream
titles, misses are niche titles. Screen `typicality_screen.py` →
`typicality-screen.json`: mean cosine to the k=5/20/50 nearest fit titles and
cosine to the global/venue fit centroids (BGE/Qwen/SPECTER2 averaged). These
correlate *positively* with the label (ρ 0.06–0.13), are already reflected in
the kernel probability (ρ 0.18–0.29) and are uncorrelated with its residuals
(|ρ| ≤ 0.025). `goal_tabular.py --binary --typicality` adds the five features,
fit rows excluding their own title group: **0.62071** (Q 0.4941, R 0.8356,
AUC 0.7951) vs 0.62164, Δ −0.00092, 6/20 wins. 1:41 wall, peak RSS 1.90 GB.

### Cross-fitted policy selection (fixed20; flat)

`scripts/goal_crossfit_policy.py` → `crossfit-policy.json`. Per outer fold,
5 grouped folds over the whole `split.fit` give OOF kernel predictions; 105
policies (fraction 0.50–0.90 × blend {0,.25,.5,.75,1}, order by gain) are
scored on 100 venue-quota 298-row subsamples of that OOF pool; the best is
applied to the unchanged outer predictions. **0.61930** (Q 0.5116, R 0.7862,
60.8% selected) vs fixed 0.75/0.66 0.61869: Δ +0.00061, 10 wins/9 losses,
t interval −0.0020/+0.0032. 3:04 wall, peak RSS 0.40 GB.

This removes the loss of the 298-row nested search (0.61560) but adds nothing:
the OOF pool picks 0.56–0.66 (mode 0.60), and the best OOF policy beats the
control by only +0.000–0.006 on the OOF pool itself. The policy surface is
flat near the control; policy choice is not where the missing ~0.04 lies.

## Round 3 (2026-11-06): see `experiments/goal-round3.md`

Shift20 instrument (venue × year matched to test metadata) plus a registered
"better than deployed" rule. Shift20 reproduced the Public order of the three
submitted recipes; selection20 did not. Shift weights, self-training,
no-year TabICL, 3-seed fine-tune bagging, bge-large and SimCSE adaptation were
all below the rule (best +0.0010 / +0.0013). Deployed CSV unchanged.

## Round 4 (2026-11-06): see `experiments/goal-round4.md`

Qwen3-Embedding-4B QLoRA fine-tune on all 20 selection folds: strongest single
fine-tune (0.6121, AUC 0.802) but as a blend member −0.0020 (replacing the BGE
fine-tune) / +0.0001 (alongside it) against the deployed recipe; rejected.
Its 4-fold early lead (+0.005) vanished over 20 folds. Deployed CSV unchanged.
