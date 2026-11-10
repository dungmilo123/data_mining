# Goal round 3 — shift-aware instrument, robustness, fine-tune and transductive search (2026-11-06)

Status: **registered before any round-3 score.** The 0.66 mean on the fixed
selection20 manifest (`b72343ca…`) remains the user's gate and is reported
unchanged for every candidate. This round adds a second instrument and a
decision rule for "better than the deployed CSV", motivated by
`goal-lessons.md` ("is the offline proxy wrong?"): offline wins of a few
thousandths have not transferred to Public, and the test pool differs from the
training pool by year within venue.

## Instrument

- **selection20**: unchanged manifest, seeds 42–61, venue quotas only.
- **shift20** (new): seeds 100–119, `artifacts/goal/shift-splits.json`.
  Same venue totals (CAV 109, LICS 94, KR 76, LPNMR 19, ICLP 0); within each
  venue, years are allocated in proportion to the visible **test metadata**
  (largest remainder, earlier year first). Only test venue/year are read; no
  test or Public information beyond that. Normalized-title groups stay intact;
  ICLP and train-only venue×years always stay in `fit`. Built by
  `scripts/goal.py manifest --protocol shift`; verification re-checks every
  venue|year cell. The 20 sets cover 1,721 distinct papers (mean pairwise
  overlap 53.6 vs 45.1 for selection20): same 2,494-paper population, not new
  observations, and older cells are reused more often.
- Inner splits inside each outer fit keep the existing venue-quota rule.

## Registered decision rule (fixed before scoring)

Baseline = the deployed recipe re-run on each instrument: 0.75 × fine-tuned
BGE title (`ft-title` recipe, epochs chosen on inner rows) + 0.25 × frozen
multi-specter kernel, policy blend 0.75 / fraction 0.66 / order by gain.

A challenger counts as **better than the deployed CSV** only if all hold:

1. selection20 paired Δ ≥ +0.010 with ≥ 14/20 wins;
2. shift20 paired Δ ≥ +0.010 with ≥ 14/20 wins;
3. mean of the two paired Δ ≥ +0.015.

Thresholds come from the observed transfer record (deployed was +0.017
offline and +0.007 on Public; every challenger at ≤ +0.005 offline lost on
Public); they are not tuned to any round-3 result. A challenger may carry its
own selection policy only when it is chosen without that fold's outer labels.

Usage limits: selection20 may be used for development (disclosed). shift20 is
used only to score a frozen configuration once, never to tune it. Every scored
configuration is appended to `artifacts/goal3/attempt-ledger.json`.

Descriptive only (not part of the rule, not a calibration): re-score the
incumbent, deployed and ensemble4 recipes on shift20 and report whether their
order resembles the user-reported Public order.

## Planned directions (order requested by the user)

1. Instrument above, baselines on shift20.
2. Shift robustness: covariate-shift weights toward the query pool's
   venue×year mix; TabICL without raw numeric year.
3. Fine-tune: multi-seed bagging of the deployed BGE fine-tune; larger encoder.
4. Transductive: the user confirmed (2026-11-06) that unsupervised use of the
   visible test metadata is valid for this competition. Each outer fold's
   evaluation rows play the test pool (titles/venue/year only, never labels);
   deployment uses the 596 test rows identically.

### Registered configurations (fixed before their first score)

| ID | Direction | Configuration | Challenger recipe for the rule |
|---|---|---|---|
| 2a | shift robustness | `goal_round3_kernel.py shiftweight`: multi-specter kernel with fit rows reweighted to the query pool's year mix within venue (add-0.5 smoothing, clip [0.25, 4], mean 1; ICLP weight 1) | deployed with the kernel member replaced |
| 2b | shift robustness | `goal_tabular.py --no-year` for TabICL binary and five-class (venue one-hot, no raw year) | ensemble4 with both TabICL members replaced |
| 3a | fine-tune | `ft-title` recipe at seeds 20261029 and 20261030 plus the original 20261028; each seed keeps its inner-chosen epoch; gain/prob averaged | deployed with the fine-tune member replaced by the 3-seed mean |
| 3b | fine-tune | same recipe on `BAAI/bge-large-en-v1.5` rev `d4aa6901d3a41ba39fb536a557fa166f842b0e09`, freeze 12 of 24 layers (base freezes 6 of 12) | deployed with the fine-tune member replaced |
| 4a | transductive | `goal_round3_kernel.py selftrain`: teacher = deployed recipe fold predictions; student kernel fits fit rows + pseudo-labelled query rows (KRR weight 0.5 on teacher gain; logistic label 1[p≥0.5], weight 0.5·|2p−1|) | deployed with the kernel member replaced |

Component-level paired deltas (e.g. TabICL with vs without year) are reported
as diagnostics; only the recipe column is judged by the rule.

## Results

### Instrument baselines (shift20 built and scored 2026-11-06)

`scripts/goal_round3_baselines.sh` (guarded service; 9:20 wall incl. the
20-fold BGE fine-tune) then `scripts/goal_decision.py --challenger X`
(receipts `artifacts/goal4/decision-*.json`). Paired against the deployed recipe:

| Recipe | selection20 mean | Δ (wins) | shift20 mean | Δ (wins) | Public (user-reported) |
|---|---:|---:|---:|---:|---:|
| Deployed (baseline) | 0.62109 | — | **0.63959** | — | 0.66989 |
| Ensemble4 | 0.62280 | +0.0017 (13) | 0.63791 | −0.0017 (5) | 0.65353 |
| Incumbent (Change 07 KRR) | 0.60437 | −0.0167 (0) | 0.62518 | −0.0144 (2) | 0.66303 |
| Frozen multi-specter kernel | 0.61869 | −0.0024 (8) | 0.63325 | −0.0063 (0) | — |

Descriptive only, as registered: shift20 orders the three submitted recipes
as Public does (deployed > ensemble4 > incumbent); selection20 ranks ensemble4
first. The shift20 level is +0.019 above selection20 for the deployed recipe.
On shift20 the fine-tune-heavy recipe gains on the kernel (kernel loses 20/20),
i.e. the fine-tuned member transfers better to the older test-like years. Three
correlated points; no threshold or rule was changed after seeing them.

### Registered challengers (rule: both Δ ≥ +0.010 with ≥14 wins, mean Δ ≥ +0.015)

Receipts `artifacts/goal4/decision-<id>.json`; runs via
`scripts/goal_round3_chain.sh` (guarded services, logs under `artifacts/goal4/logs/`).

| ID | selection20 mean | Δ (W/L) | shift20 mean | Δ (W/L) | Accepted |
|---|---:|---:|---:|---:|---|
| 2a shift-weighted kernel in recipe | 0.62203 | +0.0009 (13/7) | 0.63825 | −0.0013 (8/12) | no |
| 2b ensemble4, TabICL without year | 0.62227 | +0.0012 (14/6) | 0.63769 | −0.0019 (5/15) | no |
| 4a self-trained kernel in recipe | 0.61929 | −0.0018 (5/15) | 0.63765 | −0.0019 (8/12) | no |
| 3a 3-seed fine-tune bag in recipe | 0.62208 | +0.0010 (15/5) | 0.64084 | +0.0013 (16/4) | no |
| 3b bge-large fine-tune (freeze 18) in recipe | 0.62101 | −0.0001 (10/10) | 0.63761 | −0.0020 (8/12) | no |
| 4b SimCSE-adapted BGE fine-tune in recipe | 0.61873 | −0.0024 (9/11) | 0.63989 | +0.0003 (10/10) | no |

- 2a: reweighting toward the query pool's year mix does not help on the
  instrument built to reward it (ESS and weight range per fold in the bundle
  `info`). Kernel run time on shift20 was 5:02, peak RSS 0.47 GB.
- 2b: removing raw year changes ensemble4 by −0.0005 (selection) / −0.0002
  (shift); TabICL's year feature is not what costs ensemble4 on shift20.
- 4a: pseudo-labelling the query pool with the deployed teacher and refitting
  the kernel lowers both instruments; the student mostly re-learns the
  teacher's own errors.
- 3a: bagging three fine-tune seeds is the only change so far that is
  positive on both instruments with most splits winning, as expected from
  variance reduction, but at about a tenth of the registered margin. Each
  20-fold base fine-tune took ~17 min.

### 4b registration (after 4a, before its first score)

| ID | Direction | Configuration | Challenger recipe for the rule |
|---|---|---|---|
| 4b | transductive | `runtimes/gpu/dapt_simcse.py`: unsupervised SimCSE on BGE-base (pinned `a5beb1e3…`) over all 3,090 visible titles (train + test, no ratings), 3 epochs, batch 64, lr 2e-5, τ 0.05, seed 20261106; then the unchanged `ft-title` recipe from the adapted encoder | deployed with the fine-tune member replaced |

Rationale: on shift20 the fine-tuned member is what transfers to older,
test-like years; adapting its encoder to the full visible title distribution
is the transductive step aimed at that member. Offline and deployment use the
same corpus, so every fold's query pool is inside it, as at test time.
`scripts/goal_round3_chain_4b.sh` runs it after the main chain.

### 3b amendment (infrastructure failure, before any 3b score)

The registered bge-large run (freeze 12 of 24) hit CUDA OOM in the first
fold under the 0.6 GPU-memory cap (4.67 GiB in use, 4.56 GiB allowed; fp32
weights + AdamW state for 12 trainable layers), on both instruments, after
37 s; no prediction or score exists. Amended configuration: freeze 18 of 24,
i.e. **six trainable layers, the same trainable depth as the base recipe**
(6 of 12); everything else unchanged. Runs after 4b in the same guard.

### 4b amendment (infrastructure failure, before any 4b score)

All-layer SimCSE at batch 64 hit CUDA OOM under the 0.6 cap after 19 s (no
encoder saved). Amended: embeddings and the lowest 6 layers frozen, as in the
`ft-title` recipe; batch, lr, τ, epochs and seed unchanged. A stray driver
briefly launched the 4b fine-tune against the missing encoder; it failed or
was stopped before producing any prediction.

### Outcome of round 3

- **No registered challenger passed** the rule; the best is 3a (+0.0010 /
  +0.0013), an order of magnitude below the +0.010 margin that has any record
  of transferring. None reaches the unchanged 0.66 selection20 gate (best
  selection20 mean this round 0.62227).
- Run costs: bge-large (six trainable layers) 23:56 / 23:51 per instrument,
  peak RSS 2.88 GB; SimCSE adaptation 46 s (loss 0.021 → 0.0004: BGE already
  separates these titles, so the adaptation barely moves the encoder); each
  base fine-tune ~17 min.
- The most informative result is the instrument itself: shift20 reproduces
  the Public order of the three submitted recipes where selection20 did not,
  and it shows the fine-tuned member, not the kernel, carrying the transfer to
  test-like years. Every change aimed at the kernel side (2a, 4a) or at the
  TabICL side (2b) moved shift20 by ≤ 0.002 in either direction.
- Decision: the deployed CSV (`8e2d80…`) stays; no new CSV was generated
  because nothing qualified. Nothing was uploaded.

### 3b submission (user request, 2026-11-06; not rule-qualified)

Generated on explicit user request although 3b did not meet the rule
(−0.0001 selection20, −0.0020 shift20). Recipe: 0.75 × bge-large fine-tune
(freeze 18, all 2,494 labelled rows, epoch 3 = median of the 40 inner-chosen
epochs across both instruments) + 0.25 × multi-specter kernel; blend 0.75 /
fraction 0.66 / order by gain.

```bash
uv run --frozen python scripts/goal.py write-submission --candidate multi-specter \
  --finetune ft-large18 --model BAAI/bge-large-en-v1.5 \
  --revision d4aa6901d3a41ba39fb536a557fa166f842b0e09 --freeze 18 --epoch 3 \
  --weight 0.75 --policy blend=0.75,fraction=0.66 \
  --out artifacts/goal4/submission-3b-ft-large.csv
```

`artifacts/goal4/submission-3b-ft-large.csv`, SHA-256
`6495ba295e97c131f7799d3422ff7b7a39ead0fef7bde0ef70733c50f411d82d`: 596 rows,
393 positive, `validate-submission` clean; 51 s in the guard, peak RSS 2.2 GB.
Versus the deployed CSV: 377/393 shared selections (16 swaps), priority
Spearman 0.961. Test mean P(Label>1) 0.714 vs 0.742 at fold time. Not uploaded;
the deployed CSV remains the recommendation.

### 3a submission (user request, 2026-11-06; not rule-qualified)

3a was the only round-3 change positive on both instruments (+0.0010 / +0.0013,
15/20 and 16/20 wins) but below the registered margin. Recipe: deployed recipe
with the fine-tune member replaced by the mean of three full-data `ft-title`
fine-tunes (seeds 20261028/20261029/20261030), each at the deployed epoch 4;
0.75 × that mean + 0.25 × multi-specter; blend 0.75 / fraction 0.66 / gain.
Seed 20261028 reuses the deployed fine-tune cache exactly.

```bash
uv run --frozen python scripts/goal.py write-submission --candidate multi-specter \
  --finetune ft-title --seeds 20261028,20261029,20261030 --epoch 4 --weight 0.75 \
  --policy blend=0.75,fraction=0.66 --out artifacts/goal4/submission-3a-ft-bag3.csv
```

`artifacts/goal4/submission-3a-ft-bag3.csv`, SHA-256
`a4bf8dc31275e99366106736571e214c7517cfe3461a0feef44be7f669029cd0`: 596 rows,
393 positive, validation clean; 60 s, peak RSS 1.6 GB. Versus deployed: 385/393
shared selections (8 swaps), priority Spearman 0.990. The single-seed
`write-submission` path still regenerates the deployed CSV byte-identically
(`8e2d80…`) after the `--seeds` change. Not uploaded.

**User-reported Public (2026-11-06): 0.66408** for this CSV, versus 0.66989
for the deployed CSV (−0.0058). External feedback only: it changes no model,
threshold, rule or instrument. It adds a sixth case in which a small offline
gain (+0.0010 selection20 / +0.0013 shift20) did not appear on Public; with 8
swapped selections per 596 papers, a ~0.006 Public difference is within the
range already seen between near-identical submissions. Private is unknown.
The deployed CSV remains the recommendation.
