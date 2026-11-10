# Goal round 4 — QLoRA decoder-embedding member (2026-11-06)

Status: **registered before any 20-split score.** Instruments, decision rule and
0.66 selection20 gate are unchanged from `goal-round3.md` (selection20 digest
`b72343ca…`; shift20 seeds 100–119; rule: both paired Δ ≥ +0.010 with ≥ 14/20
wins and mean Δ ≥ +0.015 against the deployed recipe).

## Range of everything measured so far (selection20 unless stated)

| | Selection20 mean | Source |
|---|---:|---|
| Lowest full-20 fine-tune | 0.57539 (`ft-title-f10`) | `goal.md` #12 |
| Change 07 incumbent | 0.60348–0.60437 | `goal.md`, round 3 |
| Deployed recipe (Public 0.66989) | 0.62109 | round 3 baseline |
| Best selection20 point estimate | **0.62308** (six-member rank ensemble) | `goal-lessons.md` |
| Best shift20 | **0.64084** (3a, 3-seed BGE bag) | round 3 |
| Gate | 0.66 | unchanged |

Every full-20 change since the deployed recipe moved it by ≤ ±0.003; the
inclusion AUC plateau is ≈ 0.80–0.81 across encoders, kernels, TabICL,
fine-tunes, retrieval, graph, slate and teacher architectures.

## Why this member (hypothesis)

Fine-tune committees built only from BERT encoders saturate. Post-hoc
diagnostic on existing bundles (no new fit): a five-member BGE family committee
(base ×3 seeds, bge-large, SimCSE-adapted) in place of the fine-tune member is
+0.0008 / +0.0017, BGE + bge-large +0.0010 / +0.0011 — the same as reseeding.

The one member never run beyond a single split is the **Qwen3-Embedding-4B
QLoRA fine-tune** (`artifacts/goal3/qlora-normalized.json`, seed 42 only). On
that split it is the only single model whose outer inclusion AUC exceeds the
frozen kernel (0.8236 vs 0.8155; BGE fine-tune 0.7848). A seed-42 blend screen
made while preparing this round (development exposure, disclosed; seed 42 is in
selection20):

| Seed 42 only | Score | AUC |
|---|---:|---:|
| deployed (0.75 BGE-ft + 0.25 kernel) | 0.63446 | 0.8146 |
| 0.75 Qwen4B-QLoRA + 0.25 kernel | 0.63833 | 0.8320 |
| 0.375 BGE-ft + 0.375 Qwen4B-QLoRA + 0.25 kernel | 0.63683 | 0.8302 |

One split is not evidence for the rule; it motivates the 20-split run.

## Registered configurations (fixed before their first 20-split score)

Member `qwen4-lora`: `scripts/goal_binary.py --name qwen4-lora-norm` with the
pilot's exact configuration — `Qwen/Qwen3-Embedding-4B` rev
`5cf2132abc99cad020ac570b19d031efec650f2b`, NF4 double-quant BF16 compute,
LoRA rank 8 / alpha 16 / dropout 0.05 on q_proj/v_proj, last-token pooling,
L2-normalized, lr 1e-4, head lr 1e-3, batch 4, max length 96, 3 epochs, binary
BCE + ordinal gain head (weight 0.5), seed 20261029, the pilot's fixed
label-free instruction; epoch chosen on each fold's 298-row inner holdout only.
GPU memory fraction **0.6** (the pilot ran at the driver's former 0.7 default;
the default is now 0.6, numerics unaffected).

| ID | Challenger recipe for the rule |
|---|---|
| 5a | 0.75 × `qwen4-lora` + 0.25 × multi-specter kernel (replaces the BGE fine-tune) |
| 5b | 0.375 × BGE fine-tune + 0.375 × `qwen4-lora` + 0.25 × kernel |

Both are judged by the unchanged rule; two looks are disclosed as multiple
comparisons. Fixed policy blend 0.75 / fraction 0.66 / order by gain.
Runs: `scripts/goal_round4_chain.sh` (guarded services, one at a time), then
`scripts/goal_decision.py --challenger 5a-qwen4|5b-qwen4-bge`.

### Infrastructure amendment (before any new score)

The first launch ran all 20 folds in one worker process. Fold 42 completed
(594 s; identical configuration to the pilot), then fold 43's 4-bit load hit
CUDA OOM under the 0.6 cap: ~2.5 GiB of the previous fold was still allocated
in that process. Amended: **one guarded service and one worker process per
fold** (`--seeds <s>`, `RuntimeMaxSec=1800`), merged by
`scripts/goal_round4_merge.py`, which refuses mismatched spec, source hash,
protocol digest or missing seeds. The completed fold-42 cache was reused after
the driver's own validator accepted it (same fold digest and source hash).
Configuration and scoring are unchanged.

## Results (selection20; 20 folds, ~10 min per fold)

Receipts `artifacts/goal4/decision-{5a-qwen4,5b-qwen4-bge}-selection.json`
(the gate re-scores them: `rescored: true, passed: false`); member bundle
`artifacts/goal4/qwen4-lora-selection.json`. Fold 42 reproduced the pilot
exactly (0.63029).

| Recipe | Selection20 mean | Paired Δ vs deployed (W/L) | Accepted |
|---|---:|---:|---|
| Deployed (baseline) | 0.62109 | — | — |
| QLoRA member alone | 0.61210 (AUC 0.8024) | −0.0090 (2/18) | — |
| 5a 0.75 QLoRA + 0.25 kernel | 0.61907 | −0.0020 (8/12) | no |
| 5b 0.375 BGE-ft + 0.375 QLoRA + 0.25 kernel | 0.62123 | +0.0001 (11/9) | no |

Post-hoc diagnostics (not registered, not judged): 0.5 QLoRA + 0.5 kernel
0.62089 (−0.0002); ensemble4 plus the QLoRA member at equal weight 0.62303
(+0.0019, 10/20) vs ensemble4 0.62280.

- The first four folds looked positive (+0.0046 / +0.0052, AUC +0.010); the
  other sixteen erased it. Another instance of a 1–4-split screen that does
  not survive 20 splits.
- The member is the strongest single fine-tune measured (0.6121 vs BGE
  fine-tune 0.5997, AUC 0.802 vs 0.785) but its errors overlap the kernel's:
  inclusion AUC of the blend stays at the ≈0.80–0.81 plateau.
- Inner epoch choices 3/2/1 = 10/7/3 folds.
- **Shift20 was stopped before its first fold completed**: both recipes
  already fail the selection criterion (Δ ≥ +0.010 with ≥ 14 wins), so the
  rule outcome is fixed; the 3.3 h run would not change it. No shift20 score
  exists for round 4.
- No CSV generated; the deployed CSV (`8e2d80…`) stays. Nothing uploaded.
