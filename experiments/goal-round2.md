# Goal round 2 — representation search and inclusion-mask diagnostics (2026-10-28)

> **Historical round log.** The attempt cap, closed candidate list and stopping
> rationale below describe this round only. They are evidence, not current
> search limits, not a closed registry and not retry bans. The active gate and
> current search policy are in `experiments/goal.md`.

Status: **historical round; 0.66 offline gate not met.** No candidate in this
round beat the deployed recipe on the fixed selection protocol. The diagnostic
that motivated the round is that `P(Label>1)` mask quality, not ordering alone,
carries most of the remaining headroom.

This file logs the second goal-mode search. The fixed protocol, metric tests
and split manifests are unchanged from `experiments/goal.md`
(selection digest `b72343ca…`, confirmation digest `c4fe5c92…`). All numbers
below are paired means on the identical 20 selection partitions unless stated.
This round counted at most 25 scored variants; 12 were used.

## 1. The decisive diagnostic: mask quality, not ordering

Decomposition on the fixed deployed blend (`0.75*fine-tuned + 0.25*frozen`,
fraction 0.66, order by predicted gain). "Oracle mask" selects exactly the rows
with `Label>1` (64% of a split); "oracle order" sorts by the true gain.

| Construction | Mean score | Q | R |
|---|---:|---:|---:|
| Deployed blend, fixed policy | 0.6212 | 0.495 | 0.835 |
| Same mask, oracle ordering | 0.6421 | 0.522 | 0.835 |
| Oracle mask, model ordering | **0.7349** | 0.581 | 1.000 |
| Oracle mask, oracle ordering | 0.7516 | 0.602 | 1.000 |

Ordering on the current mask can add at most ~0.021. A perfect inclusion mask
with the *current* ordering capability would add ~0.114. In this decomposition,
selection-mask quality is the larger lever; the previous round's conclusion
that "ranking quality is binding" was measured against the wrong counterfactual
(ordering on a fixed mask).

An exact search over label-class subsets confirms the target: recommending all
of `Label∈{2,3,4,5}` and nothing else is optimal on every split (0.7516);
excluding class 2 (only `Label≥3`) drops to 0.6818.

## 2. How much inclusion quality is needed? (simulation, not a gate definition)

Simulation on the real split composition, latent utility `g + σ·ε` (so both the
inclusion AUC and the gain ordering degrade together), best selection fraction
chosen:

| AUC (Label>1) | Spearman(gain) | Best fraction | Mean score |
|---:|---:|---:|---:|
| 0.803 | 0.622 | 0.62 | 0.613 |
| 0.828 | 0.673 | 0.58 | 0.628 |
| 0.853 | 0.726 | 0.58 | 0.647 |
| **0.883** | **0.779** | 0.56 | **0.665** |

Current model: AUC ≈ 0.80, ρ ≈ 0.63. Under this simulation's assumptions the
0.66 score sits near AUC ≈ 0.883. Those AUC/ρ values are scenario outputs, not
necessary conditions: they depend on the latent-utility model and on the
fraction rule, and other architectures or calibration can reach the score at
different AUC/ρ. The only gate is the measured mean on the fixed 20 splits.

## 3. Variant log (this round)

Kernel head = BGE+Qwen+SPECTER2+char+meta unless stated. Every row is scored on
the selection protocol with the frozen policy; AUC/ρ are diagnostics on the same
folds.

| # | Variant | Result | Verdict |
|---:|---|---|---|
| 1 | `multi-all` (add BGE-large + E5-large kernels) | 0.61292, Δ **−0.00254** [−0.0042, −0.0009] | worse (14/20 losses) |
| 2 | `multi-large` (add BGE-large only, 2-seed smoke) | 0.6305 vs 0.6320 | flat |
| 3 | `multi-e5` (add E5-large only) | encoder cached, not promoted after #1 | flat |
| 4 | `multi-specter-ord` (cumulative-ordinal inclusion head) | AUC 0.8038 vs 0.7995; score flat | +0.004 AUC, below noise |
| 5 | supervised word+char TF-IDF logistic head | AUC 0.762; rank mix 0.7977 | no gain |
| 6 | k-means topic LOO prior (k=30/100/300) | AUC 0.740; rank mix 0.7936 | no gain |
| 7 | author target-encoding (LOO mean/max/count) | AUC 0.6319 | weak |
| 8 | venue×year target encoding | AUC 0.6138 | weak |
| 9 | Semantic Scholar citations/influence/references | AUC 0.49–0.52 | no signal |
| 10 | venue-specific inclusion models | AUC 0.7771 | worse |
| 11 | pairwise logistic ranker in kernel space | ρ 0.455, score 0.5783 | much worse |
| 12 | rank-percentile KRR target | AUC 0.8040, score 0.6136 | below squared-loss gain |
| — | abstracts (SPECTER2 title+abstract vs title, covered rows) | AUC 0.7382 vs 0.7482 | worse |

Additional non-scored checks:

- **Semantic Scholar batch metadata** matched 3,047/3,063 supplied ids; title
  citations are uninformative for this label (AUC ≈ 0.49).
- **Test/train duplicates**: no exact or fuzzy title duplicates; two test rows
  (1372↔407, 896↔895) share a real DOI with a train paper. Unusable volume DOI
  contamination affects the remaining pair.
- **Policy**: decision-theoretic prefix selection (predicted `Q`,`R`) 0.5611;
  per-venue quotas 0.6173; within-venue z-scoring 0.6064; oracle prefix 0.6283.
  None beat the fixed fraction in this round.
- **Learning curve** (25/50/75/100% of fit rows) was started but not completed;
  the plateau observed in this round was already visible across model families.

## 4. Why this round stopped (historical)

Six model families evaluated on the same labels (three frozen encoders,
five-class fine-tuned encoder, supervised TF-IDF, topic clusters, ranker,
ordinal kernels) converged to AUC ≈ 0.80 / ρ ≈ 0.63. The new information
sources tested in this round (large encoders, citations, author/venue target
encodings, abstracts, topics) added no measurable gain here. That convergence is
evidence about these families and sources, not an irreducible label-noise
ceiling, and later rounds remain free to test new hypotheses.

Reported context: the deployed CSV scored **0.66989** Public (user-reported),
while the same recipe measured **0.63390** offline. This is one observed
difference between different populations. It does not establish a stable
offline/Public offset, does not show that an offline 0.66 corresponds to any
particular Public score, and is not used to recalibrate the gate.

## 5. Reproduce

```bash
uv run --frozen python scripts/goal.py evaluate --candidate multi-all \
  --out artifacts/goal/runs/multi-all.json
uv run --frozen python scripts/goal.py evaluate --candidate multi-specter-ord \
  --out artifacts/goal/runs/multi-specter-ord.json
uv run --frozen python scripts/goal.py compare \
  --baseline artifacts/goal/runs/multi-specter.json \
  --challenger artifacts/goal/runs/multi-all.json
# new dense caches (GPU runtime, pinned revisions)
runtimes/gpu/.venv/bin/python runtimes/gpu/encode_titles.py \
  --input /tmp/titles.json --output artifacts/goal/embeddings/bge-large.npz \
  --model BAAI/bge-large-en-v1.5 --revision d4aa6901d3a41ba39fb536a557fa166f842b0e09
```

The deployed submission is unchanged: `artifacts/goal/submission.csv`
(SHA-256 `8e2d80024f60545d30e40c20582b2ead83348f9be07e92a491af90da9e8ad118`).
