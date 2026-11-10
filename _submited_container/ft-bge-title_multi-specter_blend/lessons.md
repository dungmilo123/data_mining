# Goal lessons — offline model search (2026-10-28)

Read this before starting a new offline-search goal on this dataset. Everything
below was measured on this repository's fixed protocol (see `goal.md`); numbers
are paired means on identical splits, not independent observations.

Reported outcome: the deployed CSV scored **0.66989** on Kaggle (user-reported,
Public; recorded 2026-10-28). The sealed Change 07 incumbent scored 0.66303.
The offline confirmation mean for the deployed recipe was 0.63390, i.e. **the
offline protocol under-states the reported Public score by ~0.036** and its
absolute level must not be used as a leaderboard prediction.

## What worked (reuse)

| Change | Effect on the offline protocol |
|---|---|
| Sum of semantic kernels: BGE title (g=4) + Qwen3-Embedding-0.6B title (g=4) + SPECTER2 title (g=4) | single-representation → +0.012 |
| Adding character TF-IDF (0.5) and venue/year (0.3) kernels | +0.002 |
| Kernel ridge alpha=1 for gain plus kernel logistic C=1 for `P(Label>1)` | baseline head |
| Fine-tuned BGE title encoder blended 0.75 with the frozen heads | +0.006 over the frozen ensemble |
| Nested (inner-fold) choice of blend weight, epoch and top-fraction | +0.001–0.004, removes hand tuning |

## What did not work (do not repeat without a new hypothesis)

- Kernel bandwidth 2 → 4 (+0.0016) and alpha 0.3 → 1.0: flat surface.
- 5× bootstrap bagging of the kernel ridge: −0.0025.
- SVR epsilon-insensitive gain head: −0.0024. Histogram-GBM on PCA-32 views: −0.011.
- Author-token cosine kernel: +0.0001 (noise).
- Dropping the `iclp`-only training rows: no gain.
- **Abstracts**: SPECTER2 title+abstract block −0.0043 vs title-only; fine-tuning
  on title+abstract −0.0046 vs title-only. Only ~47% of supplied papers have a
  usable abstract. Do not spend another goal on abstract enrichment without a
  new representation idea.
- Fine-tune recipes: freeze-10/lr-1e-5 0.575; lr-2e-5/8-epochs 0.598; merged
  title+abstract fine-tunes +0.0003. The 3e-5/6-epoch/title recipe is the local
  optimum among those tried.
- Policy-only tuning: best possible threshold along the incumbent order adds
  +0.009 (oracle) and +0.0037 in a nested run; ordering oracle on the same mask
  adds +0.023. Ranking quality is the binding constraint, not the cutoff.

## Protocol notes

- Test-like (venue-matched) partitions are ~0.03–0.04 below the reported Public
  score; a gate expressed in offline units must be calibrated against that gap.
- Twenty splits drawn from one 2,494-row population overlap; use a disjoint
  confirmation set (seeds 62–81 were used here) frozen before deployment.
- Only paired differences on identical splits are interpretable; the split-draw
  effect alone moved the incumbent mean from 0.60348 to 0.61589.
- `artifacts/` is git-ignored, so the deployed CSV must be identified by hash:
  `8e2d80024f60545d30e40c20582b2ead83348f9be07e92a491af90da9e8ad118`
  (596 rows, 393 positive priorities). It reproduces byte-identically from a
  clean checkout plus the authenticated Change 10 assets.

## Cost notes (RTX 4060 Laptop, 8 GiB; CPU-only main lock)

- 20-fold title fine-tune, 6 epochs: ~13 min GPU; deploy fine-tune 4 epochs: ~27 s.
- Kernel-ridge evaluation, 20 splits, 1 block: ~1 min; 5 blocks: ~2 min.
- GBM candidate: ~6 min. Full 613-test suite: ~11 min (run once, not per edit).

## Reusable assets and commands

- `artifacts/goal/splits.json` (selection, digest `b72343ca…`) and
  `artifacts/goal/confirmation-splits.json` (digest `c4fe5c92…`).
- Cached vectors: `artifacts/goal/embeddings/{bge-titles,bge-all,specter-title,specter-full}.npz`;
  Qwen vectors from `artifacts/change10/authorized-v1/submission-vectors`.
- `uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py {manifest,evaluate,compare,gate,nested-blend,blend-predictions,finetune,encode-specter,write-submission,validate-submission}`.
