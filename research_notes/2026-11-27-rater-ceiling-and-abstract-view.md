# Rater ceiling and abstract view (2026-11-27)

One-session deep check of whether the 0.69 target is reachable from v4a (`ord-rkhs-2ft_ensemble`, cross-fit 0.6645),
and of the one information source that had never been tested against v4a with strong encoders: the abstracts.
Training labels only, seed-0 folds, no Public feedback, no new submission.

Scripts (run from a working copy that holds `artifacts/` and `_submited_container/ord-rkhs-2ft_ensemble/`, or point
`DM_ROOT` at it):

| Script | What | Runtime | Receipt |
|---|---|---|---|
| `experiments/exp_rater_ceiling.py` | v4a check, rater test-retest, order effect, twin transfer, oracle curve, single-split distribution | 45 s | `artifacts/experiments/rater-ceiling/receipt.json` |
| `experiments/exp_abstract_view_embed.py` (GPU env) | title + abstract embeddings, 4 encoders | ~3-10 min | `artifacts/experiments/abstract-view/tabs_*.npy` |
| `experiments/exp_abstract_view.py` | pre-declared abstract member vs v4a, title-only control, bootstrap | 3.5 min | `artifacts/experiments/abstract-view/receipt.json` |

## 1. How far is 0.69? (rater ceiling on the official protocol)

v4a reproduced: cross-fit 0.6645 (Q 0.5603, R 0.8171), AUC(y > 1) on papers 0.8120.

**Rater test-retest is higher than `research/findings.md` section 2 assumed.** Training pairs by title cosine (mean of
bge-large, e5-large, mpnet; administrative rows excluded):

| Cosine band | Pairs | Rating corr. | Same rating | Same include/exclude |
|---|---:|---:|---:|---:|
| ≥ 0.97 | 12 | 0.92 | 75% | 100% |
| 0.95-0.97 | 10 | 0.66 | 60% | 100% |
| 0.92-0.95 | 45 | 0.83 | 76% | 96% |
| 0.90-0.92 | 33 | 0.73 | 48% | 88% |
| 0.88-0.90 | 65 | 0.65 | 38% | 82% |
| 0.85-0.88 | 245 | 0.58 | 41% | 88% |
| 0.80-0.85 | 1,936 | 0.49 | 39% | 85% |
| exact same normalised title | 6 | 0.79 | 67% | 100% |

The 0.56-0.62 used before mixes truly identical papers with papers that are only similar. On (near-)identical titles the
rater agrees with themself at r ≈ 0.8-0.9.

**Oracle curve.** Ordinal-probit rater with the noise that reproduces a pair correlation r; predictor = latent taste +
extra noise eta; scored with the cross-fit protocol against the real labels (3 draws each):

| r | Perfect-taste oracle (eta 0): AUC / score | eta 0.5 | eta 0.7 | eta 0.9 |
|---:|---|---|---|---|
| 0.56 | 0.884 / 0.688 | 0.840 / 0.663 | 0.812 / 0.650 | 0.784 / 0.634 |
| 0.62 | 0.904 / 0.702 | 0.859 / 0.676 | 0.825 / 0.658 | 0.796 / 0.639 |
| 0.70 | 0.924 / 0.713 | 0.878 / 0.683 | 0.838 / 0.666 | 0.808 / 0.644 |
| 0.80 | 0.959 / 0.735 | 0.904 / 0.700 | 0.869 / 0.680 | 0.828 / 0.657 |
| 0.85 | 0.968 / 0.744 | 0.913 / 0.709 | 0.875 / 0.685 | 0.832 / 0.664 |

Reading:
- Whatever the noise level, score is almost a fixed function of AUC(y > 1): 0.81 → 0.650, 0.85 → 0.670, 0.87 → 0.68,
  0.90 → 0.70. v4a sits about +0.014 above that curve (0.6645 at AUC 0.812) because its ordering inside the selection
  is better than the simulated predictor's.
- **0.69 cross-fit needs AUC ≈ 0.86-0.87, i.e. +0.05 over v4a.** The whole 128-method history moved the AUC by roughly
  +0.01-0.02 (v1 ≈ 0.80).
- The noise ceiling is 0.69-0.74 depending on r, so 0.69 is not ruled out by rater noise. The limit is how much of the
  rater's taste the titles reveal at 2,494 labels (learning curve: about +0.010 per doubling of labels).

**One leaderboard-sized split.** v4a's OOF priorities on 4,000 random 298-row subsets of test-like training rows
(venue ≠ iclp, id ≥ 713): mean 0.631, SD 0.019, 5-95% 0.598-0.661, P(≥ 0.69) = 0.1%. Public scores of the uploaded
models (0.665-0.671) are above this, so the real test splits look easier than test-like training rows. Even so, a
Private ≥ 0.69 depends mostly on the split.

## 2. Hypotheses checked and rejected (training labels only)

- **Order effect ("already read").** If the rater worked through the listing (venue, year descending, surname) and gave
  a later copy of a seen paper a 1, the later-listed member of a near-duplicate pair would be rated lower. It is not:
  at cos ≥ 0.88 the later copy is higher in 44 pairs and lower in 31 (sign test p 0.17). The same holds at every threshold.
- **Twin transfer.** Copying the label of a training paper's most similar paper in the other folds is never better than
  v4a's own OOF decision by more than one pair (cos 0.92-0.95: 0.89 vs 0.86 on 36 papers; cos ≥ 0.95: both 100%), and
  only 6 test papers have a training twin at cos ≥ 0.92. Agrees with `near-duplicate label transfer`
  (`v3c-error-analysis-fixes`).

## 3. Abstract view (`abstract-view`, pre-declared, scored)

Primary `abs4` = RidgeCV on 4 title + abstract embeddings (bge-large, e5-large, SciNCL and SPECTER2-base, the last two
in their native "title [SEP] abstract" format) + venue one-hot → v4a's v1-style 4-threshold ordinal calibration →
added to v4a at weight 0.5. Control `tit4` = same pipeline on title-only embeddings of the closest cached encoders.

| Arm | Cross-fit | Q | R | Test-mix |
|---|---:|---:|---:|---:|
| v4a | 0.6645 | 0.5603 | 0.8171 | 0.6344 |
| v4a + abs4 (primary) | 0.6622 | 0.5601 | 0.8105 | 0.6319 |
| v4a + tit4 (control) | 0.6621 | 0.5567 | 0.8177 | 0.6315 |
| abs4 alone (0 FT) | 0.6260 | 0.5032 | 0.8294 | — |
| tit4 alone (0 FT) | 0.6569 | 0.5373 | 0.8462 | — |

Bootstrap abs4 vs v4a: −0.0023 ± 0.0022, 12/100 wins. **Gate failed** (Δ −0.0023, test-mix Δ −0.0025).

Per-encoder member AUC (y > 1, papers), title + abstract vs title only: bge-large 0.740 vs 0.770, e5-large 0.724 vs
0.772, SciNCL 0.723 vs 0.777, SPECTER2 0.735 vs 0.759. **Adding the abstract lowers every encoder by 0.02-0.05.**
That is evidence the rater judged from the titles. Abstract content is mostly noise for this target, so better abstract
models are not a route to the missing AUC.

## 3b. Error reading and the empirical null (second pass, same day)

**Reading v4a's worst OOF errors** (45 rated-1 papers v4a puts in its top 30%, 45 rated-4/5 papers in its bottom 35%):
the overrated ones look applied / ML / LLM / "explainable" (KR, ICLP), the underrated ones short, terse theory titles
("Higher Lenses", "Curry and Howard Meet Borel"). Neither is a systematic bias: Spearman(title words, inclusion
residual) −0.021 (p 0.30); mean inclusion residual of an applied / ML cue lexicon +0.006 (331 papers), per venue
−0.03 to +0.08 on small counts. v4a is calibrated on both, so these errors are individual rater disagreements.

**Empirical null of a member swap** (`experiments/exp_swap_null.py`, receipt `artifacts/experiments/swap-null/receipt.json`):
every cached OOF variant of v4a's two fine-tune slots that earlier rows judged neutral (GPU replicas, TAPT,
back-translation, distillation, LambdaRank weights, recipe fixes, venue batches; 26 variants) swapped into v4a with
calibration and weights unchanged:

| | Mean | SD | Max |
|---|---:|---:|---:|
| Δ cross-fit | −0.0016 | 0.0011 | +0.0006 |
| Δ test-mix | — | 0.0015 | — |
| Δ blend AUC(y > 1) | — | 0.0005 | — |

- **v4a carries about +0.0016 of optimism:** even its own recipe retrained on GPU (`ft_rank_gpu_bges`) scores −0.0012,
  because v4a's hand-set weights / utility were chosen on these exact members. Consistent with `v4a-nested-leakfree`
  (0.6612).
- Expected best of N neutral variants (normal, SD 0.0011, mean 0): +0.0013 (N 5), +0.0017 (10), +0.0019 (15),
  +0.0021 (20). With many variants tried in parallel, a "winner" at +0.002-0.003 standard Δ is what chance produces.
- Blend AUC barely moves under neutral swaps (SD 0.0005), while 0.69 needs +0.05 (section 1). Judging a candidate by
  its blend AUC change is far less noisy than by the cross-fit score.

## 4. Text for `method-log.md` (append; not edited here because the working copy's log has uncommitted changes)

Diagnostic paragraph (above the table, like the 2026-11-24 TOC diagnostic):

> Diagnostic added 2026-11-27 (no method scored; `experiments/exp_rater_ceiling.py`, receipt
> `artifacts/experiments/rater-ceiling/receipt.json`): rater ceiling on the seed-0 protocol. Near-identical training
> titles (cos ≥ 0.92 of bge-large / e5-large / mpnet) are rated with corr 0.83-0.92 and the same include/exclude
> decision in 96-100% of pairs (exact same title: 6 pairs, corr 0.79), higher than the 0.56-0.62 of
> `research/findings.md` section 2. An ordinal-probit rater oracle scored on the cross-fit protocol gives 0.688-0.744
> for perfect knowledge of the taste (r 0.56-0.85), and score is close to a fixed function of AUC(y > 1): 0.81 → 0.650,
> 0.85 → 0.670, 0.90 → 0.700. v4a (AUC 0.812, 0.6645) is about +0.014 above that curve; 0.69 needs AUC ≈ 0.86-0.87
> (+0.05). No order effect among near-duplicates (later copy higher in 44 pairs, lower in 31 at cos ≥ 0.88, p 0.17); copying a
> twin's label never beats v4a's decision (6 test papers have a twin at cos ≥ 0.92). One 298-row split of test-like
> training rows: v4a mean 0.631, SD 0.019, P(≥ 0.69) 0.1%.

Table row:

| 2026-11-27 | `abstract-view` | Title + abstract embeddings (bge-large, e5-large, SciNCL and SPECTER2-base in "title [SEP] abstract" form; abstract used when > 80 characters and ≠ title, 89.7% of rows; GPU, `experiments/exp_abstract_view_embed.py`) → RidgeCV + venue one-hot → v1-style 4-threshold ordinal calibration → added to v4a at 0.5, pre-declared (`experiments/exp_abstract_view.py`). Q 0.5601, R 0.8105, test-mix 0.6319 (Δ −0.0025); bootstrap −0.0023 ± 0.0022, 12/100 wins. Title-only control in the same pipeline 0.6621. Member alone 0.6260 (0 FT). Adding the abstract lowers every encoder's member AUC (y > 1): bge-large 0.740 vs 0.770 title only, e5-large 0.724 vs 0.772, SciNCL 0.723 vs 0.777, SPECTER2 0.735 vs 0.759. Runtime: embedding ~3 min GPU, screen 3.5 min. Receipt `artifacts/experiments/abstract-view/receipt.json` | 0.6622 | −0.0023 vs v4a | — | dropped (gate failed; the abstract dilutes the title signal: the rater judged from titles) | — |
