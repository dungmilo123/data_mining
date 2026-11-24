# Method log

One row per method tried. **Append only**: add new rows at the bottom, never edit or delete old
rows. Read this before proposing a method, so nothing is tried twice.

## Rules for adding a row

- Add the row as soon as the method has an offline score, whether it helped or not.
- **Score** is the cross-fit CV score (5 folds, seed-0 folds = `StratifiedKFold(5, shuffle=True,
  random_state=42)`, each fold's cutoff tuned on the other 4, mean over 200 random 298-row subsets;
  `reading_priority.crossfit.crossfit_score`, metric `src/reading_priority/metric.py`).
- **Delta vs best** is the difference against the best method at that time on the same folds: v1
  for the v2 row, v2 (0.6565) for the plateau rows and the v3a row, v3a (0.6597) from then on.
- **Status** is one of: `best`, `kept` (submitted, a candidate or a component), `dropped`.
- If a submission was predicted, give its folder under `_submited_container/`.
- Leave a cell as `—` when the value does not exist. Never fill in a guess.
- **Date**: from the artifact or submission file timestamps where one exists; a range where the
  notes give no date.
- Noise: the SD of one cross-fit score is about 0.007 and seed choice alone moves it ~0.002, so
  deltas of a few thousandths are not evidence.

The rows up to 2026-11-11 were transcribed from the project notes (`CLAUDE.md`); only the four
container scores were re-run (2026-11-11, uv environment, `run.py score`).

## Log

| Date | Method | Idea in one line | Score | Delta vs best | Public | Status | Folder |
|---|---|---|---:|---:|---:|---|---|
| 2026-11-09 | `title-emb_ensemble` (v1) | Ridge + RBF SVR + kNN + logistic regression on 6 title embeddings + title TF-IDF + metadata one-hot; tuned cutoff (nested 5×3 CV 0.652) | 0.6518 | — | 0.66185 | kept (baseline) | `_submited_container/title-emb_ensemble/` |
| 2026-11-09 | `mse-ft-minilm_ensemble` (v2) | v1 + MiniLM fine-tuned with MSE on `"<venue> \| <title>"` at weight 2.5 | 0.6565 | +0.0047 | 0.66478 | kept | `_submited_container/mse-ft-minilm_ensemble/` |
| 2026-11-09..10 | `per-venue-cutoffs` | A separate priority-0 cutoff per venue | — | — | — | dropped (overfit) | — |
| 2026-11-09..10 | `ensemble-reweighting` | Re-tuned ensemble weights | — | — | — | dropped (no gain) | — |
| 2026-11-09..10 | `second-mse-ft-bge-small` | v2 + a second MSE fine-tune (bge-small) | — | +0.003 | — | dropped (~2× runtime) | — |
| 2026-11-09..10 | `bagged-minilm-ft` | Bagging 5 MiniLM fine-tunes (Spearman 0.658) | — | — | — | dropped (no gain) | — |
| 2026-11-09..10 | `cleaned-titles` | Cleaned-title preprocessing | — | — | — | dropped (no gain) | — |
| 2026-11-09..10 | `ordinal-loss-ft` | Ordinal loss fine-tune (best single model: Spearman 0.656, AUC 0.821) | — | — | — | dropped (no gain) | — |
| 2026-11-09..10 | `binary-loss-ft` | Fine-tune on Label > 1 | — | — | — | dropped (worse) | — |
| 2026-11-09..10 | `ft-keywords-tldr` | Keywords or TL;DR added to the fine-tune input | — | — | — | dropped (worse) | — |
| 2026-11-09..10 | `larger-ft-backbones` | MiniLM-L12 and mpnet-base fine-tunes (mpnet ~3 h) | — | — | — | dropped (not better) | — |
| 2026-11-09..10 | `ft-6-epochs` | 6 instead of 4 fine-tune epochs | — | — | — | dropped (overfits) | — |
| 2026-11-09..10 | `binary-logit` | Classical binary logistic regression | — | — | — | dropped (no gain) | — |
| 2026-11-09..10 | `author-target-encoding` | Target encoding of authors | — | — | — | dropped (no signal beyond the text) | — |
| 2026-11-09..10 | `two-stage-select-order` | Select (Label > 1) first, then order the selection | — | — | — | dropped (no gain) | — |
| 2026-11-09..10 | `nnls-stacking` | NNLS stacking of the components | — | — | — | dropped (no gain) | — |
| 2026-11-09..10 | `smoothed-cutoffs` | Smoothed or fixed-share cutoffs (score curve flat from 60% to 72% selected) | — | — | — | dropped (no gain) | — |
| 2026-11-09 | `qwen3-embeddings` | Qwen3-Embedding-0.6B title embeddings, plain or with an instruction | — | — | — | dropped (same level as e5/bge) | — |
| 2026-11-09..10 | `knn-smoothed-targets` | Training on kNN-smoothed (denoised) labels | — | — | — | dropped (no gain) | — |
| 2026-11-09..10 | `gbm-meta-learner` | Gradient-boosting meta-learner on model predictions + venue + year | — | — | — | dropped (no gain) | — |
| 2026-11-09..10 | `pseudo-labels` | Pseudo-labelling the test titles inside each fold | — | — | — | dropped (no gain) | — |
| 2026-11-09..10 | `id-neighbour-feature` | Labels of ID neighbours (ids follow venue → year → TOC; lag-1 correlation 0.23) | — | — | — | dropped (no gain beyond the text models) | — |
| 2026-11-09..10 | `abstract-text` | Abstracts and tags as TF-IDF or embeddings | — | — | — | dropped (worse) | — |
| 2026-11-10 | `enriched-columns` | Unused enriched columns (best: `venue_full_name`, about +0.002 Spearman; all structured columns together worse) | — | — | — | dropped (no gain) | — |
| 2026-11-10 | `public-score-blends` | Rank-average blends of earlier Kaggle uploads chosen by public score (`submission_blend4*.csv`, `_blend3_past.csv`) | — | — | — | dropped (no local validation possible; old backup only) | — |
| 2026-11-10..11 | `rank-ft-minilm_ensemble` (v3a) | v2 with the MSE fine-tune replaced by a gain-weighted pairwise ranking-loss fine-tune (calibrated), weight 2.5; bootstrap +0.0022 ± 0.0030, wins 76% | 0.6597 | +0.0032 | 0.66804 | kept (fallback; previous best) | `_submited_container/rank-ft-minilm_ensemble/` |
| 2026-11-11 | `mse+rank-ft` (v3b) | Both fine-tunes at weight 1.5 each; bootstrap vs v2 +0.0014 ± 0.0032 | 0.6574 | −0.0023 | — | dropped (old backup only) | — |
| 2026-11-11 | `rank-ft-boundary-b2` | Extra pair weight B = 2 across the rating-1 boundary: replace / half-half | 0.6570 / 0.6579 | −0.0027 / −0.0018 | — | dropped | — |
| 2026-11-11 | `rank-ft-seed-s100` | Second seed (`--seed-offset 100`): replace / averaged with ft_rank | 0.6576 / 0.6577 | −0.0021 / −0.0020 | — | kept (v3c component) | — |
| 2026-11-11 | `rank-ft-bge-small` | bge-small-en-v1.5 ranking fine-tune: replace / averaged | 0.6590 / 0.6592 | −0.0007 / −0.0005 | — | kept (v3c component) | — |
| 2026-11-11 | `rank-ft-3avg_ensemble` (v3c) | Mean of ft_rank, ft_rank_s100, ft_rank_bges (2.5 / 3 each); bootstrap vs v3a +0.0012 ± 0.0026, wins 65% | 0.6604 | +0.0007 | 0.67141 | **best** (main submission) | `_submited_container/rank-ft-3avg_ensemble/` |
| 2026-11-11 | `setfit-contrastive` | SetFit-style contrastive MiniLM + Ridge head (8k pairs/epoch): alone / replacing ft_rank (added to v3a: −0.0009 to −0.0029) | 0.6426 / 0.6508 | −0.0171 / −0.0089 | — | dropped | — |
| 2026-11-11 | `llm-topic-features` | Qwen2.5-0.5B-Instruct yes/no answers to 18 topic questions (first 1,152 train rows; partial Spearman within ±0.05, noise ±0.03) | — | — | — | dropped (run stopped by memory limits) | — |
| 2026-11-11 | `no-publication-status` | v3a without `publication_status` in the one-hot; bootstrap −0.0002 ± 0.0017 | 0.6583 | −0.0013 | — | dropped (neutral; column kept) | — |
| 2026-11-11 | `rank-ft-bge-base-freeze8` | bge-base-en-v1.5 ranking fine-tune, embeddings + 8 layers frozen (Spearman 0.6485): replace / added to the v3c average | 0.6572 / 0.6606 | −0.0025 / +0.0009 | — | dropped (+0.0002 vs v3c) | — |
| 2026-11-11 | `v3c-plus-more` | Adding the MSE fine-tune, b2 or SetFit to the v3c average | 0.6592–0.6595 | −0.0005 to −0.0002 | — | dropped | — |
| 2026-11-11 | `title-abstract-ridge` | Title + abstract MiniLM embedding as an extra Ridge on v3c (partial Spearman −0.007) | 0.6610 | +0.0013 | — | dropped (+0.0006 vs v3c, noise) | — |
| 2026-11-11 | `rank-ft-more-seeds` | MiniLM ×4 seeds / bge-small ×2 seeds / all 6 averaged (bootstrap vs v3a +0.0002 ± 0.0028, wins 53%) | 0.6559 / 0.6544 / 0.6589 | −0.0038 / −0.0053 / −0.0008 | — | dropped (blend Spearman up, score not) | — |
| 2026-11-12 | `s2-citation-graph` | Semantic Scholar metadata as new information (91–93% of rows resolved): citation counts, in-corpus citation-graph label propagation, bibliographic coupling / co-citation kNN, S2 author-id target encoding, `specter_v2` Ridge, fields of study; each added to v3c, plus Ridge/GBM stackers | 0.6617 (best: GBM stacker) | +0.0013 | — | dropped (bootstrap vs v3c +0.0006 ± 0.0033, wins 62%; every single signal lowers the score at every weight; partial Spearman given v3c ≤ 0.06, noise band ±0.04) | — |
| 2026-11-12 | `llm-embeddings-frozen` | Frozen title embeddings from large LLM embedders on a Colab T4 (Qwen3-Embedding-4B fp16, 8B 4-bit) as an extra Ridge/SVR component on v3c; alone: 4B SVR 0.6443, 8B SVR 0.6414 | 0.6610 (4B svr@1) | +0.0006 | — | dropped (bootstrap +0.0004 ± 0.0031, wins 59%; 8B never above v3c) | — |
| 2026-11-12 | `llm-rank-ft-qwen06` | Full ranking-loss fine-tune of Qwen3-Embedding-0.6B (last-token pooling, 3 epochs, T4); OOF Spearman 0.631 vs MiniLM 0.639 | 0.6608 (added at 0.5–1) | +0.0004 | — | dropped (bootstrap −0.0001 ± 0.0026, wins 53%) | — |
| 2026-11-12 | `llm-rank-ft-qwen4b-qlora` | QLoRA (r=16, 4-bit) ranking-loss fine-tune of Qwen3-Embedding-4B; best single title model so far (OOF Spearman 0.659 vs MiniLM 0.639, better on 4 of 5 folds); in the blend: Spearman 0.672, AUC 0.827 | 0.6612 (added at 1.0) / 0.6618 (4th member of the v3c average) | +0.0008 / +0.0014 | — | kept (component; bootstrap +0.0013 ± 0.0025, wins 72% / +0.0007 ± 0.0026, wins 67%: ranking better, score within noise) | — |
| 2026-11-24 | `lag1-residual-context` | v3c + w × residuals of the adjacent train rows along the id order (fold-safe; w ≈ 0.14), plus kernel h ∈ {0.5, 1, 2}; blend Spearman 0.6651 → 0.6708; script `experiments/exp_context.py` | 0.6603 (lag1) / 0.6614 (h=1) | −0.0001 / +0.0010 | — | dropped (bootstrap vs v3c +0.0006 ± 0.0030, wins 62%, 2/5 folds better; Spearman up, score flat) | — |
| 2026-11-24 | `mc-expected-score-cutoff` | Ordinal-logit calibrator fit on the other folds, then the cutoff that maximizes the Monte Carlo expected metric on fold-k predictions (no labels); would select 363/596 on test vs 355; script `experiments/exp_cutoff_mc.py` | 0.6607 (Q 0.5607, R 0.8046) | +0.0003 | — | dropped (bootstrap +0.0009 ± 0.0018, wins 70%, 2/5 folds better) | — |
| 2026-11-24 | `iclp-shift-cutoff` | Cutoff re-tuned on non-iclp rows only (test has no iclp); test P(y>1) 0.621 vs non-iclp OOF 0.610, so no shift; script `experiments/exp_cutoff_mc.py` | 0.6345 (non-iclp rows only) | +0.0002 (vs v3c 0.6343 on the same rows) | — | dropped (bootstrap +0.0000 ± 0.0022) | — |

The Public cell of the v3c row was filled on 2026-11-11 from user feedback (not used for tuning).

Reproduction notes (not methods, so not table rows):

- 2026-11-11, containers re-run: v1, v2, v3a, v3c rebuilt from the artifacts cache under uv: md5s and
  scores reproduced (all four containers). This was a table row with status `reproduced` until
  2026-11-12; it was moved here unchanged because it is not a method and `reproduced` is not a status.
- 2026-11-12, from-scratch reproduction (all four containers): the whole chain re-run into an empty
  `DM_ARTIFACTS=artifacts_uv` (uv, Python 3.12.16, torch 2.14.1+cpu; `DM_THREADS=4 DM_WORKERS=1`), all
  exit 0. Cross-fit scores identical to 4 decimals, per fold included (v1 0.6518, v2 0.6565, v3a 0.6597,
  v3c 0.6604); test positives identical (373 / 377 / 363 / 355), same selection and order (Spearman
  1.000000). The CSV md5s differ from `expected_md5` only by float noise in the 6th decimal (rows
  differing 29 / 177 / 20 / 19, max abs diff 1e-6 / 4e-6 / 1e-6 / 1e-6), from knn, svr and the MSE
  fine-tune; everything else is bit-identical. Details: each container's `score.json` → `reproduction`.
| 2026-11-24 | `llm-topic-expansion` | Label-free TAPE-style expansion: Qwen2.5-7B-Instruct (4-bit, Colab T4, greedy, ~21 min) writes a 1–2 sentence description + 3–6 subject tags per "venue \| title" (3,090/3,090 parsed); heads per fold: MiniLM emb of description (or title + description) → Ridge, multi-hot tags → Ridge / logistic, TF-IDF of description + tags → Ridge; alone Spearman 0.47–0.56, partial Spearman given v3c +0.06 (tags) / +0.08 (TF-IDF), outside the ±0.04 noise band; scripts `experiments/gpu_llm_expand.py`, `experiments/exp_llm_expand.py` | 0.6613 (+tfidf@1) / 0.6610 (+tags_mh@0.5) | +0.0009 / +0.0006 | — | dropped (bootstrap of the top-2 by partial Spearman: −0.0006 to −0.0020, wins 21–45%; description embeddings lower the score at every weight) | — |
| 2026-11-24 | `rank-ft-swa` | ft_rank with uniform weight averaging (SWA) of the epoch-end snapshots 2–4, same training trajectory (final weights reproduce ft_rank exactly); single model OOF Spearman 0.6408 vs 0.6388 (z-scored 0.6507 vs 0.6493); seed 100 not finished (run stopped by Claude Code's low-memory reaper); script `experiments/finetune_rank_swa.py` | 0.6587 (replaces ft_rank in v3a) / 0.6595 (replaces ft_rank in v3c's average) | −0.0010 vs v3a / −0.0009 vs v3c | — | dropped (bootstrap vs v3a −0.0002 ± 0.0019, wins 46%; vs v3c −0.0002 ± 0.0016, wins 39%) | — |
| 2026-11-24 | `assoc-rules-kmeans` | Course methods as extra members on v3c (no LLM): Apriori frequent itemsets (size 1–3, support ≥ 15 rows per training fold) of title words + venue → CBA-style class-association-rule score (mean m-estimate confidence of the top-3 matching rules, m = 10) and Ridge on pair/triple itemset indicators; KMeans (k = 32, fixed beforehand) on MiniLM title embeddings → fold-safe cluster target encoding. Alone Spearman 0.44–0.47; partial Spearman given v3c +0.02 to +0.05 (noise ±0.04); strongest rules: "answer & set" → y>1 conf 0.94 (lift 1.48), proceedings front matter conf ≈ 0.10; script `experiments/exp_rules_clusters.py` | 0.6606 (+rules_cba@0.5) | +0.0002 | — | dropped (bootstrap −0.0002 to −0.0030, wins 10–50%; k = 8–128 not better) | — |
| 2026-11-24 | `rank-ft-large-enc` | Ranking-loss fine-tune (unchanged v3c recipe: pairwise gain-weighted loss, 4 epochs, lr 3e-5, batch 16, "venue \| title") of larger non-LLM sentence encoders on a Colab T4: bge-large-en-v1.5 (`--tag bgel`) and e5-large-v2 (`--tag e5l`), seed-0 folds, ~3.5 min/fold; single model OOF Spearman (z-scored per fold) 0.635 / 0.633 vs MiniLM ft_rank 0.649; script `scripts/finetune_rank.py` | 0.6614 (v3c + bgel@1) / 0.6616 (v3c + e5l@1) | +0.0010 / +0.0012 | — | dropped (bootstrap v3c + bgel@1 +0.0012 ± 0.0025, wins 69%; as 4th/5th member of v3c's average 0.6592–0.6611; replacing the average 0.6545–0.6569) | — |
| 2026-11-24 | `rank-ft-large-enc-frozen` | Same as `rank-ft-large-enc` with the embeddings + first 12 of 24 layers frozen (`--freeze 12`, Colab T4, ~2 min/fold): bge-large (`--tag bgel_f12`) OOF Spearman (z-scored) 0.6475 vs 0.635 unfrozen and MiniLM 0.649; e5-large (`--tag e5l_f12`) 0.636 vs 0.633; in the blend v3c + bgel_f12@1 raises Spearman 0.6651 → 0.6680 | 0.6620 (v3c + bgel_f12@1) | +0.0016 | — | dropped (bootstrap +0.0004 ± 0.0023, wins 61%; e5l_f12 lowers every blend, −0.0029 to −0.0006; both in v3c's average 0.6598) | — |
| 2026-11-24 | `semisup-label-spreading` | Course methods, no LLM, as extra members on v3c: transductive LabelSpreading (kNN graph k = 10, alpha 0.8, fixed beforehand) over all 3,090 titles (test titles as unlabelled nodes; fold k's labels hidden for its OOF) on bge-large / MiniLM title embeddings → expected rating; plus SVR (C 1, eps 0.3) on cached gte-large title embeddings. Alone Spearman 0.54 / 0.57 / 0.60; partial Spearman given v3c +0.016 to +0.022 (noise ±0.039); script `experiments/exp_semisup.py` | 0.6621 (+lspread_minilm@0.5) | +0.0017 | — | dropped (all partial Spearmans inside the noise band; best blend worse on 2 of 5 folds; bootstrap skipped, free RAM < 1 GB) | — |
| 2026-11-25 | `fold-seed-robustness` | Robustness check, no new model: v3a, v3c and v3c + bgel_f12@1 rebuilt on two new 5-fold splits (StratifiedKFold random_state 1 and 2 instead of 42; same fit seeds and settings; baseline OOF + ft_rank, s100, bges, bgel_f12 retrained per split on a Colab T4, test predictions unchanged); script `experiments/multiseed_folds.py prepare --fold-seed S`, scored with `experiments/eval_variants.py`; log `artifacts/experiments/multiseed/score.log`. Cross-fit per split (42 / 1 / 2): v3a 0.6597 / 0.6561 / 0.6565, v3c 0.6604 / 0.6576 / 0.6568, v3c + bgel_f12@1 0.6620 / 0.6600 / 0.6577 | v3c mean 0.6583 (3 splits) | v3c vs v3a +0.0007 / +0.0015 / +0.0003 (bootstrap +0.0012 / +0.0012 / +0.0006, wins 65 / 64 / 59%); v3c + bgel_f12 vs v3c +0.0016 / +0.0024 / +0.0010 (bootstrap +0.0004 / +0.0007 / +0.0009, wins 61 / 58 / 64%) | — | v3c stays main: its lead over v3a has the same sign on all 3 splits but is noise (15 per-fold diffs: mean +0.0009, 10/15 > 0, corrected resampled t 0.71, p 0.49). bgel_f12 not adopted: positive on every split but mean +0.0017 (10/15 folds > 0, corrected t 1.08, p 0.30), far below the +0.005 bar, and it needs a new container | — |
| 2026-11-25 | `dapt-simcse-minilm` | Unsupervised domain adaptation (no LLM, no labels) of all-MiniLM-L6-v2 with SimCSE (dropout views as positives, in-batch negatives, temperature 0.05, batch 64, lr 3e-5, seed 0; `experiments/dapt_simcse.py`) before the unchanged ranking fine-tune (`finetune_rank.py --tag simcse_<c> --model <ARTIFACTS>/models/minilm_simcse_<c>`, seed-0 folds, OOF only). Corpora of unlabelled train + test text: `t` = 3,083 "venue \| title" strings, 3 epochs; `ta` = these plus 16.6k abstract sentences (19,701 texts), 1 epoch (relative weight change 0.3%). SimCSE loss ≈ 0 within the first epoch (MiniLM already separates the texts). Colab CPU runtime (T4 unavailable) + local CPU (`ta` SimCSE, ~1.5 GB) | 0.6604 (simcse_ta replacing ft_rank in the v3c average) | Single model OOF Spearman (z-scored) 0.6465 (t) / 0.6466 (ta) vs ft_rank 0.649, lower on 4–5 of 5 folds. Cross-fit: replacing ft_rank in v3a 0.6550 (t) / 0.6575 (ta) vs 0.6597; in the v3c average 0.6604 (t) / 0.6603 (ta) vs 0.6604; as 4th member of the v3c average 0.6601; v3a + member@1 0.6603 (both) | — | No gain: domain adaptation does not improve the title model (the pre-trained encoder already covers the domain); no bootstrap needed | — |
| 2026-11-25 | `rank-ft-title-aug` | Ranking fine-tune (unchanged v3c recipe, MiniLM, seed-0 folds, OOF only) with light title augmentation on training batches only (no LLM): each title word dropped with p 0.1 (titles ≥ 4 words, ≥ 3 kept), one adjacent pair swapped with p 0.1, venue prefix kept, fresh view per epoch, RNG seeded from the fit seed; settings fixed beforehand; `experiments/finetune_rank_aug.py --tag aug` (wrapper, `src/` unchanged; settings stored under "augment" in the meta). Colab CPU runtime (T4 unavailable), ~8 min/fold | 0.6603 (aug replacing ft_rank in the v3c average) | Single model OOF Spearman (z-scored) 0.6491 vs ft_rank 0.649 (per fold 0.627 / 0.675 / 0.627 / 0.626 / 0.689 vs 0.633 / 0.665 / 0.635 / 0.637 / 0.679). Cross-fit: replacing ft_rank in v3a 0.6587 (−0.0010); ft_rank + aug 0.6585; in the v3c average 0.6603 vs 0.6604; as 4th member 0.6586; v3a + aug@1 0.6602 | — | No gain; no bootstrap needed | — |
