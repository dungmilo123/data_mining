# CLAUDE.md

## Project
Kaggle course assignment "Assignment Data Mining — 261". Give every test paper a reading
**priority** (`0` = exclude, higher = read sooner). Full task, metric and rules:
`assignment_data_mining_261.md`. Read it before you change scoring, thresholds or the
submission format.

Deliverables: Kaggle CSV, a report, and a reproducible GitHub repo. The solution must use at
least one course method: classification, regression, clustering, or itemset/association rules.

## Orchestration (main session)
The main session (Fable 5.2) is a **planner/orchestrator only**. It does not edit files or run
long commands itself. Subagents are defined in `.claude/agents/`: `researcher`, `implementer`,
`debugger`, `reviewer`.
- For each request: think the problem through, break it into small tasks with clear acceptance
  criteria, then delegate.
- Typical loop: `researcher` (if context is missing) → `implementer` → `debugger` (run/verify) →
  `reviewer` → `implementer`/`debugger` fixes the must-fix items → `reviewer` again → done.
- Give each subagent a self-contained brief: goal, relevant file paths, constraints (copy the ones
  from this file that apply), acceptance criteria, and the expected report format. Subagents have
  no access to this conversation.
- Run independent tasks in parallel and dependent tasks in sequence. Don't run two agents that
  edit the same file at the same time.
- Keep subagent reports short. Ask for summaries, not raw logs.
- Before declaring done, confirm that the reviewer has no remaining must-fix items and that
  verification passes: the unittest suite (below), the scripts named in the task, plus
  submission-invariant checks where relevant.
- Long jobs (nested CV takes about 100 min, v2 `run.py train` about 60 min): delegate them to the
  `debugger` only when the task needs them, and say in the brief that the job is long.

## Layout
Rules for submissions: `policy.md` (one folder per method in `_submited_container/`, append-only,
required files). Every method tried: `method-log.md` (append-only). Overview and commands: `README.md`.
- `datasets/` raw CSVs (read-only), `artifacts/` caches (`DM_ARTIFACTS=<dir>` overrides it),
  `src/reading_priority/` shared package, `scripts/` pipeline scripts, `experiments/` one-off
  experiments, `tests/` shared tests, `notebooks/` generated, `submissions/` old Kaggle uploads.
- Containers: `title-emb_ensemble` (v1, package `title_emb`), `mse-ft-minilm_ensemble` (v2,
  `mse_ft`), `rank-ft-minilm_ensemble` (v3a, fallback, `rank_ft`), `rank-ft-3avg_ensemble` (v3c, main,
  `rank_ft3`), `rank-ft-3avg-bgel_ensemble` (v3d, candidate, `rank_ft3l`: v3c + bge-large ranking
  fine-tune with 12 layers frozen at weight 1; cross-fit 0.6620, public 0.67252, within noise),
  `rank-ft-3avg-bgel-spec2_ensemble` (v3e, candidate, `rank_ft3s`: v3d + SPECTER2 ranking fine-tune at
  weight 1; cross-fit 0.6626, public 0.66215, within noise).
  Each `run.py` (no args) rebuilds `<method>.csv` from the cache and prints its md5 vs
  `expected_md5` (v3a `8594aa09…`, v3c `03e6108d…`, v3d `1afc9b00…`, v3e `abb2bddf…`); `run.py score` gives the cross-fit score;
  `run.py --out PATH` writes elsewhere. With `DM_ARTIFACTS` set and no `--out`, the CSV goes to
  `<DM_ARTIFACTS>/csv/`; a committed CSV is never overwritten with a different md5 (`--force` only for
  v1 `fit` / v2 `train`). `scripts/compare_submissions.py A B` compares two CSVs.
- From-scratch reproduction 2026-11-12 (`DM_ARTIFACTS=artifacts_uv`, uv env, ~3.5 h): cross-fit
  scores, test selection and order identical for all four; md5s differ only by float noise of at most 4e-6
  (knn, svr, MSE fine-tune), so `expected_md5` is tied to the recorded `artifacts/` cache.
- The pre-refactor tree (`data/`, `cache/`, `tools/`, `src/*.py`, pip) is backed up in `D:/Edu/dm_old`.

## Code and commands
Python 3.12 via uv (`pyproject.toml` with `requires-python = ">=3.12,<3.13"`, `uv.lock`; CPU torch;
a local `.python-version` is git-ignored and not needed). Install with
`uv sync --frozen`; run everything as `uv run --frozen python ...`. The local GTX 1050 is not
supported by torch, so everything runs on CPU. There is no linter. Git: the team repo is private;
commit messages carry no AI co-author line, and nothing is pushed unless the user asks.
- Tests (no training, ~30 s): `uv run --frozen python -m unittest discover -s tests -t . -v`
  (shared tests + every container's `tests/`); one container:
  `... discover -s _submited_container/<method>/tests -v`.
- `src/reading_priority/metric.py`: local copy of the competition metric.
  `score(ids, priority, rating)` returns `(score, Q, R)`.
- `src/reading_priority/embed.py` (`scripts/embed.py`): computes title embeddings for `EMB_MODELS`
  and caches them to `artifacts/emb_<model>_title.npy` (train rows first, then test). Needs internet
  on the first run.
- `src/reading_priority/baseline.py`: ensemble of Ridge, RBF SVR, kNN and logistic regression
  (expected rating) on title embeddings + title TF-IDF + metadata one-hot. The cutoff for priority 0
  is tuned on out-of-fold predictions.
- v1 (`_submited_container/title-emb_ensemble/run.py`): no args = CSV from the cache; `fit` refits
  without the cache (about 10 min); `nested-cv` = nested CV report (about 100 min on CPU).
- Validation protocol: nested 5×3 CV, with the cutoff tuned only on inner folds. Scores are
  averaged over random 298-row subsets.
- Current baseline: nested CV **0.652** (Q 0.554, R 0.794, fold std 0.002).
- `src/reading_priority/finetune.py`: fine-tunes all-MiniLM-L6-v2 as a regressor on
  `"<venue> | <title>"` (MSE, 4 epochs, CPU only).
- **v2:** `_submited_container/mse-ft-minilm_ensemble/` = baseline ensemble + fine-tuned model at
  weight 2.5. `run.py train` (`mse_ft/train_v2.py`) refits everything (about 60 min); a result whose
  md5 differs from `expected_md5` is not written over the container CSV but saved to
  `<ARTIFACTS>/csv/` (exit code 1) unless `--force`; `run.py` rebuilds the CSV from the cache.
  - Validated with cross-fit CV: one 5-fold out-of-fold run, each fold's cutoff tuned only on the
    other folds (`reading_priority.crossfit`). This is used because full nested CV with
    fine-tuning is too slow.
  - Score: v2 **0.6565** vs v1 0.6518 on the same folds; v2 is better on all 5.
- Tested with no gain: per-venue cutoffs (overfit), re-weighting the ensemble, a second
  fine-tuned model (bge-small; +0.003 at about 2× the runtime).
- Plateau (cross-fit score about 0.66), measured on seed-0 folds:
  - Score depends mostly on the binary decision (rating > 1): perfect selection with our order
    reaches 0.762, perfect order within our set only 0.679.
  - Further gains in ρ (up to 0.670) didn't raise the score.
  - Tested with no gain:
    - bagging 5 MiniLM fine-tunes (ρ 0.658)
    - cleaned-title preprocessing
    - ordinal loss (best single model: ρ 0.656, AUC 0.821)
    - binary loss (worse)
    - adding keywords or TL;DR to the fine-tune input (worse)
    - MiniLM-L12 and mpnet-base fine-tunes (not better; mpnet takes about 3 h)
    - 6 epochs (overfits)
    - classical binary logistic regression
    - author target encoding (no signal beyond the text)
    - two-stage select-then-order
    - NNLS stacking
    - smoothed or fixed-share cutoffs
    - Qwen3-Embedding-0.6B embeddings, plain or with an instruction (same level as e5/bge)
    - training on kNN-smoothed (denoised) targets
    - gradient-boosting meta-learner on model predictions plus venue and year
    - pseudo-labelling the test titles (done inside each fold)
    - ID-neighbour context feature: IDs are ordered venue → year (descending) → table of
      contents, and neighbours' labels correlate (lag-1 = 0.23), but there is no gain beyond
      the text models
    - ranking-loss (pairwise) fine-tune: +0.002, within noise (details below)
    - unused enriched columns (details below)
- Pipeline scripts in `scripts/` and experiments in `experiments/` (none change
  `src/reading_priority/`). Numbers below are measured on the seed-0 folds with the cross-fit protocol:
  - `scripts/oof_cache.py` (`reading_priority/oof.py`): caches per-model out-of-fold and test
    predictions in `artifacts/oof/` (same folds/seeds as v2's `train`). `scripts/eval_blend.py` /
    `crossfit.crossfit_score(...)`: reproduces v1 0.6518 / v2 0.6565 exactly from the cache in seconds.
  - `scripts/finetune_rank.py` (`reading_priority/rankloss.py`; `--test` for the full-train fit):
    MiniLM fine-tune with a gain-weighted pairwise logistic loss instead of MSE.
  - `experiments/`: `eval_rank.py` (`--grid`, `--noise`, `--cutoff`), `audit_columns.py`,
    `analyze_submissions.py`, `blend_submissions.py`, `error_analysis.py`, `exp_shift*.py`,
    `exp_venue.py`. v3a/v3c are built by their containers' `run.py` (formerly `make_v3.py`).
  - `finetune_rank.py` flags: `--tag T` (outputs `ft_rank_<T>_*`), `--model`, `--seed-offset`,
    `--boundary B` (extra pair weight for rating-1 vs >1 pairs), `--text full` (venue_full_name),
    `--freeze N` (freezes embeddings + first N layers). Settings go to
    `artifacts/oof/<name>_meta.json`; its resume refuses mismatched settings, and the containers
    refuse a meta that differs from their `config.json` (model, seed_offset, boundary, text, freeze).
  - `experiments/eval_variants.py NAME... [--combo a,b,c] [--add NAME:W] [--boot N]`: scores ranking
    variants inside v3a. `experiments/exp_setfit.py`: contrastive SetFit-style MiniLM + Ridge head.
    `experiments/llm_features.py` + `exp_llm.py`: Qwen2.5-0.5B-Instruct yes/no answers to 18 topic
    questions as features.
  - Other resume files in `artifacts/oof/` are reused without checking settings: for a
    from-scratch run delete `artifacts/oof/` or point `DM_ARTIFACTS` at an empty folder.
- Regenerate v3a: `scripts/embed.py` (~30 min, 6 models) → `scripts/oof_cache.py` (~51 min) →
  `scripts/finetune_rank.py` (~34 min) → `scripts/finetune_rank.py --test` (~11 min) →
  `_submited_container/rank-ft-minilm_ensemble/run.py`. v3c also needs
  `finetune_rank.py --tag s100 --seed-offset 100 [--test]` (~31 + 9 min) and
  `finetune_rank.py --tag bges --model BAAI/bge-small-en-v1.5 [--test]` (~60 + 15 min), then
  `_submited_container/rank-ft-3avg_ensemble/run.py`. Each `run.py` fits missing components itself.
  Runtimes measured in the 2026-11-12 uv reproduction (CPU, `DM_THREADS=4 DM_WORKERS=1`).
  v3d (`rank-ft-3avg-bgel_ensemble`) also needs `finetune_rank.py --tag bgel_f12 --model
  BAAI/bge-large-en-v1.5 --freeze 12 [--test]` (Colab T4, ~2 min/fold), then its `run.py`.
  v3e (`rank-ft-3avg-bgel-spec2_ensemble`) also needs v3d's components and `finetune_rank.py --tag spec2
  --model allenai/specter2_base [--test]` (Colab T4, ~5.5 + 1.5 min), then its `run.py`.
- Single-component cross-fit scores: ridge 0.6523, svr 0.6499, knn 0.6367, logit 0.6460,
  MSE fine-tune 0.6511, ranking fine-tune 0.6543.
- Ranking-loss fine-tune: v2 with the MSE fine-tune replaced by it (weight 2.5) scores 0.6597
  (Q 0.556, R 0.812) vs v2 0.6565, at least equal on all 5 folds. Both fine-tunes at (1.5, 1.5):
  0.6574. All 8 weight combinations tried fall between +0.001 and +0.003.
  - Paired bootstrap (100 resamples within folds, cutoff re-tuned): replacement +0.0022 ± 0.0030
    (wins 76%), (1.5, 1.5) +0.0014 ± 0.0032 (wins 72%). Not distinguishable from noise, and
    optimistic because the weights were picked on the same rows.
  - The SD of one cross-fit score is 0.007 (on 2,494 rows), so differences of a few thousandths
    are noise; one public score on 298 rows has SD ≈ 0.02, so public-LB differences are noise too.
  - v3a (`_submited_container/rank-ft-minilm_ensemble/`, ranking replaces MSE; 363 positive, 60.9%)
    is the fallback (main submission until 2026-11-11, now v3c). Public LB: baseline 0.66185 <
    v2 0.66478 < v3a 0.66804 < v3c 0.67141, same order as local CV. v3b (both at 1.5; 365 positive) was dropped and lives only in the old backup. The v2
    cache rebuild has the same selection and order as the uploaded `submission_v2.csv` (priorities
    within 4e-6; the cache came from a later run).
- Ranking variants (cross-fit, seed-0 folds; v3a = 0.6597), all no gain beyond noise:
  - boundary-weighted ranking loss B=2: 0.6570 (replace) / 0.6579 (half-half).
  - second seed (`--seed-offset 100`): 0.6576 replace, 0.6577 averaged with ft_rank. Seed choice
    alone moves the score ~0.002, so part of v3a's lead over v2 is seed luck.
  - bge-small-en-v1.5 ranking fine-tune: 0.6590 replace, 0.6592 averaged.
  - average of ft_rank + ft_rank_s100 + ft_rank_bges: 0.6604 (Q 0.5571, R 0.8118), +0.0007,
    worse on fold 0.
  - SetFit-style contrastive fine-tune (8k pairs/epoch): alone 0.6426; added to v3a −0.0009 to
    −0.0029; replacing ft_rank 0.6508.
  - LLM topic features, first 1,152 train rows only (full run, ~2 h, was stopped by Claude Code's
    low-memory reaper at ~1.2 GB RSS + system load): partial Spearman of each question with the
    label given the v3a OOF blend within ±0.05 (noise ±0.03); stacked ridge worse. Not pursued.
  - dropping `publication_status` from the metadata one-hot: 0.6583 (−0.0013); bootstrap
    (35 resamples) −0.0002 ± 0.0017. Neutral; kept.
  - bge-base-en-v1.5 ranking fine-tune, `--freeze 8` (unfrozen needs ~2.7 GB RSS and is reaped;
    2.3 GB, 51 min OOF): Spearman 0.6485, replace 0.6572, avg. with ft_rank+s100+bges 0.6606 (+0.0002 vs v3c).
  - adding ft MSE, b2 or setfit to the v3c average: 0.6592–0.6595; ranking quality saturates at
    blend Spearman ≈ 0.665, AUC ≈ 0.824.
  - title+abstract MiniLM embedding (`artifacts/emb_all-MiniLM-L6-v2_tabs.npy`) as extra Ridge on
    v3c: partial Spearman −0.007, best blend 0.6610 (+0.0006). No test title appears in train
    (exact normalized match).
  - more seeds (`--tag s200/s300 --seed-offset 200/300`, `--tag bges_s100 --model BAAI/bge-small-en-v1.5
    --seed-offset 100`): MiniLM ×4 avg. 0.6559, bge-small ×2 0.6544, all 6 0.6589 (bootstrap vs v3a
    +0.0002 ± 0.0028, wins 53%). Blend Spearman 0.6609 → 0.6655, score not: ±0.004 between near-identical
    rankings is cutoff noise, so v3a, v3c and these averages are statistically indistinguishable.
- Semantic Scholar metadata (2026-11-12; `experiments/fetch_s2.py` → `artifacts/s2/`, then
  `experiments/exp_s2.py`; public external data, offline test only): 91–93% of rows resolved, references
  for 43–48%, `specter_v2` for 83%. Alone, the label-derived graph signals look strong (Spearman:
  bibliographic-coupling kNN 0.39, in-corpus citation neighbours 0.36, S2-author encoding 0.33,
  `specter_v2` Ridge 0.48), but given the v3c blend nothing is left: partial Spearman ≤ 0.06 (noise band
  ±0.04), and every signal lowers the cross-fit score at every weight tried. Best stacker (GBM on v3c +
  all signals) 0.6617, bootstrap vs v3c +0.0006 ± 0.0033 (wins 62%): noise. So the citation graph carries
  the same topic signal as the title, not new information. Citation counts do not predict the rating
  (Spearman −0.03).
- Large LLM encoders on a Colab T4 (2026-11-12; `experiments/gpu_embed.py`, `gpu_llm_rank.py`, local
  scoring with `exp_emb.py` and `eval_variants.py --ref v3c`; same folds and seeds; notebook
  `notebooks/colab_gpu_llm.ipynb` from `scripts/build_gpu_notebook.py`). All vs v3c 0.6604, bootstrap
  100 resamples, candidates picked on the same rows (optimistic):
  - frozen Qwen3-Embedding-4B / 8B (4-bit) title embeddings: SVR alone 0.6443 / 0.6414; added to v3c
    at best +0.0006 (4B, bootstrap +0.0004 ± 0.0031) and ≤ 0 (8B). No gain.
  - Qwen3-Embedding-0.6B full ranking fine-tune (`ft_llm_q06full`): OOF Spearman 0.631; added to v3c
    −0.0001 ± 0.0026. No gain.
  - Qwen3-Embedding-4B QLoRA r=16 ranking fine-tune (`ft_llm_q4b_qlora16`, ~50 min OOF + 12 min test,
    4.3 GB GPU): best single title model (OOF Spearman 0.659 vs MiniLM 0.639; z-scored 0.660).
    Added to v3c at 1.0: 0.6612, blend Spearman 0.672, bootstrap +0.0013 ± 0.0025 (wins 72%); as 4th
    member of the v3c average: 0.6618, AUC 0.8271, bootstrap +0.0007 ± 0.0026 (wins 67%). The ranking
    improves, the score stays within noise.
- Decision-rule and order-effect experiments (2026-11-24; literature review in
  `reports/Reading priority score improvement ideas.md`, notes in `research_notes/`; fast exact v3c
  harness `experiments/v3c_harness.py`). All vs v3c 0.6604, seed-0 cross-fit, bootstrap 100:
  - lag-1 residual correction along id order (`exp_context.py`, fold-safe neighbours; residual lag-1
    ACF +0.14 within venue-year): Spearman 0.6651 → 0.6708, score 0.6603–0.6614, bootstrap
    +0.0006 ± 0.0030 (wins 62%). No gain. Control "shift d=3" (no ranking change) passed the
    "win ≥ 80%, no fold worse" gate (+0.0024, 84%): cutoff noise alone can pass it, so require
    ≥ +0.005 with a corrected test before switching.
  - Monte Carlo expected-score cutoff from an ordinal-logit calibrator (`exp_cutoff_mc.py`): 0.6607,
    +0.0009 ± 0.0018 (wins 70%). No gain.
  - iclp shift (test has no iclp): non-iclp-tuned cutoff +0.0000; test mean P(y>1) 0.621 vs non-iclp
    OOF 0.610. No shift, no action.
  - label-free LLM topic expansion (`gpu_llm_expand.py` on Colab T4, Qwen2.5-7B-Instruct 4-bit, ~21 min;
    output committed as `artifacts/experiments/llm_expand_qwen7b.jsonl`; scored by `exp_llm_expand.py`):
    tags / TF-IDF of the generated text have partial Spearman +0.06 / +0.08 given v3c, but the best blend is
    0.6613 and the bootstrapped blends are −0.0006 to −0.0020 (wins 21–45%). No gain.
  - SWA of ft_rank (epoch-end snapshots 2–4, `finetune_rank_swa.py`): single-model Spearman +0.002;
    replacing ft_rank gives 0.6587 in v3a (bootstrap −0.0002 ± 0.0019) and 0.6595 in v3c (bootstrap −0.0002 ± 0.0016). No gain. The
    seed-100 run was stopped by the low-memory reaper and is not needed.
  - course methods, no LLM (`exp_rules_clusters.py`): Apriori itemsets of title words + venue as CBA rules or
    Ridge on itemset indicators, and KMeans (k=32) cluster target encoding: best blend 0.6606, bootstrap −0.0002 to
    −0.0030. No gain; the rules are useful for the report ("answer set" → y>1 conf 0.94, proceedings ≈ 0.10).
  - From 2026-11-24 the user asked not to use LLMs in further research (a Qwen3-4B QLoRA seed-100 run was
    stopped after fold 0, never scored).
  - large sentence encoders, same ranking fine-tune recipe (`finetune_rank.py --tag bgel --model
    BAAI/bge-large-en-v1.5`, `--tag e5l --model intfloat/e5-large-v2`; Colab T4, ~3.5 min/fold, unchanged lr 3e-5):
    OOF Spearman (z-scored) 0.635 / 0.633 vs MiniLM 0.649. In v3c: +bgel@1 0.6614 (bootstrap +0.0012 ± 0.0025,
    wins 69%), +e5l@1 0.6616, as 4th/5th member of the average 0.6592–0.6611, replacing 0.6545–0.6569. No gain.
    With `--freeze 12` (first 12 of 24 layers frozen, ~2 min/fold): bgel_f12 Spearman 0.6475 (≈ MiniLM),
    v3c + bgel_f12@1 0.6620, bootstrap +0.0004 ± 0.0023 (wins 61%); e5l_f12 0.636, lowers every blend. No gain.
  - semi-supervised LabelSpreading (kNN k=10 over train + test titles, fold labels hidden) on bge-large / MiniLM
    and SVR on cached gte-large (`exp_semisup.py`): partial Spearman ≤ +0.022 (noise ±0.039), best blend 0.6621
    (+lspread_minilm@0.5, worse on 2 folds). No gain.
  - fold-seed robustness (2026-11-25, `experiments/multiseed_folds.py prepare --fold-seed S` with `DM_ARTIFACTS` per
    split, baseline + 4 ranking fine-tunes retrained on Colab for StratifiedKFold random_state 1 and 2): cross-fit
    (42 / 1 / 2) v3a 0.6597 / 0.6561 / 0.6565, v3c 0.6604 / 0.6576 / 0.6568, v3c + bgel_f12@1 0.6620 / 0.6600 / 0.6577.
    v3c ≥ v3a on all three splits (mean +0.0009, corrected t 0.71) and + bgel_f12 ≥ v3c on all three (+0.0017,
    corrected t 1.08): consistent sign, still noise, below the +0.005 bar. v3c stays main.
  - SimCSE domain adaptation of MiniLM before the ranking fine-tune (2026-11-25, `experiments/dapt_simcse.py --corpus
    t|ta`, unlabelled train + test titles [+ abstract sentences], then `finetune_rank.py --tag simcse_<c> --model
    <ARTIFACTS>/models/minilm_simcse_<c>`): OOF Spearman 0.6465 / 0.6466 vs ft_rank 0.649; replacing ft_rank 0.6550 /
    0.6575 (v3a 0.6597), in the v3c average 0.6604 / 0.6603. No gain.
  - title augmentation in the ranking fine-tune (2026-11-25, `experiments/finetune_rank_aug.py --tag aug`: word drop
    p 0.1, adjacent swap p 0.1, training batches only): OOF Spearman 0.6491 (= ft_rank); replacing ft_rank 0.6587, in the
    v3c average 0.6603. No gain.
  - greedy (Caruana) ensemble selection over all 35 cached non-LLM members from the v3c weights (2026-11-25,
    `experiments/exp_greedy_ens.py`): in-sample 0.6637 (+0.0033), nested (selection on the other 4 folds) 0.6596
    (−0.0008), bootstrap +0.0000 ± 0.0020. Selection optimism ≈ +0.004; no gain.
  - non-iclp evaluation (2026-11-25, `experiments/eval_noniclp.py`; test has no iclp): scored and cutoff-tuned on non-iclp
    rows, v1 0.6250 < v2 0.6325 < v3a 0.6336 < v3c 0.6345; v3c + bgel_f12 0.6337, 6-avg 0.6314. v3c choice robust.
  - baseline members refit without iclp rows (2026-11-25, `experiments/exp_drop_iclp.py`; fine-tunes kept): on non-iclp
    rows with non-iclp cutoff 0.6371 vs v3c 0.6345, all 5 folds up, bootstrap +0.0019 ± 0.0028 (wins 72%). Noise, not adopted.
    Note: the logit member's refit differs from the cache by up to 1e-2 (lbfgs, BLAS thread count).
  - exploratory test files (2026-11-25, `experiments/make_candidates.py` -> `artifacts/experiments/candidates/`, not
    containers): v3c + bgel_f12@1 public 0.67252 (v3c 0.67141), v3c with no-iclp baseline 0.66533. Both within public noise
    (SD ≈ 0.02). v3c stays main until a container is approved.
  - NBSVM member and rank fusion (2026-11-25, `experiments/exp_nbsvm_rrf.py`): NBSVM alone 0.6099, v3c + nbsvm@0.5 0.6614
    (bootstrap +0.0005 ± 0.0019); rank average 0.6602, RRF k=60 0.6572. No gain.
  - paired 298-row subsets (2026-11-25, `experiments/eval_paired_subsets.py`): SD of one score 0.019 but SD of the paired
    difference v3c vs v3c + bgel_f12 only 0.0041 (candidate ahead in 63%). Duplicate titles: 6 groups only, no ceiling estimate.
  - multi-kernel ridge (one RBF kernel per encoder, LOO alpha) and PLS(32) -> kNN members (2026-11-25,
    `experiments/exp_kernels.py`): alone 0.6491 / 0.6380; added to v3c 0.6585-0.6601 (bootstrap ≤ +0.0000). No gain.
  - scientific-encoder ranking fine-tunes (2026-11-26, round 3 on Colab T4, logs `artifacts/experiments/colab_round3/`,
    mainly `score_all.log`; vs v3c 0.6604 / v3d 0.6620, seed-42 cross-fit, bootstrap 100; `eval_variants.py --boot 100`
    took ~30 min per member on a 2-vCPU Colab VM): `finetune_rank.py --tag scincl --model malteos/scincl` (MIT), `--tag
    spec2 --model allenai/specter2_base` (Apache-2.0), ~5.5 min OOF + 1.5 min test on T4. OOF Spearman (z per fold)
    0.6405 / 0.6416 vs MiniLM 0.649. SciNCL: v3c + @1 0.6597, v3d + @1 0.6609 (−0.0012, bootstrap −0.0008 ± 0.0023,
    wins 37%), 4th member of the v3c average 0.6619 (+0.0002 ± 0.0026). SPECTER2: v3c + @1 0.6604 (+0.0012 ± 0.0024,
    wins 71%), 4-avg 0.6618 (+0.0015 ± 0.0027, wins 75%, 2 folds worse), v3d + @1 0.6626 (below). No gain.
  - ranking fine-tune + auxiliary y>1 BCE (`experiments/finetune_rank_aux.py`, MiniLM, weight 0.5, learnable a, b with
    b = −mean(y), lr 1e-2): OOF Spearman 0.6495 (z), corr with ft_rank 0.974; v3c + @1 0.6610 (+0.0011 ± 0.0022, wins
    73%), v3d + @1 0.6606 (4 folds worse), replacing ft_rank in the average 0.6598. No gain.
  - TabICL 2.2.0 (BSD-3; `experiments/gpu_tabicl.py`, per-fold PCA 16 × 6 embedding blocks + venue/year, 102 features):
    binary / ordinal Spearman 0.615 / 0.631 (SVR 0.632, corr with SVR 0.86 / 0.93); alone 0.6434 / 0.6486; best
    v3c + ord@0.5 0.6617 (+0.0005 ± 0.0021, wins 68%, 2 folds worse); every v3d blend 0.6602-0.6618 (< v3d). No gain.
  - label-free id-order neighbour-title context (`experiments/exp_neighbour_titles.py`, idea from a Gemini review; mean
    title embedding of the ±k neighbours in the venue-year group, no neighbour labels): Ridge on own + context k=1/2
    partial Spearman given v3c −0.006 / +0.001, context alone 0.335 (partial +0.022); every blend below v3c (0.6592-0.6601)
    and v3d (0.6596-0.6611), bootstrap −0.0011 to +0.0001. No gain.
  - contribution-sentence TF-IDF from the abstract (`experiments/exp_gpt_idea.py`, idea and script by a GPT delegate; cue
    sentence in ~63% of rows, extra block in the baseline Ridge vs a matched title-only Ridge): v3c + @1 0.6584 (−0.0014
    ± 0.0021, wins 23%), vs the title-only control +0.0000 ± 0.0016 (wins 50%). No gain (abstracts again add nothing).
  - exploratory file `artifacts/experiments/candidates/v3d_spec2.csv` (`experiments/make_candidates_r3.py`, not a
    container; the script asserts its v3d part has the same selection and order as the v3d container CSV (md5 also
    equal, 1afc9b00…)): v3d + spec2@1, cross-fit 0.6626 vs v3d
    0.6620 (bootstrap +0.0007 ± 0.0027, wins 67%), 2 of 5 folds worse, so it fails the pre-declared rule (≤ 1 fold worse); 372
    positive vs v3d 350 (348 shared, Spearman 0.987). Fold-seed check (seeds 1, 2) pending: no Colab T4 was available
    (`artifacts/experiments/multiseed/spec2_robustness.log`). Within noise. Public 0.66215 (user-reported 2026-11-26);
    now container v3e `rank-ft-3avg-bgel-spec2_ensemble` (on user request; same md5 `abb2bddf…`).
  - Local RAM: the user asked (2026-11-24) to keep at least 1 GB free while training; fine-tunes go to Colab.
- **Colab CLI:** `colab` (google-colab-cli 0.7.5, `~/.local/bin/colab.exe`, user logged in with
  oauth2) works from this Windows machine although the README lists Linux/macOS only; a free-tier
  T4 can be allocated. `colab new -s dm --gpu T4` → `colab upload/exec/download` → `colab stop -s dm`
  (always stop). In Git Bash set `MSYS_NO_PATHCONV=1` for remote `/content/...` paths; run long jobs
  with `nohup` on the VM and poll; never print URLs containing `colab-runtime-proxy-token`.
- v3c (main submission since 2026-11-11; v3a is the fallback): `_submited_container/rank-ft-3avg_ensemble/`
  = v3a with ft_rank replaced by the average of ft_rank, ft_rank_s100, ft_rank_bges (each calibrated,
  2.5/3 each). Cross-fit 0.6604; 355 positive (59.6%); vs v3a: Spearman 0.985, 349 shared
  selections, 6 only in v3c, 14 only in v3a. Public LB 0.67141 (user-reported 2026-11-11; private
  unknown). Rationale: chosen for lower variance across seeds, not a measured gain (cross-fit
  +0.0007, bootstrap below; public +0.0034 is the same direction but within noise, SD ≈ 0.02 on
  298 rows). Public feedback was not used to build or tune v3c; it only confirmed a candidate fixed
  beforehand. Bootstrap vs v3a (100 within-fold resamples, cutoff
  re-tuned; `experiments/eval_variants.py --combo ft_rank,ft_rank_s100,ft_rank_bges --boot 100`):
  +0.0012 ± 0.0026, wins 65%, noise; Spearman 0.6651 vs 0.6609, AUC(y>1) 0.8246 vs 0.8223. Its
  `run.py` refuses a component whose `<name>_meta.json` settings mismatch. Caveat (all ranking
  blends): each fold's OOF calibration map is fit on the other folds, which include the scored fold:
  tiny second-order leak, same for all.
- Cutoff share: the score curve of the v2 out-of-fold blend is flat from 60% to 72% selected
  (0.6536-0.6588, in-sample), so the cutoff is not where gains are.
- Column audit of the enriched files: no unused column adds signal beyond the title (best:
  `venue_full_name`, about +0.002 Spearman); all structured columns together are worse. There
  are no citation or page-count columns.
- `submissions/`: earlier Kaggle files named by public score (best 0.66989, below v3c's 0.67141); none is identical
  to v2. The top six are three near-duplicate pairs from different runs (Spearman 0.90-0.93 with
  v2). `experiments/blend_submissions.py` writes rank-average blends to `artifacts/experiments/`
  (`submission_blend4.csv`, `_blend4_k418.csv`, `_blend3_past.csv`): no local validation possible,
  components chosen by public score, so never use them as a submission (dropped; old copies only in
  the backup).
- Machine note: two fine-tune jobs at once run out of memory on this 8 GB machine; run one
  training job at a time (`DM_WORKERS=1` when other applications are open).
- `src/reading_priority/parallel.py`: runs jobs as worker processes. With 3 workers × 4 threads,
  fine-tuning throughput is about 1.8× one process. v2's `run.py train` runs its 5 folds and the
  final fit this way (`DM_WORKERS`, `DM_THREADS`). RAM is the limit (8 GB; about 0.6 GB per MiniLM worker).
- **Colab:** `notebooks/colab_v2.ipynb` runs v2 on Colab. It writes the shared package,
  `scripts/embed.py` and the v2 container into `/content/dm`, loads data from `MyDrive/dm/datasets/`
  or an upload, then embeds, trains (`run.py train`) and saves the container CSV.
  - The notebook is generated: after changing any file it embeds, rerun
    `uv run --frozen python scripts/build_colab_notebook.py` (`--check` verifies without writing).
    Never edit the `.ipynb` by hand.
  - `src/reading_priority/device.py` selects CUDA only when compute capability is ≥ 7.0 (e.g. a
    T4); otherwise CPU. On CUDA, `parallel.py` uses 1 worker.
- **Pipeline notebook:** `notebooks/pipeline_v3a.ipynb` is generated by
  `uv run --frozen python scripts/build_pipeline_notebook.py` (rerun after changing any embedded
  `src/`, `scripts/`, `experiments/eval_rank.py` or v3a/v3c container file; `--check` verifies; never
  edit by hand; the name is historical). It runs the v3c (main) and v3a (fallback) chain (embed →
  `oof_cache.py` → `finetune_rank.py` [+ `--tag s100`, `--tag bges`], each with `--test` → `run.py
  --out <ART>/csv/`), then `eval_blend.py`, `run.py score` and `eval_rank.py --grid`, and compares
  the CSVs with the committed ones. Paths follow `DM_ARTIFACTS`. Works locally from the repo or on
  Colab; locally with an existing `artifacts/oof/` it resumes in minutes.
- Reference points: recommend everything = 0.530; perfect ordering = 0.759 (Q isn't normalized).
- Findings: the labels follow title topics (ML, neural, XAI, ASP and probabilistic score high).
  Abstracts and tags hurt, both as TF-IDF and as embeddings. Author features don't help.
  Duplicate titles in train can carry different labels, so the labels are noisy.

## Data (`datasets/`)
| File | Rows | Notes |
| --- | ---: | --- |
| `train.csv` | 2,494 | `id,title,venue,year,authors,doi,Label` (Label 1–5) |
| `test.csv` | 596 | Same columns minus `Label` |
| `*_enriched_reviewed_v3.csv` | same | Same ids and order, plus ~40 metadata columns |

- Sources and SHA-256: `datasets/README.md`; check with `scripts/prepare_data.py --check`.
- Venues: kr, cav, lics, iclp, lpnmr (logic, KR and verification conferences); test has no iclp.
- Label distribution: 1:903, 2:514, 3:438, 4:367, 5:272. About 36% of papers are rating 1 ("do not read").
- Raw files: `authors` is often empty. `doi` is sometimes a Semantic Scholar URL, not a DOI.
  Some rows are proceedings front matter or invited talks rather than papers.
- Useful enriched columns: `is_paper`, `record_type`, `paper_type`, `abstract` (~90% filled
  on test), `tldr`, `keywords`, `topics`, `methods`, `enrichment_status` (complete/partial),
  `needs_review`. They contain list-like text fields, so parse them before use.
- Raw CSVs in `datasets/` are read-only. Write derived data to `artifacts/`.

## Metric (summary; formulas are in the assignment doc and README.md)
- Score = harmonic mean of **relevance Q** and **coverage R**. Public and private splits
  (298 each, unknown to us) are scored separately.
- Q: average gain `(y-1)/4` weighted by position `1/log2(r+1)`, over all papers with priority > 0.
  Not normalized against an ideal ranking.
- R: recall of papers with true rating > 1 among those with priority > 0.
- So what matters is (a) the **cutoff** (which papers get 0) and (b) the **order** of the rest.
  Calibrated rating values don't matter.
- Ties are broken by ascending id **as text**. Make priorities distinct where order matters.
- Tune the cutoff to maximize the metric on validation data, not on accuracy.

## Required output invariants
- Header exactly `id,priority`. Exactly one row per test id (596), no extra rows.
- Every priority is finite and ≥ 0. Use the range [0, 10].
- Check these before writing any submission file (`reading_priority.data.write_submission` does).

## Critical constraints
- No hand-labeling or human prediction of test records (Kaggle rule).
- Evaluate fairly: implement the competition metric locally and score it with CV or holdout on
  `train`, at split size ≈ 298. Never tune on test.
- The final grade is based on the **private** leaderboard, so don't overfit public LB feedback.
- Code sharing and licensing: open-source code used must be under an OSI-approved license that
  allows commercial use.
- Reproducibility is graded. Fix random seeds and make the chosen submission regenerable from
  a script (its container's `run.py`).
- The assignment doc lists open points (external data/pretrained model policy, submission
  limits). Ask before you assume them. The baseline depends on pretrained embedding models
  (Hugging Face).

## Working guidelines
- Read the relevant code or data before you edit. Keep changes small and focused.
- Report validation scores (Q, R, final) with the setup used. Separate what you measured
  from what you estimated.
- Report failures honestly and don't overwrite earlier results without saying so.
- Don't refactor unrelated parts or add instruction files unless asked.
- Never modify an existing `_submited_container/` folder without the user's approval (`policy.md`).
