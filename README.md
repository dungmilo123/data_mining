# Reading-Priority Ranking — Title Ensemble + Ranking-Loss Fine-Tuned MiniLM

Kaggle course assignment **"Assignment Data Mining — 261"**
([competition](https://www.kaggle.com/competitions/assignment-data-mining-261); condensed rules in
`assignment_data_mining_261.md`). Given **2,494 papers rated 1–5** by one reader
(`datasets/train.csv`), give each of the **596 unrated test papers** (`datasets/test.csv`) a reading
priority: `0` = exclude, higher = read sooner. The labels model one person's reading preference, not
scientific quality.

## Exact Evaluation Metric

Within each 298-paper hidden test split (Public and Private, scored separately):

1. Exclude papers with `priority == 0`.
2. Sort the recommended papers (`priority > 0`) by `priority` descending, breaking ties by `id` as
   **text** ascending (`"1000" < "999"`). Positions start at $r = 1$.
3. Relevance over the $m$ recommended papers (not normalised against an ideal ranking):
   $$g_r = \frac{\text{Label}_r - 1}{4}, \quad w_r = \frac{1}{\log_2(r + 1)}, \quad Q = \frac{\sum_{r=1}^{m} w_r g_r}{\sum_{r=1}^{m} w_r}$$
   ($Q = 0$ if $m = 0$).
4. Coverage = recall of all worthwhile papers ($\text{Label} > 1$) of the split, counted **before**
   exclusion:
   $$R = \frac{\#\{\text{recommended papers with Label} > 1\}}{\#\{\text{papers in the split with Label} > 1\}}$$
5. $\text{Score} = \frac{2QR}{Q+R}$ if $Q > 0$ and $R > 0$, else $0$.

Local copy: `src/reading_priority/metric.py` (`score(ids, priority, rating) -> (score, Q, R)`), checked
against an independent implementation in `tests/test_metric.py`. Reference points on train:
recommend everything 0.530, perfect ordering 0.759.

## Data

- `datasets/` holds the four input CSVs unchanged (see `datasets/README.md` for sources and SHA-256;
  `scripts/prepare_data.py --check` verifies them). Raw columns: `id,title,venue,year,authors,doi`
  (+ `Label` in train). The `*_enriched_reviewed_v3.csv` files add ~40 metadata columns (same ids and
  order); the models use `is_paper`, `record_type`, `paper_type`, `publication_status`.
- Labels `1:903, 2:514, 3:438, 4:367, 5:272`; 63.8% are worthwhile (`Label > 1`).
- Venues (logic, KR and verification conferences): train `kr 661, cav 657, lics 604, iclp 456,
  lpnmr 116`; test `cav 221, lics 187, kr 151, lpnmr 37` (no `iclp`).
- Labels follow title topics (ML, neural, XAI, ASP and probabilistic score high). Abstracts and tags
  hurt (as TF-IDF and as embeddings); author features add nothing. Duplicate titles in train can
  carry different labels, so the labels are noisy. Some rows are front matter or invited talks
  (`is_paper == False`); they are pushed to the bottom.

## Best Model: v3c (`rank-ft-3avg_ensemble`)

v3c is v3a (`rank-ft-minilm_ensemble`, now the fallback) with its single ranking fine-tune replaced
by the mean of three:

1. **v1 ensemble** (`_submited_container/title-emb_ensemble/`): Ridge (1.0), RBF SVR (0.5),
   similarity-weighted kNN on bge-large (0.5) and multinomial logistic regression as an expected
   rating (0.5), on title embeddings of six pretrained sentence models + word/char TF-IDF of the title
   + one-hot metadata.
2. **Ranking-loss fine-tunes** (total weight 2.5, 2.5 / 3 each): `all-MiniLM-L6-v2` with seed offsets
   0 and 100 and `BAAI/bge-small-en-v1.5`, each + mean pooling + linear head on
   `"<venue> | <title>"`, 4 epochs, trained with a gain-weighted pairwise logistic loss
   `(y_i - y_j) * softplus(-(s_i - s_j))` over the pairs of each batch. Each one's scores are calibrated
   to the label scale without test labels (per-fold z-score + linear map fitted on the other folds).
3. **Selection policy**: the blend's cutoff for priority 0 maximises the metric on the 5-fold
   out-of-fold blend; 355 of 596 test papers (59.6%) get a positive, distinct priority.

Why v3c is the main submission (since 2026-11-11): cross-fit 0.6604 vs 0.6597 for v3a (+0.0007);
paired bootstrap +0.0012 ± 0.0026, v3c wins 65% of resamples; public LB 0.67141 vs 0.66804 (+0.0034),
the same direction but within noise (one public score on 298 rows has SD ≈ 0.02). v3c was chosen for
lower variance across seeds and backbones, not for a measured gain, and was fixed before its public
feedback, which was not used to build or tune it.

**v3a fallback** (`_submited_container/rank-ft-minilm_ensemble/`, previous main submission): the same
with only the MiniLM seed-0 ranking fine-tune at weight 2.5; 363 of 596 test papers (60.9%) selected.

Course techniques: regression (Ridge, SVR, kNN, fine-tuned scorers) and classification (logistic
regression).

## Validation Evidence

Protocol (**cross-fit CV**): one 5-fold out-of-fold run on the 2,494 train rows
(`StratifiedKFold(5, shuffle=True, random_state=42)`, the "seed-0 folds"); each fold is scored with the
cutoff tuned only on the other four folds, averaged over 200 random 298-row subsets
(`reading_priority.crossfit.crossfit_score`). Full nested CV with fine-tuning was too slow on CPU.

| Model | Folder | Cross-fit score | Q / R | Paired bootstrap | Selected (test) | Public LB |
|---|---|---:|---:|---:|---:|---:|
| v1 title ensemble | `title-emb_ensemble` | 0.6518 (nested 5×3 CV: 0.652) | 0.5443 / 0.8155 | — | 62.6% | 0.66185 |
| v2 + MSE fine-tune | `mse-ft-minilm_ensemble` | 0.6565 (better than v1 on 5/5 folds) | 0.5500 / 0.8151 | — | 63.3% | 0.66478 |
| v3a + ranking fine-tune (fallback) | `rank-ft-minilm_ensemble` | 0.6597 (≥ v2 on 5/5 folds) | 0.5561 / 0.8115 | vs v2: +0.0022 ± 0.0030, wins 76% | 60.9% | 0.66804 |
| **v3c, 3 ranking fine-tunes (main)** | `rank-ft-3avg_ensemble` | **0.6604** | 0.5571 / 0.8118 | vs v3a: +0.0012 ± 0.0026, wins 65% | 59.6% | **0.67141** |
| v3d, v3c + bge-large ranking fine-tune, 12 layers frozen, weight 1 (candidate; within noise, below the +0.005 bar; md5 `1afc9b00…`) | `rank-ft-3avg-bgel_ensemble` | 0.6620 (re-run 2026-11-25) | 0.5540 / 0.8237 | vs v3c: +0.0004 ± 0.0023, wins 61% | 58.7% | 0.67252 |
| v3e, v3d + SPECTER2 ranking fine-tune, weight 1 (candidate; within noise, 2 of 5 folds worse than v3d, fold-seed check pending; md5 `abb2bddf…`) | `rank-ft-3avg-bgel-spec2_ensemble` | 0.6626 (re-run 2026-11-26) | 0.5537 / 0.8256 | vs v3d: +0.0007 ± 0.0027, wins 67% | 62.4% | 0.66215 |

- Cross-fit scores, Q/R and selection shares were re-run from the artifacts cache on 2026-11-11 under
  the uv environment (`run.py score`). The nested-CV and bootstrap numbers are copied from the project
  notes (`CLAUDE.md`) and were **not** re-run here.
- Noise level: the SD of one cross-fit score (2,494 rows) is about 0.007, and seed choice alone moves it
  ~0.002, so differences of a few thousandths are noise; one public score on 298 rows has an SD of
  roughly 0.02, so public-LB differences are noise too. The public LB order (v1 < v2 < v3a < v3c < v3d
  candidate, 0.67252) matched the local order up to v3d; v3e (highest cross-fit) scored lowest of the v3
  models, consistent with public-LB noise (SD ≈ 0.02). Public scores were never used for tuning (v3c's public score, user-reported
  2026-11-11, only confirmed a candidate fixed beforehand). The v3d container was created after the
  candidate's public score was known; the candidate itself was fixed on cross-fit evidence before
  upload, not tuned on public feedback. The v3e candidate (public 0.66215, user-reported 2026-11-26) is
  below v3c and v3d on the public LB although its cross-fit score is higher: within public noise. Its
  container was added on the user's request, also after its public score was known and not tuned on it.
- Plateau: the score depends mostly on the binary decision (Label > 1, AUC ≈ 0.82). Perfect selection
  with our order would reach 0.762, perfect order within our selection only 0.679. All methods tried
  are in `method-log.md`.
- Submission files: v1 md5 `e2cea76b…`, v2 `f22381f2…` (cache rebuild of the uploaded
  `submission_v2.csv`, same selection and order, see its `abstract.md`), v3a `8594aa09…` (identical to
  the uploaded file), v3c `03e6108d…`, v3d `1afc9b00…` (identical to the uploaded candidate file; not part of the
  2026-11-12 from-scratch reproduction, its md5 is tied to the recorded `artifacts/` cache), v3e `abb2bddf…`
  (likewise identical to the uploaded candidate file and tied to the recorded cache). Private
  leaderboard: unknown.
- From-scratch reproduction (finished 2026-11-12): the whole chain (steps 1–5 below, then
  `scripts/eval_blend.py`) re-run into an empty `DM_ARTIFACTS=D:/Edu/dm/artifacts_uv` under uv
  (Python 3.12.16, torch 2.14.1+cpu, scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4; `DM_THREADS=4
  DM_WORKERS=1`), all exit 0, no warnings. Cross-fit scores identical to 4 decimals, per fold included
  (v1 0.6518, v2 0.6565, v3a 0.6597, v3c 0.6604); test positives identical (373 / 377 / 363 / 355), the
  same ids selected in the same order (Spearman 1.000000). The CSV md5s differ only by float noise in the
  6th decimal (rows differing 29 / 177 / 20 / 19, max abs diff 1e-6 / 4e-6 / 1e-6 / 1e-6; fresh md5s
  v1 `d5c82307…`, v2 `b3604a64…`, v3a `704a9e59…`, v3c `a575fd59…`). The noise comes from knn (max diff
  1.85e-6), svr (~3e-14) and the MSE fine-tune (3.6e-6); all embeddings, ridge, logit and the three ranking
  fine-tunes are bit-identical to the recorded cache. So `expected_md5` is tied to the recorded cache in
  `artifacts/`, not reproducible bit-for-bit from scratch. Details: each container's `score.json` →
  `reproduction`, which is the committed record of this run: its logs (`artifacts_uv/logs/`) and fresh
  CSVs (`artifacts_uv/csv/`) are local only and not committed (`*.log` and `artifacts_*/` are
  git-ignored). With that cache the container tests check selection, order and priorities within 1e-5
  instead of the exact md5. Compare two CSVs with `scripts/compare_submissions.py A.csv B.csv` (Spearman, shared
  selections, rows differing, max abs diff).

## Repository Layout

```text
.
├── README.md, policy.md, method-log.md, CLAUDE.md, assignment_data_mining_261.md
├── pyproject.toml, uv.lock    (uv environment: requires-python ">=3.12,<3.13" picks Python 3.12; CPU torch)
├── datasets/                  (input CSVs, read-only; README.md lists sources and SHA-256)
├── artifacts/                 (caches, not tracked: emb_*.npy embeddings, oof/ predictions, experiments/)
├── src/reading_priority/      (shared: data, metric, baseline, embed, finetune, rankloss, crossfit, oof, device, parallel)
├── scripts/                   (prepare_data, embed, oof_cache, finetune_rank, eval_blend, compare_submissions, build_*_notebook)
├── experiments/               (one-off experiment scripts behind method-log.md; outputs in artifacts/)
├── notebooks/                 (generated by scripts/build_*_notebook.py; never edit by hand)
├── tests/                     (shared tests; test_containers.py also collects every container's tests)
├── submissions/               (earlier Kaggle uploads named by public score; not tracked, not reproducible)
└── _submited_container/       (one folder per submitted method; see policy.md)
    ├── title-emb_ensemble/        v1   (title_emb/)
    ├── mse-ft-minilm_ensemble/    v2   (mse_ft/)
    ├── rank-ft-minilm_ensemble/   v3a, fallback (rank_ft/)
    ├── rank-ft-3avg_ensemble/     v3c, main submission (rank_ft3/)
    ├── rank-ft-3avg-bgel_ensemble/ v3d, candidate: v3c + bge-large ranking fine-tune (rank_ft3l/)
    └── rank-ft-3avg-bgel-spec2_ensemble/ v3e, candidate: v3d + SPECTER2 ranking fine-tune (rank_ft3s/)
        each: abstract.md, config.json, run.py, score.json, <method>.csv, <package>/, tests/
```

## Reproducible Commands

CPU only (the local GTX 1050 is not supported by the installed torch; `reading_priority.device` uses
CUDA only for compute capability ≥ 7.0). 8 GB RAM: run one training job at a time.

```bash
# 1. Environment and data check
uv sync --frozen
uv run --frozen python scripts/prepare_data.py --check

# 2. Title embeddings of the 6 models -> artifacts/emb_<model>_title.npy (needs internet once, ~4 GB; ~30 min)
uv run --frozen python scripts/embed.py

# 3. OOF + test predictions of the v1 models and the MSE fine-tune -> artifacts/oof/ (~51 min)
uv run --frozen python scripts/oof_cache.py

# 4. Ranking fine-tune (v3a): OOF (~34 min), then the full-train test fit (~11 min)
uv run --frozen python scripts/finetune_rank.py
uv run --frozen python scripts/finetune_rank.py --test
#    v3c only: two more ranking fine-tunes (s100 ~31 + 9 min, bges ~60 + 15 min; OOF + test)
uv run --frozen python scripts/finetune_rank.py --tag s100 --seed-offset 100
uv run --frozen python scripts/finetune_rank.py --tag s100 --seed-offset 100 --test
uv run --frozen python scripts/finetune_rank.py --tag bges --model BAAI/bge-small-en-v1.5
uv run --frozen python scripts/finetune_rank.py --tag bges --model BAAI/bge-small-en-v1.5 --test
#    v3d only (not part of the 2026-11-12 reproduction): bge-large ranking fine-tune, 12 layers frozen
#    (Colab T4, ~2 min/fold, > 2 GB RAM; copy the outputs into artifacts/oof/)
uv run --frozen python scripts/finetune_rank.py --tag bgel_f12 --model BAAI/bge-large-en-v1.5 --freeze 12
uv run --frozen python scripts/finetune_rank.py --tag bgel_f12 --model BAAI/bge-large-en-v1.5 --freeze 12 --test
#    v3e only (not part of the 2026-11-12 reproduction): SPECTER2 ranking fine-tune
#    (Colab T4, ~5.5 min OOF + 1.5 min test; copy the outputs into artifacts/oof/)
uv run --frozen python scripts/finetune_rank.py --tag spec2 --model allenai/specter2_base
uv run --frozen python scripts/finetune_rank.py --tag spec2 --model allenai/specter2_base --test

# 5. Build + validate each submission (prints md5 vs expected_md5) and its cross-fit score
uv run --frozen python _submited_container/rank-ft-minilm_ensemble/run.py
uv run --frozen python _submited_container/rank-ft-minilm_ensemble/run.py score
#    likewise title-emb_ensemble, mse-ft-minilm_ensemble, rank-ft-3avg_ensemble, rank-ft-3avg-bgel_ensemble,
#    rank-ft-3avg-bgel-spec2_ensemble;
#    --out PATH writes the CSV elsewhere; DM_ARTIFACTS=<dir> uses another cache folder and, without
#    --out, writes the CSV to <dir>/csv/<method>.csv. The committed <method>.csv is never overwritten
#    with a different md5: build fails and writes nothing; v1 fit / v2 train save the result to
#    <artifacts>/csv/<method>.csv instead and exit with code 1 (--force overwrites on purpose; it has no
#    effect with --out or DM_ARTIFACTS set)
#    compare a re-run with the committed file (Spearman, shared selections, max abs diff):
#    uv run --frozen python scripts/compare_submissions.py _submited_container/<method>/<method>.csv <dir>/csv/<method>.csv

# 6. Tests (shared + all containers; no training, about 30 s)
uv run --frozen python -m unittest discover -s tests -t . -v
```

Verification status: on 2026-11-11 (uv environment) steps 1, 5 and 6 reproduced the four expected md5s
and cross-fit scores from the existing `artifacts/` cache (built by the pre-refactor scripts in the earlier
pip environment, Python 3.10). On 2026-11-12 steps 1–5 were re-run **from scratch** into an empty
`DM_ARTIFACTS` folder (see Validation Evidence): same scores, selections and order, md5s different by float
noise only, so compare selections, not only md5s. Measured CPU runtimes of that run (`DM_THREADS=4
DM_WORKERS=1`): `oof_cache.py` 51 min; ranking fine-tunes ft_rank 34 + 11 min (OOF + test), s100 31 + 9 min,
bges 60 + 15 min; `embed.py` about 30 min for all 6 models.
Steps 3–5 resume: finished components and folds are skipped, and `run.py` fits only what is missing.
Without step 3–4, `run.py` computes the missing components itself (hours on CPU).

Other entry points: `_submited_container/title-emb_ensemble/run.py fit` (v1 without the cache,
~10 min) and `nested-cv` (~100 min); `_submited_container/mse-ft-minilm_ensemble/run.py train` (v2
full run, ~60 min); `notebooks/pipeline_v3a.ipynb` (despite its name: steps 2–5 for v3c, the main
submission, and v3a, local or Colab; writes the CSVs to `<artifacts>/csv/` and compares them with the
committed files) and
`notebooks/colab_v2.ipynb` (v2 on Colab). Rebuild the notebooks after any change to the files they
embed with `scripts/build_pipeline_notebook.py` / `scripts/build_colab_notebook.py` (`--check` verifies
them without writing).
