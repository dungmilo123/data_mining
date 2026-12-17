# Reading-Priority Ranking — Assignment Data Mining — 261

Kaggle course assignment **"Assignment Data Mining — 261"**
([competition page](https://www.kaggle.com/competitions/assignment-data-mining-261); condensed local
rules in `assignment_data_mining_261.md`). Given **2,494 papers rated 1–5** by one reader
(`datasets/train.csv`), assign each of the **596 unrated test papers** (`datasets/test.csv`) a
reading priority: `0` excludes the paper, a positive value recommends it, and a larger value means
read sooner. The competition metric is the harmonic mean of position-weighted relevance and
coverage of papers rated above 1.

## Current Branch Submission (`main`)

This file documents the actual submission state on branch **`main`**. The submission tree was
sourced from commit **`04728000ed66ed014cb3628dd1a5f2243854dbba`** (short `0472800`, message
`0.67369 named khoalepairrl2`), which lives on branch `monoz2509k` (`origin/monoz2509k`) rather
than in `main`'s history; `main` received the identical container tree in commit `9dadeba`. That
source commit adds the isolated container:

- **Container:** `_submited_container/khoalemodel_pair_l2/`
- **Method:** `khoalemodel_pair_l2` (TF-IDF Ridge + MPNet SVR + SPECTER2 dual SVR + MiniLM pairwise
  ranker + BGE-small pairwise ranker, with L2-regularized projected-gradient ensemble weights and a
  top-64% selection policy)
- **Submission CSV:** `_submited_container/khoalemodel_pair_l2/khoalemodel_pair_l2.csv`
  (`id,priority`, 596 test rows + header; 381 positive priorities, all positive values distinct;
  MD5 `1b7de10144cda20a5b29cb5faf8a8253`; SHA-256
  `893be261cfd193a006faa96b438f664e2c7ffa52cf61c1ed8de8f82868340df3`)
- **Repository:** https://github.com/dungmilo123/data_mining (branch
  `main`: https://github.com/dungmilo123/data_mining/tree/main)
- **Documented submission:** `khoalemodel_pair_l2.csv` on branch `main`
- **Kaggle team name:** RTX5090
- **Kaggle submission identifiers:** `khoalemodel_pair_l2.csv`, `rank-ft-3avg-bgel-spec2ad-order_ensemble.csv`, and `v3c_bgelf12.csv` (final private evaluation can include up to three submissions; the current branch container documents `khoalemodel_pair_l2.csv`)

Historical containers `title-emb_ensemble` (v1), `mse-ft-minilm_ensemble` (v2),
`rank-ft-minilm_ensemble` (v3a), and `rank-ft-3avg_ensemble` (v3c) remain in the tree for evidence
and comparison. Earlier versions of this README called v3c the main submission; that statement is
stale for the current `main` branch. `CLAUDE.md` and `method-log.md` also retain the earlier
project-history wording and have no `khoalemodel_pair_l2` row. The report in `report/` documents
the actual branch submission and flags these documentation discrepancies.

**Public leaderboard note.** `_submited_container/khoalemodel_pair_l2/score.json` records
`"public_lb": null`, and `abstract.md` says "No public result is available." The commit message of
`0472800` contains `0.67369 named khoalepairrl2`; this value is unverified commit-message metadata,
not an audited leaderboard record, and was not used for tuning. The private leaderboard is unknown.

## Exact Evaluation Metric

Within each 298-paper hidden test split (Public and Private, scored separately):

1. Exclude papers with `priority == 0`.
2. Sort recommended papers (`priority > 0`) by descending `priority`, breaking ties by ascending
   `id` as **text** (`"1000" < "999"`). Positions start at $r = 1$.
3. Relevance over the $m$ recommended papers (not normalized against an ideal ranking):
   $$g_r = \frac{\text{Label}_r - 1}{4}, \quad w_r = \frac{1}{\log_2(r + 1)}, \quad Q = \frac{\sum_{r=1}^{m} w_r g_r}{\sum_{r=1}^{m} w_r}$$
   ($Q = 0$ if $m = 0$).
4. Coverage is recall of all worthwhile papers ($\text{Label} > 1$) in the split, counted before
   exclusion:
   $$R = \frac{\#\{\text{recommended papers with Label} > 1\}}{\#\{\text{papers in the split with Label} > 1\}}$$
5. $\text{Score} = \frac{2QR}{Q+R}$ if $Q > 0$ and $R > 0$, otherwise $0$.

Local implementation: `src/reading_priority/metric.py` (`score(ids, priority, rating) -> (score, Q, R)`),
checked against an independent implementation in `tests/test_metric.py`. Reference points on train:
recommend everything = 0.530 ($Q=0.360$, $R=1.000$); perfect order over all papers = 0.591;
perfect selection plus perfect order = 0.759.

## Input Files and Additional Data

All competition inputs are committed and read-only:

| File | Rows | Source / notes |
| --- | ---: | --- |
| `datasets/train.csv` | 2,494 | Kaggle competition Data tab; columns `id,title,venue,year,authors,doi,Label` |
| `datasets/test.csv` | 596 | Same columns minus `Label` |
| `datasets/train_enriched_reviewed_v3.csv` | 2,494 | Metadata-enriched copy, same ids/order, 46 columns (`is_paper`, `record_type`, `paper_type`, `publication_status`, `abstract`, `tldr`, `keywords`, `topics`, ...). Origin is not recorded in the repo. |
| `datasets/test_enriched_reviewed_v3.csv` | 596 | Same enriched copy for test, 45 columns |

Sources and expected SHA-256 hashes are listed in `datasets/README.md`; verify them with:

```bash
uv sync --frozen
uv run --frozen python scripts/prepare_data.py --check
```

Dataset facts computed from the committed CSVs: labels `1:903, 2:514, 3:438, 4:367, 5:272`
(63.8% worthwhile, Label > 1). Venues in train: `kr 661, cav 657, lics 604, iclp 456, lpnmr 116`;
test: `cav 221, lics 187, kr 151, lpnmr 37` (no `iclp` in test). Train years 2016–2026 (one 2026
row); test years 2016–2025. Titles average 8.4 words (train) and 8.3 words (test); `authors` is
filled 92.3% / 93.1%. Exact duplicate titles in train: 5 groups (14 rows); after normalization:
6 groups (16 rows), including 2 conflicting-label groups (labels 3 vs 5 and 4 vs 3). The enriched
copies contain 90 train / 17 test non-paper rows (`is_paper == false`; 85 of 90 train non-papers
are labeled 1). The current branch model uses only raw columns (titles, venues, and labels) and
no enriched features; `data.load_frames()` reads the enriched CSVs, but the container accesses only
raw columns whose values match the raw competition CSVs. Abstracts, tags, and author features did
not help in the recorded experiments. No additional external training data is used.

## Environment Setup, Dependency Versions, and Seeds

The project uses **uv** with Python pinned by `pyproject.toml` to `>=3.12,<3.13` and a locked
`uv.lock`. CPU-only PyTorch comes from the explicit `pytorch-cpu` index. Install with:

```bash
uv sync --frozen
```

Pinned versions in `pyproject.toml`: `numpy==2.5.4`, `scipy==1.18.1`, `pandas==3.1.0`,
`scikit-learn==1.9.1`, `sentence-transformers==6.2.0`, `torch==2.14.1`, `transformers==5.20.2`,
`tokenizers==0.23.3`, `huggingface-hub==2.3.0`, `safetensors==0.8.0`, `nbformat==5.11.1`.
The recorded from-scratch v1–v3c reproduction (2026-11-12) ran under Python 3.12.16,
torch 2.14.1+cpu, scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4 with `DM_THREADS=4`,
`DM_WORKERS=1`.

Fixed random seeds used in the selected branch container:

| Purpose | Seed / setting |
| --- | --- |
| Shared cross-fit folds | `StratifiedKFold(5, shuffle=True, random_state=42)` |
| Branch config, dataset test split, ensemble optimizer | `seed = 42` |
| MiniLM pairwise ranker | seed `137` (encoder + permutation), boundary bonus `1.5`, epochs 3–4 averaged |
| BGE-small pairwise ranker | seed `42`, boundary bonus `0.9`, epochs 3–4 averaged |
| Grouped-title confirmation | `StratifiedGroupKFold(5, shuffle=True, random_state=20261213)` |
| Venue-matched draws | seeds `8801..8805` |
| Inner grouped splits (confirm / matched) | `StratifiedGroupKFold(3, shuffle=True, random_state=42+k)` for outer fold `k` |

## Training and Generating `id,priority`

### Selected branch container `khoalemodel_pair_l2`

`abstract.md` in the container describes the recipe:

- **Word/character TF-IDF Ridge:** word 1–2 and `char_wb` 3–5 TF-IDF of title, Ridge `alpha = 10`,
  `lsqr` solver, target estimated gain `(Label - 1) / 4`.
- **MPNet SVR:** precomputed RBF kernel from cosine similarity of frozen MPNet title vectors,
  SVR `C = 1.2`, `epsilon = 0.045`.
- **SPECTER2 dual SVR:** proximity and regression SPECTER2 adapters, combined 55% proximity / 45%
  regression kernel, SVR `C = 2.5`, `epsilon = 0.02`, boundary-emphasized target
  `(gain + 0.45 * 1[gain > 0]) / 1.45`.
- **MiniLM-L6 pairwise ranker:** `sentence-transformers/all-MiniLM-L6-v2` with mean pooling and a
  linear head on `"<venue> | <title>"`; 4 epochs, AdamW, learning rate `4e-5`, batch 48, max length
  48, pairwise logistic loss weighted by rating difference plus boundary bonus `1.5`; average epochs
  3 and 4.
- **BGE-small pairwise ranker:** `BAAI/bge-small-en-v1.5` on title alone; same architecture and
  schedule, boundary bonus `0.9`.

Each predictor is z-scored across the unlabeled inference batch. The blend weights are learned by
projected gradient descent on 473,989 within-fold ranking pairs with L2 penalty `0.05`, temperature
`0.65`, minimum weight `0.01`, 60 steps; frozen weights sum to 1: TF-IDF Ridge `15.57%`, MiniLM
`28.68%`, MPNet SVR `14.39%`, SPECTER2 SVR `13.73%`, BGE-small `27.63%`. The selection policy keeps
the top `64%` (`381 / 596` test papers), ranks by blended score with ascending text ID tie-break,
and maps selected ranks to distinct positive priorities in `(0, 10]`.

Exact commands listed in the container abstract (run from the repository root; POSIX shell syntax):

```bash
d="_submited_container/khoalemodel_pair_l2"
uv run --frozen python scripts/embed.py sentence-transformers/all-mpnet-base-v2
uv run --project experiments/specter2 --frozen python "$d/encode.py"
uv run --frozen python "$d/run.py" fit
uv run --frozen python "$d/run.py"
uv run --frozen python "$d/run.py" score
uv run --frozen python "$d/run.py" confirm
uv run --frozen python "$d/run.py" matched
uv run --frozen python -m unittest discover -s "$d/tests" -v
```

To retrain the neural rankers from scratch, set `DM_ARTIFACTS` to a fresh directory, rerun the
encoding commands, then run the following before replay (as documented in `abstract.md`):

```bash
d="_submited_container/khoalemodel_pair_l2"
uv run --project experiments/gpu --frozen python "$d/train_mini.py"
uv run --project experiments/gpu --frozen python "$d/train_bge.py"
uv run --project experiments/gpu --frozen python "$d/verify_mini.py"
uv run --project experiments/gpu --frozen python "$d/verify_bge.py"
```

`run.py` writes `id,priority` to the committed container CSV only if its MD5 matches
`expected_md5`; use `--out PATH` (or `DM_ARTIFACTS=<dir>`, which writes to `<dir>/csv/`) to test a
clean re-run without touching the committed file. `run.py` mode `predict` (the default) builds the
CSV; `fit` refits weights and fraction; `score`, `confirm`, `matched` write validation JSON;
`--baseline` replays the previous `0.04` penalty validation path; `--cutoff-trial` replays the
earlier threshold experiment. Committed `rank_outputs.json` and `mini_outputs.json` hold saved
neural-ranker predictions for 46 splits, keyed by operating-system-independent hashes (fixed `\n`
line terminator), so replay does not require neural retraining when the shared embedding caches are
available.

## Local Validation Procedure, Expected Results, and Reproduction

The local metric (`src/reading_priority/metric.py`) is evaluated over 200 random 298-row subsets per
fold to approximate one leaderboard split. Two protocols are used for the selected branch container:

1. **Development cross-fit (`run.py score`):** shared seed-42 5-fold `StratifiedKFold` folds; each
   fold's cutoff is tuned on the other folds' out-of-fold predictions (200 subsets), while the
   frozen weights were fitted and the fixed 64% fraction was chosen using all development folds.
   Result: **0.66062** (`Q = 0.55125`,
   `R = 0.82496`; folds `0.65407, 0.66200, 0.66592, 0.65987, 0.66123`). With the actual fixed 64%
   selection fraction, the development full-fold score is **0.65696** (`Q = 0.55018`, `R = 0.81521`,
   mean selected `319.0` per fold).
2. **Grouped-title nested confirmation (`run.py confirm`):** normalized-title groups split by
   `StratifiedGroupKFold(5, random_state=20261213)`; for each outer fold, weights and fraction are
   learned on 3 inner grouped folds (`random_state=42+k`) of the outer-training rows. Result:
   **0.65789** (`Q = 0.55870`, `R = 0.80011`, mean selected `308.0`); equal weights 0.2 score
   `0.65555` (`Q = 0.56419`, `R = 0.78253`, selected `300.2`); the previous `L2 = 0.04` baseline
   scores `0.65760` (`Q = 0.55946`, `R = 0.79760`, selected `307.0`).
3. **Venue-matched nested confirmation (`run.py matched`):** five held-out draws (`seeds 8801..8805`)
   from train matching the test venue counts, with whole normalized-title groups removed from fit;
   weights and fraction are learned on 3 inner folds of the remaining rows. Result: **0.62214**
   (`Q = 0.49428`, `R = 0.84004`, mean selected `393.0`); equal weights 0.2 score `0.62004`
   (`Q = 0.48930`, `R = 0.84736`, selected `399.6`); the `L2 = 0.04` baseline scores `0.62238`
   (`Q = 0.49438`, `R = 0.84059`, selected `393.0`). The five draws overlap and are sensitivity
   checks rather than independent test sets.

The container abstract also reports that `L2 = 0.04` gave development cross-fit `0.65997` versus
`0.66062` for `L2 = 0.05`, that the same 381 test papers were selected with 159 rank changes, and
that validation differences are small and mixed with no clear evidence of less overfitting. The
branch commits the `L2 = 0.05` CSV and JSON; the `L2 = 0.04` CSV is not in the branch.

Expected verification results with the committed files:

```bash
uv run --frozen python -m unittest discover -s _submited_container/khoalemodel_pair_l2/tests -v
# Ran 10 tests ... OK (includes submission schema, 381 positives, md5, label-isolation,
# matched-fold venues/groups, gradients, projection, cache/receipt keys, regularization)
md5sum _submited_container/khoalemodel_pair_l2/khoalemodel_pair_l2.csv
# 1b7de10144cda20a5b29cb5faf8a8253
```

The historical v1–v3c containers can also be checked from the recorded cache:

```bash
uv run --frozen python _submited_container/<method>/run.py          # rebuild CSV from cache
uv run --frozen python _submited_container/<method>/run.py score    # cross-fit score
uv run --frozen python scripts/eval_blend.py                        # components and reference blends
uv run --frozen python -m unittest discover -s tests -t . -v        # shared + container tests, ~30 s
```

Historical results recorded in each container's `score.json`:

| Model | Folder | Cross-fit | Q / R | Selected (test) | Public LB |
| --- | --- | ---: | ---: | ---: | ---: |
| v1 title ensemble | `title-emb_ensemble` | 0.6518 | 0.5443 / 0.8155 | 373 (62.6%) | 0.66185 |
| v2 + MSE fine-tune | `mse-ft-minilm_ensemble` | 0.6565 | 0.5500 / 0.8151 | 377 (63.3%) | 0.66478 |
| v3a ranking fine-tune (fallback) | `rank-ft-minilm_ensemble` | 0.6597 | 0.5561 / 0.8115 | 363 (60.9%) | 0.66804 |
| v3c three ranking fine-tunes (historical main) | `rank-ft-3avg_ensemble` | 0.6604 | 0.5571 / 0.8118 | 355 (59.6%) | 0.67141 |

Noise scale from the project notes: one cross-fit score on 2,494 rows has SD ≈ 0.007, seed choice
moves it ≈ 0.002, and one public score on 298 rows has SD ≈ 0.02, so differences of a few
thousandths are within noise. The recorded 2026-11-12 from-scratch run reproduced v1–v3c scores
per fold, test selections, and order (Spearman 1.000000); CSV MD5s differed only by float noise in
the 6th decimal (max abs diff ≤ 4e-6), so `expected_md5` is tied to the recorded `artifacts/` cache.

## Hardware, Runtime, and Reproduction Limitations

- **Hardware:** everything was run on CPU; the local GTX 1050 is unsupported by the installed torch
  build (`reading_priority.device` uses CUDA only when compute capability is at least 7.0). The
  machine has 8 GB RAM; run one training job at a time (`DM_WORKERS=1` when other applications are
  open).
- **Recorded CPU runtimes (2026-11-12 uv reproduction, `DM_THREADS=4 DM_WORKERS=1`):** `embed.py`
  ~30 min for six models (needs internet once, ~4 GB); `oof_cache.py` ~51 min; ranking fine-tunes
  `ft_rank` 34 + 11 min (OOF + test), `s100` 31 + 9 min, `bges` 60 + 15 min; v1 `fit` ~10 min,
  v1 `nested-cv` ~100 min, v2 `train` ~60 min. The branch container has no separately recorded
  neural-retraining wall time; replay from saved outputs is fast when caches exist.
- **Missing caches/environments on this branch:** large embedding arrays and model weights are
  gitignored and not committed (`*.npy`, `*.safetensors`, etc. under `artifacts/` and model caches).
  `abstract.md`'s retraining commands reference `experiments/specter2` and `experiments/gpu`
  project directories, and `encode.py` imports the `adapters` package, but those project directories
  are not present in this branch's tracked tree. `run.py predict` also loads cached embedding
  matrices for MPNet/SPECTER2 components. A fresh clone can verify the committed CSV and its unit
  tests, but full end-to-end retraining/replay requires restoring those external environments,
  model weights, and embedding caches (and internet access for Hugging Face encoders).
- **Other limitations:** labels are single-reader preferences with conflicting duplicate titles;
  test has no ICLP papers and over-represents CAV/LICS (lower-priority venues in train), so the
  venue-matched score (~0.622) is materially lower than random/grouped-title estimates (~0.658–0.660);
  hidden public/private splits are small; the current branch container has no explicit `is_paper`
  feature/post-processing rule (earlier v1–v3c pushed non-papers down by 10); and report title-page
  metadata still awaits the instructor name (the title page lists three implementers: Đặng Thành Phú
  (2452967), Dương Công Chí Dũng (2352204), and Phan Phước Thiện Quang (2412843)).
- **Append-only policy:** `_submited_container/` is append-only per `policy.md`. Do not modify
  existing container folders or any committed `_submited_container/*/*.csv`; add new methods in new
  folders and keep the exact submitted CSV unchanged.

## Report Deliverable

`report/` contains the English Typst report derived from
https://github.com/dungmilo123/report_template_hcmut_typst, with the template's `lib/` and `fonts/`
copied in so it builds standalone in-repo. Source: `report/main.typ`; compiled PDF:
`report/main.pdf`. Tables and figures are generated from committed CSV/JSON evidence by
`report/generate_assets.py`:

```bash
# Regenerate report tables/figures from committed evidence (standard library only)
uv run --frozen python report/generate_assets.py
# Build the standalone PDF with bundled fonts (run from repository root)
typst compile report/main.typ report/main.pdf --font-path report/fonts --root report
```

The report includes the repository URL, submission source commit `0472800`, submission container and CSV
hashes, the Kaggle team name (`RTX5090`), the three selected submission identifiers, metric and
validation analysis, error analysis, and reproduction limitations. The title page lists Đặng Thành
Phú (2452967), Dương Công Chí Dũng (2352204), and Phan Phước Thiện Quang (2412843); the instructor
name remains an `[TO FILL: Instructor name]` placeholder.

## Repository Layout

```text
.
├── README.md, policy.md, method-log.md, CLAUDE.md, assignment_data_mining_261.md
├── pyproject.toml, uv.lock          # uv environment (Python 3.12, CPU torch)
├── datasets/                        # raw competition CSVs + enriched copies (read-only)
├── artifacts/                       # small committed evidence JSONs; large caches are gitignored
├── src/reading_priority/            # shared data, metric, baseline, embed, finetune, rankloss,
│                                    # crossfit, oof, device, parallel
├── scripts/                         # prepare_data, embed, oof_cache, finetune_rank, eval_blend,
│                                    # compare_submissions, build_*_notebook
├── experiments/                     # one-off experiment scripts behind method-log.md
├── notebooks/                       # generated notebooks (colab_v2, pipeline_v3a)
├── tests/                           # shared tests + container collector
├── report/                          # HCMUT Typst report source, lib/, fonts/, tables/, figures/,
│                                    # generate_assets.py, main.typ, main.pdf
└── _submited_container/             # isolated submission containers (append-only)
    ├── khoalemodel_pair_l2/         # current main branch submission (source commit 0472800)
    ├── title-emb_ensemble/          # v1 historical baseline
    ├── mse-ft-minilm_ensemble/      # v2 historical
    ├── rank-ft-minilm_ensemble/     # v3a historical fallback
    └── rank-ft-3avg_ensemble/       # v3c historical main (before branch switch)
```

`notebooks/colab_v2.ipynb` runs v2 on Colab; `notebooks/pipeline_v3a.ipynb` (despite its name)
runs the v3c/v3a historical chain locally or on Colab. Both are generated by
`scripts/build_colab_notebook.py` / `scripts/build_pipeline_notebook.py`; never edit them by hand
(rerun the builder after changing an embedded file).
