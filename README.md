# Reading-Priority Ranking — Assignment Data Mining — 261

Kaggle course assignment **"Assignment Data Mining — 261"**
([competition page](https://www.kaggle.com/competitions/assignment-data-mining-261); local rules in
`assignment_data_mining_261.md`). Given **2,494 papers rated 1–5** by one reader
(`datasets/train.csv`), assign each of the **596 unrated test papers** (`datasets/test.csv`) a
reading priority: `0` excludes the paper, a positive value recommends it, and a larger value means
read sooner.

## Team and Selected Submissions

- **Kaggle team name:** RTX5090
- **Instructor:** Vu Ngoc Tu
- **Implementers:** Đặng Thành Phú (2452967), Dương Công Chí Dũng (2352204),
  Phan Phước Thiện Quang (2412843), Lê Đức Nguyên Khoa (2411603)
- **Repository:** https://github.com/dungmilo123/data_mining (branch `main`)

The three final selected Kaggle submissions, one container each in `_submited_container/`. Each
committed CSV is the exact file submitted to Kaggle (`id,priority`, 596 test rows + header, all positive
priorities distinct); `.gitattributes` keeps CSV bytes unchanged so the digests below stay valid.

| Kaggle submission identifier | Container (`_submited_container/…`) | Selected | MD5 / SHA-256 of the committed CSV | Cross-fit | Public LB | Private LB |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `khoalemodel_pair_l2.csv` | `khoalemodel_pair_l2` | 381 | `1b7de10144cda20a5b29cb5faf8a8253` / `893be261cfd193a006faa96b438f664e2c7ffa52cf61c1ed8de8f82868340df3` | 0.66062 | not recorded | not recorded |
| `rank-ft-3avg-bgel-spec2ad-order_ensemble.csv` | `rank-ft-3avg-bgel-spec2ad-order_ensemble` (v3h) | 350 | `c7ef78ca33a7401de3d7d56d937c40f1` / `1e7cb99e87059914d3b2b9894ed0fda5c40407dce0181752c6c23e5d2adb0b80` | 0.6624 | 0.67232 | 0.63719 |
| `v3c_bgelf12.csv` | `rank-ft-3avg-bgel_ensemble` (v3d) | 350 | `1afc9b00adc0ca4da500a7a9551d64b4` / `9cf674d8ef2bbc779da96e44133b17b8de9859737f24867218fd93cfa63338ea` | 0.6620 | 0.67252 | 0.63440 |

Leaderboard values come from each container's `score.json` (user-reported Kaggle results, never used
for tuning). `v3c_bgelf12.csv` is the legacy upload name of `rank-ft-3avg-bgel_ensemble.csv`
(`"legacy_name"` in its `config.json`; same bytes, MD5 `1afc9b00…`).

### What the selected models do

**`khoalemodel_pair_l2`** is a regression-based ensemble of five components on paper titles, venues,
and labels:

| Component | Description | Weight |
| --- | --- | ---: |
| TF-IDF Ridge | Word 1–2 and character 3–5 TF-IDF of title, Ridge `alpha = 10`, target `(Label - 1) / 4` | 15.57% |
| MPNet SVR | RBF-kernel SVR on frozen MPNet title embeddings (`C = 1.2`, `epsilon = 0.045`) | 14.39% |
| SPECTER2 dual SVR | SVR on a 55% proximity / 45% regression SPECTER2 adapter kernel (`C = 2.5`, `epsilon = 0.02`) | 13.73% |
| MiniLM-L6 pairwise ranker | Fine-tuned `sentence-transformers/all-MiniLM-L6-v2` on concatenated venue and title text with pairwise logistic loss | 28.68% |
| BGE-small pairwise ranker | Fine-tuned `BAAI/bge-small-en-v1.5` on title with pairwise logistic loss | 27.63% |

Each predictor is z-scored across the unlabeled inference batch. Blend weights are fitted by
projected gradient descent on within-fold ranking pairs with L2 penalty `0.05` (60 steps); each
predictor uses only the training labels and metadata/embeddings, never test labels. The selection
policy keeps the top 64% of test papers (`k = round(596 × 0.64) = 381`), ranks them by blended
score with ascending text ID tie-break, and maps ranks to distinct positive priorities in `(0, 10]`.
All other test rows receive priority `0`. The committed `rank_outputs.json` and `mini_outputs.json`
hold the two neural rankers' predictions for all 46 training/validation splits, so the CSV and every
validation mode can be replayed without neural retraining.

**`rank-ft-3avg-bgel_ensemble` (v3d)** blends, after one calibration map per ranking component
(`crossfit.calibrate_oof` / `calibrate_test`):

- the v1 part: Ridge 1.0, RBF SVR 0.5, similarity-weighted kNN 0.5 and multinomial logistic regression
  0.5 (expected rating) on title embeddings of six pretrained models, word/character TF-IDF of the title
  and a one-hot of venue, year, `is_paper`, `record_type`, `paper_type`, `publication_status`;
  non-papers are pushed below every paper;
- four pairwise ranking-loss fine-tunes on `"<venue> | <title>"` (4 epochs, lr 3e-5, batch 16):
  MiniLM-L6 seed offsets 0 and 100 and BGE-small at 2.5 / 3 each, and BGE-large with the embeddings and
  first 12 of 24 layers frozen at weight 1.

The priority-0 cutoff (2.044) is tuned on the full 5-fold out-of-fold blend (`baseline.best_cutoff`,
seed 42); 350 test papers (58.7%) are selected and mapped to `(0, 10]` in score order.

**`rank-ft-3avg-bgel-spec2ad-order_ensemble` (v3h)** selects exactly v3d's 350 papers (same blend and
cutoff) and orders them by a second blend: the v3d blend plus, at weight 2, an SVR (`C = 3`,
`epsilon = 0.01`, target `(Label - 1) / 4`) on the mean RBF kernel of SPECTER2 proximity and regression
adapter title embeddings.

All three use regression as the course method (Ridge, kernel SVR, fine-tuned neural scorers); v3d and
v3h also use classification (logistic regression) and kNN. The competition metric is the harmonic mean
of position-weighted relevance `Q` and coverage `R` of papers rated above 1; the local implementation is
`src/reading_priority/metric.py`, checked against an independent implementation in
`tests/test_metric.py`.

## Data

### Input files and sources

| File | Rows | Source | Used by |
| --- | ---: | --- | --- |
| `datasets/train.csv` | 2,494 | Kaggle competition, Data tab (`id,title,venue,year,authors,doi,Label`) | all (labels) |
| `datasets/test.csv` | 596 | Kaggle competition, Data tab (same columns without `Label`) | all (ids, output order) |
| `datasets/train_enriched_reviewed_v3.csv` | 2,494 | Additional data: metadata-enriched copy of `train.csv`, same ids and row order, about 40 extra columns (`is_paper`, `record_type`, `paper_type`, `publication_status`, `venue_full_name`, `abstract`, …) | all three load rows through it; v3d/v3h use `is_paper`, `record_type`, `paper_type`, `publication_status` |
| `datasets/test_enriched_reviewed_v3.csv` | 596 | Additional data: enriched copy of `test.csv`, same ids and order | as above |

The enriched files are committed and checksummed like the competition files, but no script in the
repository produces them and how they were prepared is not recorded.
`khoalemodel_pair_l2` uses only the competition columns `id`, `title`, `venue` and `Label` (its SPECTER2
encoder reads `datasets/train.csv` / `test.csv` directly); v3d and v3h additionally use the four
metadata fields listed above. No other external data is used. The only preparation step is the integrity
check of the four CSVs (SHA-256, row counts, columns, matching ids and labels; digests in
`datasets/README.md`):

```bash
uv run --frozen python scripts/prepare_data.py --check
```

Every derived file (embedding caches, out-of-fold predictions, fine-tuned weights) is written to
`artifacts/` (or to `DM_ARTIFACTS=<dir>`), never to `datasets/`.

### Pretrained models

The pretrained encoders are public and are downloaded from the Hugging Face Hub on first use, at the
pinned revision (commit SHA) below; nothing is uploaded and no weights are committed.

| Model | Revision | Pinned in | Used by |
| --- | --- | --- | --- |
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | `src/reading_priority/hub.py`, `khoalemodel_pair_l2/train_mini.py` | all three |
| `sentence-transformers/all-mpnet-base-v2` | `e8c3b32edf5434bc2275fc9bab85f82640a19130` | `hub.py` | all three |
| `sentence-transformers/allenai-specter` | `2c68eeca61259b2dd70c3f2628219f925df7031a` | `hub.py` | v3d, v3h |
| `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | `hub.py`, `khoalemodel_pair_l2/train_bge.py` | all three |
| `BAAI/bge-base-en-v1.5` | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` | `hub.py` | v3d, v3h |
| `BAAI/bge-large-en-v1.5` | `d4aa6901d3a41ba39fb536a557fa166f842b0e09` | `hub.py` | v3d, v3h |
| `intfloat/e5-large-v2` | `f169b11e22de13617baa190a028a32f3493550b6` | `hub.py` | v3d, v3h |
| `allenai/specter2_base` | `3447645e1def9117997203454fa4495937bfbd83` | `khoalemodel_pair_l2/encode.py`, `scripts/embed_specter2_adapters.py` | `khoalemodel_pair_l2`, v3h |
| `allenai/specter2` (proximity adapter) | `2081559630a80fc5851d8f798a05ba81e9468089` | same | `khoalemodel_pair_l2`, v3h |
| `allenai/specter2_regression` (regression adapter) | `a9d105def7a081c8f7c5a88ab4145646901c6003` | same | `khoalemodel_pair_l2`, v3h |

`khoalemodel_pair_l2/encode.py` and `train_*.py` additionally check every downloaded file against the
size and SHA-256 / git blob hash the Hub reports for that revision.

### Dataset facts

- Labels `1:903, 2:514, 3:438, 4:367, 5:272` (63.8% worthwhile, `Label > 1`).
- Train venues `kr 661, cav 657, lics 604, iclp 456, lpnmr 116`; test venues
  `cav 221, lics 187, kr 151, lpnmr 37` (no `iclp` in test).
- Titles average 8.4 words (train) and 8.3 words (test); `authors` is filled 92.3% / 93.1%.
- The competition metric rewards selecting worthwhile papers (`Label > 1`) and ordering them well, so
  the priority-0 cutoff and selection rate matter more than calibrated rating values.

## Environment, Dependencies and Seeds

All Python runs use [uv](https://docs.astral.sh/uv/) with Python `>=3.12,<3.13` and locked
dependencies (`--frozen` installs exactly the lock file). Three environments, each a `pyproject.toml` +
`uv.lock`:

| Environment | Used for | Pinned versions |
| --- | --- | --- |
| `.` (repository root) | every container's `run.py`, tests, `scripts/` | numpy 2.5.4, scipy 1.18.1, pandas 3.1.0, scikit-learn 1.9.1, sentence-transformers 6.2.0, torch 2.14.1 (CPU wheel), transformers 5.20.2, tokenizers 0.23.3, huggingface-hub 2.3.0, safetensors 0.8.0, nbformat 5.11.1 |
| `experiments/specter2` | `khoalemodel_pair_l2/encode.py` (the `adapters` package needs transformers 4.57) | adapters 1.3.0, transformers 4.57.6, tokenizers 0.22.2, torch 2.14.1 (CPU wheel), numpy 2.5.4 |
| `experiments/gpu` | GPU training: `khoalemodel_pair_l2/train_*.py`, `verify_*.py`, and `scripts/finetune_rank.py` when a GPU is wanted (the root environment has CPU-only torch) | torch 2.14.1 (CUDA 12.6 wheels), transformers 5.20.2, tokenizers 0.23.3, sentence-transformers 6.2.0, safetensors 0.8.0, huggingface-hub 2.3.0, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.0 |

```bash
uv sync --frozen                                   # root environment
# The other two are created on first `uv run --project experiments/<name> --frozen ...`
```

`scripts/embed_specter2_adapters.py` (v3h only) runs in the root environment with `adapters` layered on
top: `uv run --frozen --with adapters==1.3.0 …` (resolves adapters 1.3.0 with transformers 4.57.6).

Random seeds are fixed in code:

- Shared folds `StratifiedKFold(5, shuffle=True, random_state=42)`; each fold scored on 200 random
  298-row subsets; cutoffs by `baseline.best_cutoff(…, seed=42)`.
- v1 part and ranking fine-tunes (`scripts/oof_cache.py`, `scripts/finetune_rank.py`): fold k fitted
  with seed `42 + k (+ seed offset)`, the full-train fit with `42 (+ seed offset)`; v3d/v3h use seed
  offsets 0 and 100. The SPECTER2 adapter embedding uses `torch.manual_seed(0)`; its SVR is
  deterministic.
- `khoalemodel_pair_l2`: seed 42 (folds and ensemble optimizer), 137 (MiniLM ranker), 42 (BGE-small
  ranker), 20261213 (grouped-title confirmation split), 8801–8805 (venue-matched draws), `42 + k`
  (inner grouped splits).

## Reproduction

Run every command from the repository root.

### Verify the committed submissions (clean clone, no downloads, no training)

```bash
uv sync --frozen
uv run --frozen python -m unittest discover -s tests -t . -v   # shared tests + all three containers' tests
md5sum _submited_container/*/*.csv                              # compare with the table above
```

Each container's tests check the CSV contract (596 rows in `test.csv` order, priorities finite in
`[0, 10]`, distinct positives) and its MD5. Tests that rebuild a CSV from the gitignored caches are
skipped while those caches are absent. One container at a time:
`uv run --frozen python -m unittest discover -s _submited_container/<container>/tests -v`.

### `khoalemodel_pair_l2`

```bash
d=_submited_container/khoalemodel_pair_l2
# 1. Embedding caches from the pinned public models (CPU)
uv run --frozen python scripts/embed.py sentence-transformers/all-mpnet-base-v2
uv run --project experiments/specter2 --frozen python "$d/encode.py"
# 2. id,priority CSV from the caches and the committed ranker receipts
uv run --frozen python "$d/run.py" --out rebuilt.csv
# 3. Local validation
uv run --frozen python "$d/run.py" score      # development cross-fit
uv run --frozen python "$d/run.py" confirm    # grouped-title nested confirmation
uv run --frozen python "$d/run.py" matched    # venue-matched nested confirmation
uv run --frozen python "$d/run.py" fit        # refit blend weights and fraction (fit.json)
```

Without `--out`, `run.py` writes the committed CSV only when the rebuilt MD5 equals `expected_md5`.
To retrain the two neural rankers on all 46 splits instead of using the receipts, point every command,
including step 1, at a fresh cache (`DM_ARTIFACTS=<dir>`; the CSV then goes to `<dir>/csv/`) and run
before step 2:

```bash
uv run --project experiments/gpu --frozen python "$d/train_mini.py"
uv run --project experiments/gpu --frozen python "$d/train_bge.py"
uv run --project experiments/gpu --frozen python "$d/verify_mini.py"   # epoch-3/4 checkpoints reproduce the saved test predictions
uv run --project experiments/gpu --frozen python "$d/verify_bge.py"
```

The training scripts use CUDA when available and fall back to CPU.

### `rank-ft-3avg-bgel_ensemble` (v3d)

```bash
d=_submited_container/rank-ft-3avg-bgel_ensemble
uv run --frozen python scripts/embed.py                         # title embeddings of the six models
uv run --frozen python scripts/oof_cache.py                     # v1 part: out-of-fold + test predictions
uv run --frozen python scripts/finetune_rank.py                 # ft_rank (MiniLM)
uv run --frozen python scripts/finetune_rank.py --test
uv run --frozen python scripts/finetune_rank.py --tag s100 --seed-offset 100
uv run --frozen python scripts/finetune_rank.py --tag s100 --seed-offset 100 --test
uv run --frozen python scripts/finetune_rank.py --tag bges --model BAAI/bge-small-en-v1.5
uv run --frozen python scripts/finetune_rank.py --tag bges --model BAAI/bge-small-en-v1.5 --test
# BGE-large ranker: GPU recommended, so run it in the CUDA environment
uv run --project experiments/gpu --frozen python scripts/finetune_rank.py --tag bgel_f12 --model BAAI/bge-large-en-v1.5 --freeze 12
uv run --project experiments/gpu --frozen python scripts/finetune_rank.py --tag bgel_f12 --model BAAI/bge-large-en-v1.5 --freeze 12 --test
uv run --frozen python "$d/run.py" --out rebuilt_v3d.csv         # id,priority CSV
uv run --frozen python "$d/run.py" score                         # local validation
```

`run.py` fits any missing component itself, and refuses a cached ranking component whose stored
settings (`artifacts/oof/<name>_meta.json`) differ from its `config.json`.

### `rank-ft-3avg-bgel-spec2ad-order_ensemble` (v3h)

Same `artifacts/oof/` cache as v3d, plus the SPECTER2 adapter title embeddings:

```bash
d=_submited_container/rank-ft-3avg-bgel-spec2ad-order_ensemble
uv run --frozen --with adapters==1.3.0 python scripts/embed_specter2_adapters.py
uv run --frozen python "$d/run.py" --out rebuilt_v3h.csv
uv run --frozen python "$d/run.py" score
```

Compare a rebuilt CSV with the committed one:
`uv run --frozen python scripts/compare_submissions.py rebuilt.csv _submited_container/<container>/<container>.csv`
(selection overlap, order, Spearman, rows that differ).

### Expected local validation results

Cross-fit = 5-fold `StratifiedKFold(random_state=42)`, each fold's cutoff (or fraction) tuned without
that fold's labels, each fold scored as the mean over 200 random 298-row subsets.

| Container | Protocol (command) | Score | Q | R |
| --- | --- | ---: | ---: | ---: |
| `khoalemodel_pair_l2` | Development cross-fit (`run.py score`); blend weights and fraction were fitted on all development folds, so mildly optimistic | 0.66062 | 0.55125 | 0.82496 |
| `khoalemodel_pair_l2` | Same folds, fixed 64% selection (`fixed` in `score.json`) | 0.65696 | 0.55018 | 0.81521 |
| `khoalemodel_pair_l2` | Grouped-title nested confirmation (`run.py confirm`; title groups never split, weights and fraction re-learned on inner folds) | 0.65789 | 0.55870 | 0.80011 |
| `khoalemodel_pair_l2` | Venue-matched nested confirmation (`run.py matched`; five held-out draws with the test venue counts) | 0.62214 | 0.49428 | 0.84004 |
| v3d `rank-ft-3avg-bgel_ensemble` | Cross-fit (`run.py score`) | 0.6620 | 0.5540 | 0.8237 |
| v3h `rank-ft-3avg-bgel-spec2ad-order_ensemble` | Cross-fit (`run.py score`; cutoff from the selection blend, order from the order blend) | 0.6624 | 0.5545 | 0.8237 |

Earlier, not selected versions (cross-fit / public LB, from `method-log.md`): v1 title ensemble
0.6518 / 0.66185, v2 + MiniLM MSE fine-tune 0.6565 / 0.66478, v3a ranking-loss fine-tune
0.6597 / 0.66804, v3c three ranking fine-tunes 0.6604 / 0.67141. v3d is v3c plus the BGE-large ranker.
The SD of one cross-fit score is about 0.007 and a 298-row public score has SD ≈ 0.02, so differences
of a few thousandths between these versions are within noise; the test set has no ICLP papers and
over-represents CAV and LICS, which is why the venue-matched score is materially lower.

## Hardware and Runtime

Measured for this README on an Intel Core i7-14650HX laptop (32 GB RAM) with an NVIDIA RTX 4060 Laptop
GPU (8 GB), for `khoalemodel_pair_l2` from a clean export of the repository:

| Step | Time |
| --- | ---: |
| `scripts/embed.py sentence-transformers/all-mpnet-base-v2` (CPU, including the model download) | 1 min 24 s |
| `encode.py` in `experiments/specter2` (CPU, including the downloads, both adapters) | 1 min 40 s |
| `run.py` (CSV) / `score` / `fit` / `confirm` / `matched` | 5 s / 10 s / 9 s / 23 s / 21 s |
| One full-train ranker fit on the GPU (`learn` of `train_mini.py` / `train_bge.py`, 2,494 rows, 4 epochs) | 3.9 s / 6.7 s |

`train_mini.py` and `train_bge.py` each fit 46 splits, so a full retrain takes minutes on such a GPU
(estimate) and much longer on CPU.

The components v3d and v3h share with the earlier v3c were timed in the project's 2026-11-12
from-scratch run on an 8 GB-RAM CPU machine (`DM_THREADS=4 DM_WORKERS=1`, one training job at a time;
project records): `embed.py` (six models, ~4 GB of downloads) about 30 min, `oof_cache.py` about
51 min, MiniLM ranking fine-tune 34 + 11 min (out-of-fold + `--test`), its second seed 31 + 9 min,
BGE-small 60 + 15 min. The BGE-large ranker needs more than 2 GB RAM and was trained on a Colab T4 GPU
(about 2 min per fold, per the v3d abstract). `embed_specter2_adapters.py` takes about 7 min on CPU.
The shared scripts use CUDA only when torch has it and the GPU's compute capability is ≥ 7.0;
`DM_DEVICE=cpu|cuda` overrides that choice.

## Repository Layout

```text
.
├── README.md, policy.md, method-log.md, CLAUDE.md, assignment_data_mining_261.md
├── pyproject.toml, uv.lock          # root uv environment (Python 3.12, CPU torch)
├── datasets/                        # competition and enriched CSVs (read-only) + README with SHA-256
├── _submited_container/             # the three selected submissions (policy.md)
│   ├── khoalemodel_pair_l2/
│   ├── rank-ft-3avg-bgel-spec2ad-order_ensemble/
│   └── rank-ft-3avg-bgel_ensemble/
├── src/reading_priority/            # shared data, metric, models, cross-fit, OOF cache, pinned model revisions
├── scripts/                         # embeddings, OOF cache, ranking fine-tunes, evaluation, CSV comparison
├── experiments/                     # one-off experiments behind method-log.md
│   ├── specter2/                    # uv environment: SPECTER2 adapters (pyproject.toml, uv.lock)
│   └── gpu/                         # uv environment: CUDA ranker training (pyproject.toml, uv.lock)
├── tests/                           # shared tests and the container test collector
└── artifacts/                       # small committed evidence JSONs; caches and weights are gitignored
```

`policy.md` describes the container contract: each folder holds its `abstract.md`, `config.json`
(with `expected_md5`), `run.py`, CSV, `score.json`, model package and tests, and the committed CSVs are
never overwritten.

## Limitations

- **Reproduction from a clean clone:** the repository holds all source code, the three locked
  environments and the three submitted CSVs; the pretrained models download from the Hugging Face Hub
  at the pinned revisions. Embedding caches (`*.npy`) and fine-tuned weights (`*.safetensors`) are not
  committed: they are regenerated by the commands above, with a GPU recommended for the neural rankers
  (`khoalemodel_pair_l2`'s MiniLM and BGE-small rankers, the BGE-large ranker of v3d/v3h). A rebuild is
  not guaranteed to be bit-identical. For `khoalemodel_pair_l2`, regenerating its embedding caches on
  CPU and rebuilding from the committed ranker receipts reproduced the cross-fit, grouped-title and
  venue-matched scores to five decimals and the same 381 selected papers, but three adjacent near-tie
  pairs swapped order (score gaps 2e-5 to 1.2e-4), so the CSV MD5 differed (`d3dadd31…` instead of
  `1b7de101…`). Retraining its rankers on the RTX 4060 gave full-train test predictions with Spearman
  0.990 (MiniLM) and 0.992 (BGE-small) against the receipts (GPU nondeterminism). The `expected_md5`
  of v3d and v3h is tied to the original `artifacts/oof/` cache; their abstracts state that a fresh run
  reproduces the CSV only up to float noise, and they were not rebuilt from scratch for this README
  (several CPU hours plus a GPU for BGE-large).
- **Additional data provenance:** the enriched `*_enriched_reviewed_v3.csv` files are committed and
  checksummed, but how they were produced is not recorded; v3d and v3h depend on four of their fields.
- **Data and validation limits:** labels are single-reader preferences with conflicting duplicate
  titles; the test proportions shift towards CAV and LICS and omit ICLP; public/private splits are
  small (about 298 rows each); `khoalemodel_pair_l2` has no explicit `is_paper` feature or
  post-processing rule. Validation differences of a few thousandths are within noise.
- **Submission metadata:** `khoalemodel_pair_l2`'s leaderboard values are not recorded
  (`score.json` has `"public_lb": null`); the value 0.67369 appears only in the message of the commit
  that added the container and is unverified.
