# Reading-Priority Ranking — Assignment Data Mining — 261

Kaggle course assignment **"Assignment Data Mining — 261"**
([competition page](https://www.kaggle.com/competitions/assignment-data-mining-261); local rules in
`assignment_data_mining_261.md`). Given **2,494 papers rated 1–5** by one reader
(`datasets/train.csv`), assign each of the **596 unrated test papers** (`datasets/test.csv`) a
reading priority: `0` excludes the paper, a positive value recommends it, and a larger value means
read sooner.

## Team and Selected Submission

- **Kaggle team name:** RTX5090
- **Instructor:** Vu Ngoc Tu
- **Implementers:** Đặng Thành Phú (2452967), Dương Công Chí Dũng (2352204),
  Phan Phước Thiện Quang (2412843), Lê Đức Nguyên Khoa (2411603)
- **Repository:** https://github.com/dungmilo123/data_mining (branch
  `main`: https://github.com/dungmilo123/data_mining/tree/main)
- **Selected container:** `_submited_container/khoalemodel_pair_l2/`
- **Selected CSV:** `_submited_container/khoalemodel_pair_l2/khoalemodel_pair_l2.csv`
  (`id,priority`, 596 test rows + header; 381 positive priorities, all distinct; MD5
  `1b7de10144cda20a5b29cb5faf8a8253`; SHA-256
  `893be261cfd193a006faa96b438f664e2c7ffa52cf61c1ed8de8f82868340df3`)
- **Submission tree provenance:** branch `main`, sourced from commit
  `04728000ed66ed014cb3628dd1a5f2243854dbba` (short `0472800`) on branch `monoz2509k`;
  `main` received the identical container tree in commit `9dadeba`.

### What the selected model does

`khoalemodel_pair_l2` is a regression-based ensemble of five components on paper titles, venues,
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
All other test rows receive priority `0`. The competition metric is the harmonic mean of
position-weighted relevance `Q` and coverage `R` of papers rated above 1; the local metric
implementation is `src/reading_priority/metric.py`.

### Recorded results

| Validation protocol (`khoalemodel_pair_l2`) | Score | Q | R | Notes |
| --- | ---: | ---: | ---: | --- |
| Development cross-fit (`run.py score`) | 0.66062 | 0.55125 | 0.82496 | Weights and fixed fraction use all development folds; mildly optimistic |
| Development fixed 64% selection | 0.65696 | 0.55018 | 0.81521 | Mean 319.0 selected per fold |
| Grouped-title nested confirmation (`run.py confirm`) | 0.65789 | 0.55870 | 0.80011 | Title groups split across folds; mean 308.0 selected |
| Venue-matched nested confirmation (`run.py matched`) | 0.62214 | 0.49428 | 0.84004 | Five draws matching test venue counts; mean 393.0 selected |

Because the test set has no ICLP papers and over-represents CAV and LICS, the venue-matched score
is materially lower than random or grouped-title estimates. The hidden public and private splits
are each about 298 rows, so small differences are within sampling noise.

Public-leaderboard metadata for the selected container is ambiguous: `score.json` has
`"public_lb": null` and `abstract.md` says no public result is available, whereas the commit
message of `0472800` contains `0.67369 named khoalepairrl2`. The value 0.67369 is unverified
commit-message metadata, not an audited leaderboard result, and was not used for tuning. The
private leaderboard score is unknown.

Historical reference containers recorded in the repository:

| Model | Container | Cross-fit | Public LB |
| --- | --- | ---: | ---: |
| v1 title ensemble | `title-emb_ensemble` | 0.6518 | 0.66185 |
| v2 + MSE fine-tune | `mse-ft-minilm_ensemble` | 0.6565 | 0.66478 |
| v3a ranking fine-tune (fallback) | `rank-ft-minilm_ensemble` | 0.6597 | 0.66804 |
| v3c three ranking fine-tunes | `rank-ft-3avg_ensemble` | 0.6604 | 0.67141 |

## Data and Method Summary

- **Inputs:** `datasets/train.csv` (2,494 rows, columns `id,title,venue,year,authors,doi,Label`)
  and `datasets/test.csv` (596 rows, same columns without `Label`). Enriched copies
  (`*_enriched_reviewed_v3.csv`) add metadata fields but no script in the repository produces
  them and their origin is not recorded; the selected container uses only raw columns.
- **Dataset facts:** labels `1:903, 2:514, 3:438, 4:367, 5:272` (63.8% worthwhile, `Label > 1`);
  train venues `kr 661, cav 657, lics 604, iclp 456, lpnmr 116`; test venues
  `cav 221, lics 187, kr 151, lpnmr 37` (no `iclp` in test). Titles average 8.4 words (train) and
  8.3 words (test); `authors` is filled 92.3% / 93.1%. No external training data is used.
- **Approach:** regression throughout (Ridge, kernel SVR, fine-tuned neural rankers), with
  multinomial logistic regression also present in historical ensembles. Earlier versions (`v1`–`v3c`)
  combined title embeddings, TF-IDF, and metadata one-hot features; the selected branch container
  replaces them with the five-title-model blend above. The competition metric rewards selecting
  worthwhile papers (`Label > 1`) and ordering them well, so the priority-0 cutoff and selection rate
  matter more than calibrated rating values.
- **Validation design:** the shared folds are `StratifiedKFold(5, shuffle=True, random_state=42)`,
  scored over 200 random 298-row subsets per fold. The selected container adds a grouped-title
  nested protocol (`StratifiedGroupKFold(5, random_state=20261213)`) and a venue-matched nested
  protocol to test robustness to duplicate titles and venue shift.

## Repository Layout

```text
.
├── README.md, policy.md, method-log.md, CLAUDE.md, assignment_data_mining_261.md
├── pyproject.toml, uv.lock          # uv environment (Python 3.12, CPU torch)
├── report/                          # English Typst report (main.typ, main.pdf), assets, fonts
├── datasets/                        # competition and enriched CSVs (read-only)
├── _submited_container/             # isolated submission containers (append-only per policy.md)
│   ├── khoalemodel_pair_l2/         # selected main-branch container (source commit 0472800)
│   ├── title-emb_ensemble/          # historical v1
│   ├── mse-ft-minilm_ensemble/      # historical v2
│   ├── rank-ft-minilm_ensemble/     # historical v3a
│   └── rank-ft-3avg_ensemble/       # historical v3c
├── src/reading_priority/            # shared data, metric, models, cross-fit, OOF, parallel helpers
├── scripts/                         # embedding, OOF cache, fine-tune, evaluation, notebook builders
├── tests/                           # shared tests and container test collector
├── experiments/                     # one-off experiments behind method-log.md
├── notebooks/                       # generated Colab/pipeline notebooks (do not edit by hand)
└── artifacts/                       # small committed evidence JSONs; large caches are gitignored
```

`policy.md` makes `_submited_container/` append-only: never modify existing container folders or
committed `_submited_container/*/*.csv`; new methods go in new folders.

## Running the Container and Tests

The project uses **uv** with Python `>=3.12,<3.13` and a locked `uv.lock`.
CPU-only PyTorch is pinned via the `pytorch-cpu` index.

```bash
uv sync --frozen

# Verify the selected container's committed CSV and unit tests (10 tests, no training)
uv run --frozen python -m unittest discover -s _submited_container/khoalemodel_pair_l2/tests -v
md5sum _submited_container/khoalemodel_pair_l2/khoalemodel_pair_l2.csv
# Expected MD5: 1b7de10144cda20a5b29cb5faf8a8253

# Rebuild the selected CSV from the recorded cache (writes only if MD5 matches)
uv run --frozen python _submited_container/khoalemodel_pair_l2/run.py
# Other modes: score | confirm | matched | fit; use --out PATH to write elsewhere
```

`run.py` writes to the committed container CSV only when the rebuilt MD5 matches `expected_md5`;
`--out PATH` (or `DM_ARTIFACTS=<dir>`, which writes to `<dir>/csv/`) avoids overwriting it.
Full retraining commands are listed in `_submited_container/khoalemodel_pair_l2/abstract.md`; they
require reconstructing external `experiments/specter2` and `experiments/gpu` project directories,
the `adapters` package, and gitignored embedding matrices and model weights (see Limitations).

Run the shared test suite without training (about 30 s):

```bash
uv run --frozen python -m unittest discover -s tests -t . -v
```

## Report

The English Typst report is in `report/`: source `report/main.typ`, compiled PDF
`report/main.pdf`. The title page lists instructor Vu Ngoc Tu, the four implementers above, the
Kaggle team name `RTX5090`, the selected container and CSV digests, and the three selected
submission identifiers. Tables and figures are generated from committed CSV/JSON evidence by
`report/generate_assets.py`:

```bash
# Regenerate report tables/figures from committed evidence (standard library only)
uv run --frozen python report/generate_assets.py

# Build the standalone PDF with bundled fonts (run from repository root)
typst compile report/main.typ report/main.pdf --font-path report/fonts --root report
```

## Kaggle Submission Identifiers and Branch Status

The three selected Kaggle submission identifiers and their containers:

| Kaggle submission identifier | Container | Branch status | Recorded scores |
| --- | --- | --- | --- |
| `khoalemodel_pair_l2.csv` | `_submited_container/khoalemodel_pair_l2` (`khoalemodel_pair_l2.csv`) | Present on `main` and `monoz2509k` | Cross-fit 0.66062; public/private not recorded in container |
| `rank-ft-3avg-bgel-spec2ad-order_ensemble.csv` | `_submited_container/rank-ft-3avg-bgel-spec2ad-order_ensemble` | Present on `monoz2509k` only (not in `main` tree) | Cross-fit 0.6624; `score.json` records public 0.67232, private 0.63719 |
| `v3c_bgelf12.csv` | `_submited_container/rank-ft-3avg-bgel_ensemble` (legacy name `v3c_bgelf12.csv`) | Present on `monoz2509k` only (not in `main` tree) | Cross-fit 0.6620; `score.json` records public 0.67252, private 0.63440 |

Branch facts checked against the repository refs:

- `monoz2509k` contains 10 containers: the three selected containers above plus
  `mse-ft-minilm_ensemble`, `rank-ft-3avg-bgel-spec2_ensemble`,
  `rank-ft-3avg-bgel-spec2ad-b05_ensemble`, `rank-ft-3avg-bgel-spec2ad_ensemble`,
  `rank-ft-3avg_ensemble`, `rank-ft-minilm_ensemble`, and `title-emb_ensemble`.
- **No container or committed CSV named `v3c_bgelf12` exists in any branch, tag, or history.**
  The reproducible container for that submission is `rank-ft-3avg-bgel_ensemble`: its
  `config.json` sets `"legacy_name": "v3c_bgelf12.csv"`, and its `abstract.md` states that its CSV
  (MD5 `1afc9b00adc0ca4da500a7a9551d64b4`) is identical to the `v3c_bgelf12.csv` candidate
  produced by `experiments/make_candidates.py`. The candidate file
  `artifacts/experiments/candidates/v3c_bgelf12.csv` itself is not committed on any branch.
- `main` contains five containers: `khoalemodel_pair_l2` plus the historical containers
  `title-emb_ensemble`, `mse-ft-minilm_ensemble`, `rank-ft-minilm_ensemble`, and
  `rank-ft-3avg_ensemble`.
- No tags exist on the remote; other branches (`fm/data-mining-report-audit-fix`,
  `phsuuuuuu`, `worktree-ceiling-abstract-research`) contain no `v3c_bgelf12` container either.

## Limitations and Documentation Notes

- **Incomplete from-scratch reproduction:** large embedding arrays and model weights are
  gitignored and not committed. `abstract.md`'s retraining commands reference
  `experiments/specter2` and `experiments/gpu` project directories that are absent from the
  branch tree, and `encode.py` imports `adapters` from the external specter2 environment.
  `run.py predict` also loads cached embedding matrices, so a clean clone can verify the committed
  CSV and its unit tests but cannot replay or retrain end to end without restoring those external
  environments and caches.
- **Stale project notes:** `CLAUDE.md` and `method-log.md` retain the earlier history naming v3c
  (`rank-ft-3avg_ensemble`) as the main submission and have no `khoalemodel_pair_l2` row. This
  README and `report/main.pdf` document the actual `main`-branch container instead.
- **Data and validation limits:** labels are single-reader preferences with conflicting duplicate
  titles; the test proportions shift towards CAV and LICS and omit ICLP; public/private splits are
  small (about 298 rows each); the selected container has no explicit `is_paper` feature or
  post-processing rule. Validation differences of a few thousandths are within noise.
- **Submission metadata:** the `v3c_bgelf12.csv` identifier maps to the
  `rank-ft-3avg-bgel_ensemble` container rather than a folder of the same name; the selected
  container's public leaderboard value is not audited (`public_lb: null`), and 0.67369 appears
  only as unverified commit-message metadata.
