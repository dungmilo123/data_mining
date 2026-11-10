# Reading-Priority Ranking — Multi-Kernel + Fine-Tuned BGE Pipeline

HCMUT **Data Mining (CO3029)** assignment. Given **2,494 papers rated 1–5** by one researcher (`datasets/train.csv`), predict reading priorities for **596 unrated papers** (`datasets/test_formatted.csv`). The task models **personal reading preference**, not objective scientific quality.

## Exact Evaluation Metric

Within each 298-paper hidden test split (Public and Private):

1. Exclude papers with `priority == 0`.
2. Sort recommended papers (`priority > 0`) by `priority` descending, breaking ties by `id` as **text** ascending (`"1000" < "999"`). Positions start at $r = 1$.
3. Compute discounted quality over the $m$ recommended papers:
   $$g_r = \frac{\text{Label}_r - 1}{4}, \quad w_r = \frac{1}{\log_2(r + 1)}, \quad Q = \frac{\sum_{r=1}^{m} w_r g_r}{\sum_{r=1}^{m} w_r}$$
   (with $Q = 0$ if $m = 0$).
4. Compute recall over all worthwhile papers ($\text{Label} > 1$) in the split before exclusion:
   $$R = \frac{\#\{\text{recommended papers with Label} > 1\}}{\#\{\text{all papers in split with Label} > 1\}}$$
   (with $R = 0$ if no worthwhile papers exist).
5. Final harmonic score:
   $$\text{Score} = \begin{cases} \frac{2QR}{Q+R} & \text{if } Q > 0 \text{ and } R > 0, \\ 0 & \text{otherwise.} \end{cases}$$

## Data & Covariate Shift

- `datasets/Test.csv` is wrapped in Rich Text Format (RTF). Always load `datasets/test_formatted.csv` generated and verified by `scripts/prepare_data.py`. Never modify files inside `datasets/`.
- Training labels (1–5): `903 / 514 / 438 / 367 / 272` (worthwhile rate `Label > 1`: 63.8%).
- Observable venue shift: `iclp` has 456 training rows (mean rating 2.94) and **0** test rows; test venues are `cav` (221), `lics` (187), `kr` (151), and `lpnmr` (37). All `iclp` rows are kept in training folds so transferable terminology is preserved, while 298-paper validation holdouts match the observable test venue quotas (`cav 109, lics 94, kr 76, lpnmr 19, iclp 0`) with normalized-title groups kept intact.

## Best Model (`0.75 * ft-title + 0.25 * multi-specter`)

The best model combines a frozen multi-representation kernel ensemble with a supervised fine-tuned BGE title encoder:

1. **Frozen Multi-Kernel Ensemble (`multi-specter`)**:
   - Sums five RBF/exponential cosine kernels ($w_b \exp(-\gamma_b (1 - K_b))$):
     - **BGE title**: `BAAI/bge-base-en-v1.5` (rev `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`), weight `1.0`, $\gamma = 4.0$.
     - **Qwen title**: `Qwen/Qwen3-Embedding-0.6B` (1024-d, no instruction), weight `1.0`, $\gamma = 4.0$.
     - **SPECTER2 title**: `allenai/specter2_base` + `allenai/specter2` classification adapter, weight `1.0`, $\gamma = 4.0$.
     - **Character TF-IDF (`char`)**: fold-fitted `char_wb` n-grams 3–5 (`min_df=2`, sublinear TF, L2 norm), weight `0.5`, $\gamma = 1.0$.
     - **Metadata (`meta`)**: fold-fitted one-hot venue + linear/quadratic min-max scaled year, weight `0.3`, $\gamma = 1.0$.
   - Fits `KernelRidge(alpha=1.0, kernel='precomputed')` on expected gain $(\text{Label}-1)/4$ and `LogisticRegression(C=1.0, solver='newton-cg')` on $\mathbb{1}[\text{Label} > 1]$.
2. **Supervised Fine-Tuned BGE Title Encoder (`ft-title`)**:
   - Fine-tunes `BAAI/bge-base-en-v1.5` on fold training titles with a 5-class linear head (`CrossEntropyLoss(label_smoothing=0.05)`, dropout `0.1`, CLS pooling, L2 normalization, embeddings + bottom 6 encoder layers frozen, AdamW `lr=3e-5`, `weight_decay=0.01`, `batch_size=32`, `max_length=64`, `seed=20261028`, 6 candidate epochs on CV; fixed deployment `epoch=4`).
   - Derives expected gain $\sum_{c=1}^{5} p_c \frac{c-1}{4}$ and inclusion probability $1 - p_1$.
3. **Blend & Selection Policy**:
   - Blends utilities: `gain = 0.75 * gain_ft + 0.25 * gain_frozen` and `prob = 0.75 * prob_ft + 0.25 * prob_frozen`.
   - Selection score: `0.75 * clip(gain, 0, 1) + 0.25 * prob`, keeping the top **66%** (`round(0.66 * N)` = 393 of 596 test papers) and ranking selected papers by predicted `gain` descending (`m..1`), with `0` for excluded papers.

## Validation Evidence

Evaluated on two disjoint sets of 20 venue-matched 298-paper holdouts with intact normalized-title groups:

| Candidate | Selection Mean (seeds 42–61) | Confirmation Mean (seeds 62–81) | Confirmation Q / R / Selected | Paired Delta vs. Incumbent (Confirmation) | Public LB (External Feedback) |
|---|---:|---:|---:|---:|---:|
| Incumbent (`incumbent`: BGE KRR $\alpha=1,\gamma=2$ + logistic $C=1$, top 70%) | 0.60348 | 0.61589 | — / — / 70.0% | — | 0.66303 |
| Frozen multi-kernel (`multi-specter`, top 70%) | 0.61546 | — | — | +0.01198 (selection) | Not queried |
| **Final blend (`0.75 ft-title + 0.25 multi-specter`, epoch 4, top 66%)** | **0.61952** | **0.63390** | **0.51085 / 0.83597 / 66.0%** | **+0.01802** (95% t-CI `[+0.01549, +0.02054]`, 20/20 wins) | **0.66989** |

- **Selection manifest digest** (`artifacts/goal/splits.json`): `b72343caae17201b465c01c23cb08d40080a8dc7d364526ca533fc12a02b281a`
- **Confirmation manifest digest** (`artifacts/goal/confirmation-splits.json`): `c4fe5c92c531a37a7b288a0bc6c7cdeb1091a3c5b3ee69223367f1259a24e503`
- **Deployed submission CSV** (`_submited_container/ft-bge-title_multi-specter_blend/ft-bge-title_multi-specter_blend.csv`): 596 rows, 393 positive priorities, SHA-256 `8e2d80024f60545d30e40c20582b2ead83348f9be07e92a491af90da9e8ad118`.
- **Private leaderboard performance**: Unknown. Public LB scores are post-freeze external feedback and were never used for model or policy selection. See `_submited_container/ft-bge-title_multi-specter_blend/experiment-log.md` and `_submited_container/ft-bge-title_multi-specter_blend/lessons.md` for full ablations.

## Repository Layout

```text
.
├── AGENTS.md, README.md, policy.md, pyproject.toml, uv.lock
├── datasets/                      (original inputs + test_formatted.csv)
├── scripts/prepare_data.py
├── src/reading_priority/          (shared: data.py, metric.py, splits.py)
├── tests/                         (shared: metric, data, prep, split tests)
└── _submited_container/
    └── ft-bge-title_multi-specter_blend/   (the model; see policy.md)
        ├── abstract.md, config.json, run.py, score.json
        ├── experiment-log.md, lessons.md
        ├── goal/                  (model code)
        ├── runtimes/gpu/, runtimes/specter2/
        └── tests/
```

## Reproducible Commands

```bash
# 1. Environment & data verification
uv sync --frozen
uv sync --project _submited_container/ft-bge-title_multi-specter_blend/runtimes/gpu
uv sync --project _submited_container/ft-bge-title_multi-specter_blend/runtimes/specter2
uv run --frozen python scripts/prepare_data.py --check

# 2. Build/verify fixed split manifests and SPECTER2 title embeddings
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py manifest --protocol selection
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py manifest --protocol confirmation
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py encode-specter --kind title

# 3. Evaluate baseline and frozen multi-kernel ensemble
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py evaluate --candidate incumbent --out artifacts/goal/runs/incumbent.json
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py evaluate --candidate multi-specter --out artifacts/goal/runs/multi-specter.json

# 4. Run GPU BGE title fine-tuning and confirmation evaluation
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py finetune --name ft-title --epochs 6
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py finetune --name ft-title --epochs 6 --protocol confirmation
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py blend-predictions --predictions artifacts/goal/predictions/ft-title-confirmation.json --finetune ft-title --candidate multi-specter --weight 0.75 --epoch 4 --policy blend=0.75,fraction=0.66 --protocol confirmation --out artifacts/goal/runs/final-confirmation.json
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py evaluate --candidate incumbent --protocol confirmation --out artifacts/goal/runs/incumbent-confirmation.json
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py compare --baseline artifacts/goal/runs/incumbent-confirmation.json --challenger artifacts/goal/runs/final-confirmation.json

# 5. Train on all 2,494 labelled rows and write/validate the 596-row test submission
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py write-submission --candidate multi-specter --finetune ft-title --epoch 4 --weight 0.75 --policy blend=0.75,fraction=0.66 --out _submited_container/ft-bge-title_multi-specter_blend/ft-bge-title_multi-specter_blend.csv
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py validate-submission --csv _submited_container/ft-bge-title_multi-specter_blend/ft-bge-title_multi-specter_blend.csv

# 6. Run automated test suite
uv run --frozen python -m unittest discover -s tests -t . -v
```
