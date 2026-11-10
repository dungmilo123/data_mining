# ft-bge-title_multi-specter_blend

**Method.** Two heads predict, for each paper, an expected gain `(Label-1)/4` and
a probability `P(Label>1)`; their outputs are averaged 0.75 / 0.25.

- **Fine-tuned BGE title encoder (weight 0.75).** `BAAI/bge-base-en-v1.5`
  fine-tuned on training titles with a 5-class head, deployed at epoch 4.
- **Multi-kernel ensemble (weight 0.25).** Kernel ridge regression (gain) and
  logistic regression (probability) on a sum of five kernels: BGE, Qwen3 and
  SPECTER2 title embeddings, character TF-IDF, and venue/year.

**Selection policy.** Score `0.75*gain + 0.25*prob`; keep the top 66% (393 of
596 test papers), order them by predicted gain, give the rest priority 0.

**Course technique.** Regression (kernel ridge) and classification (logistic
regression, fine-tuned classifier).

## Files

| File | Purpose |
|---|---|
| `run.py` | Entry point. No arguments: build and validate the submission CSV. |
| `config.json` | Frozen recipe (candidate, epoch, blend weight, policy, output name). |
| `goal/` | Model code: features, fine-tuning driver, policy, protocol, runner, CLI. |
| `runtimes/gpu/`, `runtimes/specter2/` | Isolated environments for fine-tuning and SPECTER2 encoding. |
| `tests/` | Tests for the model code. |
| `score.json` | Recorded scores and their status. |
| `experiment-log.md`, `lessons.md` | Full experiment history and lessons. |

Shared inputs used from the project: `src/reading_priority/{data,metric,splits}.py`,
`datasets/`, and caches under `artifacts/`.

## Run

```
uv sync --frozen
uv sync --project _submited_container/ft-bge-title_multi-specter_blend/runtimes/gpu
uv sync --project _submited_container/ft-bge-title_multi-specter_blend/runtimes/specter2
uv run --frozen python _submited_container/ft-bge-title_multi-specter_blend/run.py
```

Output: `ft-bge-title_multi-specter_blend.csv` in this folder.

## Status

The submission CSV and the score have **not** been regenerated in this checkout.
Missing inputs: `artifacts/change10/authorized-v1/submission-vectors/` (Qwen
vectors) and `artifacts/change10/assets-v1/models/` (SPECTER2 weights); the code
that built them was removed in the repo cleanup. Scores in `score.json` are
copied from `experiment-log.md`.
