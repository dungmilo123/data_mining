# Model Submission Isolation and Reproducibility Policy

## 1. Core Principle

Every time a submission is predicted, all model-specific files used to produce it MUST be placed in
that model's own folder under the root-level `_submited_container/` directory:

`_submited_container/{method_name}/`

`{method_name}` is the name of the method (what the model does), for example
`rank-ft-3avg-bgel_ensemble`. Version labels such as `v3d` are recorded in `config.json`, not used as
folder names.

The folder is the model's complete submission boundary. It works like a Docker image, but it is a
plain directory: actual Docker images are not required. It must hold everything model-specific that
is needed to initialize, execute, reproduce, and score the model.

A model MUST NOT depend on another model's folder.

`_submited_container/` holds only the selected Kaggle submissions: `khoalemodel_pair_l2`,
`rank-ft-3avg-bgel-spec2ad-order_ensemble` and `rank-ft-3avg-bgel_ensemble`. Their folders and committed
CSVs are frozen: they MUST NOT be modified, renamed or moved, and new work goes into a new folder. A folder is
added or removed only when the selected submissions change. Any change to an existing folder, and any
removal, requires asking the user first and waiting for their approval.

## 2. Required Contents

Each `_submited_container/{method_name}/` folder MUST contain:

| File | Content |
|---|---|
| `abstract.md` | A brief description of the method, the files, the run commands, and the current status. |
| `config.json` | The frozen configuration (weights, component settings, seeds, output name, `expected_md5`). |
| `run.py` | The single entry point. With no arguments it builds and validates the submission CSV. |
| `{method_name}.csv` | The submission (`id,priority`, all 596 test IDs in `datasets/test.csv` order). |
| `score.json` | The score (score, Q, R, per fold, percent selected, protocol), the public LB if known, and whether it was re-run or copied from notes. |
| model code | All model-specific source, in a subfolder that is a Python package with a name unique across containers (`pair_l2`, `rank_ft3l`, `rank_ft3ko`), so all container tests can run in one process. |
| dependencies | Any model-specific environment (`pyproject.toml`, `uv.lock`). `khoalemodel_pair_l2` also uses the two locked environment projects in `experiments/` (section 3); the other models need only the shared one. |
| `tests/` | `unittest` tests for the model-specific code, in modules with unique names (`test_<package>.py`, no `__init__.py`). |

If a required file cannot be produced (for example a missing cache), `abstract.md` and `score.json`
MUST say so explicitly.

## 3. Shared Project Resources

The rest of the project is the common environment. Models reuse it and do not copy it:

- `src/reading_priority/`: shared code (`data.py` paths, loaders and submission contract;
  `metric.py`; `baseline.py`; `embed.py`; `finetune.py`; `rankloss.py`; `crossfit.py` validation
  protocol and calibration; `oof.py` prediction cache; `device.py`; `parallel.py`).
- `datasets/`: shared input CSVs. Never modified.
- `scripts/`: general-purpose scripts (`prepare_data.py`, `embed.py`, `embed_specter2_adapters.py`,
  `oof_cache.py`, `finetune_rank.py`, `eval_blend.py`, `compare_submissions.py`).
- `experiments/`: one-off experiment scripts (results in `method-log.md`), not used by any container, and two
  locked uv environment projects for steps that cannot run in the shared environment:
  `experiments/specter2/` (`adapters` 1.3.0, which needs transformers 4.57) and `experiments/gpu/` (CUDA 12.6
  torch for neural ranker training), each with its own `pyproject.toml` and `uv.lock`.
- `tests/`: tests for the shared code; `tests/test_containers.py` also collects every container's tests.
- `artifacts/`: shared caches (embeddings, `artifacts/oof/` component predictions, experiment
  outputs). `DM_ARTIFACTS=<dir>` points the whole project at another cache folder.
- `pyproject.toml`, `uv.lock`: the shared environment (`requires-python` pins Python 3.12; a local
  `.python-version` is git-ignored).

Shared, general-purpose code stays in these directories. Anything specific to one model belongs in
that model's folder.

## 4. Isolation

A model must:

- Include all model-specific files required for execution.
- Declare its dependencies and execution requirements.
- Provide a clear entry point (`run.py`).
- Define its configuration and input/output expectations (`config.json`, `abstract.md`).
- Not depend on another model's folder.
- Not modify shared project resources during execution, except adding missing cache entries under
  `artifacts/` (resumable, refused when stored settings differ from `config.json`).

## 5. Execution and Reproducibility

Every model must be runnable by pointing at its folder, with no manual source edits and no reliance
on another model's state:

```
uv run --frozen python _submited_container/{method_name}/run.py
uv run --frozen python _submited_container/{method_name}/run.py score
uv run --frozen python -m unittest discover -s _submited_container/{method_name}/tests -v
```

The first command must: resolve the declared dependencies, load `config.json`, read the permitted
shared resources, run the model, write `{method_name}.csv` into the model's folder, validate it and
report its md5 against `expected_md5`. `--out PATH` writes the CSV elsewhere instead (e.g. to compare
a clean re-run without touching the submitted file). With `DM_ARTIFACTS=<dir>` set and no `--out`, the
CSV goes to `<dir>/csv/{method_name}.csv`, never into the model folder. The committed
`{method_name}.csv` is never overwritten with a different md5: `run.py` refuses and exits with an error.

## 6. Evaluation and Scoring

All models use the same evaluation protocol (cross-fit CV on the seed-0 folds,
`reading_priority.crossfit.crossfit_score`) and the single canonical metric in
`src/reading_priority/metric.py`. Never tune on the test set or on public-LB feedback.

Each model records its own results in its own `score.json`. One model's outputs must never overwrite
another model's. Every method tried, submitted or not, gets a row in `method-log.md`.

## 7. Acceptance Criteria

A submission is valid only if:

- It has a dedicated folder `_submited_container/{method_name}/`, named after the method.
- It contains every file listed in section 2.
- It runs independently of other models, reusing only shared resources.
- It produces `{method_name}.csv` with the required schema.
- Its score is recorded in `score.json` and can be reproduced.

## 8. History

The folders were created in the 2026-11 restructuring from the earlier `data/submission_*.csv`
files (v1 `submission_baseline.csv`, v2 `submission_v2.csv`, v3a `submission_v3a.csv`, v3c
`submission_v3c.csv`). The v3b candidate (`submission_v3b.csv`, both fine-tunes at 1.5) and the
rank-average blends of earlier uploads (`submission_blend4.csv`, `submission_blend4_k418.csv`,
`submission_blend3_past.csv`) were dropped: they have no container and live only in the
pre-refactor backup (`dm_old/data/`). `experiments/blend_submissions.py` can still write such blends
to `artifacts/experiments/`; they are not reproducible submissions.

On 2026-12-18 the folder was reduced to the three selected submissions. The earlier containers
`title-emb_ensemble` (v1), `mse-ft-minilm_ensemble` (v2), `rank-ft-minilm_ensemble` (v3a) and
`rank-ft-3avg_ensemble` (v3c) were removed from the tree; they remain in the git history.

**Final Rule: Treat every `_submited_container/{method_name}/` folder as an independent, reproducible
model package. The existing project directories are shared infrastructure, not files to copy into
every submission.**
