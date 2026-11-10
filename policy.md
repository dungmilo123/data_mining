# Model Submission Isolation and Reproducibility Policy

## 1. Core Principle

Every time a submission is predicted, all files used to produce it MUST be placed in that model's own folder under the root-level `_submited_container/` directory:

`_submited_container/{method_name}/`

`{method_name}` is the name of the method (what the model does), for example `ft-bge-title_multi-specter_blend`. Internal labels such as `goal` or `change12` are not used.

The folder is the model's complete submission boundary. It works like a Docker image, but it is a plain directory: actual Docker images are not required. It must hold everything model-specific that is needed to initialize, execute, reproduce, and score the model.

A model MUST NOT depend on another model's folder.

`_submited_container/` is append-only. Existing model folders MUST NOT be modified, renamed, moved or deleted. New work goes into a new folder. Any change to an existing folder requires asking the user first and waiting for their approval.

## 2. Required Contents

Each `_submited_container/{method_name}/` folder MUST contain:

| File | Content |
|---|---|
| `abstract.md` | A brief description of the method, the files, the run command, and the current status. |
| `config.json` | The frozen configuration (weights, policy, seeds/epochs, output name). |
| `run.py` | The single entry point. With no arguments it builds and validates the submission CSV. |
| `{method_name}.csv` | The submission (`id,priority`, all 596 test IDs). |
| `score.json` | The score (Q, R, score, percent selected, protocol) and whether it was re-run or copied from a log. |
| model code | All model-specific source, in a subfolder. |
| dependencies | Any model-specific environment (`pyproject.toml`, `uv.lock`). |
| `tests/` | Tests for the model-specific code. |

If a required file cannot be produced (for example a missing cache), `abstract.md` and `score.json` MUST say so explicitly.

## 3. Shared Project Resources

The rest of the project is the common environment. Models reuse it and do not copy it:

- `src/reading_priority/`: shared code (`data.py`, `metric.py`, `splits.py`).
- `datasets/`: shared datasets. Never modified.
- `scripts/`: general-purpose scripts (`prepare_data.py`).
- `tests/`: tests for the shared code.
- `artifacts/`: shared caches and permitted generated artifacts.
- `pyproject.toml`, `uv.lock`: the shared environment.

Shared, general-purpose code stays in these directories. Anything specific to one model belongs in that model's folder.

## 4. Isolation

A model must:

- Include all model-specific files required for execution.
- Declare its dependencies and execution requirements.
- Provide a clear entry point (`run.py`).
- Define its configuration and input/output expectations (`config.json`, `abstract.md`).
- Not depend on another model's folder.
- Not modify shared project resources during execution.

## 5. Execution and Reproducibility

Every model must be runnable by pointing at its folder, with no manual source edits and no reliance on another model's state:

```
uv run --frozen python _submited_container/{method_name}/run.py
```

That command must: resolve the declared dependencies, load `config.json`, read the permitted shared resources, run the model, write `{method_name}.csv` into the model's folder, and validate it.

## 6. Evaluation and Scoring

All models use the same evaluation protocol and the single canonical metric in `src/reading_priority/metric.py`.

Each model records its own results in its own `score.json`. One model's outputs must never overwrite another model's.

## 7. Acceptance Criteria

A submission is valid only if:

- It has a dedicated folder `_submited_container/{method_name}/`, named after the method.
- It contains every file listed in section 2.
- It runs independently of other models, reusing only shared resources.
- It produces `{method_name}.csv` with the required schema.
- Its score is recorded in `score.json` and can be reproduced.

**Final Rule: Treat every `_submited_container/{method_name}/` folder as an independent, reproducible model package. The existing project directories are shared infrastructure, not files to copy into every submission.**
