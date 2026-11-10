# Direction: reach 0.69

**Read first, before doing anything:**

1. `AGENTS.md`: the competition rules, the exact metric and the evaluation discipline.
2. `policy.md`: how every submission must be packaged under `_submited_container/{method_name}/`.

Both are binding. If this file conflicts with either, they win.

3. `method-log.md`: every method already tried, with its score.

## Two rules about `method-log.md`

- **Do something different from the log.** Before starting, read every row. A
  new method must differ from all of them in its approach, not only in its
  settings. If your idea matches a row, including a `dropped` one, pick another
  idea. In the write-up, say which rows are closest and how yours differs.
- **Always append, even when the score is low.** Every method you score gets a
  row: worse than the best, worse than the baseline, or abandoned midway. A low
  score is recorded with status `dropped`. This is what stops the next person
  from trying it again.

## `_submited_container/` is append-only

- **Do not modify, rename, move or delete anything already inside
  `_submited_container/`.** Existing model folders are frozen records.
- **Only append:** a new method gets a new folder,
  `_submited_container/{method_name}/`. To improve an existing method, create a
  new folder under a new name and leave the old one as it is.
- **If a change to an existing folder seems necessary, stop and ask the user
  first.** Do nothing there until they say yes. This includes small fixes such
  as typos, paths and regenerated outputs.

## Goal

Raise the leaderboard score from **0.66989** (Public, current best) to **0.69**.
That is **+0.020**. The final ranking uses the Private split, which we cannot
see, so the goal is pursued and judged offline.

## Where we are

| | Score |
|---|---:|
| Current best, Public leaderboard | 0.66989 |
| Current best, offline confirmation (seeds 62–81) | 0.63390 |
| Current best, offline selection (seeds 42–61) | 0.61952 |
| Offline ceiling with perfect selection and ordering | 0.7516 |

Current best = `_submited_container/ft-bge-title_multi-specter_blend/`.

The offline score has run about 0.036 below Public. That gap comes from a single
leaderboard reading, so treat it as a rough conversion, not a constant.

## Offline gate (what "0.69" means in practice)

A new model is accepted only if all three hold:

1. Paired difference against the current best on identical splits is
   **at least +0.020**, with the 95% interval lower bound above 0.
2. Mean on a **fresh** confirmation set is **at least 0.654**
   (0.63390 + 0.020). Seeds 62–81 are already used; build seeds 82–101 and
   freeze the recipe before scoring on them.
3. Metric reference tests and the leakage guards pass.

Honest expectation: the last search spent 24 variants for +0.016 offline and
ended on a plateau. Another +0.020 needs new information or a new kind of
model, not more tuning of the current one.

## Step 0: make the current model run here

Nothing below can be measured until this is done.

- Restore `artifacts/goal/` and `artifacts/change10/` from the training machine
  (Qwen vectors, SPECTER2 weights, embedding caches, submission CSV).
- Reproduce the incumbent at 0.60348 and the current best at 0.61952 on the
  selection splits. A mismatch stops all further work.

## How to work: research new methods, do not tune

The gain must come from **new approaches and methods**, not from adjusting the
settings of existing ones.

- **Research first.** Before building, look for approaches not yet tried here:
  recent papers, public solutions to similar ranking and recommendation tasks,
  new pretrained models, new public data sources. Write down the idea and why
  it should help before running it.
- **Hyperparameter limit: 5 runs per method, no more.** A hyperparameter run is
  any run that changes only settings of the same method (learning rate, epochs,
  regularisation, kernel width, blend weight, cutoff fraction, seeds). After 5
  such runs, freeze the best setting and move to a different method.
- **If a method does not help within its 5 runs, drop it.** Do not rescue it
  with more tuning.

## Where the gain can come from

The log shows ranking quality is the limit: perfect ordering adds 0.023 and
perfect cutoff only 0.009. So work on prediction quality, in this order.

1. **More and stronger embedding kernels.** Adding a third semantic kernel was
   the largest single gain so far (+0.012 for the ensemble). Try larger or
   differently trained encoders as extra kernels: a bigger Qwen3 embedding
   model, an E5 or GTE model, SciNCL, the SPECTER2 proximity adapter.
2. **More diverse fine-tuned encoders.** Fine-tuning helped only through
   blending (+0.006), because its errors differ from the frozen kernels. Fine-tune
   a second, different base encoder and several seeds, then blend.
3. **A training objective that matches the metric.** The log shows only a
   5-class cross-entropy head. Try a ranking or ordinal loss, since the score
   rewards ordering high-label papers first.
4. **Learned blending.** Replace the fixed 0.75 / 0.25 blend with a small
   stacking model fitted on inner-fold predictions.
5. **New public information per paper.** The DOI field links to Semantic
   Scholar. Citation counts, fields of study and reference lists are public and
   allowed if documented. Abstract text already failed twice; do not repeat it.
6. **Selection cutoff by expected score.** Low priority: at most +0.009.

## Do not repeat

Already tested with no gain (see `lessons.md` in the model folder): kernel
bandwidth and ridge strength, bagging, SVR head, gradient boosting, author-token
kernel, dropping `iclp` rows, abstracts as text or as a SPECTER2 block, lower
fine-tune learning rates, and policy-only tuning.

## Rules for this goal

- One hypothesis per variant, compared on identical splits. Cap: 25 scored
  variants in total, of which at most 5 hyperparameter runs for any one method.
- No tuning on the Public leaderboard and no use of test labels (`AGENTS.md`).
- Every predicted submission goes into `_submited_container/{method_name}/`
  with `abstract.md`, `config.json`, `run.py`, the CSV and `score.json`
  (`policy.md`).
- Present the candidate, its offline evidence and its risks for human review
  before any Kaggle upload.

## Done means

A model folder under `_submited_container/` that passes the offline gate above,
with its score reproduced from a clean run, reviewed, and then submitted.
