# AGENTS.md

Assignment: rank 596 test papers for one researcher's reading priority.
**Full spec lives in `README.md` — read it before coding.** This file only holds the rules that
are easy to get wrong.

## Hard rules

- Deliver `submission.csv` with columns `id,priority`, **all 596 test IDs exactly once**, finite
  nonnegative priorities. `0` = do not recommend.
- Must use at least one in-class technique: classification, regression, clustering, or
  itemset-based recommendation on the train labels.
- Also produce a report and keep the repo reproducible.

## Do not get these wrong

- **Coverage is recall, not diversity.** Title similarity is irrelevant. Every positive-priority
  paper is included, so recommending all 298 papers per split forces `R = 1`; excluding one can
  only lose coverage.
- **Score is the harmonic mean** `2QR/(Q+R)`, not a 60/40 linear blend.
- **Ties break by `id` as text** (`"1000" < "999"`). Emit distinct priorities.
- **`datasets/Test.csv` is an RTF document**, not a CSV. Unescape it before parsing.
- Never leak `Label` into test-time features; validate on a 298-paper holdout scored with the
  exact formulas in `README.md`.

## Environment

```bash
uv sync                         # .venv from pyproject.toml + uv.lock
uv run python <script>
```
