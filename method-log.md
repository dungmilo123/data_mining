# Method log

One row per method tried. **Append only**: add new rows at the bottom, never
edit or delete old rows. Read this before proposing a method, so nothing is
tried twice.

## Rules for adding a row

- Add the row as soon as the method has an offline score, whether it helped or not.
- **Score** is the mean over the 20 selection splits (seeds 42–61), from
  `src/reading_priority/metric.py`. Delta is the paired difference against the
  best method at that time, on identical splits.
- **Hyper runs** counts runs that only changed settings. The limit is 5 per
  method (`direction.md`).
- **Status** is one of: `best`, `kept` (useful as a component), `dropped`.
- If a submission was predicted, give its folder under `_submited_container/`.
- Leave a cell as `—` when the value does not exist. Never fill in a guess.

## Log

| Date | Method | Idea in one line | Score | Delta vs best | Hyper runs | Confirmation | Public | Status | Folder |
|---|---|---|---:|---:|:---:|---:|---:|---|---|
| 2026-10-28 | `bge-title-krr` | Kernel ridge + logistic on BGE title embeddings, keep top 70% | 0.60348 | — | — | 0.61589 | 0.66303 | kept (baseline) | — |
| 2026-10-28 | `multi-specter-kernels` | Sum of BGE + Qwen3 + SPECTER2 title kernels, plus char TF-IDF and venue/year | 0.61546 | +0.01198 | 2 | — | — | kept (component) | — |
| 2026-10-28 | `ft-bge-title` | BGE title encoder fine-tuned with a 5-class head, used alone | 0.59968 | −0.00380 | 3 | — | — | kept (component) | — |
| 2026-10-28 | `ft-bge-title_multi-specter_blend` | 0.75 fine-tuned BGE + 0.25 multi-kernel ensemble, keep top 66% | 0.61952 | +0.01604 | 4 | 0.63390 | 0.66989 | **best** | `_submited_container/ft-bge-title_multi-specter_blend/` |
| 2026-10-28 | `abstract-text` | Add abstracts, as a SPECTER2 block or as fine-tuning text | 0.61122 | −0.00424 | 2 | — | — | dropped | — |
| 2026-10-28 | `gbm-pca-views` | Histogram gradient boosting on PCA-32 embedding views | 0.60441 | −0.01105 | 1 | — | — | dropped | — |
| 2026-10-28 | `svr-gain-head` | Epsilon-insensitive SVR in place of kernel ridge | 0.61310 | −0.00236 | 1 | — | — | dropped | — |
| 2026-10-28 | `bagged-kernel-ridge` | 5× bootstrap bagging of the kernel ridge | 0.61294 | −0.00252 | 1 | — | — | dropped | — |
| 2026-11-10 | `bge-title-krr` (re-run) | Baseline re-run from the container on Windows, to check reproduction | 0.60348 | — | 0 | — | — | reproduced | — |

Rows dated 2026-10-28 are copied from the experiment log in the best model's
folder; they were not re-run in this checkout. Their hyper-run counts are
estimated from that log. Deltas for those rows are against the method they were
compared with in the log (the baseline, or `multi-specter-kernels` for the
dropped rows).

## Sample row to copy

Replace every `<...>`; do not leave this sample in the table.

```
| <YYYY-MM-DD> | `<method-name>` | <what is new, in one line> | <0.00000> | <+0.00000> | <n of 5> | <0.00000 or —> | <0.00000 or —> | <best / kept / dropped> | <_submited_container/method-name/ or —> |
```

Example of a filled row (illustration only, not a real result):

```
| 2026-11-12 | `e5-large-kernel-added` | Add an E5-large title kernel to the multi-kernel ensemble | 0.62100 | +0.00148 | 1 | — | — | dropped | — |
```
