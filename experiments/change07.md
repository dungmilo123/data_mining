# Change 07 finalization and submission readiness

> **Historical scope.** The four-tuple closed registry, the one-time
> confirmation event and the no-promotion rules below governed this change only.
> They are not current search limits, not a ban on retrying a hypothesis and not
> competition rules. See `experiments/goal.md` for the active gate and search
> policy.

**Status: local finalization complete; awaiting human review. No Kaggle action.**
The one-time confirmatory event was consumed on 2026-10-24. The sealed primary
`semantic-krr-bge` passed the predeclared material audit; the fallback
`classical-char` also passed. The primary final score is `0.560914` and the
fallback final score is `0.566052`; the higher fallback result was reported but
did **not** promote the fallback, as predeclared. Private performance is
unknown and no Public feedback was used.

## 1. Sealed decision

The closed registry admitted exactly four frozen deployment tuples. The D4
engineering rubric (not a significance test) selected:

| Role | Candidate | Exact tuple |
|---|---|---|
| Primary | `semantic-krr-bge` | Change 03 cache-v2 normalized-title BGE KRR alpha=1/gamma=2 + accepted C=1 binary inclusion head; `top-blend` fraction `0.70`, alpha `0.75`, blend-only clipping, raw-gain order, ceiling count |
| Fallback | `classical-char` | Change 02 `multiclass-logistic/char`, C=1; accepted `char_wb` 2–5, min_df=2, max_features=50,000; `top-blend` fraction `0.70`, alpha `1.0`, expected-gain order, ceiling count |

The frozen matched leader was `historical-full` at `0.600569`. The shortlist
contained `semantic-krr-bge`, `historical-bge` and `historical-full`;
`classical-char` missed the paired-deficit threshold by `0.000376`. The
lower-complexity rule selected `semantic-krr-bge` as primary and
`classical-char` as the distinct fallback. The complete checks are in
`artifacts/change07/main-v3/decision.json`; the decision seal is
`94d1e25572d5999615a31435bc34ceac6b75569400e54af37caf629708aeeab4`.

## 2. Development comparison

Frozen deployment tuples, unchanged ten partitions, full precision in
`artifacts/change07/main-v3/comparison.json`:

| Candidate | Matched Q | Matched R | Matched score (mean ± sample SD) | General diagnostic score |
|---|---:|---:|---:|---:|
| `classical-char` | 0.455248 | 0.836164 | 0.589344 ± 0.015454 | 0.644561 |
| `semantic-krr-bge` | 0.462680 | 0.834750 | 0.595254 ± 0.017672 | 0.659206 |
| `historical-bge` | 0.480027 | 0.799737 | 0.599813 ± 0.017205 | 0.658697 |
| `historical-full` | 0.480559 | 0.801010 | 0.600569 ± 0.015283 | 0.661252 |

Only two fixed semantic boundaries were fitted; classical and historical rows
reused accepted predictions after re-applying the frozen policy. Original
fold-adaptive rows remain separately identified. All six paired contrasts,
rating-level false exclusions, rating-1 inclusions, venue/LICS diagnostics,
appearance-versus-unique counts, examples and costs are in
`comparison.json`, `errors.json` and `resources.json`.

## 3. One-time confirmation

Population: all `2,196` development rows fit; exactly the original `298`
reserved IDs predicted. Both 298-ID priority vectors were written and sealed
before analytical final-label access. The shared journal at
`artifacts/change07/final-consumption.json` records one completed event.

| Candidate | Q | R | Score | Selected | Recovered worthwhile |
|---|---:|---:|---:|---:|---:|
| `semantic-krr-bge` (primary) | 0.420586 | 0.841772 | 0.560914 | 209 | 133 |
| `classical-char` (fallback) | 0.420175 | 0.867089 | 0.566052 | 209 | 137 |

Primary-minus-fallback score difference: `-0.005137` (Q `+0.000411`, R
`-0.025316`). Predeclared audit floors were `0.559909` score / `0.734750` recall
for the primary and `0.558435` / `0.736164` for the fallback. Both passed.
Rating-4/5 false-exclusion rates were `0.018519` (primary; 1/54) and `0.055556`
(fallback; 3/54), below their `0.161406` / `0.171084` ceilings. No material flag
was raised. The final receipt is
`artifacts/change07/main-v3/final/receipt.json`.

## 4. Submission

The selected primary was freshly fitted on all `2,494` training rows, including
ICLP and previously reserved records, and predicted all `596` formatted-test
IDs. Learned state was fitted on training rows only. Published CSV:

- `artifacts/change07/main-v3/submission/submission.csv`
- SHA-256: `85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec`
- 596 rows + header, exactly `id,priority`
- 418 selected, 178 excluded with priority `0`
- lexical ascending string-ID row order
- finite, nonnegative, distinct positive priorities preserving reading order
- independent validation passed every structural check in
  `submission/validation.json`

## 5. Clean reproduction

A new source snapshot was created without `.git`, `.venv`, fitted state or
Change 07 caches. The original inputs, accepted read-only references, sealed
decision, portable final receipt, correction authorization and hash-verified
pinned BGE assets were restored. `uv sync --frozen` created a fresh locked
environment, then the documented `generate` command freshly extracted BGE
vectors, fitted the selected pipeline on all 2,494 training rows, predicted the
596 test rows, wrote the CSV and validated it. **No `evaluate-final` call was
made.** The clean CSV is byte-identical:

| Check | Result |
|---|---|
| CSV bytes / SHA-256 | identical (`85c26d8b...`) |
| Selected IDs, priorities, mask/order | exact |
| Resolved configuration | exact |
| New protected-final evaluations | 0 |
| Command exits | 0 / 0 |

Evidence: `artifacts/change07/main-v3/clean-reproduction.json`.

## 6. Source correction disclosure

Two reservations were abandoned **before any truth access or predictions**:
`artifacts/change07/main` (decision-verifier return-shape defect) and
`artifacts/change07/main-v2` (vector-store assignment defect). The completed
event is in `artifacts/change07/main-v3`. Both abandoned reservations have
`truth_accessed: false` and no prediction hash; the journal retains them in
`abandoned_reserved`.

After the completed final event, three pre-submission implementation defects
were corrected in full-data generation: test-record lookup, priority-list
iteration and clean-snapshot asset-parent creation. The sealed final
predictions, evaluation and audit were not rerun or changed. A single
`submission-source-correction.json` binds the original decision/receipt to the
corrected source; it records zero new final evaluations. `generate` and
`verify` require that correction. This is a pre-submission engineering
correction, not a new confirmatory event.

## 7. Resources

- Fixed development comparison: 2 fits, 4.42 s wall, peak RSS 535,456 KiB.
- Prior matrix costs are reported separately: Change 03 1,231.65 s /
  2,032 fits; Change 04 16.09 s / 80 fits; Change 06 3.33 s.
- Clean reproduction: `uv sync --frozen` 0.11 s (warm offline cache) and fresh
  generate ~140 s wall on CPU.
- Encoders: BGE `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`; MPNet unused by the
  selected primary but remains pinned for candidate replay.

## 8. Limitations and handoff

- The final 298-paper set is a single holdout; development evidence reuses
  overlapping partitions and the modal tuple is post-selection.
- The primary final score was slightly below the fallback; it was retained
  because promotion by final score was forbidden. This is a real observed
  tradeoff, not a claim that the primary is better.
- Test has no ICLP papers while training retains ICLP; venue/author shift and
  author dependence remain observable risks.
- Private performance is unknown. The local CSV is preserved; no Kaggle upload,
  Public tuning, hidden-label inference or automatic follow-up change was made.

**Execution stops here for human review.**


## 9. User-reported Public feedback and exploratory alternatives

The user reported a Kaggle **Public** score of `0.66303` for the preserved
`semantic-krr-bge` submission (`artifacts/change07/submitted/semantic-krr-bge/`).
This is Public feedback only: Private remains unknown, the score did not alter
the sealed decision, and this workflow performed no upload.

At the user's request, two off-protocol local alternatives were generated after
the confirmatory event without retuning or new final evaluation:

| Candidate | Local CSV | Selected | SHA-256 |
|---|---|---:|---|
| `historical-full` | `artifacts/change07/alternatives/historical-full/submission.csv` | 387 | `ad9cf4e2ba22b34ddcc5466c617ad11dea56486a9e33f0c7afc6619a6baa268f` |
| `classical-char` | `artifacts/change07/alternatives/classical-char/submission.csv` | 418 | `0f90070f697bb287317722a6f83dfb81183ec8bae2d9f6ca6bf1ae54a7a29d5f` |

Both passed independent structural validation. They are explicitly exploratory
and off-protocol; Public leaderboard feedback must not be used to rewrite the
sealed decision or claim an independent improvement. No upload was performed.
