# Change 06 — Limited Phase 4 enriched-reading pilot

> Historical run record: the model-family limits and stop decision below apply
> to this limited pilot only. They do not prohibit new architectures, encoders,
> abstract/author hypotheses or controlled ablations under the current policy in
> `AGENTS.md` and `experiments/goal.md`.

**Status: completed exploratory pilot, awaiting review. Outcome: negative.**
The frozen `main-v5` snapshot was used without reacquisition or modification.
Title+abstract BGE and title+abstract TF-IDF+Ridge both degraded the fixed-policy
whole-split score relative to title-only BGE on all ten accepted outer
partitions. Additional abstract acquisition is **not justified by this pilot**.
No automatic follow-up change exists. Final performance is unmeasured and Private
performance is unknown.

## Scope and authorization

Change 05 was accepted with a `collect-more-data` recommendation and an
explicitly unapproved Phase 4. The user then authorized a **limited Phase 4
modeling pilot** on immutable `main-v5`, with these restrictions: no API
acquisition, no final-holdout access, no Kaggle action, no new encoder or model
family, no ensemble-weight search, no encoder fine-tuning and no automatic
follow-up. This change implements only that pilot.

Frozen input identity:

- feature-input identity:
  `a5ac711d6b23cadc80ac5cb8860851f6fd3d31cb8eb0bff9466953220e7502c9`
- snapshot provenance identity:
  `650a697aac5fae43866717ab9da30fa7f476020f152f341a8ad5a3494133f3a5`

## Frozen configurations

| ID | Representation | Estimator | Policy |
|---|---|---|---|
| `title_bge` | exact original title | accepted Change 03 KRR/BGE, saved outer predictions | fixed top-gain 0.70 |
| `enriched_bge` | `title + "\n\n" + abstract` for usable text; exact title otherwise | KRR, same per-outer alpha/gamma as `title_bge` | fixed top-gain 0.70 |
| `enriched_tfidf_ridge` | same enriched text | word TF-IDF (1–2 gram, min_df 2, max 30k) + Ridge alpha 1 | fixed top-gain 0.70 |

The title-only baseline is the accepted Change 03 `kernel-ridge/bge` saved
prediction set, re-scored with the pilot's single fixed policy. Its original
per-outer inner-selected policy remains context only: matched `0.595542` versus
the fixed-policy control `0.594040`. This isolates representation for the primary
`enriched_bge - title_bge` comparison: identical folds, estimator, alpha/gamma,
selection fraction and ordering. The TF-IDF/Ridge challenger uses a different
model family and is reported separately; it cannot upgrade the primary decision.

All configurations select `ceil(0.70 * 298) = 209` papers and order by expected
gain, then ascending string ID. No inner-only policy adjustment or
hyperparameter search was performed; the fixed policy and estimator settings
were declared before outer evaluation. Learned TF-IDF vocabularies, Ridge heads
and KRR heads are fit only on each outer training complement. Abstract text is
frozen before fitting.

## Population and missingness

| Population | Papers | Usable abstracts | Title fallback | Coverage |
|---|---:|---:|---:|---:|
| Development | 2,196 | 1,028 | 1,168 | 46.81% |
| Test (label-free, not modeled) | 596 | 284 | 312 | 47.65% |

Development venue availability:

| Venue | Usable / total | Coverage |
|---|---:|---:|
| `lics` | 373 / 510 | 73.14% |
| `kr` | 331 / 585 | 56.58% |
| `cav` | 206 / 548 | 37.59% |
| `iclp` (train-only) | 118 / 456 | 25.88% |
| `lpnmr` | 0 / 97 | 0.00% |

LPNMR is fallback-only because the confirmed works returned no abstract; this is
not a matching failure. ICLP is retained in training but absent from test.

## Whole-split results

Ten accepted development outer partitions; mean is across five matched or five
general partitions, or all ten. Q/R/Score are the canonical evaluator outputs.

| Geometry | Configuration | Q | R | Score mean ± sample SD | Selected |
|---|---|---:|---:|---:|---:|
| matched | `title_bge` | 0.4622 | 0.8313 | 0.5940 ± 0.0187 | 70.13% |
| matched | `enriched_bge` | 0.4558 | 0.8206 | 0.5859 ± 0.0201 | 70.13% |
| matched | `enriched_tfidf_ridge` | 0.4311 | 0.7942 | 0.5586 ± 0.0218 | 70.13% |
| general | `title_bge` | 0.5340 | 0.8458 | 0.6541 ± 0.0257 | 70.13% |
| general | `enriched_bge` | 0.5229 | 0.8263 | 0.6399 ± 0.0212 | 70.13% |
| general | `enriched_tfidf_ridge` | 0.5125 | 0.8236 | 0.6313 ± 0.0179 | 70.13% |

Paired differences:

| Comparison | Geometry | Score delta | SD | Q delta | R delta | Positive / negative |
|---|---|---:|---:|---:|---:|---:|
| `enriched_bge - title_bge` | matched | -0.0081 | 0.0043 | -0.0064 | -0.0108 | 0 / 5 |
| `enriched_bge - title_bge` | general | -0.0142 | 0.0077 | -0.0111 | -0.0195 | 0 / 5 |
| `enriched_bge - title_bge` | all | -0.0112 | 0.0067 | -0.0088 | -0.0152 | 0 / 10 |
| `enriched_tfidf_ridge - title_bge` | matched | -0.0354 | 0.0123 | -0.0311 | -0.0371 | 0 / 5 |
| `enriched_tfidf_ridge - title_bge` | general | -0.0228 | 0.0196 | -0.0216 | -0.0222 | 0 / 5 |

The primary representation-only effect is negative in every matched and general
fold. The TF-IDF/Ridge challenger is also negative in every fold.

## Missingness and venue diagnostics

These are conditional strata within each global 298-paper decision; they are not
independent competition scores. Counts are appearances over ten overlapping
folds.

| Stratum | Configuration | Selected | Worthwhile recall | Rating-1 included | Rating-2/3 excluded | Rating-4/5 recovered |
|---|---|---:|---:|---:|---:|---:|
| usable abstract | `title_bge` | 1001/1445 | 0.8053 | 298/572 | 156/575 | 284/298 |
| usable abstract | `enriched_bge` | 977/1445 | 0.7652 | 309/572 | 179/575 | 272/298 |
| fallback title | `title_bge` | 1089/1535 | 0.8683 | 219/533 | 118/602 | 386/400 |
| fallback title | `enriched_bge` | 1113/1535 | 0.8743 | 237/533 | 110/602 | 384/400 |
| `cav` | `title_bge` | 554/909 | 0.7767 | 154/394 | 108/365 | 143/150 |
| `cav` | `enriched_bge` | 544/909 | 0.7476 | 159/394 | 117/365 | 137/150 |
| `lics` | `title_bge` | 440/824 | 0.6675 | 159/403 | 123/322 | 82/99 |
| `lics` | `enriched_bge` | 435/824 | 0.6295 | 170/403 | 134/322 | 77/99 |
| `kr` | `title_bge` | 687/792 | 0.9441 | 130/202 | 30/339 | 248/251 |
| `kr` | `enriched_bge` | 700/792 | 0.9525 | 138/202 | 24/339 | 247/251 |
| `lpnmr` | `title_bge` | 141/155 | 0.9593 | 23/32 | 4/59 | 63/64 |
| `lpnmr` | `enriched_bge` | 144/155 | 0.9675 | 25/32 | 4/59 | 64/64 |

The enriched representation reduced usable-abstract Q contribution by `0.0172`
but increased the fallback-title contribution by `0.0084`; the net effect was
negative. It did not improve LICS: LICS Q contribution fell by `0.0058`, recovered
worthwhile papers fell by 16, and rating-1 inclusions rose by 11. CAV also lost
15 recovered worthwhile papers. KR and LPNMR had small positive changes, but
these did not offset the usable-abstract, LICS and CAV losses. There was no LICS
improvement to concentrate: LICS was the largest negative Q-contribution venue.

## Decision analysis

1. Overall paired matched score difference versus title-only BGE: **-0.008142**.
2. Matched Q/R differences: **-0.006438 / -0.010773**.
3. Variability and direction: matched SD 0.004348, 0/5 positive; general SD
   0.007709, 0/5 positive. The direction is consistently negative.
4. Abstract availability: usable Q contribution **-0.017184**; fallback Q
   contribution **+0.008416**. The loss is concentrated where abstracts exist.
5. Venue failure modes: LICS **-0.005807** Q contribution, **-16** recovered
   worthwhile; CAV **-15** recovered; KR **+5**; LPNMR **+1**. The result is not a
   LICS-specific gain and is not merely fallback noise.
6. Cost: enriched encoding **563.1 s wall / 563.0 s CPU**, peak RSS 2,082,992 KiB,
   2,196 records, 9 shards, 6,371,743 shard bytes + 1,301,020 index bytes. Outer
   fits: **3.33 s wall / 3.33 s CPU**, 20 fits, peak RSS 509,456 KiB. References
   2,338,080 bytes; results 3,525,744 bytes; analysis about 572 KiB; report about
   12 KiB.
7. Additional abstract acquisition: **not justified by this pilot**. More
   coverage would not address the observed negative representation effect.

Predeclared classification rule: primary `enriched_bge - title_bge`; promising
requires matched mean gain `>= 0.010`, at least 4/5 matched folds positive,
general mean not below `-0.005`, at least 3/5 general folds positive, and a
positive Q or R component. Negative requires matched mean `<= -0.005` with at
least 4/5 negative folds. The observed matched mean is `-0.008142` with 5/5
negative, so the outcome is **negative**. The secondary TF-IDF/Ridge comparison
is also negative and cannot upgrade the primary decision.

## Reproduction

Commands executed from the repository root:

```bash
uv sync --frozen
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/enriched_pilot.py prepare \
  --config experiments/enriched_pilot.json \
  --out artifacts/change06/pilot/references.json
uv run --frozen python scripts/enriched_pilot.py encode \
  --config experiments/enriched_pilot.json \
  --references artifacts/change06/pilot/references.json \
  --out artifacts/change06/pilot/enriched/embeddings/index.json --fresh
uv run --frozen python scripts/enriched_pilot.py run \
  --config experiments/enriched_pilot.json \
  --references artifacts/change06/pilot/references.json \
  --embeddings artifacts/change06/pilot/enriched/embeddings/index.json \
  --out artifacts/change06/pilot/results.json
uv run --frozen python scripts/enriched_pilot.py report \
  --config experiments/enriched_pilot.json \
  --results artifacts/change06/pilot/results.json \
  --embeddings artifacts/change06/pilot/enriched/embeddings/index.json \
  --out artifacts/change06/pilot/report.md \
  --json-out artifacts/change06/pilot/analysis.json
uv run --frozen python scripts/enriched_pilot.py verify \
  --config experiments/enriched_pilot.json \
  --references artifacts/change06/pilot/references.json \
  --results artifacts/change06/pilot/results.json \
  --embeddings artifacts/change06/pilot/enriched/embeddings/index.json \
  --report artifacts/change06/pilot/report.md \
  --json-out artifacts/change06/pilot/analysis.json \
  --out artifacts/change06/pilot/acceptance.json
```

`encode` is the only model-loading stage and forces local-only Hugging Face
loading. `run`, `report` and `verify` are cache-only with respect to vectors.
`verify` performs a fresh fit replay of both enriched configurations, recomputes
the analysis and the Markdown report, and checks all identity/dependency links.
Current acceptance is `complete: true`; the full suite has **337 passing tests**.

A second fresh-process extraction and fit used the new `artifacts/change06/replay/`
namespace. The BGE content identity, vector payload checksum, IDs, text
fingerprints, token statistics, encoder verification and all nine shard bytes
matched. The index bytes differ only in volatile runtime counters. Stable outer
results, paired comparisons and scientific analysis fields match exactly; the
runtime and absolute paths are excluded. Evidence is
`artifacts/change06/replay/proof.json`. This is a same-host, same-locked-environment
replay with pinned local assets, not a cold-network or cross-hardware claim.

## Decision and review request

- **Negative.** Current abstracts do not improve the accepted title-only BGE
  representation under the fixed estimator, selection and ordering policy.
- **Stop.** Do not acquire more abstracts for this model family, do not start a
  broad Phase 4 search, and do not create an automatic follow-up change.
- The immutable `main-v5` snapshot and all accepted Change 01–05 evidence remain
  unchanged. No test/final predictions, submission, Kaggle action or external
  model were produced.
- Final performance is unmeasured and Private performance is unknown. This is a
  reused-development exploratory comparison, not an independent leaderboard
  estimate.

Please review this negative result and the fixed-policy protocol before deciding
whether any different, separately authorized question is worth pursuing.
