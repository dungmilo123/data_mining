# Change 05 — External abstract enrichment feasibility

> Historical run record: approvals, acquisition limits and Phase 4 decisions
> below apply to Change 05 only. They are not current search bans. New
> hypothesis-driven ablations follow `AGENTS.md` and `experiments/goal.md`;
> preserve this run's frozen evidence and integrity boundaries.

**Status: Phase 1–3 feasibility delivery complete and engineering-accepted.**
Bounded anonymous OpenAlex acquisition, freezing, protected quality analysis,
the bibliographic audit, the feasibility report and offline reproduction are
complete. The measured recommendation is **collect-more-data**; further
acquisition is conditionally worthwhile, but a bounded modeling pilot is **not
justified** yet. Phase 4 is **not approved**. Final performance is unmeasured and
Private performance is unknown. Accepted evidence:
`artifacts/change05/main-v5/`.

## Frozen scientific question

Can a trustworthy, license-aware public abstract sidecar add useful input
information to the accepted title-only reading-priority system? This change only
decides whether such a sidecar is complete, representative, reproducible and
worth a separately approved modeling experiment. It does **not** measure any
preference-score gain. Final-holdout performance is unmeasured and Private
performance is unknown.

## Accepted benchmark identities (historical context, not reproduced here)

| Identity | Score | Role |
|---|---:|---|
| Change 02 `multiclass-logistic/char` matched development | 0.586131 | immutable classical reference |
| Change 03 KRR/BGE matched development | 0.595542 | immutable title-only semantic reference |
| Change 04 historical BGE-only / full ensemble | 0.599813 / 0.600569 | development context only |
| Historical Kaggle Public | 0.65882 | external context only; never a target |

All accepted ten outer and thirty inner development memberships are replayed
read-only by `prepare`. ICLP training records are retained even though ICLP is
absent from the test set.

## Population boundaries

- All train: 2,494 label-free metadata records.
- Development: 2,196 non-reserved train papers; the only population joined to
  labels for coverage/bias diagnostics.
- Test: 596 label-free formatted-test records.
- Reserved final: 298 papers whose labels are never looked up, aggregated or
  used as examples. No final-specific coverage slice is produced.

Supply-chain constraints: original datasets and accepted Change 01–04 artifacts,
configurations, reports and source files are registered by checksum before
acquisition and rechecked by acceptance. Output protection rejects symlinks,
hardlinks and protected ancestor aliases.

## Planned and implemented command sequence

```bash
uv sync --frozen
uv run --frozen python scripts/prepare_data.py --check
uv run --frozen python scripts/abstracts.py prepare \
  --config experiments/abstracts.json \
  --out artifacts/change05/<run>/references.json
uv run --frozen python scripts/abstracts.py acquire \
  --config experiments/abstracts.json \
  --references artifacts/change05/<run>/references.json \
  --cache artifacts/change05/<run>/acquisition --resume
uv run --frozen python scripts/abstracts.py freeze \
  --config experiments/abstracts.json \
  --references artifacts/change05/<run>/references.json \
  --cache artifacts/change05/<run>/acquisition \
  --out artifacts/change05/<run>/snapshot/index.json
uv run --frozen python scripts/abstracts.py analyze \
  --config experiments/abstracts.json \
  --snapshot artifacts/change05/<run>/snapshot/index.json \
  --out artifacts/change05/<run>/quality.json \
  --audit-out artifacts/change05/<run>/audit.json \
  --audit-markdown-out artifacts/change05/<run>/audit.md
uv run --frozen python scripts/abstracts.py report \
  --config experiments/abstracts.json \
  --snapshot artifacts/change05/<run>/snapshot/index.json \
  --quality artifacts/change05/<run>/quality.json \
  --out artifacts/change05/<run>/feasibility.md \
  --json-out artifacts/change05/<run>/feasibility.json
uv run --frozen python scripts/abstracts.py replay \
  --config experiments/abstracts.json \
  --snapshot artifacts/change05/<run>/snapshot/index.json \
  --out artifacts/change05/<replay>/snapshot/index.json
uv run --frozen python scripts/abstracts_acceptance.py certify \
  --run artifacts/change05/<run> \
  --snapshot artifacts/change05/<run>/snapshot/index.json \
  --report artifacts/change05/<run>/feasibility.json \
  --out artifacts/change05/<run>/acceptance.json
```

Only `acquire` may reach the scholarly API. `freeze`, `analyze`, `report`,
`replay` and `verify` are offline and fit/encode-free. A failed bounded
acquisition can still be frozen with explicit deferred/failed statuses; the
snapshot inventory is complete even when coverage is not.

## OpenAlex access and credentials

The only initial source is OpenAlex through documented public endpoints. The
frozen documentation identities are in `experiments/abstracts.json`; retrieval
date is 2026-10-24. Access settings:

- `OPENALEX_API_KEY`, when present in the environment, is sent as a bearer token.
  It is never written to a URL, query, response envelope, exception message or
  frozen package. The key is optional.
- With no key, anonymous mode is used. The documented anonymous allowance is
  shared by the network IP, so the configured daily ceiling may pause collection
  for a later explicit `--resume`. No account or paid balance is created or
  consumed automatically.
- Documented cost classes are treated as estimates. Response-reported
  `cost_usd` and `x-ratelimit-*` headers are recorded when available. A
  singleton DOI lookup is free; list/filter and title-search classes are
  estimated conservatively before the request and reconciled with the response.
- Limits: one worker, 1 request/second, 30-second timeout, at most four attempts
  per logical query, exponential backoff without jitter, and a mandatory pause
  when a `Retry-After` value exceeds the ordinary delay bound. Daily cost,
  attempt-count and active-invocation budgets persist across resumes.
- `--fresh` requires a new cache destination. There is no in-place refresh:
  changed settings or a new live collection use a new namespace and preserve the
  earlier complete snapshot.

## Acquisition ordering and DOI policy

Each paper has a deterministic three-route plan: validated DOI singleton,
title search constrained to the observed year, then unconstrained title search.
Execution goes route-depth by route-depth so free DOI lookups complete before
paid title searches. A paper is skipped once uniqueness is established. DOI is
only a candidate-discovery hint: a wrong-title DOI response cannot win, and two
papers sharing a DOI remain independent records with independent decisions.
Non-DOI URLs (for example Semantic Scholar links) are recorded as invalid for DOI
lookup and are never fetched.

## Matching and content rules

- Matching policy: `abstract-match-v1`, NFKC/casefold/word-space title equality
  with one versioned HTML-entity decode for matching only.
- Confirmed classes: `confirmed-doi-title-year` (exact DOI/title/year),
  `confirmed-title-year-context` (exact title/year plus venue or author
  corroboration), and `confirmed-title-year-offset` (exact title, one-year
  offset, both venue and author corroboration).
- Titles shorter than four normalized tokens require both venue and author
  corroboration. Missing metadata is missing evidence, never agreement. A known
  disjoint venue alias or two present disjoint author sets is a contradiction.
  Multiple eligible works are `ambiguous`. Truncated title searches cannot
  establish uniqueness. A DOI conflict is retained as evidence.
- Reconstruction is `openalex-inverted-index-v1`: bounded nonempty token strings,
  nonempty integer position lists, unique globally contiguous positions, one
  ASCII space between tokens. No text is generated, translated or borrowed.
- Quality screens (engineering heuristics, not relevance judgments) reject empty
  or too-short (<20 tokens) / too-long (>5,000 tokens) text, known placeholders,
  and title-only copies. Reused work IDs, exact/whitespace duplicates and
  near-duplicates (5-token shingles, Jaccard ≥ 0.95) are diagnosed across title
  groups; unresolved cross-title reuse is quarantined, not counted usable.
- Fallback serializer `title-or-title-abstract-v1` returns exactly the original
  title for every unusable state, otherwise `title + "\n\n" + abstract`.

## Snapshot and identity contract

Frozen snapshot layout under `artifacts/change05/<run>/snapshot/`:

```text
index.json          identities, response inventory, counts, attribution pins
manifest.json       label-free six-field paper manifest
papers.jsonl        one canonical sidecar per exact string ID, sorted
route_status.json   attempted/failed/not-attempted provenance per route
responses/          immutable raw response units, portable relative paths
inventory.json      byte inventory of payload files
attribution.json    source, documentation and rights notes
README.md           offline reconstruction instructions
```

Two identities are separate and independently verifiable:

1. `snapshot_provenance_identity` binds the config, locked references, source
   documentation, matching/content policies, every raw response hash and
   acquisition timestamp, and each sidecar's match/content/fallback state.
2. `feature_input_identity` binds exact ordered IDs, metadata fingerprints,
   accepted work IDs, match/confidence/content states, usable flags, exact
   abstract text, fallback serializer and policy digests.

A one-character accepted-abstract edit or a changed usable/confidence state
changes the feature identity. A live reacquisition with new timestamps changes
provenance even when text is unchanged; frozen replay preserves both identities
exactly. Volatile resource counters stay outside these identities.

## Report populations and thresholds

Predeclared review heuristics from design D8 are frozen in the config before
collection. They are not established statistical cutoffs:

- aggregate usable coverage ≥ 50% for development and test;
- full-train/test and development/test coverage gaps ≤ 15 percentage points;
- ≥ 30% usable coverage in both development and test for every test-supported
  venue, with LICS explicitly reported;
- label-stratum coverage range ≤ 20 points for strata with at least 20 papers;
- common decade-bin coverage gaps ≤ 20 points for bins with at least 20 papers
  per population; sparse bins remain explicit limitations;
- no unresolved cross-title reuse counted usable, and audit limitations stated;
- at most 1% transient-error/deferred/unattempted papers;
- reproduction/integrity checks pass;
- request/daily-cost/active-runtime budgets are respected and calendar-day
  implications reported.

The recommendation logic is `proceed`, `collect-more-data` or `stop`, always
ending at `state: awaiting-review`, `phase4_authorized: false`. A scientific
`stop` can coexist with complete engineering acceptance.

## Nine-part review handoff

The JSON/Markdown report carries: (1) changed files, (2) implementation and
public sources, (3) coverage, (4) matching/conflict evidence, (5)
missingness/bias including LICS and ICLP, (6) reproduction instructions, (7)
resource/API costs, (8) recommendation and failed criteria, and (9) limitations.
Final performance remains unmeasured and Private remains unknown.

## Conditional Phase 4 contract (documentation only)

No Phase 4 work is implemented, authorized or run. A future explicit approval
must name the reviewed snapshot and freeze a bounded protocol using the existing
ten outer/thirty inner partitions. The documented matrix is: accepted classical
reference; accepted title-only KRR/BGE reference; title+abstract TF-IDF + Ridge;
title+abstract BGE + Kernel Ridge; title-only BGE plus abstract-derived features;
and a missing-abstract fallback control using the same-fold frozen title-only
utility. Learned TF-IDF, scaling and selection remain fold-local; only
development papers may be fitted/encoded/scored; no new encoder, fine-tuning or
broad model search is permitted. The existing pinned BGE revision remains
`BAAI/bge-base-en-v1.5@a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`.

## Measured result (accepted run `main-v5`)

The bounded anonymous acquisition ran on 2026-10-24 in three invocations. The
first (`main`) made 1,915 attempts and 1,894 successful units, spent the USD
0.10 anonymous allowance and paused. The second (`main-v4`) adopted all 1,894
units without network, fixed comma-title encoding, retried 8 priority queries
successfully (all returned zero candidate works), and paused with USD 0.008
recorded usage. The third (`main-v5`) adopted all 1,902 units, re-checked the
observed allowance and paused before any paid request. Cumulative recorded
usage is USD 0.108; source remaining is USD 0.0009; observable payment is USD
0.0. No account or paid balance was created.

The raw caches, receipts, states and time logs are under
`artifacts/change05/main/acquisition/`, `main-v4/acquisition/` and
`main-v5/acquisition/`; the accepted offline snapshot, quality, missingness,
audit, report, review and acceptance are under `artifacts/change05/main-v5/`.
`main` through `main-v4` are retained historical evidence; `main-v5` is the
accepted namespace. `main-v3` remains unchanged as the prior accepted snapshot.

Coverage (complete denominators, not attempted-only):

| Population | Papers | Attempted | Confirmed work | Usable abstract | Usable coverage |
|---|---:|---:|---:|---:|---:|
| All train (label-free) | 2,494 | 1,531 | 1,304 | 1,167 | 46.79% |
| Development (labels only) | 2,196 | 1,347 | 1,146 | 1,028 | 46.81% |
| Test (label-free) | 596 | 375 | 325 | 284 | 47.65% |

Venue coverage (usable / total):

| Venue | Development | Test | Note |
|---|---:|---:|---|
| `kr` | 56.58% (331/585) | 38.41% (58/151) | below aggregate target |
| `cav` | 37.59% (206/548) | 39.37% (87/221) | below the 50% aggregate target |
| `lics` | 73.14% (373/510) | 74.33% (139/187) | strongest visible test venue |
| `iclp` | 25.88% (118/456) | absent from test | retained in training |
| `lpnmr` | 0.00% (0/97) | 0.00% (0/37) | confirmed works but no usable abstracts |

Development-label usable coverage was 49.15%, 52.51%, 44.22%, 41.27% and 40.71%
for ratings 1–5; the maximum-minus-minimum gap is 11.79 percentage points, within
the predeclared 20-point review limit. Common decade bins (2010–2019 and
2020–2029) had development/test gaps of 0.34 and 3.87 points.

Matching/content evidence: 1,591 `confirmed-doi-title-year`, 38
`confirmed-title-year-context`, 1,461 deferred papers, 1,273 input values that
were non-DOI URLs (recorded, never fetched), 5 DOI-conflict papers, 93 candidate
year offsets, 49 author-contradiction papers and 1 venue-contradiction paper.
There were no ambiguous claims, no cross-title quarantine and no near-duplicate
cross-title group. Two reused-work/duplicate-text groups (`253`/`304` and
`275`/`293`) are same-normalized-title duplicate submissions and remain
diagnostics only. Reconstructed usable lengths: count 1,451, min 21, median 137,
p90 216, max 381 whitespace tokens. The deterministic audit contains 100
non-reserved development/test examples (69 DOI and 31 context confirmations,
including 3 DOI-conflict and 1 invalid-index example) and records full conflict
counts; no relevance judgment or test label is present.

Missingness by cause (unique train+test, `missingness.json`): 1,196 papers not
yet queried; 265 queried but unmatched/unresolved; 176 matched works without an
abstract; 2 matched works with rejected/invalid content (`invalid_abstract` 1,
`too_short` 1); 1,451 usable abstracts. Development breakdown: 858 not queried,
192 queried unmatched, 116 matched without abstract, 2 rejected, 1,028 usable.
Test breakdown: 222 not queried, 49 queried unmatched, 41 matched without
abstract, 0 rejected, 284 usable.

Encoding-fix evidence: the first 21 comma-title HTTP 400s were retried after a
compatibility encoding change. Eight returned HTTP 200 with zero candidate
works, so none was promoted to a confirmed match and coverage did not change.
Two retried titles also contained question marks and still returned 400 under
the comma-only fix; the encoder now double-encodes question marks as well, but
the remaining allowance was below the next paid request, so those two and 11
other priority queries remain unverified/deferred. Old 400 receipts and audit
evidence remain in the historical caches and adoption provenance.

Failed review criteria: aggregate usable coverage (46.81% development / 47.65%
test, below 50%), venue availability (LPNMR 0%), and acquisition completeness
(1,461/3,090 = 47.28% deferred, far above 1%). The report therefore recommends
**collect-more-data**, with the budget pause and the remaining encoding edge
cases recorded as measured limitations rather than silently retried. The
recommendation is advisory and remains at `state: awaiting-review` with
`phase4_authorized: false`. Engineering acceptance is complete (324 tests).

### Updated two-part recommendation (`feasibility-review.md`)

1. **Further acquisition: conditional-proceed.** About 1,461 papers remain
   deferred; roughly 1,461 paid searches cost about USD 1.46, i.e. about 15
   anonymous days at USD 0.10/day or 2 days with a free USD 1/day key. Proceed
   only with an explicit free-key or multi-day allowance and the existing
   resumable cache/budget guards; otherwise stop at `main-v5`. Do not use paid
   balance. Coverage gain is unverified.
2. **Bounded modeling pilot: stop.** The exact `title-or-title-abstract-v1`
   fallback makes partial enrichment engineering-viable (1,451 title+abstract,
   1,639 exact-title fallbacks), but coverage is venue/content-biased (LICS 73%,
   LPNMR 0%, KR/CAV about 38–57%). A pilot cannot support a general
   ranking-improvement claim. Phase 4 remains unapproved; a later approved pilot
   must be descriptive, fallback-preserving and report covered/missing subgroups.
   Improved coverage is not assumed to improve ranking performance.

## Current implementation status

Implemented: closed configuration and dispatcher; label-free manifest and
read-only protocol replay; preservation inventories and alias-aware atomic
output protection; development-only raising label guard; DOI/title planning and
conservative matching; bounded reconstruction/screens/reuse quarantine; exact
fallback; allowlisted OpenAlex adapter with credential redaction; persistent
budgets, rate limiter and retry handling; immutable response units and resume;
offline freeze/replay; separate provenance/feature identities; protected
coverage/bias/audit/report generation; acceptance receipts and proofs.

Measured and accepted: real abstract coverage, match/conflict rates,
development-label bias, API cost and calendar runtime, frozen replay, clean
offline reproduction and full test-suite evidence. Not measured or claimed:
enriched model gains, final performance and Private performance. No enriched
model was fitted or encoded, no Kaggle action occurred and no Change 06 was
created automatically.

## Existing dirty work

At implementation start the repository was clean (`git status --porcelain` was
empty) and the accepted Change 01–04 evidence was preserved. No prior
uncommitted bytes were altered. Acceptance records a fresh preservation
inventory rather than assuming the earlier state.
