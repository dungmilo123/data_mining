# Change 09 challenger versus incumbent CSV comparison

Compared files:

- Incumbent (`semantic-krr-bge`, Change 07):
  `artifacts/change07/main-v3/submission/submission.csv`
  SHA-256 `85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec`
- Challenger (`D:C0.1:g2`, authorized Change 09 deployment):
  `artifacts/change09/authorized-v1/submissions/d-0f1d6750ee9b-v1/submission.csv`
  SHA-256 `ac0de402ae370efbf4a68faf97eb278d01cc1c37c4155ea30535683d82c0ba1d`

Both files contain exactly 596 test IDs and select 418 papers. The challenger
changes only which papers enter the fixed-size mask; the raw-gain reading order is
shared.

## Structural comparison

| Metric | Incumbent | Challenger |
|---|---:|---:|
| Selected papers | 418 | 418 |
| Intersection | — | 411 |
| Union | — | 425 |
| Selected-set Jaccard | 1.0000 | 0.9671 |
| Additions (challenger only) | — | 7 |
| Removals (incumbent only) | — | 7 |
| Common selected order | — | identical (Spearman 1.0) |
| Exact priorities among common papers | — | 326 / 411 |

The common 411 papers keep exactly the same relative reading order. Their absolute
integer priorities shift only when an addition or removal changes the rank; 85 of
the 411 common papers have a different absolute priority for that reason.

## Selected-set venue composition

| Venue | Incumbent | Challenger |
|---|---:|---:|
| CAV | 145 | 145 |
| KR | 123 | 122 |
| LICS | 113 | 114 |
| LPNMR | 37 | 37 |

The net venue mix is nearly unchanged: the challenger adds one LICS paper and
removes one KR paper. Additions are 3 CAV + 4 LICS; removals are 3 CAV + 1 KR +
3 LICS.

## Seven additions (challenger only)

| ID | Venue | Challenger priority | Title |
|---|---|---:|---|
| 1562 | CAV | 3 | Lexicographic Ranking Supermartingales with Lazy Lower Bounds. |
| 1785 | CAV | 34 | Formally Documenting Tenderbake (Short Paper). |
| 2262 | CAV | 9 | Falsification of Dynamical Systems - An Industrial Perspective. |
| 2381 | LICS | 8 | On the Decidability of Monadic Second-Order Logic with Arithmetic Predicates. |
| 2475 | LICS | 1 | Fixpoint operators for 2-categorical structures. |
| 2819 | LICS | 21 | Impredicative Encodings of (Higher) Inductive Types. |
| 2920 | LICS | 39 | Equivalence of inductive definitions and cyclic proofs under arithmetic. |

## Seven removals (incumbent only)

| ID | Venue | Incumbent priority | Title |
|---|---|---:|---|
| 1032 | KR | 72 | Introduction. |
| 1581 | CAV | 46 | Deductive Verification of Smart Contracts (Invited Talk). |
| 1698 | CAV | 50 | Proofgold: Blockchain for Formal Methods. |
| 2007 | CAV | 37 | Automated Synthesis of Secure Platform Mappings. |
| 2676 | LICS | 54 | A Higher Structure Identity Principle. |
| 2900 | LICS | 79 | Logical paradoxes in quantum computation. |
| 3063 | LICS | 92 | How unprovable is Rabin&apos;s decidability theorem? |

The additions enter at high raw-gain positions (priorities 1–39), while the removed
papers were lower in the incumbent's raw-gain order (priorities 37–92). This is the
intended selection effect: the RBF SVM inclusion probability admits high-gain papers
that the incumbent logistic excluded, and excludes lower-gain papers.

## Development evidence behind the challenger

| Evidence | Candidate D vs A |
|---|---:|
| Nested matched mean score delta | +0.003243 |
| Fixed-deployment matched mean score delta | +0.003364 |
| Nested matched median delta | +0.003512 |
| Positive matched folds | 4/5 |
| Worst matched fold | -0.000746 |
| Nested general mean delta | -0.001285 |
| Matched selected-set Jaccard | 0.9318 nested / 0.9336 deployment |

Candidate D's ROC-AUC/F1 are not uniformly better than A's; the development gain is
a selection effect under the fixed policy, not evidence of a better global
classifier. The test CSV is unlabeled, so its Q/R/score cannot be computed locally.
The incumbent's historical Public score is `0.66303`; the challenger's user-reported
Public score is `0.66083`, below the incumbent. The workflow performed no upload; the
Public score is external feedback.

## Reading

The challenger is a small, controlled structural change: 7 of 418 selected papers
change, the reading order of common papers is unchanged, and the venue mix is almost
identical. Development evidence is slightly positive on the matched sets but mixed
on the general set and small relative to fold variability. The challenger's
user-reported Public score (`0.66083`) is below the incumbent's (`0.66303`), so the
human decision is to retain `semantic-krr-bge` as the incumbent. The RBF SVM CSV
remains a local candidate only; Private performance is unknown.
