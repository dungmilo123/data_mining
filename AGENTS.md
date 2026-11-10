# AGENTS.md — Reading-Priority Ranking

Read `README.md` before implementing. Preserve unrelated work. Previous scores
and negative results are historical evidence until reproduced on the stated
protocol; this project is not a continuation of another repository.

## Mission and authority

Improve personalized reading preference, **not scientific quality**, with a
reproducible report and defensible local evaluation. Private performance is
unknown; the current user-defined offline goal is stated below.

Separate these authorities in code comments, decisions and reports:

1. **Competition provisions as recorded in this repo.** `README.md` contains the
   saved Rules/Evaluation summary; this file retains its metric transcription.
   The recorded course requirement is at least one substantive classification,
   regression, clustering or itemset-recommendation technique. Public external
   data, pretrained models and third-party code are recorded as permitted with
   clear sourcing. These summaries are not independently verified live official
   pages (`experiments/change01.md`, opening provenance note). Mark unclear or
   missing official clauses **unverified**; do not invent permission or a ban.
2. **Current user requirements.** The integrity, evaluation, resource and
   external-LLM boundaries below are mandatory even if stricter than the saved
   competition summary. Only explicit user direction changes them.
3. **Historical experiment choices.** Old attempt caps, candidate registries,
   architectures, approval scopes, fixed fractions and stopping decisions apply
   to those recorded runs, not to the current search. They are not competition
   rules. Preserve historical evidence without treating it as a search veto.

## Mandatory integrity and execution boundaries

- Never seek hidden ratings, reconstruct Public/Private membership, infer labels
  from leaderboard feedback, build a manual test answer key or exchange another
  team's solution/submission.
- For each outer fold, its held-out labels are scoring-only: never fit a model,
  construct a feature, select an epoch, threshold or ordering policy using them.
  Inner validation within `outer.fit` may choose those settings; fit its models
  and supervised transformations on the corresponding inner training labels.
  A fresh full-outer-fit refit after inner selection is allowed.
- Keep repeated normalized titles together across training/validation. Compare
  candidates on identical partitions and disclose any training-data ablation.
- Do not alter original datasets. `datasets/Test.csv` is RTF disguised as CSV;
  use `datasets/test_formatted.csv` from the preparation script.
- Submissions contain exactly `id,priority`, all **596 unique test IDs**, finite
  nonnegative numbers and unique positive values. Zero excludes a paper; ties
  otherwise resolve by ascending lexicographic **string** ID.
- Record external data/model provenance, licensing, revision/checksum,
  source/title fingerprints, dependencies, seed, configuration, outputs and exact
  commands. Preserve the selected CSV hash and source commit for reproduction.
- External LLM/API rating inference, externally generated pseudo-labels and
  remote prediction-service outputs remain forbidden as pipeline inputs or
  model-selection evidence. **User-approved update: locally generated
  pseudo-labels are permitted, with teacher inference entirely local.**
  For every inner/outer stage, supervised teachers and transformations may fit
  only that stage's fitting labels; choose confidence filters, pseudo-label
  weights, epochs and policies within inner validation, never its outer truths.
  Declare the unlabeled population, record teacher/data provenance and keep
  pseudo-labels distinct from researcher ratings without changing original data.
  Use of visible query/test pools still follows the conditional transductive
  rules below; this permission does not waive those conditions or grouping.
  **Published OpenAlex Topics/Keywords** remain an approved metadata source.
  Coding-assistant outputs are not a source of experiment ratings.
- Never upload to Kaggle automatically. Present candidate, offline evidence and
  risks for human review; an upload requires explicit direction.
- Prevent another terminal/host OOM: **one heavyweight job at a time**, isolated
  in a named `systemd-run --user` service with `MemoryMax=6G`,
  `MemorySwapMax=0`, `CPUQuota=200%`, `TasksMax=32`, a finite `RuntimeMaxSec`,
  `TimeoutStopSec=5`, and GPU memory fraction at most **0.6** on this workstation.
  A client timeout alone does not stop a service. Keep resumable fold caches,
  bounded logs and no unbounded agent-side training.

## Exact metric — preserve the saved Evaluation transcription

The saved Overview/Rules wording conflicts with the detailed Evaluation
transcription about 60/40 and title-similarity coverage. Keep the canonical
implemented metric below; disclose the source conflict rather than silently
changing the validator or claiming an independently verified clarification.

1. In each 298-paper split, remove papers with `priority == 0`.
2. Sort positive priorities descending, ties by textual `id` ascending;
   recommended positions restart at 1.
3. With `g_r=(Label_r-1)/4` and `w_r=1/log2(r+1)`, compute
   `Q=sum(w_r*g_r)/sum(w_r)` over **recommended papers only**; empty means `Q=0`.
4. `R=(recommended papers with Label>1)/(all papers with Label>1 in the split)`.
   Compute the denominator before exclusion; no positives means `R=0`.
5. `Score=2*Q*R/(Q+R)`, or zero if either component is zero.

Coverage is recall, not topic diversity. Selection and ordering both matter.
Keep one canonical implementation and independent reference tests for zeros,
all-selected, no positives, ordering, ties and the coverage denominator.

## Open model and policy search

- Architecture, encoder, representation, loss, head, ensemble and selection
  policy are open. Existing CLI candidate names are extensible reproduction
  presets, not a closed allowed-model list. There is **no current attempt cap**.
- Current search priority is **architecture-level exploration**, not an endless
  chain of encoder/head/kernel substitutions. Finish and record an active run
  before pivoting; further small ablations need a strong new hypothesis.
  Retrieval-augmented rated-reference cross-attention is the chosen next pilot,
  not a mandatory architecture for every future candidate.
- Retry abstracts, authors, earlier model families or policies with a new stated
  hypothesis and controlled ablation. A prior failure, local optimum or plateau
  is not a ban or evidence of an irreducible label-noise ceiling.
- Low abstract/metadata coverage limits the conclusion of a negative pilot.
  Audit missingness and seek identity-checked public enrichment; report
  covered/missing and venue/year effects and matched-paper comparisons. Do not
  infer that a whole information source is useless from a coverage-limited run.
- Learn thresholds, selected fractions and ordering policies using inner
  validation. Top-66%/70% and the old blend weights are controls, not requirements.
- Use a few fixed splits for screening when useful; not every pilot needs full
  nested CV. Log pilot limitations. A pilot never proves the 20-split goal.
- Keep a scored-attempt/configuration log, including unsuccessful pilots and
  policy searches. The 20 selection splits may support development; repeated
  adaptation increases overfitting risk and must be disclosed.
- Document the observable venue shift, including absent test `iclp`; retaining
  or dropping such training examples is an ablation, not a prescribed outcome.

## Conditional transductive/unsupervised use

The saved README asks to disclose unsupervised use of visible test metadata;
it does not establish a competition-wide ban. Complete/live official wording
has not been independently verified, so silence is not explicit official
approval. Record that uncertainty instead of declaring the approach allowed or
forbidden by the competition.

The user permits unlabeled test/query metadata for transductive or unsupervised
steps **if official rules do not prohibit it**. For such an experiment, document
the rules-compliance basis and exact query pool, and simulate the same pool
construction and processing locally without any pool labels. Supervised
transformations remain training-label-only. Preserve the fixed outer evaluation
IDs/metric and disclose any fitting-population change. Train-only vocabulary and
scaling remain the current inductive default, **not a universal search rule**.

## Evaluation and success

- Keep the exact **20 fixed 298-paper selection splits**, seeds **42–61**, venue
  quotas `cav=109, lics=94, kr=76, lpnmr=19, iclp=0`, and manifest digest
  `b72343caae17201b465c01c23cb08d40080a8dc7d364526ca533fc12a02b281a`.
- The goal remains mean canonical score **>=0.66 on all 20 splits**. Do not
  change split, metric or gate to manufacture success. Public scores must not
  calibrate that gate.
- Freeze the final model, data recipe and inner-selection procedure before
  confirmation; add broader venue/generalization evaluation. Previously viewed
  confirmation partitions are not pristine holdouts. New seeds do not create
  disjoint paper populations or erase prior adaptation.
- Overlapping resamples are not independent observations; do not interpret naive
  t/bootstrap intervals as independent significance. Report paired differences,
  variability, Q, R, score, percent selected and representative errors. AUC,
  MAE and F1 are diagnostics, not replacements for the exact score.
- Completion requires the gate evidence, metric/split/leakage checks, a real
  smoke of the changed training-to-submission path, schema-valid 596-ID CSV and
  documented clean reproduction. Keep observations, hypotheses, local results,
  Public feedback and unknown Private performance distinct. README must describe
  implemented commands accurately; label proposals as planned.
