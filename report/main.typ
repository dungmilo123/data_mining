#import "lib/hcmut-report.typ": report

#show: report.with(
  lang: "en",
  subject: "CO3029 - Data Mining",
  project: "Assignment Data Mining — 261",
  author: "RTX5090",
  faculty: "FACULTY OF COMPUTER SCIENCE AND ENGINEERING",
  instructors: ("[TO FILL: Instructor name]",),
  implementers: (
    ("Đặng Thành Phú", "2452967"),
    ("Dương Công Chí Dũng", "2352204"),
    ("Phan Phước Thiện Quang", "2412843"),
  ),
  // The template resolves this path relative to lib/titlepage.typ, which points
  // to report/lib/template/logo.png in the self-contained report directory.
  logo-path: "../lib/template/logo.png",
)

= Abstract

This report documents the reading-priority submission stored on branch `main` (submission tree sourced from commit `0472800`) for the CO3029 Data Mining Kaggle assignment. The task assigns each of 596 test papers a reading priority from metadata and a 2,494-paper training set rated by one reader, with a competition score that combines position-weighted relevance and coverage of papers rated above 1. Data analysis shows that title topics carry strong signal, venue and year compositions shift between training and test, and labels contain duplicate-title contradictions and unusual non-paper records. The selected container `khoalemodel_pair_l2` combines term frequency-inverse document frequency (TF-IDF) Ridge regression, support vector regression (SVR) scorers on MPNet and SPECTER2 embeddings, and two fine-tuned pairwise neural rankers (MiniLM-L6 and BAAI General Embedding small, BGE-small). It selects 381 of 596 test papers (63.9%) using distinct positive priorities. Recorded validation scores are 0.66062 development cross-fit, 0.65789 grouped-title nested, and 0.62214 venue-matched nested. The report discusses fairness, error sources, reproducibility limits, and the selected submission identifiers.

= Submission details

The metadata table identifies the repository, submission commit, container, and CSV digests. The ten unit tests in `_submited_container/khoalemodel_pair_l2/tests/` and the committed MD5 digest identify the selected CSV; the table also reports the SHA-256 (Secure Hash Algorithm 256-bit) digest. The CSV contains 596 test rows and two columns (`id,priority`).

#[
  #set par(justify: false)
  #set text(size: 9pt)
  #table(
    columns: (30%, 1fr),
    align: (left, left),
    table.header([*Item*], [*Value*]),
    [GitHub repository], [https://github.com/dungmilo123/data_mining],
    [Documented branch and source commit], [Branch `main`, submission tree sourced from commit `04728000ed66ed014cb3628dd1a5f2243854dbba` (short `0472800`)],
    [Submission container], [`_submited_container/khoalemodel_pair_l2`],
    [Submission CSV], [`khoalemodel_pair_l2.csv` (596 test rows, `id,priority`); MD5 `1b7de10144cda20a5b29cb5faf8a8253`; SHA-256 `893be261cfd193a0` `06faa96b438f664e` `2c7ffa52cf61c1ed` `8de8f82868340df3`],
    [Kaggle team name], [RTX5090],
    [Kaggle submission identifier(s)], [`khoalemodel_pair_l2.csv`, `rank-ft-3avg-bgel-spec2ad-order_ensemble.csv`, `v3c_bgelf12.csv`],
    [Kaggle competition], [https://www.kaggle.com/competitions/assignment-data-mining-261],
  )
]

This report documents the submission stored on branch `main`, with the submission tree sourced from commit `0472800`. Commit `0472800` is on branch `monoz2509k` (`origin/monoz2509k`) rather than in `main`'s history; `main` received the identical container tree in commit `9dadeba`. That source commit adds the isolated container `_submited_container/khoalemodel_pair_l2` and its trained-output receipts. The retained `CLAUDE.md` and `method-log.md` from the earlier project history still name `rank-ft-3avg_ensemble` (v3c) as the main submission and do not contain a method-log row for `khoalemodel_pair_l2`; this report therefore describes the actual branch container and records the documentation discrepancy in @sec:limits. The updated `README.md` accompanies this report and leaves the submitted CSV unchanged.

The Kaggle team name is RTX5090, and the final private evaluation can include up to three submissions. The selected submission identifiers are `khoalemodel_pair_l2.csv`, `rank-ft-3avg-bgel-spec2ad-order_ensemble.csv`, and `v3c_bgelf12.csv`; this report documents in detail the `khoalemodel_pair_l2.csv` container on the `main` branch, while the other two identifiers are team-supplied metadata files not present in this branch tree.

= Problem formulation and domain understanding <sec:problem>

The task is a reading-priority ranking problem for a single reader of computer-science papers from logic, knowledge representation, and verification venues. The provided training set contains 2,494 papers with a rating from 1 to 5, where 1 means "do not read" and 2--5 indicate increasing reading priority; the test set contains 596 unrated papers. The stakeholder is a researcher who wants a ranked reading list that brings useful papers forward without discarding too many papers worth reading. The inputs are paper metadata (`id`, `title`, `venue`, `year`, `authors`, `doi`) and, in enriched copies committed to the repository, additional metadata fields; the output is a CSV with one nonnegative priority per test paper. Priority 0 excludes a paper, positive priorities recommend it, and larger values move a paper earlier.

The competition metric defines the decision problem directly [1]. For an evaluated split, the recommended papers (priority $> 0$) are sorted by descending priority, with ties broken by ascending paper identifier (ID) treated as text. Relevance $Q$ is the position-weighted average usefulness gain $g_r = (y_r - 1)/4$ over recommended papers, with weight $w_r = 1 / log_2(r + 1)$; coverage $R$ is the fraction of all papers with true rating $> 1$ that are recommended. The final score is the harmonic mean $(2 Q R) \/ (Q + R)$. Two properties of this metric shape the solution. First, recommending a rating-1 paper adds zero gain while increasing the denominator of $Q$, so the cutoff for priority 0 matters more than calibrated rating values. Second, coverage counts missed worthwhile papers in the denominator even when they receive priority 0, so a strategy that selects only a small, confident top list sacrifices coverage. Ordering affects only $Q$, and the harmonic mean penalizes a large imbalance between $Q$ and $R$.

The assignment requires a substantive course method, with classification, regression, clustering, or itemset/association rules allowed [1]. This solution uses regression throughout: regularized linear and kernel regressors [2], neural scorers trained with pairwise ranking losses [3, 4, 8], and an ensemble whose weights are fitted by regularized gradient descent on within-fold ranking pairs. The earlier historical containers v1--v3c also included multinomial logistic regression and kNN; the selected branch container `khoalemodel_pair_l2` is regression-based and reuses the shared evaluation package and competition metric implementation.

= Data analysis <sec:data>

== Dataset structure, missingness, and representation decisions

The raw competition CSVs contain 2,494 training papers and 596 test papers, with 100% fill on `title`, `venue`, `year`, and `doi`, and 92.3% / 93.1% fill on `authors` for train / test. Titles are concise, averaging 8.4 words in train and 8.3 words in test. The repository also commits enriched copies (`train_enriched_reviewed_v3.csv` and `test_enriched_reviewed_v3.csv`) with 46 and 45 columns respectively. Their added fields include `is_paper`, `record_type`, `paper_type`, `publication_status`, `abstract` (about 90% filled), `tldr`, `keywords`, `topics`, and list-like metadata. The enriched files have the same ids and row order as the raw files, and `datasets/README.md` states that no script in the repository produces them and their origin is not recorded there. That provenance gap is a reason to treat enriched fields with caution. The selected container's `run.py` calls `data.load_frames()`, which reads `datasets/*_enriched_reviewed_v3.csv`, but it accesses only the raw columns (`id`, `title`, `venue`, and `Label`), whose values are identical to the raw competition CSVs; enriched text fields such as abstracts, keywords, and topics are not used by the final model because experiments reported in the project notes found that abstracts and tags hurt both as TF-IDF features and as embeddings.

@tab:textmeta summarizes missingness and basic characteristics. The practical representation decision follows from the signal analysis below: use the title as the primary text input, keep `venue` as an explicit input for one neural ranker and for venue-aware validation, and avoid author or DOI features because they showed no signal beyond the title in the recorded experiments. A duplicate-title audit finds 5 exact duplicate title groups (14 rows) in train and 6 groups (16 rows) after Unicode/case/punctuation normalization, with no exact test title matching a training title. Duplicate handling is therefore a label-noise issue rather than a train/test leakage issue.

#include "tables/text_meta.typ"

== Label distribution and imbalance

@tab:labels and @fig:label_distribution show the training label counts: 903 rating-1 papers (36.2%), 514 rating-2 (20.6%), 438 rating-3 (17.6%), 367 rating-4 (14.7%), and 272 rating-5 (10.9%). In total, 1,591 papers (63.8%) are worthwhile (Label $> 1$). The label distribution is unbalanced toward the exclusion class and toward low ratings, and a model that recommends every paper with equal priority obtains $Q = 0.360$, $R = 1.000$, and score 0.530 on train (@tab:datasummary). The competition score is not accuracy: predicting a calibrated rating of 1 versus 2 is useful only through the priority cutoff, while the ordering of recommended papers determines $Q$.

#include "tables/labels.typ"

#figure(
  image("figures/label_distribution.svg", width: 95%),
  caption: [Training label distribution. Rating 1 accounts for 36.2% of the 2,494 training papers; ratings 2--5 are worthwhile papers counted in coverage.],
) <fig:label_distribution>

== Venue and temporal shift

Venue and year distributions differ substantially between train and test. @tab:venues and @fig:venue_shift show that training contains `iclp` (456 papers, 18.3%), which is absent from the 596 test papers, while test contains a larger share of `cav` (37.1% vs 26.3%) and `lics` (31.4% vs 24.2%). Those two venues also have the lowest training-label averages and worthwhile shares: CAV has mean label 2.12 and 54.3% worthwhile; LICS has mean 1.94 and 52.3%; by contrast KR has 2.73 and 73.2%, ICLP has 2.94 and 74.3%, and LPNMR has 3.14 and 81.9%. Because the test mix is shifted toward venues with lower reading priority, a random cross-fit estimate computed mostly from the training venue mix can be optimistic relative to the hidden test split.

#include "tables/venues.typ"

#figure(
  image("figures/venue_shift.svg", width: 95%),
  caption: [Venue shares in training and test. ICLP is present only in training, while CAV and LICS are over-represented in test.],
) <fig:venue_shift>

The year distribution shows a related shift toward earlier papers (@tab:years and @fig:year_shift). Test has larger shares in 2016--2021, notably 15.6% in 2018 versus 9.5% in train, and smaller shares in 2024--2025 (7.6% and 6.2% versus 12.6% and 11.8%). Training labels also vary across time: grouping training years gives mean label 2.24 and 59.6% worthwhile for 2016--2018, 2.37 and 61.0% for 2019--2021, 2.61 and 68.5% for 2022--2024, and 2.56 and 67.5% for 2025--2026. Year is not used as a feature in the final container, but this shift motivates validation that retains the test venue composition rather than relying only on random stratified folds.

#include "tables/years.typ"

#figure(
  image("figures/year_shift.svg", width: 95%),
  caption: [Year shares in training and test. The test split has relatively more papers from 2016--2021 and fewer from 2024--2025.],
) <fig:year_shift>

== Title signal and topic structure

Training labels follow paper topics strongly. @tab:topics shows descriptive keyword patterns matched against titles; the patterns are not model features and can overlap, but the direction is clear. Titles matching neural/deep-learning terms have mean label 4.23 and 95.1% worthwhile; explainable-AI terms have mean 4.80 (only 5 matches, so this is a small group); machine-learning and answer-set/logic-programming terms have mean 3.61 and about 90% worthwhile; probabilistic-reasoning terms have mean 3.37 and 88.3% worthwhile. Verification/synthesis terms are much more common (330 titles) but have mean label 2.21 and only 61.2% worthwhile, and planning/agents terms have mean 2.64 and 76.7% worthwhile. This pattern matches the project notes' finding that labels follow title topics such as ML, neural networks, XAI, ASP, and probabilistic reasoning. It also explains why title-based text models are the strongest family in the experiment log, and why using abstracts or tags (which add topical content but dilute the concise title signal and were tested as helpful candidates) did not improve validation scores.

#include "tables/topics.typ"

== Duplicates, noisy labels, and non-paper records

The data contain several sources of irreducible noise. Normalized duplicate titles in train include two groups with conflicting labels: "Autonomous Task Completion Based on Goal-directed Answer Set Programming" appears twice with labels 3 and 5, and "Gradient-Based Supported Model Computation in Vector Spaces" appears with labels 4 and 3. The other duplicate groups are consistent, and six identical "Front Matter, Table of Contents, Preface, Conference Organization" rows are all labeled 1. Because the labels represent one reader's priority, identical titles with different labels show that title-based models face an upper bound on achievable consistency; the labels are noisy preference judgments rather than objective quality scores.

The enriched metadata also identifies 90 non-paper training rows (`is_paper == false`: 77 proceedings volumes, 8 editorial prefaces, 5 talks) and 17 non-paper test rows. Among the 90 non-paper training rows, 85 are labeled 1, but one is labeled 2, two are labeled 3, one is labeled 4, and one is labeled 5 (for example, an invited-talk abstract labeled 4 and an AIME workshop proceedings volume labeled 5). Treating every non-paper as definitely rating 1 would therefore create a small number of false negatives; ignoring the flag can create false positives on proceedings front matter that resembles a paper title. The historical v1--v3c ensembles explicitly push non-papers below every paper, whereas the selected branch container `khoalemodel_pair_l2` has no `is_paper` input or post-processing rule. Its models must learn the front-matter pattern from title text alone, which is a limitation for the current branch submission.

@tab:datasummary collects data-quality counts and local metric reference points computed from the committed CSVs. Perfect ordering over all 2,494 training papers reaches only 0.591 because rating-1 papers remain in the denominator of $Q$; perfect selection of worthwhile papers plus perfect ordering reaches 0.759. This gap is a direct consequence of the metric definition and is analyzed further in @sec:errors.

#include "tables/data_summary.typ"

= Insights and design implications <sec:insights>

The data analysis supports four implications for design.

Because priority 0 excludes a paper and all positive priorities are ranked, the score depends on choosing which papers to recommend and then ordering them. The metric consequences are explicit in @sec:problem, and the local reference points in @tab:datasummary quantify the large effect of selection. This motivates a decision rule that selects a fixed top fraction of papers and maps selected scores to distinct positive priorities instead of thresholding predicted ratings at a naive value.

The title carries most of the usable topical signal, and labels follow topics tied to the reader's interests. The topic table shows large mean-label differences across title keywords, while the project notes report that abstracts and tags hurt and author features add nothing. Each paper is therefore represented primarily by its title, using both sparse lexical features (word and character TF-IDF) and dense pretrained sentence embeddings, then several complementary models are combined.

Venue and year compositions shift between train and test. The test split excludes ICLP entirely and over-represents CAV and LICS, which are associated with lower reading priority in training. Random cross-fit validation is therefore optimistic, and evaluation should include venue-matched and group-aware protocols. This also justifies allowing venue as an explicit input in one neural ranker, since venue is available for all competition rows.

Label noise and structurally unusual records limit achievable consistency. Duplicate titles carry conflicting labels, and non-paper proceedings and talk records are mostly but not always rating 1. These cases warn against over-interpreting small validation differences and motivate explicit reporting of uncertainty, fold variation, and paired comparisons instead of chasing thousandths of score.

The enriched metadata provenance is unrecorded, the hidden public/private split composition is unknown, and no test labels or private leaderboard result are available.

= Solution design and implementation <sec:solution>

== Metric-aligned priority construction

The selected branch container `_submited_container/khoalemodel_pair_l2` produces one continuous score per paper by blending five component models. For the 596 test papers, `priority_fraction` sorts papers by descending blended score and breaks exact score ties by ascending ID treated as text. With configured `fraction = 0.64`, it keeps the top `k = round(596 * 0.64) = 381` papers and maps rank $r$ (0-based) among the selected papers to `priority = 10 (k - r) / k`; all other rows receive priority 0. This yields 381 positive priorities (63.9% of test) and 381 distinct positive values in `khoalemodel_pair_l2.csv`; every row is finite, nonnegative, and within [0, 10]. Positive priorities are distinct, so the metric's ascending-text tie break does not reorder the selected test papers. The container `config.json` also stores a cutoff of $-0.44$ from an earlier cutoff-trial comparison; `abstract.md` clarifies that this cutoff is only for that comparison, and the actual prediction path uses the top-fraction policy.

The fraction 0.64 was chosen on out-of-fold predictions by evaluating fractions from 45% to 80% in one-percentage-point steps, averaging the score curve across nine adjacent choices for stability, and selecting the best smoothed value. The chosen fraction is frozen in `config.json` and `fit.json`; for the nested grouped-title and venue-matched evaluations, the fraction is re-learned inside each outer split (see @sec:branch_eval), where it ranges from 0.61 to 0.63 on grouped-title folds and from 0.63 to 0.70 on venue-matched draws (@tab:branchfolds). The learned fractions therefore vary with the validation composition.

== Course regression methods and feature representations

The historical baseline `title-emb_ensemble` (v1) is a weighted ensemble of four course methods trained on title representations and metadata [2, 5, 9]: Ridge regression (weight 1.0), radial-basis-function (RBF) kernel support vector regression (SVR, weight 0.5), similarity-weighted k-nearest neighbours (kNN, 0.5) on bge-large embeddings, and multinomial logistic regression used as an expected rating (0.5). Its features are title embeddings from six pretrained sentence models, word (1--2) and character (3--5) TF-IDF of the title, and a one-hot encoding of venue, year, `is_paper`, `record_type`, `paper_type`, and `publication_status`; non-papers are pushed below every paper. This baseline already reaches cross-fit score 0.6518 on the seed-42 folds and demonstrates that regression and classification methods taught in the course are sufficient to produce a competitive priority ranking.

The branch container `khoalemodel_pair_l2` keeps regression at its core but replaces the component set and refits the blend with L2 regularization. Its five components are summarized in @tab:branchweights. For a training split $A$ and held-out split $B$:

- The TF-IDF Ridge component fits a Ridge regression (`alpha = 10`, `lsqr` solver, tolerance $10^{-6}$) on word 1--2 and character `char_wb` 3--5 TF-IDF features of the title, predicting the estimated usefulness gain $(y - 1)/4$.
- The MPNet SVR component uses a precomputed RBF kernel derived from cosine similarity of frozen MPNet title vectors, fitted with an SVR ($C = 1.2$, $epsilon = 0.045$) on the estimated gain.
- The SPECTER2 dual SVR component uses two frozen SPECTER2 encoders [6, 7], a proximity adapter and a regression adapter, combined as 55% proximity kernel and 45% regression kernel, and fits an SVR ($C = 2.5$, $epsilon = 0.02$) on a boundary-emphasized target `(gain + 0.45 * 1[gain > 0]) / 1.45`.
- The MiniLM-L6 ranker is a fine-tuned `all-MiniLM-L6-v2` encoder with mean pooling and a linear scoring head on `"<venue> | <title>"`, trained with a pairwise logistic loss and boundary bonus 1.5.
- The BGE-small ranker, using the BAAI General Embedding model `BAAI/bge-small-en-v1.5`, is a fine-tuned encoder with the same architecture and loss on the title alone, with boundary bonus 0.9.

Both neural rankers are trained jointly for four epochs with AdamW [3, 4], learning rate $4 times 10^{-5}$, batch size 48, maximum sequence length 48, and a linear warm-up/decay schedule. MiniLM uses seed 137 and BGE-small uses seed 42. Predictions from epochs 3 and 4 are averaged. The pairwise loss for a batch compares each pair with $y_i > y_j$: `weight * softplus(pred_j - pred_i)` is averaged over pairs, with `weight = (y_i - y_j) + boundary_bonus * 1[y_i - y_j > 0 and y_j == 1]` so pairs crossing the rating-1 boundary receive extra weight. Each component's inference-batch predictions are standardized to zero mean and unit standard deviation across the unlabeled inference rows before blending; this normalization uses no target labels. The saved predictions are keyed by a SHA-256 hash of training rows, validation rows, training labels, and input columns (`id`, `title`, and `venue` for MiniLM) serialized with a fixed `\n` line terminator, so the keys match on Linux and Windows and accidental reuse across different splits is detectable.

#include "tables/branch_weights.typ"

== Regularized ensemble optimization

Given component scores $x_i in R^5$ for paper $i$, the branch container learns nonnegative blend weights $w$ with sum 1. For every ordered pair with $y_i > y_j$ inside the fitting batches, it forms a difference vector $d_(i j) = (x_i - x_j)/T$ with temperature $T = 0.65$ and a pair cost

$ c_(i j) = ((y_i - y_j)/4 + 0.45 * 1[y_j == 1]) / sum c $

where the denominator is the sum of the unnormalized pair costs. The container forms a normalized difference matrix $D$ and solves the L2-regularized pairwise logistic objective

$ L(w) = sum c_(i j) log(1 + exp(-d_(i j)^T w)) + 1/2 lambda norm(w)_2^2 $

with $lambda = 0.05$ (the L2 coefficient changed from 0.04 in the earlier comparison trial). The gradient is implemented as $lambda w - D^T (c dot sigma(-D w))$ with $sigma$ the logistic sigmoid. Optimization starts from equal weights 0.2, projects each step onto the probability simplex with a lower bound of 0.01 per weight, and runs up to 60 projected gradient steps with backtracking line search (initial step size 0.8). On the full development fit, `fit.json` records 473,989 within-fold ranking pairs, initial loss 0.36510, final loss 0.36285, and 60 iterations. The learned weights in `config.json` are 15.57% TF-IDF Ridge, 28.68% MiniLM, 14.39% MPNet SVR, 13.73% SPECTER2 SVR, and 27.63% BGE-small, all above the 0.01 floor. The two neural rankers together receive about 56.3% of the weight, consistent with the strength of title-based neural scoring in the project history.

The optimization objective emphasizes ranking pairs rather than calibrated rating values, matching the competition metric's ordering role, while the L2 penalty and minimum weight prevent the optimizer from collapsing onto a single component. The 0.05 penalty was tested against 0.04 in the committed comparison JSON files; @sec:branch_eval reports those results and explains why the evidence does not show a clear overfitting reduction.

== Implementation, environment, and reproduction <sec:implementation>

#par(justify: false)[
The repository follows an isolated submission-container policy: each `_submited_container/{method_name}/` folder holds its `abstract.md`, `config.json`, `run.py`, `{method_name}.csv`, `score.json`, model package, and tests, and does not modify shared code or depend on another container folder. Shared code lives in `src/reading_priority/` (data loading, metric, baseline ensemble, embedding, fine-tuning, ranking loss, cross-fit validation, OOF cache, device selection, parallelism), reusable scripts in `scripts/`, and one-off experiments in `experiments/`.
]

The environment is managed by `uv` with Python constrained to `>=3.12,<3.13` and a locked `uv.lock`. Pinned dependency versions in `pyproject.toml` are: numpy 2.5.4, scipy 1.18.1, pandas 3.1.0, scikit-learn 1.9.1, sentence-transformers 6.2.0, torch 2.14.1 (CPU wheel from the explicit PyTorch CPU index), transformers 5.20.2, tokenizers 0.23.3, huggingface-hub 2.3.0, safetensors 0.8.0, and nbformat 5.11.1. The from-scratch reproduction recorded for v1--v3c used Python 3.12.16, torch 2.14.1+cpu, scikit-learn 1.9.1, pandas 3.1.0, and numpy 2.5.4, with `DM_THREADS=4` and `DM_WORKERS=1` on CPU.

#par(justify: false)[
Random seeds are fixed throughout: shared folds use `StratifiedKFold(5, shuffle=True, random_state=42)`; out-of-fold (OOF) and full fine-tune seeds follow 42 + fold index; the branch ranking container uses seed 42 for the fold/config seed and ensemble optimizer, seed 137 for MiniLM training/perturbation, seed 42 for BGE-small, seed 20261213 for the grouped-title confirmation split, seeds 8801--8805 for the five venue-matched draws, and seeds 42+k for inner grouped splits.
]

Exact commands for the selected branch container, preserving the container's own commands from `abstract.md`, are:

```bash
d="_submited_container/khoalemodel_pair_l2"
uv sync --frozen
# Shared embeddings (needs internet once if caches are absent)
uv run --frozen python scripts/embed.py \
  sentence-transformers/all-mpnet-base-v2
# SPECTER2 encoding (needs experiments/specter2; see limitation)
uv run --project experiments/specter2 --frozen python "$d/encode.py"
# Fit weights and fraction on development folds, then build the CSV
uv run --frozen python "$d/run.py" fit
uv run --frozen python "$d/run.py"
# Validation modes and tests
uv run --frozen python "$d/run.py" score
uv run --frozen python "$d/run.py" confirm
uv run --frozen python "$d/run.py" matched
uv run --frozen python -m unittest discover -s "$d/tests" -v
```

To retrain the neural rankers from scratch, `abstract.md` instructs setting `DM_ARTIFACTS` to a fresh directory, rerunning the encoding commands, and then running `train_mini.py`, `train_bge.py`, `verify_mini.py`, and `verify_bge.py` under `uv --project experiments/gpu --frozen` before replay. The branch commits `rank_outputs.json` and `mini_outputs.json`, which contain saved predictions for 46 splits (five shared folds, five venue-matched draws and their inner splits, five grouped-title folds and their inner splits, and the full-train test split) keyed by operating-system-independent hashes; with the shared embedding caches present, these receipts allow replay of the ranking predictions without neural retraining.

#par(justify: false)[
The container's 10 unit tests passed under the uv environment (10 tests OK, using `python -m unittest discover -s "$d/tests" -v` as shown above), including submission schema and md5 checks, label-isolation and gradient checks, matched-fold group/venue checks, receipt-key checks, and weight-regularization checks. However, the embedding arrays and model weights are gitignored and not committed, and the referenced `experiments/specter2` and `experiments/gpu` project directories are not present in the branch tree; therefore a fresh clone can verify the committed CSV and its tests, but full end-to-end retraining or replay of `run.py predict` requires reconstructing those external environments and caches.
]

Hardware and runtime notes from the project record: everything was run on CPU because the local GTX 1050 is unsupported by the installed torch build; the repository uses CUDA only when compute capability is at least 7.0, and the 8 GB machine requires training one job at a time. Recorded CPU runtimes for the historical from-scratch reproduction are about 30 minutes for `embed.py` (six models), 51 minutes for `oof_cache.py`, 34 + 11 minutes for the MiniLM ranking fine-tune OOF/test, 31 + 9 minutes for its second seed, and 60 + 15 minutes for BGE-small, plus minutes for container evaluation. The v1 nested 5×3 CV took about 100 minutes, v2 full training about 60 minutes, and v1 refit without the cache about 10 minutes. The branch container does not record a separate wall-clock runtime for its full neural retraining; replaying from the saved receipts avoids neural retraining and is fast once the shared embedding caches exist.

= Method evaluation and fairness <sec:evaluation>

== Local metric and reference validation protocol

The competition metric is implemented locally in `src/reading_priority/metric.py` and checked against an independent implementation in `tests/test_metric.py`. The local implementation excludes priority 0, sorts descending priority with ascending text ID tie breaking, computes position-weighted gain $Q$, computes coverage recall over all papers with rating $> 1$, and returns the harmonic mean. Because the hidden leaderboard splits each have 298 papers, local evaluation averages scores over 200 random subsets of size 298 with fixed seeds. The hidden Public and Private splits are unknown, so the local protocol cannot exactly mirror which papers appear together in each split; it can only approximate the split size and metric.

The shared cross-fit protocol (used by v1--v3c and by the branch `score` mode) uses 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on the 2,494 training rows. Each fold's cutoff is tuned on the out-of-fold predictions of the other four folds via `baseline.best_cutoff` (a quantile grid up to 70% of scores, evaluated with 100 random 298-row subsets), and the fold is scored on 200 random 298-row subsets generated with seed 42+k; the reported cross-fit score is the mean over folds. This keeps cutoff tuning out of the scored fold's labels, though it is not a full nested hyperparameter search. For v1, a nested 5×3 CV with cutoff tuned only on inner folds also gave 0.652 (Q 0.554, R 0.794, fold SD 0.002), consistent with the cross-fit result.

The project notes and README emphasize the scale of uncertainty: the standard deviation of one cross-fit score across 2,494 rows is about 0.007, seed choice alone moves a cross-fit score about 0.002, and a single public-leaderboard score on 298 hidden rows has a standard deviation around 0.02. Differences of a few thousandths between models are therefore not reliable evidence of improvement, and public-leaderboard differences of similar size should not drive tuning. The report follows this discipline when interpreting the model progression and the branch results.

== Reference submissions and cross-fit results

@tab:models and @fig:model_progression summarize the historical reference containers recorded in their `score.json` files. Starting from v1 at 0.6518, v2 (adding a MiniLM mean squared error (MSE) fine-tune at weight 2.5) scores 0.6565 and is better than v1 on all 5 folds. v3a replaces the MSE fine-tune with a MiniLM ranking-loss fine-tune; it scores 0.6597 and is at least equal to v2 on all 5 folds. The paired bootstrap for v3a versus v2 gives +0.0022 ± 0.0030 with 76% wins, which is directionally consistent but within roughly one standard deviation. v3c replaces the single ranking fine-tune with three calibrated ranking fine-tunes (MiniLM seeds 0 and 100 and BGE-small) and scores 0.6604; its paired bootstrap versus v3a is +0.0012 ± 0.0026 with 65% wins, also small relative to noise. The public leaderboard order matches the local cross-fit order (v1 0.66185, v2 0.66478, v3a 0.66804, v3c 0.67141), but the differences are within the roughly 0.02 public-split standard deviation and were not used to build or tune v3c.

#include "tables/models.typ"

#figure(
  image("figures/model_progression.svg", width: 95%),
  caption: [Cross-fit score progression for historical containers v1--v3c and the branch development cross-fit score. The branch point is shown for context only: its ensemble weights and selection fraction were fitted on all development folds, so the grouped-title and venue-matched protocols in @tab:brancheval are the fairer branch comparisons.],
) <fig:model_progression>

The from-scratch reproduction recorded on 2026-11-12 re-ran the full v1--v3c chain into an empty `DM_ARTIFACTS` folder under uv. Cross-fit scores matched to four decimals including per-fold values, test positive counts were identical, and selection and order were identical (Spearman 1.000000). CSV MD5s differed only in the sixth decimal (rows differing 29 / 177 / 20 / 19, maximum absolute difference $10^{-6}$ / $4 times 10^{-6}$ / $10^{-6}$ / $10^{-6}$ for v1 / v2 / v3a / v3c) because of float noise in kNN, SVR, and the MSE fine-tune; embeddings, Ridge, logistic regression, and the three ranking fine-tunes were bit-identical. Thus `expected_md5` is tied to the recorded `artifacts/` cache rather than bit-for-bit reproducible from scratch, and comparisons should check selection and order in addition to MD5.

== Branch submission evaluation <sec:branch_eval>

The branch container `khoalemodel_pair_l2` records several evaluations in committed JSON files (@tab:brancheval). The development cross-fit score is 0.66062 (Q 0.55125, R 0.82496, per-fold [0.65407, 0.66200, 0.66592, 0.65987, 0.66123]). Its `score.json` explicitly labels this as "development folds used for weight fitting": the component predictions for each held-out fold come from models trained without that fold, and each fold's cutoff is tuned on the other folds' out-of-fold predictions, but the frozen ensemble weights in `config.json` were fitted on all development folds, so this number has a second-order optimism similar to or larger than the historical cross-fit scores. With the actual fixed 64% selection fraction, chosen from the out-of-fold score curve across all development folds, the development full-fold score is 0.65696 (Q 0.55018, R 0.81521, mean selected 319.0 per fold). The container abstract also reports a development cross-fit comparison of 0.65997 at L2 = 0.04 versus 0.66062 at L2 = 0.05.

The grouped-title confirmation protocol is designed to avoid sharing near-duplicate titles between fit and evaluation. It groups rows by normalized title (NFKC, casefold, non-word characters collapsed) and splits the training data with `StratifiedGroupKFold(5, shuffle=True, random_state=20261213)`. For each outer fold, weights and fraction are learned from three inner grouped splits of the outer-training portion with `StratifiedGroupKFold(3, shuffle=True, random_state=42+k)`, and the outer held-out fold is scored. The L2 = 0.05 nested score is 0.65789 (Q 0.55870, R 0.80011, mean selected 308.0), compared with 0.65760 (Q 0.55946, R 0.79760, mean selected 307.0) for the L2 = 0.04 baseline. Equal weights 0.2 with a learned cutoff score 0.65555 (Q 0.56419, R 0.78253, mean selected 300.2). The difference between L2 = 0.05 and 0.04 is 0.00029, tiny relative to uncertainty and mixed across folds; it does not establish that the higher penalty improves generalization.

The venue-matched protocol draws five held-out sets from the training rows matching the test venue counts (so each held-out query has the test mixture, including the absence of ICLP), removes whole normalized-title groups from the fitting rows for any held-out title, and fits weights and fraction on three inner folds of the remaining rows.

Because the five draws overlap, they are repeated sensitivity checks rather than five independent test sets. Here the nested score drops to 0.62214 (Q 0.49428, R 0.84004, mean selected 393.0), compared with 0.62004 for equal weights (Q 0.48930, R 0.84736, mean selected 399.6) and 0.62238 for the L2 = 0.04 baseline (Q 0.49438, R 0.84059, mean selected 393.0). The much lower venue-matched score compared with grouped-title score (about 0.036 lower) is consistent with the venue shift in @tab:venues, where removing ICLP and matching the test's heavier CAV/LICS mixture makes the task harder. It also means the development cross-fit and grouped-title scores should not be read as unbiased estimates of hidden leaderboard performance. The committed repository evidence for all reported container results is recorded in each container folder and in this repository [10].

#include "tables/branch_eval.typ"

#figure(
  image("figures/l2_ablation.svg", width: 90%),
  caption: [L2 penalty comparison from committed JSON files: grouped-title nested score rises by 0.00029 from L2 = 0.04 to 0.05, while venue-matched nested score falls by 0.00024. The container abstract reports development cross-fit 0.65997 versus 0.66062 and states that the same 381 test papers were selected with 159 rank changes between the two trials.],
) <fig:l2_ablation>

The container abstract reports that the L2 = 0.04 and 0.05 runs selected the same 381 papers and that 159 of them changed rank, and concludes that validation differences are small and mixed with no clear evidence of less overfitting. The two-protocol comparison is also plotted in @fig:l2_ablation. The committed branch evidence contains the L2 = 0.05 CSV and JSON files, but not the L2 = 0.04 CSV or fold predictions, so the 159 rank changes and the development 0.65997 value are taken from the committed abstract rather than independently recomputed here. @tab:branchfolds records the per-outer-fold weights and fractions from `confirm.json` and `matched.json`, showing that the L2 penalty does not force identical component weights across folds: the 0.01 minimum weight floor binds in one grouped-title fold for MPNet SVR, while other folds distribute weight differently, and the learned fractions vary with the validation composition.

#include "tables/branch_folds.typ"

== Leaderboard evidence and uncertainty

The historical public-leaderboard scores are recorded in the container score JSON files and were used only as external confirmation, not for tuning. For the branch container, `score.json` has `public_lb: null` and `abstract.md` states "No public result is available." However, the commit message of `0472800` is "0.67369 named khoalepairrl2" and its body mentions using gradient descent to tune the ensemble. The value 0.67369 appears there without a documented protocol or submission identifier, and it conflicts with the container's statement that no public result is available. This report treats 0.67369 as unverified commit-message metadata, not as an audited leaderboard result, and does not use it to support any conclusion. The private leaderboard score is unknown, and the final assignment ranking depends on the private leaderboard in the assignment rules.

== Leakage, sampling bias, and fairness considerations

Several safeguards reduce leakage risk. Ensemble components are fitted only on training folds or the full training split, never on test labels. The shared cross-fit protocol tunes the cutoff on the other folds' out-of-fold predictions, and the grouped-title and venue-matched protocols refit weights and selection fractions inside each outer split using inner splits.

The grouped-title split prevents identical normalized titles from appearing on both sides of a fit/query boundary. The venue-matched split additionally aligns held-out venue composition with the test metadata without using test labels. Neural ranker inference normalization uses only the unlabeled inference batch statistics; no test labels enter calibration or scaling. The test set is never used for model fitting or threshold tuning. The main remaining fairness and sampling concerns are: random cross-fit does not reflect the test venue/year shift; the public leaderboard has only 298 rows and large sampling noise; the hidden test papers come from the same overall pool as train but the public/private partition is unknown; and the enriched metadata provenance is undocumented, so relying on enriched fields could introduce external-data uncertainty. The branch container uses no enriched features: `data.load_frames()` reads the enriched CSVs, but the container accesses only raw columns whose values match the raw competition CSVs, which keeps the submission self-contained with respect to input data.

= Error analysis and limitations <sec:errors>

== Where score is lost: selection versus ordering

The metric structure explains the error profile. On the seed-42 validation protocol, the project notes report that perfect selection (keeping exactly the worthwhile papers, Label $> 1$) with the model's ordering reaches 0.762, whereas perfect ordering within the model's selected set reaches only 0.679. On the full training set, our computed oracle values in @tab:datasummary agree in direction: perfect ordering over all papers including rating-1 papers gives 0.591, while perfect selection plus perfect ordering gives 0.759, because rating-1 papers left in the list contribute zero gain and position weight to $Q$.

The score is therefore dominated by the binary decision near the rating-1 boundary rather than by fine-grained ordering among high-rated papers. This is why the project log includes many attempts to improve ranking quality (Spearman rank correlation and area under the receiver operating characteristic curve, AUC) that did not raise the metric, and why cutoff and selection policies were central in the experiments. The branch container's Q and R values illustrate the tradeoff: with grouped-title L2 0.05, Q is 0.5587 and R is 0.8001; equal weights raise Q to 0.5642 but lower R to 0.7825 and reduce the harmonic mean; venue-matched evaluation lowers Q to 0.4943 while coverage rises to 0.8400 because the held-out query contains a different mix of worthwhile papers and the model selects more rows (393 vs 308).

Ranking failures at the top of the list affect $Q$ through the position weights $w_r = 1 / log_2(r+1)$, which decay slowly: the first position has weight 1, position 10 has weight about 0.29, and position 100 has weight about 0.15. Errors among early papers are therefore more costly than errors at the tail, but because $Q$ is not normalized against an ideal ranking, even a good ordering with many lower-rated selected papers cannot reach a high $Q$. The branch container's fixed 64% top-fraction policy intentionally keeps more than the 36% estimated "do not read" share, balancing coverage against relevance. Adjusting the fraction further trades one component against the other along a relatively flat region of the score curve, which is consistent with the project notes' finding that the cutoff share curve is flat from about 60% to 72% selected.

== Venue shift and group-level errors

The venue-matched experiment provides direct evidence of venue-related generalization loss: nested score 0.62214 versus 0.65789 grouped-title, a drop of 0.03575. This shift is expected from the venue statistics in @tab:venues. ICLP (456 training papers, 74.3% worthwhile) has no test rows, while CAV (54.3% worthwhile) and LICS (52.3% worthwhile) are over-represented in test. A model trained on a venue mixture that includes many ICLP and KR papers can learn a slightly different mapping from venue tokens and title topics than one evaluated on the test-heavy CAV/LICS mixture. The branch MiniLM ranker concatenates `venue` with the title, which exposes venue information explicitly; however, the MPNet and SPECTER2 title components and BGE title ranker have no venue input, and the ensemble weights are shared across venues. The matched-fold weights vary substantially (@tab:branchfolds), which is consistent with the ensemble having to adapt its component trust to the held-out venue composition. Per-venue cutoffs were tried in the historical project and dropped as overfitting, so the current design keeps a single global top-fraction policy. This avoids venue-specific threshold overfitting but cannot recover all venue-dependent difficulty differences.

Year shift adds a second dimension of distribution change: test has a larger share of 2016--2021 papers and fewer 2024--2025 papers, and earlier-year training buckets have lower mean labels and worthwhile shares. Because year is not used as a feature in the branch container and the component models are mostly title-based, year shift matters mainly through changes in title vocabulary and venue co-occurrence rather than an explicit year effect. The shared project history tested ID-neighbour features (IDs follow venue, year, and table-of-contents order, with lag-1 label correlation about 0.23) and found no gain beyond text models; this suggests that temporal structure is mostly mediated by text and venue, but the test year shift remains a reason to prefer venue-matched validation estimates over random-fold optimism.

== Representative error cases from labels and records

Concrete data cases illustrate the error types that a title-based ranker cannot fully resolve. Duplicate normalized titles with conflicting labels, such as "Autonomous Task Completion Based on Goal-directed Answer Set Programming" (labels 3 and 5) and "Gradient-Based Supported Model Computation in Vector Spaces" (labels 4 and 3), are indistinguishable from titles alone, so at least one member of each pair is an unavoidable error for any deterministic title-only model. The six identical front-matter rows ("Front Matter, Table of Contents, Preface, Conference Organization"), all labeled 1, are likely easy to push down by title text because the word "Proceedings" or "Front Matter" appears; however, the 17 non-paper test rows and 90 non-paper training rows include invited talks and proceedings volumes with labels 2--5 (for example, an invited-talk abstract labeled 4 and a workshop proceedings volume labeled 5). The historical containers handled this with an explicit `is_paper` rule that subtracted 10 from non-paper scores, pushing all non-papers below every paper; that rule risks false negatives for the few non-paper rows with labels above 1, while omitting it (as the branch container does) risks false positives on proceedings titles that resemble paper titles. A future variant could use a soft penalty or calibrate `is_paper` rather than a hard push.

False positives are also expected at the rating-1 / rating-2 boundary. A rating-1 paper recommended early adds zero gain to the numerator of $Q$ while adding its position weight to the denominator, and it does not help coverage; a rating-2 paper recommended late adds small gain and helps coverage. Because the training label represents one reader's preference and title topics explain much of the variance, boundary cases in venues such as CAV and LICS (where worthwhile share is only about 52--54%) are the most likely errors. The selected branch container does not commit per-row test predictions or fold-level error tables, so a quantitative false-positive/false-negative breakdown for `khoalemodel_pair_l2` cannot be reconstructed from the branch alone without regenerating embeddings and rerunning the models.

== Experiments that did not improve validation

@tab:methodlog lists the numeric rows from the append-only `method-log.md` and shows how many candidate ideas were tested without a reliable gain. Among the informative negative results: abstracts and tags hurt; author target encoding gave no signal beyond the title; ID-neighbour features gave no gain; binary and ordinal fine-tuning, cleaned titles, larger backbones (MiniLM-L12, mpnet-base), six epochs, two-stage select-then-order, NNLS stacking, gradient-boosting meta-learners, pseudo-labelling, Qwen3 embeddings, per-venue cutoffs, smoothed/fixed-share cutoffs, and many more-seed or larger-backbone ranking blends did not clear the noise floor.

SetFit-style contrastive fine-tuning scored lower (0.6426 alone, 0.6508 when replacing the ranking component). Adding the MSE fine-tune or other variants to v3c produced scores around 0.6592--0.6606, within noise. The public-score-selected blends of earlier uploads were dropped because they had no local validation and would overfit the public leaderboard. This record supports a conservative design: one well-validated family of title representations and ranking losses, a simple top-fraction selection policy, and an ensemble whose complexity is justified by validation heterogeneity rather than by chasing tiny differences.

#include "tables/method_log.typ"

== Limitations and documentation discrepancies <sec:limits>

The most important limitations of this work are:

- *Single-rater preference labels and noisy duplicates.* Ratings come from one reader, duplicates sometimes disagree, and some non-paper records have labels above 1. These set a ceiling on achievable consistency and mean that score differences near the noise floor should not be interpreted as generalizable improvements.
- *Hidden test labels and leaderboard uncertainty.* Public and private test splits are unknown and small (298 rows each). Public-leaderboard differences on the order of a few thousandths are within sampling noise, and the private score is unavailable.
- *Venue and year distribution shift.* The test set has no ICLP papers and over-represents CAV and LICS. Random cross-fit and grouped-title scores are optimistic relative to the venue-matched estimate, which is about 0.036 lower for the branch container.
- *Incomplete from-scratch reproduction on this branch.* The committed branch contains the container code, config, CSV, saved ranker-output receipts, and validation JSON, but the large embedding arrays and model weights are gitignored and absent. `abstract.md`'s full retraining commands reference `experiments/specter2` and `experiments/gpu` project directories that are not in the branch tree, and `encode.py` imports the `adapters` package from the external specter2 environment. In addition, the `run.py predict` path loads cached embedding matrices; it cannot be run from a clean clone without regenerating those caches. The branch tests and md5 check pass, but end-to-end retraining requires restoring those external environments and caches.
- *Stale documentation retained in `CLAUDE.md` and `method-log.md`.* These files still describe v3c (`rank-ft-3avg_ensemble`) as the main submission and contain no `khoalemodel_pair_l2` row, while the submission tree sourced from commit `0472800` adds `khoalemodel_pair_l2` and its CSV has MD5 `1b7de101...`. The `.gitignore` also states that only the selected submission model is kept visible to Git, although older tracked container folders remain in the tree. The rewritten README and this report prioritize the actual main-branch container while retaining the historical evidence for context.
- *Ambiguous public-score metadata.* `score.json` has `public_lb: null` and `abstract.md` says no public result is available, whereas the submission commit message contains "0.67369 named khoalepairrl2". The value 0.67369 is recorded in this report only as unverified commit-message metadata.
- *Pending title-page metadata.* The instructor name was not supplied with the repository, so the title page keeps a clearly marked `[TO FILL: Instructor name]` placeholder for that field. The title page lists three implementers: Đặng Thành Phú (2452967), Dương Công Chí Dũng (2352204), and Phan Phước Thiện Quang (2412843). The Kaggle team name (`RTX5090`) and the three selected submission identifiers are recorded in the submission-details table.

= Conclusions and general insights <sec:conclusions>

The solution addresses the reading-priority assignment by framing it as a metric-aligned selection-and-ordering problem. The data analysis shows that the title carries the strongest usable topical signal, that venue and year compositions shift between training and test, and that labels are noisy single-reader preferences with conflicting duplicate titles. The historical model progression moves from a classical course-method ensemble (Ridge, SVR, kNN, logistic regression on title embeddings, TF-IDF, and metadata) at cross-fit 0.6518 to ranking-loss fine-tuned MiniLM/BGE ensembles at 0.6604, with most deltas within the project's estimated noise scale. The selected branch container `khoalemodel_pair_l2` combines TF-IDF Ridge, MPNet SVR, SPECTER2 dual SVR, MiniLM pairwise ranker, and BGE-small pairwise ranker with L2-regularized projected gradient ensemble weighting and a top-64% selection policy; its committed CSV selects 381 of 596 test papers with distinct priorities, and its unit tests and expected MD5 check pass.

The evidence supports several general insights. First, when the competition metric combines recall of worthwhile papers with position-weighted relevance, the selection cutoff and the harmonic balance between relevance and coverage dominate small ranking improvements; reporting $Q$ and $R$ separately, as done here, is essential to avoid optimizing one at the expense of the other. Second, validation design must reflect the deployment distribution: the venue-matched score (0.62214) is materially lower than the grouped-title score (0.65789) or the development score (0.66062), so a randomly stratified cross-fit would overstate expected test performance in this shifted competition. Third, complexity should be added only when it survives noise-aware comparison: many attempted methods in the method log did not clear the roughly 0.007 cross-fit standard deviation or the paired-bootstrap uncertainty. Fourth, reproducibility requires more than a committed CSV and config: the branch's container isolation, unit tests, expected MD5, and saved prediction receipts are useful, but full from-scratch reproduction still depends on external experiment environments and uncached model/embedding artifacts, and the report should state that limitation plainly.

The next investigations suggested by this evidence are: (i) evaluate the branch container's per-row errors and a quantitative false-positive/false-negative breakdown once the embedding caches are regenerated, especially at the rating-1 boundary and on non-paper records; (ii) test a calibrated soft `is_paper` feature or post-processing rule inside the branch container against the explicit hard push used by earlier containers; (iii) evaluate venue-aware calibration or light venue-conditioned weighting under the venue-matched protocol without overfitting individual venues; (iv) restore the missing specter2/GPU environment projects and verify a clean from-scratch retraining run with deterministic seeds; and (v) fill the instructor-name placeholder on the title page before final submission.

= References

+ CO3029 Data Mining course staff. *Assignment Data Mining --- 261: condensed competition overview, evaluation, and rules.* Local repository file `assignment_data_mining_261.md`, 2026. Competition page: https://www.kaggle.com/competitions/assignment-data-mining-261.
+ F. Pedregosa et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12:2825--2830, 2011. https://scikit-learn.org/
+ A. Paszke et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems (NeurIPS)*, 2019. https://pytorch.org/
+ T. Wolf et al. Transformers: State-of-the-Art Natural Language Processing. *Proceedings of EMNLP 2020: System Demonstrations*, 2020. https://huggingface.co/docs/transformers/
+ N. Reimers and I. Gurevych. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of EMNLP-IJCNLP*, 2019.
+ A. Wang et al. SPECTER: Document-level Representation Learning using Citation-informed Transformers. *Proceedings of ACL*, 2020.
+ A. Singh et al. SciRepEval: A Multi-Format Benchmark for Scientific Document Representations. *Proceedings of EMNLP*, 2022. Model releases: https://huggingface.co/allenai/specter2_base
+ C. Burges, T. Shaked, E. Renshaw, A. Lazier, M. Deeds, N. Hamilton, and G. Hullender. Learning to Rank using Gradient Descent. *Proceedings of the 22nd International Conference on Machine Learning (ICML)*, 2005.
+ Hugging Face model cards for the pretrained encoders used: `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`, `BAAI/bge-small-en-v1.5`, and `BAAI/bge-large-en-v1.5`. https://huggingface.co/
+ RTX5090. *data_mining* repository, branch `main`, submission tree sourced from commit `04728000ed66ed014cb3628dd1a5f2243854dbba`, container `_submited_container/khoalemodel_pair_l2`. https://github.com/dungmilo123/data_mining/tree/main

