# Non-LLM learners and label cleaning on frozen sentence embeddings (small, noisy, ordinal data)

Setting assumed throughout (from the project brief, not from external sources): 2,494 train rows, Label 1-5,
the y>1 boundary dominates the score, six frozen title embeddings stacked (~4,600 dims) + TF-IDF + venue/year
one-hot, members Ridge / RBF SVR / kNN / multinomial logistic + 3 ranking fine-tunes, blend 0.6604, SD of one
cross-fit score 0.007, blend Spearman saturates near 0.665 and AUC(y>1) near 0.824. scikit-learn 1.9.1 and
torch 2.14.1 are already in `pyproject.toml`; statsmodels, mord, catboost, lightgbm, tabpfn, tabicl, cleanlab
are not.

Expected-value ranking (summary of the inferences below; none of these is a measured result on this data):

| Rank | Candidate | Expected gain | Diversity vs Ridge/SVR | Licence | Cost |
| --- | --- | --- | --- | --- | --- |
| 1 | TabICL (v2) on PCA-64..100 of the stacked embeddings + venue | small, uncertain | highest of the list (in-context, non-kernel) | BSD-3 per HF mirror (verify repo LICENSE) | Colab T4 minutes; CPU feasible but slow |
| 2 | TabPFN **v2** (not 2.5/2.6) on PCA-32..96 + venue | small, uncertain | high | code Apache-2.0; v2 weights "Prior Labs License" = Apache-2.0 + attribution clause (not an OSI-listed text): **flag**; v2.5+ weights non-commercial: **excluded** | Colab T4 minutes |
| 3 | All-threshold ordinal logistic (mord LogisticAT) replacing / beside multinomial logistic | very small | low (linear, same features) | BSD-3 | seconds-minutes CPU |
| 4 | GP regression / kernel ridge with one RBF kernel per encoder block (MKL-style weights) | very small | low (same family as RBF SVR) | scikit-learn BSD-3 | minutes CPU (n=2,494, O(n^3) fine) |
| 5 | Supervised projection (PLS / NCA) before kNN | very small | low-medium | scikit-learn BSD-3 | minutes CPU |
| 6 | CatBoost with `embedding_features` (LDA/KNN calcers) | ~0 | medium but weak learner | Apache-2.0 (not verified here) | minutes CPU |
| 7 | Label-noise cleaning (confident learning, OOF-disagreement weights, duplicate handling) | ~0 or negative | n/a (changes all members) | cleanlab AGPL-3.0: **flag**; re-implement instead | seconds-minutes |

## Tabular foundation / small-data learners on embeddings (TabPFN v2, TabICL, CatBoost, LightGBM LambdaMART)

### Takeaway
TabPFN/TabICL are the only candidates with a genuinely different inductive bias, and on PCA-reduced frozen text
embeddings TabPFN v2.5 beats linear probes mainly in calibration/NLL, with accuracy gains of a few points that
appear only with ≥50 examples per class and **never on binary tasks** — and the y>1 decision is binary here. Licence:
only TabPFN v2 weights (Apache + attribution) and TabICL (reported BSD-3) are usable; TabPFN 2.5/2.6 weights are
non-commercial and must be excluded. GBMs (CatBoost/LightGBM) on embeddings are not expected to add anything given
the failed GBM meta-learner.

### Cited Findings
- TabPFN (Nature, Jan 2025, vol. 637, 319-326) is described as outperforming previous methods on datasets with up to
  10,000 samples, with speed-ups of 5,140× (classification) and 3,000× (regression) over GBDTs given 4 h of tuning —
  [PubMed](https://pubmed.ncbi.nlm.nih.gov/39780007/); critical commentary: [TabPFN: One Model to Rule Them All?](https://arxiv.org/abs/2505.20003v2)
- TabPFN-2.5 is built for up to 50,000 rows and 2,000 features — [TabPFN-2.5 report](https://arxiv.org/html/2511.08667v2). (I did not find a primary source for the often-quoted 500-feature limit of v2; see Gaps.)
- Licence, code: the TabPFN GitHub repository is Apache-2.0 — [LICENSE](https://github.com/PriorLabs/TabPFN/blob/main/LICENSE); PyPI/GitHub state that model weights are licensed separately — [pypi](https://pypi.org/project/tabpfn).
- Licence, v2 weights: "Prior Labs License (Apache 2.0 with additional attribution requirement)", tag `priorlabs-1-1` — [HF TabPFN-v2-reg](https://huggingface.co/Prior-Labs/TabPFN-v2-reg). Section 10 requires, when distributing or making available the work or derivatives, a copy of the licence and prominently displaying "Built with PriorLabs-TabPFN"; any AI model trained/distilled with its outputs and made available must have "TabPFN" at the start of its name; internal benchmarking without external communication is not distribution. No commercial-use prohibition — [LICENSE.txt](https://huggingface.co/Prior-Labs/TabPFN-v2-reg/blob/main/LICENSE.txt)
- Licence, v2.5 weights: "TABPFN-2.5 License v1.0", for research and internal evaluation; the model, its derivatives and outputs cannot be used for any commercial or production purpose; v2.6 has a similar licence — [HF tabpfn_2_5](https://huggingface.co/Prior-Labs/tabpfn_2_5), [HF tabpfn_2_6](https://huggingface.co/Prior-Labs/tabpfn_2_6/blob/main/README.md), [Wikipedia](https://en.wikipedia.org/wiki/TabPFN)
- Frozen-embedding study (14 datasets incl. 6 text: 20NG, AG News, Amazon, IMDB, LLM Emotion, SST-2; text encoders MiniLM-L6, mpnet-base, E5-base, CLIP-text; TabPFN v2.5 as head on PCA features, d ∈ {8,...,96, all}, k shots per class): vs eight baselines (kNN, LR, linear SVM, RF, XGBoost, LightGBM, CatBoost, MLP), TabPFN cuts NLL by 48-62% and ECE by 2.1-5.3× and raises accuracy by 1.4-8.7 points vs the baseline average; in mean accuracy rank LR is marginally ahead (3.20 vs 3.27). In a 1,400-episode ablation: LR acc 0.889 / NLL 0.581, linear SVM 0.885 / 0.399, TabPFN v2.5 0.905 / 0.287. Win rate exceeds 50% only from k=50 per class (peaks 0.64-0.66 for C=10); **binary tasks never cross 50%**; at k=5 TabPFN 0.742 < LR 0.787. Advantage concentrates at PCA d ≤ 32, declining at d ≥ 48 — [arXiv 2607.11007](https://arxiv.org/html/2607.11007)
- TextTabBench (13 text-heavy tabular datasets, 3-fold CV): standard pipeline = LM embedding → PCA to 30 dims → TabPFN (30 = skrub TextEncoder default); PCA-30 was the best TabPFN-based classification pipeline (86.4) vs a trained adapter 84.5 and TF-IDF 56.8 (normalised scores) — [Towards Pretraining Text Encoders for TabPFN](https://arxiv.org/pdf/2606.04876); TabPFN-3.5's official benchmark also feeds frozen e5-small-v2 embeddings reduced to 30 PCA components — [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895)
- TabICL: sklearn-compatible, has `TabICLRegressor`; pre-trained on 300-48K rows and 2-100 columns, "can degrade when going much beyond 100 features"; CPU supported, GPU recommended; README claims TabICLv2 beats heavily tuned XGBoost/CatBoost/LightGBM on ~80% of TabArena datasets untuned; licence stated only as "permissive" in the README — [TabICL README](https://raw.githubusercontent.com/soda-inria/tabicl/main/README.md); a Hugging Face mirror lists BSD-3-Clause — [HF TabICL-clf](https://huggingface.co/DataikuNLP/TabICL-clf/blob/main/README.md) (secondary; check the repo LICENSE)
- TabArena v0.1 (raw tabular data, not embeddings): RealMLP (tuned+ensembled) Elo ~1569, TabM 1552, LightGBM 1532, CatBoost 1489; TabPFNv2 Elo ~1414 but best average rank (3.1) and most wins (11) on the datasets it can run — [TabArena](https://arxiv.org/pdf/2506.16791)
- CatBoost `embedding_features`: embeddings are converted by two calcers, LDA (Gaussian likelihood per class) and KNN (class counts among neighbours; for regression the neighbours' mean target); raw coordinates are not used unless added as numeric features; tuned for vectors of "several hundreds" of dimensions with roughly normally distributed classes — [CatBoost docs](https://catboost.ai/docs/en/features/embeddings-features), [embedding to numeric](https://catboost.ai/docs/en/concepts/algorithm-main-stages_embedding-to-numeric)

### Inferences
- The best-documented gain of TabPFN on text embeddings is calibration (NLL/ECE). Calibration does not matter for this
  metric (only cutoff + order), and the y>1 decision is binary, the regime where TabPFN v2.5 never beat the baselines.
  Expect blend gain ≤ +0.002 (noise). Its value is diversity: an in-context transformer prior over PCA features is
  the least Ridge/SVR-like learner available without LLMs.
- Recipe (TabPFN v2 or TabICL as one member, OOF on the same 5 seed-0 folds): per fold, fit PCA on the fold's train
  rows of each embedding (or of the stacked 4,600-d matrix after per-block L2), keep 16-32 comps per encoder or 32-96
  total (the 2607.11007 sweep says d ≤ 32 is best for TabPFN; TabICL wants ≤ 100); append venue one-hot and year
  (~8 cols). Target: the 1-5 rating via `TabPFNRegressor` / `TabICLRegressor` (expected rating) and, separately, a
  classifier on y>1 giving P(y>1); use the latter as the member (rank by it). Use `n_estimators` 4-8 (ensembling over
  feature/class permutations). Fit on 2,494 × ~100 is far inside both models' ranges. Run on Colab T4 (a few minutes
  per fold); CPU with ≤ 6 GB may be possible but slow and memory-heavy (not measured).
- Licence decision: TabPFN v2 weights are under a modified Apache text that is not itself on the OSI list; the course
  rule ("OSI-approved licence allowing commercial use") is arguably not met for the weights even though the code is
  Apache-2.0. Ask before using; prefer TabICL if its repo LICENSE confirms BSD-3. Never use TabPFN 2.5/2.6/3.x weights.
- CatBoost `embedding_features` re-creates exactly kNN-mean-target and LDA features, i.e. copies of the existing kNN
  member and of the failed KMeans/target-encoding ideas; with 2,494 rows and a GBM meta-learner already at no gain,
  rank it near the bottom. LightGBM LambdaMART on PCA'd embeddings: same GBM-on-dense-embeddings weakness; no source
  found showing GBMs beating linear probes on sentence embeddings (2607.11007 lists XGBoost/LightGBM/CatBoost among
  baselines TabPFN beats, without them being better than LR).

### Gaps
- No primary source fetched for TabPFN v2's per-version limits (commonly quoted 10,000 rows / 500 features / 10 classes); the Nature abstract only confirms the 10,000-sample regime.
- No benchmark of TabPFN/TabICL on *ordinal regression* or *ranking* targets from text embeddings at n ≈ 2,500.
- TabICL's licence was not read from the primary LICENSE file; CatBoost and LightGBM licences (believed Apache-2.0 / MIT) were not verified in this session.
- No CPU runtime/RAM figures for TabPFN v2 or TabICL at 2,494 × 100.

## Kernel / Bayesian methods (GP regression/classification, MKL, per-block kernel ridge, ordinal GPs)

### Takeaway
No direct evidence was found that GPs or MKL beat SVR/Ridge on sentence embeddings. A GP with a stationary RBF kernel
has the same posterior mean as kernel ridge with that kernel, so it is a near-copy of the existing RBF SVR; the only
plausibly new element is learning one weight/length-scale per encoder block (an ARD/MKL kernel), which is cheap at
n = 2,494.

### Cited Findings
- A COLING 2018 sentence-level quality-estimation study evaluates SVR, Ridge, neural nets and Gaussian Processes, and
  its related work reports (Beck et al. 2015) that the choice between GPs and SVR can change results — [C18-1129](https://preview.aclanthology.org/fix_video/C18-1129.pdf)
- GP text regression with dedicated text kernels and output uncertainty was benchmarked on emotion analysis and MT
  quality estimation — [Beck thesis, Sheffield 2017](https://etheses.whiterose.ac.uk/id/eprint/17619/); string kernel + GP on emotion analysis — [I17-2012](https://preview.aclanthology.org/fix_video/I17-2012.pdf)
- GP regression on (averaged word-vector) sentence embeddings for sentiment, no SVR/Ridge comparison in the excerpt — [arXiv 1904.00977](https://arxiv.org/pdf/1904.00977)

### Inferences
- Recipe (scikit-learn, BSD-3, already installed): `GaussianProcessRegressor` with kernel = Σ_b c_b·RBF(ℓ_b) over the
  six embedding blocks (implemented as a precomputed sum of per-block Gram matrices, or a custom kernel) + WhiteKernel;
  fit c_b, ℓ_b, noise by marginal likelihood on each training fold (2,494² Gram matrices × 6 ≈ 6 × 50 MB in float64 —
  fits ≤ 6 GB). Equivalent cheaper route: `KernelRidge(kernel="precomputed")` with block weights tuned on inner folds.
  Expected: Spearman within ±0.005 of SVR, high correlation with SVR (> 0.9 guessed, not measured) → ≤ noise in the blend.
- GP *classification* or ordinal GP (probit likelihood with thresholds) would target the y>1 boundary more directly,
  but the needed packages (GPyTorch etc.) add complexity for a member that stays in the RBF-kernel family; low priority.
- Per-block weights are the one idea here with a chance of decorrelating from the current SVR (which treats the stacked
  normalised blocks with one length-scale).

### Gaps
- No found study comparing GP, SVR and Ridge on modern sentence-transformer embeddings with effect sizes.
- No found evidence on MKL with one kernel per encoder for text regression; GPyTorch licence not checked in this session.

## Supervised projections (PLS, CCA, LDA, NCA/LMNN) before kNN

### Takeaway
No source found with measured gains for small text-embedding data. CatBoost's own embedding pipeline uses exactly LDA
and kNN projections, which indicates these are standard but not evidence of improvement. Expect a slightly better kNN
member, not a new direction.

### Cited Findings
- CatBoost converts embeddings with LDA (class Gaussian likelihoods) and kNN (neighbour class counts / mean target),
  and states the method targets vectors of several hundred dimensions with roughly normal classes — [CatBoost docs](https://catboost.ai/docs/en/features/embeddings-features)
- In one arXiv article-classification study on embeddings, kNN trailed logistic regression clearly (accuracy LR 0.69,
  SVM 0.65, NB 0.65, RF 0.64, kNN 0.53, GBRT 0.53) — [arXiv 2510.05495](https://arxiv.org/html/2510.05495v1)

### Inferences
- kNN is the weakest current member (cross-fit 0.6367 alone, from the brief). Recipe: per fold, `PLSRegression`
  (n_components 16-64) of the 4,600-d stack on the rating, or `NeighborhoodComponentsAnalysis` (n_components 32, on
  y>1 or 3 merged classes, init "pca", max_iter 100) after PCA-256; then `KNeighborsRegressor` (k 20-50, distance
  weights, cosine). scikit-learn only, minutes on CPU. Supervised projections move kNN toward the linear members, so
  diversity likely falls even if the kNN member improves; net blend effect expected ≤ noise.
- LMNN (metric-learn package) not considered further: same idea, slower, licence not checked.

### Gaps
- No measured PLS/NCA/LMNN results on sentence embeddings at n ≈ 2,500 were found.

## Label-noise cleaning (confident learning, OOF-disagreement weighting, conflicting duplicates)

### Takeaway
Licence: cleanlab is AGPL-3.0 (OSI-approved and allows commercial use, but strong network copyleft) — flag it and
re-implement the few lines needed instead. Evidence on gains is weak: cleanlab's regression mode has no published
benchmark table found, and an independent study found cleanlab helps at low noise but has little effect at high noise.
For a subjective 1-5 rating, "noise" is mostly genuine disagreement near the boundary, so removal is likely to cut
exactly the hard boundary cases the score depends on.

### Cited Findings
- cleanlab is distributed as AGPL-3.0(-or-later); the company sells non-AGPL licences; a maintainer said it must keep
  AGPL "for the time being" in a compatibility discussion with Apache-2.0 AutoGluon — [cleanlab discussion #102](https://github.com/cleanlab/cleanlab/discussions/102), [cleanlab pricing / licensing](https://cleanlab.ai/pricing), [AGPL-3.0 at OSI](https://opensource.org/?p=505)
- cleanlab's `CleanLearning` for regression wraps any sklearn regressor, flags likely wrong labels and retrains on the
  cleaned data; the docs give no benchmark scores — [cleanlab regression tutorial](https://docs.cleanlab.ai/stable/tutorials/regression.html)
- The regression label-error detection paper behind it reports better precision/recall of *error detection* on five
  datasets with real numerical errors (detection quality, not downstream model gain) — [arXiv 2305.16583](https://arxiv.org/html/2305.16583v3)
- Robustness study: cleanlab helped at low noise levels, little effect at higher noise (image classification) — [arXiv 2206.01106](https://arxiv.org/pdf/2206.01106) (via search snippet; not read in full)
- GBDT training dynamics have been proposed for detecting noisy labels in tabular data — [arXiv 2210.11327](https://arxiv.org/pdf/2210.11327) (not read in full)

### Inferences
- Recipe if tried (no new dependency): from the cached OOF blend, compute per-row residual |y − ŷ| or for y>1 the
  binary self-confidence P(observed side); down-weight (not drop) the worst 5-10% with w = 0.3-0.5, refit only the
  fast baseline members (Ridge, SVR, kNN, logistic) inside each fold with `sample_weight` (OOF must be computed with
  inner folds to avoid leakage), keep the fine-tunes, score with cross-fit + bootstrap. Expected ≤ noise: kNN-smoothed
  targets (a denoising variant) and pseudo-labelling already gave no gain (brief), and the project's duplicate-title
  check found only 6 duplicate groups, so duplicate-conflict handling affects ~12 rows (negligible).
- Do not ship cleanlab in the repo (AGPL copyleft); the required logic (OOF probabilities → per-class thresholds →
  off-diagonal confident joint) is ~30 lines of numpy.

### Gaps
- No measured downstream gain of confident learning / reweighting for ordinal or regression targets at n ≈ 2,000 was found.
- Whether the course rule ("OSI licence allowing commercial use") accepts AGPL is a policy question for the user/course.

## Ordinal-specific classical models (mord, ordinal ridge, statsmodels OrderedModel)

### Takeaway
mord (BSD-3) provides all-threshold / immediate-threshold ordinal logistic models with an sklearn API; they are the
natural replacement for the multinomial-logistic expected-rating member. No source found quantifying gains over
multinomial logistic on embeddings; expect a near-copy of Ridge/logistic, i.e. tiny diversity.

### Cited Findings
- mord: collection of ordinal regression algorithms with an sklearn-compatible API; `LogisticAT` = all-threshold
  ordinal logistic with L2 parameter `alpha` (Rennie & Srebro, IJCAI 2005); latest release 0.7 — [mord reference](https://pythonhosted.org/mord/reference.html), [PyPI](https://pypi.org/project/mord)
- mord licence: 3-Clause BSD, copyright 2018 Fabian Pedregosa-Izquierdo — [LICENSE.txt](https://raw.githubusercontent.com/fabianp/mord/master/LICENSE.txt); maintenance: 92 commits, 10 open issues, CI badge points to travis-ci.org (likely stale) — [GitHub](https://github.com/fabianp/mord)
- Theory: Pedregosa et al. (2017) "On the consistency of ordinal regression methods" (cited by the mord repo) — [GitHub](https://github.com/fabianp/mord)

### Inferences
- Recipe: input = PCA-256..512 of the stacked embeddings (mord's L-BFGS on 4,600 dense dims × 2,494 rows also works but
  is slower) + TF-IDF SVD-100 + venue one-hot; `LogisticAT(alpha ∈ {0.1, 1, 10, 100})` tuned on inner folds; member
  score = linear predictor X·w (one monotone ranking, so no expected-rating step needed) or P(y>1) = σ(θ₁ − X·w)
  (same order). Seconds per fit on CPU. Because the score is one linear index, its order equals a linear model's
  order → correlation with Ridge likely > 0.95 (not measured). It may still be a slightly better *replacement* for
  multinomial logistic, whose 5 separate weight vectors overfit more with 2,494 rows.
- statsmodels `OrderedModel` (logit/probit cumulative link) is unregularised maximum likelihood — unsuitable for 4,600
  dims without PCA to ≤ ~50; adds nothing beyond `LogisticAT`. mord's age and the 1.9.x scikit-learn API should be
  checked (it may need vendoring of the ~200-line `threshold_based.py`).

### Gaps
- No found study comparing all-threshold ordinal logistic with multinomial logistic for ranking quality on text embeddings.

## Which candidate is most likely to be diverse

### Takeaway
Diversity ranking (inferred, not measured): TabICL ≈ TabPFN v2 (in-context transformer prior on low-dim PCA) >
CatBoost/GBM on embeddings (diverse but weak) > supervised-projection kNN > per-block GP/kernel ridge > mord
LogisticAT (≈ Ridge). Only the first two combine diversity with a learner that is competitive with linear probes on
frozen text embeddings; but the published evidence says their advantage is calibration and multi-class accuracy, not
binary decisions, so the expected blend gain is still within the 0.007 noise band.

### Cited Findings
- TabPFN v2.5 on PCA'd frozen embeddings: mean accuracy rank essentially tied with LR (3.27 vs 3.20), large NLL/ECE
  gains, binary-task win rate < 50% at all shot counts — [arXiv 2607.11007](https://arxiv.org/html/2607.11007)
- GBMs (XGBoost/LightGBM/CatBoost) appear among the baselines in that study, and in an embedding classification study
  GBRT (0.53) and kNN (0.53) trail LR (0.69) — [arXiv 2607.11007](https://arxiv.org/html/2607.11007), [arXiv 2510.05495](https://arxiv.org/html/2510.05495v1)

### Inferences
- Decision rule for the project: run at most one diversity probe — TabICL (if BSD-3 confirmed) or TabPFN v2 (if the
  attribution licence is accepted) — on PCA-32..96 features with a y>1 classifier head, report its OOF Spearman, AUC(y>1),
  correlation with the v3c blend and partial Spearman given v3c, and adopt only if the corrected gain is ≥ +0.005
  (the project's bar). The remaining candidates (mord, GP/MKL, PLS/NCA-kNN, CatBoost, cleaning) are cheap enough for
  the course report as "course methods tried" but should not be expected to move the score.

### Gaps
- No measured pairwise correlation between TabPFN/TabICL predictions and SVR/Ridge predictions on text embeddings was found in any source.
