# Noise ceiling and final-submission selection (CV vs. small public LB)

Notation used throughout: A = current main (v3c), B = challenger (e.g. v3c + bgel_f12). S(·) = competition score
(harmonic mean of Q and R) on a 298-row split. Δ = S_B − S_A. "Measured" = numbers given in the brief or computed
here from them. "Estimated" = derived under the assumptions stated next to the number.

## 1. How to estimate the label-noise ceiling and translate it into a ceiling for the DCG/recall-type score

### Takeaway
For a correlation metric, the classical noise ceiling is sqrt(reliability), where reliability = Var(E[Y|X]) / Var(Y).
Duplicate titles in train are natural test-retest pairs for the same input. Their correlation directly estimates the
title-level reliability. With single ratings, Spearman-Brown is only needed if you average k ratings. For the competition
score there is no closed form: simulate an oracle that knows E[Y|X] (or the latent true class), redraw labels from the
estimated rater-noise model, and score it with the real metric on 298-row subsets. The mean of that distribution is the
ceiling and its SD is the irreducible split noise.

### Cited Findings
- Noise ceiling definition: η* = sup_f Corr(f(X), Y) = sqrt( Var(E[Y|X]) / Var(Y) ), i.e. η* = sqrt(ρ), where ρ is the
  reliability. For any model, Corr(f(X), Y) ≤ η*, with equality for f*(X) = E[Y|X] — [himjl blog, "Estimating noise ceilings for the Pearson correlation coefficient"](https://himjl.github.io/blog/2026/04/20/spearman-brown/)
- Spearman-Brown prophecy: ρ_k = kρ / (1 + (k−1)ρ). From a split-half correlation r: η* = sqrt( 2r / (1 + r) ). Averaging
  over B random splits gives η̂* = (1/B) Σ_b sqrt( 2 r̂_b / (1 + r̂_b) ) — [himjl blog](https://himjl.github.io/blog/2026/04/20/spearman-brown/)
- Caveats from the same source: the estimator is biased in finite samples (sample correlation, Spearman-Brown and the square
  root are all nonlinear). It is unstable when split-half r is near 0 or negative, and it assumes equal numbers of repeats
  per item (a heuristic otherwise). A correlation ceiling says nothing about absolute error or other metrics — [himjl blog](https://himjl.github.io/blog/2026/04/20/spearman-brown/)
- Debate on interpretation: a preprint argues that split-half reliability is the maximum *explained variance* of a perfect
  model, not the maximum *correlation*. Misreading it gives artificially low ceilings and makes models look closer to the
  ceiling than they are. A NeurIPS 2026 paper finds that existing noise-ceiling estimators often *underestimate* the true
  ceiling — [OSF preprint gjk45 (via Sciety)](https://sciety.org/articles/activity/10.31234/osf.io/gjk45_v2); [NeurIPS 2026 "Accuracy of Noise Ceiling Estimators for Brain Scores"](https://neurips.cc/virtual/2026/poster/154840) (only the search summaries were read, not the full papers)
- Bayes error from soft labels: Ishida et al. (ICLR 2023) estimate Bayes error as the mean over instances of the
  uncertainty in soft labels (binary case, model-free). They suggest some deep networks may already be at or near the Bayes
  error on benchmarks — [arXiv 2202.00395](https://arxiv.org/abs/2202.00395v2)
- Critique and fix: plugging the CIFAR-10H soft labels into that estimator gives an unreasonably high Bayes error. Even
  perfectly calibrated soft labels can give a badly wrong estimate. Isotonic calibration of soft labels gives a consistent
  estimator, provided the soft labels are correctly ordered — [Ushio, Ishida, Sugiyama, arXiv 2505.20761](https://arxiv.org/abs/2505.20761)

### Inferences
- **Title-level reliability from duplicates (no Spearman-Brown needed).** Two train rows with the same normalized title
  share the input X (title-only models cannot tell them apart). Let the pairs be (y_i1, y_i2), i = 1..m. Then
  r_dup = Corr(y_1, y_2) estimates Var(E[Y|X]) / Var(Y), assuming conditionally independent rating noise. The ceiling for
  any title-only model's Pearson correlation with Y is sqrt(r_dup). Use the Spearman version for ranking, and the
  polychoric or ICC(1) version for ordinal 1–5. Fisher-z CI: atanh(r) ± 1.96 / sqrt(m − 3). With a few dozen pairs the
  CI will be wide (e.g. m = 40 gives ±0.32 on the z scale). Report it as a range, not a point.
- **Assumptions and biases of the duplicate approach.**
  - (i) Duplicates are not a random sample. Repeated titles are often front matter, invited talks, "Preface" and similar.
    These may be easier (consistently rated 1, so r_dup is inflated) or may be genuinely different papers sharing a title
    (so r_dup is deflated). Stratify, or drop non-papers.
  - (ii) Venue and year may differ within a pair. A model that also uses venue/year can exceed the title-only ceiling.
    Compute r_dup for same-venue pairs separately, if there are enough.
  - (iii) A single rater, so this is *intra-rater* (test-retest) reliability. It is the right noise model, because the test
    labels come from the same rater.
- **Compare with the models.** The project's OOF blend has Spearman ≈ 0.665 (measured in the project). If sqrt(r_dup) is
  close to 0.67–0.70, the models are at the ceiling. If it is ≈ 0.85, there is headroom in principle, but the data suggest
  it is not reachable from title text.
- **Translating to the competition score (simulation recipe).**
  1. *Estimate a rater-noise model.* From the duplicate pairs, form the 5×5 joint table J of (y_1, y_2), symmetrized.
     Model J = Cᵀ diag(π) C, where C[t, y] = P(observed y | latent true class t) and π = latent class prior. Fit with EM:
     a Dawid–Skene style latent-class model with two "annotations" per item from the same rater, constrained so that C is
     diagonal-dominant (otherwise it is not identifiable). A simpler parametric alternative: latent continuous
     T ~ N(0, 1), observed y = ordinal cut of T + e with e ~ N(0, σ_e²) and cutpoints fit to the 1–5 marginal
     (903/514/438/367/272). Choose σ_e so that the implied Corr(y_1, y_2) matches r_dup.
  2. *Oracle policy.* For each simulated item, the oracle knows t (or T) but not the noisy y. It ranks by E[(y − 1)/4 | t]
     and selects items whose P(y > 1 | t) is above a cutoff. The cutoff is chosen to maximize the expected score, found by
     grid search on simulated data.
  3. *Score.* Draw y from C (or the ordinal model), take random 298-row subsets, and compute S with the competition
     metric. Repeat about 2,000 times. Report the mean (the ceiling) and the SD (irreducible split noise, even for the
     oracle).
  4. *Title-feasible ceiling.* Replace "oracle knows t" with "oracle knows E[Y|title]". Simulate a score s_i with
     Corr(s, y) = sqrt(r_dup) (Gaussian copula on the OOF score ranks), apply the same cutoff search, and score.
  5. *Sanity anchors.* Recompute the existing "perfect ordering" bound (project value 0.759) and "recommend all" (0.530)
     with the same code. The noise-ceiling score must lie between the current model (~0.66) and 0.759.
- **Cheaper complementary check: learning-curve extrapolation.** Fit cross-fit score (or Spearman) at 40/60/80/100% of
  train with a saturating curve a − b·n^(−c). If the fitted asymptote a is within about 0.005 of the current score, more
  data or capacity with the same features will not help. This is my own suggestion; no source was retrieved for it.
- **Soft-label Bayes-error estimators (Ishida) need several labels per item.** They only apply to the duplicate subset, and
  per the Ushio critique they are fragile without calibration. Treat any such number as a rough check only.

### Gaps
- No source was found that derives a closed-form ceiling for DCG-like or harmonic-mean metrics under label noise.
  Simulation is the only route I found.
- I did not retrieve Lage-Castellanos et al. (2019) or other neuroscience noise-ceiling method papers in full.
  The interpretive debate (variance-explained vs. correlation ceiling) is noted only from search summaries.
- The number of duplicate pairs in train was not available to me. If fewer than about 30, the ceiling estimate's CI will be
  too wide to support a conclusion beyond "plausibly at the ceiling".

## 2. Variance of the difference between two highly correlated submissions on a 298-row split; posterior that B beats A on private

### Takeaway
For paired submissions, Var(Δ) = σ_A² + σ_B² − 2ρ_AB·σ_A·σ_B. Only rows where the two submissions differ (about 20
selection flips out of 596, plus small order changes) contribute, so SD(Δ) on 298 rows is about 0.003–0.008, not 0.02.
Combining the CV difference (+0.0017, SE ≈ 0.0016) with the public difference (+0.0011) gives P(B's *expected* score > A's)
of about 0.73–0.87, depending on the skeptical prior. But P(B actually scores higher on *this* private split) is only about
0.53–0.65, because the private split's own paired noise dominates such a small true gain. (Measured inputs; probabilities
estimated under the stated normal assumptions.)

### Cited Findings
- Kaggle's public/private split creates differences through the random split itself. Roelofs et al. use a null model in
  which a submission's per-example mistakes are fixed and the test set is randomly re-split into public/private parts of
  the actual sizes. The p-value is the probability of a public-private gap at least as large as observed — [Roelofs et al., NeurIPS 2019 (full text)](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/NeurIPS/2019/a_metaanalysis_of_overfitting_in_machine_learning__682ee801.txt)
- The same paper notes that correlated submissions (e.g. from shared libraries) explain jumps in the p-value curves, and
  that the idealized null treats every submission as independent — [Roelofs et al. 2019](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/NeurIPS/2019/a_metaanalysis_of_overfitting_in_machine_learning__682ee801.txt)
- The Nadeau–Bengio-type correction (CV estimate of a difference): the variance of the mean difference over n resamples is
  (1/n + n_test/n_train)·σ̂², not σ̂²/n — [correctR vignette (CRAN)](https://cran.r-project.org/web/packages/correctR/vignettes/correctR.html)

### Inferences
- **Paired SD formula.** SD(Δ) = sqrt(σ_A² + σ_B² − 2ρσ_Aσ_B). With σ_A ≈ σ_B ≈ 0.02 (the brief's public SD),
  SD(Δ) = 0.02·sqrt(2(1 − ρ)). Here ρ is the correlation of the two *split scores* across random splits, not the Spearman
  of priorities. ρ = 0.95 gives 0.0063; ρ = 0.98 gives 0.0040. Estimate ρ empirically (below) rather than assume it.
- **Back-of-envelope from the differing rows (my estimate).** About 20 differing selections over 596 test rows means about
  10 per 298-row split. Each flip moves R by about ±1/P, with P ≈ 190 positives in a split. If the flipped items are
  boundary items with p(y > 1) ≈ 0.5, then SD(ΔR) ≈ sqrt(10 × 0.25)/190 ≈ 0.008. The score's sensitivity to R is
  ∂S/∂R = 2Q²/(Q + R)² ≈ 0.33 at Q = 0.556, R = 0.81, so the R channel contributes SD(ΔS) ≈ 0.003. The Q channel (order
  shifts, plus the gain of the flipped items placed at the bottom of the list) adds a similar amount. Total ≈ 0.004–0.006.
- **How to compute SD(Δ) properly from the project's own OOF predictions (recommended).**
  1. Take OOF priorities for A and B on all 2,494 train rows, with each fold's cutoff fixed as in cross-fit.
  2. Repeat 2,000 times: draw a 298-row subset (without replacement, matching the private split; optionally stratify to the
     test venue mix, i.e. no iclp). Compute S_A, S_B and Δ on the subset with the competition metric (ties by id as text).
  3. SD(Δ_298) = SD of the Δ draws. Also report ρ = Corr(S_A, S_B) and P(Δ > 0).
  4. Variant: re-tune the cutoff inside each draw on the remaining rows. This adds cutoff noise, which is the realistic case.
  5. Check: rows where A and B select the same item at about the same rank contribute ~0 to Δ. Restricting the bootstrap to
     differing rows gives the same Δ distribution faster, but only if Q's position weights are kept from the full list.
     Simplest is to bootstrap full subsets.
- **Combining CV and public evidence (normal-normal model).**
  - Let μ = the true expected difference E[Δ] on the test distribution.
  - Evidence 1 (CV): d_cv = +0.0017, se_cv = 0.0017/1.08 ≈ 0.0016 (from the corrected resampled t-test).
  - Evidence 2 (public): d_pub = +0.0011 (0.67252 − 0.67141), se_pub = SD(Δ_298).
  - Optional skeptical prior μ ~ N(0, τ²) for selection optimism: B was picked among many tried candidates, and the
    project's greedy-ensemble check showed ≈ +0.004 selection optimism.
  - Posterior precision w = 1/se_cv² + 1/se_pub² + 1/τ². Posterior mean m = (d_cv/se_cv² + d_pub/se_pub²)/w. Posterior SD
    s = 1/sqrt(w).
  - P(μ > 0) = Φ(m/s).
  - The private split adds its own noise: P(Δ_priv > 0) = Φ( m / sqrt(s² + SD(Δ_298)²) ).
  - Results (my computation):

    | SD(Δ_298) | prior τ | post. mean | post. SD | P(μ>0) | P(Δ_priv>0) |
    | --- | --- | ---: | ---: | ---: | ---: |
    | 0.004 | flat | 0.0016 | 0.0015 | 0.87 | 0.65 |
    | 0.006 | flat | 0.0017 | 0.0015 | 0.86 | 0.61 |
    | 0.006 | 0.002 | 0.0011 | 0.0012 | 0.81 | 0.57 |
    | 0.006 | 0.001 | 0.0005 | 0.0008 | 0.73 | 0.53 |
    | 0.008 | 0.002 | 0.0011 | 0.0012 | 0.81 | 0.55 |

  - Reading: the public difference barely moves the posterior. Its precision is about 1/14 of the CV precision when
    SD(Δ_298) = 0.006. The decision is essentially "do you believe the CV gain?", and even if you do, the chance of
    actually scoring higher on the private split is roughly 55–65%. The expected gain is about +0.001.
- **Assumptions to flag.**
  - Normality of Δ.
  - Public and private splits are independent random halves of test. This is true per Kaggle's design, but they share the
    test distribution, which differs from train: no iclp in test.
  - CV and public errors are independent.
  - se_cv from only 15 correlated fold values. Its uncertainty is not propagated; a Student-t would make the tails heavier.
  - The public score was looked at (one look per candidate), so it is a mildly adaptive estimate.

### Gaps
- I found no published formula for the variance of a harmonic-mean-of-DCG-and-recall difference. The delta-method sketch
  above is my own and should be replaced by the OOF bootstrap.
- The actual SD(Δ_298) for v3c vs. v3c + bgel_f12 must be computed from the project's OOF files. All table rows are
  conditional on its value.

## 3. Evidence on public-vs-private shake-up, "trust your CV", and adaptive overfitting

### Takeaway
Large-scale evidence (Roelofs et al., 120 Kaggle competitions) shows little adaptive overfitting to public leaderboards.
Public-private gaps are mostly random-split noise, and the largest anomalies occur with very small test sets (100–209
private rows) or non-i.i.d. splits. With a 298-row public split, the public LB is a noisy, weakly informative signal. It
should be weighted by its precision, which is far below that of a 2,494-row CV. The Ladder line of work formalizes why
small holdouts with repeated queries are fragile.

### Cited Findings
- Roelofs et al. surveyed 120 Kaggle competitions. In the 34 accuracy competitions with ≥ 1,000 submissions, mean
  public-private accuracy differences between −2% and +2% are "approximately symmetric and centered at zero". There are
  "little to no signs of adaptive overfitting", and "it is easier to make genuine progress on the data distribution in
  these competitions than to substantially overfit" — [Roelofs et al. 2019 full text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/NeurIPS/2019/a_metaanalysis_of_overfitting_in_machine_learning__682ee801.txt); [NeurIPS page](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning)
- Outliers had pathologies: a test set from only 7 subjects, a public test set of 90, and private test sets of 209 and 100.
  "Very small (effective) test sets make it easier to reconstruct the public / private split (and then to overfit)." The
  authors suggest about 10,000 examples as a reasonable minimum test size to protect against adaptive overfitting — [Roelofs et al. 2019](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/NeurIPS/2019/a_metaanalysis_of_overfitting_in_machine_learning__682ee801.txt)
- For non-accuracy metrics (AUC, MAP@K, log loss), without per-example data "it is difficult to attribute this to
  overfitting vs. random noise" — [Roelofs et al. 2019](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/NeurIPS/2019/a_metaanalysis_of_overfitting_in_machine_learning__682ee801.txt)
- Blum & Hardt (ICML 2015) define "leaderboard accuracy" and propose the Ladder mechanism, which only reports a new score
  if it improves by more than a threshold. It has provable guarantees against adaptive overfitting — [PMLR v37 blum15](https://proceedings.mlr.press/v37/blum15.html); [arXiv 1502.04585](https://www.arxiv.org/abs/1502.04585)
- Follow-up: the Ladder can still overfit with small samples. LadderBoot releases a bootstrapped estimate instead — [arXiv 1607.00091](https://arxiv.org/pdf/1607.00091)
- Hardt's "Shaky Ladder" (2017) improves leaderboard error and argues that a faithful algorithm cannot beat roughly
  n^(−1/3) error — [arXiv 1706.02733](https://arxiv.org/pdf/1706.02733)
- Practitioner view: "Trust CV" applies when the public split is small and noisy (the public LB can often be ignored).
  "Trust LB" applies when train-test domain shift makes CV unreliable — [Sakata slide deck (Japanese; paraphrased via search summary)](https://speakerdeck.com/rsakata/shake-upwoke-xue-suru)
- Shake-ups are largest when competitors' scores are crowded together, so small changes reorder ranks — [Benhamou lecture slides](https://www.lamsade.dauphine.fr/~ebenhamou/Becoming_a_Kaggle_Master/static/slides/lec-3.pdf) (search summary). The secondary sources conflict on whether public standings usually hold. Roelofs et al. is the primary large-scale evidence and supports "mostly hold, with gaps ≈ noise".
- Hedging advice: choose one final submission by public LB and one by local validation — [DataCamp course (search summary)](https://campus.datacamp.com/courses/winning-a-kaggle-competition-in-python/kaggle-competitions-process?ex=8)

### Inferences
- **Weighting rule.** Treat the public LB as one more noisy measurement, with precision 1/SD(Δ_298)² for *paired* differences
  (section 2). Do not use 1/0.02²; that is the marginal SD and too pessimistic. Do not treat it as a ground-truth tie-breaker.
  For this project, CV precision is roughly 10–25× the public precision for a paired difference.
- **Agreement vs. disagreement.**
  - When public and CV agree in sign (as for v1 < v2 < v3a < v3c and for v3c + bgel_f12), it is mildly confirmatory but
    adds little information.
  - When they disagree (e.g. the no-iclp baseline: better on matching CV rows, 0.66533 public vs 0.67141), the disagreement
    is within about 1–1.5 paired SD of public noise. On its own it is not evidence against the CV, unless the CV setup is
    suspect (domain shift).
  - Here the relevant shift is the missing iclp venue in test. The non-iclp CV evaluation is the "trust LB"-style
    correction done the right way: by reweighting validation, not by consulting the public score.
- **Adaptivity budget.** With a handful of public looks (not hundreds), Ladder-type adaptive-overfitting risk is negligible.
  The bigger risk is *selection* optimism from trying about 35+ variants on the same CV folds. A skeptical prior (τ) or
  nested selection handles it (section 2).

### Gaps
- No Kaggle-scale study was found that is specific to ranking/DCG metrics or to test sets of about 300 rows. Roelofs's
  accuracy analysis has no competition this small among its main 34.
- The Sakata deck and practitioner posts were read only via search summaries.

## 4. If two final submissions are allowed: correlated pair or diverse pair?

### Takeaway
With max-of-two scoring, the expected gain from the second pick is E[max(S_A, S_B)] − μ_A = θ·g(δ/θ), where
g(a) = φ(a) − a·Φ(−a), δ = μ_A − μ_B ≥ 0 is the expected deficit of the second pick, and θ = SD(S_A − S_B) on the private
split. The gain grows with θ (diversity) and shrinks with δ (worse expected score). A slightly worse but *less correlated*
second submission can beat a near-copy of the best one. Choose the second submission by maximizing θ·g(δ/θ), computed from
the OOF bootstrap.

### Cited Findings
- Clark (1961), "The Greatest of a Finite Set of Random Variables", Operations Research 9(2):145–162, gives formulas for the
  moments of the maximum of two (correlated) normal variables — [IDEAS/RePEc](https://ideas.repec.org/a/inm/oropre/v9y1961i2p145-162.html)
- A derivation via max(X, Y) = ½(X + Y + |X − Y|) together with the expected absolute value of a normal — [Abrahamsen & Hjort note, Univ. Oslo](https://www.mn.uio.no/math/english/research/projects/focustat/publications_2/abrahamsen_hjort3.pdf)
- Kaggle usually lets teams select two submissions. The better private score of the two counts, and if none are selected
  the two best public submissions are used — [DataCamp course](https://campus.datacamp.com/courses/winning-a-kaggle-competition-in-python/modeling?ex=12) (search summary)
- Practitioner advice: pick models from different model classes so that both picks do not fail together — [W&B report](https://wandb.ai/lavanyashukla/kaggle-feature-encoding/reports/How-I-Made-It-To-The-Kaggle-Leaderboard--Vmlldzo2NzQyNQ) (search summary). The second pick acts as a hedge — [DrivenData forum](https://community.drivendata.org/t/setting-final-submissions/5150) (search summary)
- Roelofs et al. do not analyse the two-submission selection — [Roelofs et al. 2019](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/NeurIPS/2019/a_metaanalysis_of_overfitting_in_machine_learning__682ee801.txt)

### Inferences
- **Derivation (my algebra, consistent with the Abrahamsen–Hjort identity).**
  - Let D = S_A − S_B ~ N(δ, θ²) and α = δ/θ. Then E|D| = 2θφ(α) + δ(1 − 2Φ(−α)).
  - So E[max] = μ_A + θφ(α) − δΦ(−α) = μ_A + θ·g(α).
  - This matches the usual form μ₁Φ(α) + μ₂Φ(−α) + θφ(α).
- **Illustrative numbers (my computation).**

  | δ (deficit of 2nd pick) | θ (SD of private diff) | expected gain of max over A |
  | ---: | ---: | ---: |
  | 0 | 0.004 | +0.0016 |
  | 0 | 0.006 | +0.0024 |
  | 0.0017 | 0.006 | +0.0016 |
  | 0.0086 (≈ v1 vs v3c CV gap) | 0.010 | +0.0011 |
  | 0.0086 | 0.015 | +0.0026 |
  | 0.0086 | 0.020 | +0.0044 |
  | 0.020 | 0.015 | +0.0006 |

- **Interpretation.**
  - Two near-identical candidates (θ ≈ 0.004–0.006) buy about +0.002 in expectation.
  - A genuinely different, slightly worse model can buy as much or more, *if* its private-split difference SD is large
    (θ ≥ 0.015).
  - Because θ is measurable from OOF (SD of S_A − S_B over 298-row draws), this choice is computable, not a matter of taste.
- **Procedure.**
  - For each candidate B_j, estimate δ_j = d_cv(A − B_j) (shrunk as in section 2) and θ_j = SD(Δ_298) from the OOF
    bootstrap.
  - Compute gain_j = θ_j·g(δ_j/θ_j) and pick the argmax.
  - Better, skip the normal approximation: estimate E[max(S_A, S_Bj)] − E[S_A] directly as the mean over the 2,000
    bootstrap draws of max(S_A, S_Bj) − S_A, then subtract δ-shrinkage for selection optimism.
- **Caveat.** The OOF bootstrap measures split-sampling diversity on train-distribution rows. Model-specific
  generalization risk (e.g. a candidate that benefits from the iclp domain) is a separate term. Prefer the non-iclp-
  reweighted bootstrap. If only one final submission counts, diversity is irrelevant: pick the highest posterior mean.

### Gaps
- No peer-reviewed treatment of "choose k of n correlated submissions to maximize expected max on a hidden split" was found.
  The formula above is the standard Clark result applied by me. Clark's paper itself was not read in full; the formula was
  re-derived via the cited identity.
- The course's own rule on selecting two final submissions is unknown (stated as unknown in the brief).

## 5. Corrected resampled t-test and Bayesian correlated t-test for 3 fold-seeds × 5 folds; choice of ROPE

### Takeaway
With r = 3 repetitions × k = 5 folds of paired per-fold differences x_ij, use
t = x̄ / sqrt( (1/(k·r) + n_test/n_train)·σ̂² ) with n_test/n_train = 1/4 for 5-fold CV and df = k·r − 1 = 14 (Nadeau–Bengio /
Bouckaert–Frank). The Bayesian correlated t-test gives the same Student posterior, St(df = n−1, x̄, (1/n + ρ/(1−ρ))σ̂²) with
ρ = n_test/n_total = 1/5. It then reports P(left), P(ROPE), P(right). The brief's t = 1.08 corresponds to x̄ = 0.0017,
SE ≈ 0.0016. With a ROPE of ±0.002 that gives about P(B worse) 0.02, P(equivalent) 0.56, P(B better) 0.43, i.e.
"practically equivalent or slightly better, almost surely not worse".

### Cited Findings
- Resampled t-test (Nadeau & Bengio 2003): t = (1/n Σ x_j) / sqrt( (1/n + n₂/n₁)·σ² ), where n = number of resamples
  ("n is not sample size"), n₁ = training size, n₂ = test size, σ² = the usual paired t-test variance. k-fold version:
  replace n₂/n₁ with ρ/(1 − ρ) and ρ = 1/k (Nadeau & Bengio showed no unbiased estimator of the correlation exists, so 1/k is
  an approximation) — [correctR vignette, CRAN](https://cran.r-project.org/web/packages/correctR/vignettes/correctR.html)
- Repeated k-fold (Bouckaert & Frank 2004): t = ( (1/(k·r)) Σ_i Σ_j x_ij ) / sqrt( (1/(k·r) + n₂/n₁)·σ² ) — [correctR vignette](https://cran.r-project.org/web/packages/correctR/vignettes/correctR.html). Implementations exist in R (`correctR`) and Python (`correctipy`) — [correctipy GitHub](https://github.com/hendersontrent/correctipy)
- Bayesian correlated t-test (Corani & Benavoli 2015, tutorial in Benavoli et al. JMLR 2017):
  - Generative model: x = 1μ + v, v ~ MVN(0, Σ) with Σ_ii = σ², Σ_ij = ρσ².
  - ρ is not identifiable (its maximum-likelihood estimate is 0 regardless of the data), so the test adopts the heuristic
    ρ = n_te/n_tot from Nadeau & Bengio.
  - Under the matching Normal-Gamma prior, the posterior is p(μ | x) = St(μ; n − 1, x̄, (1/n + ρ/(1 − ρ))·σ̂²), with
    σ̂² = Σ(x_i − x̄)²/(n − 1).
  - Worked example in the paper: 10 runs × 10 folds, n = 100, ρ = 1/10 —
    [Benavoli, Corani, Demšar, Zaffalon, JMLR 18 (2017)](https://www.jmlr.org/papers/v18/16-305.html)
- ROPE: "two classifiers whose mean difference of accuracies is less than 1% are practically equivalent", so the ROPE is
  [−0.01, 0.01]. The posterior is integrated over (−∞, −r), [−r, r] and (r, ∞) — [Benavoli et al. 2017](https://www.jmlr.org/papers/v18/16-305.html). The R `scmamp::bCorrelatedTtest` defaults to rho = 0 (no correction) and a ROPE of ±0.01, and recommends setting rho = test size / total size — [scmamp docs](https://rdrr.io/github/b0rxa/scmamp/man/bCorrelatedTtest.html)

### Inferences
- **Applying to 3 × 5 (my computation from the brief's numbers).**
  - x_ij = S_B − S_A on fold j of fold-seed i, each scored with that fold's cross-fit cutoff. Use the same fold assignment
    for A and B.
  - n = 15, ρ = 1/5 (so ρ/(1 − ρ) = 0.25 = n_test/n_train), df = 14.
  - From t = 1.08 and x̄ = 0.0017: SE ≈ 0.00157, which implies σ̂ ≈ 0.0028 per fold.
  - One-sided p ≈ 0.15.
  - Bayesian with ROPE ±0.002: P(left) ≈ 0.02, P(ROPE) ≈ 0.56, P(right) ≈ 0.43.
  - With ROPE ±0.0025: 0.01 / 0.68 / 0.31.
  - With ROPE ±0.005 (the project's own "+0.005 bar"): P(ROPE) ≈ 0.97, P(right) ≈ 0.03, i.e. decisively "practically
    equivalent".
- **Caveats.**
  - (i) The three fold-seeds re-split the *same* 2,494 rows. The 1/(k·r) term shrinks with r, but the n₂/n₁ term does not.
    The correction therefore stops more repeats from manufacturing significance, which is the point.
  - (ii) The per-fold scores here are not per-fold accuracies but harmonic-mean metrics on about 499-row folds (the brief's
    scores are averaged over 298-row subsets). The test is still valid for the mean difference, but ρ = 1/k remains a
    heuristic.
  - (iii) If the candidate was chosen after looking at these same folds, the test is optimistic. Use a skeptical prior or
    confirm on a fresh fold-seed.
- **ROPE choice for this task (recommendation).** Anchor the ROPE to what can change the decision on one 298-row private
  split. A difference smaller than about ½·SD(Δ_298) (≈ 0.002–0.003) is not practically distinguishable. A difference
  smaller than the project's empirical cutoff-noise level (control "shift" variants reached +0.0024) is not credible. So
  ROPE = ±0.0025 is a defensible default; use ±0.005 for "worth switching the main submission". Declare it before running
  the test.
- **End-to-end decision procedure.**
  1. Compute the noise ceiling (section 1). If the current model is within about 0.005 of the title-feasible ceiling, stop
     searching for model improvements.
  2. For each candidate, compute the 15 paired fold differences. Run the corrected / Bayesian correlated t-test with the
     pre-declared ROPE.
  3. Compute SD(Δ_298) by OOF bootstrap (non-iclp-weighted). Combine CV and public differences with the normal-normal
     update and a skeptical prior τ ≈ 0.001–0.002 (section 2).
  4. One final submission: switch only if P(right of ROPE) > 0.95 (or posterior mean > ROPE). Otherwise keep the incumbent:
     ties go to the simpler, already-validated, reproducible model.
  5. Two final submissions: keep the incumbent and add the candidate with the largest bootstrap E[max] − E[S_A] (section 4),
     not automatically the best-CV runner-up.

### Gaps
- The degrees of freedom for the repeated-k-fold corrected test are not stated in the retrieved vignette. df = k·r − 1 is
  the convention in Bouckaert & Frank and in the Bayesian posterior (n − 1), but I did not verify it in the original 2004
  paper.
- The original Nadeau & Bengio (2003) and Bouckaert & Frank (2004) papers were not read directly. Formulas were taken from
  the correctR vignette and cross-checked against the Benavoli et al. full text (which matches for the k-fold case).
- The posterior probabilities above use the Student-t posterior with the brief's rounded numbers (x̄ = 0.0017, t = 1.08).
  Recompute from the actual 15 fold differences.
