# Metric-aware selection and cutoff rules for Score = HM(position-weighted average gain Q, recall R)

Scope: decision-theoretic ways to turn calibrated per-paper predictions into (a) the selected set (priority > 0) and (b) the order, so that the *expected* competition score is as high as possible, plus ways to make the cutoff robust on 298-row splits. Researched 2026-11-24. Nothing here was run on project data; every number about this project is either copied from `CLAUDE.md` or is a back-of-envelope computation, marked as such.

Exact metric, from `src/reading_priority/metric.py` (read-only check): `Q = sum_r w_r g_(r) / sum_r w_r` with `w_r = 1/log2(r+1)`, `g = (y-1)/4`, over the k selected rows of one split; `R = |selected and y>1| / |y>1 in split|`; `Score = 2QR/(Q+R)`. Q is a **weighted average** over the selected list, so its normalizer `W_k = sum_{r<=k} w_r` grows with k. The current cutoff (`baseline.best_cutoff`) already maximizes the mean score over 100 random 298-row subsets of the other folds' OOF rows, on a grid of 71 quantiles (0–70%) of the score. So it is an empirical-utility (EUM/PU) threshold that already accounts for the split size.

---

## Q1. What does the literature say about optimal decision rules for non-decomposable (F-measure-style) metrics, and how does it carry over to HM(Q, R)?

### Takeaway
There are two established ways to do it. (1) EUM/PU: learn a score, then pick the threshold that maximizes the empirical metric on validation data (what we do now). (2) DTA/ETU: learn calibrated probabilities, then pick the prediction that maximizes the *expected* metric on the actual test set. For F-like metrics the optimal rule in both is a threshold on P(y=1|x), and the two are asymptotically equivalent. DTA tends to win for rare classes, small test sets and domain shift. EUM is more robust to a misspecified probability model, and calibration narrows that gap. For our metric, the same structure gives a closed-form marginal rule (derived below; my extrapolation, not from the literature).

### Cited Findings
- Ye, Chai, Lee & Chieu (ICML 2012) compare EUM ("learns a classifier having optimal performance on training data") with the decision-theoretic approach ("learns a probabilistic model and then predicts labels with maximum expected F-measure"). They find the two "asymptotically equivalent given large training and test sets" with accurate models. — [arXiv 1206.4625](https://arxiv.org/abs/1206.4625)
- In the same paper: "EUM seems more robust against model misspecification, but given a good model, DTA seems better for handling rare classes on small datasets and a common scenario of domain adaptation." — [Ye et al. PDF](https://arxiv.org/pdf/1206.4625)
- Ye et al. also show "thresholding the true conditional distribution on a large i.i.d. test set can perform as well as the best instance classifier, justifying the popular hybrid approach of learning a conditional distribution followed by learning a threshold". They give an O(n^2) algorithm for the expected-F-optimal prediction under label independence ("tens of thousand instances within seconds"). — [Ye et al. PDF](https://arxiv.org/pdf/1206.4625)
- Earlier history, as Ye et al. summarize it: Lewis (1995) showed that, under independence, the optimal prediction never ranks a negative's probability above a positive's (so the optimal set is top-k by probability). Chai (2005) gave an O(n^3) algorithm, and Jansche (2007) independently solved it in O(n^4). — [Ye et al. PDF](https://arxiv.org/pdf/1206.4625)
- "Nan et al. 2012" in the brief is the same ICML 2012 paper (first author Nan Ye; the dblp key is `NanCLC12`). — [dblp](https://dblp.dagstuhl.de/rec/conf/icml/NanCLC12.html)
- Jansche (ACL 2007): maximum-expected-F decoding is polynomial-time under assumptions on the model, and "the number of hypotheses whose expected F-score needs to be evaluated is linear in the sequence length". — [ACL Anthology P07-1093](https://aclanthology.org/P07-1093/)
- Dembczyński, Waegeman, Cheng & Hüllermeier (NeurIPS 2011): the General F-measure Maximizer (GFM) is exact without assuming independence. It needs only m^2+1 parameters of the joint label distribution and runs in O(m^2)–O(m^3). — [NeurIPS 2011](https://papers.nips.cc/paper/4389-an-exact-algorithm-for-f-measure-maximization); [Waegeman et al., "On the Bayes-optimality of F-measure maximizers"](https://arxiv.org/pdf/1310.4849)
- Ye et al. report that Dembczyński et al. found independence "can lead to bad performance in the worst case, but on the practical datasets used in their experiments, methods assuming the independence assumption are at least as good as those not assuming independence." — [Ye et al. PDF](https://arxiv.org/pdf/1206.4625)
- Lipton, Elkan & Narayanaswamy: for calibrated probabilities, the F1-optimal rule predicts positive iff p ≥ F1*/2 ("the optimal threshold in the calibrated case is half the maximum F1"). For an uninformative classifier, F1-optimal thresholding predicts everything positive. — [arXiv 1402.1892](https://ar5iv.arxiv.org/html/1402.1892)
- Koyejo, Natarajan, Ravikumar & Dhillon (NeurIPS 2014): for metrics that are ratios of linear combinations of TP/FP/TN/FN (accuracy, AM, F, Jaccard), the optimal classifier is a metric-dependent threshold on P(y=1|x). Plug-in probability estimation plus threshold selection is consistent. — [NeurIPS 2014 abstract](https://papers.neurips.cc/paper_files/paper/2014/hash/98053046e0dce5c7d946c67b96a85e18-Abstract.html)
- Narasimhan, Vaish & Agarwal (NeurIPS 2014): plug-in (estimate the class probability, then tune the threshold) is consistent for any non-decomposable measure that is a continuous function of TPR and TNR whose Bayes-optimal classifier is a thresholded class probability. On continuous distributions this covers any continuous monotone function of TPR and TNR. These are the first such results for the F-measure. — [NeurIPS 2014 paper](https://proceedings.nips.cc/paper_files/paper/2014/file/32b30a250abd6331e03a2a1f16466346-Paper.pdf)
- Dembczyński, Kotłowski, Koyejo & Natarajan (ICML 2017) rename EUM/DTA as Population Utility (PU) and Expected Test Utility (ETU). ETU "optimizes the expected prediction error over test sets of a pre-defined size". The distinction "is irrelevant when the metric is a linear function of the confusion matrix". — [PMLR v70](http://proceedings.mlr.press/v70/dembczynski17a/dembczynski17a.pdf)
- More from Dembczyński et al. 2017: PU and ETU are asymptotically equivalent for "p-Lipschitz" metrics. The authors give lower bounds on the PU–ETU gap for finite test sets, "highlighting the difference between PU and ETU consistent classifiers with small test sets". A zeroth-order Taylor approximation of ETU has "effectively linear complexity" with error ≤ A/(2n). And "ETU may be more sensitive [to model misspecification] than PU, but this may be alleviated by properly calibrating the estimated probabilities." — [PMLR v70](http://proceedings.mlr.press/v70/dembczynski17a/dembczynski17a.pdf)
- In practice, from the same paper: with a fixed score η̂(x), "the best we can hope for is to choose the optimal threshold on η̂(x) (for PU) or choose the optimal number of test set observations k to be classified as positive after sorting them according to η̂(x) (for ETU)". The PU threshold chosen on a validation sample is O(1/√n)-close to the best threshold in the class. — [PMLR v70](http://proceedings.mlr.press/v70/dembczynski17a/dembczynski17a.pdf)

### Inferences
- **Mapping to our metric (my extrapolation).** Our Score is not a function of the confusion matrix. Q depends on the order and the gains, so the threshold-optimality theorems above do not apply directly. Still, the decision splits the same way: the order affects only Q, and the set affects Q and R. A first-order marginal analysis gives a Lipton-style rule:
  - Adding paper j at the bottom (position k+1) changes Q by ≈ (w_{k+1}/W_{k+1})·(g_j − Q) and R by 1[y_j>1]/|P|, where |P| is the number of y>1 papers in the split.
  - With ∂S/∂Q = 2R²/(Q+R)² and ∂S/∂R = 2Q²/(Q+R)², taking expectations gives: include j iff **E[g_j] + c·P(y_j>1) ≥ Q\***, with **c = (Q/R)² · W_k / (w_k·|P|)**.
  - Plugging in the project's numbers (Q 0.557, R 0.812, n = 298, |P| ≈ 190, k ≈ 179 at 60% selected) gives W_k ≈ 32.2, w_k ≈ 0.133 and **c ≈ 0.60** (0.55–0.69 for 55–70% selected). This is my own computation, not measured.
  - So the marginal paper should be judged on expected gain plus about 0.6 × its probability of being "worth reading". In rating units, a sure rating-2 paper (g = 0.25, p = 1, key 0.85) beats a 50/50 rating-1/rating-3 paper (g = 0.25, p = 0.5, key 0.55) that has the same expected rating. Recall pays for any y>1 paper equally.
  - This is the analogue of Lipton's "threshold = F*/2". It is self-consistent: Q\* and R\* are the optimal values themselves.
- **Important consequence (my inference).** If the predictive distribution is a function of *one* calibrated blend score s, then E[g|s] and P(y>1|s) are both monotone in s. The key E[g] + c·P(y>1) is then also monotone in s, so the optimal set is still "top-k by s". The only decision left is k, which is what we already tune. Changing the *shape* of the rule can only matter when E[g] and P(y>1) come from different information, i.e. a second dimension per paper.
- Asymptotic PU/ETU equivalence and our flat score curve (60–72% selected) both suggest that switching from EUM to DTA/ETU will move the CV score by at most a few thousandths, inside the 0.007 CV SD. The plausible upside is robustness to the test distribution (no iclp in test) rather than a mean gain.

### Gaps
- I found no paper that treats a harmonic mean of a position-weighted average gain and recall. The marginal rule above is my derivation and has not been validated.
- I could not retrieve the full text of Waegeman et al. (JMLR 2014) or the experimental tables of Dembczyński et al. 2017, so the size of the PU–ETU gap at n ≈ 300 is not quantified here.

---

## Q2. Can the expected-score-optimal set and order be computed or approximated (e.g., Monte Carlo label sampling, choosing k by mean sampled score)? Is there literature on expected-utility-optimal top-k or truncation for NDCG/F-like metrics?

### Takeaway
Yes. "Sort by a key, then choose k to maximize the expected metric under the predictive distribution" is the standard ETU/DTA procedure for F-like metrics, with exact O(n^2) algorithms under independence. Monte Carlo is the generic fallback when the metric has no closed-form expectation, as in Nowozin's expected-IoU work. IR "ranked-list truncation" methods (score-distributional thresholding, BiCut, Choppy) solve the same "where to cut" problem. But they learn from many queries, while we have a single list, so only the parametric score-distribution variant carries over.

### Cited Findings
- ETU in practice: "choose the optimal number of test set observations k to be classified as positive after sorting them according to η̂(x)". — [Dembczyński et al. 2017](http://proceedings.mlr.press/v70/dembczynski17a/dembczynski17a.pdf)
- Exact expected-F under independence in O(n^2) — [Ye et al. 2012](https://arxiv.org/pdf/1206.4625); in O(n^3)/O(n^4) by Chai and Jansche — [Jansche 2007](https://aclanthology.org/P07-1093/)
- Lipton et al. state that, when maximizing expected F1 over a batch with a probabilistic classifier, "the stopping threshold equals the maximum of E[F1/2]" (their Theorem 2). — [arXiv 1402.1892](https://ar5iv.arxiv.org/html/1402.1892)
- Nowozin (CVPR 2014) applies Bayesian decision theory to the non-decomposable IoU metric. Exact optimization is a hard combinatorial problem, so he uses a statistical approximation plus parametric linear programming. The result beats maximum-posterior-marginal decisions on three benchmarks. — [Nowozin 2014](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/nowozin2014intersectionoverunion.pdf)
- Later work reports that Nowozin-style expected-IoU decisions *hurt* mIoU when the network probabilities were miscalibrated. — [search summary of follow-ups incl. Ahmed et al. ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/papers/Ahmed_Optimizing_Expected_Intersection-Over-Union_ICCV_2015_paper.pdf) (the miscalibration remark comes from a different, unnamed follow-up in the search results; treat it as secondary)
- Arampatzis, Kamps & Robertson (SIGIR 2009), "Where to stop reading a ranked list?": they choose the rank cutoff that maximizes F1 by fitting (truncated) score distributions for relevant and non-relevant documents (normal–exponential mixture), using "no input beyond document scores". — [paper PDF](https://www.e.humanities.uva.nl/publications/2009/aram_wher09b.pdf)
- Lien, Cohen & Croft (ICTIR 2019), BiCut: an assumption-free truncation model (bidirectional LSTM over the ranked list) that learns where to cut for any utility. — [ICTIR 2019 entry](https://ir.webis.de/anthology/2019.ictir_conference-2019.14)
- Bahri et al. (SIGIR 2020), Choppy: a Transformer over relevance scores with "a loss function that optimizes the expected metric value over all candidate cut positions". It reports 11.5% relative improvement over BiCut on Robust04. — [arXiv 2004.13012](https://arxiv.org/abs/2004.13012)
- Chen (MIT thesis) proposes an "Expected Metric Principle" and notes that directly optimizing a metric's expected value may be intractable, so it uses a greedy approximation. — [DSpace@MIT](https://dspace.mit.edu/handle/1721.1/38672) (as summarized in search results; not read in full)

### Inferences
- **A Monte Carlo ETU cutoff fits our metric well (my design).** The split is a random 298 of 596 test rows, and Q depends on ranks *within* the split, so a closed form is awkward. Monte Carlo handles this:
  1. Draw B (≈500–2000) random 298-subsets of the evaluation rows.
  2. Draw labels y_i ~ Cat(π_i) independently from the calibrated 5-class distribution.
  3. For each candidate threshold on the grid, compute the exact metric.
  4. Average over draws and take the argmax.

  With cumulative sums this costs ~B × 71 × 298 operations, i.e. seconds on CPU.
- This uses only the *predictions* on the evaluation rows, not their labels. In CV the evaluation rows are fold k; at submission time they are the 596 test rows. It is the DTA approach of Ye et al. that "handles domain adaptation": it automatically lowers or raises k if the test set's predicted quality differs from train (e.g., no iclp). **Ask the user/TA whether a label-free, transductive cutoff computed on test predictions is acceptable.** It uses no test labels and no LB feedback, but it does use the test feature distribution.
- BiCut and Choppy need many training lists. We could simulate lists from 298-row OOF subsets, but every simulated list comes from the same score distribution, so a learned cut model would collapse to a fixed threshold. Not worth it.
- The EUM tuning we do now is the "PU" side, so a DTA cutoff is a genuinely different estimator, not a re-tuning. The literature (asymptotic equivalence) predicts similar means. The difference may show in per-fold variance and under shift.

### Gaps
- I found no published expected-utility-optimal truncation method for NDCG-*average*-style metrics combined with recall. Choppy optimizes expected metric value over cut positions, but in a learned, multi-query setting.

---

## Q3. How should the per-paper predictive distribution over ratings 1–5 be calibrated so that an expected-utility rule works?

### Takeaway
ETU/DTA rules are only as good as the calibration: miscalibration is the documented failure mode, and calibration is the documented remedy. For a 1–5 ordinal target with one strong blend score, the cheapest well-founded choice is a cumulative-link (proportional-odds) ordinal logistic model on the OOF blend score, fit only on the other folds. The slope acts as temperature scaling. Check it with per-threshold reliability for P(y>c). Conformal methods give coverage-guaranteed *sets*, not calibrated distributions, so they do not plug directly into an expected-utility rule.

### Cited Findings
- ETU is more sensitive to misspecification than PU, "but this may be alleviated by properly calibrating the estimated probabilities". — [Dembczyński et al. 2017](http://proceedings.mlr.press/v70/dembczynski17a/dembczynski17a.pdf)
- Ye et al.: an ML-fitted probability model converges to the KL-closest model in the family, and "the MLE approach can yield results indistinguishable from the optimal if the model family is misspecified but contains a reasonable approximation to the true distribution". — [Ye et al. PDF](https://arxiv.org/pdf/1206.4625)
- Ye et al. also show that thresholding stays optimal when the score function is rank-preserving but not close to the true probabilities (their Theorem 5 discussion). This is why EUM is robust: it needs only the ranking. — [Ye et al. PDF](https://arxiv.org/pdf/1206.4625)
- Expected-IoU decisions degraded results under miscalibrated network probabilities. — secondary report in search results around [Ahmed et al. ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/papers/Ahmed_Optimizing_Expected_Intersection-Over-Union_ICCV_2015_paper.pdf)
- Conformal ordinal classification produces contiguous prediction *sets* from conformal p-values (Chakraborty & Tyagi; Lu et al. 2022 OrdinalAPS). Several methods require a unimodal predicted distribution. — [arXiv 2404.16610](https://arxiv.org/html/2404.16610v2); [arXiv 2511.16845](https://arxiv.org/pdf/2511.16845)
- Conformal risk control has been applied to ordinal classification with distance-weighted losses. — [arXiv 2405.00417](https://arxiv.org/pdf/2405.00417)
- Prior-shift correction: Saerens, Latinne & Decaestecker (Neural Computation 2002) re-estimate posteriors and the new class priors on an unlabeled test set by EM, without refitting. Esuli, Molinari & Sebastiani (TOIS) report that it helps reliably only when the number of classes is very small. — [Saerens et al.](https://research.dial.uclouvain.be/entities/publication/ff0a9d02-c8d6-4e6a-8320-5665e5cb85ba); [Esuli et al. postprint](https://iris.cnr.it/retrieve/7ff467d4-8025-49c0-8ca8-2821579fdf71/Esuli_Molinari_Sebastiani_ACM%20TOIS-2022-postprint.pdf)

### Inferences
- **Recommended calibrator (my recommendation).** Fit a proportional-odds model P(y ≤ c | s) = σ(θ_c − a·s) on the other folds' OOF blend score s. This yields π_i over 1..5, and from it E[g_i] and P(y_i>1).
  - It is ordinal logistic regression, so it also counts as a course method (classification/regression).
  - Licenses: statsmodels `OrderedModel` (BSD-3) or `mord` (BSD).
  - A per-threshold isotonic fit of P(y>c|s) with monotone fix-up is a non-parametric alternative.
- **Diagnostics before using π for decisions:**
  - Ranked probability score (RPS) and Brier score of P(y>1) on held-out folds.
  - A reliability curve for P(y>1), in deciles.
  - Whether the mean predicted P(y>1) on a fold matches its observed rate. On test, the label-free comparison is predicted vs. OOF mean.
- The CLAUDE.md caveat applies: the existing `calibrate_oof` map for fold k is fit on folds that include k. For the DTA experiment, fit the ordinal calibrator strictly on folds ≠ k, so that the expected-score computation for fold k never sees fold-k labels.
- With one score dimension, the calibrator changes *k* but not the order or the set shape (see Q1). Its value is in choosing k well and in adapting k to the evaluation set's score distribution.
- SLD/EM prior adjustment is optional and risky: 5 classes, and Esuli et al. find gains mainly for very few classes. A binary version (y>1 vs y=1) is more defensible.

### Gaps
- I found no ordinal-specific calibration benchmark comparing proportional-odds vs. isotonic vs. temperature scaling for downstream expected-utility decisions. Venn–Abers and similar calibrated-probability conformal variants were not researched (no source retrieved).

---

## Q4. How variable are tuned thresholds on small samples, and which methods reduce that variance?

### Takeaway
Empirically optimized cutpoints are known to be noisy and optimistically biased: a "winner's curse". Bootstrap aggregation of the cutpoint (mean or median of per-resample argmaxes) and smoothing of the metric curve are the established fixes. In a simulation, bootstrapping was best or near-best at small n. For us, the score curve is flat over 60–72% selected, so threshold noise costs little in expectation. Variance reduction is therefore for robustness and the report, not for score.

### Cited Findings
- "The optimal threshold can be subject to a winner's curse": with small n, a threshold that labels only the top example positive can win empirically with constant probability. — [Lipton et al.](https://ar5iv.arxiv.org/html/1402.1892)
- Empirical optimal cutpoints are "highly variable and systematically overestimate the out-of-sample performance". The robust alternatives are bootstrapping and smoothing (kernel, GAM, splines, LOESS). — [Thiele & Hirschfeld, cutpointr, arXiv 2002.09209](https://arxiv.org/abs/2002.09209)
- cutpointr simulation (median absolute error vs. the true optimal cutpoint, n = 30–1000):
  - "for small samples bootstrapping yield[s] the best results" (normal data).
  - "In scenarios with non-normal distributions either bootstrapping or GAM give the best results". Bootstrapping is preferred for small separation and small n.
  - Empirical and LOESS had the highest error; LOESS tends to undersmooth.
  
  — [cutpointr paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2002.09209)
- The bootstrapped cutpoint is the mean, by default, of the per-resample optimal cutpoints. It needs no tuning parameters or distributional assumptions and works with any metric. — [cutpointr vignette](https://ftp.fau.de/cran/web/packages/cutpointr/vignettes/cutpointr_estimation.html)
- The PU threshold chosen on a validation sample of size n is O(1/√n)-close in utility to the best threshold in the class. — [Dembczyński et al. 2017](http://proceedings.mlr.press/v70/dembczynski17a/dembczynski17a.pdf)

### Inferences
- Our `best_cutoff` already averages the score over 100 random 298-subsets *before* the argmax, and it is tuned on ~1,995 rows (4 folds). So it is already a smoothed EUM estimator. The remaining variance comes from the label noise in those rows.
- **Bagging the argmax** (bootstrap the 1,995 rows, re-run `best_cutoff`, take the median *quantile*) is the literature-backed next step. Because "smoothed or fixed-share cutoffs" were already tried with no gain, expect no mean gain. It is useful for (a) reporting a confidence interval of the selected share and (b) guarding against an outlier fold cutoff.
- Expected loss from threshold error ≈ ½·|S''|·Var(t). With a flat curve (0.6536–0.6588 over 60–72%), even ±5 points of share costs < 0.003 (my rough reading of the CLAUDE.md numbers). That is below the 0.007 CV SD and far below the 0.02 private-LB SD.
- Bayesian threshold choice (a posterior over the score curve) reduces to "maximize the posterior-expected score". That is the same as the DTA/MC rule in Q2 when the posterior is the model's predictive distribution.

### Gaps
- I found no source specifically on Bayesian threshold selection for F-like metrics beyond the DTA literature. I found no independent (non-cutpointr-author) head-to-head study of bagged vs. smoothed cutpoints.

---

## Q5. Sorting key: E[gain], P(y>1), or a mixture, given that Q is not normalized against the ideal?

### Takeaway
For a fixed selected set, Q is a fixed-weight linear function of the gains with decreasing weights. By the rearrangement argument behind the probability ranking principle, sorting by **E[gain]** maximizes E[Q]. The order does not affect R. So the order key should be E[g]. P(y>1) belongs only in the *selection* key (see Q1). The non-normalization of Q changes the selection trade-off (W_k grows with k), not the optimal order.

### Cited Findings
- For DCG with binary relevance, expected utility equals probability of relevance, and sorting by it is optimal "for any function v that decreases with rank. This is the insight behind the Probability Ranking Principle". — [Singh & Joachims, Fairness of Exposure, arXiv 1802.07281](https://arxiv.org/pdf/1802.07281)
- The PRP minimizes expected loss (Bayes risk) under 1/0 loss. — [Manning, Raghavan & Schütze, IR book](https://nlp.stanford.edu/IR-book/html/htmledition/the-10-loss-case-1.html)
- Robertson (1977): the PRP holds under certain assumptions and can fail because "the principle considers each document independently of the rest". — [Robertson, J. Documentation](https://dx.doi.org/10.1108/eb026647)
- Cossock & Zhang (COLT 2006 / IEEE TIT 2008): bounds relating DCG optimization to regression error. A 2025 follow-up describes the Bayes-optimal DCG scorer as the conditional expectation of relevance, citing Cossock & Zhang (secondhand). — [Illinois Experts record](https://experts.illinois.edu/en/publications/statistical-analysis-of-bayes-optimal-subset-ranking/); [arXiv 2506.09454](https://arxiv.org/pdf/2506.09454)

### Inferences
- **Order key = E[g] (my derivation).** For a fixed set, W_k is fixed, so E[Q] = Σ w_r E[g_(r)] / W_k is maximized by the rearrangement inequality.
  - The score is a concave HM of Q and R, so the exact E[Score]-optimal key is E[g_i·λ] with λ = ∂S/∂Q evaluated per label realization. That tilts the key slightly toward P(y>1), because λ rises with R.
  - The tilt is O(1/|P|) ≈ 0.5% per paper, which is negligible.
  - This matches the project's measurement that perfect ordering within our set only reaches 0.679: the order is not where gains are.
- **Selection key = E[g] + c·P(y>1), c ≈ 0.6 (Q1).** It differs from the current blend only if P(y>1) carries information beyond E[g]. The project's tried "two-stage select-then-order" and binary-loss models suggest little such information. The difference here is that c comes from theory (fixed, not tuned), which limits overfitting.
- Non-normalized Q means that adding low-gain papers at the bottom dilutes Q only by w_k/W_k ≈ 0.4% per paper, while each extra y>1 paper adds ≈ 0.5% recall. That is why the optimum selects ~60% even though ~36% are rating 1.

### Gaps
- No source treats ordering under a *weighted-average* (self-normalized) DCG combined with recall. The O(1/|P|) tilt estimate is my own and unmeasured.

---

# Concrete candidates for this project

All candidates reuse the cached OOF predictions (`artifacts/oof/`, `crossfit.load_cache` / `blend`, v3c weights). None needs training. Evaluate with the existing cross-fit protocol: for fold k, any calibration or cutoff fitting uses only folds ≠ k (or only fold-k *predictions*, never fold-k labels). Score fold k with `baseline.split_score` (200 random 298-row subsets, same RNG seeds as `crossfit_score`). Compare to v3c 0.6604 per fold and with the 100-resample paired bootstrap used in `experiments/eval_variants.py`. Expected effect for all of them: within the 0.007 noise. Treat them as robustness and report material unless the bootstrap clearly favors one.

1. **Monte Carlo expected-score (ETU/DTA) cutoff** — Priority **high**.
   - **Method:** an ordinal-logistic calibrator (proportional odds on the v3c blend score) fit on folds ≠ k gives π_i over ratings 1–5 for fold-k rows. Then:
     - For B = 1000 draws, sample a 298-subset of the fold-k rows and labels y_i ~ π_i.
     - Evaluate the exact metric for each of the 71 quantile thresholds (same grid as `best_cutoff`), average over draws, and take the argmax.
     - Variants: (a) DTA alone; (b) average of the DTA and EUM thresholds in quantile space.
   - **Why it might help:** it is a different estimator of the cutoff, with no label noise from the tuning rows (Ye et al.: DTA is better under domain shift and small sets). At submission time it adapts k to the 596 test rows, which lack iclp.
   - **Cost:** seconds (≈ 1000 × 71 × 298 vectorized).
   - **How to test:**
     - In a new `experiments/` script, replace `B.best_cutoff(ids[a], pred[a], y[a], seed)` with the DTA threshold computed from `pred[b]` and the calibrator fit on `a`.
     - Report score/Q/R, the selected share per fold, the bootstrap vs v3c, and the calibrator's RPS and P(y>1) reliability on fold k.
     - **Confirm with the user** that a label-free cutoff computed on test predictions is acceptable before using it on a submission.

2. **Analytic marginal rule (Lipton-style fixed point)** — Priority **medium**, mainly as a cross-check of #1 and for the report.
   - **Method:** choose the threshold s\* where E[g|s\*] + c·P(y>1|s\*) = Q\*, with c = (Q\*/R\*)²·W_k/(w_k·|P|). Iterate: guess k, compute the model-expected Q\*, R\*, |P| on the evaluation rows, update s\*, repeat until stable.
   - **Why it might help:** a closed-form, label-free justification of the ~60% share. It should agree with #1 (both are ETU approximations; cf. the Taylor approximation in Dembczyński et al. 2017).
   - **Cost:** milliseconds.
   - **How to test:** same loop as #1. Check that its share falls inside the flat 60–72% region and that it matches #1 within a few points.

3. **2-D selection key E[g] + c·P(y>1), order by E[g]** — Priority **medium-low**. It overlaps with the tried "two-stage select-then-order", but c comes from theory (≈ 0.6) and is not tuned.
   - **Method:** P(y>1) must come from a second source that is not a monotone transform of the blend, e.g. the logit component's class probabilities (if cached) or a binary logistic regression on the component OOF scores fit on folds ≠ k.
   - **Gate:** first compute the Spearman correlation between E[g] and P(y>1) on OOF. If it is > 0.98, skip this candidate: the key cannot change the set.
   - **Cost:** seconds.
   - **How to test:** compute the selection key per fold from calibrators fit on folds ≠ k. Tune only the threshold on that key with `best_cutoff` on folds ≠ k, keep the v3c order inside the set, and run the paired bootstrap vs v3c.

4. **Bagged EUM cutoff** — Priority **low** (smoothed cutoffs already tried; the curve is flat).
   - **Method:** median of `best_cutoff` argmax *quantiles* over 50–100 bootstrap resamples of the folds ≠ k.
   - **Why it might help:** the cutpointr simulations favor bootstrapped cutpoints at small n. More useful is a CI of the selected share for the report.
   - **Cost:** ~1–3 min (each `best_cutoff` call evaluates 71 × 100 subsets).
   - **How to test:** swap it into `crossfit_score`. Report the per-fold share, its bootstrap SD, and the score.

5. **Test-shift diagnostic, plus optional binary prior adjustment** — Priority **medium** for the diagnostic, **low** for the adjustment.
   - **Diagnostic:** compare the mean calibrated P(y>1) and the score distribution on the 596 test rows with the OOF rows, overall and excluding iclp from OOF. Also check the OOF base rate of y>1 for iclp vs the other venues.
   - **Adjustment:** if the shift is material, apply a binary (y>1) Saerens EM prior adjustment before #1 or #2.
   - **Why it might help:** test has no iclp. If iclp's label mix differs, the OOF-tuned absolute threshold could select a different share on test than intended.
   - **Cost:** seconds.
   - **How to test in CV:** score fold k on 298-subsets drawn only from non-iclp rows, comparing (a) the threshold tuned on all folds ≠ k with (b) the threshold tuned on non-iclp rows of folds ≠ k and (c) the DTA threshold. This simulates the test venue mix with labels available.

6. **Order-key check, E[g] vs E[g] + λ·P(y>1)** — Priority **low** (theory says λ ≈ 0).
   - **Method:** within the v3c selected set per fold, reorder by E[g] + λ·P(y>1) for λ ∈ {0, 0.1, 0.25}.
   - **Why:** to confirm empirically that the order key should be E[g], as a sentence for the report. Expect no gain.
   - **Cost:** seconds.
   - **How to test:** the selection is unchanged, so only Q moves. Report the change in Q per fold.

Notes for whoever implements these:
- An ordinal logistic calibrator counts as a course method (regression/classification).
- Licenses: statsmodels and mord are BSD; scikit-learn's isotonic regression is BSD.
- Do not touch `_submited_container/` (policy.md). Any resulting submission would need a new container.
