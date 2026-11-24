# Small-data fine-tuning regularizers and robust submission selection under evaluation noise

Scope: (1) cheap regularizers and augmentation for fine-tuning a small sentence encoder on about 2.5k short texts with a regression or ranking target; (2) a statistically sound way to choose the final private-LB submission when candidates differ by less than the evaluation noise.

Labels used below: **[published]** means the source states it. **[inference]** means my own derivation or extrapolation to this project; the arithmetic is shown so it can be checked. Project numbers (SD 0.007, bootstrap ±0.0026, and so on) come from `D:\Edu\dm\CLAUDE.md`.

---

## Q1. Which cheap regularizers and augmentations have consistent evidence for few-thousand-example fine-tuning of BERT-style encoders?

### Takeaway
On the original BERT recipe, the large published gains come from fixing the optimizer (Adam bias correction) and training longer. Modern PyTorch/HF AdamW already includes the bias correction, and this project has already tuned epochs (6 overfits). After those fixes, re-initializing the top layer is the only cheap trick with a consistent but small benefit. LLRD, mixout and weight-decay variants add about 0 to 0.5 points. On the one regression task tested (STS-B), every method lands within 0.6 Spearman points of the baseline. Task-agnostic augmentation (EDA, back-translation) does not consistently help pretrained transformers. In this project, ranking gains no longer turn into score gains, so expect about 0 measurable score gain from any of these.

### Cited findings
- **Zhang et al. 2021, "Revisiting Few-sample BERT Fine-tuning" (ICLR).** Instability has three causes: a non-standard optimizer with biased gradient estimates (BERTAdam omits Adam's bias correction), parts of the pretrained network that do not transfer, and a fixed, too-small number of iterations. With these fixed, "the impact of [recently proposed few-sample] methods diminishes significantly." — [arXiv 2006.05987](https://arxiv.org/abs/2006.05987)
  - Bias correction: on RTE, 48% of BERTAdam runs scored below 55% accuracy (near chance). Debiased Adam lowers the variance across seeds, and the authors say 5–10 random trials are enough. — [ar5iv 2006.05987](https://ar5iv.labs.arxiv.org/html/2006.05987)
  - **Re-initializing the pooler plus the top L blocks** (3 epochs, mean ± std, standard → re-init):

    | Dataset | Full data | 1k subsample |
    |---|---|---|
    | RTE | 69.5±2.5 → 72.6±1.6 | 62.5 → 65.6 |
    | MRPC | 90.8 → 91.4 | 80.5±3.3 → 84.6±1.6 |
    | STS-B (Spearman, regression) | 89.0±0.6 → 89.4±0.2 | 84.7±1.4 → 87.2±0.4 |
    | CoLA | 63.0 → 63.9 | 45.9 → 47.6 |

    The best L depends on the dataset, and gains plateau or fall at larger L. — [ar5iv 2006.05987](https://ar5iv.labs.arxiv.org/html/2006.05987)
  - **Training longer** (1k subsample): STS-B 84.7 → 88.0 and RTE 62.5 → 65.2. On full data the effect is mixed (MRPC −0.3, CoLA −0.6). Once training is longer, re-init's extra gain shrinks: on STS-B 1k, 88.4 with re-init vs 88.0 without. The best iteration count depends on the task. — [ar5iv 2006.05987](https://ar5iv.labs.arxiv.org/html/2006.05987)
  - **Re-evaluated methods** on top of the debiased baseline (3 epochs): LLRD gives RTE +0.2, MRPC +0.5, STS-B +0.2, CoLA 0.0. Mixout gives +1.8, −0.4, +0.2, −1.4. Pre-trained weight decay is at most +0.4. On STS-B, every method is within 0.6 of 89.0. The only large, consistent gain comes from intermediate-task transfer (MNLI), which needs extra labelled data. — [ar5iv 2006.05987](https://ar5iv.labs.arxiv.org/html/2006.05987)
- **Mosbach et al. 2021, "On the Stability of Fine-tuning BERT" (ICLR).** Instability comes from optimization problems (vanishing gradients), not from catastrophic forgetting or small data size. Some variance remains at the generalization level: models with the same training loss differ on test. — [arXiv 2006.04884](https://arxiv.org/abs/2006.04884)
  - Recommended baseline: Adam with bias correction, lr 2e-5, 10% linear warmup then linear decay, **20 epochs** instead of 3, other settings unchanged, no early stopping. Training to near-zero loss did not overfit.
  - Over 25 seeds, the std across seeds fell on RTE (2,491 train), MRPC and CoLA: 4.5 → 2.7, 3.9 → 0.8 and 25.6 → 1.8. — [ar5iv 2006.04884](https://ar5iv.labs.arxiv.org/html/2006.04884)
- **Dodge et al. 2020.** With hyperparameters fixed, the random seed alone causes large variation. Weight initialization and data order contribute comparably to out-of-sample variance. On small datasets many runs diverge partway through training. — [arXiv 2002.06305](https://arxiv.org/abs/2002.06305)
- **Longpre et al. 2020 (Findings of EMNLP).** EDA and back-translation "fail to consistently improve performance for pretrained transformers" (BERT, XLNet, RoBERTa; 5 classification tasks, 6 datasets), even with limited training data. — [ACL Anthology 2020.findings-emnlp.394](https://aclanthology.org/2020.findings-emnlp.394); [arXiv 2010.01764](https://arxiv.org/abs/2010.01764)
- **Lu et al. 2022, SWA for compact PLMs (Findings of EMNLP).** SWA improves the generalization of fine-tuned compact language models on classification, QA and generation "without extra computation cost," and outperforms knowledge-distillation baselines. I did not retrieve exact effect sizes. — [arXiv 2212.05956](https://arxiv.org/abs/2212.05956)
- **R-Drop (Liang et al. 2021, NeurIPS).** Two dropout passes per sample, with a bidirectional KL penalty between their outputs. Reported as effective on 18 datasets, with the largest gains when fine-tuning large pretrained models (RoBERTa-large, BART, ViT). The abstract states no GLUE numbers and no cost; two forward passes, so about 2× training cost, is my inference. — [arXiv 2106.14448](https://arxiv.org/abs/2106.14448)

### Inferences
- **Bias correction is not a candidate here.** It fixes BERTAdam, and `torch.optim.AdamW`, which HF and sentence-transformers use, already applies bias correction. [inference; check `src/reading_priority/rankloss.py` / `finetune.py` for the optimizer used]
- **Only STS-B in Zhang et al. resembles our target.** At 1k examples and 3 epochs, re-init gave +2.5 Spearman points. When combined with longer training, it gave +0.4.
  - Our setup is 2.5k examples, 4 epochs already tuned, and a 6-layer MiniLM. On it, I expect re-init to change the member's Spearman by +0.000 to +0.005.
  - The project has already shown that blend Spearman gains of up to +0.006 (0.6609 → 0.6655 from more seeds) and +0.007 (QLoRA-4B) did not change the cross-fit score beyond noise. So the expected score effect of any member-level regularizer is about 0 ± 0.003. [inference]
- **Every regularizer above mainly reduces variance across seeds.** Re-init and longer training lowered the std on STS-B 1k from 1.4 to 0.4. But v3c already averages three fine-tunes, and the project measured that averaging seeds does not move the score. So stabilizing a member brings little on top of the existing averaging. [inference]
- **Augmentation is a poor fit for this data.** Titles are short, about 10 words, and the label is one person's topic preference. EDA synonym swaps or paraphrases can alter the topic words that carry the signal ("neural", "ASP", "probabilistic"). The published evidence is negative even for classification, and nothing I found covers ranking targets. [inference]
- **R-Drop has to be adapted for a one-dimensional score head.** KL applies only to distributions, so the natural replacement is MSE between the two dropout passes' scores, or KL between the pairwise-preference sigmoids. Applying it to this regression/ranking setup is an extrapolation with no published support that I found. [inference]

### Gaps
- No primary-source numbers were retrieved for TMix, SSMix, child-tuning, LLM paraphrase augmentation, label smoothing for ranking losses, or EMA of weights. From memory and **not verified in this session**:
  - child-tuning (Xu et al., EMNLP 2021) and R-Drop report roughly +0.5 to +1.5 points on GLUE averages with BERT/RoBERTa-large;
  - TMix and SSMix are evaluated on classification only.

  Treat these as unconfirmed.
- I found no paper that evaluates these regularizers with a **pairwise ranking loss** or on a **noisy single-annotator** target.
- I found no published evidence specific to MiniLM-L6 or bge-small: all the numbers above are for BERT-base/large.

---

## Q2. Ensembling highly correlated rankers: when does averaging help, how much variance reduction is realistic, and rank-averaging or score-averaging?

### Takeaway
Averaging M predictors with pairwise correlation ρ has variance ρσ² + (1−ρ)σ²/M, so only the decorrelated part shrinks. Members whose seed-induced deviations are highly correlated give almost no variance reduction. The gain is also bounded by how much of the score's noise is seed noise, and in this project that is small next to the noise from the data sample. At Spearman 0.98 between candidates, rank-averaging and score-averaging give practically the same ranking.

### Cited findings
- For M identically distributed predictors with variance σ² and pairwise correlation ρ, the variance of their average is ρσ² + (1−ρ)σ²/M. Adding members shrinks only the second term, which is why random forests decorrelate their trees. — [ESL ch. 15, eq. 15.1](https://www.math.mcgill.ca/yyang/resources/doc/randomforest.pdf); [arXiv 2106.09473](https://arxiv.org/pdf/2106.09473)
- Weight initialization and data order contribute comparably to the variance of fine-tuned models. — [Dodge et al. 2020](https://arxiv.org/abs/2002.06305)
- Data sampling (bootstrapping the train/test split) is the largest source of variance in ML benchmarks. Model initialization is generally under 50% of the bootstrap variance. — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)

### Inferences
- **What the formula's ρ means here.** It is the correlation, across seeds and at a fixed input, of the seed-induced deviations. It is not the Spearman 0.98 between two submissions over the test papers.
  - The project's evidence fits a modest seed component: "seed choice alone moves the score about 0.002," and 4–6-seed averages did not change the score.
  - If seed noise contributes SD of about 0.002 to the score and M = 3 members are partly correlated, averaging removes at most about 0.001–0.0015 of SD. That is invisible next to the data-sampling SD of a difference (±0.0026 over 2,494 rows, about ±0.0075 over 298 private rows). [inference]
- **Why averaging is still the right default.** Removing seed variance cannot lower the expected score. With a convex-ish loss, averaging cannot be worse than the average member in expectation, so averaging is a free, low-risk choice even when the gain is not measurable. This is the argument for v3c over v3a: lower variance, not a higher mean. [inference]
- **Rank vs. score averaging.**
  - The metric uses only the order and the cutoff. Score-averaging on calibrated scores, as v3c already does, keeps information about magnitudes. Rank-averaging is robust to differences in member scales and outliers.
  - At ρ_Spearman ≈ 0.98 the two give nearly identical orderings. The only practical difference is near the cutoff: the cutoff must be re-tuned on the blended OOF scores in the same space used at test time.
  - Recommendation: keep calibrated score-averaging. Use rank-averaging only if a new member's scale is not calibrated. [inference]
- **When adding a member helps.** It needs both a low error correlation with the existing blend and a comparable individual strength. The project's S2, LLM-feature and abstract experiments show partial Spearman ≤ 0.06 given the blend, which is the signature of high error correlation. [inference]

### Gaps
- I retrieved no primary source comparing rank vs. score averaging for ranking metrics. Kaggle ensembling guides recommend rank-averaging for AUC-type metrics, but I did not fetch them in this session.

---

## Q3. Model selection under noise: repeated k-fold, the corrected resampled t-test, Bouckaert & Frank, Bates et al. 2023, and how many fold seeds are needed

### Takeaway
On a fixed dataset of 2,494 rows, repeating cross-validation reduces only the noise from the particular split and training randomness. It cannot remove the noise from having only 2,494 rows. The corrected resampled t-test makes this explicit: its variance factor 1/(r·k) + n_test/n_train never drops below 0.25 for 5-fold, however many repeats are added.

With a paired SD of about 0.0026 for the difference, no number of fold seeds will reliably separate Δ = 0.002. Δ ≈ 0.005 is borderline. Δ ≥ 0.008 is detectable. Three fold seeds already capture about two-thirds of the reachable reduction in standard error.

### Cited findings
- **Corrected resampled t-test** (Nadeau & Bengio 2003; Bouckaert & Frank 2004 for repeated k-fold): t = mean(d) / sqrt((1/N + n_test/n_train) · s_d²) with N − 1 degrees of freedom, where N = r × k paired differences and the ratio uses sample counts, not fold counts. — [correctR vignette](https://search.r-project.org/CRAN/packages/correctR/vignettes/correctR.html); [correctipy](https://github.com/hendersontrent/correctipy); [arXiv 2610.01284](https://arxiv.org/pdf/2610.01284)
- Bengio & Grandvalet (2004) showed that k-fold CV has no unbiased variance estimator, so every repeated-CV test trades bias against variance. Bouckaert & Frank (2004) recommend the corrected test for repeated CV. — [arXiv 2606.04010](https://arxiv.org/pdf/2606.04010)
- Bouckaert (ICML 2004): a plain t-test on CV folds has inflated Type I error and low **replicability**, meaning the test's verdict changes with the random partition. 10×10 CV is preferred over a single 10-fold run. Sign tests replicate poorly. — [ICML 2004 PDF](https://icml.cc/Conferences/2004/proceedings/papers/61.pdf); [Waikato record](https://researchcommons.waikato.ac.nz/entities/publication/68f56ccf-2655-4992-b163-9e9a1a0a1c0b); [Bouckaert & Frank PAKDD 2004](https://researchcommons.waikato.ac.nz/handle/10289/1451)
- Demšar (2006) reports that Bouckaert & Frank found the 5×2cv t-test unsatisfactory and chose the corrected resampled t-test. — [JMLR 2006](https://jmlr2020.csail.mit.edu/papers/volume7/demsar06a/demsar06a.pdf)
- **Bates, Hastie & Tibshirani (JASA 2024), "Cross-validation: what does it estimate and how well does it do it?"**
  - CV does not estimate the error of the model fit on the data at hand. It estimates the average error over training sets drawn from the same population.
  - Naive CV confidence intervals are too narrow: intervals meant to have 10% miscoverage had 31% in their simulation. Nested CV gives intervals with near-nominal coverage.

  — [arXiv 2104.00673](https://arxiv.org/abs/2104.00673); [ar5iv](https://ar5iv.labs.arxiv.org/html/2104.00673)
- **Bouthillier et al. (MLSys 2021):**
  - Randomize as many sources of variation as possible: data splits, seeds and hyperparameter optimization.
  - Use multiple out-of-bootstrap splits rather than one fixed test set.
  - Decide with a probability-of-outperforming test: A is better than B only if the bootstrap CI of P(A > B) has lower bound > 0.5 and upper bound > γ = 0.75. This needs at least 29 paired trainings (γ = 0.75, α = β = 0.05).

  — [arXiv 2103.03098](https://arxiv.org/abs/2103.03098)

### Inferences (arithmetic shown)
- **How much repeats help.** The variance factor of the corrected test for 5-fold (n_test/n_train = 1/4) is 1/(5r) + 0.25:

  | Repeats r | Factor | SE relative to r = 1 |
  |---|---|---|
  | 1 | 0.45 | 1.00 |
  | 3 | 0.317 | 0.84 |
  | 5 | 0.29 | 0.80 |
  | 10 | 0.27 | 0.77 |
  | ∞ | 0.25 | 0.745 |

  So 3 fold seeds give 16 of the 25.5 percentage points of reduction that are reachable at all, and going past 5 is nearly worthless. [inference from the formula above]
- **Which differences can be detected.**
  - Take the project's paired bootstrap SD of a difference, about 0.0026 over all 2,494 rows with the cutoff re-tuned, as the data-sampling floor. Repeated CV can at best remove the split and seed component on top of it.
  - For 80% power at two-sided α = 0.05, Δ must be at least 2.8 × SE, which is about 0.0073 at SE 0.0026. Δ = 0.002–0.003 can never be confirmed on this training set. Δ = 0.005 has power of about 1 − Φ(1.96 − 0.005/0.0026) = 1 − Φ(0.04) ≈ 0.48. [inference]
  - Because Bates et al. show naive CIs are too narrow, the real SE is probably larger than the within-fold bootstrap suggests: that bootstrap holds the trained models fixed and ignores training-set variability. [inference]
- **What a "repeat" must include.**
  - If the cached OOF predictions are only re-scored with new 298-row subsets or new cutoff folds, only the evaluation noise is randomized. That is cheap but understates the variance.
  - A proper repeat re-splits the folds and **retrains every component**, as Bouthillier et al. require. For v3c that means 3 fine-tunes × 5 folds per fold seed: about 1.6 h CPU per seed for the fine-tunes alone, or much less on a T4.
  - The classical models (ridge, SVR, kNN, logit) are cheap to refit per fold seed. [inference]
- **Winner's curse.** When the best of K candidates is chosen on the same rows, its apparent gain is biased upward.
  - For K independent null candidates with SD 0.0026, the expected maximum is about 1.42 × 0.0026 ≈ +0.0037 for K = 8, and 1.54 × 0.0026 ≈ +0.004 for K = 10. Correlated candidates shrink this.
  - The project's "8 weight combinations all +0.001 to +0.003" is exactly what this bias predicts under a null of no true difference. [inference]
- **Bouthillier's 29-run test is not affordable** for fine-tune candidates (29 × about 1.6 h). It is affordable for cheap stacking or blend-weight choices that use cached OOF predictions, as long as the folds can be re-split without retraining the fine-tunes. They cannot, so it is only partially applicable. [inference]

### Gaps
- I did not retrieve the original Nadeau & Bengio 2003 paper text. The formula is taken from three consistent secondary sources and implementations.
- The project's split-plus-training component of variance for a *difference* between v3a and v3c is not measured. Only one fold seed exists, so the gain from repeats above is the theoretical maximum, not a measured one.

---

## Q4. Kaggle shake-up: choosing a final submission robust to a small private set, and whether to use the public LB at all

### Takeaway
At 298 rows, the public LB difference between two near-identical submissions has an SD of roughly 0.0075. It carries about 9× less information about the true difference than the cross-fit bootstrap does. Practitioner consensus and the Roelofs et al. meta-analysis both say: trust a well-designed CV, use the public LB only as a sanity check, and when two final picks are allowed, hedge with diverse strong candidates rather than near-duplicates.

### Cited findings
- **Roelofs et al. (NeurIPS 2019)** studied more than 100 Kaggle competitions and found "little evidence of substantial overfitting" from reusing the public LB. They compared submissions to a null model with no overfitting, and the outlier competitions usually had other explanations. — [NeurIPS 2019](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning); [PDF via NSF](https://par.nsf.gov//servlets/purl/10146131)
- **rsakata (Kaggle Grandmaster), "shake-up" talk** [practitioner]: when the public split is small, its score is unstable, so the public LB can be ignored if CV is reliable. When train and test distributions differ, CV may not track private, and public deserves more weight. — [SpeakerDeck](https://speakerdeck.com/rsakata/shake-upwoke-xue-suru)
- **The Kaggle Book** (Banachewicz & Massaron) [practitioner]:
  - trusting the public part is not advisable because it is often misleading;
  - shake-up can be measured as mean |private rank − public rank| / number of teams;
  - when the LB is not trusted (small or non-i.i.d. data), pick two strong but very different models or ensembles by validation score.

  — [O'Reilly ch. 6](https://www.oreilly.com/library/view/the-kaggle-book/9781801817479/Text/Chapter_6.xhtml); [summary](https://alibakh62.github.io/pages/content/book_summary/the_kaggle_book/designing_good_validation.html)
- Community reports often show weak correlation between local CV and the public LB in small-test competitions. — [AIcrowd forum](https://discourse.aicrowd.com/t/do-you-trust-your-leaderboard-score/5850)

### Inferences (arithmetic shown)
- **Paired difference SD on 298 rows.** Scaling the full-train bootstrap SD of the v3c−v3a difference, ±0.0026 over 2,494 rows, to 298 rows gives 0.0026 × sqrt(2494/298) ≈ 0.0075. This is approximate because the metric is non-linear in set size. [inference]
- **Probability that the CV-better model also wins on private**, approximately Φ(Δ/0.0075):

  | True Δ | P(wins on private) |
  |---|---|
  | 0.0012 (v3c − v3a) | 0.56 |
  | 0.003 | 0.66 |
  | 0.005 | 0.75 |
  | 0.010 | 0.91 |

  For the current candidates, the private outcome is close to a coin flip. That is acceptable: the choice should maximize *expected* private score, and that is already settled by the CV mean plus the variance argument. [inference]
- **How much the public LB adds.** The public split is disjoint from private, so the public difference is an independent noisy estimate of the true Δ.
  - Inverse-variance combination of CV (+0.0012 ± 0.0026) and public (+0.0034 ± 0.0075) gives weights 1/0.0026² ≈ 148k and 1/0.0075² ≈ 17.8k. The combined estimate is (0.0012·148 + 0.0034·17.8) / 165.8 ≈ +0.0014.
  - So public moves the estimate by about 0.0002: it is nearly worthless for choosing, which supports the project rule of not using it for selection.
  - It is still useful as a **gross-error detector**: a candidate whose public score is more than about 3 × 0.02 = 0.06 below expectation probably has a bug, such as wrong id order or an inverted cutoff. [inference]
- **If two final submissions count as best-of-two** (standard Kaggle; the course must confirm, CLAUDE.md lists submission limits as an open point):
  - E[max(X, Y)] = (E[X] + E[Y])/2 + E|X − Y|/2. For equal means and a Gaussian difference with SD σ_d this is μ + 0.399·σ_d.
  - v3a + v3c (σ_d ≈ 0.0075): about +0.003 expected over picking one.
  - A partner with σ_d ≈ 0.015 vs v3c and a mean 0.003 lower: −0.0015 + 0.399 × 0.015 ≈ +0.0045.
  - So under best-of-two, pair v3c with a **strong but more different** candidate rather than its near-duplicate. If only one submission is graded, ignore this and pick by CV mean and variance. [inference]

### Gaps
- I did not retrieve Roelofs et al.'s specific public-to-private regression numbers or their test-size analysis (the thesis section "quantifying the amount of random variation", [EECS-2019-102](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2019/EECS-2019-102.pdf)).
- The course's rules on how many final submissions count are unknown.

---

## Q5. Cutoff robustness and selection share, as they bear on choosing between submissions

### Takeaway
No source specific to this metric was found. From the project's own measurements: the score curve is flat from 60% to 72% selected, and v3c (59.6%) and v3a (60.9%) sit at the low edge of that plateau. Smoothed or fixed-share cutoffs were already tried with no gain. So the selection share is a tie-breaker, not a lever.

### Cited findings
- The cutoff is tuned on out-of-fold predictions. The shared literature on noisy argmax (the winner's curse above, and the too-narrow CIs in Bates et al.) implies that a tuned argmax on a flat curve is mostly noise. — [Bates et al.](https://arxiv.org/abs/2104.00673)

### Inferences
- **Selection share as a robustness check.**
  - When the in-sample curve is flat over 60–72%, the out-of-sample optimum can lie anywhere in that range.
  - A candidate whose test selection share sits at the edge, as v3c's 59.6% does, risks a larger loss if the private set's positive rate differs, since R falls fast when too few are selected. A candidate nearer the middle loses less in the worst case.
  - The project measured no gain from fixed shares, so this is only a tie-break rule, not a reason to change a candidate. [inference]
- **Tie-break order** for near-equal candidates:
  1. CV mean over fold seeds;
  2. lower variance across seeds and folds (more averaged members);
  3. selection share inside the plateau interior;
  4. simplicity and reproducibility.

  [inference]

### Gaps
- There is no published work on the robustness of cutoffs for this specific Q/R harmonic-mean metric.

---

## Concrete candidates for this project

Project facts used in the estimates:
- One MiniLM rank fine-tune takes about 30–34 min for 5-fold OOF plus about 11 min for the test fit on CPU. bge-small takes about 60 + 15 min.
- The paired SD of a difference is about 0.0026 (full train) and about 0.0075 (298 private rows).
- Ranking gains no longer turn into score gains (the plateau).

"Paired" means the same fold seed and the same training seed, with only the technique switched.

### A. Repeated cross-fit with retrained fold seeds plus the corrected resampled t-test (evaluation infrastructure)
- **Method.** Run the existing v3a/v3c pipeline on 2–4 extra fold seeds: re-split the 5 folds and retrain all components. Report the per-fold paired differences and the corrected t-statistic t = mean(d) / sqrt((1/(5r) + 0.25) · s_d²) with df = 5r − 1. Also report P(A > B) over the 5r folds.
- **Expected effect.** No score gain. The SE of a difference drops by about 16% (r = 3) to 20% (r = 5). It mainly guards against split luck. It cannot resolve Δ < about 0.005.
- **Cost.**
  - Classical components: minutes per seed.
  - The three v3c fine-tunes: about 1.6–2 h CPU per fold seed, or one Colab T4 session for 3 seeds (MiniLM and bge-small fine-tunes are several times faster on a T4; the project has used Colab before).
  - The oof/meta-file resume logic needs a separate `DM_ARTIFACTS` directory per fold seed.
- **How to test.** It is the test. Run it once for {v3a, v3c}. Optionally add the 6-seed average and the QLoRA-4B member if the GPU budget allows.
- **Priority: high**, but only if the team wants a defensible statement in the report. It will almost surely confirm "indistinguishable", and it will not change the chosen submission unless a fold seed shows v3c consistently behind.

### B. Final submission choice procedure (zero cost)
- **Priority: high.** See the procedure at the end of this document.

### C. Checkpoint averaging (SWA over late epochs) or weight EMA in `rankloss.py`
- **Method.** Keep a running average of the weights from epoch 2 or 3 to the end of epoch 4. Alternatively, keep an EMA with decay about 0.999 per step. Predict with the averaged weights. No extra forward passes.
- **Expected effect.** Lu et al. 2022 report better generalization at no extra cost (no numbers retrieved). For one member here: Spearman +0.000 to +0.005; v3c score ±0.002, which is noise. Its real value would be lower seed variance, which v3c already gets from averaging.
- **Cost.** About 35 min CPU OOF for one MiniLM plus 11 min test. Reuses the seed-0 folds.
- **How to test.**
  1. Paired on ft_rank (seed offset 0) and on s100: two runs, because seed alone moves the score about 0.002.
  2. Report each member's OOF Spearman and AUC(y > 1), then `eval_variants.py --combo` with the SWA members replacing their counterparts, `--boot 100`.
  3. Accept only if both seeds improve Spearman *and* the bootstrap mean is > +0.003. Realistically it will not be, so stop after two seeds.
- **Priority: medium.** It is the cheapest and most plausible of the fine-tune tweaks.

### D. Re-initialize the top transformer layer (L = 1, pooler/head included) of MiniLM-L6
- **Method.** Reset the weights of the last encoder block to the init distribution before fine-tuning. With only 6 layers, L = 1 is the analogue of Zhang's L = 2–6 out of 12–24.
- **Expected effect.** Published STS-B gains: +2.5 points at 1k and 3 epochs, but only +0.4 when combined with longer training. Here: Spearman +0.000 to +0.005, score within noise. It may need 1 more epoch, and 6 epochs already overfit.
- **Cost.** About 35–45 min CPU per seed.
- **How to test.** Same paired design as C: 2 training seeds on the seed-0 folds, and member-level Spearman/AUC first. Only if both seeds improve Spearman by more than 0.005, swap the member into v3c and bootstrap.
- **Priority: low–medium.**

### E. R-Drop-style consistency (MSE between two dropout passes' scores, weight α ≈ 0.5–1 times the ranking loss)
- **Expected effect.** Published gains are for classification and generation with large models. For a 1-D ranking head this is an extrapolation. Expect ≤ +0.005 member Spearman.
- **Cost.** About 2× fine-tune time (about 60–70 min CPU per seed), and more RAM (two activation sets), so watch the 8 GB limit.
- **How to test.** As D, with 2 seeds.
- **Priority: low.**

### F. Layer-wise learning-rate decay (LLRD 0.8–0.9)
- **Expected effect.** Published: +0.0 to +0.5 points on top of the debiased baseline, and +0.2 on STS-B. Expect a near-zero change.
- **Cost.** One fine-tune.
- **Priority: low.** Only worth combining with C or D in the same run, not testing alone.

### G. Text augmentation (EDA, back-translation, LLM paraphrase of titles)
- **Expected effect.** Published: no consistent gain for pretrained transformers, even in low-data settings. Short topic-bearing titles plus a noisy single-rater label make harm plausible. An LLM paraphrase costs a Colab session.
- **Priority: low (skip).** If tried at all, train with paraphrased duplicates only in the training folds, never augmenting validation rows, and run 2 seeds.

### H. Mixup variants (TMix/SSMix), child-tuning, label smoothing for the pairwise loss
- **Expected effect.** No retrieved evidence for ranking or regression targets. Label smoothing of the pairwise targets (for example 0.9/0.1 instead of 1/0) acts like a temperature, and a gain-weighted pairwise loss already down-weights near-ties. Expect ≈ 0.
- **Priority: low (skip).**

### I. Longer training at a lower learning rate (Mosbach-style), for example 8 epochs at half the LR
- **Expected effect.** The published gains come mostly from fixing BERTAdam and very short schedules, which does not apply here. 6 epochs already overfit.
- **Priority: low.**

### Overall expectation
Given the plateau the project has measured (blend Spearman 0.6609 → 0.672 produced no detectable score change), I estimate below 10% probability [inference] that any of C–I produces a cross-fit gain of more than +0.005. The decision-relevant work is A and B.

---

### Recommended final submission choice procedure

1. **Freeze the candidate list now**, before looking at any more public scores: v3c (main), v3a (fallback), and at most one or two pre-specified alternatives (for example the 6-seed average, or v3c plus the QLoRA-4B member if it is reproducible from the repo). Write the list and the decision rule into `method-log.md` before the evaluation run. This blocks garden-of-forking-paths selection.
2. **Primary criterion: mean cross-fit score over fold seeds.** Use the seed-0 folds plus, if A is done, 2–4 retrained fold seeds. Compute paired per-fold differences against v3c and the corrected resampled t-test (factor 1/(5r) + 0.25). Correct for the number of candidates compared, for example Holm.
3. **Switching rule.** Replace v3c only if a candidate is better by at least +0.005 on the mean *and* the corrected test gives p < 0.05 *and* it wins on ≥ 4/5 folds of every fold seed. Otherwise keep v3c.
4. **Tie-breakers when the rule does not fire**, which is expected:
   1. more averaged members (lower variance across seeds);
   2. test selection share inside the 60–72% plateau;
   3. fewer external dependencies and a cleaner `run.py` reproduction.

   On these, v3c is preferred over v3a. A candidate with no reproducible `run.py` (for example one needing a Colab-only QLoRA) loses ties.
5. **Public LB is a sanity check only.** Flag a candidate whose public score is more than about 0.06 (3 SD) below its expectation as likely broken. Never pick or tune on public differences below that. The +0.0034 public edge of v3c over v3a shifts the combined estimate by only about 0.0002.
6. **If the course grades the best of two selected submissions** (confirm first):
   - pick v3c plus the near-equal-CV candidate that **differs most** from it: lowest Spearman to v3c and most selection disagreements, while still within about 0.003 of v3c on CV;
   - prefer that over v3a, which is too similar (Spearman 0.985) to hedge much;
   - expected gain over a single pick is about 0.4 × SD of the private difference.

   If only one submission is graded, submit v3c.
7. **Report honestly.** State that the expected private difference between the candidates is about 0.001 ± 0.0075, so the private ranking among them is close to a coin flip (about 56/44). State that the choice was made on CV mean and variance, not on the public LB.
