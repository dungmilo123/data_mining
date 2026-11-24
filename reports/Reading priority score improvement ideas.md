# Test cheap decision rules, keep v3c

None of the untried methods in the four research notes is likely to raise the private-leaderboard score by an amount anyone can measure. **Every candidate's expected cross-fit gain is between 0 and about +0.004.** That is below the 0.007 SD of one cross-fit score, and far below the SD of about 0.02 for a 298-row private split ([CLAUDE.md](../CLAUDE.md)). Even so, a few candidates are worth an afternoon, because they are cheap and attack the part of the problem that matters: **which papers get priority 0**, not their order. The project measured that perfect selection with the current order would reach 0.762, while perfect order within the current set reaches only 0.679 ([CLAUDE.md](../CLAUDE.md)).

The best-supported cheap tests, in priority order, are:

1. a fold-safe **lag-1 residual correction** along the id order, the only signal the notes found that the ensemble has not already absorbed;
2. a **Monte Carlo expected-score (DTA/ETU) cutoff** from an ordinal-logit calibrator;
3. a **test-shift diagnostic**, because test has no iclp rows;
4. **repeated cross-fit with retrained fold seeds**, to make the final claim defensible.

GPU candidates (label-free LLM topic expansions, kNN in-context learning) add at most a decorrelated ensemble member. Fine-tune regularizers mostly reduce seed variance that v3c already removes by averaging.

Two of the top candidates need the instructor's approval before they enter a submission: (1) uses the id order and neighbouring train labels, and (2) computes the cutoff from test-set predictions. The default outcome of this programme should be to **keep v3c**. Replace it only if a frozen, pre-registered candidate beats it by at least +0.005, the corrected resampled t-test gives p < 0.05, and it wins on at least 4 of 5 folds of every fold seed.

## A real gain must clear +0.005 before anyone can see it

The noise floor decides what is worth testing. The project measured three numbers ([CLAUDE.md](../CLAUDE.md)):

| Quantity | Value |
|---|---|
| SD of one cross-fit score | 0.007 |
| Paired bootstrap SD of a difference between two candidates (2,494 rows, cutoff re-tuned) | about 0.0026 |
| SD of one public or private score (298 rows) | about 0.02 |

The published statistics show why more cross-validation cannot shrink these much. The **corrected resampled t-test** (Nadeau & Bengio; Bouckaert & Frank for repeated k-fold) scales the variance of the paired differences by 1/(r·k) + n_test/n_train ([correctR vignette](https://search.r-project.org/CRAN/packages/correctR/vignettes/correctR.html)). For 5-fold CV that factor never drops below 0.25, however many repeats r are added. Bates, Hastie & Tibshirani show that naive CV confidence intervals are too narrow: intervals meant to miss 10% of the time missed 31% of the time in their simulation ([arXiv 2104.00673](https://arxiv.org/abs/2104.00673)). Bouthillier et al. find that data sampling, not model initialization, is the largest source of variance in ML benchmarks ([arXiv 2103.03098](https://arxiv.org/abs/2103.03098)).

The following arithmetic comes from the selection note. It is extrapolation, not measurement:

- **Power.** For 80% power at two-sided α = 0.05, a true difference must be at least 2.8 × 0.0026 ≈ **0.0073**. A true Δ of 0.005 is detected with only about 48% probability. A Δ of 0.002–0.003 can never be confirmed on this training set.
- **Repeats.** Three retrained fold seeds deliver about 16 of the 25.5 percentage points of standard-error reduction that are reachable at all. Going beyond five seeds is nearly worthless.
- **Winner's curse.** Picking the best of eight null candidates inflates its apparent gain by about +0.0037. The eight blend-weight combinations once tried all landed between +0.001 and +0.003, which is exactly the pattern this bias predicts when no candidate is truly better.

The private leaderboard adds its own coin flip. Scaling the paired SD from 2,494 rows to 298 rows gives an SD of about 0.0075 for the private-score difference between two near-identical submissions. The probability that the CV-better candidate also wins on private is then roughly Φ(Δ/0.0075) (my extrapolation from the selection note):

| True Δ | P(wins on private) |
|---|---|
| +0.0012 (v3c − v3a) | 0.56 |
| +0.003 | 0.66 |
| +0.005 | 0.75 |
| +0.010 | 0.91 |

The goal is therefore the highest *expected* private score plus robustness, not a visible leaderboard jump. That shifts attention from better rankers, which the project has shown to be saturated (blend Spearman 0.6609 → 0.672 with no score change), to better decisions at the cutoff.

## Six cheap tests lead the action list

All candidates below reuse the seed-0 5-fold cross-fit protocol. Every fold-k quantity (calibration, cutoff, weights, neighbour residuals, demonstrations) is fit only on folds ≠ k or on fold-k *predictions*, never on fold-k labels. Each candidate is scored against v3c (0.6604) per fold and with the 100-resample paired bootstrap in `experiments/eval_variants.py`.

The notes disagree on the acceptance bar: an 85% bootstrap win rate in the label-noise note, 80% in the LLM note, and +0.005 with a corrected test in the selection note. I reconcile them into two gates. **Screening:** bootstrap win rate ≥ 80% and no fold worse; this corresponds to a mean gain of roughly +0.002 to +0.003 at SD 0.0026. **Adoption into a submission:** the stricter switching rule in the final-choice section below.

| # | Candidate | Expected Δ cross-fit | Cost on our hardware | Approval before submission? | Evidence basis |
|---|---|---|---|---|---|
| 1 | Fold-safe lag-1 residual correction along id order | +0.001 to +0.004 | Seconds on CPU from the OOF cache; draft script `experiments/exp_context.py` exists, not yet run | **Yes** (id order, neighbour labels) | Published: sequential effects exist. Project: in-sample diagnostic |
| 2 | Monte Carlo expected-score (DTA/ETU) cutoff, ordinal-logit calibrator | About ±0.003; value is robustness | Seconds on CPU | **Yes** (cutoff computed from test predictions) | Published: PU/ETU theory. Our metric: extrapolation |
| 3 | Test-shift diagnostic (no iclp in test), optional binary prior adjustment | Diagnostic; adjustment ≈ 0 | Seconds on CPU | Adjustment: **yes** | Published: Saerens EM and its limits |
| 4 | Repeated cross-fit, 2–4 retrained fold seeds, corrected t-test | 0 (evaluation only); SE of a difference −16 to −20% | Classical models minutes; the three fine-tunes 1.6–2 h CPU per seed, or one T4 session for 3 seeds | No | Published: corrected t-test, Bouthillier |
| 5 | LLM topic expansions (TAPE-style), label-free, 7–8B model in 4-bit | 0 to +0.003 | About 0.3–0.5 T4-hours (extrapolated), then CPU minutes | **Yes** (external LLM policy, licence) | Published: TAPE on arXiv. Transfer to our task: extrapolation |
| 6 | kNN-demonstration in-context learning, logit scoring | ≤ +0.003 | About 0.3–0.6 T4-hours with vLLM, 1–1.5 h with HF + bitsandbytes (extrapolated) | **Yes** (same as 5) | Published evidence mostly *against* |
| 7 | SWA / weight EMA in the ranking fine-tune | Member Spearman +0 to +0.005; score ±0.002 | About 35 + 11 min CPU per seed, 2 seeds | No | Published: Lu et al. (no effect sizes retrieved) |
| 8 | Analytic marginal rule, 2-D selection key, bagged cutoff, order-key check | ≈ 0 | Milliseconds to 3 min on CPU | Analytic rule on test: **yes** | Extrapolation; cutpointr simulations |
| 9 | Re-init top layer, R-Drop, LLRD, retrieval-augmented QLoRA, cross-encoder kNN | ≈ 0 | 35 min CPU to 2–4 T4-hours | QLoRA / reranker: model policy | Published: small or no gains |

### The id-order residual is the only signal the ensemble has not seen

Research on human relevance and rating judgments documents real but small order effects:

- Threshold priming: assessors first shown only non-relevant documents later gave higher average relevance scores ([Scholer et al., SIGIR 2013](https://research-repository.rmit.edu.au/articles/conference_contribution/The_effect_of_threshold_priming_and_need_for_cognition_on_relevance_calibration_and_assessment/27384216)).
- Early and late judgments in an assessment process differ consistently ([Scholer, Turpin & Sanderson, SIGIR 2011](https://marksanderson.org/files/papers/sigir2011-scholer.pdf)).
- Decision-makers show a negatively autocorrelated gambler's fallacy. Asylum judges are **3.3 percentage points** more likely to reject after an approval ([Chen, Moskowitz & Shue, NBER w22026](https://www.nber.org/papers/w22026)).
- Subjective ratings are pulled toward the previous *response* (assimilation) ([PMC5995378](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5995378/)).
- Contrast effects are limited to the most recent interaction ([Bhargava & Fisman, REStat 2014](https://ideas.repec.org/a/tpr/restat/v96y2014i3p444-457.html)).

The project's own read-only diagnostic matches the assimilation pattern, not the contrast pattern ([label-noise note](../research_notes/Reading%20priority%20score%20improvement%20ideas/label_noise_rater_effects.md)):

- **Raw-label autocorrelation is long-range** (+0.26 at lag 1, still +0.11 at lag 20 within a venue-year block). That is topic clustering, which the text models already capture.
- **The residual of a 7-component stack is short-range**: +0.14 at lag 1, +0.05 at lag 2, and about zero from lag 3 on. It stays at +0.12 after removing venue-year block means, which carry only 2.2% of residual variance.
- **The sign is positive.** Regressing a residual on the previous residual gives a coefficient of +0.139.
- **In-sample test of a one-parameter correction:** blend Spearman 0.6678 → 0.6748 and AUC(y>1) 0.8260 → 0.8280 at c = 0.10. This is in-sample, on an approximate stack rather than the exact v3c blend, with no cutoff re-tuning, so it is optimistic.

This also explains why the earlier "ID-neighbour context feature" found nothing. It used *raw* neighbour labels averaged over a window, which mostly repeats topic information and spreads weight over lags where the residual signal is zero. The note's ceiling estimate is that two adjacent residuals can explain about 4% of residual variance, or about 2% of label variance. That puts the realistic score gain at **+0.001 to +0.004**, the same size of ranking gain as the QLoRA-4B member, which moved the score by only about +0.001.

The leak-free recipe follows the note:

1. Compute neighbours' residuals r_j = y_j − p_j from OOF predictions only.
2. Give a fold-k row only neighbours that sit outside fold k. This mirrors test rows, whose test neighbours have no labels. Restrict neighbours to the immediately adjacent ids within the same venue-year block.
3. Fit the calibration and the weight c without fold k, using `p'_i = p_i + c·(w_L·r_{i−1} + w_R·r_{i+1})`.
4. Re-tune the cutoff inside cross-fit and report how many boundary rows switch side.
5. Run a **permutation control**: shuffle residuals within venue-year blocks, or offset positions by at least 3. The gain must vanish.

The existing draft `experiments/exp_context.py` already implements a kernel version; run it with a one-step bandwidth (h ≈ 0.5–1), not wide windows. At test time 91.4% of test rows have an adjacent train row, against 86.5% in the cross-fit geometry, so CV slightly understates test-time coverage. If this test fails the gate, record it in `method-log.md` and treat title plus order information as exhausted. An ordinal-logit stacker with the lagged term, or a GP/Kalman smoother, is the same signal at a higher variance; try them only if the plain correction passes.

### Decision-theoretic cutoffs change how many papers are selected, not which

The literature on non-decomposable metrics offers two routes:

- **EUM / PU:** tune a threshold on validation data. This is what `best_cutoff` does now.
- **DTA / ETU:** calibrate probabilities, then pick the prediction that maximizes the *expected* metric on the actual test set.

Ye et al. find the two "asymptotically equivalent given large training and test sets". EUM is more robust to model misspecification, while DTA is better "for handling rare classes on small datasets and a common scenario of domain adaptation" ([Ye et al., ICML 2012](https://arxiv.org/pdf/1206.4625)). Dembczyński et al. show finite-test-set gaps between the two and note that ETU's misspecification sensitivity "may be alleviated by properly calibrating the estimated probabilities" ([PMLR v70](http://proceedings.mlr.press/v70/dembczynski17a/dembczynski17a.pdf)). Miscalibration is the documented failure mode: expected-IoU decisions hurt when network probabilities were miscalibrated (a secondary report around [Ahmed et al., ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/papers/Ahmed_Optimizing_Expected_Intersection-Over-Union_ICCV_2015_paper.pdf)).

The recipe for our metric is the metric note's design, not a published method:

1. Fit a proportional-odds ordinal logistic calibrator on the v3c blend score, using folds ≠ k only. It gives a distribution over ratings 1–5 for each fold-k row. The existing `calibrate_oof` map includes fold k in its fit, so it cannot be reused here.
2. Draw 1,000 random 298-row subsets with labels sampled from that distribution.
3. Evaluate the exact metric at each of the 71 quantile thresholds `best_cutoff` already uses, and take the argmax of the average.
4. Test two variants: DTA alone, and the average of the DTA and EUM thresholds in quantile space.
5. Report per-fold score, Q, R and selected share, the calibrator's ranked probability score, and a P(y>1) reliability curve.

Ordinal logistic regression is itself a course method, and statsmodels and mord are BSD-licensed.

The metric note also derives a decision rule for our metric. It is my synthesis of the note's derivation, not a published result. Including paper j at the bottom pays off iff **E[g_j] + c·P(y_j > 1) ≥ Q\***, with c ≈ 0.6 at the project's operating point (back-of-envelope, not measured). The derivation has a sharp consequence: when E[g] and P(y>1) are both monotone in one blend score, this key is monotone too, so **the optimal set is still top-k by the blend**. A new rule can change only k, unless P(y>1) comes from genuinely different information. The 2-D selection key (#8) should therefore be gated: skip it if the Spearman correlation between E[g] and the second-source P(y>1) on OOF exceeds 0.98. By the probability ranking principle, the order key should stay E[gain] ([Singh & Joachims](https://arxiv.org/pdf/1802.07281)). A λ-tilt check is report material, not a lever.

Expect DTA to land within noise of EUM. The score curve is flat from 60% to 72% selected ([CLAUDE.md](../CLAUDE.md)), and smoothed or fixed-share cutoffs already showed no gain. Its real value is that it adapts k to the 596 test rows, which contain **no iclp**.

The shift diagnostic (#3) checks whether that matters:

- Compare the mean calibrated P(y>1) on test with OOF, with and without iclp rows.
- In CV, score fold k only on non-iclp subsets, under the all-venue threshold, a non-iclp threshold, and the DTA threshold.

A binary Saerens EM prior adjustment ([Saerens et al.](https://research.dial.uclouvain.be/entities/publication/ff0a9d02-c8d6-4e6a-8320-5665e5cb85ba)) is a fallback only if the shift is material, and only in its binary form. Esuli et al. report that it helps reliably only with very few classes ([TOIS postprint](https://iris.cnr.it/retrieve/7ff467d4-8025-49c0-8ca8-2821579fdf71/Esuli_Molinari_Sebastiani_ACM%20TOIS-2022-postprint.pdf)).

Bagging the cutoff argmax over bootstrap resamples is favoured at small n by the cutpointr simulations ([Thiele & Hirschfeld](https://arxiv.org/abs/2002.09209)). Since `best_cutoff` already averages over 100 subsets, its use here is a confidence interval of the selected share for the report.

### GPU time buys a decorrelated member at best

The published record does not favour LLMs at our data size:

- Fine-tuned small models beat few-shot prompting of larger LLMs across 16 classification datasets ([Edwards & Camacho-Collados, LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.879)).
- Small specialised models need only **about 100 labelled samples** on average to match prompted LLMs ([Pecher et al.](https://arxiv.org/abs/2402.12819)). We have 2,494.
- Zero-shot LLM rating predictors were roughly on par with trivial user- and item-average baselines on MovieLens and Amazon-Books ([Kang et al.](https://ar5iv.arxiv.org/html/2305.06474)).
- Their apparent skill partly reflects item popularity, not personal taste ([arXiv 2501.13391](https://arxiv.org/html/2501.13391v1)).
- The single-user paper-recommendation systems that exist use content embeddings plus a linear classifier, essentially our baseline family. In Scholar Inbox, AUC varies by at most 2.3 points across all embedding choices, including TF-IDF, and by under 0.5 among the dense encoders ([arXiv 2504.08385](https://arxiv.org/html/2504.08385v2)).

The positive evidence is TAPE: LLM explanations of arXiv papers lifted node classification substantially ([He et al., ICLR 2024](https://arxiv.org/html/2305.19523v4)). But it used title and abstract, GPT-3.5, a generic subject label, and thousands of labels.

From that evidence, the two GPU candidates worth one free Colab session are the cheapest ones:

- **Label-free topic expansions (#5).** A zero-shot 7–8B instruct model writes a 1–2 sentence description plus 3–5 subject tags for every title. Because no labels are used, there is no fold dependence. Score them as an embedded-expansion Ridge component, a tag multi-hot logistic model, or the input of one ranking fine-tune.
- **kNN in-context learning (#6).** Prompt with k = 16–24 nearest train titles from the allowed folds, never the row itself or an exact-duplicate title, and read the next-token logits for "1"–"5" to get E[r] and P(r > 1). Add a k = 0 run to separate the LLM prior from the neighbour labels.

Both screen through partial Spearman given the v3c blend. Proceed only if it lies clearly outside the ±0.04 noise band, then run `eval_variants.py --ref v3c --add NAME:W --boot 100`. Also check that the selected *set* changes, not just Spearman. Store the generations under `artifacts/` with fixed seeds, since regenerating them depends on library versions. All runtimes here are extrapolations: benchmark 50 prompts first.

Prefer Apache-2.0 models (Qwen2.5-7B-Instruct, Qwen3-8B). The note did not read either model's licence file directly, so verify it before use. Llama and Gemma licences are not OSI-approved. A retrieval-augmented QLoRA (#9) has no published support and costs 2–4 T4-hours. A cross-encoder kNN (#9) improves the weakest component (kNN, 0.6367), and label-derived neighbour signals have already proved redundant. Both are low priority.

### Fine-tune regularizers stabilise members the ensemble already averages

Zhang et al. show that once BERTAdam's missing bias correction and too-short training are fixed, "the impact of [few-sample] methods diminishes significantly" ([ICLR 2021](https://arxiv.org/abs/2006.05987)). On STS-B, the one regression task in their study, **re-initialising the top layers** gave +2.5 Spearman points at 1k examples, but only +0.4 once training was longer. LLRD, mixout and weight-decay variants all stayed within 0.6 points of the baseline ([ar5iv](https://ar5iv.labs.arxiv.org/html/2006.05987)). PyTorch AdamW already applies bias correction, and the project has already tuned epochs (6 overfit), so the large published fixes do not apply. Task-agnostic augmentation (EDA, back-translation) "fail[s] to consistently improve performance for pretrained transformers" ([Longpre et al.](https://aclanthology.org/2020.findings-emnlp.394)). SWA improves compact fine-tuned models at no extra cost ([Lu et al.](https://arxiv.org/abs/2212.05956)), but no effect sizes were retrieved.

Because v3c already averages three fine-tunes, and averaging 4–6 seeds did not move the score, a regularizer that reduces seed variance adds little on top. If one fine-tune tweak is tried, make it SWA/EMA (#7), since it is free at inference. Run it paired on ft_rank and ft_rank_s100, because seed choice alone moves the score about 0.002. Accept it only if both seeds raise member Spearman *and* the bootstrap mean exceeds +0.003. The selection note puts the chance that any regularizer clears +0.005 below 10%; that is the researcher's judgement, not a measurement.

## Three candidates need a ruling before they enter a submission

The assignment text says outright that it does not give the policy on external data, metadata enrichment, pretrained models or AI tools, nor any limit on how many final submissions can be selected ([assignment doc](../assignment_data_mining_261.md)). Running the experiments in cross-validation needs no ruling, because none of them uses test labels. Putting them into a Kaggle submission does need one.

**First, the id order and neighbouring train labels (#1).** The correction uses no test labels and no hand labelling. But it exploits the fact that ids follow the proceedings' table of contents, and a grader can reasonably see that as a leak rather than a method. Ask the instructor directly: "May test predictions use the labels of train papers with adjacent ids?" Disclose it in the report either way.

**Second, a label-free, transductive cutoff computed on test predictions (#2, the analytic rule in #8, and any prior adjustment in #3).** These use the test *feature* distribution but no labels and no leaderboard feedback. They are standard decision theory, but they are not the "tune on validation, apply to test" protocol that CLAUDE.md describes, so ask before using them.

**Third, any LLM-generated feature or LLM member (#5, #6).** These depend on the pretrained-model policy. The model licence matters too: the assignment requires OSI-approved, commercial-use-permitting licences for open-source code, and it is an open question whether model weights count.

Two procedural questions belong in the same message. Does the course grade the best of two selected submissions or exactly one? What is the daily submission limit? The answer to the first changes the final-choice procedure below.

Any approved candidate must live in a **new** `_submited_container/` folder per `policy.md`. The existing v3a and v3c containers stay untouched.

## Skip augmentation, robust losses and public-leaderboard tuning

Several directions have published evidence against them, or duplicate what the project has already ruled out:

- **Noise-robust training.** "Is BERT Robust to Label Noise?" finds that BERT tolerates random noise. Noise-handling methods do not always help and can hurt, and realistic, feature-dependent noise is not rescued by them ([Zhu et al., ACL 2022](https://aclanthology.org/2022.insights-1.8)). Co-teaching, GCE, symmetric CE and unimodal soft labels each cost a full fine-tune cycle; their close relatives (kNN-smoothed targets, ordinal loss, pseudo-labelling) already failed here.
- **Soft labels from repeated judgments.** They help when there are many annotations per item ([Uma et al., JAIR 2021](https://jair.org/index.php/jair/article/view/12752)), and we have one rater. Duplicate-title soft targets touch too few rows to matter, and need group-aware folds if tried.
- **Text augmentation** (EDA, back-translation, LLM paraphrases) and mixup variants. Swapping words in a 10-word title can change the very topic words the label depends on.
- **Cross-encoders or decoder LoRA on the title alone.** They are just more encoder fine-tunes. Published decoder-vs-encoder deltas at about 1.5k examples are about ±0.01 F1 ([arXiv 2512.12677](https://arxiv.org/html/2512.12677v1)), and the project has already tried mpnet, bge-base, MiniLM-L12 and a Qwen3-4B QLoRA.
- **Zero-shot LLM rating as a standalone model.**
- **Paid closed APIs.** Their reproducibility and licence status conflict with the grading rules.
- **Per-venue or per-block severity offsets.** Per-venue cutoffs already overfit, and block means carry 2.2% of residual variance.

The second class of mistakes is about selection, not modelling:

- **Do not tune or pick on public-LB differences.** Roelofs et al. found "little evidence of substantial overfitting" from public-LB reuse across more than 100 Kaggle competitions ([NeurIPS 2019](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning)). But in our case the arithmetic makes public scores nearly worthless for choosing. Combining CV (+0.0012 ± 0.0026) and public (+0.0034 ± 0.0075) by inverse variance moves the v3c − v3a estimate by only about 0.0002 (selection note, extrapolation).
- **Do not use blends of past submissions** chosen by public score.
- **Do not re-optimise blend weights on the same rows.**
- **Do not mistake re-scoring cached OOF predictions with new subsets for a repeat.** It randomises only the evaluation noise and understates the variance. A real repeat re-splits the folds and retrains every component ([Bouthillier et al.](https://arxiv.org/abs/2103.03098)).
- **Do not use an ETU/DTA cutoff without first checking calibration.**

## Freeze the candidate list, then default to v3c

The procedure below synthesises the selection note's recommendations, using the reconciled gates from the action-list section. Its purpose is to block garden-of-forking-paths selection under noise that the project cannot reduce.

| Step | Rule |
|---|---|
| 1. Freeze | Before any further public submission, write the candidate list and this decision rule into `method-log.md`. List: v3c (main), v3a (fallback), and at most two pre-specified alternatives, for example v3c plus an approved lag-1 correction, or a DTA-cutoff variant. |
| 2. Evaluate | Mean cross-fit score over the seed-0 folds plus 2–4 retrained fold seeds (#4). Use paired per-fold differences against v3c, the corrected resampled t-test with factor 1/(5r) + 0.25 and df = 5r − 1, and Holm correction across candidates. |
| 3. Switch only on strong evidence | Replace v3c only if a candidate is better by **≥ +0.005**, p < 0.05 (corrected), and it wins on **≥ 4/5 folds of every fold seed**. A candidate that needs approval must also have it in writing. |
| 4. Break ties | In order: more averaged members (lower seed variance); test selection share inside the 60–72% plateau (v3c's 59.6% sits at the low edge); fewer external dependencies and a clean `run.py` reproduction. A Colab-only component loses ties. |
| 5. Public LB | Sanity check only. A public score more than about 0.06 (3 SD) below expectation signals a bug such as wrong id order or an inverted cutoff. Smaller differences are ignored. |
| 6. Best-of-two (if confirmed) | Pair v3c with the near-equal-CV candidate (within about 0.003 on CV) that differs most from it: lowest Spearman to v3c and most selection disagreements. Prefer that partner over v3a (Spearman 0.985). |
| 7. Report | State that the expected private difference between candidates is about 0.001 ± 0.0075, so the private ranking is near a coin flip. State that the choice used CV mean and variance, not the public LB. |

The best-of-two rule rests on the identity E[max(X, Y)] = (E[X] + E[Y])/2 + E|X − Y|/2. For equal means and a Gaussian difference with SD σ_d, this equals μ + 0.399·σ_d (selection note, extrapolation):

- Hedging v3c with v3a (σ_d ≈ 0.0075) gains about **+0.003** in expectation over a single pick.
- A partner that differs more (σ_d ≈ 0.015) but scores 0.003 lower on CV gains about **+0.0045**.

Under best-of-two, diversity therefore beats similarity. If only one submission is graded, submit v3c unless step 3 fires.

## Published evidence stops where the project's numbers begin

The report mixes three kinds of claims, and their weights differ.

**Published.** The literature supports:

- the PU/ETU asymptotic equivalence and the DTA advantage under shift and small sets;
- the corrected resampled t-test and the too-narrow naive CV intervals;
- the existence and small size of sequential rating effects;
- the weak or negative results for noise-robust losses, augmentation and few-shot LLMs at this data size;
- the diminished value of fine-tuning regularizers after the optimizer fixes.

**Project measurements**, from [CLAUDE.md](../CLAUDE.md):

- the plateau (ranking gains of up to +0.007 Spearman with no score change);
- the 0.762 vs 0.679 selection-versus-order ceilings;
- the noise SDs;
- the long list of methods that showed no gain.

**Read-only, in-sample diagnostics and extrapolations**, which this report labels as such:

- the lag-1 residual autocorrelation (+0.14) and its in-sample Spearman lift (+0.007);
- the c ≈ 0.6 marginal rule;
- every expected-Δ figure in the action table;
- every runtime for a GPU job;
- the power, private-win and best-of-two numbers.

No published source covers this exact metric (the harmonic mean of a self-normalised position-weighted gain and recall), single-rater ratings in table-of-contents order, or LLM add-ons on top of a near-ceiling title ensemble.

## Conclusion

The notes change the question from "which model next?" to "which decision next?". The ensemble's ranking is saturated. The remaining levers are the size of the selected set, which a calibrated expected-score rule can adapt to a test set without iclp, and one genuinely new information source, the short-range residual dependence along the id order. Both are cheap enough to test in an afternoon, and both need an instructor ruling before they count. Their honest prior is a gain smaller than the noise, so the most valuable output of the work is likely a defensible negative result: "v3c is at the practical ceiling for title and order information, and the final pick was pre-registered".

The bigger payoff for the private leaderboard sits in procedure rather than modelling. A frozen candidate list, a corrected test over retrained fold seeds, and, if the course allows two final picks, a deliberately *diverse* partner for v3c each protect or add expected private score more reliably than any model change the notes identify.
