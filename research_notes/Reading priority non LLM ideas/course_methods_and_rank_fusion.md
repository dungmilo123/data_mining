# Course methods and rank fusion for a saturated small-data short-text ranking ensemble

Scope: non-LLM methods (classification, regression, clustering, itemsets/association rules, ensemble and
rank aggregation) that are not yet in the project's tried list, plus citable material for the report.
Setting to keep in mind: 2,494 labelled titles, 596 test titles, one query (a single global ranking with a
cutoff), ensemble members already highly correlated (v3a vs v3c Spearman 0.985), blend Spearman saturates at
about 0.665, SD of one cross-fit score 0.007.

## 1. Rank aggregation vs score averaging (Borda, RRF, Condorcet/Kemeny, rank averaging, geometric mean)

### Takeaway
The best-known evidence for rank fusion (RRF) comes from combining *heterogeneous, uncalibrated* IR systems
over many queries, where it beats Condorcet and the best single system by about 4%. Once scores are
normalised and the weights are tuned, a convex score combination matches or beats RRF. Our members are already
z-scored and calibrated and are very highly correlated, so rank fusion is a cheap sanity check rather than a
likely gain.

### Cited Findings
- RRF formula: `RRFscore(d) = sum_r 1/(k + r(d))`, with k = 60 fixed in a pilot. "The constant k mitigates the
  impact of high rankings by outlier systems." — [Cormack, Clarke & Büttcher, SIGIR 2009 (PDF)](http://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)
- The k sweep is flat: MAP 0.2072 (k=0), 0.2134 (k=20), 0.2145 (k=60), 0.2147 (k=80), 0.2098 (k=500), against
  best individual 0.2016, Condorcet 0.2074 and CombMNZ 0.2039 (30 Wumpus configurations, TREC topics 351-400).
  "k = 60 was near-optimal, but … the choice was not critical." — [Cormack et al. 2009](http://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)
- Across the pilot and TREC experiments, RRF beats Condorcet, CombMNZ and the best system by "4% to 5% on
  average". Sign tests: it beats Condorcet 7/7 times (p ≈ 0.008), CombMNZ 6/7 (p ≈ 0.04), and the best
  individual 6 or 7 of 7 times. — [Cormack et al. 2009](http://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)
- On LETOR 3 (583,850 document-query pairs), fusing the baseline learning-to-rank methods gives RRF MAP 0.6051
  vs ListNet 0.5846, RankSVM 0.5737 and RankBoost 0.5622 (p ≤ .003), and Condorcet 0.5917 (p ≈ .004). The
  score-based **CombMNZ edges RRF (0.6107, p ≈ .2)**. The authors conjecture that RRF wins because it is
  "better able to harness diversity within individual rankings". — [Cormack et al. 2009](http://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf); [Google Research listing](https://research.google/pubs/pub36196/)
- In hybrid lexical+semantic retrieval, a convex combination of normalised scores outperforms RRF in-domain
  and out-of-domain. The normalisation choice matters less than expected because min-max, z-score and other
  linear normalisations admit rank-equivalent convex combinations. — [Bruch, Gai & Ingber, "An Analysis of Fusion Functions for Hybrid Retrieval" (arXiv 2210.11934)](https://arxiv.org/abs/2210.11934v2)
- A 2025 image-retrieval study reports that Borda count is equal to or better than both RRF and CombSUM in most
  configurations, so the evidence across domains is mixed. — [search summary of arXiv 2609.01963](https://arxiv.org/pdf/2609.01963)
- A vendor library claims CombSUM with min-max is "typically 3-4% higher NDCG than RRF (OpenSearch benchmarks)"
  but warns that min-max is less robust to outliers. The benchmark could not be verified. — [rankops docs](https://docs.rs/rankops/0.1.2/aarch64-unknown-linux-gnu/fn.combsum.html)
- The Kaggle Ensembling Guide (MLWave) recommends rank averaging when member outputs are on different scales
  (e.g. AUC-type metrics), optionally weighted by normalised validation score. Plain averaging "works well for a
  wide range of problems … and metrics". — [Kaggle Ensembling Guide digest](https://evah.github.io//2017-02-05/ensemble); [KDnuggets reprint](https://www.kdnuggets.com/?p=35454)

### Inferences
- The cited gains come from fusing *diverse, uncalibrated* systems over many queries, a different setting from
  ours. Our members are z-scored and linearly calibrated per fold, which is the "normalised score" case where
  Bruch et al. find convex combination ≥ RRF. Rank averaging is a monotone-per-member transform. With member
  correlations near 0.98, the fused order will differ from the score average by a few swaps near the cutoff,
  about the size of the ±0.004 "cutoff noise" already measured.
- The RRF weights are top-heavy (1/(60+r)), so it would mostly reshuffle the top of the list, where Q's
  1/log2(r+1) weight is largest. The cutoff (~355 of 596) lies in the flat tail of 1/(60+r), so RRF cannot
  change the *selection* much. Selection is where the measured headroom is (perfect selection 0.762 vs perfect
  order 0.679).
- Kemeny/median rank and Condorcet are expensive (Kemeny is NP-hard in general) and have no evidence of
  advantage here. In Cormack et al., Condorcet is *worse* than RRF and score-based CombMNZ.
- Geometric mean of probabilities: no small-data evidence found. For P(y>1) it equals averaging logits, i.e.
  score averaging on the logit scale. That differs from the current linear average only where members disagree
  strongly, which is rare at Spearman 0.98.
- Verdict: worth **one 5-minute check** in `experiments/v3c_harness.py` (rank-average and RRF k=60 of the same
  members and weights, cutoff re-tuned). Expect |Δ| ≤ 0.003, i.e. noise. Not worth a bigger experiment.

### Gaps
- No study found that compares rank vs score averaging for *regression ensembles on small tabular/text data
  with a single global ranking*. All quantitative evidence is multi-query IR.
- No published evidence found on the geometric mean vs arithmetic mean of probabilities for ensembles of
  correlated classifiers on small data.

## 2. Classical short-text models likely to add diversity (NB-SVM, Complement NB, BM25, LightGBM on SVD, GP, MKL, ordinal, quantile)

### Takeaway
Among the listed methods, NBSVM (log-count-ratio features) has the strongest published evidence on *short* and
*topical* texts and is the one most likely to be decorrelated from embeddings. mord's all-threshold ordinal
logistic regression is a cheap, well-founded replacement candidate for the "logistic regression → expected
rating" member. Neither has evidence of large gains. The others (GP, MKL, LightGBM-on-SVD, quantile regression)
have no specific evidence for this setting.

### Cited Findings
- NBSVM: an SVM/logistic model on features scaled by the NB log-count ratio `r = log((p/||p||1)/(q/||q||1))`,
  with interpolation `w' = (1-β)·w̄ + β·w` as regularisation (β = 0.25). The authors call it "a strong and
  robust performer over all" tasks. — [Wang & Manning, ACL 2012](https://aclanthology.org/P12-2018/)
- Short snippets (RT-s / MPQA / CR / Subj accuracy): MNB-bi 79.0 / 86.3 / 80.0 / 93.6, SVM-bi 77.7 / 86.7 /
  80.8 / 91.7, NBSVM-bi 79.4 / 86.3 / 81.8 / 93.2. "A linear SVM is a weak baseline for snippets. MNB (and
  NBSVM) are much better." — [Wang & Manning 2012 (PDF)](https://aclanthology.org/P12-2018.pdf)
- Topical classification (20-Newsgroups pairs AthR / XGraph / BbCrypt), the closest analogue to our
  topic-driven labels: NBSVM-uni 87.9 / 91.2 / 99.7 vs MNB-uni 85.0 / 90.0 / 99.3 vs SVM-uni 82.6 / 85.1 /
  98.3. Bigrams give little or negative gain on topic tasks (NBSVM-bi 87.7, −0.2; MNB-bi +0.1; SVM-bi +1.1),
  "likely reflect[ing] that certain topic keywords are indicative alone". Note: the PDF text layer of Table 4
  is misaligned; these values are reconstructed from the ± deltas printed next to the bigram rows. —
  [Wang & Manning 2012 (PDF)](https://aclanthology.org/P12-2018.pdf)
- Binarised features are ~1% better than raw counts for MNB/NBSVM; the difference is negligible for snippets.
  Logistic regression in place of SVM gives similar results. — [Wang & Manning 2012 (PDF)](https://aclanthology.org/P12-2018.pdf)
- Complement NB (Rennie, Shih, Teevan & Karger, ICML 2003) uses complement-class statistics, is "particularly
  suited for imbalanced data sets", has more stable estimates, and "regularly outperforms MNB (often by a
  considerable margin) on text classification tasks" (the inventors' claim, not a sklearn benchmark). —
  [scikit-learn Naive Bayes docs](https://scikit-learn.org/stable/modules/naive_bayes.html)
- mord implements `LogisticAT` (all-threshold) and `LogisticIT` (immediate-threshold) ordinal logistic models
  from Rennie & Srebro (2005), plus `OrdinalRidge` (Ridge scored with absolute error) and `LAD`. The `alpha`
  parameter is squared-L2 strength. — [mord reference](https://pythonhosted.org/mord/reference.html)
- Rennie & Srebro's slides call the all-threshold construction "best, much better than treating as multiclass
  or using squared error" on MovieLens. The same slides note that all-threshold vs the others is "barely
  significant at p<0.14". — [Rennie & Srebro IJCAI-05 workshop slides](https://home.ttic.edu/~nati/Publications/IJCAI05slides); [mord reference](https://pythonhosted.org/mord/reference.html)
- A later analysis restates that the empirical results in Rennie & Srebro show IT is inferior to AT. —
  [arXiv 2603.02232](https://arxiv.org/html/2603.02232v1)

### Inferences
- **NBSVM-style member (worth one experiment).** A logistic regression on binarised title unigrams (+ char
  n-grams), scaled by the log-count ratio for y>1, is a sparse lexical model with an NB prior. It decorrelates
  better from embedding models than the existing TF-IDF Ridge, because its weighting emphasises discriminative
  topic keywords ("answer set", "neural"). That matches the project finding that labels follow title topics.
  Cost: seconds. Expected effect: the existing TF-IDF Ridge already captures much of this signal, so the
  realistic outcome is a partial Spearman of a few hundredths and a blend change inside noise. Gate: adopt only
  if ≥ +0.005 cross-fit with no fold worse, as in the project rule.
- **mord LogisticAT (cheap, worth one run as a member swap).** It directly models the ordinal 1-5 label with
  shared thresholds, which suits the gain (y-1)/4 better than multinomial logit's expected rating. The project
  tested an ordinal loss only for the fine-tune (no gain), not for the classical member on TF-IDF + embedding
  features. Expected gain is small. The AT-vs-others gap in the source was only p<0.14.
- Complement NB: mostly useful for multi-class imbalance. Our main decision is binary (y>1, 64% positive) and
  NBSVM subsumes it. Low priority.
- BM25-weighted title features: titles are ~10 words with almost no repeated terms, so BM25's term-frequency
  saturation and length normalisation reduce to roughly binary × IDF, which TF-IDF with sublinear_tf already
  approximates. This is reasoning, not a sourced result. Low priority.
- Gaussian-process regression or kernel ridge with combined kernels (MKL) on embeddings: RBF-SVR and kNN on the
  same embeddings are already members. A GP with an RBF kernel is close to kernel ridge with an RBF kernel, so
  little diversity is expected. Summing kernels from different embeddings is equivalent to concatenating
  feature spaces, which is close to the existing blend. Low priority.
- LightGBM on TF-IDF+SVD: the GBM meta-learner already failed. Trees on 2.5k rows × dense SVD components
  usually underperform linear models on text. No sourced evidence for this setting.
- Quantile/expectile regression: the metric rewards order and the y>1 boundary, not conditional quantiles. No
  mechanism for a gain beyond what the calibrated logit member gives.

### Gaps
- No source found that measures NBSVM *added to* an embedding ensemble on short texts (only standalone
  accuracy).
- No sources searched or found for GP regression on sentence embeddings, MKL for short text, LightGBM on
  TF-IDF+SVD, BM25 features for classification, or quantile/expectile regression in text ranking. The
  judgements above are reasoning only.
- The exact Rennie & Srebro MovieLens MAE values were not retrieved.

## 3. Topic models (LDA, NMF, BERTopic, HAC) as features or diversity

### Takeaway
Evidence that topic features help *beyond* the text representation they are derived from is weak and mostly
from older or different settings (supervised LDA vs lasso; LDA topics added to BERT for pair similarity). For
~10-word titles, unsupervised topic features from the same embeddings are unlikely to add signal. The project's
KMeans k=32 target encoding already failed. The value of topic modelling here is for the **report**:
interpretable clusters with c-TF-IDF labels and per-cluster rating rates.

### Cited Findings
- Supervised LDA (Blei & McAuliffe) gives more predictive power than regression on unsupervised LDA features and
  improves on the lasso. These are older, document-length experiments. — [Supervised Topic Models (arXiv 1003.0783)](https://arxiv.org/abs/1003.0783)
- Joint (supervised) topic-regression estimation improves on two-step "topics then regress" on Yelp/Booking
  reviews and competes with deep networks. It was not compared against sentence embeddings. — [Bayesian Topic Regression (arXiv 2109.05317)](https://ar5iv.labs.arxiv.org/html/2109.05317)
- tBERT (Peinelt, Nguyen & Liakata, ACL 2020) combines LDA topic vectors with BERT for semantic-similarity
  detection and reports gains over strong neural baselines, largest on domain-specific data. Numbers were not
  retrieved, and the task is pairwise similarity, not regression. — [ACL Anthology 2020.acl-main.630](https://aclanthology.org/2020.acl-main.630)
- In a 2024 study, LDA topic features gave better logistic-regression classifiers than BERTopic topics, even
  though BERTopic had higher coherence: topic coherence did not predict downstream accuracy. — [PMC11464685](https://pmc.ncbi.nlm.nih.gov/articles/PMC11464685)
- BERTopic's c-TF-IDF: `W_{t,c} = tf_{t,c} · log(1 + A / tf_t)`, where documents of a cluster are
  concatenated into one class document, tf_t is the term frequency over all classes, and A is the average
  number of words per class. The implementation L1-normalises tf and has an optional BM25-style idf. —
  [Grootendorst 2022 (arXiv 2203.05794)](https://arxiv.org/abs/2203.05794); [BERTopic c-TF-IDF docs](https://maartengr.github.io/BERTopic/getting_started/ctfidf/ctfidf.html)

### Inferences
- Topic or cluster features derived from the same title embeddings are a lossy compression of inputs that the
  SVR, kNN and Ridge members already use. The project's KMeans k=32 target encoding (no gain) and LabelSpreading
  (no gain) are direct tests of this hypothesis. LDA/NMF on 10-word titles is very sparse (few words per
  document) and is known to be weak for short texts; this was not quantified here. Not worth an experiment for
  score.
- For the report, a BERTopic-style pipeline (or the existing KMeans/HAC on MiniLM embeddings) + c-TF-IDF top
  terms + per-cluster mean rating and share of y>1 is a clean way to show *why* the labels follow topics. It
  doubles as the required clustering course method.

### Gaps
- No study found that ablates topic features added to *frozen sentence embeddings* for short-text regression.

## 4. Learning-to-rank (LambdaMART / XGBoost rank:ndcg) on top of model outputs

### Takeaway
No evidence found that LambdaMART beats pointwise regression on small data with a single query. Pairwise and
listwise methods win in multi-query IR benchmarks, and LambdaMART is noted to overfit. In our setup the
pairwise idea is already in use (ranking-loss fine-tunes), and a tree meta-learner already failed. Not worth an
experiment.

### Cited Findings
- Surveys report that pointwise methods are generally inferior to pairwise/listwise ones in e-commerce LTR
  (large, multi-query data). — [A Survey on E-Commerce Learning to Rank (arXiv 2412.03581)](https://arxiv.org/pdf/2412.03581)
- LambdaMART "is prone to overfitting when training complicated models consisting of hundreds of trees". —
  [Seznam LTR paper (arXiv 1609.05610)](https://ar5iv.labs.arxiv.org/html/1609.05610)
- Burges' overview describes the LambdaRank/LambdaMART derivation: gradients are pairwise logistic terms scaled
  by |ΔNDCG| of swapping the pair. — [Burges, MSR-TR-2010-82 / tr-2008-109](https://microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-2008-109.pdf)
- In Cormack et al., fusing LTR outputs with RRF (unsupervised) beats each LTR method (ListNet, RankSVM,
  RankBoost, AdaRank) on LETOR 3. — [Cormack et al. 2009](http://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)

### Inferences
- With one "query" (the whole test set), LambdaMART's NDCG-swap weighting has 2,494² pairs from one ranking.
  Its only advantage over pointwise regression is reweighting pairs near the top. The metric's Q term is
  unnormalised DCG over the *selected* set and R is a recall at the cutoff, so the gain-weighting is not even
  the right target. The project's boundary-weighted pairwise loss (B=2) tested a similar reweighting with no
  gain.
- A stacker on 5-10 model outputs plus venue/year (already tried as GBM, no gain) would be the LambdaMART
  input. Expect the same overfitting/selection optimism (~+0.004 measured for Caruana selection). Skip.

### Gaps
- No small-data (< 5k items, single query) comparison of LambdaMART vs pointwise regression was found.

## 5. Report material: association rules, cluster interpretation, classification results

### Takeaway
Use support/confidence/lift (+ conviction) with the standard citations (Agrawal; Brin et al. 1997; Tan,
Kumar & Srivastava 2002). Present clusters with c-TF-IDF top terms and per-cluster label statistics. Present
classification with the competition metric decomposition (Q, R, score) and AUC(y>1), not accuracy.

### Cited Findings
- Lift (originally "interest") and conviction were introduced by Brin, Motwani, Ullman & Tsur (SIGMOD 1997,
  "Dynamic itemset counting and implication rules for market basket data", DOI 10.1145/253262.253325). Lift
  measures "how many times more often X and Y occur together than expected if they were statistically
  independent" and is symmetric. Conviction `= (1 − supp(Y)) / (1 − conf(X→Y))` is directed. Lift is not
  downward-closed and is "susceptible to noise in small databases". — [Hahsler, comparison of interest measures](https://s2.smu.edu/~mhahsler/crawler_test/michael.hahsler.net/research/association_rules/measures.html); [Hahsler annotated bibliography](https://s2.smu.edu/~mhahsler/crawler_test/michael.hahsler.net/research/bib/association_rules/)
- Tan, Kumar & Srivastava (KDD 2002) compare 21 interestingness measures, note that "many such measures provide
  conflicting information", and show that support-based pruning mostly removes uncorrelated or negatively
  correlated patterns. — [Selecting the right interestingness measure (researchr)](https://researchr.org/publication/TanKS02); [UMN conservancy](https://conservancy.umn.edu/items/6b27aead-6be0-4910-aa57-aadb944e6da4)
- Textbook chapter on association analysis (definitions of support, confidence, Apriori principle, rule
  evaluation): — [Tan, Steinbach & Kumar, Introduction to Data Mining, ch. 6](https://www-users.cs.umn.edu/%7Ekumar001/dmbook/ch6.pdf)
- c-TF-IDF for cluster labels (formula in section 3). — [Grootendorst 2022](https://arxiv.org/abs/2203.05794)
- Practice note from short-text regression competitions: the CommonLit Readability 1st-place pipeline used ridge
  ensembles over transformer outputs. Participants report that with a very small training set, model-family
  diversity mattered more than more seeds. — [CommonLit 1st place repo](https://github.com/mathislucka/kaggle_clrp_1st_place_solution/blob/main/README.md); [Kaggle text competitions 2021-2023 review](https://sblaizerwize.github.io/My-Professional-Portfolio/natural-language-processing/a-journey-through-text-data-competitions)

### Inferences
- Suggested association-rule table for the report: rule (e.g. {"answer", "set"} → y>1), support, confidence,
  lift, conviction, rule count n. Add a baseline row (P(y>1) = 0.64) so lift is interpretable. Because lift is
  noisy in small databases, show n and a Wilson or bootstrap CI for confidence. Filter by minimum support
  (e.g. ≥ 15 titles) before ranking by lift. The project's existing results ("answer set" → y>1 conf 0.94;
  proceedings ≈ 0.10) fit directly into this format.
- Cluster table: cluster id, size, top-8 c-TF-IDF terms, mean rating, share y>1, and dominant venue. Optionally
  add a 2-D UMAP/t-SNE plot coloured by mean rating. This links clustering (course method) to the finding that
  labels follow topics.
- Classification/regression results: report the metric decomposition (Q, R, score), AUC(y>1), Spearman, and a
  confusion matrix of the binary selection at the tuned cutoff. Also report the reference points (select all
  0.530; perfect order 0.759), all with fold SD, because accuracy alone hides the cutoff trade-off.

### Gaps
- The original Agrawal, Imieliński & Swami (1993) / Agrawal & Srikant (1994) papers were not fetched. Cite them
  from the textbook chapter above.
- No source found for recommended small-sample confidence intervals on rule confidence specifically. The Wilson
  interval suggestion is standard statistics, not taken from an association-rule source.

---

## Summary ranking: worth one experiment?
1. **NBSVM (log-count-ratio logistic on binarised title n-grams) as an extra member.** Strongest published
   short/topical-text evidence (NBSVM-uni 87.9 vs SVM 82.6 on 20NG topic pairs). Seconds to run. Likely noise,
   but the cheapest diversity test left.
2. **mord LogisticAT replacing or adding to the logistic "expected rating" member.** Principled ordinal model,
   cheap. Ordinal loss for the classical member is untested.
3. **Rank-average / RRF (k=60) of the existing v3c members.** A 5-minute harness check. Evidence says it beats
   score fusion only for uncalibrated, diverse systems, so expect no gain.
4. Not recommended for score: LambdaMART/XGBoost-rank stacker, LDA/NMF/BERTopic features, GP/MKL, BM25,
   LightGBM-on-SVD, quantile regression, Kemeny/Condorcet. Use topic clustering + c-TF-IDF and association rules
   (with lift/conviction) for **report material** only.
