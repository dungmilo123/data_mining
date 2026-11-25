# Non-LLM scientific-domain encoders and content-based paper recommenders for a title-only reading-priority model

Context for the reader: the project's v3c blend (Ridge/SVR/kNN/logit on 6 frozen general sentence encoders + TF-IDF + metadata, plus pairwise-ranking MiniLM / bge-small fine-tunes) scores ~0.660 cross-fit. Semantic Scholar `specter_v2` vectors (title+abstract, fetched from the S2 API) were already tried: Ridge alone Spearman 0.48, but partial Spearman given v3c <= 0.06 and no score gain. Notes below separate what the sources say from what I infer for this setting. Research budget: ~17 tool calls; several questions remain partly open (see Gaps).

## 1. Scientific-domain encoders vs general sentence encoders (SciRepEval / SciDocs / licences)

### Takeaway
Scientific encoders (SPECTER, SciNCL, SPECTER2 with task adapters) beat general encoders such as E5-base-v2 and MPNet on SciRepEval by about 1-4 points on average, and the SPECTER2 **classification** and **regression** adapters add most on in-domain classification/regression formats (in-train average 56.3 -> 62.3). All candidates have permissive licences (Apache-2.0 / MIT). But the margins are small, all benchmarks use title+abstract, and none compares against bge/gte. The project already found that S2 `specter_v2` vectors add nothing given v3c. The one untried, cheap variant is to run the SPECTER2 **classification / regression adapters** (not the proximity vectors S2 serves) and SciNCL locally on titles as extra frozen members.

### Cited Findings
- SciRepEval has 24 tasks (8 new) in four formats: classification, regression, proximity, ad-hoc search. SPECTER and SciNCL "generalize poorly" across formats. Format-specific control codes or adapters beat the previous single-embedding state of the art by "over 2 points absolute". — [SciRepEval, arXiv 2211.13308](https://arxiv.org/abs/2211.13308)
- SciRepEval Table 2 (columns: in-train tasks / out-of-train tasks / all). General encoders: E5-base-v2 55.7 / 70.9 / 67.0; MPNet 49.0 / 71.0 / 65.3; SciBERT 51.5 / 60.2 / 58.0. SPECTER2 Adapters: 62.4 / 73.9 / 70.9. The paper's text says "E5 v2 and MPNet perform better than SciBERT" but are beaten by SPECTER, SciNCL and SPECTER2 Base. Downstream classification uses a linear SVM on frozen embeddings. — [SciRepEval EMNLP 2023 PDF](https://aclanthology.org/2023.emnlp-main.338.pdf) (text extracted locally from the PDF)
- SPECTER2 model card, SciRepEval in-train / out-of-train / avg: SPECTER 54.7 / 72.0 / 67.5; SciNCL 55.6 / 73.4 / 68.8; SPECTER2 Base 56.3 / 73.6 / 69.1; SPECTER2-Adapters 62.3 / 74.1 / 71.1. — [allenai/specter2 model card](https://huggingface.co/allenai/specter2)
- SPECTER2 adapters, all on top of `allenai/specter2_base`:
  - proximity (`allenai/specter2`): paper-to-paper similarity, and the default for other tasks
  - `allenai/specter2_classification`: "features for linear classifiers"
  - `allenai/specter2_regression`: "features for linear regressors"
  - `allenai/specter2_adhoc_query`: short queries

  Input is `title + tokenizer.sep_token + abstract`, max 512 tokens, CLS (first-token) pooling. Loaded with the `adapters` library. Licence Apache-2.0. — [allenai/specter2](https://huggingface.co/allenai/specter2)
- SciNCL (`malteos/scincl`): SciBERT initialisation, contrastive training on citation-graph neighbourhoods (S2ORC). Licence MIT. SciDocs average 81.9 (10-seed mean 81.8) vs SPECTER 80.0, SciBERT 59.6, Doc2Vec 66.6. MAG field-of-study F1 81.2 vs SPECTER 82.0. Recommendation nDCG 54.3 vs 53.9. Input is title [SEP] abstract (empty abstract allowed). No title-only results are reported. — [malteos/scincl](https://huggingface.co/malteos/scincl)
- Fine-tuned for scholarly publication classification, SciBERT, SciNCL and SPECTER2 reach nearly equal F1 (0.7206-0.7283), with SPECTER2 slightly ahead. — [Enriched BERT Embeddings for Scholarly Publication Classification, arXiv 2405.04136](https://arxiv.org/pdf/2405.04136)
- For hierarchical multi-label scientific classification, SPECTER2 was "the most effective baseline", but it was not compared with e5/bge. — [arXiv 2412.05137](https://arxiv.org/pdf/2412.05137)
- Closest analogue to this task (per-user paper recommendation from explicit ratings, logistic regression on embeddings; Scholar Inbox, Table 2, title+abstract, 256-d PCA). Balanced accuracy / AUC on explicit negatives:
  - TF-IDF 10k: 75.74 / 84.41
  - SPECTER2: 78.16 / 86.36
  - GTE-base: 77.92 / 86.24
  - GTE-large: 78.31 / 86.75

  So a general encoder (GTE-large) ties or slightly beats SPECTER2 on personal preference prediction. TF-IDF 10k has the best nDCG (88.67) under the random-negative protocol. — [Scholar Inbox, arXiv 2504.08385](https://arxiv.org/html/2504.08385v1)

### Inferences
- The best-matched evidence (Scholar Inbox, one user's ratings → linear head) shows SPECTER2 ≈ GTE-base/large (AUC difference ≤ 0.4 points). Expect a scientific encoder to be another roughly equal-quality member, not a better one. Gains would come from decorrelation, which the project's own S2 `specter_v2` test already measured as small (partial Spearman ≤ 0.06 given v3c).
- What has not been tried: (a) the **classification/regression adapters**. These gave the biggest SciRepEval jump on in-train classification/regression (+6 points in-train average vs Base), while S2's API serves the proximity embedding. (b) **SciNCL** run locally on `title [SEP]`. Both are BERT-base (110M) and run on CPU in minutes for 3,090 titles, so the test is cheap. Realistic expectation from the evidence: ≤ +0.002 cross-fit, i.e. inside the 0.007 noise SD.
- SciRepEval's citation-trained models live in a "paper-to-paper topical proximity" space, which is exactly the signal the project found to be redundant with title topics (citation graph experiment). This lowers the prior that they add new information.
- Older SciBERT used as a frozen mean-pooled encoder is clearly worse than sentence encoders (SciDocs 59.6, SciRepEval 58.0). It is only useful as a fine-tuning starting point, and the project's fine-tunes of larger encoders did not beat MiniLM.

### Gaps
- No found benchmark evaluates SPECTER2 / SciNCL on **title-only** input. All published numbers use title+abstract, and the models were trained with abstracts, so title-only quality is unknown.
- No head-to-head of SPECTER2 vs bge / e5-large / gte-large on SciRepEval. MTEB's scientific tasks (SciDocsRR, SCIDOCS retrieval, ArXiv clustering) were not checked within budget.
- SciDeBERTa, OAG-BERT and ColBERT-style scientific models were not checked (licences and benchmarks unverified). OAG-BERT is from a Chinese academic group, and its licence would need checking before use.
- The SciRepEval per-task breakdown of adapter vs proximity on regression tasks (e.g. citation-count or h-index style targets) was not extracted.

## 2. Content-based research-paper recommendation from one user's ratings

### Takeaway
Surveys find content-based filtering with TF-IDF dominates research-paper recommenders, but they give no clear winner. The most relevant modern system (Scholar Inbox) uses a **per-user logistic regression on (PCA-reduced) dense embeddings with added random unrated negatives and sample-class weights**, which is essentially what the project already does. I found no source that measures kNN-to-rated-items similarity features or LambdaMART against direct regression in a small single-user setting.

### Cited Findings
- Beel et al. reviewed 200+ articles: content-based filtering was used in 55% of approaches (collaborative filtering 18%), TF-IDF was the most common weighting, and comparisons between CBF and CF were inconsistent. Reproducibility and evaluation were weak (runtime reported for ~10% of approaches). — [Beel et al., IJDL 2016 preprint](https://isg.beel.org/pubs/2016%20IJDL%20---%20Research%20Paper%20Recommender%20Systems%20--%20A%20Literature%20Survey%20(preprint).pdf); [DOI](https://dx.doi.org/10.1007/s00799-015-0156-0)
- Scholar Inbox recommender:
  - logistic regression on the user's ratings over GTE-large title+abstract embeddings PCA-reduced to 256-d
  - 5k random unrated papers added as negatives, with weighted BCE (separate weights for positives, explicit negatives and random negatives)
  - active learning that samples near or above the decision boundary
  - users average 78 positive ratings
  - ablations: raising the explicit-negative weight V from 0 to 0.9 lifts specificity from 68% to 78% and balanced accuracy from 77.2% to 78.6%, while F1/nDCG fall; regularisation C=10^-1.5 is best for F1/nDCG and 10^-0.5 for balanced accuracy

  — [Scholar Inbox, arXiv 2504.08385](https://arxiv.org/html/2504.08385v1)
- Scholar Inbox: PCA to 256-d costs TF-IDF a lot (nDCG 88.67 → 83.37, AUC 84.41 → 82.28), while dense 256-d vectors keep AUC ~86. — [same](https://arxiv.org/html/2504.08385v1)
- In collaboration/paper recommendation, TF-IDF does well when lexical overlap is high but degrades when overlap drops, while embedding retrieval is more stable. — [arXiv 2607.04529](https://arxiv.org/html/2607.04529v2). An interdisciplinary-transfer study dropped TF-IDF as uncompetitive vs SciBERT-based representations (co-citation relevance). — [arXiv 2309.14984](https://arxiv.org/pdf/2309.14984)

### Inferences
- The project's design (linear and kernel heads on frozen embeddings + TF-IDF + tuned cutoff) already matches the best-documented practice. The literature offers no "missing classical trick" with a reported large gain.
- Scholar Inbox ideas that could still be tried cheaply:
  - **Background negatives:** add unlabelled test/other titles as down-weighted pseudo-negatives. Caveat: the project's test pseudo-labelling gave no gain, and a 36% base rate of rating 1 means negatives are not rare here, so the benefit is doubtful.
  - **PCA to ~256-d before the linear head.** Scholar Inbox shows it is nearly lossless for dense vectors. It could act as regularisation for concatenated multi-model features.
- kNN-similarity features (max/mean cosine to the top-rated vs bottom-rated training titles, Rocchio-style centroid differences) are the classical "user profile" representation. In an RBF-SVR + kNN ensemble they are largely already captured. Expected gain is near zero, but I found no study that measures it.

### Gaps
- No study found on per-user sample size vs method (e.g. how many ratings make LTR beat regression) for scientific papers.
- No reported comparison of LambdaMART on similarity features vs direct regression for paper recommendation.
- CiteULike/arXiv-specific content-based studies (e.g. CTR on CiteULike) were not fetched within budget. They are older (2011-2016) and mostly collaborative-hybrid.

## 3. Concept / taxonomy features (OpenAlex topics, CSO classifier, ACM CCS)

### Takeaway
Two licence-clean, offline-capable topic taggers exist:
- OpenAlex's fine-tuned mBERT topic classifier (Apache-2.0; title-only input supported; ~4.5k topics in the domain→field→subfield→topic hierarchy per OpenAlex docs, though the model card itself does not state the count).
- The CSO Classifier (Apache-2.0, unsupervised, uses the Computer Science Ontology).

OpenAlex data itself is CC0 and can be fetched for up to 100 DOIs per request. No source tests these as features for personal preference prediction, and since the project found labels follow title topics, which dense encoders already capture, the expected gain is small. The main appeal is interpretable, report-friendly features (a course "itemset / rules" angle).

### Cited Findings
- OpenAlex data is released under CC0. The snapshot is listed on the AWS Open Data Registry under CC0 and updated about monthly. — [AWS Open Data Registry: OpenAlex](https://registry.opendata.aws/openalex/); [OpenAlex help center](https://help.openalex.org/hc/en-us/articles/24396686889751)
- API access:
  - Works can be filtered by up to 100 DOIs joined with `|` in one request. — [OpenAlex developer docs](https://developers.openalex.org/api-reference/authentication)
  - Sources conflict on rate limits and keys: newer docs say a free API key is required, with $1/day of free usage (pricing introduced Feb 2026), while older docs describe 100k requests/day without authentication. — [developers.openalex.org](https://developers.openalex.org); [casrai guide](https://www.casrai.org/guides/openalex)
  - For ~3,000 papers this is ~30 batched requests either way.
- OpenAlex's topic model on Hugging Face (`OpenAlex/bert-base-multilingual-cased-finetuned-openalex-topic-classification-title-abstract`):
  - licence Apache-2.0; title-only input `"<TITLE> {title}"`; returns topic IDs with confidences
  - reported training accuracy 0.4846 at epoch 7 (no validation accuracy)
  - the card says it is NOT the full production model, which also uses journal and citation features

  — [model card](https://huggingface.co/OpenAlex/bert-base-multilingual-cased-finetuned-openalex-topic-classification-title-abstract)
- With all inputs (incl. citations), the production OpenAlex topic model reaches top-1 accuracy 0.72. — [arXiv 2408.04163 (appendix)](https://arxiv.org/pdf/2408.04163)
- CSO Classifier: Python 3, Apache-2.0, on PyPI (`cso-classifier`), needs a spaCy model; unsupervised (syntactic + semantic matching to CSO topics). v3.0 is described in IJDL 2021 as a "significant improvement over alternative methods" on a manually annotated gold standard (F1 numbers not retrieved). — [CSO Classifier page](https://skm.kmi.open.ac.uk/cso-classifier); [PyPI](https://pypi.org/project/cso-classifier/); [Salatino et al. 2021](https://link.springer.com/article/10.1007/s00799-021-00305-y)

### Inferences
- Topic-ID features are a coarse projection of the same title semantics the encoders already see. The project's earlier results point the same way: S2 graph signals, LLM topic tags and KMeans cluster target-encoding all gave partial Spearman within noise. So I expect partial Spearman ≤ 0.05 and no score gain.
- Possible decorrelated value: OpenAlex's *production* topics use venue and citation context that the title-only model lacks. But the project's citation-graph test suggests that context too is topic-redundant.
- Practical use: CSO/OpenAlex subfield labels make clean, human-readable items for the Apriori / association-rule part of the report (e.g. "Machine learning" topic → rating > 1). This satisfies a course method without claiming a score gain.
- The ACM CCS label is not available per paper from an open source I verified. I would not pursue it.

### Gaps
- No study found that uses OpenAlex/CSO/ACM topics as features for individual preference or rating prediction.
- The exact topic count and the coverage of logic/KR/verification topics (e.g. whether ASP and LPNMR-style papers get distinct topics) were not checked.
- The current OpenAlex rate limit and API-key policy conflict between sources. Check before use.

## 4. Frozen-encoder + linear/kernel-head tricks on small data

### Takeaway
Evidence is mixed and mostly from other settings:
- Whitening **hurts** classification consistently (it helps only STS similarity).
- Simple concatenation of embeddings is the best-performing way to combine representations in few-sample settings.
- PCA to ~256-d is nearly lossless for dense embeddings in paper recommendation.

I found no direct evidence for e5 `query:`/`passage:` prefixes or hidden-layer averaging on classification with modern contrastive encoders.

### Cited Findings
- Whitening degraded classification accuracy for every model and SentEval classification dataset tested, "sometimes with a large margin". It helps only on STS. — [Forooghi et al., "Whitening Not Recommended for Classification Tasks in LLMs", RepL4NLP 2024](https://arxiv.org/html/2407.12886v1)
- Whitening was originally proposed to fix anisotropy of raw BERT sentence vectors for similarity, with dimensionality reduction as a side benefit. — [Su et al. 2021, arXiv 2103.15316](https://arxiv.org/abs/2103.15316)
- In few-sample tasks, concatenating pre-trained embeddings with a simple embedding trained on the target data can beat fine-tuning, and "the simplest approach of concatenation works best". — [Liang et al. 2020, arXiv 2004.05119](https://arxiv.org/pdf/2004.05119.pdf)
- PCA to 256-d: GTE-large keeps AUC 86.75 and SPECTER2 86.36 at 256-d, while TF-IDF drops from 84.41 (10k) to 82.28 (256). — [Scholar Inbox](https://arxiv.org/html/2504.08385v1)
- SciRepEval evaluates frozen embeddings with a linear SVM (classification) and a linear head (regression). The SPECTER2 classification/regression adapters are trained so that a linear head works well on top. — [SciRepEval PDF](https://aclanthology.org/2023.emnlp-main.338.pdf); [specter2 card](https://huggingface.co/allenai/specter2)

### Inferences
- Do not whiten embeddings for the Ridge/SVR/logit heads. Mean-centering plus L2 normalisation (standard for cosine-trained encoders) is the safe default.
- A **single Ridge/SVR on the concatenation** of the 6 cached embeddings (each block z-scored, optionally PCA'd per block) is a cheap untried variant of the current per-model averaging. Liang et al. support concatenation in small data, but the project's greedy ensemble selection and NNLS stacking found the member space saturated. Expected gain: near zero, within noise.
- For e5 models, the model card recommends `query: ` for symmetric tasks and classification. This is a zero-cost check if the cached e5 embeddings were made without a prefix. I did not verify the project's current setting or find a measured effect size for this.

### Gaps
- No source found measuring hidden-layer averaging (e.g. first-last or last-4 averaging) vs last-layer pooling for *contrastively trained* sentence encoders on classification. The known gains come from raw BERT/BERT-flow-era papers, which were not fetched.
- No measured effect size for e5 prompt prefixes on title classification was found.
- MTEB scientific-task leaderboards (SciDocsRR, ArXiv/biorxiv clustering) were not consulted for the bge/e5/gte vs SPECTER2 comparison.
