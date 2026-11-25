# Taxonomy, concept and keyphrase features for title-based reading priority (non-LLM)

Scope: can curated-taxonomy concepts (CSO, ACM CCS, OpenAlex, arXiv categories, MAG FoS) or keyphrases
(YAKE, KeyBERT, TextRank, PatternRank) add signal beyond dense title embeddings for predicting one reader's
1-5 interest rating of KR/CAV/LICS/LPNMR/ICLP papers (train 2,494, test 596; cross-fit 0.6604, noise SD 0.007)?
Plus material for the course report (classification, regression, clustering, itemsets).

## Q1. Taxonomy / concept tools: coverage, licence, runtime, offline use

### Takeaway
The CSO Classifier is the only option that is non-LLM, offline after setup, open-licensed (code Apache-2.0,
ontology CC BY 4.0) and covers the KR/logic vocabulary (e.g. "answer set programming" is a CSO topic under
"knowledge representation" and "logic programming"). OpenAlex topics are now assigned by a fine-tuned LLM, so
they conflict with the project's no-LLM rule. ACM CCS has no usable open automatic classifier.

### Cited Findings
- **CSO Classifier, licence and inputs.** The code is Apache-2.0. Input is a dict with `title`, `abstract` and
  `keywords` (any may be omitted) or a plain string. Batch mode is `batch_run()` with a `workers` parameter.
  Modules are syntactic, semantic or both (default both). Post-processing removes outliers and adds
  super-areas ("enhancement"). — [GitHub angelosalatino/cso-classifier](https://github.com/angelosalatino/cso-classifier)
- **CSO Classifier, dependencies and size.** Python 3.11/3.12, spaCy `en_core_web_sm`, NLTK stopwords,
  rapidfuzz, igraph, gensim. The v4.0.0 word2vec model is "approximately 2GB" (256-dimensional); the pre-v4
  model was 366 MB. A cached token→CSO mapping makes `fast_classification=True` ">15x faster".
  `setup()` downloads the ontology, model, spaCy model and stopwords, so the first run needs internet. The README
  does not say whether later runs work fully offline, and gives no per-paper timing. —
  [GitHub angelosalatino/cso-classifier](https://github.com/angelosalatino/cso-classifier)
- **CSO ontology licence.** CC BY 4.0. — [CSO portal, about](https://cso.kmi.open.ac.uk/about);
  [Wikipedia: Computer Science Ontology](https://en.wikipedia.org/wiki/Computer_Science_Ontology)
- **CSO size.** "14K semantic topics and 162K relationships" (version described in the TPDL 2019 paper). —
  [Salatino et al. 2019, arXiv 2104.00948](https://arxiv.org/abs/2104.00948v1)
- **Coverage example.** "answer set programming" is a CSO topic. Super topics: knowledge representation,
  logic programming. Sub topics: action language, answer set, disjunctive logic programs, reasoning about
  actions. It links to DBpedia/Wikidata Q2852531. — [CSO topic page](https://cso.kmi.open.ac.uk/topics/answer_set_programming)
- **CSO Classifier evaluation (Salatino et al., TPDL 2019).** The gold standard has 70 papers (Semantic Web,
  NLP, Data Mining), each annotated by 3 of 21 experts (majority vote), using title + abstract + keywords.
  Precision / recall / F1:
  - CSO-C 73.0 / 75.3 / 74.1
  - syntactic only 78.3 / 63.8 / 70.3
  - semantic only 70.8 / 72.2 / 71.5
  - STM (Springer's earlier classifier) 80.8 / 58.2 / 67.6
  - TF-IDF mapped to CSO 40.4 / 24.1 / 30.1
  - LDA-100 mapped to CSO 9.4 / 19.3 / 12.6
  
  The authors say LDA topics "tend to be mostly noisy and coarse-grained". —
  [arXiv 2104.00948 (full text)](https://arxiv.org/pdf/2104.00948v1)
- **OpenAlex topics.** 4 domains → 26 fields → 252 subfields → 4,516 topics. The topic clusters were built by
  citation clustering with CWTS, and an LLM named them. As of the October 2026 classifier, topics are inferred
  from title, abstract and source name by a fine-tuned Qwen3-8B, trained on 2 M works whose topics were chosen
  by an LLM. Accuracy: primary topic matches blind AI-judge choices in 81.7% of cases (field level 89.6%), vs
  24.8% (44.0%) for the previous classifier; on arXiv papers the field matches the author-chosen category 83% of
  the time. About 10% of works have no topic. Legacy "concepts" (Wikipedia-derived, inherited from Microsoft
  Academic Graph FoS) are deprecated and no longer maintained. —
  [OpenAlex help: Topics](https://help.openalex.org/hc/en-us/articles/24736129405719-Topics)
- **Older public OpenAlex model.** A multilingual BERT fine-tuned on CWTS labels (title + abstract) is on
  Hugging Face. Its card says it is not the full production model, which also uses journal and citation
  features. The `/text/topics` endpoint for arbitrary text is deprecated and costs $0.01 per request. —
  [HF model card](https://huggingface.co/OpenAlex/bert-base-multilingual-cased-finetuned-openalex-topic-classification-title-abstract);
  [OpenAlex API reference](https://developers.openalex.org/api-reference/topics/classify-text-aboutness.md)
- **OpenAlex data licence.** CC0 is stated in the OpenAlex paper and API reference. The licence of the model
  weights was not confirmed. — [OpenAlex paper, arXiv 2205.01833](https://arxiv.org/pdf/2205.01833);
  [search summary of API reference](https://developers.openalex.org/api-reference/topics/classify-text-aboutness.md)
- **ACM CCS 2012.** This is the current revision (seventh since 1964). ACM offers only an assisted tagging tool
  for authors. The only automatic classifier found is a 2018 Buenos Aires thesis (MALLET, hierarchical), with
  no accuracy figures seen. — [ACM CCS](https://www.acm.org/publications/computing-classification-system);
  [Scherz thesis](https://bibliotecadigital.exactas.uba.ar/download/seminario/seminario_nCOM000635_Scherz.pdf)
- **arXiv-category classifiers.** One 2023 study reports that title-based subject classification "performs
  comparably to the full-text-based approach". Paperswithtopic (arXiv 2110.15721) predicts an AI sub-field from
  the title alone. No title-only accuracy for cs.LO/cs.AI was found. —
  [arXiv 2309.07020](https://arxiv.org/pdf/2309.07020); [arXiv 2110.15721](https://arxiv.org/abs/2110.15721v1)

### Inferences
- **OpenAlex.** Since late 2026, OpenAlex topics come from an LLM classifier trained on LLM labels. Using them
  (even via a public data snapshot) is arguably LLM-derived and conflicts with the user's 2026-11-24 no-LLM rule.
  Legacy MAG concepts are non-LLM but deprecated. Both are also at most title-level topic signals, like the
  Semantic Scholar metadata already tested (no gain), and fetching them per paper means an external lookup by
  DOI/title.
- **CSO, syntactic module.** This is deterministic string/n-gram matching against a fixed vocabulary, so it is
  cheap (spaCy small + rapidfuzz). It is also the variant most clearly "non-LLM, non-neural". It works on
  titles alone. Expect lower recall than the 75% reported for title+abstract, because titles carry few terms
  (not measured).
- **CSO, semantic module.** It needs the 2 GB word2vec model; the RAM fit within ≤6 GB is plausible but
  unmeasured. The 366 MB pre-v4 model is a lighter alternative if the package still supports it.
- **Expected coverage.** CSO is built from CS literature with an ML/Semantic-Web bias. KR, logic programming
  and ASP exist. Fine-grained verification topics (e.g. specific temporal logics, SMT theories) may be shallow;
  this has to be measured by the share of train titles that get ≥1 topic.

### Gaps
- Exact CSO version used by the current classifier, and the topic counts in recent releases.
- Per-paper runtime and peak RAM of the CSO Classifier on CPU; whether `run` works with no network after `setup()`.
- Coverage of CSO on CAV/LICS-style titles (no published number; must be measured locally).
- Licence of the OpenAlex classifier weights and repository.
- Accuracy of any automatic ACM CCS classifier.

## Q2. Keyphrase extraction on short titles and how to turn keyphrases into features

### Takeaway
No benchmark evaluates YAKE, KeyBERT or PatternRank on paper titles. On scholarly abstracts, POS-pattern
candidates (PatternRank) beat n-gram KeyBERT and YAKE. A 10-15-word title is already close to a keyphrase
list, so extraction mostly does noun-phrase chunking. That adds little over title TF-IDF (word 1-2-grams),
which the system already uses. Licence: KeyBERT is MIT; YAKE is AGPL-3.0 (OSI-approved and allows commercial
use, but strong copyleft).

### Cited Findings
- **PatternRank benchmark (Schopf et al. 2022).** The paper evaluates on Inspec (2,000 CS journal abstracts,
  1998-2002), with SBERT all-mpnet-base-v2 for ranking. It reports that PatternRank "outperforms all other
  approaches across all benchmarks", that "KeyBERT consistently performs worst among all approaches" (plain
  n-gram candidates), and that YAKE is the fastest but "significantly performs worse in all evaluations" than
  PatternRank. (The table's text extraction was garbled, so exact F1@N per method is not quoted here.) —
  [PatternRank, arXiv 2210.05245](https://arxiv.org/pdf/2210.05245)
- **Expert ratings on publication metadata (BibRank).** YAKE scored lowest with experts and KeyBERT near the
  top; YAKE was "the only statistical approach among the evaluated techniques". —
  [BibRank, arXiv 2310.09151](https://arxiv.org/pdf/2310.09151)
- **Titles as keyphrase sources.** Titles "are content-representative ... concise descriptions of the content
  of the document", and few projects extract keyphrases from publication titles. —
  [KERT, arXiv 1306.0271](https://arxiv.org/pdf/1306.0271)
- **Licences.**
  - KeyBERT is MIT; its README recommends all-MiniLM-L6-v2 for English. —
    [GitHub MaartenGr/KeyBERT](https://github.com/MaartenGr/KeyBERT)
  - YAKE: "AGPLv3 or commercial license" per INESC TEC; a mirror lists AGPL-3.0. The LICENSE file itself was
    not read. — [INESC TEC YAKE page](https://www.inesctec.pt/en/technologies/yake);
    [GitHub LIAAD/yake](https://github.com/LIAAD/yake)
- **Prior project results (internal, `CLAUDE.md`).** Adding keywords or TL;DR to the fine-tune input was worse.
  Enriched `keywords`/`topics`/`methods` columns added no signal beyond the title. Apriori itemsets over title
  words + venue (CBA rules / Ridge on itemset indicators) and KMeans (k=32) target encoding gave best blend
  0.6606 vs 0.6604, with bootstrap −0.0002 to −0.0030. (Project record, not an external source.)

### Inferences
- Ways to turn keyphrases into features:
  - multi-hot over phrases with support ≥ ~10 in train (rare phrases make 2,494 rows overfit);
  - fold-internal target encoding of each phrase with shrinkage, then per-title aggregation (max / mean /
    count of encoded phrases);
  - itemsets of phrases for Apriori / CBA.
- The last two are the same feature families already tested on title words (Apriori, TF-IDF), with phrases
  instead of unigrams/bigrams. The expected gain beyond the TF-IDF + embedding members is near zero.
- If any keyphrase method is used for the report, PatternRank-style POS noun-phrase chunks
  (KeyphraseVectorizers + spaCy) or plain spaCy noun chunks are more defensible than YAKE (licence, measured
  quality). This is cosmetic; it gives readable itemsets for association rules (e.g. "answer set programming" →
  y>1) rather than unigrams.

### Gaps
- No title-only keyphrase benchmark was found; no measured F1 for any method on titles.
- The licence of `pke` (TextRank/PositionRank implementations) was not verified.

## Q3. Evidence that concept/taxonomy features add to dense embeddings (effect sizes)

### Takeaway
Direct, quantified evidence is thin. Most hybrid concept + embedding recommenders report gains over older
baselines, not a clean ablation against strong sentence embeddings. On a small reviewer-expertise gold standard,
dense SPECTER-type embeddings lead on title+abstract, and simple lexical methods catch up only with full text.
Nothing found suggests taxonomy features would beat a tuned title-embedding ensemble on 2.5 k short titles.

### Cited Findings
- **Scope of the main survey.** Kreutz & Schenkel (IJDL 23:335-369, 2022) review paper recommenders released
  Jan 2019 - Oct 2021, covering methods, datasets, relevance definitions and open challenges. No pooled effect
  size for concept features is given in the parts read. —
  [arXiv 2201.00682](https://arxiv.org/abs/2201.00682v2);
  [Springer PDF](https://link.springer.com/content/pdf/10.1007/s00799-022-00339-w.pdf)
- **Xi, Zhang & Zhang 2026 (knowledge entities + title/abstract + citation embeddings).** Average precision
  27.3% at top-50, "6.7% improvement over existing approaches". This compares against baselines; no ablation
  isolating the entity features was visible in the abstract. — [arXiv 2601.19513](https://arxiv.org/abs/2601.19513)
- **Reviewer-assignment gold standard (Stelmakh et al., TMLR).** 477 self-reported expertise scores (1-5) from
  58 researchers. Pairwise misranking is 12-30% (easy pairs) and 36-43% (hard pairs). In v2, SPECTER2 is best on
  titles + abstracts, and TF-IDF matches it only with full texts. In v1, TPMS with full texts matches
  Specter+MFR. — [arXiv 2303.16750](https://arxiv.org/abs/2303.16750);
  [v2 HTML](https://arxiv.org/html/2303.16750v2)
- **Tenti et al. (UCL, domain-specific).** Ensembles of ontology categories (PICO) + Field-of-Study topics +
  text "over-performed textual features alone, either with Tf-Idf based representations or with embeddings".
  This is a medical screening task where structured labels are highly predictive (best P 97.7%, R 99.2%), so
  the setting is not comparable. — [Tenti et al. paper](https://discovery-pp.ucl.ac.uk/id/eprint/10136206/1/paper30.pdf)
- **Short-text conceptualisation, pre-BERT (Wang et al., IJCAI 2017).** A taxonomy KB maps a short text to
  concepts, which are combined with word vectors. The motivation is that when an entity is missing in a KB, no
  feature is obtained, so explicit knowledge alone is not enough. Later work (STCKA, arXiv 1902.08050; CKAN,
  EAI 2022 with SBERT features) claims gains via ablations, but no figures were visible. —
  [IJCAI 2017](https://ijcai.org/proceedings/2017/406.md); [STCKA](https://ar5iv.labs.arxiv.org/html/1902.08050);
  [CKAN](https://eudl.eu/pdf/10.4108/eai.17-5-2022.173980)

### Inferences
- The literature gains come from adding concepts to weaker text representations (word vectors, CNNs) or from
  domains with highly predictive structured labels.
- Here the labels follow title topics that six frozen encoders + TF-IDF + four fine-tunes already capture:
  blend Spearman saturates at ≈ 0.665-0.672, and S2 graph signals, SPECTER v2 and LLM topic expansions all had
  partial Spearman within the noise band given v3c. A taxonomy that maps title strings to ~14 k concepts is a
  coarser, lossy view of the same title text.
- The one plausible mechanism is hierarchical pooling: rare specific topics (e.g. "disjunctive logic
  programs") borrow strength from parents (ASP → logic programming → KR). Embedding neighbours already give
  similar pooling implicitly.
- Prior for a gain ≥ +0.005: low (my estimate, not measured).

### Gaps
- No study found that ablates CSO/OpenAlex/ACM concept features on top of sentence-transformer embeddings for
  interest or rating prediction with reported effect sizes.
- Exact ablation numbers of CKAN / STCKA / Xi et al. not retrieved.

## Q4. Hierarchical smoothing and concept-level association rules

### Takeaway
Regularised target encoding with shrinkage to the parent level is standard and well supported (Micci-Barreca
2001 explicitly blends hierarchy levels). It is the right way to use CSO concepts on 2.5 k rows if tried. No
evidence was found that concept-level association rules (CBA) beat embedding classifiers for short-text rating
prediction. Rules are mainly useful as interpretable report material.

### Cited Findings
- **Micci-Barreca 2001** (SIGKDD Explorations 3(1):27-32). Target-statistic encoding for high-cardinality
  categorical attributes. For hierarchical attributes, it blends statistics across aggregation levels (example:
  ZIP codes), shrinking sparse categories toward broader levels. —
  [CiNii record](https://cir.nii.ac.jp/crid/1360016867938549760); summaries in
  [Pargent et al. 2022](https://link.springer.com/article/10.1007/s00180-022-01207-6) and
  [arXiv 2104.00629](https://arxiv.org/pdf/2104.00629)
- **Pargent et al. 2022 (Computational Statistics).** In a benchmark, "the regularized version of target
  encoder performs well on high-cardinality features". —
  [Pargent et al. 2022](https://link.springer.com/article/10.1007/s00180-022-01207-6)
- **Internal record.** Apriori rules on title words give interpretable rules: "answer set" → y>1 with
  confidence 0.94; proceedings ≈ 0.10. No score gain.

### Inferences
- Concrete smoothing formula (for concept c with parent p(c), fold-internal):
  enc(c) = (n_c · ȳ_c + k · enc(p(c))) / (n_c + k), with root enc = global mean, k ≈ 10-20. Use the target
  P(y>1) or (y−1)/4.
  - CSO is a DAG, so for several parents use their mean.
  - Paper features: max, mean and min of enc over its concepts, the number of concepts, and a no-concept flag.
- Concept-level itemsets (CSO topic sets + venue) are a natural course-method (itemsets / association rules)
  figure for the report: support / confidence / lift of "{answer set programming} → y>1",
  "{neural networks} → y>1", "{model checking} → y=1", and so on. They read better than the earlier word-level
  rules.

### Gaps
- No published result for hierarchical concept target encoding or CBA on short-text rating prediction.

## Q5. BERTopic / c-TF-IDF without LLM: licence, small-data behaviour, report use

### Takeaway
BERTopic (MIT, per its author's ecosystem; licence not re-verified here) with HDBSCAN marks a large share of
short texts as outliers (~72-74% in two short-text studies). With k-means instead of HDBSCAN it is robust to
short documents. For 3 k titles it is useful for report figures (c-TF-IDF topic words per cluster vs mean
rating). As a feature it repeats the KMeans k=32 target encoding that already showed no gain.

### Cited Findings
- **Outliers on short text.** On multi-domain short text, HDBSCAN-BERTopic flagged a majority of documents as
  outliers (≈74% of course-evaluation responses). Coherence declines for shorter documents. Replacing HDBSCAN
  with k-means gave similar performance without outliers and was "the least susceptible to short documents". —
  [arXiv 2212.08459](https://arxiv.org/pdf/2212.08459)
- **Twitter.** An optimal BERTopic setup still left ≈72.66% of tweets as outliers. —
  [arXiv 2506.03788](https://arxiv.org/pdf/2506.03788)
- **Hyperparameters.** Pipeline performance is "highly sensitive" to hyperparameters; setting HDBSCAN
  min_samples=10 reduced outliers in a finance study. — [FinTextSim, arXiv 2504.15683](https://arxiv.org/pdf/2504.15683)
- **LDA on specific topics.** LDA topics are "noisy and coarse-grained" and unsuitable for specific topics with
  50-200 papers (CSO paper). — [arXiv 2104.00948](https://arxiv.org/pdf/2104.00948v1)

### Inferences
- For the report, the clustering course method can be shown as BERTopic with `hdbscan_model=KMeans(k≈20-30)`
  on cached MiniLM title embeddings (no UMAP needed, or UMAP to 5 dimensions with a fixed seed), labelled by
  c-TF-IDF top words. Plot cluster size against mean rating / P(y>1). This costs minutes on CPU and does not
  need an LLM (skip the `representation_model` LLM options).
- As a predictive feature it duplicates `exp_rules_clusters.py` (KMeans k=32 target encoding: no gain).

### Gaps
- BERTopic licence not verified in this session (believed MIT; check the repo LICENSE before use).
- No study of BERTopic on corpora of about 3 k short documents specifically.

---

### Recommendation (synthesis for the report writer; inference, not measured)
- **Worth one cheap experiment? Only marginally.** The expected score gain is below the +0.005 bar, for three
  reasons: titles are already modelled by six encoders, TF-IDF and fine-tunes; topic-like external signals (S2,
  SPECTER v2, enriched topics, LLM expansion, KMeans, Apriori) all failed; and the literature gains come from
  weaker text baselines.
- **What is still worth doing.** One ~1-2 h experiment, justified mainly by report value: interpretable
  hierarchical concepts and concept-level association rules covering two course methods. A small chance of
  signal comes from hierarchical pooling of rare topics.
- **Recipe (all fold-internal, seed-0 cross-fit folds, v3c harness):**
  1. `pip/uv add cso-classifier` (Apache-2.0; ontology CC BY 4.0). Run `setup()` once online. Cache the
     ontology and run on train + test titles in batch mode with the **syntactic module only** and
     `enhancement="first"` (adds direct super-areas). Use the semantic module only if RAM allows (2 GB
     word2vec). Save `artifacts/experiments/cso_title.json`. Report the coverage share of titles with ≥1 topic,
     per venue.
  2. Build the CSO ancestor closure from the ontology's superTopicOf edges. Features:
     - multi-hot over concepts with train support ≥ 10;
     - hierarchical shrunk target encoding (formula in Q4, k ≈ 10-20, target P(y>1)), aggregated per title as
       max / mean / count / no-concept flag.
  3. Gate:
     - partial Spearman of the encoding given the v3c OOF blend (noise ≈ ±0.04);
     - an added Ridge/logit member at weights 0.5 / 1.0 in the v3c blend with the cutoff re-tuned;
     - bootstrap 100 within-fold resamples;
     - adopt only with ≥ +0.005 and no worse fold (project rule).
  4. Report: Apriori over {CSO concepts + venue} transactions (min support ≈ 1%, min confidence 0.6, lift > 1.2)
     with target items y=1 / y>1, and a figure of mean rating per top-level CSO area.
- **Do not use:**
  - OpenAlex topics (now LLM-derived; also an external per-paper lookup);
  - MAG/OpenAlex legacy concepts (deprecated);
  - YAKE (AGPL copyleft; weakest measured quality);
  - ACM CCS (no open automatic classifier found).
