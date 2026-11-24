# LLM few-shot, cross-encoder and LLM-feature methods for personalised paper-relevance prediction (small, noisy, title-only data)

Scope: can LLM-based or cross-encoder methods add information that the v3c ensemble does not already have? v3c is frozen sentence-embedding regressors plus TF-IDF plus ranking fine-tunes of MiniLM ×2 and bge-small. Its cross-fit score is 0.6604, blend Spearman 0.665, AUC(y>1) 0.825, and one CV score has SD ≈ 0.007. Everything already listed as tried in `CLAUDE.md` is excluded here: frozen Qwen3-Embedding 0.6B/4B/8B, Qwen3-Emb-0.6B full fine-tune, Qwen3-Emb-4B QLoRA, Qwen2.5-0.5B yes/no topic questions, SetFit, SPECTER2/S2 graph, abstracts/TL;DR/keywords, mpnet, bge-base, MiniLM-L12.

Research budget: about 20 web searches/fetches (2026-11-24). Each claim below that cites a URL was read in that source or its search snippet. Points marked "Inference" or "extrapolation" are my reasoning and were not measured.

## 1. Few-shot / in-context learning (ICL) with retrieved (kNN) demonstrations vs fine-tuned small models

### Takeaway
Retrieved, similar demonstrations clearly beat random ones. But in the published comparisons, ICL of general LLMs does not beat small fine-tuned models on classification or rating prediction once a few hundred labels exist, and we have 2,494. ICL for personal rating prediction is only about as good as trivial averages unless the model is fine-tuned. ICL could still add a little as a *different* ensemble member. It is cheap to test because it needs no training: the OOF run costs the same as inference.

### Cited Findings
- KATE (Liu et al., "What Makes Good In-Context Examples for GPT-3?") picks demonstrations by sentence-embedding kNN to the test input. On several NLU and generation tasks it beats random demonstrations "by a significant margin", nearer neighbours give much better results than the farthest ones, and results vary a lot with the demonstrations chosen. — [arXiv 2101.06804](https://arxiv.org/pdf/2101.06804.pdf); [code](https://github.com/jiachangliu/kategpt3)
- A survey of retrieval-based demonstration selection notes that later methods also use diversity, difficulty and perplexity, and that retrieval reduces the bias of hand-picked examples. — [Survey, arXiv 2401.11624](https://arxiv.org/html/2401.11624v4)
- Kang et al. (Google, 2023) predicted 1–5 user ratings on MovieLens-1M and Amazon-Books:
  - Zero-shot LLMs (Flan-U-PaLM 540B, text-davinci-003, ChatGPT) are only on par with trivial "item/user average" baselines (MovieLens AUC 0.68–0.71 vs user-past-average 0.727).
  - 3-shot prompts raised AUC for most models but not all: Flan-U-PaLM on Amazon-Books fell from 0.768 to 0.744.
  - Fine-tuned Flan-T5-XXL (11B) as a *regressor* reached AUC 0.804 / 0.831, above a tuned Transformer+MLP (0.798 / 0.804) in AUC and MAE but not in RMSE.
  - A regression head beat a classification head for Flan-T5-Base on RMSE and AUC.
  - Only zero-shot models above about 100B parameters were reasonable.
  - Source: [Kang et al., arXiv 2305.06474](https://ar5iv.arxiv.org/html/2305.06474)
- A 2025 follow-up argues that LLM recommenders that look good at rating prediction "fail to identify users' favored and disfavored items" once user rating bias and item quality are removed by grouping users. In other words, much of the apparent skill is global popularity, not personal preference. — [arXiv 2501.13391](https://arxiv.org/html/2501.13391v1)
- Edwards & Camacho-Collados (LREC-COLING 2024) tested 16 classification datasets and found that fine-tuning smaller models still beats few-shot prompting of larger LLMs. — [ACL Anthology 2024.lrec-main.879](https://aclanthology.org/2024.lrec-main.879); [arXiv 2403.17661](https://arxiv.org/abs/2403.17661)
- Pecher, Srba & Bielikova compared 8 models on 8 classification tasks:
  - Specialised small fine-tuned models need on average only about 100 labelled samples to match or beat general LLMs using prompting or ICL.
  - Taking variance into account raises that number by about 100–200%.
  - Binary tasks need more samples.
  - Larger models are not consistently better or lower-variance.
  - 4-bit quantisation has negligible impact.
  - Source: [arXiv 2402.12819](https://arxiv.org/abs/2402.12819)
- "Fine-tuned 'small' LLMs (still) significantly outperform zero-shot generative AI models in text classification" (ChatGPT, Claude Opus, BART zero-shot). — [arXiv 2406.08660](https://arxiv.org/pdf/2406.08660)
- On *numeric* regression from in-context (x, y) examples, large LLMs (Claude 3 Opus, GPT-4, and open DBRX and Mixtral) beat all 70 kNN configurations on most synthetic datasets. The authors read this as ICL being "more complex than kNN". — [Vacareanu et al., arXiv 2404.07544](https://arxiv.org/html/2404.07544v3)
- A follow-up on real-world data argues that ICL regression mixes knowledge retrieved from pre-training with learning from the examples. — [arXiv 2409.04318](https://arxiv.org/html/2409.04318v2)
- A 2025 study fine-tuned causal LLMs on about 1.5k-example classification sets and found that zero- and few-shot prompting without parameter updates were "markedly worse than even light LoRA fine-tuning". — [arXiv 2512.12677](https://arxiv.org/html/2512.12677v1)

### Inferences
- In our setting, kNN-ICL is mostly a "soft kNN with an LLM prior". Our kNN component is already the weakest (cross-fit 0.6367), so a kNN-like signal is unlikely to be new.
- The only *new* information ICL can bring is the LLM's world knowledge of the field: for example, knowing that "stable model semantics" belongs to answer set programming, or that a title is neuro-symbolic even without the word "neural".
- The 2501.13391 critique suggests that such "knowledge" often reflects generic popularity rather than this user's taste.
- For our metric, use the logit-based P(rating > 1), i.e. 1 − P("1"), as the feature, not only the expected rating. The binary keep/exclude decision dominates the score.
- Expected value of trying it (extrapolation): small. The published evidence says it will not beat our fine-tuned models alone. Any ensemble gain must come from low correlation with v3c, and the measured gains of all such additions so far are ≤ +0.0013.

### Gaps
- I found no paper that evaluates kNN-demonstration ICL with open 7–9B models on a *single-user, explicit-rating, short-text* task, or reports ICL as an *add-on* to a fine-tuned ensemble.
- I found no published head-to-head of Qwen2.5-7B vs Llama-3.1-8B vs Gemma-2-9B for ICL rating prediction.

## 2. Open 7–9B instruct models in 4-bit on a free T4: fit and throughput

### Takeaway
A 7–9B model in 4-bit fits a 15 GB T4. vLLM runs on T4 only in fp16, not bf16. I found no reliable published T4 throughput figure, so the runtime below is an extrapolation. Our job is about 3,100 prompts of roughly 400–800 tokens each, scoring only the next-token logits (no generation). That is prefill-bound and should take well under an hour.

### Cited Findings
- vLLM needs compute capability ≥ 7.0 (T4 is 7.5). T4 has no bf16, so you must use `--dtype half`. — [vLLM forum](https://discuss.vllm.ai/t/speeding-up-vllm-inference-for-qwen2-5-vl/615/13)
- 4-bit quantisation had negligible effect on classification performance across 8 models and 8 tasks. — [Pecher et al., arXiv 2402.12819](https://arxiv.org/abs/2402.12819)
- The only T4 + Qwen2.5-7B throughput figure I found (about 58 tok/s generation at 50 concurrent requests, and about 40% lower time-to-first-token with prefix caching) comes from an internally inconsistent blog post. Treat it as unreliable. — [markaicode benchmark](https://markaicode.com/benchmarks/anthropic-api-qwen-25-t4-concurrent-load-benchmark/)
- With Qwen2.5-7B-Instruct-AWQ on vLLM, the prefix-cache hit rate rose from about 50% to 80% on repeated-prefix workloads. The GPU was not stated in the part I saw. — [arXiv 2610.22731](https://arxiv.org/pdf/2610.22731)
- Qwen3-8B appears to be Apache-2.0 according to mirrors and secondary listings, and the official repo has a LICENSE file. I did not read that file directly. — [Qwen/Qwen3-8B files](https://huggingface.co/Qwen/Qwen3-8B/tree/main); [Raschka architecture gallery](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-8b/)

### Inferences
- Throughput (extrapolation): T4 fp16 peak is about 65 TFLOPs, and a 7–8B forward pass costs about 15 GFLOP per token. Practical 4-bit prefill should therefore be about 1–2k tokens/s.
- 3,090 prompts × about 600 tokens ≈ 1.9M tokens, so about 15–35 min per pass on vLLM with a shared prompt prefix. Plain HF transformers with bitsandbytes will probably be 2–4× slower, so about 1–1.5 h.
- Each row is scored once: OOF rows use demonstrations from the other folds, and test rows use demonstrations from all of train. There is therefore no 5× multiplier.
- VRAM: about 5–6 GB of weights for 7–8B at 4-bit, plus KV cache. This fits comfortably. A 14B model at 4-bit (about 9 GB) also fits, at about half the speed.
- Licences (from my knowledge, not verified this session):
  - Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3: Apache-2.0.
  - Llama-3.1-8B: Llama 3.1 Community License, not OSI.
  - Gemma-2-9B: Gemma Terms of Use, not OSI.
  - Prefer Qwen or Mistral for licence clarity.

### Gaps
- No verified T4 prefill benchmark for 4-bit 7–8B models. Measure it on 50 prompts first.

## 3. Cross-encoders / rerankers as pointwise rating predictors or as "profile + candidate" pair encoders

### Takeaway
I found no published evidence that a cross-encoder reranker fine-tuned as a pointwise regressor beats a fine-tuned bi-encoder on small preference data. For a *single* text (venue | title), a "cross-encoder" is just another fine-tuned encoder, and we have already tried several encoder sizes without gain. The only structurally new use is pair-wise: a reranker that scores (candidate, labelled train title) similarity to drive a kNN or label-propagation regressor, or a pair model trained on "does the user rate A ≥ B".

### Cited Findings
- bge-reranker-v2-m3: Apache-2.0, 0.6B parameters, based on bge-m3 (XLM-R-large class), 512-token example truncation.
  - Fine-tuning data format is JSONL with `query`/`pos`/`neg`.
  - LLM-based siblings exist: bge-reranker-v2-gemma (gemma-2b) and minicpm-layerwise (MiniCPM-2B). Their licences are not stated on the m3 card.
  - Source: [HF model card](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- Few-shot intent classification (EACL 2023): a cross-encoder trained with episodic meta-learning gave the best results across datasets. Bi-encoders are cheaper because candidate representations can be cached. — [Mesgar et al., ACL Anthology 2023.eacl-main.135](https://aclanthology.org/2023.eacl-main.135/)
- Trans-Encoder: cross-encoders converge in far fewer epochs than bi-encoders (3 vs 15 on binary tasks). This is a training-cost observation, not an accuracy comparison. — [arXiv 2109.13059](https://arxiv.org/pdf/2109.13059)

### Inferences
- A pair-based "kNN with cross-encoder similarity" uses a different similarity function from cosine on bi-encoder embeddings. That is the only place a reranker could add something.
  - Score the top-50 bi-encoder neighbours with bge-reranker-v2-m3.
  - Predict a weighted average of their labels.
- But our kNN component is the weakest, and label-derived graph signals (S2 coupling kNN) already proved redundant given v3c. Expected gain is ≈ 0 (extrapolation).
- A pairwise "user prefers A over B" cross-encoder is a ranking loss on pairs, which we already approximate with the pairwise fine-tunes.

### Gaps
- No source on cross-encoder vs bi-encoder for *regression* or *personal preference* on small data.
- No licence check for ms-marco-MiniLM cross-encoders in this session (believed Apache-2.0).

## 4. LoRA fine-tuning of decoder LLMs as classifiers/regressors on about 2.5k short texts

### Takeaway
At 1.5–1.7k training examples, LoRA/QLoRA decoder LLMs with a last-token classification head *match* fine-tuned BERT-class encoders (±0.01 F1) but do not clearly beat them, and they are about 20× slower at inference. Our own Qwen3-Emb-4B QLoRA run (best single model, blend gain within noise) is consistent with this. A further decoder LoRA *on the same title-only input* is unlikely to help. Only a different *input* (e.g. retrieved neighbours with labels in the prompt) would make it a new model.

### Cited Findings
- 2025 study (single 24 GB L4, 4-bit NF4 + LoRA):
  - Datasets: CLV with 1,481 train examples (5 classes) and WIPO with 1,731 train examples (14 labels).
  - F1 (CLV / WIPO):
    - Llama-3.2-3B with a last-token embedding head: 0.860 / 0.785.
    - Llama-3.1-8B: 0.847 / 0.794.
    - ModernBERT-base: 0.852 / 0.806.
    - PatentBERT: 0.854 / 0.801.
  - Instruction-tuned Mistral-7B-Instruct reached 0.846 on WIPO, so the authors' claim that the embedding head is better is only partly supported by their own tables.
  - Inference: BERT about 91 samples/s vs about 4.5 samples/s for a 1B LLM.
  - LoRA rank 16 was a small, stable gain over rank 8.
  - Source: [arXiv 2512.12677](https://arxiv.org/html/2512.12677v1)
- Fine-tuned Flan-T5-XXL (11B) as a rating regressor beat tuned supervised models in AUC/MAE but not RMSE, and regression beat classification heads. — [Kang et al.](https://ar5iv.arxiv.org/html/2305.06474)
- A Hugging Face walk-through compares LoRA sequence classification of RoBERTa-large, Llama-2-7B and Mistral-7B on disaster tweets (about 6k training examples). It is not a small-data study. — [HF blog](https://huggingface.co/blog/Lora-for-sequence-classification-with-Roberta-Llama-Mistral)

### Inferences
- At our data size the bottleneck is label noise and the binary boundary, not model capacity. Published decoder-vs-encoder deltas (about ±0.01 F1) are of the same order as our noise.
- A "retrieval-augmented fine-tune" is structurally different from what was tried. Here the decoder is QLoRA-trained on a prompt containing the k nearest *other-fold* train titles with their ratings, plus the candidate. The model learns *how much to trust neighbours vs its own topic prior*.
  - I found no paper testing this for rating prediction (extrapolation).
  - With k = 8 short titles the input grows about 10× (to about 250 tokens). The Qwen3-Emb-4B QLoRA took about 1 h at about 25 tokens, so a 4B model is not feasible on a free T4. Use Qwen3-0.6B/1.7B or Qwen2.5-1.5B instead.

### Gaps
- No published variance-across-seeds numbers for decoder LoRA at 2.5k examples. Pecher et al. only say larger models are not lower-variance ([arXiv 2402.12819](https://arxiv.org/abs/2402.12819)).

## 5. LLM-generated features (taxonomy tags, "what is this title about" explanations) for a classical model

### Takeaway
The strongest evidence that LLM-generated text adds signal for scientific papers is TAPE (ICLR 2024). On arXiv papers, LLM explanations encoded by a fine-tuned LM clearly improved node classification, and also worked on post-cutoff papers. But TAPE used title *and abstract*, a much larger model (GPT-3.5), a generic (not personal) label, and thousands of labels. Our own 0.5B, 18-question attempt showed no partial signal. A 7B model with free-form expansions or an open taxonomy is the untested part.

### Cited Findings
- TAPE (He et al., ICLR 2024) prompts GPT-3.5 for a zero-shot prediction *and an explanation* per paper. Fine-tuned DeBERTa encoders on original text, explanations and predictions give three feature sets for a GNN.
  - On ogbn-arxiv, an MLP with TAPE features reached about 75.9% vs 53.4% for shallow features. With RevGAT it reached about 77.5%, vs 73.5% for zero-shot LLM and 73.6% for previous LM methods.
  - On tape-arxiv23 (post-cutoff papers), the LLM alone got 73.56% and TAPE 84.23%.
  - Source: [arXiv 2305.19523](https://arxiv.org/html/2305.19523v4); [code](https://github.com/XiaoxinHe/TAPE)
- Scholar Inbox used a Qwen LLM only to *name* topic clusters for its map, not as a recommendation feature. — [arXiv 2504.08385](https://arxiv.org/html/2504.08385v2)

### Inferences
- The TAPE gain is mainly LLM *subject-area* knowledge mapped onto arXiv categories. That category structure is a public, generic target that the LLM partly memorised.
- Our target is one user's taste within logic/KR venues. The title-topic signal it depends on is already captured by six embedding models plus fine-tunes. Expected gain is small (extrapolation).
- An LLM expansion such as "this paper is about neural networks for answer set programming; subfield: neuro-symbolic AI" adds field knowledge for *short or jargon-heavy titles*, e.g. "On the Semantics of Strong Negation in Disjunctive Programs".
  - The test: embed the expansion and fit Ridge, or concatenate "venue | title | expansion" into the ranking fine-tune.
  - Abstracts hurt here. Expansions are shorter and more topical, but may hurt for the same reason (dilution). This must be measured, not assumed.
- The previous Qwen2.5-0.5B experiment ran only on a partial subset (1,152 rows) with a tiny model. A 7B model and a generic taxonomy are a legitimately different test. But the prior result (partial Spearman within ±0.05) argues for low expectations.

### Gaps
- No study found that adds LLM topic tags or expansions to a strong embedding ensemble for *title-only* personal relevance and reports the incremental gain.

## 6. Personalised paper recommendation from one user's explicit ratings: what works with title/content only

### Takeaway
Production and academic systems for single-user explicit feedback use *content embeddings + a linear classifier per user*: Scholar Inbox uses GTE-large + logistic regression, and arxiv-sanity uses TF-IDF + SVM. TF-IDF remains competitive. No published system in this space reports that an LLM or cross-encoder beats this. Our v3c is already a stronger version of that recipe.

### Cited Findings
- Scholar Inbox (ACL 2025 demo; 800k ratings from 14.3k users):
  - Model: per-user logistic regression on GTE-Large title + abstract embeddings (PCA to 256 dims) with weighted BCE and about 5k random unrated papers as extra negatives.
  - Comparison (Table 2, AUC): GTE-Large 86.75, GTE-Base 86.24, SPECTER2 86.36, TF-IDF-10k sparse 84.41. TF-IDF had the best nDCG (88.67 vs 85.83).
  - Fine-tuned models and LLM recommenders were not evaluated. Users have on average about 78 positive ratings.
  - Source: [arXiv 2504.08385](https://arxiv.org/html/2504.08385v2); [ACL 2025.acl-demo.30](https://aclanthology.org/2025.acl-demo.30)
- arxiv-sanity-lite (MIT licence) recommends papers per tag with "SVMs over tfidf features of paper abstracts". — [GitHub karpathy/arxiv-sanity-lite](https://github.com/karpathy/arxiv-sanity-lite)
- Beel et al.'s survey of research-paper recommenders (IJDL 2016): 55% of approaches used content-based filtering, 18% collaborative filtering and 16% graph-based. TF-IDF was the most common weighting scheme. — [Beel et al. preprint](https://isg.beel.org/pubs/2016%20IJDL%20---%20Research%20Paper%20Recommender%20Systems%20--%20A%20Literature%20Survey%20(preprint).pdf); [DOI 10.1007/s00799-015-0156-0](https://dx.doi.org/10.1007/s00799-015-0156-0)
- Kang et al.: LLMs without task training trail supervised recommenders, which have the interaction statistics. — [arXiv 2305.06474](https://ar5iv.arxiv.org/html/2305.06474)

### Inferences
- The field's best practice for one user with explicit ratings is exactly our baseline family. The difference between embedding models in Scholar Inbox is ≤ 0.5 AUC points, which matches our experience that encoder choice saturates.

### Gaps
- No published single-user title-only benchmark comparing LLM ICL or LLM fine-tunes against embedding + linear models.

## 7. How to add such a model to the ensemble, and what gain is realistic

### Takeaway
Add any new model as a calibrated extra component of the v3c average and accept it only if it shows independent signal *and* a bootstrap gain. Given the project's history (every addition +0.0002 to +0.0013, SD 0.007) and the literature above, a realistic gain from any single LLM/cross-encoder add-on is 0 to +0.003 cross-fit. That is not distinguishable from noise with 2,494 rows.

### Cited Findings
- Fine-tuned specialised models already match or beat general LLMs after about 100 labels (×2–3 with variance). — [arXiv 2402.12819](https://arxiv.org/abs/2402.12819)
- Zero-/few-shot LLM rating predictors are close to trivial baselines, and their skill partly reflects item popularity rather than personal preference. — [arXiv 2305.06474](https://ar5iv.arxiv.org/html/2305.06474); [arXiv 2501.13391](https://arxiv.org/html/2501.13391v1)

### Inferences
- Protocol (matches the existing tooling in `CLAUDE.md`):
  1. Produce OOF predictions on the seed-0 5 folds, using only other-fold rows for retrieval, demonstrations, training and calibration. Produce test predictions from a full-train fit or full-train retrieval.
  2. Screen cheaply first: partial Spearman with the label given the v3c OOF blend, and partial AUC(y>1). Proceed only if the partial Spearman is clearly outside the ±0.04 noise band.
  3. Add it as a weighted component (`experiments/eval_variants.py ... --add NAME:W --boot 100 --ref v3c`). Require a bootstrap win rate of at least about 80% and a gain at least as large on each fold before considering a new container.
  4. Because the binary decision dominates, also check whether the component changes the *selected set* (the 349/355 shared-selection style comparison), not just Spearman.
- Prior for the candidate ICL member: it will correlate strongly with the kNN and fine-tune components through the retrieved labels. The incremental part is the LLM's topic prior, which the 18-question experiment already suggested is redundant.

### Gaps
- No literature quantifies ensemble add-on gains for LLM members on top of near-ceiling text ensembles. The estimate above rests on this project's own history.

## Concrete candidates for this project

Common rules for all candidates:
- Seed-0 5-fold cross-fit.
- OOF predictions for train rows use only the other four folds for retrieval, demonstrations, training and calibration. The test file is produced from all 2,494 train rows.
- Never retrieve a row as its own demonstration, and drop exact-duplicate titles of the query from its demonstration pool, in OOF and test alike, so both behave the same way.
- Save outputs as `artifacts/oof/<name>_{oof,test}.npy` plus `_meta.json` so `eval_variants.py --add` can score them.
- Report partial Spearman, partial AUC(y>1), cross-fit score, and bootstrap vs v3c (100 resamples).
- All runtimes below are extrapolations, not measurements. Benchmark 50 prompts first.

### C1. kNN-demonstration ICL with logit-based scoring (training-free)
- **Method:**
  - For each query title, retrieve k = 16–24 nearest train titles (allowed folds only) by an existing embedding, e.g. the cached bge or e5 vectors.
  - Prompt: "A researcher rated papers from logic/KR conferences 1–5 (1 = do not read). Ratings: <venue | title → r> ×k. Rate: <venue | title> →". Sort demonstrations by similarity, nearest last.
  - Read next-token logits over "1"–"5". Output E[r] and P(r > 1) = 1 − p("1").
  - Optional variant: add 10 fixed "profile" demonstrations, stratified by label, to give the user's global taste.
- **Model:** Qwen2.5-7B-Instruct or Qwen3-8B (Apache-2.0; Qwen3-8B licence seen via mirrors, check the LICENSE file) in AWQ/4-bit, fp16 compute on T4. Fallback: Mistral-7B-Instruct-v0.3 (Apache-2.0, unverified this session).
- **Why it might add information:** it combines neighbour labels non-linearly with the LLM's field knowledge, which is the one thing our encoders may lack for jargon titles. Published ICL regression beats kNN on synthetic data ([2404.07544](https://arxiv.org/html/2404.07544v3)).
  - Counter-evidence: ICL trails fine-tuned small models ([2403.17661](https://arxiv.org/abs/2403.17661), [2402.12819](https://arxiv.org/abs/2402.12819)), and few-shot rating prediction is close to trivial baselines ([2305.06474](https://ar5iv.arxiv.org/html/2305.06474)).
- **Cost:** 3,090 prompts × about 500–700 tokens, about 2M prefill tokens, no generation. About 0.3–0.6 T4-hours with vLLM, or about 1–1.5 h with HF + bitsandbytes. About 6–8 GB VRAM.
- **Test:**
  1. OOF: for each fold f, query rows are fold f and demonstrations come from folds ≠ f. Test: demonstrations come from all train.
  2. Calibrate E[r] or P(r>1) with the existing per-fold calibration map. Screen partial Spearman and partial AUC given v3c.
  3. Then run `eval_variants.py --ref v3c --add icl_q7b:W` for W in {0.5, 1, 1.5}, with `--boot 100`.
  4. Also test a "zero-shot, k = 0" run (cheap) to separate the LLM prior from the neighbour labels.
- **Priority:** medium. It is the only training-free candidate, it is cheap, and it is a genuinely different model class. Expect ≤ +0.003.

### C2. LLM topic expansion (TAPE-style) embedded or fed to a classical model
- **Method:** prompt a 7–8B instruct LLM *zero-shot* for each title (train and test). Labels are not used at all, so there is no leakage and no fold dependence. Ask for a 1–2 sentence plain description plus 3–5 arXiv/ACM CCS subject tags. Then try three variants:
  - (a) Embed the expansion with an existing encoder (MiniLM/bge-small) → Ridge/SVR as an extra component.
  - (b) Use the tags as a multi-hot vector → logistic/Ridge, a course method.
  - (c) Use "venue | title | tags" as fine-tune input for one ranking-loss MiniLM run.
- **Model:** Qwen2.5-7B-Instruct / Qwen3-8B (Apache-2.0), 4-bit, greedy decoding, fixed seed. Store outputs in `artifacts/llm_expansions.jsonl` for reproducibility, since reproducing the generation depends on the vLLM/HF version.
- **Why it might add information:** it injects external field knowledge, which TAPE shows helps for scientific papers ([2305.19523](https://arxiv.org/html/2305.19523v4)). It differs from the earlier 18-question 0.5B attempt in model size (7B vs 0.5B), open taxonomy and full coverage.
- **Cost:** 3,090 generations × about 60 output tokens. About 0.3–0.5 T4-hours with vLLM batching (extrapolation), about 6 GB VRAM. Variants (a) and (b) then run on CPU in minutes. Variant (c) is about 35 min of CPU fine-tuning with the existing `finetune_rank.py` (needs a `--text` option, i.e. a code change).
- **Test:** the features are label-free, so OOF and test are produced by the standard `oof_cache.py`-style 5-fold fit of Ridge/SVR on the new features plus a full-train fit. Screen with partial Spearman, then `--add`. For (c), compare against ft_rank with the same seed to isolate the input change.
- **Priority:** medium. Cheapest on GPU, and the features are reusable for the report. Prior evidence from abstracts and the 18 questions suggests it will be neutral.

### C3. Retrieval-augmented QLoRA classifier: a small decoder that reads neighbours' labels
- **Method:** like C1, but fine-tuned.
  - QLoRA a small decoder with a regression or 5-way head, or a ranking loss on the last token.
  - Input: k = 8 nearest *allowed-fold* train titles with ratings, plus the candidate.
  - During training, retrieve neighbours for each training row from the training folds only, excluding the row itself (leave-one-out within the fold's training set).
- **Model:** Qwen3-1.7B or Qwen2.5-1.5B (Apache-2.0, unverified this session). 4B is too slow with about 250-token inputs on a free T4.
- **Why it might add information:** the model learns how much to trust neighbour labels vs content, which neither the kNN (fixed weighting) nor the fine-tunes (no label context) do. Fine-tuned LLM rating regressors beat supervised baselines in AUC in [2305.06474](https://ar5iv.arxiv.org/html/2305.06474), but there with user/item histories, not retrieval. No direct evidence found.
- **Cost (extrapolation):** about 2.5k × 250 tokens × 2–3 epochs × 6 fits (5 folds + full). Roughly 2–4 T4-hours at 1.5B, probably two Colab sessions, about 8–10 GB VRAM.
- **Test:** standard: 5 fold fits → OOF, then a full-train fit → test (test neighbours from all train). Fix seeds. Use the same `--add` and bootstrap evaluation.
- **Priority:** low. It is the most expensive, has the highest variance, and there is no published support at this scale.

### C4. Cross-encoder reranker as the similarity function for a kNN regressor
- **Method:**
  - For each query, take the top-50 neighbours by cosine on an existing embedding (allowed folds only).
  - Rescore the (query title, neighbour title) pairs with a zero-shot reranker.
  - Predict the softmax-weighted (temperature tuned on inner folds) mean of neighbour ratings and P(r > 1).
- **Model:** BAAI/bge-reranker-v2-m3 (Apache-2.0, 0.6B) ([card](https://huggingface.co/BAAI/bge-reranker-v2-m3)).
- **Why it might add information:** a different, more fine-grained topical similarity than bi-encoder cosine ([Mesgar et al.](https://aclanthology.org/2023.eacl-main.135/) found cross-encoders best in few-shot intent classification).
- **Cost:** about 155k short pairs. Roughly 10–20 min on T4 fp16, or about 1–2 h on CPU (extrapolation). About 2 GB VRAM.
- **Test:** OOF per fold with neighbours from other folds, test with neighbours from all train. Then use `--add` against v3c, or as a *replacement* for the knn component.
- **Priority:** low. The kNN component is already the weakest, and the label-derived neighbour signals (S2 coupling kNN, ID neighbours) were redundant given v3c.

### Not recommended (evidence against, or already covered)
- Fine-tuning bge-reranker-v2-m3 or ms-marco MiniLM cross-encoders as *single-text* pointwise regressors on "venue | title". These are just more encoder fine-tunes, and the project has already tried several encoders (mpnet, bge-base, MiniLM-L12) at no gain.
- Decoder LoRA with a classification head on the title alone. This is essentially the Qwen3-Emb-4B QLoRA already run, and published decoder-vs-encoder deltas at 1.5k examples are about ±0.01 F1 ([2512.12677](https://arxiv.org/html/2512.12677v1)).
- Zero-shot LLM rating without demonstrations, *as a standalone model*. Published results put it near trivial baselines ([2305.06474](https://ar5iv.arxiv.org/html/2305.06474)). Run it only as the k = 0 ablation in C1.
- Paid closed APIs (GPT/Claude) for ICL. Not needed given the evidence, and their reproducibility and licence status conflict with the grading rules.

**Bottom line:**
- The literature does not support the expectation that LLM ICL, cross-encoders or decoder LoRA will beat a fine-tuned-encoder + classical ensemble at 2.5k noisy, single-user, title-only labels.
- At most they can add a decorrelated member worth about 0 to +0.003 cross-fit, which is below the 0.007 SD of one cross-fit score.
- If any GPU time is spent, C2 (label-free LLM expansions, about 0.5 T4-h) and C1 (kNN-ICL logits, about 0.5–1.5 T4-h) give the most information per hour. Both fit in one free Colab session.
