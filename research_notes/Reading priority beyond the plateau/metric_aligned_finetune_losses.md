# Metric-aligned fine-tuning losses and regularisers for a small sentence-encoder ranker

Scope: changing the training objective or regularisation of the MiniLM-L6 / bge-small ranking fine-tune (2,494 noisy
ordinal labels, one big list, metric = harmonic mean of top-weighted gain Q and recall R above a cutoff). Baseline to
beat: gain-weighted pairwise logistic loss (RankNet-style), OOF Spearman 0.649, cross-fit 0.6543 as a single member,
0.6604 in the v3c blend; SD of one cross-fit score is 0.007, so a change needs about +0.005 to matter.

Evidence check: almost all published loss comparisons come from MSLR-WEB30K / Istella (tens of thousands of queries,
hand-crafted features, many short lists), and all fine-tuning-stabiliser evidence comes from GLUE-style tasks with 1k-10k
examples on BERT-base/large. Neither setting matches "one 2.5k-item list, 22-33M-param encoder, noisy 1-5 labels".
Treat every effect size below as an upper bound on what can transfer.

## Listwise and metric-surrogate losses vs pairwise RankNet

### Takeaway
On WEB30K and Istella the best listwise or metric-driven losses (NeuralNDCG, LambdaRank@max, ListNet) beat the
weakest RankNet setting by about 1-2 NDCG points (2-4 % relative). The ranking between losses changes with the
truncation setting and the dataset, and plain RMSE is in the same band. No study I found measures these losses on a
single list of a few thousand noisy, graded items. A surrogate for "recall above a cutoff plus a top-weighted gain"
does not exist ready-made. The closest practical option is LambdaRank/LambdaLoss with pair weights equal to the change
in the actual competition score when two items swap places (a custom metric delta).

### Cited Findings
- NeuralNDCG (Pobrotyn & Białobrzeski 2021) relaxes the sort inside NDCG with NeuralSort. It is evaluated on Web30K
  (136 features, 18,919 train queries, about 120 docs/query) and Istella (220 features, 23,219 train queries), using a
  Transformer-based scoring model from allRank. — [arXiv 2102.07831](https://arxiv.org/abs/2102.07831); the code is in
  [allegro/allRank](https://github.com/allegro/allRank)
- Test NDCG@5 / NDCG@10, Table 3 of the same paper. Web30K: NeuralNDCG@max 51.56 / 53.46; LambdaRank@max 51.55 / 53.47;
  RankNet@10 50.95 / 52.69; ListNet 50.75 / 52.80; RMSE 50.51 / 52.46; RankNet@max 49.84 / 51.82; ListMLE 49.81 / 51.82;
  ApproxNDCG 49.07 / 50.90; XGBoost rank:pairwise 46.80 / 49.17. Istella: NeuralNDCG-T@10 66.02 / 71.02, LambdaRank@max
  65.90 / 71.09, RankNet@10 65.75 / 70.68, ListNet 65.62 / 70.70, RMSE 65.62 / 70.76, ApproxNDCG 63.14 / 67.94, ListMLE
  59.85 / 66.24. — [arXiv 2102.07831 (PDF, Table 3)](https://arxiv.org/pdf/2102.07831)
  - Read-out: the best loss is about 1.7 NDCG@5 points above the worst RankNet setting on Web30K but only about 0.6
    above RankNet@10. On Istella the best RankNet setting is within 0.3 of the best loss. RMSE (pointwise) beats
    RankNet@max on both datasets. ListMLE and ApproxNDCG are the weakest.
- LambdaLoss (Wang et al., CIKM 2018) is a probabilistic framework for metric-driven losses. LambdaRank is a special
  configuration of it with a well-defined loss. The authors report that the metric-driven losses "significantly
  improve" state-of-the-art LTR algorithms on three public datasets. —
  [Google Research page](https://research.google/pubs/the-lambdaloss-framework-for-ranking-metric-optimization/);
  [DOI 10.1145/3269206.3271784](https://www.doi.org/10.1145/3269206.3271784)
- PiRank (Swezey et al., NeurIPS 2021) is a NeuralSort-based differentiable surrogate. It recovers the exact metric as
  the temperature goes to 0 and has a merge-sort-style divide-and-conquer extension for long lists. On MSLR-WEB30K and
  Yahoo C14 against 5 baselines it is "superior or competitive on 13 of 16 metrics" and significantly better on 9.
  The code is built on TF-Ranking. — [arXiv 2012.06731](https://arxiv.org/abs/2012.06731)
- Bruch & Bendersky (ICTIR 2019) show that the softmax cross-entropy (ListNet) loss bounds MRR and NDCG under
  binary relevance, and they explain why it works better on binary-labelled data than on graded data. —
  [Google Research page](https://research.google/pubs/an-analysis-of-the-softmax-cross-entropy-loss-for-learning-to-rank-with-binary-relevance/)
- Bruch (WWW 2021) proposes "xe-NDCG", a cross-entropy loss that is a convex bound on NDCG and consistent with it. It
  is evaluated with GBDTs on LTR benchmarks and is claimed to be better "in quality and robustness". —
  [arXiv 1911.09798](https://arxiv.org/abs/1911.09798)
- Recall@k surrogate (Patel, Tolias, Matas, CVPR 2022) is a smoothed recall-at-k for image retrieval. It depends on
  very large batches (up to 4k images) plus similarity mixup, and it is evaluated on iNaturalist, SOP, VehicleID,
  Cars and CUB. — [CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Patel_Recallk_Surrogate_Loss_With_Large_Batches_and_Similarity_Mixup_CVPR_2022_paper.html);
  [arXiv 2108.11179](https://arxiv.org/abs/2108.11179)
- "Learning to Rank when Grades Matter" (arXiv 2306.08650) notes that LTR outputs are not calibrated to grades and
  that treating grades as linear ignores that they are ordinal. It proposes a multi-objective formulation that
  optimises ranking and grade prediction jointly and "pushes the Pareto frontier" on public datasets. The abstract
  gives no numbers. — [arXiv 2306.08650](https://arxiv.org/abs/2306.08650)

### Inferences
- Expected gain from switching the loss family. On large LTR benchmarks, the gap between a good pairwise setting and
  the best listwise or metric loss is under 1 NDCG point (about 1-2 % relative). Our metric is about 0.66 with a noise
  SD of 0.007, so a 1-2 % relative ranking gain would be about +0.002-0.005 even if it transferred fully. The project
  has also measured that ranking gains (blend Spearman 0.661 → 0.672) do not turn into score gains. A
  generic NDCG surrogate (NeuralNDCG, ApproxNDCG, ListNet) is unlikely to clear +0.005.
- The single most metric-aligned option is a LambdaRank-style loss whose pair weight is |ΔS|, the change in the actual
  competition score S = HM(Q, R) when items i and j swap places in the current within-batch ranking, with the cutoff
  fixed at the batch's expected selected share (about 60 %). This puts gradient on (a) pairs that straddle the cutoff
  (they change R and Q) and (b) pairs near the top (large 1/log2 discount differences). Pairs deep inside the selected
  set or deep in the excluded tail get almost no weight, which RankNet with gain-difference weights does not do. It
  differs from the boundary-weighted loss already tried (a fixed extra weight on 1-vs->1 pairs) because the weight
  depends on the current rank positions, as in LambdaRank. Nothing published tests it on this exact metric; it is a
  hypothesis.
- Batch-as-list problem. The metric is defined over 298-row lists but a fine-tune batch has 16-64 items, so rank
  positions inside a batch are a noisy proxy. Options: (i) compute ranks against a memory bank of the scores of all
  training items from the last epoch (detached), so the 1/log2(rank+1) discount and the cutoff side use the
  "global" rank; (ii) use a larger batch with gradient accumulation of the pair-weight computation only. Option (i) is
  cheap and is the usual trick in Recall@k / Smooth-AP work, where batch size was found to matter.
- The recall@k and AP surrogates from metric learning are built for retrieval with class labels and need very large
  batches. They transfer poorly to a 2.5k-item scalar-score problem.
- ListMLE and ApproxNDCG were the weakest losses in the NeuralNDCG table. Deprioritise them.
- With heavy label noise (duplicate titles carry different labels), losses that put most weight on a few top
  positions (NDCG@5-style, ListMLE) use the noisiest information. Full-list or cutoff-centred weighting is the safer
  choice.

### Gaps
- I did not retrieve the LambdaLoss paper's per-dataset numbers (Web30K / Yahoo / Istella NDCG vs LambdaRank and
  RankNet). Only the abstract claim of a "significant" improvement was confirmed.
- I found no published comparison of listwise vs pairwise losses for fine-tuning a text encoder on one list of a
  few thousand items, or under graded-label noise. I also found no study of a loss that targets a harmonic mean of
  gain and recall.
- I did not read the PiRank paper's actual effect sizes.

## Noise-robust training for ordinal or graded labels

### Takeaway
I found no study that reports a gain from noise-robust losses (GCE, SCE, co-teaching, ELR, loss truncation) or from
CORAL/CORN heads on a text-ranking or regression task with about 2k examples. The surveys cover image classification
with synthetic noise, and the CORN paper reports gains over CORAL (both ordinal heads), not over a ranking loss. The
project already tried ordinal and binary losses and kNN-smoothed targets with no gain, which also points against this
family.

### Cited Findings
- Song et al.'s survey (arXiv 2007.08199, revised 2022) reviews 46 (v1) to 57 (v5) robust training methods in seven
  categories, including robust loss functions. The evidence base is mainly image classification. —
  [arXiv 2007.08199](https://arxiv.org/abs/2007.08199)
- Cordeiro & Carneiro's survey groups methods into noise-transition matrices, robust losses, sample weighting, sample
  selection and meta-learning. Many of them rely on the "small-loss trick": treating low-loss samples as clean. —
  [arXiv 2012.03061](https://arxiv.org/abs/2012.03061)
- CORN (Shi, Cao, Raschka; Pattern Analysis and Applications 2023) trains K-1 conditional binary tasks on nested
  subsets with the chain rule, which removes CORAL's weight-sharing constraint. The authors report a "substantial"
  improvement over CORAL. Code, logs and splits are public. — [arXiv 2111.08851](https://arxiv.org/abs/2111.08851);
  [GitHub corn-ordinal-neuralnet](https://www.github.com/Raschka-research-group/corn-ordinal-neuralnet)

### Inferences
- The "small-loss trick" (co-teaching, loss truncation) assumes the noise is concentrated in examples that look
  wrong. Here the noise is about subjective ratings (duplicate titles get different labels), so high-loss items are
  often the informative boundary cases. Dropping them is likely to remove signal near the y>1 cutoff, which is the
  part that matters most.
- For a pairwise or listwise loss, the simplest noise-robust change is to smooth the pair targets instead of using a
  hard 1: soft RankNet targets P_ij = sigmoid(α·(g_i − g_j)) with α ≈ 2-4, rather than 1 whenever g_i > g_j. This is
  "label smoothing" for pairwise losses. It costs nothing, but I found no published effect size for it on graded
  noisy data, so treat it as a cheap ablation, not a recommendation.
- A CORN head as an auxiliary task is plausible (see the multi-task section). As the main loss it amounts to the
  ordinal loss the project already tried.

### Gaps
- I did not find CORN/CORAL MAE numbers in the snippets, and I found no CORN-vs-ranking-loss comparison.
- I found no measured result for GCE/SCE, ELR, co-teaching or loss truncation on regression or ranking with about 2k
  text examples.

## Fine-tuning stabilisers for small data

### Takeaway
On BERT with 1k-6k examples, the measured gains are: re-initialising the top layers +0.4 to +4 points (largest at 1k
examples with short training, shrinking to +0.4 once training is longer); R-Drop about +0.3 Pearson on STS-B (+1.2
GLUE average); LLRD, Mixout and (pre-trained) weight decay inconsistent or none once Adam bias correction is used. SAM is
reported to help most when data is limited, but I did not verify the numbers. These are mostly variance reductions,
and the project already gets variance reduction by averaging 3 fine-tunes, so the gain left over is likely below the
+0.005 bar.

### Cited Findings
- Zhang et al. (ICLR 2021) use RTE, MRPC, STS-B and CoLA (fewer than 10k train examples) plus 1k-example
  downsamples of 8 GLUE tasks, with BERT-large and 50 seeds. They identify three problems: BERTAdam without bias
  correction, top layers that are a poor starting point, and too few training iterations. They also report that "the
  impact of [previously proposed stabilisers] diminishes significantly with our modified process." —
  [arXiv 2006.05987](https://arxiv.org/abs/2006.05987); [OpenReview/ICLR page](https://iclr.cc/virtual/2021/poster/2678)
- Table 1 of the same paper (mean ± SD over seeds). STS-B (regression, full): Standard 89.0 ± 0.6 → Re-init 89.4 ± 0.2
  (3 epochs); Standard 89.6 ± 0.3 → Re-init 89.9 ± 0.1 (longer). STS-B 1k: 84.7 ± 1.4 → 87.2 ± 0.4 (3 epochs);
  88.0 ± 0.4 → 88.4 ± 0.2 (longer). RTE 1k: 62.5 → 65.6 (3 epochs), 65.2 → 65.8 (longer). Training longer alone gave
  STS-B 1k 84.7 → 88.0. — [arXiv 2006.05987 (PDF)](https://arxiv.org/pdf/2006.05987)
- Table 2 of the same paper (all with debiased Adam, 3 epochs). STS-B: Standard 89.0 ± 0.6, LLRD 89.2 ± 0.4, Mixout
  89.2 ± 0.4, pre-trained WD 89.0 ± 0.5, WD 89.0 ± 0.6, Re-init 89.4 ± 0.2, Longer 89.6 ± 0.3, intermediate task 89.2.
  The authors: "LLRD and Mixout show less consistent performance impact. We observe no noticeable improvement using
  pre-trained weight decay and conventional weight decay." — [arXiv 2006.05987 (PDF)](https://arxiv.org/pdf/2006.05987)
- Re-init on other backbones (Table 7): it helps XLNet a lot (STS-B 86.8 ± 20.4 → 91.7 ± 0.3, mostly by removing failed
  runs) but is neutral or slightly negative for RoBERTa, ELECTRA and BART (STS-B 91.8 → 91.8, 91.8 → 92.1,
  91.7 → 91.8). — [arXiv 2006.05987 (PDF)](https://arxiv.org/pdf/2006.05987)
- The authors' code has a re-init option for the last N Transformer blocks (it requires re-initialising the pooler
  too). — [GitHub asappresearch/revisit-bert-finetuning](https://www.github.com/asappresearch/revisit-bert-finetuning)
- R-Drop (Liang et al., NeurIPS 2021): two dropout forward passes with a symmetric KL penalty (MSE for regression).
  BERT-base STS-B Pearson 89.3 → 89.6, GLUE average 82.85 → 84.06 (+1.21), RoBERTa-large +0.80 on average. —
  [arXiv 2106.14448](https://arxiv.org/abs/2106.14448)
- SAM (Bahri, Mobahi, Tay, ACL 2022) improves generalisation of T5-type models on SuperGLUE, GLUE, WebQuestions, NQ,
  TriviaQA and TyDiQA, "especially" when training data is limited, at "little" extra cost (according to the abstract;
  SAM needs about 2× compute per step). — [ACL Anthology 2022.acl-long.508](https://aclanthology.org/2022.acl-long.508);
  [arXiv 2110.08529](https://arxiv.org/abs/2110.08529)

### Inferences
- Zhang et al.'s re-init result is for BERT-large (24 layers). MiniLM-L6 has only 6 layers, so re-initialising even 1
  block removes about 17 % of the depth. Their Table 7 also shows re-init is neutral for well-behaved backbones
  (RoBERTa, ELECTRA). Expected effect here: at most the full-data STS-B size (+0.3-0.4 Pearson points), likely noise.
  It is cheap (one flag), so it is fine as a one-run ablation, but it is not a priority.
- Training longer helped in Zhang et al., but the project found 6 epochs overfits. This matches the noisy labels:
  the "longer" gain comes from clean GLUE labels.
- R-Drop is the best-evidenced regulariser that also fits a ranking loss: add λ·MSE(s¹, s²) between two dropout passes
  of the same batch to the pairwise loss. Expected gain is about the size of seed variance, and it doubles the forward
  and backward cost. It overlaps with the 3-model averaging v3c already does, so the marginal gain in the blend is
  smaller still.
- LLRD and Mixout: not worth a run given Zhang et al.'s re-evaluation.
- LoRA vs full fine-tuning: I found no head-to-head evidence for 22-33M encoders on about 2k regression or ranking
  examples. On such small models LoRA saves little compute. The project's `--freeze` runs (partial freezing) already
  probe the "fewer trainable parameters" direction and gave no gain.

### Gaps
- I did not read SAM's few-shot effect sizes, and I found no SAM result on sentence encoders below 100M parameters.
- I found no measured result for EMA, multi-sample dropout or longer warm-up on few-thousand-example regression or
  ranking with sentence encoders.

## Multi-task heads (ranking + binary y>1 + regression) on one encoder

### Takeaway
The only directly relevant evidence is qualitative: joint ranking and grade-prediction objectives "push the Pareto
frontier" on LTR benchmarks (2306.08650, no numbers in the abstract). For this metric, where the y>1 boundary carries
most of the value, a ranking loss plus a small-weight auxiliary BCE(y>1) or CORN head is the most targeted
multi-task setup. It is untested here; binary-only and boundary-weighted pairwise losses were each tried alone, not
as auxiliaries.

### Cited Findings
- The multi-objective ranking + grade-prediction formulation improves the trade-off between ranking quality and grade
  prediction compared with either alone, on several public datasets. —
  [arXiv 2306.08650](https://arxiv.org/abs/2306.08650)
- Intermediate-task transfer (MNLI → small task) was the most consistent gain in Zhang et al.'s re-evaluation (e.g.
  RTE 69.5 → 81.8), but it needs a related large labelled task. — [arXiv 2006.05987 (PDF)](https://arxiv.org/pdf/2006.05987)

### Inferences
- Proposed loss: L = L_rank + β·BCE(σ(a·s + b), 1[y>1]) with β ≈ 0.3-0.5, using the same scalar score s, or a second
  linear head on the [mean-pooled] embedding. A shared scalar ties the boundary to the score scale. This makes the
  cutoff region steeper in score space, which helps a fixed share-based cutoff only if it improves AUC(y>1). The
  current blend AUC is about 0.824. The project's finding that "perfect selection with our order reaches 0.762" says
  a gain must come through AUC(y>1), so the auxiliary BCE is aimed at the right quantity.
- A second auxiliary, a CORN head with 4 conditional logits, adds ordinal structure but probably duplicates the
  ranking signal. Lower priority.

### Gaps
- I found no paper with numbers for ranking + binary auxiliary heads on small text datasets.

## Libraries and licences

### Takeaway
allRank (Apache-2.0, PyTorch) has the widest ready-made set: ListNet, ListMLE, RankNet, ordinal, LambdaRank,
LambdaLoss (with NDCG-loss variants), ApproxNDCG, RMSE and NeuralNDCG. sentence-transformers' CrossEncoder module now
ships LambdaLoss, ListNet, ListMLE, PListMLE and RankNet losses, but they expect (query, [docs]) inputs, so a
bi-encoder or regression setup needs a constant dummy query or a direct copy of the loss code. pytorchltr is MIT
licensed. For a custom metric-delta loss, writing about 40 lines of PyTorch is simpler than adapting any library.

### Cited Findings
- allRank: Apache-2.0. Losses: ListNet (binary and graded), ListMLE, RankNet, ordinal loss, LambdaRank, LambdaLoss,
  ApproxNDCG, RMSE, NeuralNDCG. A loss is a function `loss(y_pred, y_true)` over [batch, list] tensors. —
  [GitHub allegro/allRank](https://github.com/allegro/allRank)
- sentence-transformers CrossEncoder losses: LambdaLoss, PListMLELoss, ListNetLoss, RankNetLoss, ListMLELoss and
  ADRMSELoss take inputs `(query, [doc1..docN])` with labels `[score1..scoreN]` and a 1-output model. The docs say
  "LambdaLoss is frequently used for learning-to-rank tasks". —
  [SBERT CrossEncoder loss overview](https://sbert.net/docs/cross_encoder/loss_overview.html)
- Bi-encoder (SentenceTransformer) losses for float labels are pair losses (CoSENT, AnglE, CosineSimilarity), not
  single-text regression or ranking losses. — [SBERT loss overview](https://sbert.net/docs/sentence_transformer/loss_overview.html)
- pytorchltr: MIT licence. The README example uses `PairwiseHingeLoss`. — [GitHub rjagerman/pytorchltr](https://github.com/rjagerman/pytorchltr)
- PiRank: code built on TF-Ranking (TensorFlow). — [arXiv 2012.06731](https://arxiv.org/abs/2012.06731)

### Inferences
- allRank's `lambdaLoss(y_pred, y_true, weighing_scheme="ndcgLoss2PP_scheme", k=..., sigma=1., mu=10.)` and
  `neuralNDCG(...)` can be imported or copied directly. Our setting is one list per batch (shape [1, B]), with
  y_true = rating − 1 (gain) or rating. Apache-2.0 allows commercial use (OSI), which meets the project rule.
- TF-Ranking would mean moving to TensorFlow. Not worth it.

### Gaps
- I did not open the sentence-transformers or TF-Ranking LICENSE files in this session. sentence-transformers is
  widely documented as Apache-2.0 and TF-Ranking as Apache-2.0, but verify both before citing them in the report.
- I did not check pytorchltr's last release date or full loss list (the docs are at pytorchltr.readthedocs.io).

---

## Recommended recipes (1-3 best), with expected cost

Ordering reflects plausibility of a gain that could clear the noise bar. None has direct published evidence on this
setting; all should be run with the existing cross-fit harness (`finetune_rank.py`-style tag, seed-0 folds, then
`eval_variants.py --boot 100`), replacing ft_rank in v3a and as a v3c member.

1. **Metric-delta LambdaRank (custom ΔS weights), "LambdaHM".** Loss over each batch treated as one list:
   L = Σ_{(i,j): y_i>y_j} |ΔS_ij| · log(1 + exp(−σ(s_i − s_j))), with σ = 1. Here ΔS_ij is the change in
   S = 2QR/(Q+R) when i and j swap positions. Positions come from the detached global ranks: score each batch item
   against a memory bank of all training scores from the previous epoch, rescale the rank to a 298-row list
   (r' = ceil(rank_global · 298 / N)), and fix the cutoff at the top 60 % of the list. Q uses gain (y−1)/4 · 1/log2(r'+1)
   averaged over selected items, and R = selected positives / all positives (use the expected count 0.64·298 for the
   denominator). Add a floor ε = 0.05·mean|ΔS| so that no pair gets zero weight. Hyper-parameters: as now (lr 3e-5,
   4 epochs, batch 32, warm-up 10 %); the epoch-1 memory bank is initialised from the frozen-encoder ridge prediction.
   Implementation: plain PyTorch, about 40 lines, no new dependency (or adapt allRank's `lambdaLoss` weighting hook,
   Apache-2.0). Cost: the same as the current ranking fine-tune (about 34 min OOF + 11 min test on CPU, about 3-5 min
   per fold on a T4), plus an O(B²) ΔS matrix per batch (negligible). Evidence: LambdaRank@max is tied for the best
   loss on Web30K/Istella (Table 3, arXiv 2102.07831), about 1.7 NDCG@5 above RankNet@max. The custom metric
   delta is the LambdaLoss framework's general recipe (Wang et al. 2018); its effect on this metric is untested.
2. **Ranking loss + auxiliary BCE(y>1) (+ optional R-Drop).** L = L_rank (current) + β·BCE(σ(a·s+b), 1[y>1]), with
   β = 0.3, and a, b learnable scalars on the same score. Optionally + λ·MSE(s¹, s²) over two dropout passes (R-Drop,
   λ = 1, MSE variant for regression as in arXiv 2106.14448). Cost: the BCE is free; R-Drop doubles training time
   (about 70 min OOF on CPU, about 8 min per fold on a T4). Evidence: multi-objective ranking + grades pushes the Pareto
   frontier (arXiv 2306.08650, no numbers); R-Drop +0.3 Pearson on STS-B at 5.7k examples (BERT-base). Expected:
   AUC(y>1) +0.002-0.005 at best. Probably noise after blending.
3. **Listwise softmax-CE / NeuralNDCG from allRank on whole-batch lists** (cheapest "is listwise better?" check):
   `neuralNDCG(y_pred[None], y_true[None], temperature=1, k=None)` or ListNet with y_true = (y−1)/4. Batch 64 (or
   gradient accumulation to 128) so that lists are longer. Cost: the same as the current fine-tune. Evidence: ListNet
   and NeuralNDCG@max are within ±1 NDCG point of the best RankNet setting on Web30K/Istella. Expected gain ≈ 0; mainly
   useful as a sanity check that pairwise is not leaving anything on the table.

Not recommended (evidence says the gain is at most noise here, or the method was already tried in an equivalent
form): LLRD, Mixout, (pre-trained) weight decay, longer training, ListMLE, ApproxNDCG, Recall@k/AP surrogates from
metric learning, co-teaching or loss truncation, and CORN/CORAL as the main loss. Top-layer re-init (1 block of 6)
is a cheap one-run ablation at most.
