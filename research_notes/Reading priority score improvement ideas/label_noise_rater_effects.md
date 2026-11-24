# Single-rater label noise, sequential (order) effects in relevance ratings, and noise-robust learning for small ordinal data

Scope note: the literature findings below come with a source link each. Local measurements (marked **[local]**) are my own
read-only checks on `datasets/*.csv` and `artifacts/oof/*_oof.npy` on 2026-11-24 (no training). They use an in-sample
linear stack of the 7 v3c components (ridge, svr, knn, logit, ft_rank, ft_rank_s100, ft_rank_bges), not the exact v3c
calibrated blend, so treat them as diagnostics, not cross-fit scores. Everything marked "Inference" is my
extrapolation.

**[local] data geometry checks (read-only):**
- Train ids 0..3093 and test ids are one contiguous id sequence (3,090 unique ids; 99.9% of consecutive ids differ by 1).
  Test rows are interleaved in it: test share per venue cav 25.2%, kr 18.6%, lics 23.6%, lpnmr 24.2%, iclp 0%.
- Test rows in runs: 317 single test rows, 80 runs of 2, 27 of 3, 7 of 4, 2 of 5. 91.4% of test rows have at least one
  train row directly next to them inside the same venue-year block, and 52.9% have train rows on both sides.
- 46 venue-year blocks, median size 72.5 rows. Venue-year means explain R^2 = 0.12 of the raw label (in-sample).
- Lag-k autocorrelation in combined id order inside venue-year (train-train pairs):

  | series | k=1 | k=2 | k=3 | k=5 | k=10 | k=20 | k=40 |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | raw label | +0.255 | +0.141 | +0.119 | +0.146 | +0.140 | +0.109 | +0.065 |
  | residual of 7-model stack | +0.140 | +0.049 | -0.023 | +0.043 | +0.002 | -0.032 | -0.007 |
  | residual minus leave-one-out block mean | +0.120 | +0.024 | -0.046 | +0.022 | -0.017 | -0.047 | -0.020 |

  So the raw-label autocorrelation is long-range (topic clustering, which the text models already capture), while the
  residual autocorrelation is **very short-range** (lag 1, a little at lag 2, nothing from lag 3 on). Venue-year
  block means carry only 2.2% of the residual variance, so this is not a block-level severity shift.
- Regressing the residual on the previous row's residual and previous row's prediction: coefficients +0.139 (previous
  residual) and +0.082 (previous prediction), n = 2,021. The sign is **positive** (assimilation), not negative
  (contrast / gambler's fallacy).
- Upper-bound test of an AR(1)-style residual correction (each train row gets `p + c * sum of residuals of its two
  immediate combined-order neighbours that are train rows from a different fold`; 86.5% of train rows have at least one
  such neighbour): Spearman 0.6678 → 0.6748 at c = 0.10 (fitted c = 0.131), AUC(y>1) 0.8260 → 0.8280. In-sample, one
  parameter, no cutoff re-tuning: an optimistic estimate.

## 1. What is known about sequential dependencies in relevance and rating judgments, and how large are they?

### Takeaway
Order effects in human relevance and rating judgments are well documented (threshold priming, assessor drift between
early and late judgments, assimilation and contrast to the previous item, rater drift over a scoring session). Typical
sizes are small: a few percentage points of decisions, or a few hundredths of a correlation. Contrast and gambler's
fallacy effects push the next judgment *away* from the previous one. Rating-scale assimilation pulls it *toward* the
previous response. Our rater shows the second kind (positive residual lag-1 ≈ +0.12 to +0.14), which fits the
response-bias / serial-dependence literature.

### Cited Findings
- Threshold priming (Scholer, Kelly, Wu, Lee, Webber, SIGIR 2013, pp. 623–632): assessors who first saw only
  non-relevant documents later gave *higher* average relevance scores than those first shown moderately or highly
  relevant documents. Assessors high in need-for-cognition agreed more with expert judges. The authors recommend showing
  documents from several relevance levels early to calibrate thresholds — [RMIT repository](https://research-repository.rmit.edu.au/articles/conference_contribution/The_effect_of_threshold_priming_and_need_for_cognition_on_relevance_calibration_and_assessment/27384216); [dblp](https://dblp.dagstuhl.de/rec/conf/sigir/ScholerKWLW13.html)
- LLM relevance judges also show threshold priming, with strength and direction depending on batch set-up. One
  LLaMa2-70B condition went the opposite way to Scholer et al. — [Chen et al., arXiv 2409.16022](https://arxiv.org/html/2409.16022v2)
- Scholer, Turpin and Sanderson (SIGIR 2011) compare judgments made early and late in the assessment process and report
  a consistent influence across most of the test collections they examined. They note that earlier work on assessor
  error did not measure assessors' self-consistency — [PDF](https://marksanderson.org/files/papers/sigir2011-scholer.pdf); [dblp](https://dblp.org/rec/conf/sigir/ScholerTS11)
- Damessie and colleagues (ICTIR 2016 and later) report that document presentation order has a substantial effect on
  assessor agreement. An ordering designed to help assessors separate relevant from non-relevant documents was more
  robust across topic types. Eisenberg and Barry (1988) had already found that judgments depend on presentation
  order — [RMIT repository](https://research-repository.rmit.edu.au/articles/conference_contribution/Presentation_Ordering_Effects_On_Assessor_Agreement/27582528); [dblp ICTIR 2016](https://dblp1.uni-trier.de/rec/conf/ictir/DamessieSJC16.html); [arXiv 2211.00981](https://arxiv.org/pdf/2211.00981)
- Eickhoff, "Cognitive Biases in Crowdsourcing" (WSDM 2018, pp. 162–170), measures the prevalence and effect size of
  common cognitive biases, including anchoring, on a standard relevance-judgment task and their effect on label quality
  and system evaluation. I could not reach the full text to quote effect sizes — [WSDM 2018 PDF](https://health-nlp.pages.dev/files/pubs/wsdm18.pdf); [Draws et al., HCOMP 2021 checklist](https://ojs.aaai.org/index.php/HCOMP/article/view/18939)
- Gambler's fallacy (Chen, Moskowitz and Shue, QJE 2016 / NBER w22026): decisions are negatively autocorrelated
  independent of case merits, for asylum judges, loan officers and umpires. Asylum judges are 3.3 percentage points
  more likely to reject if they approved the previous case. In some samples more than 5% of decisions are reversed, up
  to 9% for moderate loan officers under flat incentives. The effect is stronger for moderate and inexperienced
  decision-makers, after streaks, when cases are similar or close in time, and when accuracy incentives are weak —
  [NBER w22026](https://www.nber.org/papers/w22026); [NBER Digest](https://www.nber.org/digest/jun16/gamblers-fallacy)
- Contrast effects: in speed dating a more attractive previous partner lowers the chance of a "yes" to the next one. The
  effect is limited to recent interactions, consistent with a perceptual error rather than learning or quotas — [Bhargava & Fisman, REStat 2014](https://ideas.repec.org/a/tpr/restat/v96y2014i3p444-457.html).
  Investors see today's earnings news as better if yesterday's surprise was bad — [Hartzmark & Shue, "A Tough Act to Follow"](https://www.aqr.com/Our-Firm/AQR-Insight-Award/2016/A-Tough-Act-to-Follow-Contrast-Effects-in-Financial-Markets)
- Serial dependence in subjective ratings: attractiveness ratings are pulled toward the previous *response*
  (assimilation) while being pushed away from the previous *stimulus* (contrast). Both run at once (Kramer et al.).
  Whether the effect is perceptual or a response bias is debated. Familiarity weakens it, and with diverse stimulus
  sets sequential dependence does not change the variance of beauty ratings — [PMC5995378](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5995378/); [PMC5214899](https://pmc.ncbi.nlm.nih.gov/articles/PMC5214899); [PMC10167148](https://pmc.ncbi.nlm.nih.gov/articles/PMC10167148)
- Peer review and panels: a randomized evaluation order in R&D project selection showed a causal sequence effect on
  funding decisions — [Organization Science 2021](https://pubsonline.informs.org/doi/10.1287/orsc.2020.1413). Expert
  evaluators of early-stage ventures change their judgments with evaluation position — [Management Science](https://pubsonline.informs.org/doi/fpi/10.1287/mnsc.2021.4132).
  In replicated NIH-style panels, the outcome depended more on which reviewer got the grant than on the proposal — [Pier et al. 2018 PNAS](https://psych.wisc.edu/Brauer/BrauerLab/wp-content/uploads/2014/04/Pier-et-al.-2018-PNAS-NIH-grant.pdf)
- Rater drift in psychometrics: "differential rater functioning over time" (DRIFT) covers primacy/recency,
  centrality/extremism changes, and practice/fatigue — [Wolfe, Moulder & Myford 2001, ETS](https://ets.org/research/policy_research_reports/publications/article/2001/hhqf.html).
  Some raters' accuracy or category use changed significantly during scoring — [Myford & Wolfe 2009](https://iro.uiowa.edu/esploro/outputs/journalArticle/Monitoring-Rater-Performance-Over-Time-A/9985123700002771)

### Inferences
- The positive residual lag-1 in our data (+0.12 to +0.14, gone by lag 3) matches *response assimilation* (the next
  rating is pulled toward the previous rating) or a local "these two papers belong together" effect. It does not match
  the gambler's fallacy or contrast effects, which predict a *negative* sign.
- The literature's effects shift a few percent of decisions or a few hundredths of correlation. Our lag-1 residual
  correlation is in that range. Even a perfectly modelled effect of this size can only recover a small share of
  residual variance (see Q2).
- Threshold priming (early documents set the threshold for a whole session) predicts block-level or early-vs-late
  offsets. Our block means explain only 2.2% of residual variance, so a session-level severity shift is at most a weak
  part of the story here **[local]**.

### Gaps
- I could not get the exact effect sizes from Scholer et al. 2013, Scholer et al. 2011 (early vs late; duplicate
  self-consistency rates) or Eickhoff 2018. The PDFs did not render through the fetch tool.
- I found no study of a *single* rater rating conference proceedings in table-of-contents order, so it is unknown whether
  the lag-1 effect generalizes from lab or crowd settings.

## 2. Which statistical models capture such effects and can predict a rating from content prediction + position + previous labels? Which are cheap for ~3,000 items?

### Takeaway
The standard models are (a) autoregressive or lagged-dependent-variable regressions of the decision on the previous
decision, controlling for merit (Chen et al.; Bhargava & Fisman); (b) many-facet Rasch / IRT models with time-varying
rater severity, often a random walk or AR(1) (Uto 2022/2023); and (c) state-space or Gaussian-process smoothing over
position. With one rater, a known order and an existing content prediction, all three reduce to modelling the
**residual** as a short-memory process along the id sequence. Given our residual ACF, an AR(1)/kriging-style correction
with 1–2 parameters fits in seconds and is the right complexity.

### Cited Findings
- Chen, Moskowitz and Shue identify the gambler's fallacy by regressing the current decision on the previous decision
  while controlling for case characteristics, i.e. a lagged-decision regression on top of a merit model — [NBER w22026](https://www.nber.org/papers/w22026)
- Bhargava and Fisman find that only the most recent interaction matters (short memory), which supports a lag-1
  specification — [REStat 2014](https://ideas.repec.org/a/tpr/restat/v96y2014i3p444-457.html)
- Bayesian many-facet Rasch model with Markov severity drift (Uto): `beta_r,t ~ N(beta_r,t-1, sigma_r)` (random walk on
  rater severity), estimated with NUTS HMC in Stan. On real data, accounting for drift improved WAIC from 4,687 to
  4,662. In simulations the RMSE of examinee ability went only from 0.329 to 0.322 (0.569 → 0.552 with 2 raters per
  examinee). Gains are clear for the severity parameters and small for the quantity of interest — [Uto, PMC10615980](https://pmc.ncbi.nlm.nih.gov/articles/PMC10615980/)
- Standard MFRMs assume constant rater severity. That assumption often fails when a rater grades many items over hours
  or days, and much drift happens *within* one session — [Uto, Behavior Research Methods 2022](https://link.springer.com/article/10.3758/s13428-022-01997-z)
- DRIFT detection uses rater-by-time interaction terms in a multi-faceted Rasch rating-scale model — [ETS 2001](https://ets.org/research/policy_research_reports/publications/article/2001/hhqf.html)

### Inferences
- With one rater, MFRM "rater severity at time t" is the same as a time-varying intercept on the latent scale. On top of
  a strong content model it amounts to a smoothed residual along the sequence. With our ACF (lag 1 only), the
  GP/state-space smoother has an effective length scale of about 1 position. In practice this is the same as weighting
  the two immediate neighbours' residuals, so a full HMM, Kalman filter or Stan model adds no capacity, only variance.
- **Ceiling of any sequence model here [local, estimate]:** with ρ1 ≈ 0.14 and ρ2 ≈ 0.05, the best linear prediction
  from the two adjacent residuals explains about 2ρ1²/(1+ρ1²) ≈ 4% of residual variance. Residual variance is about 53%
  of label variance, so the label-variance gain is about 2%. The in-sample check gave Spearman +0.007 and AUC +0.002,
  the same size as the QLoRA 4B gain (Spearman 0.665 → 0.672), which moved the cross-fit score only about +0.001
  (CLAUDE.md). The expected score gain is therefore about +0.001 to +0.004, below the cross-fit SD of 0.007.
- CRF / sequence labelling is not worth it: it would re-learn content features that the ensemble already has, on 2,494
  rows. A two-stage approach (content model → residual AR) is the cheap equivalent.
- An ordinal (cumulative-link) version with a lagged term, `logit P(y > k) = theta_k - (p_i + c * r_neigh)`, changes
  the threshold for the y > 1 decision directly. That is where the score sits, but it is the same signal.

### Gaps
- I found no published application of residual kriging / AR correction to a single rater's ordered judgments with test
  items interleaved. The approach is standard in spatial statistics (regression kriging), but I did not fetch a source
  for that.

## 3. With train and test interleaved, how should neighbouring train labels be used at test time, and validated without leakage? Why might a residual-based approach beat the neighbour-mean feature?

### Takeaway
The legitimate signal is the *residual* (label minus content prediction) of the immediately adjacent train rows, not
their raw label. Raw neighbour labels mostly repeat topic information the text models already have (raw ACF stays
around 0.1 out to lag 20, while the residual ACF is gone by lag 3). A window mean of raw labels therefore double-counts
content and dilutes the one-step signal. A fold-safe validation must hide the scored fold's own labels from its
neighbour features (mirroring test rows whose test neighbours are unlabelled), compute neighbours' residuals from OOF
predictions, fit the correction weight on other folds, and include a permutation control.

### Cited Findings
- Sequential effects in the literature are short-memory (most recent interaction only) — [Bhargava & Fisman](https://ideas.repec.org/a/tpr/restat/v96y2014i3p444-457.html); [Chen, Moskowitz & Shue](https://www.nber.org/digest/jun16/gamblers-fallacy)
- **[local]** Raw label ACF k=1..40: +0.26, +0.14, +0.12, +0.15 (k5), +0.14 (k10), +0.11 (k20), +0.07 (k40). Residual
  ACF: +0.14, +0.05, −0.02, +0.04, 0.00, −0.03, −0.01 (table above).
- **[local]** Test geometry: 91.4% of test rows have ≥1 adjacent train row in the same venue-year block, 52.9% have two.
  In the cross-fit geometry (neighbours restricted to other folds) 86.5% of train rows have ≥1 eligible neighbour. CV
  therefore slightly *understates* the test-time coverage.
- The repo already contains an untracked, not-yet-run draft for exactly this (`D:\Edu\dm\experiments\exp_context.py`):
  kernel-weighted, fold-safe mean of v3c OOF residuals with decay `0.5**(d/h)`, shrinkage `lam`, a nested h grid,
  bootstrap and a leakage audit. `artifacts/experiments/exp_context.json` does not exist yet.

### Inferences
- **Why the neighbour-mean feature (+0.002) likely failed:** (1) it used raw labels, whose correlation with the current
  label is mostly topic the models already explain; (2) averaging a window spreads weight over lags 2+ where the
  residual signal is zero; (3) when added as a feature to a refit model, its weight is shared with content and shrunk.
  A residual-based lag-1 correction isolates the only part that is new. But its ceiling (Q2) is still small, so it may
  also come out at noise level. The honest prior is "+0.001 to +0.004".
- **Leakage rules for validation:**
  1. Neighbours' residuals `r_j = y_j - p_j` must use OOF `p_j`. Note `p_j` comes from a model trained on folds that
     include row i, so `r_j` carries a tiny negative imprint of `y_i`. This biases the estimate *down* (conservative),
     not up.
  2. For rows of fold k, only neighbours outside fold k may be used. This mirrors test rows, whose test-neighbours are
     unlabelled. Calibration (a_k, b_k) and the weight c must be fit without fold k.
  3. Re-tune the cutoff inside the cross-fit protocol. The score is dominated by the y > 1 decision, so check how many
     boundary rows switch side.
  4. Permutation control: shuffle residuals within venue-year blocks (or shift positions by a random offset ≥ 3). The
     gain must disappear.
  5. Paired bootstrap vs v3c (100 within-fold resamples). With cross-fit SD 0.007, adopt only if the gain is clearly
     positive (for example win rate ≥ 85%), not just positive on average.
- **Legitimacy:** using train labels of adjacent ids is not hand-labelling and does not use test labels. It does exploit
  the id ordering, which a grader might see as a "leak" rather than a method. Report it transparently and ask the
  instructor (CLAUDE.md already lists external data / policy as open points). On robustness: the correction is local and
  bounded, and with c ≈ 0.1 it cannot swing many decisions, so private-LB downside risk is small too.

### Gaps
- Whether the lag-1 effect comes from the rater (assimilation) or from the proceedings (adjacent papers in one session,
  co-authored companion papers, a paper and its invited-talk entry) cannot be separated with the available data. The
  parent's finding that it is independent of title similarity points toward the rater, but this is not conclusive.

## 4. Noise-robust training for small ordinal/regression data: what has evidence on small text datasets?

### Takeaway
The evidence for small text datasets is weak to negative. Pretrained transformer classifiers are already fairly robust
to random label noise, and dedicated noise-handling methods (robust losses, sample selection, co-teaching, transition
matrices) often add nothing or hurt. Soft labels help mainly when there are *many* annotations per item, which we do not
have (one rater). Unimodal ordinal soft labels are a cheap regularizer with mixed evidence. None of this targets the
project's bottleneck (the y > 1 decision, ranking quality already saturated).

### Cited Findings
- Survey of 62 robust-training methods for noisy labels, grouped into robust architecture, robust regularization,
  robust loss, loss adjustment and sample selection (Song, Kim, Park, Shin, Lee; IEEE TNNLS) — [arXiv 2007.08199](https://arxiv.org/abs/2007.08199)
- "Is BERT Robust to Label Noise?" (Zhu et al., ACL Insights 2022): BERT is robust to injected random noise, and
  noise-handling methods do not always help and can hurt. Feature-dependent (realistic) noise does degrade BERT, and
  the methods tested give little to no extra robustness — [ACL Anthology](https://aclanthology.org/2022.insights-1.8); [arXiv 2204.09371](https://arxiv.org/abs/2204.09371)
- Agro and Aldarmaki (2023) report that ensembles and some noise-cleaning methods help on realistic noise for BERT text
  classification — [arXiv 2305.16337](https://arxiv.org/abs/2305.16337)
- Learning from disagreement (Uma et al., JAIR 2021): training on soft labels beats aggregated labels when datasets have
  *many high-quality judgments per item*. Otherwise combining gold and soft labels works best for hard evaluation — [JAIR](https://jair.org/index.php/jair/article/view/12752).
  Soft labels as an auxiliary task help — [Fornaciari et al., NAACL 2021](https://aclanthology.org/2021.naacl-main.204)
- Unimodal ordinal soft labels (beta, binomial, exponential, triangular, Poisson; dlordinal toolkit) are said to reduce
  the effect of noisy labels in ordinal classification and should be unimodal — [arXiv 2407.17163](https://export.arxiv.org/pdf/2407.17163).
  SORD-style soft encodings tend toward under-confidence. ORCU adds a unimodality/calibration regularizer — [arXiv 2410.15658](https://arxiv.org/html/2410.15658v1)
- Rater drift modelling improves rater parameters a lot but examinee/item estimates only slightly (RMSE 0.329 → 0.322) — [Uto, PMC10615980](https://pmc.ncbi.nlm.nih.gov/articles/PMC10615980/)

### Inferences
- The project has already tried the closest relatives: kNN-smoothed targets (a form of soft labels), ordinal loss,
  pseudo-labelling, bagging/seeds (ensembles), and a ranking loss. Ensembles, the one method with positive evidence for
  realistic text noise, are already in v3c. Co-teaching, GCE or symmetric CE on 2,494 rows of mostly *instance-dependent*
  noise (Zhu et al.'s hard case) are unlikely to help, and each costs a full fine-tune cycle (~30–60 min CPU).
- Single-rater noise here is partly *structured*: a sequential component (≈ 4% of residual variance, Q2) and
  within-title inconsistency (duplicates). Only the structured part can be modelled, and the sequential part is better
  handled post hoc (Q3) than in the loss.
- Duplicate titles: averaging duplicates' labels into one soft target, or keeping both but down-weighting by
  disagreement, is "learning from disagreement" with one annotator repeated. It is cheap but affects few rows, so the
  expected effect is tiny.

### Gaps
- I found no controlled study of noise-robust methods on *small ordinal text regression* (≈ 2–3k rows, one annotator).
  Evidence is from classification benchmarks with synthetic or crowd noise.
- No source directly compares SORD/unimodal soft labels against plain ordinal losses under controlled noise.

## 5. Literature on proceedings/session-level effects and table-of-contents structure

### Takeaway
I found no literature on exploiting proceedings table-of-contents order for rating prediction. The nearest work is on
presentation-order effects in relevance assessment (Damessie et al.; Scholer et al.), rater drift within a session
(Myford & Wolfe; Uto), and sequence effects in panel decisions. Our data suggest that a session-level (block) effect is
weak (2.2% of residual variance) and that the usable structure is just adjacent-pair dependence.

### Cited Findings
- Presentation order changes assessor agreement substantially — [Damessie et al.](https://research-repository.rmit.edu.au/articles/conference_contribution/Presentation_Ordering_Effects_On_Assessor_Agreement/27582528)
- Early vs late judgments differ consistently across test collections — [Scholer, Turpin & Sanderson 2011](https://marksanderson.org/files/papers/sigir2011-scholer.pdf)
- Drift happens within single sessions, not only across days — [Uto 2022](https://link.springer.com/article/10.3758/s13428-022-01997-z)
- Sequence effects in panel funding decisions — [Organization Science 2021](https://pubsonline.informs.org/doi/10.1287/orsc.2020.1413)
- **[local]** Venue-year block means of the residual: 2.2% of residual variance. Residual ACF after removing the
  leave-one-out block mean is still +0.12 at lag 1. Relative position in the block was not analysable in my quick
  check (my script produced NaN for that correlation, likely a missing-value handling bug, so this remains open).

### Inferences
- Per-venue cutoffs already overfit (CLAUDE.md), and block-level residual variance is tiny, so session/section-level
  offsets (MFRM severity per venue-year) are not promising.
- The raw label's long-range ACF (≈ 0.1 up to lag 20) is consistent with ToC sessions being topical. That is topic
  signal, which the title models already capture.

### Gaps
- No source on ToC-structure exploitation. The section boundaries inside proceedings are not in the data, so a
  "section" effect cannot be tested directly beyond the ACF.
- Position-in-block (fatigue/primacy) trend not measured (see the NaN above). It is worth a one-line check inside
  `exp_context.py`.

# Concrete candidates for this project

| # | Method | Why it might help here | Cost | Leakage-free validation under cross-fit | Priority |
| --- | --- | --- | --- | --- | --- |
| 1 | **Lag-1 residual correction (AR / kriging-style), as a regression on fold-safe neighbour residuals.** `p'_i = p_i + c * (w_L r_{i-1} + w_R r_{i+1})` using only the immediately adjacent rows in the combined train+test id order within venue-year, where those rows are train rows; r from fold-safe calibrated v3c OOF. Optionally separate c for "1 vs 2 neighbours". | Only signal left in the sequence: residual ACF +0.14 at lag 1, about 0 from lag 3; block effects negligible. In-sample check **[local]**: Spearman 0.6678 → 0.6748, AUC 0.8260 → 0.8280 at c ≈ 0.1. Test coverage is better than in CV (91% vs 86.5% of rows with a neighbour). Plain regression, so it counts as a course method. | Seconds; existing OOF cache. The repo's untracked `experiments/exp_context.py` already implements the fold-safe kernel version; run it with h ≈ 0.5–1 (one-step) rather than wide windows. | For fold k: neighbours only from folds ≠ k; calibration (a, b) and c fit on rows outside fold k (nested); score with `crossfit.crossfit_score` with cutoff re-tuned; paired bootstrap vs v3c (100 resamples); permutation control (shuffle residuals within venue-year, or offset positions by ≥ 3) must give ≈ 0 gain; report boundary switches at the cutoff. Adopt only if bootstrap win rate is ≥ about 85%, because the expected gain (+0.001 to +0.004) is below the cross-fit SD of 0.007. | **Medium** (cheapest, best-supported idea; likely noise-level) |
| 2 | Cumulative-link (ordinal logit) stacker with lagged-residual term: `logit P(y > k) = theta_k - (b*p_i + c*rneigh_i)`, use `P(y > 1)` for the cutoff and expected gain for the order. | Puts the sequential term directly on the y > 1 decision, where the score sits. | Minutes (statsmodels `OrderedModel` / mord-like, OSI). | Same fold-safe scheme as #1; compare against #1 and v3c with the same bootstrap. | Low (same signal as #1; only try if #1 is positive) |
| 3 | State-space / GP smoother of residuals along position (Kalman with AR(1) latent "mood", or GP with exponential kernel), the MFRM-with-Markov-drift analogue for one rater. | Principled version of #1. Handles runs of test rows (gaps of 2–5) by interpolating. | Minutes; `sklearn.gaussian_process` (BSD). | As #1. Fit kernel hyperparameters on other folds only. | Low (ACF says length scale ≈ 1, so it collapses to #1) |
| 4 | Duplicate-title soft targets: replace each duplicate group's labels by their mean (or weight rows by 1/(1+label variance)) for Ridge/SVR/fine-tunes. | "Learning from disagreement": soft labels beat hard ones when items have repeated judgments. Here only a few items do. | Ridge/SVR seconds; fine-tunes 30–60 min each. | Collapse duplicates *within the training folds only*; never move labels across folds (group-aware: put all copies of a title in one fold, or the evaluation is inflated). Cross-fit + bootstrap. | Low |
| 5 | Venue-year / position-in-block severity offsets (MFRM-style rater drift: per-block intercept or linear trend in relative position, shrunk). | Captures threshold priming / fatigue if present. | Seconds. | Fit offsets on other folds; cross-fit + bootstrap. **[local]** block share of residual variance 2.2%, and per-venue cutoffs overfit before, so expect nothing. | Low |
| 6 | Noise-robust losses / co-teaching / unimodal ordinal soft labels in the MiniLM fine-tune. | Literature: modest for synthetic noise; little or none for realistic, instance-dependent text noise (Zhu et al. 2022). Close relatives (kNN-smoothed targets, ordinal loss, bagging) already failed here. | 30–60 min CPU per fine-tune, plus test refit. | Standard cross-fit OOF + bootstrap. | Low (not recommended) |

Bottom line (inference): the literature confirms that sequential rater effects are real but small, and our data show
one with a positive (assimilative) lag-1 residual correlation of about 0.12 to 0.14 and nothing beyond lag 2. The only
candidate that legitimately targets it is #1, a fold-safe lag-1 residual correction. Its expected score gain
(+0.001 to +0.004) is below the noise of both cross-fit (SD 0.007) and a 298-row private split (SD ≈ 0.02). Run it once
with the strict protocol above. If it does not clear the bootstrap bar, record it in `method-log.md` as "no gain" and
treat v3c as at the practical ceiling for title + order information. Using id order should be disclosed and ideally
cleared with the instructor before it goes into a submission.
