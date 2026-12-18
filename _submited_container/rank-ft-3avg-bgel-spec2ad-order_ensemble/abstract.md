# rank-ft-3avg-bgel-spec2ad-order_ensemble (v3h, candidate)

**Method.** Two blends with one role each.

- **Selection** (which papers get priority 0): the v3d blend (`weights` in `config.json`: v1 Ridge 1.0, SVR 0.5, kNN 0.5,
  logistic regression 0.5; MiniLM ×2 and bge-small ranking fine-tunes at 2.5 / 3 each; bge-large ranking fine-tune with 12
  layers frozen at 1). Cutoff tuned on its full 5-fold OOF blend (`baseline.best_cutoff`, seed 42; cutoff 2.044), so the
  selected set equals v3d's (350 of 596).
- **Order** of the selected papers: the v3f blend (`order_weights`: the v3d weights plus `spec2ad_mean_b0` at 2, an SVR on the
  mean RBF kernel of the SPECTER2 proximity + regression adapter title embeddings, target (y - 1) / 4, C 3, epsilon 0.01),
  mapped to (0, 10], all priorities distinct.

Why: the metric is driven by selection; v3f's blend ranks slightly better (Spearman, AUC up on all three fold splits) but its
cutoff selected 70% of the test papers. This rule keeps v3d's selection and uses the better ranking only for the order.
The SPECTER2 adapter kernel idea comes from another team's repository; code, embeddings and protocol are our own.

**Course technique.** Regression (Ridge, SVR, kernel SVR, kNN, fine-tuned scorers) and classification (logistic regression).

## Files

| File | Purpose |
|---|---|
| `run.py` | Entry point. No arguments: build and validate `rank-ft-3avg-bgel-spec2ad-order_ensemble.csv` from the `artifacts/oof/` cache and the SPECTER2 adapter embeddings. |
| `config.json` | Frozen recipe: selection `weights`, `order_weights`, ranking and kernel component settings, `expected_md5`. |
| `rank_ft3ko/` | Model code: `blend.py` (calibration, select / order rule and its cross-fit score, CSV), `spec2ad.py` (kernel SVR member), `cli.py`. |
| `tests/` | Config, weights, select / order rule, kernel member units, meta-mismatch refusal, CSV contract, md5 reproduction. Nothing is trained. |
| `score.json` | Recorded scores and their status. |
| `rank-ft-3avg-bgel-spec2ad-order_ensemble.csv` | The submission (596 rows, `id,priority`). |

## Run

```
uv sync --frozen
uv run --frozen --with adapters==1.3.0 python scripts/embed_specter2_adapters.py   # once, ~7 min CPU, needs internet
uv run --frozen python _submited_container/rank-ft-3avg-bgel-spec2ad-order_ensemble/run.py              # CSV from the cache
uv run --frozen python _submited_container/rank-ft-3avg-bgel-spec2ad-order_ensemble/run.py score        # cross-fit score of the select / order rule
uv run --frozen python -m unittest discover -s _submited_container/rank-ft-3avg-bgel-spec2ad-order_ensemble/tests -v
```

## Status

Candidate (round 4, 2026-12-11). Cross-fit 0.6624 (Q 0.5545, R 0.8237) vs v3d 0.6620; three fold splits (42 / 1 / 2)
0.6624 / 0.6604 / 0.6581 vs v3d 0.6620 / 0.6600 / 0.6577 (+0.0004 mean, never worse); paired bootstrap per split
+0.0003 to +0.0004 (wins 72-85%). Consistent but tiny, below the +0.005 bar. Public LB: not submitted yet.
