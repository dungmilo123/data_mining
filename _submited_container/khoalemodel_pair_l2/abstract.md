# Khoalemodel Pair L2

This rerun changes the ensemble L2 coefficient from 0.04 to 0.05. The objective adds half the coefficient times the sum of squared weights to the pairwise ranking loss. Both neural rankers reuse the same saved fold predictions as khoalemodel_pair. Only the ensemble weights and selection policy are refit. MiniLM uses venue and title. The other branches take titles alone. Venue is available in the competition CSVs.

| Predictor | Weight | Training |
|---|---:|---|
| Word and character TF-IDF Ridge | 15.57% | Estimated gain |
| [MiniLM L6](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 28.68% | Pairwise ranking, venue and title |
| [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) SVR | 14.39% | Frozen title vectors |
| [SPECTER2](https://huggingface.co/allenai/specter2_base) SVR | 13.73% | Frozen proximity and regression kernels, 55/45 |
| [BGE-small](https://huggingface.co/BAAI/bge-small-en-v1.5) | 27.63% | Pairwise ranking, title |

## Training

MiniLM and BGE-small use mean pooling with a linear ranking head. Train the encoder and head jointly for four epochs with AdamW, learning rate 0.00004, batch size 48 and a pairwise logistic loss. Rate differences determine pair weights. Pairs crossing rating 1 receive an additional 1.5 for MiniLM and 0.9 for BGE. Average epochs three and four. MiniLM uses seed 137. BGE uses seed 42. The saved predictions are keyed by input rows and training labels.

Normalize each predictor across the unlabeled inference batch. The blend starts from equal weights and uses projected gradient descent on 473,989 within-fold ranking pairs. The selected policy ranks by the blended score and keeps the top 64% (381 of 596 papers). We evaluated 45% to 80% in one-point increments on out-of-fold predictions, averaging across nine adjacent choices for stability. Equal scores use ascending ID as text. The cutoff −0.44 in the configuration is only for the earlier comparison trial. No public result is available.

## Evaluation

| Local score | L2 0.04 | L2 0.05 |
|---|---:|---:|
| Grouped titles | 0.65760 | 0.65789 |
| Venue-matched | 0.62238 | 0.62214 |
| Development cross-fit | 0.65997 | 0.66062 |

The same 381 papers were selected. Of these, 159 changed rank. The differences in validation are small and mixed. There is no clear evidence of less overfitting.

For each held-out partition the ensemble weights and fraction are learned from three inner folds. The five venue-matched draws overlap. The development score uses the folds used to fit final weights with shared cutoff calibration. With the actual selection fraction, the development full-fold score is 0.65696. The new runner fixes an undefined count variable in the prior validation script. Use confirm or matched with --baseline to reproduce the previous penalty on the corrected path. See baseline_confirm.json and baseline_matched.json.

## Replay

Use the shared Python 3.12 project. Skip encoding when the shared caches already exist. Saved rank_outputs.json and mini_outputs.json use operating-system-independent keys and permit replay without neural retraining. Use --out PATH to save separate results.

```powershell
$d = "_submited_container/khoalemodel_pair_l2"
uv run --frozen python scripts/embed.py sentence-transformers/all-mpnet-base-v2
uv run --project experiments/specter2 --frozen python "$d/encode.py"
uv run --frozen python "$d/run.py" fit
uv run --frozen python "$d/run.py"
uv run --frozen python "$d/run.py" score
uv run --frozen python "$d/run.py" confirm
uv run --frozen python "$d/run.py" matched
uv run --frozen python -m unittest discover -s "$d/tests" -v
```

To retrain from scratch, set DM_ARTIFACTS to a fresh directory and rerun the encoding commands. Then run the following before replay. GPU attention can vary slightly between runs. Checkpoints for epochs three and four are in the khoale_pair and khoale_ranked cache directories.

```powershell
uv run --project experiments/gpu --frozen python "$d/train_mini.py"
uv run --project experiments/gpu --frozen python "$d/train_bge.py"
uv run --project experiments/gpu --frozen python "$d/verify_mini.py"
uv run --project experiments/gpu --frozen python "$d/verify_bge.py"
```
