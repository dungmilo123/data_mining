"""Shared code of the reading-priority project (Kaggle "Assignment Data Mining — 261").

Modules (import them directly; this package file imports nothing, so it never loads torch):
    data       paths (ROOT, DATASETS, ARTIFACTS, OOF), dataset loaders, submission contract
    metric     local copy of the competition metric
    device     torch device selection (DM_DEVICE)
    parallel   worker processes for independent fits (DM_WORKERS, DM_THREADS)
    embed      cached sentence embeddings of the titles (artifacts/emb_<model>_<field>.npy)
    baseline   v1 ensemble (Ridge, SVR, kNN, logistic regression), cutoff tuning, nested CV
    finetune   fine-tuned MiniLM title regressor (MSE)
    crossfit   seed-42 5-fold cross-fit protocol, OOF cache loading, blends, ranking-score calibration
    oof        builds the per-model OOF / test prediction cache in artifacts/oof/
    rankloss   ranking-loss (pairwise) fine-tune, OOF + full-train test predictions
"""
