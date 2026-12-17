"""Run independent jobs (CV folds, fine-tune bags) in parallel worker processes.

Small-batch CPU training scales poorly past a few threads, so N processes x (cores/N) threads
gives more total throughput than one process using every core. On a 6-core / 12-thread CPU,
3 processes x 4 threads ran fine-tuning ~1.8x faster than 1 process. Memory: ~0.5 GB per
MiniLM worker.
"""
import os
from concurrent.futures import ProcessPoolExecutor

from .device import get_device

# On a GPU (e.g. Colab) run in one process: CUDA can't be shared with forked workers and the GPU
# already makes fine-tuning fast. On CPU, 3 workers.
N_WORKERS = int(os.environ.get("DM_WORKERS", 1 if get_device() == "cuda" else 3))
THREADS = int(os.environ.get("DM_THREADS", max(1, (os.cpu_count() or 4) // N_WORKERS)))


def _init(threads):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    import torch
    torch.set_num_threads(threads)


def run_parallel(fn, jobs, workers=N_WORKERS, threads=THREADS):
    """Return [fn(*job) for job in jobs], computed in `workers` processes. `fn` must be importable."""
    if workers <= 1:
        _init(threads)
        return [fn(*j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(threads,)) as ex:
        return list(ex.map(fn, *zip(*jobs)))
