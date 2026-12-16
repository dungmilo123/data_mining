"""Pick the torch device: a CUDA GPU only if this torch build supports it (compute capability >= 7.0,
e.g. Colab T4/L4/A100). Otherwise CPU, e.g. the local GTX 1050 (sm_61), which the installed build lacks.
Override with DM_DEVICE=cpu|cuda."""
import os

import torch


def get_device():
    forced = os.environ.get("DM_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (7, 0):
        return "cuda"
    return "cpu"
