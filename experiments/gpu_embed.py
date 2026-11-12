"""Frozen title embeddings of large embedding models (GPU experiment E1; notebooks/colab_gpu_llm.ipynb).

Same file format as reading_priority/embed.py: <DM_ARTIFACTS or artifacts>/emb_<short>_<field>.npy, float32,
rows = train titles (train_enriched_reviewed_v3.csv order) then test titles, L2-normalised
(normalize_embeddings=True), title text only (embed.texts("title")), no prompt. <short> is the part of the
model name after the last '/'. Existing files are reused (not recomputed), as in embed.py.

Options (all default to embed.py's behaviour):
    --load-4bit        base model in 4-bit NF4 (bitsandbytes, CUDA only), e.g. Qwen3-Embedding-8B on a 15 GB T4
    --precision        auto (fp16 on CUDA, fp32 on CPU) | fp16 | fp32
    --prompt TEXT      prepended instruction (sentence-transformers `prompt=`); the field becomes 'titleinstr'
    --bs N             encode batch size (default 32, as embed.py; lower it if the GPU runs out of memory)
A small <stem>.json next to each file records model, precision, 4-bit, prompt, shape and seconds.

Usage (Colab GPU):  python experiments/gpu_embed.py Qwen/Qwen3-Embedding-4B
                    python experiments/gpu_embed.py Qwen/Qwen3-Embedding-8B --load-4bit
Local smoke (CPU):  DM_ARTIFACTS=<scratch> uv run --frozen python experiments/gpu_embed.py --smoke
                    (default model sentence-transformers/all-MiniLM-L6-v2; refuses the recorded artifacts/)
Evaluate a result:  uv run --frozen python experiments/exp_emb.py emb_<short>_title.npy
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reading_priority import embed as EMB  # noqa: E402
from reading_priority.data import N_TEST, N_TRAIN, RECORDED_CACHE  # noqa: E402
from reading_priority.device import get_device  # noqa: E402

SMOKE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_model(name, device, precision, load_4bit):
    from sentence_transformers import SentenceTransformer
    dtype = torch.float16 if precision == "fp16" else torch.float32
    kw = {"dtype": dtype}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kw.update(quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype), device_map={"": 0})
    return SentenceTransformer(name, device=device, model_kwargs=kw)


def run(name, args, device, precision):
    field = "titleinstr" if args.prompt else "title"
    p = EMB.path(name, field)  # ARTIFACTS/emb_<short>_<field>.npy (honours DM_ARTIFACTS)
    if p.exists():
        e = np.load(p)
        print(f"{name}: {p.name} exists {e.shape}, reused", flush=True)
        return e
    t0 = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    m = load_model(name, device, precision, args.load_4bit)
    texts = EMB.texts("title")
    assert len(texts) == N_TRAIN + N_TEST
    kw = {"prompt": args.prompt} if args.prompt else {}
    e = m.encode(texts, batch_size=args.bs, show_progress_bar=False, normalize_embeddings=True, **kw)
    e = np.asarray(e, dtype=np.float32)
    assert e.shape[0] == N_TRAIN + N_TEST and np.isfinite(e).all(), (e.shape, np.isfinite(e).mean())
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".part.npy")
    np.save(tmp, e)
    os.replace(tmp, p)
    info = {"model": name, "field": field, "prompt": args.prompt, "precision": precision,
            "load_4bit": args.load_4bit, "batch_size": args.bs, "normalize": True, "shape": list(e.shape),
            "seconds": round(time.time() - t0), "device": device}
    if device == "cuda":
        info["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        info["gpu"] = torch.cuda.get_device_name(0)
    p.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"{name}: wrote {p} {e.shape} ({info['seconds']}s)", flush=True)
    del m
    if device == "cuda":
        torch.cuda.empty_cache()
    return e


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("models", nargs="*", help="Hugging Face model names")
    ap.add_argument("--load-4bit", action="store_true", help="4-bit NF4 (bitsandbytes, CUDA only)")
    ap.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto")
    ap.add_argument("--prompt", default=None, help="instruction prepended to every title (field 'titleinstr')")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help=f"CPU check into a scratch DM_ARTIFACTS ({SMOKE_MODEL})")
    args = ap.parse_args(argv)
    device = get_device()
    if args.smoke:
        if RECORDED_CACHE:
            sys.exit("ERROR: --smoke writes files; set DM_ARTIFACTS to a scratch folder (not artifacts/)")
        args.models = args.models or [SMOKE_MODEL]
    if not args.models:
        ap.error("give at least one model")
    if args.load_4bit and device != "cuda":
        sys.exit("ERROR: --load-4bit needs CUDA (bitsandbytes)")
    precision = ("fp16" if device == "cuda" else "fp32") if args.precision == "auto" else args.precision
    if precision == "fp16" and device != "cuda":
        sys.exit("ERROR: --precision fp16 needs CUDA")
    print(f"device {device}, precision {precision}, 4-bit {args.load_4bit}, artifacts {EMB.CACHE}", flush=True)
    for name in args.models:
        run(name, args, device, precision)


if __name__ == "__main__":
    main()
