"""Ranking-loss fine-tune of a decoder LLM (GPU experiment E2; notebooks/colab_gpu_llm.ipynb).

Same task, folds, seeds, input text and loss as reading_priority/rankloss.py (the MiniLM ranking fine-tune),
with a decoder LLM as the encoder:
    text   "<venue> | <title>" (reading_priority.finetune._texts), EOS appended if the tokenizer does not
           add it itself (the EOS is the token that is pooled)
    model  AutoModel (no LM head) -> hidden state of the last real token (left padding; the index is
           computed from the attention mask, so right padding would also work; position ids follow the
           mask, so the output does not depend on the amount of padding) -> L2 normalisation (fp32)
           -> linear head (fp32) -> scalar score
    loss   reading_priority.rankloss.pairwise_loss (gain-weighted pairwise logistic, boundary 0), in fp32
    optim  AdamW (weight decay 0.01), linear warm-up over 10% of the steps then linear decay to 0 (as
           finetune.py), gradient clipping at 1.0; head learning rate --head-lr (the head starts from a
           random init on unit-norm features, so it gets a larger rate than the encoder)
    lora   --lora-r R > 0: LoRA (peft) on q/k/v/o/gate/up/down projections, alpha 2R, dropout 0.05;
           --lora-r 0 = full fine-tune. --load-4bit: base model in 4-bit NF4 (bitsandbytes, CUDA only),
           QLoRA style (peft.prepare_model_for_kbit_training); needs --lora-r > 0.
    precision  --precision auto = fp16 autocast + GradScaler on CUDA (T4 has no bf16), fp32 on CPU.
           Trainable parameters are always fp32 (full fine-tune: fp32 master weights; LoRA: fp32
           adapters on an fp16 or 4-bit frozen base).

Folds: artifacts/oof/folds.npy if present (ids and labels checked), else crossfit.make_folds(); the fold
vector must hash to FOLDS_SHA1 (the project's seed-0 folds), so a Colab run uses exactly the local folds.
Seeds as rankloss.py: fold k uses SEED + k + --seed-offset, the full-train fit (--test) SEED + --seed-offset.

Outputs (in <DM_ARTIFACTS or artifacts>/oof/, name = ft_llm_<tag>):
    <name>_oof.npy           (2494,) train-row order, raw scores (not on the label scale)
    <name>_test.npy          (596,) test-row order (--test)
    tmp_<name>_fold<k>.npy   per-fold predictions (resume: finished folds are not refitted)
    <name>_meta.json         settings; a later call with other settings is refused
    <name>_report.json       per-fold Spearman / AUC(y>1) / seconds / peak GPU memory, test-fit summary
Same shapes and order as ft_rank_oof.npy / ft_rank_test.npy, so experiments/eval_variants.py scores them
(e.g. `eval_variants.py --ref v3c --add ft_llm_<tag>:1.0`).

--smoke: tiny CPU check (default model HuggingFaceTB/SmolLM2-135M cut to SMOKE_LAYERS layers): 64 train
rows (32 of fold 0, 32 of fold 1), folds 0 and 1 only, 1 epoch, max_len 32; --test: fit on those 64 rows,
predict the first 16 test rows. Writes the same files (shapes 64 / 16, meta with "smoke": true) and
refuses to run unless DM_ARTIFACTS points at a scratch folder.

Usage (Colab GPU):
    python experiments/gpu_llm_rank.py --model Qwen/Qwen3-Embedding-0.6B --tag q06full --lora-r 0
    python experiments/gpu_llm_rank.py --model Qwen/Qwen3-Embedding-0.6B --tag q06full --lora-r 0 --test
    python experiments/gpu_llm_rank.py --model Qwen/Qwen3-Embedding-4B --tag q4b_qlora --load-4bit --lora-r 16 --grad-ckpt [--test]
Local smoke (CPU):
    DM_ARTIFACTS=<scratch> uv run --frozen python experiments/gpu_llm_rank.py --smoke [--test]
    DM_ARTIFACTS=<scratch> uv run --frozen --with peft python experiments/gpu_llm_rank.py --smoke --lora-r 4 --tag smoke_lora
"""
import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reading_priority.crossfit import N_FOLDS, SEED, make_folds  # noqa: E402
from reading_priority.data import OOF, RECORDED_CACHE, TEST_ENRICHED, TRAIN_ENRICHED  # noqa: E402
from reading_priority.device import get_device  # noqa: E402
from reading_priority.finetune import _texts  # noqa: E402
from reading_priority.rankloss import metrics, pairwise_loss  # noqa: E402

OUT = OOF
PREFIX = "ft_llm"
# sha1 of the int64 fold vector of the seed-0 5 folds (artifacts/oof/folds.npy == crossfit.make_folds).
FOLDS_SHA1 = "79bdeb8d74f24bd2575015fb1294652088d2cc99"
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
WEIGHT_DECAY, WARMUP, MAX_GRAD_NORM = 0.01, 0.1, 1.0
SMOKE_MODEL, SMOKE_LAYERS, SMOKE_ROWS, SMOKE_TEST_ROWS = "HuggingFaceTB/SmolLM2-135M", 2, 32, 16
SMOKE_FOLDS = (0, 1)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=None, help=f"Hugging Face model (default; smoke: {SMOKE_MODEL})")
    ap.add_argument("--tag", default=None, help="output name ft_llm_<TAG> (required, except smoke: 'smoke')")
    ap.add_argument("--lora-r", type=int, default=0, help="LoRA rank; 0 = full fine-tune")
    ap.add_argument("--load-4bit", action="store_true", help="4-bit NF4 base model (bitsandbytes, CUDA only)")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less memory, ~30%% slower)")
    ap.add_argument("--epochs", type=int, default=None, help="default 3 (smoke: 1)")
    ap.add_argument("--lr", type=float, default=None, help="encoder lr; default 1e-5 full, 1e-4 LoRA")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="lr of the linear head")
    ap.add_argument("--bs", type=int, default=16, help="batch size (pairs are formed within a batch)")
    ap.add_argument("--max-len", type=int, default=None, help="max tokens incl. EOS; default 64 (smoke: 32)")
    ap.add_argument("--seed-offset", type=int, default=0, help="added to every fit seed")
    ap.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto",
                    help="auto: fp16 autocast on CUDA, fp32 on CPU")
    ap.add_argument("--pred-bs", type=int, default=64, help="batch size for prediction (no effect on results)")
    ap.add_argument("--test", action="store_true", help="full-train fit only -> <name>_test.npy")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run into a scratch DM_ARTIFACTS")
    args = ap.parse_args(argv)
    args.model = args.model or (SMOKE_MODEL if args.smoke else None)
    if not args.model:
        ap.error("--model is required")
    if args.tag is None:
        if not args.smoke:
            ap.error("--tag is required")
        args.tag = "smoke"
    if args.epochs is None:
        args.epochs = 1 if args.smoke else 3
    if args.max_len is None:
        args.max_len = 32 if args.smoke else 64
    if args.lr is None:
        args.lr = 1e-4 if args.lora_r else 1e-5
    if args.lora_r < 0:
        ap.error("--lora-r must be >= 0")
    if args.load_4bit and not args.lora_r:
        ap.error("--load-4bit needs --lora-r > 0 (a 4-bit base cannot be fully fine-tuned)")
    return args


def resolve_precision(args, device):
    if args.precision == "auto":
        return "fp16" if device == "cuda" else "fp32"
    if args.precision == "fp16" and device != "cuda":
        sys.exit("ERROR: --precision fp16 needs CUDA")
    return args.precision


def settings(args, name, precision):
    """Everything that determines the predictions of one run (stored in <name>_meta.json)."""
    cfg = {"name": name, "model": args.model, "lora_r": args.lora_r, "load_4bit": args.load_4bit,
           "grad_ckpt": args.grad_ckpt, "epochs": args.epochs, "lr": args.lr, "head_lr": args.head_lr,
           "batch_size": args.bs, "max_len": args.max_len, "seed_offset": args.seed_offset,
           "precision": precision, "loss": "pairwise", "boundary": 0.0, "text": "venue",
           "pooling": "last_token_l2", "weight_decay": WEIGHT_DECAY, "warmup": WARMUP,
           "max_grad_norm": MAX_GRAD_NORM, "smoke": args.smoke}
    if args.lora_r:
        cfg.update(lora_alpha=2 * args.lora_r, lora_dropout=0.05, lora_targets=list(LORA_TARGETS))
    if args.smoke:
        cfg["smoke_layers"] = SMOKE_LAYERS
    return cfg


def check_meta(name, cfg):
    """Refuse to resume from (or add a test file to) outputs produced with other settings."""
    f = OUT / f"{name}_meta.json"
    if f.exists():
        old = json.loads(f.read_text(encoding="utf-8"))
        if old != cfg:
            diff = {k: (old.get(k), cfg.get(k)) for k in sorted(set(old) | set(cfg)) if old.get(k) != cfg.get(k)}
            sys.exit(f"ERROR: {f.name} was written with other settings (stored, requested): {diff}. "
                     f"Use another --tag or delete the {name} files in {OUT}.")
        return
    existing = sorted(p.name for p in OUT.glob(f"tmp_{name}_fold*.npy")) + \
        [p.name for p in (OUT / f"{name}_oof.npy", OUT / f"{name}_test.npy") if p.exists()]
    if existing:
        sys.exit(f"ERROR: {existing} exist without {f.name}, settings unknown. Use another --tag or delete them.")
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(cfg, indent=1), encoding="utf-8")


def update_report(name, key, value):
    f = OUT / f"{name}_report.json"
    rep = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    rep[key] = value
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    os.replace(tmp, f)


def peak_rss_mb():
    """Peak resident memory of this process in MB (Windows: peak working set; Linux: ru_maxrss)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return float("nan")
            return c.PeakWorkingSetSize / 2**20
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:  # noqa: BLE001 (diagnostics only)
        return float("nan")


class LLMRanker(torch.nn.Module):
    """Decoder encoder -> last real token -> L2 norm -> linear head (fp32)."""

    def __init__(self, enc, hidden):
        super().__init__()
        self.enc = enc
        self.head = torch.nn.Linear(hidden, 1)  # fp32

    def forward(self, batch):
        m = batch["attention_mask"]
        pos = (m.long().cumsum(-1) - 1).clamp(min=0)  # positions follow the mask (left padding)
        h = self.enc(input_ids=batch["input_ids"], attention_mask=m, position_ids=pos).last_hidden_state
        last = m.shape[1] - 1 - m.flip(1).long().argmax(1)  # index of the last real token per row
        v = h[torch.arange(h.shape[0], device=h.device), last].float()
        v = torch.nn.functional.normalize(v, dim=-1)
        with torch.autocast(device_type=v.device.type, enabled=False):
            return self.head(v).squeeze(-1)


class LLMFit:
    def __init__(self, args, seed, device, precision):
        self.args, self.seed, self.device, self.precision = args, seed, device, precision
        self.fp16 = precision == "fp16"

    def _build(self):
        from transformers import AutoModel, AutoTokenizer
        a = self.args
        tok = AutoTokenizer.from_pretrained(a.model)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        assert tok.eos_token_id is not None, "tokenizer has no EOS token"
        probe = tok("a b")["input_ids"]
        self.add_eos = not (probe and probe[-1] == tok.eos_token_id)
        kw = {}
        if a.smoke:
            kw["num_hidden_layers"] = SMOKE_LAYERS
        if a.load_4bit:
            if self.device != "cuda":
                sys.exit("ERROR: --load-4bit needs CUDA (bitsandbytes)")
            from transformers import BitsAndBytesConfig
            compute = torch.float16 if self.fp16 else torch.float32
            kw.update(quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute), device_map={"": 0}, dtype=compute)
        elif a.lora_r and self.fp16:
            kw["dtype"] = torch.float16  # frozen base in fp16; adapters are fp32 (below)
        else:
            kw["dtype"] = torch.float32  # full fine-tune: fp32 master weights (autocast does the fp16 math)
        enc = AutoModel.from_pretrained(a.model, **kw)
        hidden = enc.config.hidden_size
        enc.config.use_cache = False
        ckpt_kw = {"use_reentrant": False}
        if a.load_4bit:
            from peft import prepare_model_for_kbit_training
            enc = prepare_model_for_kbit_training(enc, use_gradient_checkpointing=a.grad_ckpt,
                                                  gradient_checkpointing_kwargs=ckpt_kw)
        elif a.grad_ckpt:
            enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs=ckpt_kw)
        if a.lora_r:
            from peft import LoraConfig, get_peft_model
            names = {n.rsplit(".", 1)[-1] for n, _ in enc.named_modules()}
            targets = [t for t in LORA_TARGETS if t in names]
            assert targets, f"none of {LORA_TARGETS} found in {a.model}"
            enc = get_peft_model(enc, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                                                 target_modules=targets, bias="none"))
        for p in enc.parameters():  # GradScaler / AdamW need fp32 trainable parameters
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        model = LLMRanker(enc, hidden)
        if a.load_4bit:
            model.head.to(self.device)  # the 4-bit base is already placed by device_map
        else:
            model.to(self.device)
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in model.parameters())
        print(f"  model {a.model}: trainable {n_tr / 1e6:.2f}M of {n_all / 1e6:.1f}M params "
              f"(4-bit layers count packed), add_eos={self.add_eos}, precision={self.precision}", flush=True)
        return tok, model

    def _enc(self, texts):
        L = self.args.max_len
        if self.add_eos:
            ids = self.tok(texts, truncation=True, max_length=L - 1)["input_ids"]
            b = self.tok.pad({"input_ids": [i + [self.tok.eos_token_id] for i in ids]}, return_tensors="pt")
        else:
            b = self.tok(texts, padding=True, truncation=True, max_length=L, return_tensors="pt")
        return {k: b[k].to(self.device) for k in ("input_ids", "attention_mask")}

    def _autocast(self):
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.fp16)

    def fit(self, df, y):
        a = self.args
        torch.manual_seed(self.seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(self.seed)
            torch.cuda.reset_peak_memory_stats()
        rng = np.random.default_rng(self.seed)
        self.tok, self.model = self._build()
        texts, y = _texts(df), np.asarray(y, dtype=np.float32)
        enc_params = [p for p in self.model.enc.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": enc_params, "lr": a.lr},
                                 {"params": list(self.model.head.parameters()), "lr": a.head_lr}],
                                weight_decay=WEIGHT_DECAY)
        steps = a.epochs * int(np.ceil(len(texts) / a.bs))
        warm = WARMUP * steps  # linear warm-up, then linear decay to 0 (finetune.py)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, s / warm) * max(0.0, (steps - s) / (steps - warm)))
        scaler = torch.amp.GradScaler("cuda", enabled=self.fp16)
        trainable = enc_params + list(self.model.head.parameters())
        pairwise_loss.boundary = 0.0
        pairwise_loss.batches = pairwise_loss.pairs = pairwise_loss.empty = 0
        self.nonfinite = 0
        self.model.train()
        t0, step = time.time(), 0
        for ep in range(a.epochs):
            perm = rng.permutation(len(texts))
            for i in range(0, len(perm), a.bs):
                idx = perm[i:i + a.bs]
                with self._autocast():
                    pred = self.model(self._enc([texts[j] for j in idx]))
                loss = pairwise_loss(pred.float(), torch.from_numpy(y[idx]).to(self.device))
                if not torch.isfinite(loss):
                    self.nonfinite += 1
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
                scaler.step(opt)  # skipped (and the scale lowered) if the gradients are not finite
                scaler.update()
                sched.step()
                step += 1
                if step == 1 or step % 50 == 0 or step == steps:
                    print(f"    step {step}/{steps} epoch {ep} loss {loss.item():.4f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
        if self.nonfinite:
            print(f"  WARNING: {self.nonfinite} of {steps} batches had a non-finite loss "
                  f"(fp16 overflow? try --precision fp32)", flush=True)
        if self.nonfinite > 0.05 * steps:
            sys.exit("ERROR: more than 5% non-finite losses; refusing to save predictions")
        self.model.eval()
        return self

    def predict(self, df):
        texts, out = _texts(df), []
        with torch.no_grad(), self._autocast():
            for i in range(0, len(texts), self.args.pred_bs):
                out.append(self.model(self._enc(texts[i:i + self.args.pred_bs])).float().cpu().numpy())
        p = np.concatenate(out).astype(np.float64)
        assert np.isfinite(p).all(), "non-finite predictions"
        return p

    def stats(self):
        rss = peak_rss_mb()
        s = {"pairs_per_batch": pairwise_loss.pairs / max(pairwise_loss.batches, 1),
             "empty_batches": pairwise_loss.empty, "nonfinite_losses": self.nonfinite,
             "peak_rss_mb": None if math.isnan(rss) else round(rss, 1)}
        if self.device == "cuda":
            s["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        return s

    def free(self):
        del self.model
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()


def load_folds(tr, y):
    if (OUT / "folds.npy").exists():
        fold = np.load(OUT / "folds.npy")
        assert (np.load(OUT / "ids_train.npy") == tr["id"].to_numpy().astype(str)).all()
        assert (np.load(OUT / "y.npy") == y).all()
        src = str(OUT / "folds.npy")
    else:
        fold = np.full(len(tr), -1)
        for k, (_, b) in enumerate(make_folds(tr, y)):
            fold[b] = k
        src = "crossfit.make_folds"
    h = hashlib.sha1(np.ascontiguousarray(fold.astype(np.int64)).tobytes()).hexdigest()
    if h != FOLDS_SHA1:
        sys.exit(f"ERROR: folds from {src} hash to {h}, expected {FOLDS_SHA1} (the project's seed-0 folds)")
    assert fold.shape == (len(tr),) and set(fold) == set(range(N_FOLDS))
    return fold, src


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    device = get_device()
    if args.smoke:
        if RECORDED_CACHE:
            sys.exit("ERROR: --smoke writes files; set DM_ARTIFACTS to a scratch folder (not artifacts/)")
        if device != "cpu":
            print("note: smoke run on", device)
    elif device != "cuda":
        print("WARNING: no CUDA device; a full run on CPU takes many hours", flush=True)
    precision = resolve_precision(args, device)
    name = f"{PREFIX}_{args.tag}"
    cfg = settings(args, name, precision)
    print(f"settings: {cfg}\ndevice: {device}" +
          (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""), flush=True)
    seed0 = SEED + args.seed_offset
    tr = pd.read_csv(TRAIN_ENRICHED)
    y = tr["Label"].to_numpy()
    fold, src = load_folds(tr, y)
    print(f"folds from {src} (sha1 ok); input example: {_texts(tr.iloc[:1])[0]!r}", flush=True)
    folds_run = range(N_FOLDS)
    if args.smoke:
        rows = np.concatenate([np.where(fold == k)[0][:SMOKE_ROWS] for k in SMOKE_FOLDS])
        tr, y, fold = tr.iloc[rows].reset_index(drop=True), y[rows], fold[rows]
        folds_run = SMOKE_FOLDS
    check_meta(name, cfg)

    if args.test:
        te = pd.read_csv(TEST_ENRICHED)
        if (OUT / "ids_test.npy").exists():
            assert (np.load(OUT / "ids_test.npy") == te["id"].to_numpy().astype(str)).all()
        if args.smoke:
            te = te.iloc[:SMOKE_TEST_ROWS]
        m = LLMFit(args, seed0, device, precision).fit(tr, y)
        p = m.predict(te)
        assert p.shape == (len(te),)
        tmp = OUT / f"{name}_test.part.npy"
        np.save(tmp, p)
        os.replace(tmp, OUT / f"{name}_test.npy")
        st = dict(m.stats(), seconds=round(time.time() - t0), sd=float(p.std()), n=len(te))
        m.free()
        update_report(name, "test", st)
        print(f"{name} test predictions saved ({len(te)} rows): {st}", flush=True)
        return

    oof = np.full(len(tr), np.nan)
    for k in folds_run:
        a, b = np.where(fold != k)[0], np.where(fold == k)[0]
        f = OUT / f"tmp_{name}_fold{k}.npy"
        if f.exists():
            p, note = np.load(f), "cached"
        else:
            t1 = time.time()
            print(f"fold {k}: fitting on {len(a)} rows (seed {seed0 + k})", flush=True)
            m = LLMFit(args, seed0 + k, device, precision).fit(tr.iloc[a], y[a])
            p = m.predict(tr.iloc[b])
            tmp = OUT / f"tmp_{name}_fold{k}.part.npy"
            np.save(tmp, p)
            os.replace(tmp, f)
            st = dict(m.stats(), seconds=round(time.time() - t1))
            m.free()
            note = f"{st}"
        assert p.shape == (len(b),) and np.isfinite(p).all()
        oof[b] = p
        rho, auc = metrics(p, y[b])
        rep = {"spearman": round(float(rho), 4), "auc": round(float(auc), 4)}
        if note != "cached":
            rep.update(st)
        else:
            old = json.loads((OUT / f"{name}_report.json").read_text()).get(f"fold{k}", {}) \
                if (OUT / f"{name}_report.json").exists() else {}
            rep = {**old, **rep}
        update_report(name, f"fold{k}", rep)
        print(f"fold {k}: spearman={rho:.4f}  auc={auc:.4f}  ({note})", flush=True)
    done = np.isin(fold, list(folds_run))
    assert np.isfinite(oof[done]).all()
    np.save(OUT / f"{name}_oof.npy", oof)
    zf = oof.copy()
    for k in folds_run:
        zf[fold == k] = (oof[fold == k] - oof[fold == k].mean()) / oof[fold == k].std()
    rho, auc = metrics(zf, y)
    update_report(name, "oof_zscored", {"spearman": round(float(rho), 4), "auc": round(float(auc), 4)})
    print(f"{name} OOF, z-scored per fold: spearman={rho:.4f}  auc={auc:.4f}  "
          f"(peak RSS {peak_rss_mb():.0f} MB, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
