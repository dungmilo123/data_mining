"""Binary inclusion + conditional gain fine-tuning worker (isolated GPU runtime).

Reads a JSON request and fine-tunes a locally cached encoder shared by two heads:
an explicit ``P(Label>1)`` BCE inclusion head and a conditional gain head that
is trained only on worthwhile rows (``Label>1``). This replaces the five-class
softmax objective used by ``worker.py``: inclusion is a first-class binary loss,
the gain head is conditional, and the pooled representation is left unnormalized
by default (``cls-raw``) so the heads see the encoder's full CLS scale.

Each fold carries its own label map covering exactly that fold's training rows;
the request must not contain a population-level label map. Per-epoch predictions
for the inner holdout and the outer evaluation rows are returned for CPU-side
epoch selection. Completed folds are written to ``--fold-dir`` atomically so an
interrupted run resumes foldwise. The process caps itself at two CPU threads,
uses no dataloader subprocesses, and releases GPU memory after every fold.

The binary BCE loss is primary (``bce_weight``); the conditional gain loss is
auxiliary (``gain_weight``) and only worthwhile rows (``Label>1``) contribute.
Heads train at ``head_lr`` from the first step, while the encoder learning rate
warms up linearly over ``warmup_fraction`` of the total optimizer steps.

``hyper['lora_rank'] > 0`` switches the encoder to a 4-bit NF4 double-quant
QLoRA adapter over ``q_proj``/``v_proj`` loaded from the vendored addons in
``artifacts/goal3/vendor``. That path requires ``freeze_layers == 0`` and
``pooling == 'last'``. Any ``instruction`` prompt is applied by the driver
before the request is written, so these texts are used verbatim here. With
``lora_rank == 0`` the original full-precision encoder path is unchanged.

``hyper['export_embeddings']`` additionally encodes every fold row exactly once
after each epoch in eval mode with the same pooling, batch cap and GPU cap as the
heads, L2-normalizes the pooled vectors and writes one atomic
``embedding-<seed>-epoch-<n>.npz`` per epoch into ``--fold-dir``. The NPZ holds
``ids``, float32 ``vectors`` and a JSON ``metadata`` string (source, fold digest,
seed, epoch, model, revision, hyper); it holds no labels. The epoch row records
only the cache-relative ``embedding_path``.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')

import numpy as np

import torch
from torch import nn

POOLING_MODES = ('cls-raw', 'cls', 'mean', 'last')
GAIN_HEADS = ('ordinal', 'regression')

ROOT = Path(__file__).resolve().parents[2]
VENDOR_DIR = ROOT / 'artifacts' / 'goal3' / 'vendor'
LORA_TARGETS = ('q_proj', 'v_proj')


class InclusionHead(nn.Module):
    """Explicit binary logit for ``P(Label > 1)``."""

    def __init__(self, hidden, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden, 1)

    def forward(self, pooled):
        return self.linear(self.dropout(pooled)).squeeze(-1)


class OrdinalGainHead(nn.Module):
    """Conditional cumulative logits over the worthwhile classes 2-5.

    Output columns are ``P(y>=3 | y>1)``, ``P(y>=4 | y>=3)`` and
    ``P(y>=5 | y>=4)``; multiplying the sigmoids yields monotone cumulative
    probabilities by construction.
    """

    def __init__(self, hidden, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden, 3)

    def forward(self, pooled):
        return self.linear(self.dropout(pooled))


class RegressionGainHead(nn.Module):
    """Conditional expected gain ``(y-1)/4`` for worthwhile rows."""

    def __init__(self, hidden, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden, 1)

    def forward(self, pooled):
        return self.linear(self.dropout(pooled)).squeeze(-1)


def pooled_state(outputs, attention_mask, mode):
    if mode not in POOLING_MODES:
        raise ValueError(f'unknown pooling mode {mode!r}')
    hidden = outputs.last_hidden_state
    if mode == 'last':
        # Counts are not positions when padding is on the left.
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        last = (attention_mask.long() * positions).max(dim=1).values
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        pooled = hidden[rows, last]
    elif mode in ('cls', 'cls-raw'):
        pooled = hidden[:, 0]
    else:
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)
    if mode == 'cls':
        pooled = nn.functional.normalize(pooled, dim=-1)
    return pooled


def conditional_gain(raw, mode):
    """Expected gain given ``Label>1`` from one head output batch."""
    if mode == 'ordinal':
        cumulative = torch.sigmoid(raw)
        at_least_three = cumulative[:, 0]
        at_least_four = at_least_three * cumulative[:, 1]
        at_least_five = at_least_four * cumulative[:, 2]
        # 0.25*(1-c3) + 0.5*(c3-c4) + 0.75*(c4-c5) + 1.0*c5 for classes 2-5.
        return 0.25 * (1.0 + at_least_three + at_least_four + at_least_five)
    if mode == 'regression':
        return torch.clamp(raw, 0.0, 1.0)
    raise ValueError(f'unknown gain head {mode!r}')


def gain_loss(raw, labels, mode):
    """Conditional auxiliary loss; ``None`` when no worthwhile row is present."""
    if mode == 'ordinal':
        terms = []
        positive = labels > 1
        at_least_three = labels >= 3
        at_least_four = labels >= 4
        if bool(positive.any()):
            terms.append(nn.functional.binary_cross_entropy_with_logits(
                raw[positive, 0], (labels[positive] >= 3).float()))
        if bool(at_least_three.any()):
            terms.append(nn.functional.binary_cross_entropy_with_logits(
                raw[at_least_three, 1], (labels[at_least_three] >= 4).float()))
        if bool(at_least_four.any()):
            terms.append(nn.functional.binary_cross_entropy_with_logits(
                raw[at_least_four, 2], (labels[at_least_four] >= 5).float()))
        if not terms:
            return None
        return sum(terms) / len(terms)
    if mode == 'regression':
        positive = labels > 1
        if not bool(positive.any()):
            return None
        target = (labels[positive] - 1).float() / 4.0
        return nn.functional.mse_loss(raw[positive], target)
    raise ValueError(f'unknown gain head {mode!r}')


def encode_batch(tokenizer, texts, device, max_length):
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                      return_tensors='pt')
    return {key: value.to(device) for key, value in batch.items()}


def _head_state(outputs, attention_mask, hyper):
    pooled = pooled_state(outputs, attention_mask, hyper['pooling']).float()
    if hyper.get('normalize_pooling', False):
        pooled = nn.functional.normalize(pooled, dim=-1)
    return pooled


def predict(model, inclusion, gain_head, tokenizer, texts, device, hyper, chunk=64):
    """Return unconditional inclusion prob, expected gain and conditional gain."""
    model.eval()
    inclusion.eval()
    gain_head.eval()
    if not texts:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    probs, gains, conditional = [], [], []
    max_length = int(hyper['max_length'])
    chunk = min(chunk, int(hyper['batch_size']))
    with torch.inference_mode():
        for start in range(0, len(texts), chunk):
            batch = encode_batch(tokenizer, texts[start:start + chunk], device, max_length)
            outputs = model(**batch)
            pooled = _head_state(outputs, batch['attention_mask'], hyper)
            prob = torch.sigmoid(inclusion(pooled))
            cond = conditional_gain(gain_head(pooled), hyper['gain_head'])
            gain = torch.clamp(prob * cond, 0.0, 1.0)
            probs.append(prob.float().cpu())
            gains.append(gain.float().cpu())
            conditional.append(cond.float().cpu())

    def stack(parts):
        return torch.cat(parts, dim=0).numpy().astype(np.float64)

    return stack(probs), stack(gains), stack(conditional)


def export_vectors(model, tokenizer, ids, texts, device, hyper, hidden, chunk=64):
    """L2-normalized pooled encoder vectors for ``ids``, one inference pass.

    Uses the same pooling and batch cap as the supervised heads; eval mode
    disables dropout and ``inference_mode`` bounds activation memory.
    """
    model.eval()
    max_length = int(hyper['max_length'])
    chunk = min(chunk, int(hyper['batch_size']))
    parts = []
    with torch.inference_mode():
        for start in range(0, len(ids), chunk):
            batch = encode_batch(
                tokenizer, [texts[pid] for pid in ids[start:start + chunk]],
                device, max_length)
            outputs = model(**batch)
            pooled = _head_state(outputs, batch['attention_mask'], hyper)
            parts.append(nn.functional.normalize(pooled, dim=-1).float().cpu())
    if not parts:
        return np.zeros((0, int(hidden)), dtype=np.float32)
    matrix = torch.cat(parts, dim=0).numpy().astype(np.float32, copy=False)
    if matrix.shape[1] != int(hidden):
        raise ValueError(
            f'exported dimension {matrix.shape[1]} differs from hidden {hidden}')
    if not np.isfinite(matrix).all():
        raise ValueError('exported embeddings contain non-finite values')
    return matrix


def lora_fields(hyper):
    """Validate and return ``(rank, alpha, dropout)`` for the adapter switch."""
    rank = hyper.get('lora_rank', 0)
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise ValueError(f'invalid lora_rank {rank!r}')
    alpha = hyper.get('lora_alpha', 16)
    if isinstance(alpha, bool) or not isinstance(alpha, int) or alpha <= 0:
        raise ValueError(f'invalid lora_alpha {alpha!r}')
    dropout = hyper.get('lora_dropout', 0.05)
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
        raise ValueError(f'invalid lora_dropout {dropout!r}')
    dropout = float(dropout)
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f'lora_dropout must be within [0, 1), got {dropout!r}')
    if rank > 0:
        targets = list(hyper.get('lora_targets', LORA_TARGETS))
        if targets != list(LORA_TARGETS):
            raise ValueError(
                f'lora_targets is fixed at {list(LORA_TARGETS)!r}, got {targets!r}')
        if int(hyper.get('freeze_layers', 0)) != 0:
            raise ValueError('lora_rank > 0 requires freeze_layers == 0')
        if hyper.get('pooling', 'cls-raw') != 'last':
            raise ValueError("lora_rank > 0 requires pooling == 'last'")
    return rank, alpha, dropout


def _ensure_vendor_path():
    if not VENDOR_DIR.is_dir():
        raise FileNotFoundError(f'missing vendored GPU addons at {VENDOR_DIR}')
    entry = str(VENDOR_DIR)
    if entry not in sys.path:
        sys.path.insert(0, entry)


def _frozen_embedding_module(model):
    """Locate the token embedding module behind a (PEFT-wrapped) encoder."""
    modules = [model, getattr(model, 'base_model', None)]
    base = modules[1]
    if base is not None:
        modules.append(getattr(base, 'model', None))
    for module in modules:
        if module is None:
            continue
        for name in ('embed_tokens', 'word_embeddings', 'embeddings'):
            candidate = getattr(module, name, None)
            if isinstance(candidate, nn.Module):
                return candidate
    return None


def _embedding_output_fp32(module, inputs, output):
    """Return embedding outputs in fp32; ``.float()`` keeps autograd intact."""
    return output.float()


def _keep_frozen_embedding_bf16(model):
    """Drop the fp32 copy of the frozen embedding table left by PEFT.

    ``prepare_model_for_kbit_training`` upcasts every non-int8 weight to fp32,
    which would keep a multi-GiB fp32 embedding table resident for a 4B
    encoder. The table is frozen, so storing it back in bf16 only saves memory.
    4-bit linears preserve their input dtype, so the embedding output is cast
    back to fp32 to keep the residual stream and any fused LayerNorm in fp32.
    """
    embedding = _frozen_embedding_module(model)
    if embedding is None:
        return None
    parameters = list(embedding.parameters())
    cast = False
    for parameter in parameters:
        if parameter.requires_grad or parameter.__class__.__name__ == 'Params4bit':
            continue
        if parameter.dtype == torch.float32:
            parameter.data = parameter.data.to(torch.bfloat16)
            cast = True
    if not cast:
        return None
    embedding.register_forward_hook(_embedding_output_fp32)
    return {'weights': 'bfloat16', 'output': 'float32'}


def load_qlora_model(request, device, hyper):
    """Load the encoder in 4-bit NF4 and attach a feature-extraction LoRA."""
    if device.type != 'cuda':
        raise RuntimeError('lora_rank > 0 requires CUDA; CPU fallback is disabled')
    _ensure_vendor_path()
    from transformers import AutoModel, BitsAndBytesConfig
    from peft import (
        LoraConfig,
        TaskType,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    import bitsandbytes  # noqa: F401  # registers the 4-bit quantizers

    rank, alpha, dropout = lora_fields(hyper)
    index = device.index if device.index is not None else torch.cuda.current_device()
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModel.from_pretrained(
        request['model'], revision=request['revision'],
        local_files_only=request.get('local_files_only', False),
        quantization_config=quantization, dtype=torch.bfloat16,
        device_map={'': int(index)}, low_cpu_mem_usage=True,
        attn_implementation='sdpa')
    hidden = int(model.config.hidden_size)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False})
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION, r=rank, lora_alpha=alpha,
        lora_dropout=dropout, target_modules=list(LORA_TARGETS), bias='none'))
    model.config.use_cache = False
    embedding_state = _keep_frozen_embedding_bf16(model)
    return model, hidden, embedding_state


def encoder_settings(model, pooling, lora, embedding_state):
    """Describe the precision, backend and adapter used for one fold."""
    rank, alpha, dropout = lora
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    settings = {'backend': 'qlora-4bit' if rank > 0 else 'full-precision',
                'compute_dtype': 'bfloat16' if rank > 0 else 'float32',
                'pooling': pooling, 'adapter': None,
                'trainable_parameters': trainable}
    if rank > 0:
        settings.update({
            'quantization': {'load_in_4bit': True, 'bnb_4bit_quant_type': 'nf4',
                             'bnb_4bit_use_double_quant': True,
                             'bnb_4bit_compute_dtype': 'bfloat16',
                             'load_dtype': 'bfloat16'},
            'attn_implementation': 'sdpa',
            'gradient_checkpointing': {'enabled': True, 'use_reentrant': False},
            'frozen_embedding': embedding_state or {'weights': 'float32',
                                                    'output': 'float32'},
            'adapter': {'type': 'lora', 'task_type': 'FEATURE_EXTRACTION',
                        'rank': rank, 'alpha': alpha, 'dropout': dropout,
                        'bias': 'none', 'targets': list(LORA_TARGETS)},
        })
    return settings


def train_fold(request, fold, texts, device, fold_dir=None):
    """Train once per fold on its own labels; release all GPU state on exit."""
    hyper = request['hyper']
    pooling = hyper['pooling']
    gain_mode = hyper['gain_head']
    export = hyper.get('export_embeddings', False)
    if not isinstance(export, bool):
        raise ValueError('export_embeddings must be a boolean')
    if export and fold_dir is None:
        raise ValueError('export_embeddings requires a fold directory')
    fit_ids = list(fold['fit'])
    inner_ids = list(fold['inner_evaluate'])
    evaluate_ids = list(fold['evaluate'])
    labels = fold['labels']
    if len(fit_ids) != len(set(fit_ids)):
        raise ValueError('duplicate ids in the fold training rows')
    if set(labels) != set(fit_ids):
        raise ValueError('per-fold labels must cover exactly the fold training rows')
    if set(fit_ids) & (set(inner_ids) | set(evaluate_ids)):
        raise ValueError('fold training rows overlap the evaluation rows')
    if not fit_ids:
        raise ValueError('fold has no training rows')
    for pid, value in labels.items():
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 5:
            raise ValueError(f'invalid label for {pid!r}: {value!r}')
    for pid in fit_ids + inner_ids + evaluate_ids:
        if pid not in texts:
            raise ValueError(f'missing text for {pid!r}')
    export_ids = []
    if export:
        export_ids = list(dict.fromkeys(fit_ids))
        seen = set(export_ids)
        for pid in inner_ids + evaluate_ids:
            if pid not in seen:
                seen.add(pid)
                export_ids.append(pid)
        export_identity = {'source_sha256': request.get('source_sha256'),
                           'fold_digest': fold['digest'], 'seed': fold['seed'],
                           'model': request['model'],
                           'revision': request['revision'],
                           'hyper': hyper, 'normalization': 'l2'}

    torch.manual_seed(request['seed'] + fold['seed'])
    np.random.seed(request['seed'] + fold['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    lora = lora_fields(hyper)
    if lora[0] > 0:
        _ensure_vendor_path()
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        request['model'], revision=request['revision'],
        local_files_only=request.get('local_files_only', False))
    if pooling == 'last':
        tokenizer.padding_side = 'left'
    embedding_state = None
    if lora[0] > 0:
        model, hidden, embedding_state = load_qlora_model(request, device, hyper)
    else:
        model = AutoModel.from_pretrained(
            request['model'], revision=request['revision'],
            local_files_only=request.get('local_files_only', False))
        model.to(device=device, dtype=torch.float32)
        hidden = model.config.hidden_size
    dropout = float(hyper.get('dropout', 0.1))
    inclusion = InclusionHead(hidden, dropout).to(device)
    if gain_mode == 'ordinal':
        gain_head = OrdinalGainHead(hidden, dropout).to(device)
    elif gain_mode == 'regression':
        gain_head = RegressionGainHead(hidden, dropout).to(device)
    else:
        raise ValueError(f'unknown gain head {gain_mode!r}')

    frozen = int(hyper.get('freeze_layers', 0))
    if frozen:
        for parameter in model.embeddings.parameters():
            parameter.requires_grad_(False)
        for layer in model.encoder.layer[:frozen]:
            for parameter in layer.parameters():
                parameter.requires_grad_(False)

    encoder_parameters = [p for p in model.parameters() if p.requires_grad]
    head_parameters = list(inclusion.parameters()) + list(gain_head.parameters())
    lr = float(hyper['lr'])
    head_lr = float(hyper.get('head_lr', 1e-3))
    weight_decay = float(hyper.get('weight_decay', 0.01))
    groups = []
    if encoder_parameters:
        groups.append({'params': encoder_parameters, 'lr': lr,
                       'weight_decay': weight_decay})
    groups.append({'params': head_parameters, 'lr': head_lr, 'weight_decay': 0.0})
    optimizer = torch.optim.AdamW(groups)
    parameters = encoder_parameters + head_parameters

    batch_size = int(hyper['batch_size'])
    epochs = int(hyper['epochs'])
    bce_weight = float(hyper.get('bce_weight', 1.0))
    gain_weight = float(hyper.get('gain_weight', 0.5))
    warmup_fraction = float(hyper.get('warmup_fraction', 0.0))
    steps_per_epoch = max(1, (len(fit_ids) + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(round(warmup_fraction * total_steps)) if warmup_fraction > 0 else 0

    texts_fit = [texts[pid] for pid in fit_ids]
    targets = torch.tensor([labels[pid] for pid in fit_ids], dtype=torch.long)
    generator = torch.Generator().manual_seed(request['seed'] + fold['seed'])
    max_length = int(hyper['max_length'])

    report = []
    try:
        step = 0
        for epoch in range(1, epochs + 1):
            model.train()
            inclusion.train()
            gain_head.train()
            order = torch.randperm(len(texts_fit), generator=generator).tolist()
            bce_total = 0.0
            gain_total = 0.0
            loss_total = 0.0
            gain_steps = 0
            for start in range(0, len(order), batch_size):
                rows = order[start:start + batch_size]
                if encoder_parameters and warmup_steps:
                    scale = min(1.0, (step + 1) / warmup_steps)
                    optimizer.param_groups[0]['lr'] = lr * scale
                batch = encode_batch(tokenizer, [texts_fit[r] for r in rows], device,
                                     max_length)
                outputs = model(**batch)
                pooled = _head_state(outputs, batch['attention_mask'], hyper)
                target = targets[rows].to(device)
                logit = inclusion(pooled)
                bce = nn.functional.binary_cross_entropy_with_logits(
                    logit, (target > 1).float())
                auxiliary = gain_loss(gain_head(pooled), target, gain_mode)
                loss = bce_weight * bce
                if auxiliary is not None:
                    loss = loss + gain_weight * auxiliary
                    gain_total += float(auxiliary.detach())
                    gain_steps += 1
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                bce_total += float(bce.detach())
                loss_total += float(loss.detach())
                step += 1
            inner = predict(model, inclusion, gain_head, tokenizer,
                            [texts[pid] for pid in inner_ids], device, hyper)
            outer = predict(model, inclusion, gain_head, tokenizer,
                            [texts[pid] for pid in evaluate_ids], device, hyper)
            embedding_path = None
            if export:
                vectors = export_vectors(model, tokenizer, export_ids, texts,
                                         device, hyper, hidden)
                embedding_path = f"embedding-{fold['seed']}-epoch-{epoch}.npz"
                write_embedding_atomic(
                    Path(fold_dir) / embedding_path, export_ids, vectors,
                    {**export_identity, 'epoch': epoch,
                     'rows': len(export_ids), 'dim': int(hidden)})
                del vectors
            row = {'epoch': epoch,
                   'loss': round(loss_total / steps_per_epoch, 6),
                   'bce': round(bce_total / steps_per_epoch, 6),
                   'gain_loss': round(gain_total / gain_steps, 6) if gain_steps else 0.0,
                   'inner': {'ids': inner_ids, 'gain': inner[1].tolist(),
                             'prob': inner[0].tolist(),
                             'cond_gain': inner[2].tolist()},
                   'outer': {'ids': evaluate_ids, 'gain': outer[1].tolist(),
                             'prob': outer[0].tolist(),
                             'cond_gain': outer[2].tolist()}}
            if embedding_path is not None:
                row['embedding_path'] = embedding_path
            report.append(row)
            print(json.dumps({'fold': fold['seed'], 'epoch': epoch,
                              'bce': row['bce'], 'gain_loss': row['gain_loss']}),
                  flush=True)
        return report, encoder_settings(model, pooling, lora, embedding_state)
    finally:
        del optimizer
        del parameters, encoder_parameters, head_parameters, targets, texts_fit
        del model, inclusion, gain_head, tokenizer
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def write_embedding_atomic(path, ids, vectors, metadata):
    """Write one epoch's IDs, float32 vectors and JSON metadata atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    with open(temporary, 'wb') as handle:
        np.savez(handle, ids=np.asarray(ids, dtype=str), vectors=vectors,
                 metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
    os.replace(temporary, path)


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(payload), encoding='utf-8')
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--fold-dir')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, min(int(args.threads), 2)))
    torch.set_num_interop_threads(1)

    request = json.loads(Path(args.request).read_text(encoding='utf-8'))
    if 'labels' in request or 'label' in request:
        raise ValueError('population-level labels are forbidden; pass per-fold labels')
    hyper = request['hyper']
    if hyper.get('pooling', 'cls-raw') not in POOLING_MODES:
        raise ValueError(f"unknown pooling mode {hyper.get('pooling')!r}")
    if hyper.get('gain_head', 'ordinal') not in GAIN_HEADS:
        raise ValueError(f"unknown gain head {hyper.get('gain_head')!r}")
    export = hyper.get('export_embeddings', False)
    if not isinstance(export, bool):
        raise ValueError('export_embeddings must be a boolean')
    if export and not args.fold_dir:
        raise ValueError('export_embeddings requires --fold-dir')
    lora_rank, _, _ = lora_fields(hyper)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if lora_rank > 0 and device.type != 'cuda':
        raise RuntimeError('lora_rank > 0 requires CUDA; CPU fallback is disabled')
    fraction = float(request.get('memory_fraction', 0.0))
    if device.type == 'cuda' and 0.0 < fraction <= 1.0:
        torch.cuda.set_per_process_memory_fraction(fraction)

    texts = request['texts']
    print(json.dumps({'device': str(device), 'folds': len(request['folds']),
                      'threads': torch.get_num_threads(), 'lora_rank': lora_rank,
                      'memory_fraction': fraction, 'start': True}), flush=True)
    started = time.time()
    folds = []
    for fold in request['folds']:
        digest = fold.get('digest')
        if not digest:
            raise ValueError('every fold must carry the expected cache digest')
        fold_started = time.time()
        rows, settings = train_fold(request, fold, texts, device,
                                    fold_dir=args.fold_dir)
        entry = {'seed': fold['seed'], 'digest': digest,
                 'source': request.get('source_sha256'),
                 'wall_seconds': round(time.time() - fold_started, 2),
                 'encoder': settings, 'epochs': rows}
        if args.fold_dir:
            write_json_atomic(Path(args.fold_dir) / f"fold-{fold['seed']}.json", entry)
        folds.append(entry)
        print(json.dumps({'fold': fold['seed'], 'epochs': len(rows),
                          'wall': entry['wall_seconds'], 'device': str(device)}),
              flush=True)
    payload = {'model': request['model'], 'revision': request['revision'],
               'hyper': hyper, 'seed': request['seed'], 'device': str(device),
               'memory_fraction': fraction, 'threads': torch.get_num_threads(),
               'encoder': folds[0]['encoder'] if folds else None,
               'wall_seconds': round(time.time() - started, 2), 'folds': folds}
    write_json_atomic(Path(args.result), payload)
    print(json.dumps({'folds': len(folds), 'wall': payload['wall_seconds'],
                      'device': str(device),
                      'backend': (payload['encoder'] or {}).get('backend')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
