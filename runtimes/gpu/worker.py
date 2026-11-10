"""Supervised encoder fine-tuning worker for the isolated GPU runtime.

Reads a JSON request, fine-tunes a sentence encoder with a five-class head on
the fold's *inner* training rows, and returns per-epoch predictions for the
inner validation rows and the outer evaluation rows. The canonical metric and
epoch selection live in the CPU project; this worker only reports predictions.

Inputs never include labels for rows outside ``fit_ids``; the caller passes a
label map that is filtered here.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

CLASS_GAINS = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float32)


class Head(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 5)

    def forward(self, pooled):
        return self.classifier(self.dropout(pooled))


def pooled_state(outputs, attention_mask, mode):
    if mode == 'cls':
        return outputs.last_hidden_state[:, 0]
    hidden = outputs.last_hidden_state
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)


def encode(tokenizer, texts, device, max_length):
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                      return_tensors='pt')
    return {k: v.to(device) for k, v in batch.items()}


def predict(model, head, tokenizer, texts, device, max_length, mode, chunk=64):
    model.eval()
    head.eval()
    if not texts:
        empty = np.zeros((0, 5), dtype=np.float64)
        return empty, empty[:, 0], empty[:, 0]
    logits = []
    with torch.inference_mode():
        for start in range(0, len(texts), chunk):
            batch = encode(tokenizer, texts[start:start + chunk], device, max_length)
            outputs = model(**batch)
            pooled = pooled_state(outputs, batch['attention_mask'], mode)
            pooled = nn.functional.normalize(pooled, dim=-1)
            logits.append(head(pooled).float().cpu())
    logits = torch.cat(logits, dim=0)
    probs = torch.softmax(logits, dim=-1).numpy().astype(np.float64)
    gain = probs @ CLASS_GAINS.numpy().astype(np.float64)
    positive = 1.0 - probs[:, 0]
    return probs, gain, positive


def train_fold(request, texts, labels, fold, device):
    hyper = request['hyper']
    torch.manual_seed(request['seed'] + fold['seed'])
    np.random.seed(request['seed'] + fold['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    tokenizer = AutoTokenizer.from_pretrained(request['model'], revision=request['revision'],
                                              local_files_only=request.get('local_files_only', False))
    model = AutoModel.from_pretrained(request['model'], revision=request['revision'],
                                      local_files_only=request.get('local_files_only', False))
    model.to(device)
    hidden = model.config.hidden_size
    head = Head(hidden, hyper['dropout']).to(device)
    frozen = hyper.get('freeze_layers', 0)
    if frozen:
        for parameter in model.embeddings.parameters():
            parameter.requires_grad_(False)
        for layer in model.encoder.layer[:frozen]:
            for parameter in layer.parameters():
                parameter.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=hyper['lr'],
                                  weight_decay=hyper['weight_decay'])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=hyper.get('label_smoothing', 0.0))

    fit_ids = list(fold['fit'])
    inner_ids = list(fold['inner_evaluate'])
    evaluate_ids = list(fold['evaluate'])
    texts_fit = [texts[i] for i in fit_ids]
    targets = torch.tensor([labels[i] - 1 for i in fit_ids], dtype=torch.long)
    batch_size = hyper['batch_size']
    epochs = hyper['epochs']
    generator = torch.Generator().manual_seed(request['seed'] + fold['seed'])

    report = []
    for epoch in range(1, epochs + 1):
        model.train()
        head.train()
        order = torch.randperm(len(texts_fit), generator=generator).tolist()
        total = 0.0
        steps = 0
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            batch = encode(tokenizer, [texts_fit[r] for r in rows], device, hyper['max_length'])
            outputs = model(**batch)
            pooled = nn.functional.normalize(
                pooled_state(outputs, batch['attention_mask'], hyper['pooling']), dim=-1)
            loss = loss_fn(head(pooled), targets[rows].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            total += float(loss.detach())
            steps += 1
        inner = predict(model, head, tokenizer, [texts[i] for i in inner_ids], device,
                        hyper['max_length'], hyper['pooling'])
        outer = predict(model, head, tokenizer, [texts[i] for i in evaluate_ids], device,
                        hyper['max_length'], hyper['pooling'])
        report.append({'epoch': epoch, 'loss': total / max(steps, 1),
                       'inner': {'ids': inner_ids, 'gain': inner[1].tolist(),
                                 'prob': inner[2].tolist()},
                       'outer': {'ids': evaluate_ids, 'gain': outer[1].tolist(),
                                 'prob': outer[2].tolist()}})
        print(json.dumps({'fold': fold['seed'], 'epoch': epoch,
                          'loss': round(total / max(steps, 1), 5)}), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', required=True)
    parser.add_argument('--result', required=True)
    args = parser.parse_args(argv)
    request = json.loads(Path(args.request).read_text(encoding='utf-8'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        # Workstation guard: at most 60% of GPU memory (does not change numerics).
        torch.cuda.set_per_process_memory_fraction(0.6)
    texts = request['texts']
    labels = request['labels']
    started = time.time()
    folds = []
    for fold in request['folds']:
        rows = train_fold(request, texts, labels, fold, device)
        folds.append({'seed': fold['seed'], 'epochs': rows})
    payload = {'model': request['model'], 'revision': request['revision'],
               'hyper': request['hyper'], 'seed': request['seed'],
               'device': str(device), 'wall_seconds': round(time.time() - started, 2),
               'folds': folds}
    Path(args.result).parent.mkdir(parents=True, exist_ok=True)
    Path(args.result).write_text(json.dumps(payload) + '\n', encoding='utf-8')
    print(json.dumps({'folds': len(folds), 'wall': payload['wall_seconds'],
                      'device': str(device)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
