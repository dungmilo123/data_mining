"""Official title-only CLS/last-token extraction in frozen CPU float32."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from .assets import verify_models
from .config import REGISTRY, RepresentationError, profiles


def last_valid_token(hidden, mask):
    import torch
    if hidden.ndim != 3 or mask.shape != hidden.shape[:2] or not torch.all(mask.sum(1) > 0):
        raise RepresentationError('pooling requires aligned nonempty attention masks')
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last = positions.masked_fill(mask == 0, -1).max(dim=1).values
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


def configure_runtime():
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.manual_seed(20261026)
    np.random.seed(20261026)
    torch.use_deterministic_algorithms(True)


def validate_active_adapter(model, candidate, adapter_name):
    """Require one plain, correctly named Stack, not merely a flattened set.

    Adapters 1.3.0 returns Set[str] from flatten(), which loses composition and
    duplicate information. The structural check rejects repeated/nested stacks,
    parallel branches and fusion even when they flatten to the same singleton.
    """
    expected_name = {'B': 'classification', 'C': 'proximity'}.get(candidate)
    active = getattr(model, 'active_adapters', None)
    expected = {'type': 'Stack', 'children': [
        {'type': 'single', 'children': [expected_name]}]}
    if (expected_name is None or adapter_name != expected_name or active is None
            or not callable(getattr(active, 'flatten', None))
            or not callable(getattr(active, 'to_dict', None))
            or active.flatten() != {expected_name} or active.to_dict() != expected):
        raise RepresentationError('exactly the verified single-adapter Stack must be active')


class FrozenTitleEncoder:
    def __init__(self, candidate, model, tokenizer, *, adapter_name=None):
        import torch
        if candidate not in ('B', 'C', 'D'):
            raise RepresentationError('new extraction permits only B/C/D; A is cache-only')
        configure_runtime()
        self.candidate, self.profile = candidate, profiles()[candidate]
        self.model, self.tokenizer, self.adapter_name = model, tokenizer, adapter_name
        if model.config.hidden_size != REGISTRY[candidate]['dimension']:
            raise RepresentationError('loaded native dimension mismatch')
        if candidate in ('B', 'C'):
            validate_active_adapter(model, candidate, adapter_name)
            if not tokenizer.sep_token:
                raise RepresentationError('scientific tokenizer must declare its separator')
        elif adapter_name is not None:
            raise RepresentationError('Qwen cannot load a scientific adapter')
        tokenizer.padding_side = self.profile['padding_side']
        tokenizer.truncation_side = 'right'
        model.to(device='cpu', dtype=torch.float32)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.assert_frozen()

    def assert_frozen(self):
        import torch
        if (self.model.training or any(p.requires_grad or p.device.type != 'cpu'
                                      or p.dtype != torch.float32 for p in self.model.parameters())):
            raise RepresentationError('every base/adapter parameter must be frozen float32 CPU')
        if self.candidate in ('B', 'C'):
            validate_active_adapter(self.model, self.candidate, self.adapter_name)

    def encode(self, rows, *, batch_size=None):
        import torch
        self.assert_frozen()
        batch_size = self.profile['batch_size'] if batch_size is None else batch_size
        if type(batch_size) is not int or not 1 <= batch_size <= self.profile['batch_size']:
            raise RepresentationError('batch size exceeds the fixed resource profile')
        if not rows or len({r.get('id') for r in rows}) != len(rows):
            raise RepresentationError('encoding requires unique nonempty rows')
        for row in rows:
            if set(row) != {'id', 'title', 'input_sha256'}:
                raise RepresentationError('encoder input admits only original titles/IDs/digests')
        texts = [row['title'] + self.tokenizer.sep_token if self.candidate in ('B', 'C')
                 else row['title'] for row in rows]
        lengths = self.tokenizer(texts, add_special_tokens=True, truncation=False,
                                 return_attention_mask=False, return_token_type_ids=False,
                                 return_length=True)['length']
        matrices, schedule = [], []
        started = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                stop = min(start + batch_size, len(rows))
                inputs = self.tokenizer(texts[start:stop], padding=True, truncation=True,
                                         max_length=512, add_special_tokens=True,
                                         return_token_type_ids=False, return_tensors='pt')
                output = self.model(**inputs)
                hidden = output.last_hidden_state
                if self.candidate in ('B', 'C'):
                    vectors = hidden[:, 0, :]
                else:
                    vectors = last_valid_token(hidden, inputs['attention_mask'])
                    vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
                matrices.append(vectors.cpu().numpy().astype('<f4', copy=True))
                schedule.append({'start': start, 'stop': stop,
                                 'padded_tokens': int(inputs['input_ids'].shape[1])})
        matrix = np.concatenate(matrices, axis=0)
        expected = (len(rows), REGISTRY[self.candidate]['dimension'])
        if matrix.shape != expected or not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) == 0):
            raise RepresentationError('native vector shape/finite/nonzero check failed')
        if self.candidate == 'D' and not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5, rtol=0):
            raise RepresentationError('Qwen native normalization failed')
        return matrix, {'candidate': self.candidate, 'dimension': expected[1],
                        'active_adapter': self.adapter_name, 'frozen_parameters': True,
                        'token_lengths': list(map(int, lengths)),
                        'truncations': sum(int(length) > 512 for length in lengths),
                        'batch_size': batch_size, 'schedule': schedule,
                        'wall_seconds': time.perf_counter() - started}


def load_encoder(candidate, models_path):
    """Only verified self-contained local assets; never contact Hub on loading."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    manifest = verify_models(models_path)
    assets = Path(models_path).parent / 'models'
    configure_runtime()
    if candidate in ('B', 'C'):
        from adapters import AutoAdapterModel
        tokenizer = AutoTokenizer.from_pretrained(str(assets / 'base'), local_files_only=True)
        model = AutoAdapterModel.from_pretrained(str(assets / 'base'), local_files_only=True,
                                                 torch_dtype=torch.float32)
        key = 'classification' if candidate == 'B' else 'proximity'
        adapter = model.load_adapter(str(assets / key), load_as=key, set_active=True)
        if adapter != key:
            raise RepresentationError('loaded adapter identity mismatch')
        encoder = FrozenTitleEncoder(candidate, model, tokenizer, adapter_name=key)
    elif candidate == 'D':
        tokenizer = AutoTokenizer.from_pretrained(str(assets / 'qwen'), local_files_only=True,
                                                  padding_side='left')
        model = AutoModel.from_pretrained(str(assets / 'qwen'), local_files_only=True,
                                          dtype=torch.float32, attn_implementation='eager')
        encoder = FrozenTitleEncoder(candidate, model, tokenizer)
    else:
        raise RepresentationError('A must reuse accepted BGE without loading or encoding')
    encoder.assets_identity = manifest['identity']
    return encoder
