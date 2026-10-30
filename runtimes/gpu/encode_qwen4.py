"""Local-only, non-generative Qwen3-Embedding-4B extraction under NF4.

No language-model completion, pseudo-label, rating or generated text is used.
The fixed instruction describes a representation task, not a researcher profile.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'artifacts/goal3/vendor')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
MODEL = 'Qwen/Qwen3-Embedding-4B'
REVISION = '5cf2132abc99cad020ac570b19d031efec650f2b'
INSTRUCTION = ('Represent the research topics and technical methods of a scientific '
               "paper for classifying a researcher's reading interests.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--out', type=Path,
                        default=ROOT / 'artifacts/goal/embeddings/qwen4-instruct.npz')
    args = parser.parse_args()
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
    from reading_priority import data
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261029)
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError('this 4-bit encoder requires CUDA; no CPU fallback')
    torch.cuda.set_per_process_memory_fraction(0.6)
    papers = list(data.load_papers(data.INPUTS['train.csv'], training=True).papers)
    papers += list(data.load_papers(data.INPUTS['test_formatted.csv']).papers)
    if args.rows:
        papers = papers[:args.rows]
    rows = [{'id': p.id, 'title': p.title} for p in papers]
    spec = {'model': MODEL, 'revision': REVISION, 'license': 'Apache-2.0',
            'source': 'https://huggingface.co/' + MODEL, 'instruction': INSTRUCTION,
            'prompt': 'Instruct: {instruction}\nQuery:{title}', 'max_length': 96,
            'pooling': 'last-valid-token', 'padding_side': 'left',
            'quantization': 'nf4-double', 'compute_dtype': 'bfloat16',
            'batch_size': args.batch_size, 'seed': 20261029,
            'torch': torch.__version__, 'transformers': __import__('transformers').__version__,
            'bitsandbytes': __import__('bitsandbytes').__version__,
            'accelerate': __import__('accelerate').__version__,
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    digest = hashlib.sha256(json.dumps({'spec': spec, 'rows': rows}, sort_keys=True).encode()).hexdigest()
    directory = ROOT / 'artifacts/goal3/qwen4-shards' / digest
    directory.mkdir(parents=True, exist_ok=True)
    print(json.dumps({'model': MODEL, 'revision': REVISION, 'rows': len(rows),
                      'input_digest': digest, 'loading': True}), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side='left')
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                      bnb_4bit_use_double_quant=True,
                                      bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION,
                                      quantization_config=quantization,
                                      dtype=torch.bfloat16, device_map={'': 0},
                                      low_cpu_mem_usage=True,
                                      attn_implementation='sdpa').eval()
    started = time.monotonic()
    blocks = []
    with torch.inference_mode():
        for start in range(0, len(rows), 128):
            selected = rows[start:start+128]
            path = directory / f'{start:04d}.npy'
            if path.exists():
                matrix = np.load(path, allow_pickle=False)
            else:
                outputs = []
                for offset in range(0, len(selected), args.batch_size):
                    batch = selected[offset:offset+args.batch_size]
                    texts = [f"Instruct: {INSTRUCTION}\nQuery:{row['title']}" for row in batch]
                    encoded = tokenizer(texts, padding=True, truncation=True,
                                        max_length=96, return_tensors='pt').to('cuda')
                    hidden = model(**encoded, use_cache=False).last_hidden_state[:, -1].float()
                    vectors = torch.nn.functional.normalize(hidden, dim=-1)
                    outputs.append(vectors.cpu().numpy())
                matrix = np.concatenate(outputs)
                if not np.isfinite(matrix).all():
                    raise ValueError('nonfinite embeddings')
                temporary = path.with_suffix('.tmp.npy')
                np.save(temporary, matrix)
                os.replace(temporary, path)
            blocks.append(matrix)
            print(json.dumps({'encoded': start+len(selected),
                              'seconds': round(time.monotonic()-started, 1)}), flush=True)
    vectors = np.vstack(blocks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, ids=np.array([r['id'] for r in rows]), vectors=vectors,
             metadata=json.dumps({'spec': spec, 'input_digest': digest}))
    print(json.dumps({'out': str(args.out), 'shape': list(vectors.shape),
                      'gpu_peak_gib': torch.cuda.max_memory_allocated()/2**30}), flush=True)


if __name__ == '__main__':
    main()
