"""Label-free NLI topic features, pinned model and atomic resumable shards.

Unlike a title embedding, each coordinate answers a fixed scientific-topic
hypothesis. Topics are fixed before scoring; no researcher labels enter here.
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
sys.path.insert(0, str(ROOT / 'src'))
MODEL = 'MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c'
REVISION = 'bddf8c5411c34ac3565e16e04384fd68b2618dda'
TOPICS = (
    'answer set programming and stable model semantics',
    'logic programming and declarative problem solving',
    'nonmonotonic reasoning and default logic',
    'knowledge representation and automated reasoning',
    'argumentation frameworks and defeasible reasoning',
    'belief revision and knowledge update',
    'epistemic logic and reasoning about knowledge',
    'description logics and ontology reasoning',
    'causal reasoning and counterfactual explanations',
    'planning and reasoning about actions',
    'logic-based artificial intelligence and machine learning',
    'explainable artificial intelligence',
    'probabilistic reasoning and uncertainty',
    'constraint satisfaction and combinatorial optimization',
    'Boolean satisfiability and SAT solving',
    'satisfiability modulo theories and SMT solving',
    'theorem proving and proof search',
    'temporal logic and model checking',
    'program verification and static analysis',
    'software testing and program synthesis',
    'verification of hardware and digital circuits',
    'verification of neural networks and autonomous systems',
    'concurrent programs and distributed systems',
    'programming language semantics and type systems',
    'functional programming and lambda calculus',
    'proof theory and constructive mathematics',
    'category theory and categorical semantics',
    'automata theory and formal languages',
    'computational complexity and decidability',
    'database queries and Datalog',
    'inductive logic programming and relational learning',
    'multi-agent systems and game theory',
    'ethical and legal reasoning with norms',
    'knowledge graphs and the semantic web',
    'abstract interpretation and program analysis',
    'quantum computation and quantum programming',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=0, help='smoke subset; zero means all')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/goal3/concepts.npz')
    args = parser.parse_args()
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from reading_priority import data
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261029)
    papers = list(data.load_papers(data.INPUTS['train.csv'], training=True).papers)
    papers += list(data.load_papers(data.INPUTS['test_formatted.csv']).papers)
    if args.rows:
        papers = papers[:args.rows]
    rows = [{'id': p.id, 'title': p.title} for p in papers]
    spec = {'model': MODEL, 'revision': REVISION, 'license': 'MIT',
            'source': 'https://huggingface.co/' + MODEL,
            'topics': list(TOPICS), 'hypothesis': 'This paper studies {}.',
            'max_length': 96, 'dtype': 'float32', 'batch_size': args.batch_size,
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    digest = hashlib.sha256(json.dumps({'spec': spec, 'rows': rows}, sort_keys=True).encode()).hexdigest()
    directory = ROOT / 'artifacts/goal3/concept-shards' / digest
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION,
                                                               dtype=torch.float32).to('cuda').eval()
    entailment = model.config.label2id['entailment']
    other = model.config.label2id['not_entailment']
    blocks = []
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            selected = rows[start:start + 32]
            path = directory / f'{start:04d}.npy'
            if path.exists():
                values = np.load(path, allow_pickle=False)
            else:
                premises = [row['title'] for row in selected for _ in TOPICS]
                hypotheses = ['This paper studies {}.'.format(topic) for _ in selected for topic in TOPICS]
                result = []
                for offset in range(0, len(premises), args.batch_size):
                    encoded = tokenizer(premises[offset:offset+args.batch_size],
                                        hypotheses[offset:offset+args.batch_size],
                                        padding=True, truncation=True, max_length=96,
                                        return_tensors='pt').to('cuda')
                    logits = model(**encoded).logits.float()
                    result.append((logits[:, entailment] - logits[:, other]).cpu().numpy())
                values = np.concatenate(result).reshape(len(selected), len(TOPICS))
                if not np.isfinite(values).all():
                    raise ValueError('nonfinite NLI feature')
                temporary = path.with_suffix('.tmp.npy')
                np.save(temporary, values)
                os.replace(temporary, path)
            blocks.append(values)
            if start % 320 == 0:
                print(json.dumps({'rows': start + len(selected), 'seconds': round(time.monotonic()-started, 1)}), flush=True)
    matrix = np.vstack(blocks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, ids=np.array([row['id'] for row in rows]), vectors=matrix,
             metadata=json.dumps({'spec': spec, 'input_digest': digest}))
    print(json.dumps({'out': str(args.out), 'shape': list(matrix.shape),
                      'seconds': round(time.monotonic()-started, 1)}), flush=True)


if __name__ == '__main__':
    main()
