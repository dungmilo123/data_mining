"""Label-free features from a small local instruction LLM: Yes/No answers to topic questions.

For every paper (train rows, then test rows, as in reading_priority/embed.py) and every question in QUESTIONS,
the chat prompt
    system: "You are an expert in computer science research."
    user:   "Paper title: <title>\\nVenue: <venue_full_name>\\nQuestion: <q> Answer Yes or No."
    + assistant generation prompt
is fed to MODEL and the feature is logit("Yes") - logit("No") of the next token. Both answers
must be single tokens of the tokenizer (asserted). Logits are computed only for these two tokens
(final hidden state @ lm_head rows), which is exact and avoids the full-vocabulary projection.

Speed-up (default): all questions of one paper share the prompt prefix up to "Question:", so the
prefix is run once, its KV cache is repeated for the questions and only the question suffixes
(right-padded) are run. The token split is taken from the tokenized full prompt, so the input
tokens are identical to the plain path. On the first paper of every run both paths are computed
and compared (assert). --no-prefix-cache uses the plain path only: flat (paper, question)
prompts, left-padded batches of --batch, explicit position ids.

Resume: rows are processed in chunks of CHUNK papers, each saved to
artifacts/llm_parts_<tag>/rows_<start>.npy; a rerun skips finished chunks. The parts directory holds
settings.json; a rerun with other settings (model, questions, dtype, rows) stops with an error
(delete the directory to start over).

Usage:  uv run --frozen python experiments/llm_features.py --limit 8   (smoke run: first 8 rows -> artifacts/llm_q_<tag>_smoke.npy)
        uv run --frozen python experiments/llm_features.py             (all rows -> artifacts/llm_q_<tag>.npy + .json)
Options: --bf16 (bfloat16 weights), --batch N (plain path), --no-prefix-cache.
Threads: DM_THREADS (default 4). Model: Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0), CPU.
Then:   uv run --frozen python experiments/exp_llm.py
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

THREADS = int(os.environ.get("DM_THREADS", 4))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(THREADS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reading_priority.data import ARTIFACTS as CACHE  # noqa: E402  (DM_ARTIFACTS overrides the artifacts root)
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TAG = "qwen05"
CHUNK = 64  # papers per resume chunk
SYSTEM = "You are an expert in computer science research."
ANSWERS = ("Yes", "No")
QUESTIONS = [
    "Is this paper about machine learning?",
    "Does this paper use neural networks or deep learning?",
    "Is this paper about explainable or interpretable AI?",
    "Is this paper about answer set programming?",
    "Is this paper about probabilistic reasoning or uncertainty?",
    "Is this paper about large language models?",
    "Is this paper about knowledge representation or ontologies?",
    "Is this paper about formal verification or model checking?",
    "Is this paper mainly theoretical, with proofs and complexity results?",
    "Does this paper present a software tool or system?",
    "Is this paper about logic programming?",
    "Is this paper about automata, games, or temporal logic?",
    "Is this paper about type theory, lambda calculus, or category theory?",
    "Is this paper about SAT or SMT solving?",
    "Is this paper about planning, agents, or reinforcement learning?",
    "Is this paper about neuro-symbolic AI?",
    "Is this paper relevant to practical applications of AI?",
    "Would a machine learning researcher find this paper interesting?",
]
SPLIT_MARK = "\nQuestion: "  # prefix = prompt up to and including this "\n"


def load_rows():
    """(title, venue_full_name) for train rows followed by test rows; n_train, n_test."""
    tr = pd.read_csv(ROOT / "datasets" / "train_enriched_reviewed_v3.csv")
    te = pd.read_csv(ROOT / "datasets" / "test_enriched_reviewed_v3.csv")
    df = pd.concat([tr, te], ignore_index=True)
    venue = df["venue_full_name"].fillna(df["venue"]).fillna("")
    return list(zip(df["title"].fillna("").tolist(), venue.tolist())), len(tr), len(te)


def prompt(tok, title, venue, q):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Paper title: {title}\nVenue: {venue}\nQuestion: {q} Answer Yes or No."}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class Scorer:
    def __init__(self, bf16=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(THREADS)
        self.torch = torch
        self.dtype = torch.bfloat16 if bf16 else torch.float32
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.tok.padding_side = "left"
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        ids = []
        for a in ANSWERS:
            t = self.tok.encode(a, add_special_tokens=False)
            assert len(t) == 1, f"answer {a!r} is not a single token: {t}"
            ids.append(t[0])
        self.answer_ids = ids
        print(f"answer token ids: {dict(zip(ANSWERS, ids))}", flush=True)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=self.dtype).eval()
        self.base = self.model.base_model  # decoder; its output includes the final norm
        head = self.model.get_output_embeddings()
        w = head.weight[ids].detach().float()  # (2, hidden)
        b = head.bias[ids].detach().float() if getattr(head, "bias", None) is not None else torch.zeros(2)
        self.w_diff = w[0] - w[1]
        self.b_diff = float(b[0] - b[1])

    def _diff(self, h):
        """logit(Yes) - logit(No) from final hidden states (n, hidden)."""
        return (h.float() @ self.w_diff + self.b_diff).cpu().numpy()

    def plain(self, texts, batch):
        """Flat prompts, left-padded batches; logits at the last position."""
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch):
                enc = self.tok(texts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False)
                mask = enc["attention_mask"]
                pos = (mask.cumsum(-1) - 1).clamp(min=0)
                h = self.base(input_ids=enc["input_ids"], attention_mask=mask, position_ids=pos,
                              use_cache=False).last_hidden_state
                out.append(self._diff(h[:, -1]))
        return np.concatenate(out)

    def split(self, texts):
        """Shared prefix token ids and per-question suffix ids, cut from the full tokenization."""
        cuts = [t.rindex(SPLIT_MARK) + 1 for t in texts]
        pre_text = texts[0][:cuts[0]]
        if any(t[:c] != pre_text for t, c in zip(texts, cuts)):
            return None
        pre = self.tok.encode(pre_text, add_special_tokens=False)
        full = [self.tok.encode(t, add_special_tokens=False) for t in texts]
        if any(f[:len(pre)] != pre or len(f) <= len(pre) for f in full):
            return None  # token boundary not at the cut: caller falls back to the plain path
        return pre, [f[len(pre):] for f in full]

    def prefix_cached(self, texts):
        """All questions of one paper: prefix once, KV cache repeated, right-padded suffixes.

        Returns None if the prompts cannot be split at a token boundary."""
        torch = self.torch
        sp = self.split(texts)
        if sp is None:
            return None
        pre, sufs = sp
        n, lp, ls = len(sufs), len(pre), max(len(s) for s in sufs)
        ids = torch.full((n, ls), self.pad_id, dtype=torch.long)
        mask = torch.zeros((n, lp + ls), dtype=torch.long)
        mask[:, :lp] = 1
        for i, s in enumerate(sufs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, lp:lp + len(s)] = 1
        last = torch.tensor([len(s) - 1 for s in sufs])
        with torch.inference_mode():
            o = self.base(input_ids=torch.tensor([pre]), use_cache=True)
            cache = o.past_key_values
            cache.batch_repeat_interleave(n)
            pos = (lp + torch.arange(ls)).unsqueeze(0).expand(n, ls)
            h = self.base(input_ids=ids, attention_mask=mask, position_ids=pos,
                          past_key_values=cache, use_cache=True).last_hidden_state
        return self._diff(h[torch.arange(n), last])

    def rows(self, rows, batch, use_prefix, check=False):
        """Feature matrix (len(rows), len(QUESTIONS))."""
        texts = [[prompt(self.tok, t, v, q) for q in QUESTIONS] for t, v in rows]
        if not use_prefix:
            flat = self.plain([x for r in texts for x in r], batch)
            return flat.reshape(len(rows), len(QUESTIONS))
        out = np.empty((len(rows), len(QUESTIONS)), dtype=np.float32)
        n_fallback = 0
        for i, r in enumerate(texts):
            v = self.prefix_cached(r)
            if v is None:
                v, n_fallback = self.plain(r, batch), n_fallback + 1
            elif check and i == 0:
                ref = self.plain(r, batch)
                err = float(np.abs(ref - v).max())
                tol = 0.25 if self.dtype == self.torch.bfloat16 else 1e-2
                print(f"prefix-cache check on first row: max |diff| vs plain path = {err:.2e}", flush=True)
                assert err < tol, f"prefix-cache path differs from plain path ({err:.3g} >= {tol})"
            out[i] = v
        if n_fallback:
            print(f"  {n_fallback} rows used the plain path (no token boundary at the question)", flush=True)
        return out


def settings(args, n_rows):
    return {"model": MODEL, "questions": QUESTIONS, "system": SYSTEM, "answers": list(ANSWERS),
            "dtype": "bfloat16" if args.bf16 else "float32", "n_rows": n_rows, "chunk": CHUNK}


def main():
    ap = argparse.ArgumentParser(description="LLM Yes/No question features (see module docstring).")
    ap.add_argument("--limit", type=int, default=None, help="smoke run on the first N rows (separate output)")
    ap.add_argument("--batch", type=int, default=16, help="batch size of the plain path")
    ap.add_argument("--bf16", action="store_true", help="bfloat16 weights (default float32)")
    ap.add_argument("--no-prefix-cache", action="store_true", help="plain path only")
    args = ap.parse_args()

    t0 = time.time()
    rows, n_train, n_test = load_rows()
    use_prefix = not args.no_prefix_cache
    nq = len(QUESTIONS)
    sc = Scorer(bf16=args.bf16)
    print(f"{MODEL}  {len(rows)} rows ({n_train} train + {n_test} test) x {nq} questions, "
          f"{THREADS} threads, {'bf16' if args.bf16 else 'fp32'}, "
          f"{'prefix cache' if use_prefix else f'plain batches of {args.batch}'}  (load {time.time() - t0:.0f}s)",
          flush=True)

    if args.limit is not None:
        rows = rows[:args.limit]
        t1 = time.time()
        X = sc.rows(rows, args.batch, use_prefix, check=use_prefix)
        dt = time.time() - t1
        out = CACHE / f"llm_q_{TAG}_smoke.npy"
        np.save(out, X.astype(np.float32))
        print(f"smoke: {len(rows)} rows in {dt:.1f}s = {len(rows) * nq / dt:.1f} prompts/s -> {out}")
        with np.printoptions(precision=2, suppress=True, linewidth=200):
            for (t, _), x in zip(rows, X):
                print(f"  {t[:60]:<60} {x}")
        return

    parts = CACHE / f"llm_parts_{TAG}"
    parts.mkdir(parents=True, exist_ok=True)
    cfg = settings(args, len(rows))
    cfg_file = parts / "settings.json"
    if cfg_file.exists():
        old = json.loads(cfg_file.read_text())
        if old != cfg:
            raise SystemExit(f"ERROR: {parts} was made with other settings; delete it to start over.\n"
                             f"old: {old}\nnew: {cfg}")
    else:
        cfg_file.write_text(json.dumps(cfg, indent=2))

    starts = list(range(0, len(rows), CHUNK))
    todo = [s for s in starts if not (parts / f"rows_{s}.npy").exists()]
    print(f"{len(starts) - len(todo)}/{len(starts)} chunks done, {len(todo)} to go", flush=True)
    t1, n_done, checked = time.time(), 0, False
    for s in todo:
        chunk = rows[s:s + CHUNK]
        X = sc.rows(chunk, args.batch, use_prefix, check=use_prefix and not checked)
        checked = True
        assert X.shape == (len(chunk), nq) and np.isfinite(X).all()
        tmp = parts / f"rows_{s}.tmp.npy"
        np.save(tmp, X.astype(np.float32))
        os.replace(tmp, parts / f"rows_{s}.npy")
        n_done += len(chunk)
        dt = time.time() - t1
        left = sum(len(rows[x:x + CHUNK]) for x in todo) - n_done
        print(f"rows {s}-{s + len(chunk) - 1}: {n_done * nq / dt:.1f} prompts/s "
              f"({n_done / dt:.2f} rows/s), ETA {left / (n_done / dt) / 60:.0f} min", flush=True)

    X = np.concatenate([np.load(parts / f"rows_{s}.npy") for s in starts]).astype(np.float32)
    assert X.shape == (n_train + n_test, nq) and np.isfinite(X).all()
    out = CACHE / f"llm_q_{TAG}.npy"
    np.save(out, X)
    meta = dict(cfg, n_train=n_train, n_test=n_test, shape=list(X.shape), threads=THREADS,
                prefix_cache=use_prefix, answer_token_ids=sc.answer_ids,
                feature="logit(Yes) - logit(No) of the first assistant token")
    (CACHE / f"llm_q_{TAG}.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out} {X.shape}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
