"""Label-free LLM topic expansion of paper titles (TAPE-style; GPU experiment, Colab T4).

For every "venue | title" an instruction LLM writes a 1-2 sentence plain description of what the paper is about
and its research area, plus 3-6 computer-science subject tags. No labels are read or uploaded: the input is a CSV
with only id, title, venue (train rows then test rows), so the expansions cannot leak fold information and can be
used in any fold. experiments/exp_llm_expand.py turns them into OOF members and scores them against v3c.

Model     Qwen/Qwen2.5-7B-Instruct (Apache-2.0), 4-bit NF4 (bitsandbytes, double quant, fp16 compute; T4 has no
          bf16), chat template, greedy decoding (do_sample=False), max_new_tokens --max-new (default 96),
          batched with left padding; inputs sorted by prompt length for less padding (greedy decoding of a row
          does not depend on its batch up to fp16 kernel noise).
Output    one JSON line per id: {"id", "description", "tags" (list), "raw", "ok"}; ok = both lines parsed.
          Resume: ids already in --out are skipped (the file is appended per batch).

Usage (Colab GPU, after uploading the id/title/venue CSV):
    pip install -q bitsandbytes   (if missing)
    python gpu_llm_expand.py --input titles.csv --out llm_expand_qwen7b.jsonl --limit 20   # smoke
    nohup python gpu_llm_expand.py --input titles.csv --out llm_expand_qwen7b.jsonl > expand.log 2>&1 &
Build the input locally (no labels):
    uv run --frozen python experiments/gpu_llm_expand.py --make-input <path>.csv
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-7B-Instruct"
VENUES = {
    "kr": "KR (International Conference on Principles of Knowledge Representation and Reasoning)",
    "cav": "CAV (International Conference on Computer Aided Verification)",
    "lics": "LICS (ACM/IEEE Symposium on Logic in Computer Science)",
    "iclp": "ICLP (International Conference on Logic Programming)",
    "lpnmr": "LPNMR (International Conference on Logic Programming and Nonmonotonic Reasoning)",
}
SYSTEM = "You are an expert computer scientist who classifies research papers by topic."
USER = (
    "A paper (or proceedings item) from {venue} has the title:\n\"{title}\"\n\n"
    "1. Describe in 1-2 plain sentences what the paper is about and its research area.\n"
    "2. Give 3-6 short subject tags from computer science (for example: answer set programming, neural networks, "
    "model checking, description logics, probabilistic reasoning, explainability, SAT/SMT, type theory, "
    "game semantics).\n\n"
    "Answer in exactly this format and nothing else:\n"
    "DESCRIPTION: <1-2 sentences>\n"
    "TAGS: <tag>; <tag>; <tag>"
)


def make_input(path):
    """Write id,title,venue of train then test (raw datasets; the Label column is dropped)."""
    import pandas as pd
    root = Path(__file__).resolve().parents[1] / "datasets"
    df = pd.concat([pd.read_csv(root / "train.csv"), pd.read_csv(root / "test.csv")], ignore_index=True)
    df[["id", "title", "venue"]].to_csv(path, index=False)
    print(f"wrote {path}: {len(df)} rows, columns id,title,venue")


def parse(text):
    d = re.search(r"DESCRIPTION:\s*(.+?)(?:\n\s*TAGS:|$)", text, re.S | re.I)
    t = re.search(r"TAGS:\s*(.+)", text, re.I)
    desc = " ".join(d.group(1).split()) if d else ""
    tags = []
    if t:
        line = t.group(1).strip().splitlines()[0]
        tags = [s.strip(" .*-\"'").lower() for s in re.split(r"[;,]", line)]
        tags = [s for s in tags if s][:8]
    return desc, tags, bool(desc and tags)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", help="CSV with id,title,venue")
    ap.add_argument("--out", help="output .jsonl (appended; resume)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (smoke test)")
    ap.add_argument("--make-input", metavar="CSV", help="write the label-free input CSV and exit")
    a = ap.parse_args(argv)
    if a.make_input:
        return make_input(a.make_input)
    if not (a.input and a.out):
        ap.error("--input and --out are required")

    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    df = pd.read_csv(a.input)
    assert list(df.columns) == ["id", "title", "venue"], df.columns
    if a.limit:
        df = df.head(a.limit)
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    df = df[~df.id.isin(done)]
    print(f"{len(df)} rows to do ({len(done)} done)", flush=True)
    if df.empty:
        return

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=q, dtype=torch.float16,
                                                 device_map={"": 0})
    model.eval()
    print(f"loaded {a.model} in {time.time() - t0:.0f}s, GPU {torch.cuda.memory_allocated() / 2**30:.1f} GB",
          flush=True)

    prompts = []
    for title, venue in zip(df.title, df.venue):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER.format(venue=VENUES.get(venue, venue), title=str(title).strip())}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    lens = [len(tok(p).input_ids) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: lens[i])
    ids = df.id.tolist()
    t1, n_ok, n_done = time.time(), 0, 0
    with out.open("a", encoding="utf-8") as fh:
        for s in range(0, len(order), a.bs):
            idx = order[s:s + a.bs]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(0)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            for i, txt in zip(idx, texts):
                desc, tags, ok = parse(txt)
                n_ok += ok
                fh.write(json.dumps({"id": int(ids[i]), "description": desc, "tags": tags, "raw": txt.strip(),
                                     "ok": ok}, ensure_ascii=False) + "\n")
            fh.flush()
            n_done += len(idx)
            el = time.time() - t1
            print(f"{n_done}/{len(order)} rows, {el:.0f}s, {el / n_done:.2f}s/row, parsed {n_ok}/{n_done}",
                  flush=True)
    info = {"model": a.model, "rows": n_done, "parsed": n_ok, "seconds": round(time.time() - t0),
            "gen_seconds": round(time.time() - t1), "bs": a.bs, "max_new_tokens": a.max_new,
            "gpu": torch.cuda.get_device_name(0), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("DONE", json.dumps(info), flush=True)


if __name__ == "__main__":
    sys.exit(main())
