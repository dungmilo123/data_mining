"""Fetch public Semantic Scholar (S2) metadata for every train and test paper (offline research,
experiments/exp_s2.py uses the result).

Query id per row (our `doi` column):
    10.xxx                                     -> DOI:<doi>
    https://www.semanticscholar.org/paper/<40 hex> -> <40 hex>
    other (27 rows: a placeholder CEUR URL)    -> doi_normalized of the enriched file (DOI:...), else
                                                  an arXiv id in canonical_url / source_urls (ARXIV:...)
Rows that the first pass does not resolve are retried once with the fallback id above (when it differs).

POST https://api.semanticscholar.org/graph/v1/paper/batch, BATCH ids per call, at least WAIT s between
calls, back-off on 429/5xx. The request carries only paper ids and a generic User-Agent (no key).
Each batch's raw JSON is cached in artifacts/s2/raw/ (resumable). Outputs:
    artifacts/s2/s2_meta.json        {our id: {query, paperId, title, year, counts, fields, types,
                                      authors, references, citations}} (only resolved rows)
    artifacts/s2/s2_specter.npy      (n_train + n_test, 768) specter_v2, NaN where missing
    artifacts/s2/s2_ids.npy          our ids in the same row order (train first, then test)

Usage:  uv run --frozen python experiments/fetch_s2.py
"""
import difflib
import hashlib
import html
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reading_priority.data import ARTIFACTS  # noqa: E402

DATA = ROOT / "datasets"
OUT = Path(ARTIFACTS) / "s2"
RAW = OUT / "raw"
URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
BASE_FIELDS = ("paperId,externalIds,title,year,citationCount,influentialCitationCount,referenceCount,"
               "s2FieldsOfStudy,publicationTypes,authors.authorId,references.paperId,embedding.specter_v2")
CIT_FIELD = "citations.paperId"
BATCH = 100
WAIT = 3.5
GIVE_UP = 600  # seconds of consecutive back-off before stopping
S2_RE = re.compile(r"^https://www\.semanticscholar\.org/paper/([0-9a-f]{40})$")
ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})")


def load_rows():
    cols = ["id", "title", "doi", "doi_normalized", "canonical_url", "source_urls", "is_paper"]
    tr = pd.read_csv(DATA / "train_enriched_reviewed_v3.csv", usecols=cols)
    te = pd.read_csv(DATA / "test_enriched_reviewed_v3.csv", usecols=cols)
    tr["split"], te["split"] = "train", "test"
    return pd.concat([tr, te], ignore_index=True)


def fallback_id(r):
    if isinstance(r.doi_normalized, str) and r.doi_normalized.startswith("10."):
        return "DOI:" + r.doi_normalized
    m = ARXIV_RE.search(f"{r.canonical_url} {r.source_urls}")
    return "ARXIV:" + m.group(1) if m else None


def query_ids(df):
    """(primary, fallback) query id per row; None where nothing usable."""
    prim, fb = [], []
    for r in df.itertuples():
        d = str(r.doi) if isinstance(r.doi, str) else ""
        m = S2_RE.match(d)
        if d.startswith("10."):
            p = "DOI:" + d
        elif m:
            p = m.group(1)
        else:
            p = fallback_id(r)
        f = fallback_id(r)
        prim.append(p)
        fb.append(f if f and f.lower() != (p or "").lower() else None)
    return prim, fb


def post(ids, fields):
    """One batch call with back-off. Returns (status, parsed json or error text)."""
    body = json.dumps({"ids": ids}).encode()
    req = urllib.request.Request(f"{URL}?fields={fields}", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": "python-urllib"})
    t0, delay = time.time(), 5.0
    while True:
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return 200, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")[:300]
            if e.code == 429 or e.code >= 500:
                if time.time() - t0 > GIVE_UP:
                    return e.code, txt
                print(f"  HTTP {e.code}, retry in {delay:.0f}s", flush=True)
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            return e.code, txt
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if time.time() - t0 > GIVE_UP:
                return -1, str(e)
            print(f"  network error {e}, retry in {delay:.0f}s", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 60)


def fetch(ids, tag, with_citations):
    """{query id: record or None}. Cached per batch in RAW/<tag>_<hash>.json."""
    RAW.mkdir(parents=True, exist_ok=True)
    out = {}
    uniq = sorted(set(ids))
    size = BATCH
    i = 0
    while i < len(uniq):
        chunk = uniq[i:i + size]
        h = hashlib.sha1("\n".join(chunk).encode()).hexdigest()[:12]
        f = RAW / f"{tag}_{h}.json"
        if f.exists():
            res = json.loads(f.read_text(encoding="utf-8"))
        else:
            fields = BASE_FIELDS + ("," + CIT_FIELD if with_citations else "")
            status, res = post(chunk, fields)
            time.sleep(WAIT)
            if status != 200:
                print(f"  batch {i}-{i + len(chunk)} failed: HTTP {status} {res}", flush=True)
                if status in (400, 413) and size > 10:  # response too large -> smaller batches
                    size = max(10, size // 4)
                    continue
                if status in (400, 413) and with_citations:
                    return None  # caller retries without citations
                sys.exit(f"stopping: S2 keeps refusing (HTTP {status}); cached batches are kept in {RAW}")
            f.write_text(json.dumps(res), encoding="utf-8")
            print(f"  {tag}: ids {i}-{i + len(chunk)} of {len(uniq)} fetched "
                  f"({sum(r is not None for r in res)} resolved)", flush=True)
        out.update(zip(chunk, res))
        i += len(chunk)
    return out


def norm_title(t):
    t = html.unescape(str(t)).lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def main():
    df = load_rows()
    prim, fb = query_ids(df)
    df["q1"], df["q2"] = pd.Series(prim, dtype=object), pd.Series(fb, dtype=object)
    df[["q1", "q2"]] = df[["q1", "q2"]].astype(object).where(df[["q1", "q2"]].notna(), None)
    print(f"rows {len(df)}; primary ids {df.q1.notna().sum()}, fallback ids {df.q2.notna().sum()}; "
          f"no id: {df.q1.isna().sum()}")

    with_cit = True
    res = fetch([q for q in df.q1 if q], "p1c", True)
    if res is None:
        print("citations.paperId makes the calls fail: dropped")
        with_cit = False
        res = fetch([q for q in df.q1 if q], "p1", False)
    retry = [q2 for q1, q2 in zip(df.q1, df.q2) if q2 and (q1 is None or res.get(q1) is None)]
    print(f"retrying {len(retry)} unresolved rows with the fallback id")
    if retry:
        res.update(fetch(retry, "p2c" if with_cit else "p2", with_cit))

    meta, emb = {}, np.full((len(df), 768), np.nan, dtype=np.float32)
    for i, r in enumerate(df.itertuples()):
        rec, q = None, None
        for qq in (r.q1, r.q2):
            if qq and res.get(qq):
                rec, q = res[qq], qq
                break
        if rec is None:
            continue
        e = (rec.get("embedding") or {}).get("vector")
        if e is not None and len(e) == 768:
            emb[i] = e
        meta[str(r.id)] = {
            "split": r.split, "query": q, "paperId": rec.get("paperId"), "title": rec.get("title"),
            "year": rec.get("year"), "citationCount": rec.get("citationCount"),
            "influentialCitationCount": rec.get("influentialCitationCount"),
            "referenceCount": rec.get("referenceCount"),
            "fields": sorted({x["category"] for x in rec.get("s2FieldsOfStudy") or [] if x.get("category")}),
            "types": rec.get("publicationTypes") or [],
            "externalIds": rec.get("externalIds") or {},
            "authors": [a["authorId"] for a in rec.get("authors") or [] if a.get("authorId")],
            "references": [x["paperId"] for x in rec.get("references") or [] if x.get("paperId")],
            "citations": [x["paperId"] for x in rec.get("citations") or [] if x.get("paperId")] if with_cit else None,
        }
    (OUT / "s2_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    np.save(OUT / "s2_specter.npy", emb)
    np.save(OUT / "s2_ids.npy", np.array(df["id"].astype(str).tolist(), dtype=str))

    # coverage and title check
    print(f"\ncitations fetched: {with_cit}")
    print(f"{'split':<6} {'rows':>5} {'resolved':>8} {'refs':>6} {'cites':>6} {'emb':>6} {'authors':>7} {'title_mismatch':>14}")
    for split in ("train", "test"):
        sub = df[df.split == split]
        recs = [meta.get(str(i)) for i in sub.id]
        n = len(sub)
        ok = [m for m in recs if m]
        has_emb = np.isfinite(emb[(df.split == split).to_numpy(), 0]).sum()
        mism = [m for t, m in zip(sub.title, recs) if m and
                difflib.SequenceMatcher(None, norm_title(t), norm_title(m["title"])).ratio() < 0.8]
        print(f"{split:<6} {n:5d} {len(ok) / n:8.1%} {sum(bool(m['references']) for m in ok) / n:6.1%} "
              f"{sum(bool(m['citations']) for m in ok) / n:6.1%} {has_emb / n:6.1%} "
              f"{sum(bool(m['authors']) for m in ok) / n:7.1%} {len(mism) / max(len(ok), 1):14.1%}")
    print("title mismatches (ratio < 0.8), first 8:")
    k = 0
    for t, i in zip(df.title, df.id):
        m = meta.get(str(i))
        if m and difflib.SequenceMatcher(None, norm_title(t), norm_title(m["title"])).ratio() < 0.8 and k < 8:
            print(f"  {i}: ours={norm_title(t)[:50]!r} s2={norm_title(m['title'])[:50]!r}")
            k += 1


if __name__ == "__main__":
    main()
