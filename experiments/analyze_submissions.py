"""Descriptive comparison of earlier Kaggle submissions (submissions/<public score>.csv)
with the v2 and v1 container submissions (_submited_container/mse-ft-minilm_ensemble/ and
title-emb_ensemble/; build them with their run.py).

Only descriptive statistics of the submitted priorities; no label reconstruction.
Run: uv run --frozen python experiments/analyze_submissions.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SUB_DIR = ROOT / "submissions"
_C = ROOT / "_submited_container"
REFS = {"v2": _C / "mse-ft-minilm_ensemble" / "mse-ft-minilm_ensemble.csv",
        "base": _C / "title-emb_ensemble" / "title-emb_ensemble.csv"}
TOP_N = 6

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 200)


def load(path, test_ids):
    """Return (priority Series indexed by id-as-text in test order or None, list of violations)."""
    issues = []
    with open(path, "r", encoding="utf-8-sig") as f:
        header = f.readline().rstrip("\r\n")
    if header != "id,priority":
        issues.append(f"header={header!r}")
    df = pd.read_csv(path, dtype={0: str})
    if df.shape[1] < 2:
        return None, issues + ["fewer than 2 columns"]
    df = df.iloc[:, :2]
    df.columns = ["id", "priority"]
    df["id"] = df["id"].str.strip()
    if len(df) != len(test_ids):
        issues.append(f"rows={len(df)}")
    if df["id"].duplicated().any():
        issues.append(f"duplicate ids={int(df['id'].duplicated().sum())}")
    if set(df["id"]) != set(test_ids):
        issues.append(f"id set differs (missing {len(set(test_ids) - set(df['id']))}, "
                      f"extra {len(set(df['id']) - set(test_ids))})")
    pr = pd.to_numeric(df["priority"], errors="coerce")
    if not np.isfinite(pr).all():
        issues.append(f"non-finite priorities={int((~np.isfinite(pr)).sum())}")
    if (pr < 0).any():
        issues.append(f"negative priorities={int((pr < 0).sum())}")
    if pr.max() > 10:
        issues.append(f"max priority {pr.max():g} > 10 (allowed by Kaggle, outside our [0,10] rule)")
    s = pd.Series(pr.values, index=df["id"].values)
    s = s[~s.index.duplicated()].reindex(test_ids)
    if s.isna().any() and not any("id set" in i or "non-finite" in i for i in issues):
        issues.append("NaN after aligning to test ids")
    return s, issues


def pos_set(s):
    return set(s.index[s > 0])


def ordering(s):
    """Positives in metric order: priority descending, ties by id as text ascending."""
    p = s[s > 0]
    return tuple(sorted(p.index, key=lambda i: (-p[i], i)))


def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 1.0


def rho(a, b):
    return spearmanr(a.values, b.values).correlation


def shape(s):
    p = s[s > 0].values
    u = np.unique(p)
    is_int = bool(np.all(p == np.round(p)))
    dec = max((len(f"{v:.10f}".rstrip("0").split(".")[1]) for v in p), default=0)
    d = np.diff(u)
    even = bool(len(d) > 1 and np.allclose(d, d[0], rtol=1e-3, atol=1e-6))
    kind = ("integers" if is_int else "continuous") + (", evenly spaced (rank-like)" if even else "")
    top = pd.Series(p).value_counts().head(3)
    common = "; ".join(f"{v:g}x{c}" for v, c in top.items())
    return (f"{kind}; n_pos={len(p)}, distinct={len(u)}, max decimals={dec}, "
            f"min+={p.min():g}, median+={np.median(p):g}, max={p.max():g}, "
            f"n at max={int((p == p.max()).sum())}, most common: {common}")


def main():
    test_ids = pd.read_csv(ROOT / "datasets" / "test.csv", usecols=["id"], dtype=str)["id"].str.strip().tolist()
    n = len(test_ids)
    refs = {}
    for k, p in REFS.items():
        refs[k], iss = load(p, test_ids)
        print(f"reference {k}: {p.name}  n_pos={int((refs[k] > 0).sum())} "
              f"share={(refs[k] > 0).mean():.3f} distinct={refs[k].nunique()} issues={iss or 'none'}")
    print(f"v2 vs base: jaccard={jaccard(pos_set(refs['v2']), pos_set(refs['base'])):.3f} "
          f"spearman={rho(refs['v2'], refs['base']):.3f}")

    files = sorted(SUB_DIR.glob("*.csv"), key=lambda p: float(p.stem), reverse=True)
    subs, violations = {}, {}
    for p in files:
        s, iss = load(p, test_ids)
        if iss:
            violations[p.stem] = iss
        if s is not None:
            subs[p.stem] = s.fillna(0.0)

    everything = {**{f"ref/{k}": v for k, v in refs.items()}, **subs}
    sig = {k: (frozenset(pos_set(v)), ordering(v)) for k, v in everything.items()}

    rows = []
    for name, s in subs.items():
        same = [o for o in everything if o != name and sig[o] == sig[name]]
        same_set = [o for o in everything if o != name and o not in same and sig[o][0] == sig[name][0]]
        r = {"file": name, "score": float(name), "n_pos": int((s > 0).sum()),
             "share": (s > 0).mean(), "distinct": s.nunique(), "min": s.min(), "max": s.max()}
        for k, ref in refs.items():
            r[f"jac_{k}"] = jaccard(pos_set(s), pos_set(ref))
            r[f"rho_{k}"] = rho(s, ref)
        r["identical_to"] = ",".join(same) or "-"
        r["same_set_only"] = ",".join(same_set) or "-"
        rows.append(r)
    t = pd.DataFrame(rows)
    print(f"\n== per file ({len(t)} files, {n} test ids) ==")
    print(t.drop(columns="score").to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n== invariant violations ==")
    print("\n".join(f"{k}: {v}" for k, v in violations.items()) or "none")

    print("\n== 5. Spearman(public score, x) over files ==")
    for c in ["share", "jac_v2", "rho_v2", "jac_base", "rho_base", "distinct"]:
        res = spearmanr(t["score"], t[c])
        print(f"{c:9s} rho={res.correlation:+.3f} p={res.pvalue:.3f}")

    top = list(t.sort_values("score", ascending=False)["file"].head(TOP_N))
    print(f"\n== 6. top-{TOP_N} pairwise (upper: Jaccard, lower: Spearman) ==")
    m = pd.DataFrame(index=top, columns=top, dtype=float)
    for i, a in enumerate(top):
        for j, b in enumerate(top):
            if i < j:
                m.loc[a, b] = jaccard(pos_set(subs[a]), pos_set(subs[b]))
            elif i > j:
                m.loc[a, b] = rho(subs[a], subs[b])
    print(m.to_string(float_format=lambda x: f"{x:.3f}", na_rep="  -  "))

    print(f"\n== 7. consensus of top-{TOP_N} ==")
    votes = sum((subs[f] > 0).astype(int) for f in top)
    print("ids by number of top files selecting them:", votes.value_counts().sort_index().to_dict())
    for k, ref in refs.items():
        sel = ref > 0
        print(f"{k}: selects {int(sel.sum())}; selected by {k} but <=1 of top-{TOP_N}: "
              f"{int((sel & (votes <= 1)).sum())}; excluded by {k} but >={TOP_N - 1} of top-{TOP_N}: "
              f"{int((~sel & (votes >= TOP_N - 1)).sum())}; "
              f"mean vote on {k}-selected={votes[sel].mean():.2f}, on {k}-excluded={votes[~sel].mean():.2f}")
    maj = set(votes.index[votes >= TOP_N / 2 + 0.5])
    print(f"majority set (>= {int(TOP_N / 2 + 1)} votes): {len(maj)} ids; "
          f"jaccard vs v2={jaccard(maj, pos_set(refs['v2'])):.3f}, "
          f"vs base={jaccard(maj, pos_set(refs['base'])):.3f}")

    print(f"\n== 8. priority shape ==")
    for k, ref in refs.items():
        print(f"ref/{k}: {shape(ref)}")
    for f in top:
        print(f"{f}: {shape(subs[f])}")
    print("-- all other files --")
    for f in t["file"]:
        if f not in top:
            print(f"{f}: {shape(subs[f])}")


if __name__ == "__main__":
    main()
