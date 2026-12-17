"""SPECTER2 adapter kernel SVR on title + abstract embeddings vs title only, inside v3d on fold splits 42 / 1 / 2.

Quick check with the other team's cached title_abstract vectors (ref_dm/cache/specter2*_cache.zip, read by (split, id);
evaluation only, not for a submission). Members (bonus 0.5, C 3, eps 0.01, mean kernel of the two adapters):
    s2tabs      title + abstract kernel
    s2both      mean of the title kernel (our embeddings) and the title + abstract kernel (4 kernels)
Usage: uv run --frozen python experiments/exp_spec2_tabs.py
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp_spec2_adapters as S  # noqa: E402
import v3c_harness as H  # noqa: E402
from reading_priority import crossfit as E  # noqa: E402

ART = E.ROOT / "artifacts"
REF = E.ROOT.parent / "ref_dm" / "cache"
SPLITS = [ART / "oof"] + [ART / f"experiments/multiseed/art_fs{s}/oof" for s in (1, 2)]
WD = json.loads((E.ROOT / "_submited_container/rank-ft-3avg-bgel_ensemble/config.json").read_text())["weights"]
RANK = [n for n in WD if n.startswith("ft_")]


def ref_tabs(zip_name, ids_tr, ids_te):
    byid = {}
    with zipfile.ZipFile(REF / zip_name) as z:
        for sh in json.loads(z.read("cache_manifest.json"))["shards"]:
            if sh["variant"] == "title_abstract":
                with np.load(io.BytesIO(z.read(sh["file"]))) as f:
                    for sp, i, v in zip(f["splits"], f["ids"], f["embeddings"]):
                        byid[(str(sp), str(i))] = v
    keys = [("train", str(i)) for i in ids_tr] + [("test", str(i)) for i in ids_te]
    x = np.stack([byid[k] for k in keys]).astype(np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def oof_member(embs, y, folds, bonus=0.5):
    out = np.empty(len(y))
    for k in np.unique(folds):
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        ka, kb = S.kernels(embs, list(embs), a, b)
        out[b] = S.fit_predict(ka, kb, y[a], bonus)
    return out


def main():
    ids_tr, ids_te = np.load(ART / "oof/ids_train.npy"), np.load(ART / "oof/ids_test.npy")
    tabs = {"tp": ref_tabs("specter2_cache.zip", ids_tr, ids_te), "tr": ref_tabs("specter2_regression_cache.zip", ids_tr, ids_te)}
    title = S.load_emb()
    rows = {}
    for path in SPLITS:
        c = E.load_cache(path, components=[n for n in WD if n not in RANK])
        y, folds, ids = c["y"], c["folds"], c["ids_train"]
        for n in RANK + ["spec2ad_mean_b05"]:
            c["oof"][n] = E.calibrate_oof(np.load(path / f"{n}_oof.npy"), y, folds)
        c["oof"]["s2tabs"] = E.calibrate_oof(oof_member(tabs, y, folds), y, folds)
        c["oof"]["s2both"] = E.calibrate_oof(oof_member({**tabs, **title}, y, folds), y, folds)
        cfgs = {"v3d": {}, "+spec2ad_b05@1 (v3g)": {"spec2ad_mean_b05": 1}}
        for n in ("s2tabs", "s2both"):
            rows.setdefault(f"{n} alone", []).append((H.crossfit(c["oof"][n], y, folds, ids)["score"],
                                                      spearmanr(c["oof"][n], y)[0], roc_auc_score(y > 1, c["oof"][n])))
            for w in (1.0, 2.0):
                cfgs[f"+{n}@{w:g}"] = {n: w}
        for t, cfg in cfgs.items():
            p = E.blend(c, {**WD, **cfg}, "oof")
            rows.setdefault(t, []).append((H.crossfit(p, y, folds, ids)["score"], spearmanr(p, y)[0], roc_auc_score(y > 1, p)))
    base = np.array(rows["v3d"])[:, 0]
    for t, r in rows.items():
        r = np.array(r); d = r[:, 0] - base
        print(f"{t:22s} S {' '.join(f'{v:.4f}' for v in r[:, 0])}  mean {r[:, 0].mean():.4f} dS {d.mean():+.4f} "
              f"min {d.min():+.4f}  rho {r[:, 1].mean():.4f} AUC {r[:, 2].mean():.4f}")


if __name__ == "__main__":
    main()
