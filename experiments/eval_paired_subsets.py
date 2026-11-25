"""Duplicate-title label agreement and the paired score difference v3c vs v3c + ft_rank_bgel_f12@1 on random 298-row
subsets of the seed-0 OOF predictions (fold cutoffs from the cross-fit). No training.
Usage:  uv run --frozen python experiments/eval_paired_subsets.py
"""
import sys, re; sys.path.insert(0,'experiments'); sys.path.insert(0,'src')
import numpy as np, pandas as pd, v3c_harness as H
from scipy.stats import spearmanr, pearsonr
from reading_priority.metric import score
c, v3c, _ = H.load_v3c(); y, f, ids = c["y"], c["folds"], c["ids_train"]
tr = pd.read_csv('datasets/train.csv')
# duplicate-title reliability
t = tr.title.fillna('').str.lower().str.replace(r'[^a-z0-9 ]',' ',regex=True).str.split().str.join(' ')
g = tr.groupby(t).Label.apply(list); g = g[g.str.len()>=2]
a=[];b=[]; rng=np.random.default_rng(0)
for L in g:
    for i in range(len(L)):
        for j in range(i+1,len(L)): a.append(L[i]); b.append(L[j])
a,b=np.array(a),np.array(b)
print(f"duplicate titles: {len(g)} groups, {len(a)} pairs; rows {g.str.len().sum()}; examples {list(g.index[:6])}")
print(f"  pair Pearson {pearsonr(a,b)[0]:.3f}  Spearman {spearmanr(a,b)[0]:.3f}  exact agree {(a==b).mean():.2f}  agree on y>1 {((a>1)==(b>1)).mean():.2f}")
r=pearsonr(a,b)[0]; print(f"  implied ceiling on correlation sqrt(r) = {np.sqrt(max(r,0)):.3f}")
# paired score difference on 298-row subsets, fold cutoffs from crossfit
E=H.E
bg = E.calibrate_oof(np.load(E.OOF/"ft_rank_bgel_f12_oof.npy"), y, f)
import json; w=json.loads((H.CONTAINER/"config.json").read_text())["weights"]
cand = E.B.combine(dict(c["oof"], ft_rank_bgel_f12=bg), dict(w, ft_rank_bgel_f12=1.0), {"is_paper": c["is_paper_train"]})
def prio(p):
    cuts = H.crossfit(p, y, f, ids)["cuts"]; cut = np.array([cuts[k] for k in f])
    return np.where(p>cut, p-cut+1e-6*0, 0.0) + np.where(p>cut, 1e-9, 0)
pa, pb = prio(v3c), prio(cand)
S=[]
for i in range(2000):
    idx = rng.choice(len(y), 298, replace=False)
    S.append((score(ids[idx], pa[idx], y[idx])[0], score(ids[idx], pb[idx], y[idx])[0]))
S=np.array(S); d=S[:,1]-S[:,0]
print(f"298-row subsets (2000): v3c mean {S[:,0].mean():.4f} sd {S[:,0].std():.4f}; cand mean {S[:,1].mean():.4f} sd {S[:,1].std():.4f}")
print(f"  diff mean {d.mean():+.4f} sd {d.std():.4f}; corr {np.corrcoef(S.T)[0,1]:.3f}; P(cand>v3c) {(d>0).mean():.2f}")
