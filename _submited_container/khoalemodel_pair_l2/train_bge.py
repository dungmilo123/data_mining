"""Train fold-specific pairwise models. No shared supervised prediction caches."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"src"))
from reading_priority import data
from reading_priority.finetune import _Reg
from pair_l2.cache import path_for

def learn(model_path, frame, a, b, labels, save_dir=None):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _Reg(str(model_path)).to(device)
    tok = AutoTokenizer.from_pretrained(str(model_path))
    tokens = tok(frame.title.fillna("").tolist(), padding=True, truncation=True, max_length=48, return_tensors="pt")
    tokens = {k:v.to(device) for k,v in tokens.items()}
    y = torch.tensor(labels, device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(),lr=4e-5, fused=device=="cuda")
    steps = 4 * int(np.ceil(len(a)/48))
    schedule = torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min(1,(i+1)/(.1*steps),(steps-i)/(.9*steps)))
    def forward(idx):
        return model({k:v[idx] for k,v in tokens.items()}).float()
    saved = []
    for epoch in range(4):
        model.train()
        order = rng.permutation(a)
        for start in range(0,len(order),48):
            idx = torch.as_tensor(order[start:start+48],device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device=="cuda"):
                pred = forward(idx)
            truth = y[idx]
            diff = truth[:,None]-truth
            weight = torch.relu(diff) + .9*((diff>0)&(truth==1)).float()
            loss = (weight*torch.nn.functional.softplus(pred-pred[:,None])).mean()
            loss.backward()
            opt.step()
            schedule.step()
        if epoch >= 2:
            if save_dir is not None:
                from safetensors.torch import save_model
                save_dir.mkdir(parents=True,exist_ok=True)
                save_model(model,str(save_dir/f"epoch{epoch+1}.safetensors"))
            model.eval()
            with torch.no_grad():
                saved.append(torch.cat([forward(idx) for idx in np.array_split(b, int(np.ceil(len(b)/64)))]).cpu().numpy())
    return np.mean(saved,axis=0)

def main():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True, warn_only=True)
    tr,te=data.load_frames()
    import pandas as pd
    frame=pd.concat([tr,te],ignore_index=True)
    y=tr.Label.to_numpy()
    from pair_l2.validation import matched, confirmation
    from encode import fetch
    model_dir = data.ARTIFACTS/"khoale_dual"/"bge-small-en-v1.5"
    if not (model_dir/"model.safetensors").exists():
        model_dir = fetch("bge-small-en-v1.5","5c38ec7c405ec4b44b94cc5a9bb96e735b38267a","BAAI")
    splits = list(StratifiedKFold(5,shuffle=True,random_state=42).split(tr,y))
    splits.extend(matched(tr,te))
    splits.extend(confirmation(tr))
    splits.append((np.arange(len(tr)),te.row.to_numpy(copy=True)))
    from pair_l2.validation import inner_splits
    for split_set in [matched(tr,te), confirmation(tr)]:
        for k,(a,b) in enumerate(split_set):
            splits.extend(inner_splits(tr,a,k))
    for i,(a,b) in enumerate(splits):
        if np.intersect1d(a,b).size or np.max(a)>=len(y):
            raise ValueError("invalid split")
        for name in ["bge_title"]:
            dest=path_for(data.ARTIFACTS,frame,y,a,b,name)
            full = len(a)==len(tr)
            if full:
                dest=data.ARTIFACTS/"khoale_ranked"/dest.name
            if dest.exists():
                continue
            start=time.time()
            pred=learn(model_dir,frame,a,b,y,dest.parent if full else None)
            dest.parent.mkdir(parents=True,exist_ok=True)
            np.save(dest,pred)
            print(i,name,round(time.time()-start,1),flush=True)

if __name__=="__main__":
    main()
