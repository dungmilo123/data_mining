"""Replay the last two saved BGE checkpoints on the 596 paper titles."""
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_model
from train_bge import data, _Reg, AutoTokenizer, path_for


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    tr,te=data.load_frames()
    frame=pd.concat([tr,te],ignore_index=True)
    a,b=np.arange(len(tr)),te.row.to_numpy(copy=True)
    base=data.ARTIFACTS/"khoale_dual"/"bge-small-en-v1.5"
    out=data.ARTIFACTS/"khoale_ranked"
    key=path_for(data.ARTIFACTS,frame,tr.Label.to_numpy(),a,b,"bge_title")
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=_Reg(str(base)).eval().to(device)
    tok=AutoTokenizer.from_pretrained(str(base))
    tokens=tok(frame.title.fillna("").tolist(),padding=True,truncation=True,max_length=48,return_tensors="pt")
    tokens={k:v.to(device) for k,v in tokens.items()}
    saved=[]
    for epoch in (3,4):
        load_model(model,str(out/f"epoch{epoch}.safetensors"),device=device)
        preds=[model({k:v[idx] for k,v in tokens.items()}) for idx in np.array_split(b,10)]
        saved.append(torch.cat(preds).cpu().numpy())
    delta=np.mean(saved,axis=0)-np.load(out/key.name)
    print("Max absolute error",np.abs(delta).max())
    np.testing.assert_allclose(delta,0,atol=1e-4)


if __name__=="__main__":
    main()
