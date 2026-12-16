"""Fetch public AllenAI weights and encode local titles without uploading data."""
import csv
import hashlib
import os
from pathlib import Path
import urllib.request
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("DM_ARTIFACTS") or ROOT/"artifacts")/"khoale_dual"
REVISIONS = {"specter2_base":"3447645e1def9117997203454fa4495937bfbd83",
             "specter2":"2081559630a80fc5851d8f798a05ba81e9468089",
             "specter2_regression":"a9d105def7a081c8f7c5a88ab4145646901c6003"}


def fetch(name, rev, owner="allenai"):
    folder = CACHE/name
    folder.mkdir(parents=True,exist_ok=True)
    response = urllib.request.urlopen(f"https://huggingface.co/api/models/{owner}/{name}/revision/{rev}?blobs=true",timeout=30)
    for item in json.load(response)["siblings"]:
        file = item["rfilename"]
        if file not in {"config.json","model.safetensors","tokenizer.json","vocab.txt","special_tokens_map.json",
                        "tokenizer_config.json","pytorch_model.bin","adapter_config.json","pytorch_adapter.bin"}:
            continue
        if owner!="allenai" and file=="pytorch_model.bin":
            continue
        path = folder/file
        def valid(p):
            if not p.is_file() or p.stat().st_size != item["size"]:
                return False
            if "lfs" in item:
                with p.open("rb") as f:
                    return hashlib.file_digest(f,"sha256").hexdigest()==item["lfs"]["sha256"]
            return hashlib.sha1(f"blob {item['size']}\0".encode()+p.read_bytes()).hexdigest()==item["blobId"]
        if valid(path):
            continue
        print("Fetching",name,file,flush=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(f"https://huggingface.co/{owner}/{name}/resolve/{rev}/{file}",timeout=90) as r:
            with tmp.open("wb") as f:
                for chunk in iter(lambda: r.read(1024*1024), b""):
                    f.write(chunk)
        if not valid(tmp):
            raise ValueError(f"Checksum mismatch for {file}")
        tmp.replace(path)
    return folder


def main():
    paths = {k:fetch(k,v) for k,v in REVISIONS.items()}
    import torch
    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer
    torch.set_num_threads(6)
    tok = AutoTokenizer.from_pretrained(paths["specter2_base"])
    model = AutoAdapterModel.from_pretrained(paths["specter2_base"])
    titles = []
    for split in ("train","test"):
        with (ROOT/"datasets"/f"{split}.csv").open(encoding="utf-8-sig",newline="") as f:
            titles.extend(row["title"]+tok.sep_token for row in csv.DictReader(f))
    order = np.argsort([len(t) for t in titles])
    for key in ("specter2","specter2_regression"):
        model.load_adapter(str(paths[key]),load_as=key,set_active=True)
        model.eval()
        vectors = np.empty((len(titles),768),dtype=np.float32)
        with torch.inference_mode():
            for start in range(0,len(order),32):
                idx = order[start:start+32]
                batch = tok([titles[i] for i in idx],padding=True,truncation=True,max_length=512,
                            return_token_type_ids=False,return_tensors="pt")
                cls = model(**batch).last_hidden_state[:,0]
                vectors[idx] = torch.nn.functional.normalize(cls,dim=1).numpy()
                if start%640==0:
                    print(key,start,flush=True)
        np.save(CACHE/f"{key}.npy",vectors)


if __name__=="__main__":
    main()
