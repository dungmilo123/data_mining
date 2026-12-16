"""Archive predictions from the exact training and validation partitions."""
from pathlib import Path
import json
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from pair_l2.validation import matched, confirmation, inner_splits
from pair_l2.cache import path_for

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"src"))
from reading_priority import data


def main():
    tr,te=data.load_frames()
    frame=pd.concat([tr,te],ignore_index=True)
    y=tr.Label.to_numpy()
    splits=list(StratifiedKFold(5,shuffle=True,random_state=42).split(tr,y))
    for group in (matched(tr,te),confirmation(tr)):
        for k,(a,b) in enumerate(group):
            splits.append((a,b))
            splits.extend(inner_splits(tr,a,k))
    splits.append((np.arange(len(tr)),te.row.to_numpy()))
    arrays={}
    for a,b in splits:
        key=path_for(data.ARTIFACTS,frame,y,a,b,"bge_title")
        if len(a)==len(tr):
            key=data.ARTIFACTS/"khoale_ranked"/key.name
        values=np.load(key)
        if values.shape!=(len(b),) or not np.isfinite(values).all():
            raise ValueError(key)
        arrays[key.stem]=values.tolist()
    if len(arrays)!=46:
        raise ValueError("Wrong number of fold outputs")
    with (HERE/"rank_outputs.json").open("x") as f:
        json.dump(arrays,f)


if __name__=="__main__":
    main()
