from hashlib import sha256
import numpy as np

def path_for(root,frame,y,a,b,name):
    mini = name=="mini_venue"
    h=sha256(b"mini-venue-137-v1" if mini else b"bge-title-v1")
    for idx in (a,b,y[a]):
        h.update(np.asarray(idx,dtype="<i8").tobytes())
    cols = ["id","title","venue"] if mini else ["id","title"]
    h.update(frame.iloc[np.r_[a,b]][cols].to_csv(index=False,lineterminator="\n").encode())
    return root/("khoale_pair" if mini else "khoale_dual")/f"{name}_{h.hexdigest()[:24]}.npy"
