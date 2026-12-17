import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from pair_l2.model import grams, components, scale
from pair_l2.validation import confirmation, matched
from pair_l2.optimize import learn, threshold
from pair_l2.validation import inner_splits
from pair_l2.cache import path_for

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"src"))
from reading_priority import baseline, crossfit, data, metric


def priority_fraction(ids, scores, fraction):
    if not 0 < fraction <= 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid fraction or scores")
    order = np.lexsort((np.asarray(ids).astype(str),-scores))
    ranks = np.argsort(order)
    k = round(len(scores)*fraction)
    return np.where(ranks < k,10*(k-ranks)/max(k,1),0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",nargs="?",default="predict",choices=["predict","fit","score","matched","confirm"])
    parser.add_argument("--cutoff-trial",action="store_true",help="Replay the earlier threshold experiment")
    parser.add_argument("--baseline",action="store_true",help="Validate with the previous 0.04 penalty")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    args.fraction = not args.cutoff_trial
    if args.cutoff_trial and args.mode=="predict":
        parser.error("Cutoff trial is for evaluation only")
    cfg = json.loads((HERE/"config.json").read_text())
    if args.baseline:
        if args.mode not in ("confirm","matched","fit"):
            parser.error("Baseline replay supports fit, confirm and matched only")
        cfg["optimizer"]["penalty"] = .04
    if (cfg["seed"],cfg["folds"]) != (crossfit.SEED,crossfit.N_FOLDS):
        raise ValueError("Unexpected cross-fit settings")
    tr,te = data.load_frames()
    frame = pd.concat([tr,te],ignore_index=True)
    titles = frame.title.fillna("").to_numpy()
    ids = tr.id.astype(str).to_numpy()
    y = tr.Label.to_numpy(dtype=int)
    matrices = grams(data.ARTIFACTS,len(frame))
    weights,cutoff = cfg["weights"],cfg["cutoff"]

    receipt = HERE/"rank_outputs.json"
    recorded = json.loads(receipt.read_text()) if data.RECORDED_CACHE and receipt.exists() else {}

    extra = HERE/"mini_outputs.json"
    if data.RECORDED_CACHE and extra.exists():
        recorded.update(json.loads(extra.read_text()))

    def inputs(a,b):
        key = path_for(data.ARTIFACTS,frame,y,a,b,"bge_title")
        if len(a)==len(tr):
            key = data.ARTIFACTS/"khoale_ranked"/key.name
        v = np.asarray(recorded[key.stem] if key.stem in recorded else np.load(key),dtype=float)
        if v.shape != (len(b),) or not np.isfinite(v).all():
            raise ValueError(f"Invalid ranking predictions for {key.name}")
        mini = path_for(data.ARTIFACTS,frame,y,a,b,"mini_venue")
        m = np.asarray(recorded[mini.stem] if mini.stem in recorded else np.load(mini),dtype=float)
        if m.shape != (len(b),) or not np.isfinite(m).all():
            raise ValueError(f"Invalid ranking predictions for {mini.name}")
        base = components(titles,matrices,y,a,b,cfg)
        return np.column_stack([base[:,0],scale(m,m),base[:,1:],scale(v,v)])

    def report(obj):
        msg = json.dumps(obj,indent=2)
        if args.out:
            args.out.write_text(msg+"\n")
        print(msg)

    if args.mode=="predict":
        x = inputs(np.arange(len(y)),te.row.to_numpy())
        pred = x @ weights
        pri = priority_fraction(te.id,pred,cfg["fraction"])
        sub = pd.DataFrame({"id":te.id,"priority":pri})
        dest = data.container_output(HERE,cfg["output"],args.out)
        path,digest = data.write_container_csv(sub,dest,HERE/cfg["output"],cfg["expected_md5"])
        print(path,"selected",int((pri>0).sum()),"md5",digest,"expected",cfg["expected_md5"])
        return

    folds = crossfit.make_folds(tr,y)
    if args.mode=="matched":
        folds = list(matched(tr,te))
    if args.mode=="confirm":
        folds = confirmation(tr)
    equal = [0.2]*5

    def choose_fraction(batches,w):
        curves = []
        grid = np.arange(45,81)/100
        for b,x in batches:
            pred = x @ w
            order = np.lexsort((ids[b],-pred))
            ranks = np.argsort(order)
            curves.append([metric.score(ids[b],np.where(ranks<round(f*len(b)),len(b)-ranks,0),y[b])[0]
                           for f in grid])
        smoothed = np.convolve(np.mean(curves,axis=0),np.ones(9)/9,mode="valid")
        return float(grid[4:-4][smoothed.argmax()])

    def fit_weights(batches):
        result = learn(batches,y,cfg)
        result["cutoff"] = threshold(batches,y,ids,result["weights"],metric.score)
        result["equal_cutoff"] = threshold(batches,y,ids,equal,metric.score)
        if args.fraction:
            result["fraction"] = choose_fraction(batches,result["weights"])
        return result

    if args.mode=="fit":
        report(fit_weights([(b,inputs(a,b)) for a,b in folds]))
        return

    def evaluate(b,pred,c):
        pri = baseline.to_priority(pred,c)
        return (*metric.score(ids[b],pri,y[b]),int((pri>0).sum()))

    def summary(rows):
        s,q,r,n = np.mean(rows,axis=0)
        return dict(score=s,Q=q,R=r,selected=n,per_fold=[row[0] for row in rows])

    if args.mode=="score":
        oof = np.empty(len(y))
        fixed = []
        for a,b in folds:
            oof[b] = inputs(a,b)@weights
            if args.fraction:
                pri = priority_fraction(ids[b],oof[b],cfg["fraction"])
                fixed.append((*metric.score(ids[b],pri,y[b]),int((pri>0).sum())))
            else:
                fixed.append(evaluate(b,oof[b],cutoff))
        s,q,r,scores = crossfit.crossfit_score(oof,y,crossfit.fold_index(folds,len(y)),ids)
        report(dict(score=s,Q=q,R=r,per_fold=scores,protocol="Seed 42 crossfit, 200 draws of 298",
                    source="development folds used for weight fitting",public_lb=None,fixed=summary(fixed)))
        return

    learned,uniform,settings = [],[],[]
    for k,(a,b) in enumerate(folds):
        batch = [(j,inputs(i,j)) for i,j in inner_splits(tr,a,k)]
        result = fit_weights(batch)
        settings.append(result)
        held = inputs(a,b)
        prediction = held@result["weights"]
        if args.fraction:
            pri = priority_fraction(ids[b],prediction,result["fraction"])
            learned.append((*metric.score(ids[b],pri,y[b]),int((pri>0).sum())))
        else:
            learned.append(evaluate(b,prediction,result["cutoff"]))
        uniform.append(evaluate(b,held@equal,result["equal_cutoff"]))
    report(dict(nested=summary(learned),equal=summary(uniform),settings=settings))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
