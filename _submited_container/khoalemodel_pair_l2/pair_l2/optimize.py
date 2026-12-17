import numpy as np
from scipy.special import expit


def project(v, floor):
    """Euclidean projection to weights summing to one with a lower bound."""
    mass = 1 - len(v)*floor
    if mass <= 0 or floor < 0:
        raise ValueError("Invalid floor")
    u = np.sort(v)[::-1]
    cuts = (np.cumsum(u)-mass)/np.arange(1,len(u)+1)
    threshold = cuts[np.flatnonzero(u>cuts)[-1]]
    return np.maximum(v-threshold,0)+floor


def objective(w, differences, importance, penalty):
    margin = differences @ w
    loss = importance @ np.logaddexp(0,-margin) + .5*penalty*(w@w)
    grad = penalty*w - differences.T @ (importance*expit(-margin))
    return loss,grad


def learn(batches, labels, cfg):
    """Sample pairs only within each held-out batch. Return the projected GD solution."""
    params = cfg["optimizer"]
    rng = np.random.default_rng(cfg["seed"])
    diffs, costs = [], []
    for b,x in batches:
        y = labels[b]
        if params["pairs"] is None:
            i,j = np.nonzero(y[:,None]>y)
        else:
            i,j = rng.integers(len(b),size=(2,params["pairs"]//len(batches)))
        i,j = i[y[i]>y[j]],j[y[i]>y[j]]
        diffs.append((x[i]-x[j])/params["temperature"])
        costs.append((y[i]-y[j])/4 + cfg["bonus"]*(y[j]==1))
    d = np.vstack(diffs)
    importance = np.concatenate(costs)
    if not len(importance):
        raise ValueError("No unequal labels")
    importance /= importance.sum()
    w = np.full(d.shape[1],1/d.shape[1])
    history = []
    for _ in range(params["steps"]):
        loss,grad = objective(w,d,importance,params["penalty"])
        history.append(float(loss))
        step = params["step_size"]
        while True:
            trial = project(w-step*grad,params["minimum"])
            value,_ = objective(trial,d,importance,params["penalty"])
            if value <= loss + 1e-4*grad@(trial-w) or step < 1e-10:
                break
            step *= .5
        change = np.linalg.norm(trial-w)
        w = trial
        if change < 1e-8:
            break
    return dict(weights=w.tolist(),initial_loss=history[0],final_loss=float(value),
                iterations=len(history),pairs=len(importance))


def threshold(batches, labels, ids, weights, metric):
    # Average over nearby cutoffs to avoid selecting a single lucky boundary.
    grid = np.arange(-90,1,2)/100
    values = []
    for c in grid:
        rows = []
        for b,x in batches:
            z = x @ weights
            rows.append(metric(ids[b],np.where(z>c,z-c,0),labels[b])[0])
        values.append(np.mean(rows))
    return float(grid[4:-4][np.argmax(np.convolve(values,np.array([1,2,3,4,5,4,3,2,1])/25,mode="valid"))])
