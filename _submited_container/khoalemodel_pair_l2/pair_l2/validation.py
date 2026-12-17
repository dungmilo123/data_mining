from sklearn.model_selection import StratifiedGroupKFold


def confirmation(frame):
    groups = (frame.title.str.normalize("NFKC").str.casefold()
              .str.replace(r"\W+", " ", regex=True).str.strip())
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=20261213)
                .split(frame, frame.Label, groups))


def matched(train, test):
    """Draw whole title groups out of fit, retaining the test venue counts in query."""
    import numpy as np
    groups = (train.title.str.normalize("NFKC").str.casefold()
              .str.replace(r"\W+", " ", regex=True).str.strip())
    for seed in range(8801, 8806):
        rng = np.random.default_rng(seed)
        held = np.sort(np.concatenate([
            rng.choice(np.flatnonzero(train.venue.to_numpy()==venue), size=int(count), replace=False)
            for venue,count in test.venue.value_counts().sort_index().items()
        ]))
        fit = np.flatnonzero(~groups.isin(groups.iloc[held]))
        yield fit,held


def inner_splits(tr,a,k):
    groups = tr.title.str.normalize("NFKC").str.casefold().str.replace(r"\W+", " ",regex=True).str.strip().to_numpy()
    inner = StratifiedGroupKFold(3,shuffle=True,random_state=42+k)
    return [(a[i],a[j]) for i,j in inner.split(a,tr.Label.to_numpy()[a],groups[a])]
