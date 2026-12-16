import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
from sklearn.svm import SVR


def grams(cache,n):
    out = []
    folder = cache / "khoale_dual"
    for file in [cache/"emb_all-mpnet-base-v2_title.npy",
                 folder/"specter2.npy", folder/"specter2_regression.npy"]:
        vectors = normalize(np.load(file).astype(float))
        if len(vectors) != n:
            raise ValueError(f"Unexpected row count in {file}")
        out.append(vectors @ vectors.T)
    if np.allclose(out[-1],out[-2]):
        raise ValueError("Identical adapter kernels")
    return out


def scale(train, query):
    return (query-train.mean())/max(train.std(),1e-9)


def components(titles, matrices, labels, a, b, cfg):
    gain = (labels[a]-1)/4
    blocks = []
    rows = np.r_[a,b]
    for kind, span, minimum in [("word",(1,2),1),("char_wb",(3,5),2)]:
        tf = TfidfVectorizer(analyzer=kind, ngram_range=span, min_df=minimum, sublinear_tf=True)
        tf.fit(titles[a])
        blocks.append(tf.transform(titles[rows]))
    design = hstack(blocks,format="csr")
    n = len(a)
    ridge = Ridge(alpha=cfg["alpha"],solver="lsqr",tol=1e-6).fit(design[:n],gain)
    pred = ridge.predict(design[n:])
    result = [scale(pred,pred)]

    def rbf(matrix,slope):
        cosine = matrix[np.ix_(rows,a)]
        return np.exp((cosine-1)*slope/max(1e-9,1-cosine[:n].mean()))

    def svr(block, target, key):
        model = SVR(kernel="precomputed",C=cfg[key+"_C"],epsilon=cfg[key+"_eps"])
        model.fit(block[:n],target)
        p = model.predict(block[n:])
        return scale(p,p)

    result.append(svr(rbf(matrices[0],3.5),gain,"general"))
    share = cfg["proximity_share"]
    combined = share*rbf(matrices[1],1.8) + (1-share)*rbf(matrices[2],1.8)
    target = (gain+cfg["bonus"]*(gain>0))/(1+cfg["bonus"])
    result.append(svr(combined,target,"dual"))
    return np.column_stack(result)
