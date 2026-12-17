import json
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE),str(HERE.parents[1]/"src")]
from pair_l2.cache import path_for
from pair_l2.model import components
from pair_l2.validation import confirmation, inner_splits, matched
from reading_priority import crossfit, data


class TestPairL2(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((HERE/"config.json").read_text())

    def test_submission(self):
        path = HERE/self.cfg["output"]
        data.validate_submission(pd.read_csv(path),distinct=True)
        pri = pd.read_csv(path).priority.to_numpy()
        self.assertEqual((pri>0).sum(),round(len(pri)*self.cfg["fraction"]))
        self.assertEqual(data.md5(path),self.cfg["expected_md5"])

    def test_cap(self):
        self.assertEqual(len(self.cfg["weights"]),5)
        self.assertAlmostEqual(sum(self.cfg["weights"]),1)
        fit = json.loads((HERE/"fit.json").read_text())
        self.assertEqual(self.cfg["weights"],fit["weights"])
        self.assertEqual(self.cfg["fraction"],fit["fraction"])
        self.assertLess(fit["final_loss"],fit["initial_loss"])

    def test_label_isolation(self):
        titles = np.array(["data model","data graph","logic graph","logic model","graph","data"])
        y = np.array([1,2,4,5,3,2])
        def fit():
            return components(titles,[np.eye(6)]*3,y,np.arange(4),np.arange(4,6),self.cfg)
        x = fit()
        self.assertEqual(x.shape,(2,3))
        y[4:] = 1
        np.testing.assert_allclose(x,fit())

    def test_matched_folds(self):
        tr,te = data.load_frames()
        groups = tr.title.str.normalize("NFKC").str.casefold().str.replace(r"\W+", " ",regex=True).str.strip()
        for a,b in matched(tr,te):
            self.assertFalse(set(groups.iloc[a]) & set(groups.iloc[b]))
            self.assertEqual(tr.venue.iloc[b].value_counts().to_dict(),te.venue.value_counts().to_dict())


    def test_gradient(self):
        from pair_l2.optimize import objective
        rng = np.random.default_rng(1)
        d = rng.normal(size=(40,5))
        w = np.full(5,.2)
        cost = np.full(40,1/40)
        def loss(weights):
            return objective(weights,d,cost,.01)
        h = 1e-6
        numeric = [(loss(w+h*v)[0]-loss(w-h*v)[0])/(2*h) for v in np.eye(5)]
        np.testing.assert_allclose(loss(w)[1],numeric,atol=1e-8)

    def test_projection(self):
        from pair_l2.optimize import project
        v = project(np.array([-1.,0.,2.,3.,1.]),.01)
        self.assertTrue(np.all(v>=.01))
        self.assertAlmostEqual(v.sum(),1.)


    def test_nested_splits(self):
        from pair_l2.validation import confirmation,inner_splits
        tr = data.load_train()
        for k,(a,b) in enumerate(confirmation(tr)):
            covered = []
            for fit,held in inner_splits(tr,a,k):
                self.assertFalse(np.intersect1d(fit,held).size)
                np.testing.assert_array_equal(np.sort(np.r_[fit,held]),np.sort(a))
                covered.extend(held)
            np.testing.assert_array_equal(np.sort(covered),np.sort(a))

    def test_rank_receipt(self):
        arrays = json.loads((HERE/"rank_outputs.json").read_text())
        self.assertEqual(len(arrays),46)
        self.assertTrue(all(np.isfinite(scores).all() for scores in arrays.values()))

        mini = json.loads((HERE/"mini_outputs.json").read_text())
        self.assertEqual(len(mini),46)
        self.assertTrue(all(np.isfinite(scores).all() for scores in mini.values()))

        tr,te = data.load_frames()
        frame = pd.concat([tr,te],ignore_index=True)
        y = tr.Label.to_numpy(dtype=int)
        splits = list(crossfit.make_folds(tr,y))
        for folds in (list(matched(tr,te)),confirmation(tr)):
            for k,(a,b) in enumerate(folds):
                splits.append((a,b))
                splits.extend(inner_splits(tr,a,k))
        splits.append((np.arange(len(y)),te.row.to_numpy()))
        self.assertEqual(len(splits),46)
        for name,recorded in (("mini_venue",mini),("bge_title",arrays)):
            keys = {path_for(HERE,frame,y,a,b,name).stem: len(b) for a,b in splits}
            self.assertEqual(len(keys),46)
            self.assertEqual(set(recorded),set(keys))
            self.assertTrue(all(len(recorded[key]) == size for key,size in keys.items()))

    def test_cache_input_dependencies(self):
        from pair_l2.cache import path_for
        frame = pd.DataFrame({"id":[1,2,3],"title":["x","y","z"],"venue":["a","a","b"]})
        labels = np.array([1,3,5])
        def key(name):
            return path_for(HERE,frame,labels,np.array([0,1]),np.array([2]),name)
        first = key("mini_venue")
        bge = key("bge_title")
        labels[2]=1
        self.assertEqual(first,key("mini_venue"))
        frame.loc[2,"venue"]="c"
        self.assertNotEqual(first,key("mini_venue"))
        self.assertEqual(bge,key("bge_title"))

    def test_weight_regularization(self):
        from pair_l2.optimize import objective
        w = np.array([.1,.2,.3,.1,.3])
        pairs = np.eye(5)
        cost = np.full(5,.2)
        penalty = self.cfg["optimizer"]["penalty"]
        self.assertEqual(penalty,.05)
        value,grad = objective(w,pairs,cost,penalty)
        plain,base_grad = objective(w,pairs,cost,0.)
        self.assertAlmostEqual(value-plain,.5*penalty*(w@w))
        np.testing.assert_allclose(grad-base_grad,penalty*w)

