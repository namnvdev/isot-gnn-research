from pathlib import Path
from unittest import TestCase
import numpy as np
from scipy.sparse import csr_matrix
from isot_gnn.analysis.pca_trace import calculate
from isot_gnn.analysis.representations import BUILDERS, rows, cosine_matrix
from isot_gnn.analysis.metrics import pca_from_cosine

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "jerusalem_balanced"

class PCATraceTests(TestCase):
    def test_matches_direct_svd(self):
        x = csr_matrix([[1., 2., 0.], [2., 1., 5.], [0., 1., 2.], [2., 0., 0.]])
        z,k,kc,val,u,coords,var,mean,loads,err=calculate(x)
        centered=z.toarray()-mean
        _,sigma,_=np.linalg.svd(centered,full_matrices=False)
        np.testing.assert_allclose(val[:2],sigma[:2]**2,atol=1e-12)
        np.testing.assert_allclose(centered@loads,coords,atol=1e-12)
        np.testing.assert_allclose(kc,centered@centered.T,atol=1e-12)
        self.assertLess(err,1e-12)

    def test_zero_and_constant(self):
        for x in [csr_matrix((3,0)), csr_matrix(np.ones((3,2))),csr_matrix((3,2))]:
            _,_,_,_,_,coords,var,_,_,_=calculate(x)
            np.testing.assert_allclose(coords,0,atol=1e-10)
            np.testing.assert_allclose(var,0)

    def test_real_feature_dictionary_and_equivalence(self):
        articles=list(rows(ROOT/"articles.csv.gz"))
        index={a["id"]:i for i,a in enumerate(articles)}
        for g,builder in BUILDERS.items():
            with self.subTest(graph=g):
                x,names=builder(ROOT,index,named=True)
                self.assertEqual(len(names),x.shape[1])
                self.assertEqual(len(set(names)),len(names))
                original=builder(ROOT,index)
                np.testing.assert_allclose(cosine_matrix(x), cosine_matrix(original),atol=1e-12)
                *_,coords,var,mean,loads,err=calculate(x)
                old,oldvar=pca_from_cosine(cosine_matrix(original))
                np.testing.assert_allclose(var[:2],oldvar,atol=1e-10)
                np.testing.assert_allclose(coords,old,atol=1e-10)
                self.assertLess(err,1e-10)
