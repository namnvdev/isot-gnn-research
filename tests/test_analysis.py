from pathlib import Path
from unittest import TestCase
import numpy as np
from scipy.sparse import csr_matrix
from isot_gnn.analysis.representations import cosine_matrix, load_profile
from isot_gnn.analysis.metrics import nearest_label_agreement, random_agreement, pca_from_cosine

ROOT = Path(__file__).resolve().parents[1] / "outputs"

class AnalysisTests(TestCase):
    def test_zero_vector_and_normalization(self):
        mat = cosine_matrix(csr_matrix([[1.,0.],[0.,0.],[2.,0.]]))
        np.testing.assert_allclose(mat, [[1,0,1],[0,0,0],[1,0,1]])
    def test_tied_neighbors_exclude_self_and_zero(self):
        m = np.array([[1,.5,.5,0],[.5,1,.1,0],[.5,.1,1,0],[0,0,0,0]])
        score, records = nearest_label_agreement(m, np.array([1,1,0,0]))
        self.assertEqual(score["coverage"],3)
        self.assertEqual(records[0],([1,2],.5,.5))
        self.assertIsNone(records[3][2])
        self.assertAlmostEqual(score["agreement"],.5)
    def test_random_baseline(self):
        self.assertAlmostEqual(random_agreement(np.array([1]*150+[0]*150)),149/299)
    def test_pca_identity(self):
        x,var=pca_from_cosine(np.ones((3,3)))
        np.testing.assert_allclose(x,0); np.testing.assert_allclose(var,0)
    def test_v9_results(self):
        if not (ROOT/"pilot").exists(): self.skipTest("Run pilot first")
        ids,labels,mats=load_profile(ROOT/"pilot")
        self.assertEqual(len(ids),300)
        for g,expected,coverage in [
            ("G01",.8133333333333334,300),("G02",.73,300),("G03",.6794907693717218,252),
            ("G04",.84,300),("G05",.7866666666666666,300)]:
            result,_=nearest_label_agreement(mats[g],labels)
            self.assertEqual(result["coverage"],coverage)
            self.assertAlmostEqual(result["agreement"],expected,places=10)
            coords,var=pca_from_cosine(mats[g])
            self.assertEqual(coords.shape,(300,2));self.assertTrue(np.isfinite(coords).all())
    def test_v9_jerusalem(self):
        ids,labels,mats=load_profile(ROOT/"jerusalem")
        self.assertEqual(ids,["D1","D2","D3","D4","D5","D6"])
        for g,val in zip(mats,(.1635,.4298,1.0,.237,.2499)):
            self.assertAlmostEqual(mats[g][2,5],val,places=3)
    def test_document_limit(self):
        with self.assertRaises(ValueError):load_profile(ROOT/"jerusalem",max_documents=5)
