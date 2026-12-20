from unittest import TestCase
from pathlib import Path
from tempfile import TemporaryDirectory
import json,numpy as np
from scipy.sparse import csr_matrix
from isot_gnn.data import Article,tokenize
from isot_gnn.features import features
from isot_gnn.graphs.similarity import knn_edges
from isot_gnn.graphs.textgcn import pmi_counts
from isot_gnn.graphs.entities import extract
from isot_gnn.export import ExportGraph

def article(i,words,label=1):
    return Article(i,"True",0,words,"","",label,words,tuple(words.split()))

class CoreTests(TestCase):
    def test_tokenization(self):
        self.assertEqual(tokenize("Reuters: The EU warns Trump!"),("eu","warns","trump"))
    def test_two_tfidf_variants(self):
        _,_,_,smooth,raw=features([article("A","common peace"),article("B","common news")],{"min_df":1,"max_vocab":None})
        self.assertEqual(raw[0,0],0)
        self.assertAlmostEqual(np.linalg.norm(smooth[0].toarray()),1)
    def test_knn_symmetry_tie(self):
        X=csr_matrix([[1.,0],[1.,0],[0,1]])
        self.assertEqual(knn_edges(X,1,.15,1),{(0,1):1.})
    def test_pmi_windows(self):
        n,c=pmi_counts([article("A","peace israel peace"),article("B","peace trump")],{"peace":0,"israel":1,"trump":2},2,1)
        self.assertEqual(n,3);self.assertEqual(c[0,0],3);self.assertEqual(c[0,1],2);self.assertEqual(c[0,2],1)
    def test_entities(self):
        mentions,_=extract([article("A","EU warns Trump")],{"EU":r"\beu\b","Trump":r"\btrump\b"})
        self.assertEqual(mentions["A"],["EU","Trump"])
    def test_export(self):
        with TemporaryDirectory() as tmp:
            with ExportGraph(tmp,False) as g:
                g.node("A","article",1);g.node("B","article",0);g.node("C","article",1)
                g.edge("A","B","sim",.5);g.edge("A","A","self",1)
            s=json.loads((Path(tmp)/"stats.json").read_text())
            self.assertEqual(s["nonloop_edges"],1);self.assertEqual(s["self_loops"],1)
            self.assertEqual(s["weak_components"],2);self.assertEqual(s["isolated_nodes_nonloop"],1)
            self.assertEqual(s["edge_homophily"],0)
