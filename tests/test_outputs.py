"""Integration evidence using real sample exports (not mock data)."""
import csv,gzip,json
from pathlib import Path
from unittest import TestCase
from scipy.sparse import load_npz

ROOT=Path(__file__).resolve().parents[1]/"outputs"/"jerusalem"
def rows(path):
    with gzip.open(path,"rt",encoding="utf-8",newline="") as f:return list(csv.DictReader(f))

class RealSampleTests(TestCase):
    def setUp(self):
        if not ROOT.exists():self.skipTest("Run Jerusalem pipeline first")
    def test_g02_matches_v7(self):
        stats=json.loads((ROOT/"G02/stats.json").read_text())
        self.assertEqual((stats["nodes"],stats["nonloop_edges"],stats["same_label_edges"]),(6,9,5))
        A=load_npz(ROOT/"G02/gcn_normalized.npz")
        self.assertAlmostEqual(A[0,0],1/3);self.assertAlmostEqual(A[0,2],1/(15**.5));self.assertAlmostEqual(A[0,5],1/(18**.5))
    def test_textgcn_matches_v7(self):
        meta=json.loads((ROOT/"G05/pmi_stats.json").read_text())
        self.assertEqual((meta["windows"],meta["vocab"]),(1700,783))
        edges={(r["source"],r["target"],r["relation"]):float(r["weight"]) for r in rows(ROOT/"G05/edges.csv.gz")}
        self.assertAlmostEqual(edges["D1","W:peace","tfidf"],.8109302162,places=8)
        self.assertAlmostEqual(edges["W:israeli","W:peace","ppmi"],.501,places=3)
        self.assertAlmostEqual(edges["W:embassy","W:jerusalem","ppmi"],.295,places=3)
        self.assertNotIn(("D1","W:jerusalem","tfidf"),edges)
    def test_graph_integrity(self):
        for path in sorted(ROOT.glob("G*")):
            ns=rows(path/"nodes.csv.gz");es=rows(path/"edges.csv.gz")
            ids={n["node_id"] for n in ns}
            self.assertEqual(len(ns),len(ids))
            self.assertTrue(all(e["source"] in ids and e["target"] in ids for e in es))
            s=json.loads((path/"stats.json").read_text())
            self.assertEqual(s["nodes"],len(ns));self.assertEqual(s["edge_rows"],len(es))
    def test_predicate_from_real_title(self):
        es=rows(ROOT/"G03/evidence.csv.gz")
        self.assertTrue(any(e["article_id"]=="D1" and e["entity_a"]=="EU" and e["entity_b"]=="Trump" and e["relation"]=="warns" for e in es))
