from pathlib import Path
from unittest import TestCase
from isot_gnn.topic_views import cohort,prepare
from isot_gnn.visualize import graph_config,load_config,stream,select_nodes,edge_groups
ROOT=Path(__file__).resolve().parents[1]
class TopicViewsTest(TestCase):
    def setUp(self):self.cfg=load_config(ROOT/"configs/visualization.vi.json")
    def test_shared_ids(self):
        a=self.cfg["topic_view"]["article_ids_by_profile"]
        self.assertEqual(a["jerusalem_all"],a["jerusalem_balanced"])
        for p in a:
            ids={r["id"] for r in stream(ROOT/"outputs"/p/"articles.csv.gz")}
            self.assertTrue(set(a[p])<=ids)
    def test_center_and_relations(self):
        root=ROOT/"outputs/jerusalem"; arts=list(stream(root/"articles.csv.gz"))
        for g in ["G01","G02","G03","G04","G05"]:
            cfg=prepare(root/g,g,arts,"jerusalem",graph_config(self.cfg,g))
            self.assertEqual(cfg["topic_article_ids"],["D1","D2","D3","D4","D5","D6"])
            nodes=select_nodes(root/g,g,arts,"jerusalem",cfg)
            self.assertTrue(nodes)
            if g=="G01":self.assertIn("D1::jerusalem",nodes)
            if g=="G04":self.assertEqual({n["node_type"] for n in nodes.values()},{"article","word","entity"})
            if g=="G05":self.assertIn("W:jerusalem",nodes)
            groups=edge_groups(root/g,g,nodes,cfg)
            if g=="G03":self.assertTrue(any(e["relation"]=="warns" for es in groups.values() for e in es))
