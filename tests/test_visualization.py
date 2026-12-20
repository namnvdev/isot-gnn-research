"""Localized rendering with explicit selected nodes, independent of source dataset."""
import copy,json,tempfile
from pathlib import Path
from unittest import TestCase
from isot_gnn.visualize import graph_config, load_config, render_existing, edge_label

ROOT=Path(__file__).resolve().parents[1]

class VisualizationTests(TestCase):
    def setUp(self):
        self.cfg=load_config(ROOT/"configs/visualization.vi.json")

    def test_nested_group_config(self):
        cfg=copy.deepcopy(self.cfg)
        cfg["groups"]["G01"]["node_colors"]={"word":"#112233"}
        cfg["groups"]["G01"]["title"]="Hình 1"
        view=graph_config(cfg,"G01")
        self.assertEqual(view["node_colors"]["word"],"#112233")
        self.assertEqual(view["node_colors"]["article"],self.cfg["node_colors"]["article"])
        self.assertEqual(view["title"],"Hình 1")

    def test_decimal_and_localized_relation(self):
        cfg=graph_config(self.cfg,"G04")
        cfg["edge_label_mode"]="both"
        self.assertEqual(edge_label("G04",[{"relation":"mentions","weight":"0.25"}],cfg),"Nhắc đến: 0,25")

    def test_render_existing_custom_svg(self):
        cfg=copy.deepcopy(self.cfg)
        cfg["formats"]=["svg"]; cfg["groups"]["G02"].update({
            "selected_nodes":["D1","D3","D6"],"title":"Hình thử nghiệm tiếng Việt",
            "node_labels":{"D1":"Bài số một"}, "positions":{"D1":[0,1]},
            "filename":"custom"})
        with tempfile.TemporaryDirectory() as tmp:
            render_existing(ROOT/"outputs/jerusalem",cfg,tmp,["G02"])
            svg=(Path(tmp)/"G02/custom.svg").read_text(encoding="utf-8")
            self.assertIn("Hình thử nghiệm tiếng Việt",svg)
            self.assertIn("Bài số một",svg)
            meta=json.loads((Path(tmp)/"G02/visualization_used.json").read_text())
            self.assertEqual(set(meta["displayed_nodes"]),{"D1","D3","D6"})
            self.assertEqual(meta["displayed_edge_groups"],3)
