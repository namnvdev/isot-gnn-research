"""Validate topic selections, lineage and imbalance-aware agreement."""
from pathlib import Path
import json
import csv
import gzip
import unittest
import numpy as np
from isot_gnn.analysis.metrics import nearest_label_agreement, agreement_by_label, random_agreement

ROOT=Path(__file__).resolve().parents[1]/"outputs"

def rows(profile):
    with gzip.open(ROOT/profile/"articles.csv.gz","rt",encoding="utf-8") as f:
        return list(csv.DictReader(f))

class TopicTests(unittest.TestCase):
    def test_topic_counts_and_lineage(self):
        if not (ROOT/"jerusalem_all").exists():
            self.skipTest("Build topic profiles")
        all_rows=rows("jerusalem_all")
        balanced=rows("jerusalem_balanced")
        self.assertEqual(len(all_rows),484)
        self.assertEqual(sum(int(r["label"]) for r in all_rows),423)
        self.assertEqual(len(balanced),122)
        self.assertEqual(sum(int(r["label"]) for r in balanced),61)
        all_ids={r["id"] for r in all_rows}
        self.assertEqual(len(all_ids),484)
        self.assertTrue({r["id"] for r in balanced}<=all_ids)
        self.assertEqual({r["id"] for r in balanced if r["label"]=="0"},
                         {r["id"] for r in all_rows if r["label"]=="0"})
        audit=json.loads((ROOT/"jerusalem_all/data_audit.json").read_text())
        self.assertEqual(audit["topic"]["raw"]["True"]["total_occurrences"],1695)
        self.assertEqual(audit["topic"]["raw"]["Fake"]["total_occurrences"],378)
    def test_class_conditional_baseline(self):
        # two majority-class anchors covered, minority anchor uncovered
        labels=np.array([1,1,0])
        m=np.array([[1,.8,0],[.8,1,0],[0,0,1]])
        summary,records=nearest_label_agreement(m,labels)
        extra=agreement_by_label(labels,records)
        self.assertAlmostEqual(summary["agreement"],1)
        self.assertEqual(extra["by_label"]["0"]["coverage"],0)
        self.assertIsNone(extra["macro_agreement"])
        self.assertAlmostEqual(extra["covered_random_baseline"],.5)
        self.assertAlmostEqual(random_agreement(labels),1/3)
    def test_topic_analysis_outputs(self):
        p=ROOT/"analysis-v10/results.json"
        if not p.exists(): self.skipTest("Run topic analysis")
        results=json.loads(p.read_text())
        for profile,n in (("jerusalem_all",484),("jerusalem_balanced",122)):
            for g,r in results[profile]["graphs"].items():
                self.assertEqual(r["total"],n)
                self.assertEqual(sum(c["coverage"] for c in r["by_label"].values()),r["coverage"])
                self.assertEqual(sum(c["total"] for c in r["by_label"].values()),n)
                self.assertTrue(0<=r["agreement"]<=1)
