"""Reproducible explanation of PMI for any pair of retained words."""
import argparse, json, math
from pathlib import Path
from isot_gnn.data import load_articles
from isot_gnn.graphs.textgcn import pmi_counts
from isot_gnn.export import save_json

def example(articles, words, cfg):
    if len(words)!=2 or words[0]==words[1]:
        raise ValueError("Specify two different preprocessed words")
    n,c=pmi_counts(articles,{w:i for i,w in enumerate(words)},cfg["pmi_window"],cfg["pmi_stride"])
    ni,nj,nij=int(c[0,0]),int(c[1,1]),int(c[0,1])
    expected=ni*nj/n if n else 0
    pmi=math.log(nij/expected) if nij and expected else None
    return dict(words=words,documents=len(articles),segment_words=cfg["pmi_window"],advance_words=cfg["pmi_stride"],
                segments=n,contains_i=ni,contains_j=nj,contains_both=nij,expected_both=expected,pmi=pmi,
                ppmi=max(0,pmi) if pmi is not None and nij>=cfg["pmi_min_count"] else 0)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",default="configs/jerusalem_all.json")
    ap.add_argument("--data-dir",default="data")
    ap.add_argument("--words",nargs=2,default=["jerusalem","embassy"])
    ap.add_argument("--output",required=True)
    a=ap.parse_args(); cfg=json.loads(Path(a.config).read_text())
    arts,_=load_articles(a.data_dir,cfg)
    result=example(arts,[w.lower() for w in a.words],cfg)
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
    save_json(dest,result);print(json.dumps(result,indent=2))
if __name__=="__main__":main()
