"""CLI entry point: load → preprocess → sparse features → graph builders → statistics."""
import argparse,json,sys,platform,time
from pathlib import Path
from importlib.metadata import version
from scipy.sparse import save_npz
from isot_gnn.data import load_articles
from isot_gnn.features import features
from isot_gnn.export import save_json,write_csv
from isot_gnn.graphs import word,similarity,entities,heterogeneous,textgcn
from isot_gnn.visualize import preview,load_config

def run(config,data_dir,out,skip_plots=False,graphs=None,visual_config=None):
    started=time.perf_counter()
    cfg=json.loads(Path(config).read_text(encoding="utf-8"))
    for name in ["min_df","knn_k","knn_batch","word_window","pmi_window","pmi_stride","pmi_min_count"]:
        if not isinstance(cfg[name],int) or cfg[name]<1:raise ValueError(f"{name} must be positive integer")
    if cfg["word_window"]<2:raise ValueError("word_window must be >= 2")
    if not 0<cfg["cosine_threshold"]<=1:raise ValueError("cosine_threshold must be in (0,1]")
    for name in ["max_vocab","max_words_per_doc"]:
        if cfg[name] is not None and (not isinstance(cfg[name],int) or cfg[name]<1):raise ValueError(f"{name} must be null or positive integer")
    patterns=json.loads((Path(config).parent/cfg["entities_file"]).read_text(encoding="utf-8"))
    visuals=None if skip_plots else load_config(visual_config or Path(config).parent/cfg.get("visualization_file","visualization.vi.json"))
    out=Path(out)
    # prevent mixing artifacts from different datasets/configurations
    if out.exists() and any(out.iterdir()):raise FileExistsError(f"Output must be empty: {out}")
    out.mkdir(parents=True,exist_ok=True)
    print("Loading actual ISOT data...",flush=True)
    articles,audit=load_articles(data_dir,cfg)
    save_json(out/"data_audit.json",audit)
    save_json(out/"config_used.json",cfg);save_json(out/"entity_rules_used.json",patterns)
    write_csv(out/"articles.csv.gz",["id","source_file","data_row_zero_based","label","title","subject","date","token_count"],
              ((a.id,a.file,a.row,a.label,a.title,a.subject,a.date,len(a.tokens)) for a in articles))
    vocab,index,tf,X,raw=features(articles,cfg)
    feature_dir=out/"features";feature_dir.mkdir()
    save_npz(feature_dir/"tf.npz",tf);save_npz(feature_dir/"tfidf_smooth_l2.npz",X);save_npz(feature_dir/"tfidf_raw.npz",raw)
    write_csv(feature_dir/"vocabulary.csv",["column","token"],enumerate(vocab))
    write_csv(feature_dir/"article_index.csv",["row","article_id"],((i,a.id) for i,a in enumerate(articles)))
    mentions,compiled=entities.extract(articles,patterns)
    builders=[
        ("G01",lambda p:word.build(p,articles,index,cfg)),
        ("G02",lambda p:similarity.build(p,articles,X,cfg)),
        ("G03",lambda p:entities.build(p,articles,mentions,compiled)),
        ("G04",lambda p:heterogeneous.build(p,articles,index,mentions,cfg)),
        ("G05",lambda p:textgcn.build(p,articles,vocab,index,raw,cfg)),
    ]
    summary=[]
    for name,builder in builders:
        if graphs is not None and name not in graphs:continue
        print(f"Building {name} ...",flush=True)
        path=out/name;builder(path)
        if not skip_plots:preview(path,name,articles,cfg["profile"],visuals)
        stats=json.loads((path/"stats.json").read_text())
        summary.append({"graph":name,**stats})
    header=["graph","nodes","nonloop_edges","self_loops","edge_rows","directed","mean_degree_or_outdegree","density_simple_nonloop","weak_components","largest_weak_component","isolated_nodes_nonloop","labeled_doc_edges","same_label_edges","edge_homophily","nonloop_mean_weight","build_export_seconds"]
    write_csv(out/"comparison.csv",header,([row[k] for k in header] for row in summary))
    save_json(out/"comparison.json",summary)
    save_json(out/"run_manifest.json",{"status":"completed","profile":cfg["profile"],"documents":len(articles),"vocabulary":len(vocab),"graphs":[row["graph"] for row in summary],
        "python":sys.version,"platform":platform.platform(),"dependencies":{p:version(p) for p in ["numpy","pandas","scipy","scikit-learn","matplotlib"]},
        "wall_time_seconds":round(time.perf_counter()-started,3),"scope":"descriptive structural analysis only; no model fitted, no test split"})
    print("Completed:",out,flush=True)
    return summary

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/jerusalem.json")
    parser.add_argument("--data-dir",default="data")
    parser.add_argument("--output",required=True,help="New or empty output directory")
    parser.add_argument("--skip-plots",action="store_true")
    parser.add_argument("--visual-config",help="Optional path to a visualization JSON config")
    parser.add_argument("--graphs",nargs="+",choices=["G01","G02","G03","G04","G05"],help="Run selected builders; default all")
    args=parser.parse_args()
    run(args.config,args.data_dir,args.output,args.skip_plots,args.graphs,args.visual_config)

if __name__=="__main__":main()
