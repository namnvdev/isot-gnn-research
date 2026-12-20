"""Streaming compressed CSV exports and weak-connectivity statistics."""
from collections import Counter
from pathlib import Path
import csv,gzip,json,math
from time import perf_counter

def save_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

def csv_open(path,mode):
    return gzip.open(path,mode+"t",encoding="utf-8",newline="") if str(path).endswith(".gz") else open(path,mode,encoding="utf-8",newline="")

def write_csv(path,header,rows):
    with csv_open(path,"w") as f:
        wr=csv.writer(f);wr.writerow(header);wr.writerows(rows)

class UnionFind:
    def __init__(self):self.parent={};self.size={}
    def add(self,a):
        if a in self.parent:raise ValueError(f"Duplicate node: {a}")
        self.parent[a]=a;self.size[a]=1
    def find(self,a):
        while self.parent[a]!=a:
            self.parent[a]=self.parent[self.parent[a]];a=self.parent[a]
        return a
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return
        if self.size[a]<self.size[b]:a,b=b,a
        self.parent[b]=a;self.size[a]+=self.size[b];del self.size[b]

class ExportGraph:
    """One row per unique undirected edge or directed edge; loops kept separately."""
    def __init__(self,path,directed,grouped=False):
        self.path=Path(path); self.path.mkdir(parents=True,exist_ok=True)
        self.directed=directed;self.grouped=grouped; self.uf=UnionFind()
        self.node_types=Counter();self.edge_types=Counter();self.labels={}; self.n=0;self.e=0;self.loops=0
        self.same=0;self.labeled=0;self.weight_sum=0.;self.min_weight=None;self.max_weight=None
        self.comp=0;self.largest=0;self.isolates=0;self.incident=set();self.started=perf_counter()
    def __enter__(self):
        self.nf=csv_open(self.path/"nodes.csv.gz","w");self.ef=csv_open(self.path/"edges.csv.gz","w")
        self.nw=csv.writer(self.nf);self.ew=csv.writer(self.ef)
        self.nw.writerow(["node_id","node_type","label","article_id","display"])
        self.ew.writerow(["source","target","relation","weight","evidence_count"])
        return self
    def node(self,node,kind,label="",article="",display=""):
        self.uf.add(node); self.n+=1;self.node_types[kind]+=1
        if label!="":self.labels[node]=int(label)
        self.nw.writerow([node,kind,label,article,display or node])
    def edge(self,a,b,rel,w=1.0,evidence=1):
        if not math.isfinite(float(w)) or w<0:raise ValueError("Invalid edge weight")
        if a not in self.uf.parent or b not in self.uf.parent:raise ValueError(f"Unknown node: {a} {b}")
        self.ew.writerow([a,b,rel,format(float(w),".12g"),evidence]);self.edge_types[rel]+=1
        if a==b:self.loops+=1;return
        self.e+=1;self.incident.update((a,b));self.uf.union(a,b)
        self.weight_sum+=float(w);self.min_weight=float(w) if self.min_weight is None else min(self.min_weight,float(w));self.max_weight=float(w) if self.max_weight is None else max(self.max_weight,float(w))
        if a in self.labels and b in self.labels:
            self.labeled+=1;self.same+=self.labels[a]==self.labels[b]
    def finish_component_group(self):
        self.comp+=len(self.uf.size);self.largest=max(self.largest,max(self.uf.size.values(),default=0))
        self.isolates+=len(self.uf.parent)-len(self.incident)
        self.uf=UnionFind();self.incident.clear();self.labels.clear()
    def __exit__(self,typ,val,tb):
        self.nf.close();self.ef.close()
        if typ:return
        self.finish_component_group()
        denom=self.n*(self.n-1)
        stats={"nodes":self.n,"nonloop_edges":self.e,"self_loops":self.loops,"edge_rows":self.e+self.loops,
               "directed":self.directed,"node_types":dict(self.node_types),"edge_types":dict(self.edge_types),
               "mean_degree_or_outdegree":(self.e if self.directed else 2*self.e)/self.n if self.n else 0,
               "density_simple_nonloop":((self.e if self.directed else self.e*2)/denom if denom else 0),
               "weak_components":self.comp,"largest_weak_component":self.largest,"isolated_nodes_nonloop":self.isolates,
               "labeled_doc_edges":self.labeled,"same_label_edges":self.same,"edge_homophily":self.same/self.labeled if self.labeled else None,
               "nonloop_mean_weight":self.weight_sum/self.e if self.e else None,
               "nonloop_min_weight":self.min_weight,"nonloop_max_weight":self.max_weight,
               "build_export_seconds":round(perf_counter()-self.started,4)}
        # Density is defined only for simple single-relation graphs; multi-relation may have parallel pairs.
        if self.directed and len(self.edge_types)>1:stats["density_simple_nonloop"]=None
        save_json(self.path/"stats.json",stats)
