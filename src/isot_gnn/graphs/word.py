from collections import Counter
from isot_gnn.features import top_words
from isot_gnn.export import ExportGraph,write_csv

def build(path,articles,index,cfg):
    """Disjoint per-document word graphs. No adjacency across document boundaries."""
    per=[]
    with ExportGraph(path,False,grouped=True) as g:
        for a in articles:
            selected=set(top_words(a,index,cfg["max_words_per_doc"]))
            for word in sorted(selected):g.node(a.id+"::"+word,"word",article=a.id,display=word)
            edges=Counter()
            for i,w in enumerate(a.tokens):
                if w not in selected:continue
                for v in a.tokens[i+1:i+cfg["word_window"]]:
                    if v in selected and v!=w:edges[tuple(sorted((w,v)))]+=1
            for (u,v),n in sorted(edges.items()):g.edge(a.id+"::"+u,a.id+"::"+v,"cooccurs",n,n)
            per.append((a.id,len(selected),len(edges),2*len(edges)/len(selected) if selected else 0))
            g.finish_component_group()
    write_csv(path/"per_document.csv.gz",["article_id","nodes","edges","mean_degree"],per)
