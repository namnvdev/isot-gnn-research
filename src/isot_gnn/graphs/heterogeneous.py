from collections import Counter
from isot_gnn.features import top_words
from isot_gnn.export import ExportGraph

def build(path,articles,index,mentions,cfg):
    words=set()
    # One bounded top-frequency word selection per document.
    for a in articles:words.update(top_words(a,index,cfg["max_words_per_doc"]))
    with ExportGraph(path,True) as g:
        for a in articles:g.node(a.id,"article",a.label,a.id,a.id)
        for w in sorted(words):g.node("W:"+w,"word",display=w)
        for e in sorted({x for ns in mentions.values() for x in ns}):g.node("E:"+e,"entity",display=e)
        for a in articles:
            for w in top_words(a,index,cfg["max_words_per_doc"]):
                g.edge(a.id,"W:"+w,"contains",1);g.edge("W:"+w,a.id,"contains_inverse",1)
            for e in mentions[a.id]:
                g.edge(a.id,"E:"+e,"mentions",1);g.edge("E:"+e,a.id,"mentions_inverse",1)
