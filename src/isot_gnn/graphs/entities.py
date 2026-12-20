"""Restricted lexical entity extraction; relation candidates are attributed to source text."""
from collections import Counter
from itertools import combinations
import re
from isot_gnn.export import ExportGraph,write_csv

# Explicit verbs with conservative short intervening spans; never factual verification.
PREDICATE=re.compile(r"^\s*(?:has\s+|had\s+|will\s+)?(warns?|warned|recognizes?|recognized|recognising|recognizing|supports?|supported|opposes?|opposed|condemns?|condemned)\s*$",re.I)

def extract(articles,patterns):
    compiled={name:re.compile(pattern,re.I) for name,pattern in patterns.items()}
    mentions={}
    for a in articles:mentions[a.id]=[name for name,rx in compiled.items() if rx.search(a.text)]
    return mentions,compiled

def build(path,articles,mentions,compiled):
    co=Counter();rel=Counter();evidence=[]
    for a in articles:
        for u,v in combinations(sorted(mentions[a.id]),2):
            co[u,v]+=1;evidence.append((u,v,"co_mentioned",a.id,"article",""))
        # Only title to make provenance precise and avoid extracting claims across sentences.
        spans=sorted((m.start(),m.end(),name) for name,rx in compiled.items() for m in rx.finditer(a.title))
        for (_,end,u),(start,_,v) in zip(spans,spans[1:]):
            if end>start or u==v:continue
            match=PREDICATE.fullmatch(a.title[end:start])
            if match:
                predicate=match.group(1).lower()
                rel[u,v,predicate]+=1;evidence.append((u,v,predicate,a.id,"title",a.title))
    with ExportGraph(path,True) as g:
        for name in sorted({n for ns in mentions.values() for n in ns}):g.node("E:"+name,"entity",display=name)
        # Bidirectional co-mentions kept distinct from directed predicate candidates.
        for (u,v),count in sorted(co.items()):
            for x,y in ((u,v),(v,u)):g.edge("E:"+x,"E:"+y,"co_mentioned",count,count)
        for (u,v,r),count in sorted(rel.items()):g.edge("E:"+u,"E:"+v,r,count,count)
    write_csv(path/"evidence.csv.gz",["entity_a","entity_b","relation","article_id","source_field","title_evidence"],evidence)
    write_csv(path/"mentions.csv.gz",["article_id","entity"],((a.id,n) for a in articles for n in mentions[a.id]))
