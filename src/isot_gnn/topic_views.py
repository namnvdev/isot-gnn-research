"""Select interpretable topic-centred views from exported graphs, without fitting models.

All weights and relations are taken verbatim from the exported graph.
"""
import csv
import re
from collections import Counter
from isot_gnn.export import csv_open

def rows(path):
    with csv_open(path, "r") as f:
        yield from csv.DictReader(f)

def cohort(articles, keyword, per_class=3, ids=None):
    if ids:
        by_id = {a["id"]: a for a in articles}
        if any(i not in by_id for i in ids):
            raise ValueError("Unknown topic article ID")
        return [by_id[i] for i in ids]
    if all(a["id"].startswith("D") for a in articles):
        return articles[:2*per_class]
    rx = re.compile(r"(?<!\w)"+re.escape(keyword)+r"(?!\w)", re.I)
    chosen = []
    for prefix in ("T","F"):
        pool = sorted((a for a in articles if a["id"].startswith(prefix)),
                      key=lambda a: (not bool(rx.search(a["title"])), a["id"]))
        chosen.extend(pool[:per_class])
    return chosen

def prepare(path, code, articles, profile, cfg):
    opts=cfg.get("topic_view", {})
    if not opts.get("enabled") or profile not in opts.get("profiles",[]) or cfg.get("selected_nodes") is not None:
        return cfg
    keyword=opts["keyword"].lower()
    ids=opts.get("article_ids_by_profile",{}).get(profile)
    sample=cohort(articles, keyword, opts.get("per_class",3), ids)
    docids=[a["id"] for a in sample]; ds=set(docids)
    nodes={r["node_id"]:r for r in rows(path/"nodes.csv.gz")}
    # Rank actual exported neighbors; prefer words deliberately chosen for topic.
    words=["W:"+w.lower() for w in opts.get("words",[keyword])]
    entities=["E:"+w for w in opts.get("entities",[])]
    edges=list(rows(path/"edges.csv.gz"))
    cfg=dict(cfg)
    cfg["topic_article_ids"]=docids
    cfg["topic_article_titles"]={a["id"]:a["title"] for a in sample}
    cfg["node_labels"]=dict(cfg.get("node_labels",{}))
    if code=="G01":
        # Separate word graphs: show one illustrative article, never merge them.
        anchor=next((d for d in docids if d+"::"+keyword in nodes),None)
        if anchor is None:
            raise ValueError("Central keyword not retained in G01; choose another keyword or increase vocabulary")
        center=anchor+"::"+keyword
        near=Counter()
        for e in edges:
            if center in (e["source"],e["target"]):
                other=e["target"] if e["source"]==center else e["source"]
                near[other]+=float(e["weight"])
        selected=[center]+[x for x,_ in sorted(near.items(),key=lambda a:(-a[1],a[0]))[:opts.get("word_neighbors",6)]]
        cfg["positions"]={center:[0,0]}
        cfg["subtitle"]=opts.get("g01_subtitle","Bài {anchor}: lân cận từ khóa").replace("{anchor}",anchor)
        cfg["topic_displayed_article_ids"]=[anchor]
    elif code=="G02":
        selected=docids
        cfg["topic_displayed_article_ids"]=docids
        # ID remains stable; full titles are exported beside the preview.
        if profile != "jerusalem":
            cfg["node_labels"].update({d:f"D{i+1} ({d})" for i,d in enumerate(docids)})
    elif code=="G03":
        evidence=[r for r in rows(path/"evidence.csv.gz") if r["article_id"] in ds]
        mentioned={r["entity_a"] for r in evidence}|{r["entity_b"] for r in evidence}
        mentioned|={r["entity"] for r in rows(path/"mentions.csv.gz") if r["article_id"] in ds}
        selected=[e for e in entities if e[2:] in mentioned and e in nodes][:5]
        # Restrict relation display to evidence from cohort, but retain exported (profile-wide) weights.
        allowed={( "E:"+r["entity_a"],"E:"+r["entity_b"],r["relation"]) for r in evidence}
        allowed|={(b,a,r) for a,b,r in allowed if r=="co_mentioned"}
        cfg["allowed_edge_keys"]=[list(x) for x in sorted(allowed)]
        cfg["topic_displayed_article_ids"]=docids
    else:
        displayed=docids[:1]+docids[-2:]
        # Prefer D1,D3,D6 to match the report's architecture figures on the legacy sample.
        if profile=="jerusalem" and set(["D1","D3","D6"])<=ds:
            displayed=["D1","D3","D6"]
        connected={e["target"] for e in edges if e["source"] in displayed}
        selected_words=[w for w in words if w in nodes and (w in connected or (code=="G05" and w=="W:"+keyword))]
        selected_entities=[e for e in entities if e in connected and e in nodes]
        selected=displayed+selected_words[:(3 if code=="G04" else 4)]
        if code=="G04":
            selected+=selected_entities[:3]
        cfg["topic_displayed_article_ids"]=displayed
        def spread(seq,x):
            return {k:[x,0 if len(seq)==1 else 1-2*i/(len(seq)-1)] for i,k in enumerate(seq)}
        if code=="G04":
            cfg["positions"]={**spread(displayed,0),**spread(selected_words[:3],-1.5),**spread(selected_entities[:3],1.5),**cfg.get("positions",{})}
        else:
            def horizontal(seq,y):
                return {k:[0 if len(seq)==1 else -1.2+2.4*i/(len(seq)-1),y] for i,k in enumerate(seq)}
            cfg["positions"]={**horizontal(displayed,0.8),**horizontal(selected_words[:4],-0.8),**cfg.get("positions",{})}
            cfg["label_sources_by_relation"]={"tfidf":displayed[:1]}
        if profile != "jerusalem":
            cfg["node_labels"].update({d:f"D{docids.index(d)+1} ({d})" for d in displayed})
    cfg["selected_nodes"]=list(dict.fromkeys(selected))
    cfg["subtitle"]=cfg.get("subtitle","{profile_label}")
    return cfg
