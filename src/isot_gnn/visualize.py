"""Configurable, localized previews of exported graphs; never modify graph data."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Patch
from isot_gnn.data import tokenize
from isot_gnn.topic_views import prepare as prepare_topic
from isot_gnn.export import csv_open, save_json, write_csv

CODES = ("G01", "G02", "G03", "G04", "G05")


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def graph_config(config, code):
    """Group-level overrides merge nested dictionaries such as node_colors."""
    base = {k: v for k, v in config.items() if k != "groups"}
    for key, value in config.get("groups", {}).get(code, {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value
    return base


def stream(path):
    with csv_open(path, "r") as f:
        yield from csv.DictReader(f)


def select_nodes(path, code, articles, profile, cfg):
    if cfg.get("selected_nodes") is not None:
        selected = set(cfg["selected_nodes"])
    elif profile == "jerusalem":
        if code == "G01":
            selected = {articles[0]["id"] + "::" + w for w in tokenize(articles[0]["title"])}
        elif code == "G02":
            selected = {a["id"] for a in articles}
        elif code == "G03":
            selected = {n["node_id"] for n in stream(path / "nodes.csv.gz")}
        elif code == "G04":
            selected = {"D1", "D3", "D6", "W:peace", "E:Trump", "E:Jerusalem"}
        else:
            selected = {"D1", "D3", "D6", "W:peace", "W:israeli", "W:embassy", "W:jerusalem"}
    else:
        selected = set()
        for edge in stream(path / "edges.csv.gz"):
            if edge["source"] != edge["target"]:
                for node in (edge["source"], edge["target"]):
                    if len(selected) < cfg["max_auto_nodes"]:
                        selected.add(node)
                if len(selected) >= cfg["max_auto_nodes"]:
                    break
        if not selected:
            for node in stream(path / "nodes.csv.gz"):
                selected.add(node["node_id"])
                if len(selected) >= cfg["max_auto_nodes"]:
                    break
    nodes = {n["node_id"]: n for n in stream(path / "nodes.csv.gz") if n["node_id"] in selected}
    if cfg.get("selected_nodes") is not None and set(nodes) != selected:
        raise ValueError(f"{code}: node IDs not found: {sorted(selected - set(nodes))}")
    return nodes


def edge_groups(path, code, nodes, cfg):
    grouped = defaultdict(list)
    allowed = {tuple(k) for k in cfg["allowed_edge_keys"]} if "allowed_edge_keys" in cfg else None
    for edge in stream(path / "edges.csv.gz"):
        a, b = edge["source"], edge["target"]
        if allowed is not None and (a,b,edge["relation"]) not in allowed:
            continue
        if a not in nodes or b not in nodes:
            continue
        if a == b and cfg["hide_self_loops"]:
            continue
        if code == "G04" and cfg["hide_inverse_edges"] and edge["relation"].endswith("_inverse"):
            continue
        if code == "G03" and cfg["collapse_co_mentions"] and edge["relation"] == "co_mentioned" and a > b:
            continue
        grouped[a, b].append(edge)
    return grouped


def node_positions(nodes, cfg):
    n = len(nodes)
    layout = cfg["layout"]
    if layout == "circle":
        pos = {key: (math.cos(math.pi/2-2*math.pi*i/max(n, 1)),
                     math.sin(math.pi/2-2*math.pi*i/max(n, 1)))
               for i, key in enumerate(nodes)}
    elif layout == "by_type":
        types = list(dict.fromkeys(node["node_type"] for node in nodes.values()))
        pos = {}
        for i, kind in enumerate(types):
            keys = [k for k, node in nodes.items() if node["node_type"] == kind]
            x = 0 if len(types) == 1 else -1 + 2*i/(len(types)-1)
            for j, key in enumerate(keys):
                pos[key] = (x, 0 if len(keys) == 1 else 1 - 2*j/(len(keys)-1))
    else:
        raise ValueError(f"Unknown layout {layout!r}; use 'circle' or 'by_type'")
    # Partial manual coordinates override automatic coordinates without touching ID/data.
    for key, coords in cfg.get("positions", {}).items():
        if key in pos:
            if len(coords) != 2 or not all(math.isfinite(float(x)) for x in coords):
                raise ValueError(f"Invalid position for {key}")
            pos[key] = tuple(map(float, coords))
    return pos


def edge_label(code, edges, cfg):
    mode = cfg["edge_label_mode"]
    if mode == "auto":
        mode = {"G03": "both", "G04": "relation"}.get(code, "weight")
    if mode == "none":
        return ""
    if mode not in {"weight", "relation", "both"}:
        raise ValueError(f"Unknown edge_label_mode: {mode}")
    items = []
    for e in edges:
        relation = cfg["relation_labels"].get(e["relation"], e["relation"])
        weight = format(float(e["weight"]), cfg["weight_format"]).replace(".", cfg["decimal_separator"])
        items.append({"weight": weight, "relation": relation, "both": f"{relation}: {weight}"}[mode])
    return " / ".join(items)


def preview(path, code, articles, profile, config, destination=None):
    path = Path(path)
    destination = Path(destination) if destination is not None else path
    destination.mkdir(parents=True, exist_ok=True)
    cfg = graph_config(config, code)
    if cfg["max_auto_nodes"] < 1 or cfg["margin"] <= 0:
        raise ValueError("max_auto_nodes and margin must be positive")
    if not cfg["formats"] or any(fmt not in {"png", "svg", "pdf"} for fmt in cfg["formats"]):
        raise ValueError("formats must contain png, svg or pdf")
    if Path(cfg["filename"]).name != cfg["filename"] or not cfg["filename"]:
        raise ValueError("filename must be a plain filename, without extension")
    # Works with current run's Article objects and exported CSV rows.
    articles = [a if isinstance(a, dict) else {"id": a.id, "title": a.title} for a in articles]
    cfg = prepare_topic(path, code, articles, profile, cfg)
    nodes = select_nodes(path, code, articles, profile, cfg)
    grouped = edge_groups(path, code, nodes, cfg)
    pos = node_positions(nodes, cfg)
    fields = {"code": code, "graph_name": cfg["graph_names"][code],
              "profile_label": cfg["profile_labels"].get(profile, profile),
              "nodes": len(nodes), "edges": len(grouped), "profile": profile}
    with plt.rc_context({"font.family": cfg["font_family"], "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=cfg["figsize"], facecolor=cfg["background"])
        ax.set_facecolor(cfg["background"])
        ax.axis("off")
        ax.set_aspect(cfg.get("aspect", "auto"), adjustable="box")
        margin = float(cfg["margin"])
        if pos:
            xs, ys = zip(*pos.values())
            ax.set_xlim(min(xs)-margin, max(xs)+margin)
            ax.set_ylim(min(ys)-margin, max(ys)+margin)
        else:
            ax.text(.5, .5, cfg["empty_message"], ha="center", transform=ax.transAxes)
        for (a, b), edges in grouped.items():
            x, y = pos[a]
            p, q = pos[b]
            directed = code == "G04" or (code == "G03" and (
                not cfg["collapse_co_mentions"] or any(e["relation"] != "co_mentioned" for e in edges)))
            primary = next((e for e in edges if e["relation"] != "co_mentioned"), edges[0])
            color = cfg["relation_colors"].get(primary["relation"], cfg["edge_color"])
            if a == b:
                # A loop is rendered as a curved arrow beside the node, rather than a zero-length edge.
                start, end = (x-.12, y+.08), (x+.12, y+.08)
                connection = "arc3,rad=-1.8"
                anchor = (x, y+.32)
                shrink = 0
            else:
                start, end = (x, y), (p, q)
                connection = "arc3,rad=0"
                anchor = ((x+p)/2, (y+q)/2)
                shrink = cfg["edge_shrink"]
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>" if directed or a==b else "-",
                mutation_scale=cfg["arrow_size"], shrinkA=shrink, shrinkB=shrink,
                connectionstyle=connection, color=color, linewidth=cfg["edge_width"], zorder=1))
            if len(grouped) <= cfg["max_edge_labels"]:
                visible = [e for e in edges if e["relation"] not in cfg.get("hide_relation_labels", []) and (e["relation"] not in cfg.get("label_sources_by_relation", {}) or e["source"] in cfg["label_sources_by_relation"][e["relation"]])]
                label = edge_label(code, visible, cfg)
                if label:
                    dx, dy = cfg.get("edge_label_offsets", {}).get(a+"|"+b, [0, 0])
                    ax.text(anchor[0]+dx, anchor[1]+dy, label, ha="center", va="center",
                            fontsize=cfg["edge_fontsize"], color=cfg["text_color"],
                            bbox={"facecolor": cfg["background"], "edgecolor": "none", "alpha": .9, "pad": 1}, zorder=2)
        for key, node in nodes.items():
            x, y = pos[key]
            txt = cfg["node_labels"].get(key, cfg["node_labels"].get(node["display"], node["display"]))
            limit = cfg["max_label_length"]
            if limit is not None and len(txt) > limit:
                txt = txt[:max(1, limit-1)] + "…"
            ax.text(x, y, txt, ha="center", va="center", fontsize=cfg["node_fontsize"], fontweight="bold",
                    color=cfg["node_text_color"], clip_on=False,
                    bbox={"boxstyle": cfg["node_box"], "fc": cfg["node_colors"][node["node_type"]],
                          "ec": cfg["node_border_color"]}, zorder=3)
        top = .96
        if cfg["show_title"]:
            fig.text(.5, top, cfg["title"].format(**fields), ha="center", va="top",
                     fontsize=cfg["title_fontsize"], fontweight="bold", color=cfg["title_color"])
            top -= .065
        if cfg["show_subtitle"]:
            fig.text(.5, top, cfg["subtitle"].format(**fields), ha="center", va="top",
                     fontsize=cfg["subtitle_fontsize"], color=cfg["text_color"])
            top -= .06
        bottom = .045
        if cfg["show_notes"]:
            note = cfg["notes"].format(**fields)
            # Default notes describe the actual view if display switches are modified.
            if code == "G04" and not cfg["hide_inverse_edges"] and note == "Hiển thị quan hệ thuận; cạnh ngược được lưu trong dữ liệu xuất.":
                note = "Hiển thị cạnh thuận và cạnh ngược từ dữ liệu xuất."
            if code == "G04" and not cfg["hide_inverse_edges"] and note == "Forward edges displayed; reverse edges are exported.":
                note = "Forward and reverse edges displayed."
            if code == "G05" and not cfg["hide_self_loops"] and note == "Trọng số TF-IDF và PMI dương; cạnh tự nối không hiển thị.":
                note = "Trọng số TF-IDF và PMI dương; cạnh tự nối có trọng số 1."
            if code == "G05" and not cfg["hide_self_loops"] and note == "TF-IDF and positive PMI weights; self-loops omitted.":
                note = "TF-IDF and positive PMI weights; self-loop weight is 1."
            fig.text(.5, bottom, note, ha="center", va="bottom", fontsize=cfg["note_fontsize"], color=cfg["text_color"], wrap=True)
            bottom += .065
        if cfg["show_legend"] and nodes:
            types = list(dict.fromkeys(n["node_type"] for n in nodes.values()))
            handles = [Patch(facecolor=cfg["node_colors"][kind], label=cfg["type_labels"][kind]) for kind in types]
            handles += [Patch(facecolor=color, label=cfg["relation_labels"].get(rel,rel)) for rel,color in cfg.get("legend_relations",{}).items()]
            fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, bottom),
                       ncol=len(handles), frameon=False, fontsize=cfg["legend_fontsize"])
            bottom += .065
        fig.subplots_adjust(left=.08, right=.92, top=top, bottom=bottom)
        for fmt in cfg["formats"]:
            fig.savefig(destination/(cfg["filename"]+"."+fmt), dpi=cfg["dpi"],
                        bbox_inches="tight" if cfg.get("tight_crop", False) else None, pad_inches=.18, facecolor=cfg["background"])
        plt.close(fig)
    if "topic_article_titles" in cfg:
        write_csv(destination/"article_mapping.csv",["article_id","title","shown_in_graph"], ((i,t,i in cfg["topic_displayed_article_ids"]) for i,t in cfg["topic_article_titles"].items()))
    write_csv(destination/"displayed_edges.csv",["source","target","relation","weight","evidence_count"], ((e["source"],e["target"],e["relation"],e["weight"],e["evidence_count"]) for es in grouped.values() for e in es))
    # Every rendering preserves its effective configuration and selected IDs.
    save_json(destination/"visualization_used.json", {"profile": profile, "graph": code,
        "displayed_nodes": list(nodes), "displayed_edge_groups": len(grouped), "effective_config": cfg})


def render_existing(run_dir, config, output, graphs=None):
    run_dir, output = Path(run_dir), Path(output)
    manifest = load_config(run_dir/"run_manifest.json")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    articles = list(stream(run_dir/"articles.csv.gz"))
    for code in graphs or manifest["graphs"]:
        if code not in manifest["graphs"]:
            raise ValueError(f"{code} not found in existing run")
        preview(run_dir/code, code, articles, manifest["profile"], config, output/code)


def main():
    parser = argparse.ArgumentParser(description="Vẽ lại đồ thị đã xuất, không xây lại graph.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--visual-config", default="configs/visualization.vi.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--graphs", nargs="+", choices=CODES)
    args = parser.parse_args()
    render_existing(args.run_dir, load_config(args.visual_config), args.output, args.graphs)


if __name__ == "__main__":
    main()
