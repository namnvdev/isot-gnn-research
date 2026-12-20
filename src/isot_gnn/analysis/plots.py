"""Render the V9 figures from numerical results; styling is external JSON."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from .representations import GRAPHS


def configure(cfg):
    plt.rcParams.update({"font.family": cfg["font_family"], "font.size": cfg["font_size"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})


def _save(fig, root, name, cfg):
    try:
        for fmt in cfg["formats"]:
            fig.savefig(Path(root) / f"{name}.{fmt}", dpi=cfg["dpi"], bbox_inches="tight")
    finally:
        plt.close(fig)


def heatmaps(ids, labels, matrices, root, cfg):
    h = cfg["heatmap"]
    chosen = h["article_ids"] or ids
    if len(chosen) > 20:
        raise ValueError("Heatmap: select at most 20 article_ids in the configuration")
    if len(set(chosen)) != len(chosen) or not set(chosen).issubset(ids):
        raise ValueError("Invalid heatmap article_ids")
    sel = [ids.index(d) for d in chosen]
    tags = [f"{ids[i]}\n{cfg['label_names'][str(labels[i])]}" if h["show_labels"] else ids[i] for i in sel]
    fig, axs = plt.subplots(2, 3, figsize=h["figsize"], layout="constrained")
    for ax, graph in zip(axs.ravel(), GRAPHS):
        m = matrices[graph][np.ix_(sel, sel)]
        im = ax.imshow(m, vmin=0, vmax=1, cmap=h["cmap"])
        ax.set_title(f"{graph} · {cfg['graph_names'][graph]}", fontsize=cfg["panel_title_font_size"], fontweight="bold", pad=12)
        ax.set_xticks(range(len(sel)), tags); ax.set_yticks(range(len(sel)), tags)
        if h["show_values"]:
            for i in range(len(sel)):
                for j in range(len(sel)):
                    rgb = im.cmap(im.norm(m[i, j]))[:3]
                    luminance = .2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
                    ax.text(j, i, f'{m[i,j]:.{h["decimals"]}f}', ha="center", va="center",
                            color="#172c42" if luminance > .52 else "white", fontsize=h["cell_font_size"])
        ax.tick_params(length=0)
    ax = axs.ravel()[5]; ax.axis("off")
    ax.text(.02, .88, h["note_title"], fontsize=14, fontweight="bold", transform=ax.transAxes)
    ax.text(.02, .76, h["note"], transform=ax.transAxes, va="top", linespacing=1.6)
    fig.colorbar(im, ax=axs[:, :], shrink=.73, pad=.02, label=h["colorbar_label"])
    fig.suptitle(h["title"].format(n=len(sel)), fontsize=cfg["title_font_size"], fontweight="bold", color="#193650")
    _save(fig, root, "V9_heatmaps", cfg)


def agreement(results, labels, baseline, root, cfg):
    a = cfg["agreement"]
    fig, ax = plt.subplots(figsize=a["figsize"], layout="constrained")
    y = np.arange(len(GRAPHS))
    values = [100*results[g]["agreement"] if results[g]["agreement"] is not None else 0 for g in GRAPHS]
    ax.barh(y, values, color=[cfg["bar_colors"][g] for g in GRAPHS], height=a["bar_height"])
    for i, (g, v) in enumerate(zip(GRAPHS, values)):
        r = results[g]
        if a["show_values"]:
            text = f'{v:.{a["decimals"]}f}%' if r["agreement"] is not None else "N/A"
            if a["show_coverage"]:
                text += f'   ({r["coverage"]}/{r["total"]})'
            ax.text(v+1, i, text, va="center", fontweight="bold")
    if a["show_random_baseline"]:
        ax.axvline(100*baseline, color=a["random_baseline_color"], ls="--", lw=1.8,
                   label=f'{a["random_baseline_label"]}: {100*baseline:.1f}%')
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.20), frameon=False)
    ax.set_yticks(y, [f"{g} · {cfg['bar_names'][g]}" for g in GRAPHS])
    ax.invert_yaxis(); ax.set_xlim(0, 116)
    ax.set_xticks(np.arange(0, 101, 20), [f"{x}%" for x in range(0,101,20)])
    ax.grid(axis="x", alpha=.2); ax.set_axisbelow(True)
    ax.set_title(a["title"].format(n=len(labels)), loc="left", fontsize=cfg["title_font_size"], fontweight="bold", pad=20)
    ax.set_xlabel(a["xlabel"])
    _save(fig, root, "V9_label_agreement", cfg)


def pca_plots(projections, labels, root, cfg):
    p = cfg["pca"]
    fig, axs = plt.subplots(2,3, figsize=p["figsize"], layout="constrained")
    for ax, g in zip(axs.ravel(), GRAPHS):
        coords, var = projections[g]
        for label in (1, 0):
            mask = labels == label
            ax.scatter(coords[mask,0], coords[mask,1], s=p["point_size"], alpha=p["alpha"],
                       c=cfg["label_colors"][str(label)], edgecolors="none")
        ax.set_title(f"{g} · {cfg['graph_names'][g]}", fontsize=cfg["panel_title_font_size"], fontweight="bold")
        ax.set_xlabel(f"PC1 ({var[0]:.1f}%)" if p["show_variance"] else "PC1", fontsize=9)
        ax.set_ylabel(f"PC2 ({var[1]:.1f}%)" if p["show_variance"] else "PC2", fontsize=9)
        ax.grid(alpha=.18) if p["show_grid"] else ax.grid(False)
        ax.tick_params(labelsize=8)
    ax = axs.ravel()[5]; ax.axis("off")
    if p["show_legend"]:
        ax.legend(handles=[Patch(color=cfg["label_colors"][str(y)],
                                 label=f"{cfg['label_names'][str(y)]} ({np.sum(labels==y)})") for y in (1,0)],
                  loc="upper left", frameon=False)
    ax.text(.03,.65,p["note"],transform=ax.transAxes,va="top",linespacing=1.5)
    fig.suptitle(p["title"].format(n=len(labels)), fontsize=cfg["title_font_size"], fontweight="bold")
    _save(fig, root, "V9_pca", cfg)


def class_agreement(results, labels, root, cfg):
    """Show both classes separately: vital when True dominates Jerusalem-All."""
    s=cfg.get("class_agreement",{})
    fig,ax=plt.subplots(figsize=s.get("figsize",[11,6]),layout="constrained")
    pos=np.arange(len(GRAPHS)); height=.32
    for y,offset in [(1,-height/2),(0,height/2)]:
        cls=str(y); values=[]
        for g in GRAPHS:
            d=results[g]["by_label"][cls]
            values.append(100*d["agreement"] if d["agreement"] is not None else 0)
        bars=ax.barh(pos+offset, values, height=height, color=cfg["label_colors"][cls], label=cfg["label_names"][cls])
        for bar,g,value in zip(bars,GRAPHS,values):
            d=results[g]["by_label"][cls]
            text=(f"{value:.1f}%" if d["agreement"] is not None else "N/A")+f" ({d['coverage']}/{d['total']})"
            ax.text(value+1,bar.get_y()+height/2,text,va="center",fontsize=9)
    ax.set_yticks(pos,[f"{g} · {cfg['bar_names'][g]}" for g in GRAPHS]);ax.invert_yaxis()
    ax.set_xlim(0,126);ax.set_xticks(np.arange(0,101,20),[f"{x}%" for x in range(0,101,20)])
    ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True);ax.legend(frameon=False)
    ax.set_title(s.get("title","{n} bài — Tỷ lệ cùng nhãn theo từng lớp").format(n=len(labels)),
                 loc="left",fontsize=cfg["title_font_size"],fontweight="bold")
    ax.set_xlabel(s.get("xlabel","Điều kiện: bài có ứng viên cosine dương. Không phải recall phân loại GNN."))
    _save(fig,root,"V10_label_agreement_by_class",cfg)
