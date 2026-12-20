"""Compare profile-specific label agreement; no fitted model involved."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def draw(csv_path,output,config):
    with open(csv_path,encoding="utf-8-sig") as f:
        rows={(r["profile"],r["graph"]):r for r in csv.DictReader(f)}
    plt.rcParams.update({"font.family":config["font_family"],"svg.fonttype":"none"})
    fig,axs=plt.subplots(1,2,figsize=config["figsize"],layout="constrained",sharey=True)
    gs=["G01","G02","G03","G04","G05"]; y=np.arange(5)
    profiles=config["profiles"]; h=.75/len(profiles)
    for ax,key,title in zip(axs,["agreement_fraction","macro_agreement"],config["panel_titles"]):
        for i,p in enumerate(profiles):
            val=[float(rows[p["id"],g][key])*100 for g in gs]
            bars=ax.barh(y+(i-(len(profiles)-1)/2)*h,val,height=h*.90,color=p["color"],label=p["label"])
            ax.bar_label(bars,labels=[f"{v:.1f}" for v in val],padding=2,fontsize=9)
        ax.set_yticks(y,gs);ax.set_xlim(0,110);ax.set_xlabel(config["xlabel"]);ax.set_title(title,fontweight="bold")
        ax.spines[["top","right"]].set_visible(False);ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
    axs[0].invert_yaxis()
    axs[1].legend(loc="lower center",bbox_to_anchor=(.5,-.28),ncol=1,frameon=False)
    fig.suptitle(config["title"],fontweight="bold")
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    for fmt in config["formats"]:
        fig.savefig(output/f"profile_comparison.{fmt}",dpi=config["dpi"],bbox_inches="tight")
    plt.close(fig)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",required=True);ap.add_argument("--output",required=True);ap.add_argument("--config",default="configs/profile_plot.vi.json")
    a=ap.parse_args();draw(a.input,a.output,json.loads(Path(a.config).read_text()))
if __name__=="__main__":main()
