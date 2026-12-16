"""Render the four fully crossed backbone x dataset comparisons in the P0 study."""
import csv
from pathlib import Path
from math import isclose
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

OUT = Path(__file__).resolve().parent
ROOT = OUT
def read(name):
    with (ROOT / name).open() as stream:
        return {(r["ds"], r["backbone"], r["metric"]): r
                for r in csv.DictReader(stream) if r["split"] == "test"}

contrast = read("comparisons.csv")
scores = read("metrics.csv")
models = [("qwen","Qwen2.5-7B","#006c71","o"),("llama","Llama-2-7B","#9e431a","D")]
row_labels = [("T-C","Independent text − V3"),("B1-C","Single TAV head − V3"),
              ("A-B","Auxiliary supervision (A − B)"),("B-C","Extra readouts (B − C)"),
              ("A-C","Combined change (A − C)")]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42,
                     "axes.labelcolor":"#26394a","text.color":"#172e41"})
fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.55))
fig.subplots_adjust(left=.276, right=.985, bottom=.195, top=.78, wspace=.12)
for idx, (ax, (ds,title)) in enumerate(zip(axes, [("mosi","MOSI"), ("sims","CH-SIMS")])):
    sample = contrast[ds,"qwen","T-C"]
    ax.set_title(title, loc="left", weight="bold", pad=9, fontsize=12)
    ax.text(1,1.035,f"{sample['clips']} clips · {sample['videos']} videos",
            transform=ax.transAxes,ha="right",va="bottom",fontsize=9,color="#49606d")
    ax.set_xlim(-.017, .086)
    ax.set_ylim(4.54, -.54)
    ax.set_yticks(range(5),[name for _,name in row_labels] if not idx else [""]*5)
    ax.set_xticks([-.01,0,.02,.04,.06,.08])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:"0" if not x else f"{x:.2f}".replace("-","−")))
    ax.tick_params(length=0,pad=6,labelsize=9.7)
    ax.tick_params(axis="x",labelsize=8.7,colors="#405661")
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#e7ecf0",lw=.7)
    ax.axvline(0,color="#465c68",lw=1.1)
    for s in ax.spines.values():
        s.set_visible(False)
    for y in [.5,1.5,2.5,3.5]:
        ax.axhline(y, color="#a4b5c0" if y==1.5 else "#e7ecf0",lw=.8)
    for j,(bb,_,color,marker) in enumerate(models):
        for i,(metric,_) in enumerate(row_labels):
            rec = contrast[ds,bb,metric]
            value, low, high = (float(rec[k]) for k in ("mean","lo","hi"))
            left,right = metric.split("-")
            for col in ("mean","1111","2222","3333"):
                diff=float(scores[ds,bb,left][col])-float(scores[ds,bb,right][col])
                assert isclose(diff,float(rec[col]),abs_tol=1e-10)
            assert -.017 < low <= value <= high < .086
            ax.errorbar(value,i+(-.154 if j==0 else .154),xerr=[[value-low],[high-value]],
                        fmt=marker,ms=5.2 if j==0 else 4.65,markeredgewidth=.9,
                        capsize=2.5,lw=1.45,color=color,zorder=3)
        a,b,c = (float(contrast[ds,bb,k]["mean"]) for k in ("A-B","B-C","A-C"))
        assert isclose(a+b,c,abs_tol=1e-10)
fig.legend([Line2D([0],[0],color=c,marker=m,lw=1.4,ms=5) for _,_,c,m in models],
           [name for _,name,_,_ in models],frameon=False,ncol=2,loc="upper center",
           bbox_to_anchor=(.628,1.0),columnspacing=2.3,fontsize=10.4)
fig.text(.63,.083,"Test MAE difference  (positive values favor the second condition)",
         fontsize=9.75,ha="center")
fig.text(.63,.028,"Mean across three seeds · 95% paired video bootstrap intervals · 5,000 draws",
         fontsize=8.6,ha="center",color="#435767")
for ext in ("png","pdf"):
    fig.savefig(OUT/f"p0_effects.{ext}",dpi=170,bbox_inches="tight",pad_inches=.11)
