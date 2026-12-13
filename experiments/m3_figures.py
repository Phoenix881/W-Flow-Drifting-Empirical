"""Create the report figures from archived M3 data tables. No training imports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

METHODS = {"wflow":("W-Flow","#116b78","o"),"drifting":("Drifting","#ae502a","s")}
REAL = "#414754"
PRIORS = [.25,.05,.01,.001]
PRIOR_LABELS = ["25", "5", "1", "0.1"]


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def subset(rows, **conditions):
    return [r for r in rows if all((float(r[k])==v if isinstance(v,(int,float)) else r[k]==v)
                                   for k,v in conditions.items())]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def methods_legend(fig, extra=()):
    lines = [Line2D([],[],color=c,marker=m,label=n) for n,c,m in METHODS.values()]
    fig.legend(handles=lines+list(extra),loc="outside lower center",ncol=4,frameon=False)


def seed_lines(ax, rows, key, levels, metric, scale=1):
    for i,(method,(name,color,marker)) in enumerate(METHODS.items()):
        xs,means,errors = [],[],[]
        for j,level in enumerate(levels):
            sel = subset(rows,method=method,**{key:level})
            vals = [float(r[metric])*scale for r in sorted(sel,key=lambda r:int(r["seed"])) if r[metric]]
            if not vals:
                continue
            x = j+(i-.5)*.13
            xs.append(x)
            means.append(np.mean(vals))
            errors.append(np.std(vals,ddof=1) if len(vals)>1 else 0.)
            ax.scatter(x+np.linspace(-.029,.029,len(vals)),vals,facecolors="none",edgecolors=color,
                       marker=marker,s=17,linewidths=.65,alpha=.7,zorder=3)
        ax.errorbar(xs,means,yerr=errors,fmt=marker+"-",capsize=3,lw=1.5,ms=4.5,
                    color=color,label=name,zorder=4)
    ax.set_xticks(range(len(levels)))


def panels(nrows=2,ncols=2,width=7.1,height=5.4):
    return plt.subplots(nrows,ncols,figsize=(width,height),layout="constrained",squeeze=False)


def scatter_gallery(rows,modes):
    fig,axes=panels(2,4,9.8,5.0)
    extent=max(5.4,max(max(abs(float(r["x"])),abs(float(r["y"]))) for r in rows)+.15)
    radius=.35*np.sqrt(-2*np.log(.01))
    for i,mass in enumerate((.25,.01)):
        for j,(method,source,color,title) in enumerate((
                ("wflow","reference",REAL,"Target"),("wflow","generated",METHODS["wflow"][1],"W-Flow"),
                ("drifting","generated",METHODS["drifting"][1],"Drifting"))):
            ax=axes[i,j]
            pts=subset(rows,target=mass,method=method,source=source)
            ax.scatter([float(p["x"]) for p in pts],[float(p["y"]) for p in pts],s=3.2,
                       alpha=.32,color=color,linewidths=0,rasterized=True)
            for k,angle in enumerate(np.arange(8)*np.pi/4):
                ax.add_patch(Circle((4*np.cos(angle),4*np.sin(angle)),radius,fill=False,
                             edgecolor="#7e8189",linewidth=.65,linestyle="--" if k>=6 else ":"))
            ax.set(xlim=(-extent,extent),ylim=(-extent,extent),aspect="equal",xticks=[-4,0,4],yticks=[-4,0,4])
            if i==0: ax.set_title(title)
            if j==0: ax.set_ylabel(f"{mass:.0%} minority mass\nSecond coordinate")
            if i==1: ax.set_xlabel("First coordinate")
            ax.grid(False)
        ax=axes[i,3]
        for method,(name,color,marker) in METHODS.items():
            selected=subset(modes,dimension=2,batch=64,target=mass,method=method,seed=11)
            selected=sorted((r for r in selected if r["mode"]!="6+7"),key=lambda r:int(r["mode"]))
            ax.plot(range(8),[100*float(r["mass"]) for r in selected],marker+"-",ms=3,lw=1,color=color)
        ax.plot(range(8),[100*float(r["target_probability"]) for r in selected],":",color=REAL)
        ax.set(xticks=range(8),ylabel="Assigned mass (%)",ylim=(0,None))
        if i==0: ax.set_title("Mode mass · 200,000 draws")
        if i==1: ax.set_xlabel("Mode index")
    return fig


def imbalance(rows):
    data=subset(rows,dimension=2,batch=64)
    fig,axes=panels()
    for ax,(label,metric,scale) in zip(axes.flat,(
        ("Assigned minority recovery","recovery",1),("Gate-accepted minority recovery","gate_recovery",1),
        ("Rejected draws (%)","rejection",100),("Absolute minority error (pp)","absolute_error",100))):
        seed_lines(ax,data,"target",PRIORS,metric,scale)
        if metric in ("recovery","gate_recovery"):
            ax.axhline(1,ls=":",lw=1,color=REAL)
        if metric=="rejection":
            ax.plot(range(4),[np.mean([float(r["reference_rejection"])*100 for r in subset(data,target=m)])
                              for m in PRIORS],":",color=REAL)
        ax.set_xticks(range(4),PRIOR_LABELS)
        ax.set_xlabel("Target minority mass (%)")
        ax.set_ylabel(label)
    methods_legend(fig)
    return fig


def dimensionality(rows):
    data=subset(rows,batch=64,target=.01)
    dims=[2,8,32,128]
    fig,axes=panels()
    for ax,metric,label in ((axes[0,0],"sw1","Full-space sliced W1"),(axes[0,1],"tv","Informative-plane TV"),
                            (axes[1,0],"gate_recovery","Gate-accepted minority recovery"),
                            (axes[1,1],"nuisance_sd","Nuisance coordinate SD")):
        seed_lines(ax,data,"dimension",dims,metric)
        if metric in ("tv","sw1"):
            key="control_"+metric
            ax.plot(range(4),[np.mean([float(r[key]) for r in subset(data,dimension=d)]) for d in dims],
                    ls=":",lw=1.25,color=REAL)
        elif metric=="gate_recovery":
            ax.axhline(1,ls=":",color=REAL,lw=1)
        else:
            ax.plot([1,2,3],[.35]*3,":",color=REAL,lw=1.25)
            ax.text(.03,.91,"2D has no nuisance axes",fontsize=7,transform=ax.transAxes)
        ax.set_xticks(range(4),[str(d) for d in dims])
        ax.set(xlabel="Ambient dimension",ylabel=label)
    methods_legend(fig)
    return fig


def learning(rows):
    data=subset(rows,target=.01,batch=64,dimension=2,n=4096)
    fig,axes=panels()
    for i,(metric,label,scale) in enumerate((("sw1","Sliced W1",1),("rejection","Rejected draws (%)",100))):
        for j,(key,xlabel) in enumerate((("step","Training updates"),("training_seconds","Cumulative training time (s)"))):
            ax=axes[i,j]
            for method,(name,color,marker) in METHODS.items():
                group=subset(data,method=method)
                for seed in (11,22,33):
                    curve=sorted(subset(group,seed=seed),key=lambda r:float(r[key]))
                    ax.plot([float(r[key]) for r in curve],[scale*float(r[metric]) for r in curve],
                            color=color,alpha=.45,lw=.8,marker=".",ms=2)
                if key=="step":
                    steps=sorted({int(r[key]) for r in group})
                    ax.plot(steps,[scale*np.mean([float(r[metric]) for r in subset(group,step=s)]) for s in steps],
                            color=color,lw=1.7)
            ax.set(xlabel=xlabel,ylabel=label,xscale="log")
    methods_legend(fig)
    return fig


def restriction(rows):
    data=subset(rows,dimension=2)
    fig,axes=panels(2,2,7.1,5.3)
    for i,mass in enumerate((.25,.01)):
        group=subset(data,target=mass)
        ax=axes[0,i]
        seed_lines(ax,group,"batch",[32,64],"gate_recovery")
        ax.axhline(1,ls=":",color=REAL,lw=1)
        ax.set_title(f"Target minority mass {mass:.0%}")
        ax.set(xlabel="Real examples per update",ylabel="Gate-accepted minority recovery")
        ax.set_xticks([0,1],["32","64"])
        ax=axes[1,i]
        for ix,(observed,theory,label,color) in enumerate((
                ("missing_6","expected_missing_one","Mode 6 absent","#4b5c92"),
                ("missing_both","expected_missing_both","Both absent","#73622d"))):
            for k,b in enumerate((32,64)):
                grp=subset(group,method="wflow",batch=b)
                x=k+(ix-.5)*.15
                y=[100*float(r[observed]) for r in grp]
                ax.scatter(x+np.linspace(-.025,.025,len(y)),y,s=17,color=color,alpha=.7)
                ax.hlines(100*float(grp[0][theory]),x-.065,x+.065,color=color,lw=2.3)
            ax.plot([],[],"o",color=color,ms=4,label=label)
        ax.set_xticks([0,1],["32","64"])
        ax.set(xlabel="Real examples per update",ylabel="Batches missing mode(s) (%)")
        ax.legend(frameon=False,fontsize=7)
    methods_legend(fig)
    return fig


def rare_modes(rows):
    fig,axes=panels(1,2,7.1,3.5)
    for ax,(method,(title,color,_)) in zip(axes.flat,METHODS.items()):
        rare=subset(rows,method=method,target=.001,batch=64,dimension=2)
        labels=[]
        for i,(seed,mode) in enumerate((s,k) for s in (11,22,33) for k in (6,7)):
            r=next(r for r in rare if int(r["seed"])==seed and r["mode"]==str(mode))
            labels.append(f"{seed}  /  {mode}")
            for offset,metric,lo,hi,marker,ink in (
                    (-.12,"mass","wilson_lo","wilson_hi","o",color),
                    (.12,"accepted_per_all","accepted_wilson_lo","accepted_wilson_hi","s",REAL)):
                point=100*float(r[metric])
                left=max(0,point-100*float(r[lo]))
                right=max(0,100*float(r[hi])-point)
                ax.errorbar(point,i+offset,xerr=[[left],[right]],fmt=marker,ms=4,
                            lw=1.2,capsize=2,color=ink)
        ax.axvline(.05,ls=":",lw=1.2,color=REAL)
        ax.set_yticks(range(6),labels)
        ax.invert_yaxis()
        ax.set(xlabel="Individual mode mass (% of all draws)",title=title)
    axes[0,0].set_ylabel("Training seed  /  minority mode")
    fig.legend(handles=[Line2D([],[],marker="o",ls="none",color=REAL,label="Assigned"),
                        Line2D([],[],marker="s",ls="none",color=REAL,label="Gate-accepted"),
                        Line2D([],[],ls=":",color=REAL,label="Target per mode (0.05%)")],
               loc="outside lower center",ncol=3,frameon=False)
    bounds=[ax.get_xlim() for ax in axes.flat]
    for ax in axes.flat:
        ax.set_xlim(min(b[0] for b in bounds),max(b[1] for b in bounds))
    return fig


def make(data,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":9,
                         "axes.titlesize":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.color":"#dfe2e5","grid.linewidth":.5,
                         "axes.axisbelow":True,"pdf.fonttype":42})
    names=("runs","modes","learning","gallery")
    inputs={k:subset(load(data/(k+".csv")),phase="production") for k in names}
    figs={"01-distributions":scatter_gallery(inputs["gallery"],inputs["modes"]),"02-imbalance":imbalance(inputs["runs"]),
          "03-dimensions":dimensionality(inputs["runs"]),
          "04-learning":learning(inputs["learning"]),"05-restricted-batches":restriction(inputs["runs"]),
          "06-individual-rare-modes":rare_modes(inputs["modes"])}
    for name,fig in figs.items():
        fig.savefig(out/(name+".pdf"),bbox_inches="tight",dpi=240)
        fig.savefig(out/(name+".png"),bbox_inches="tight",dpi=180)
        plt.close(fig)
    meta=dict(plot_source_sha256=file_hash(Path(__file__)),
              inputs={k:file_hash(data/(k+".csv")) for k in names},figures=list(figs))
    (out/"provenance.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    make(a.data,a.out)
