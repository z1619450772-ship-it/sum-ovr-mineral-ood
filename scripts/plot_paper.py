"""Reproduce quantitative panels 4, 7 and 8 without the private manuscript or photographs."""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import csv
import json

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

RELEASE = Path(__file__).resolve().parents[1]
TABLES = RELEASE / "results/tables"
ART = RELEASE / "outputs/plots"
MAIN = "equal_complete_uni100"
NAMES = {MAIN: "Sum-OvR",
         "strong_bindisc_bce": "BinDisc", "strong_bindisc_mlp36": "MLP-BinDisc",
         "strong_energy_gap2_l010": "Energy-bounded", "strong_imood_logit_adjust_l050": "ImOOD 适配"}
SEEDS = (2027, 3407)
BW = 6.22


def style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    cn = next(n for n in ("Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei") if n in available)
    plt.rcParams.update({"font.family":[cn,"DejaVu Sans"], "font.size":8.6,
        "mathtext.fontset":"dejavusans", "axes.unicode_minus":False,
        "text.color":"black", "axes.labelcolor":"black", "xtick.color":"black", "ytick.color":"black",
        "axes.edgecolor":"black", "figure.facecolor":"white", "axes.facecolor":"white",
        "pdf.fonttype":42, "svg.fonttype":"path", "savefig.facecolor":"white"})


def csvrows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(fig, p):
    for ext in (".pdf", ".svg", ".png"):
        fig.savefig(p.with_suffix(ext), dpi=600)
    plt.close(fig)


def clean(ax, grids="x"):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_linewidth(.65)
    ax.set_axisbelow(True)
    ax.grid(axis=grids, color="#e0e0e0", lw=.55)
    ax.tick_params(length=2.8, width=.65, pad=3)


def result_tables():
    # Figure inputs are the frozen publication tables, not recomputed predictions.
    agg={}; cls=defaultdict(dict)
    for r in csvrows(TABLES/"per_seed_original.csv"):
        if r["scenario"]=="original" and r["method"] in NAMES:
            agg[int(r["teacher_seed"]),r["method"]]=r
    for r in csvrows(TABLES/"per_class.csv"):
        if r["scenario"]=="original" and r["method"] in NAMES:
            cls[int(r["teacher_seed"]),r["method"],r["role"]][r["label"]]=r
    assert set(agg)=={(s,m) for s in SEEDS for m in NAMES}
    return agg,cls


def coverage_points(agg):
    source_rows=[]
    archived={lines.split("  ",1)[1]:lines.split("  ",1)[0] for lines in
              (RELEASE/"release/SHA256SUMS").read_text().splitlines() if lines.strip()}
    alpha=[.80,.85,.90,.93,.95,.97,.99]
    ps={}
    for seed in SEEDS:
        records={}
        for method in NAMES:
            family="original" if method==MAIN else "append"
            if family not in records:
                packs={}
                for role in ("threshold_id","test_id","ood_test"):
                    rel=f"results/scores/{family}/seed{seed}/{role}.npz"
                    p=RELEASE/rel
                    assert sha256(p.read_bytes()).hexdigest()==archived[rel]
                    with np.load(p,allow_pickle=False) as z:
                        packs[role]={k:z[k] for k in z.files if k in NAMES or k in ("paths","names")}
                records[family]=packs
            packs=records[family]
            if family!="original":
                assert all(np.array_equal(packs[r]["paths"],records["original"][r]["paths"]) for r in packs)
            groups=packs["ood_test"]["names"]
            order=[groups==c for c in np.unique(groups)]
            points=[]
            for a in alpha:
                t=np.quantile(packs["threshold_id"][method],1-a,method="linear")
                x=float(np.mean(packs["test_id"][method]>=t))
                y=float(np.mean([np.mean(packs["ood_test"][method][g]>=t) for g in order]))
                if a==.95:
                    row=agg[seed,method]
                    assert np.allclose([t,x,y],[float(row[k]) for k in ("threshold","id_acceptance","macro_far")],atol=1e-9,rtol=0)
                points.append((x*100,y*100))
                source_rows.append((seed,method,a,t,x,y))
            ps[seed,method]=points
    with (ART/"coverage.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.writer(file)
        writer.writerow(["seed","method","target_acceptance","threshold","id_acceptance","macro_far"])
        writer.writerows(source_rows)
    return ps


def coverage(output,agg):
    points=coverage_points(agg)
    cia=json.loads((RELEASE/"results/metrics/append_conditional_far_ci.json").read_text())
    cis={(int(r["teacher_seed"]),r["reference"]):r for r in cia}
    others=list(NAMES)[1:]
    f=plt.figure(figsize=(BW,5.89))
    f.text(.025,.978,"(a)  已知接受率与未知误接受率",weight="bold")
    legend=[Line2D([],[],color="#17619B",marker="o",ms=4,label="Sum-OvR"),
            Line2D([],[],color="#516474",marker="s",ls="--",mfc="white",ms=4,label="对照方法"),
            Line2D([],[],color="black",marker="D",ls="none",mfc="white",ms=5,label="95% 定阈目标")]
    f.legend(handles=legend,loc="upper right",bbox_to_anchor=(.995,.993),ncol=3,
             frameon=False,fontsize=7.4,columnspacing=1.05,handlelength=1.6)
    for i, method in enumerate(others):
        row,col=divmod(i,2)
        ax=f.add_axes([.115+.466*col,.733-.218*row,.397,.19])
        for m,marker,ls,fill in ((MAIN,"o","-","#17619B"),(method,"s","--","#516474")):
            p=np.array([points[s,m] for s in SEEDS])
            x,y=p.mean(0).T
            ext=np.stack((y-p[:,:,1].min(0),p[:,:,1].max(0)-y)).clip(min=0)
            ax.errorbar(x,y,yerr=ext,fmt=marker+ls,color=fill,mfc=fill,
                        markersize=3.5,capsize=1.7,lw=.9,zorder=3)
            ax.plot(x[4],y[4],"D",mfc="white",mec=fill,ms=5.7,zorder=4)
        ax.text(.04,.88,NAMES[method],transform=ax.transAxes,va="top",fontsize=8.0)
        ax.set(xlim=(77.5,100),ylim=(0,52),xticks=(80,85,90,95,100),yticks=(0,10,20,30,40,50))
        ax.tick_params(labelbottom=row==1,labelleft=col==0)
        clean(ax,"y")
    f.text(.56,.456,"Test-ID 实际接受率（%）",ha="center")
    f.text(.031,.715,"Test-OOD 宏误接受率（%）",rotation=90,va="center")
    f.text(.025,.39,"(b)  宏 FAR 配对差值与条件 95% 区间",weight="bold")
    for i,seed in enumerate(SEEDS):
        ax=f.add_axes([.225+.405*i,.135,.34,.20])
        for pos,m in enumerate(others):
            ri=cis[seed,m]
            est=100*float(ri["delta_macro_far_reference_minus_candidate"])
            lo,hi=[100*float(v) for v in ri["ci95"]]
            want=100*(float(agg[seed,m]["macro_far"])-float(agg[seed,MAIN]["macro_far"]))
            assert abs(est-want)<1e-9
            ax.errorbar(est,pos,xerr=[[est-lo],[hi-est]],fmt="o",color="#17619B",ms=3.8,capsize=2,lw=.9)
        ax.set(yticks=range(4),yticklabels=[NAMES[m] for m in others],xlim=(0,10),xticks=range(0,11,2),ylim=(3.55,-.55))
        ax.tick_params(axis="y",labelleft=i==0,length=0)
        ax.set_title(f"种子 {seed}",loc="left",fontsize=8.3)
        clean(ax)
    f.text(.587,.065,"对照宏 FAR − Sum-OvR 宏 FAR（百分点）",ha="center",fontsize=8.7)
    save(f,output)




MINERAL_CN={"Turquoise":"绿松石","Goethite":"针铁矿","Niccolite":"红砷镍矿","Aegirine":"霓石",
 "Celestine":"天青石","Boracite":"方硼石","Gypsum":"石膏","Calcite":"方解石","Scheelite":"白钨矿",
 "Selenium":"自然硒","Zeolite":"沸石","Whewellite":"一水草酸钙石","Adularia":"冰长石",
 "Amber":"琥珀","Biotite":"黑云母"}


def per_label(output,cls):
    baseline=list(NAMES)[-1]
    means={name:np.mean([float(cls[s,MAIN,"ood_test"][name]["far"]) for s in SEEDS]) for name in MINERAL_CN}
    names=sorted(means,key=means.get,reverse=True)
    assert names[:2]==["Turquoise","Goethite"]
    f=plt.figure(figsize=(BW,5.02))
    ax=f.add_axes([.19,.125,.545,.761])
    for i, name in enumerate(names):
        for m, shift, marker,fill in ((MAIN,-.14,"o","black"),(baseline,.14,"s","white")):
            lo,hi=sorted(100*float(cls[s,m,"ood_test"][name]["far"]) for s in SEEDS); avg=(lo+hi)/2
            ax.errorbar(avg,i+shift,xerr=[[avg-lo],[hi-avg]],fmt=marker,mfc=fill,color="black",ms=3.8,lw=.8,capsize=1.7)
    ax.set(
        xlim=(0,60),ylim=(14.55,-.55),yticks=range(15),yticklabels=[MINERAL_CN[n] for n in names],
        xlabel="未知标签误接受率（%）")
    ax.tick_params(axis="y",length=0)
    clean(ax)
    f.legend(handles=[Line2D([],[],color="black",marker="o",ls="none",label="Sum-OvR"),
                      Line2D([],[],color="black",marker="s",ls="none",mfc="white",label="ImOOD 适配")],
             bbox_to_anchor=(.175,.975),loc="upper left",frameon=False,ncol=2,fontsize=8.4)
    tx=f.add_axes([.75,.125,.235,.761],ylim=(14.55,-.55),xlim=(0,1));tx.axis("off")
    routes = csvrows(RELEASE/"results/paper/误收去向_口径核查.csv")
    confusion = {}
    for src, dest in (("Turquoise","孔雀石"),("Goethite","赤铁矿"),("Adularia","钠长石")):
        subset = [r for r in routes if r["true_label"] == src]
        share = sum(int(r["routed"]) for r in subset)/sum(int(r["accepted"]) for r in subset)
        confusion[src] = f"{dest} {100*share:.1f}%"
    tx.text(.255,1.036,"照片数",ha="right",transform=tx.transAxes,fontsize=8.2)
    tx.text(.35,1.036,"代表性误收去向",transform=tx.transAxes,fontsize=8.2)
    for i,name in enumerate(names):
        n=int(cls[SEEDS[0],MAIN,"ood_test"][name]["n"])
        tx.text(.255,i,f"{n:,}",ha="right",va="center",fontsize=8.1)
        if name in confusion:
            tx.text(.35,i,confusion[name],va="center",fontsize=8.1)
    save(f,output)



TEAL, BROWN, INK, GRAY, GRID = "#19675e", "#a0643d", "#161b21", "#40464b", "#dfe5e8"


def layer_cases(out):
    rows = csvrows(RELEASE/"results/scores/development/barite.csv")
    cases=[next(r for r in rows if r["label"]=="Barite" and r["outcome_group"]==g)
           for g in ("OOD_rejected","OOD_accepted")]
    assert [(r['teacher'],r['expert'],r['final_output']) for r in cases]==[('Halite','Elbaite','unknown'), ('Wulfenite','Wulfenite','Wulfenite')]
    fig=plt.figure(figsize=(7.4,3.95))
    for i,r in enumerate(cases):
        left=.025+.49*i
        fig.text(left,.94,f"({chr(97+i)})  {'正确拒识' if i==0 else '误收'} · 重晶石（开发留出）",fontsize=9.1,color=INK)
        txt=fig.add_axes([left+.045,.56,.39,.31]);txt.axis("off")
        names={"Halite":"石盐","Elbaite":"锂电气石","Wulfenite":"钼铅矿"}
        s,t=float(r["score"]),float(r["threshold"])
        for y,st in [(1.,f"候选：{names[r['teacher']]}"),(.76,f"最高支持：{names[r['expert']]}"),
                     (.50,f"{s:.4f} {'<' if i==0 else '≥'} {t:.4f}"),
                     (.24,f"输出：{'未知' if i==0 else names[r['teacher']]}")]:
            txt.text(0,y,st,va="top",fontsize=8.7,color=INK)
        v=np.array([float(r[f"layer{k:02d}_logit_contribution"]) for k in range(1,13)])
        ax=fig.add_axes([left+.045,.255,.395,.235])
        ax.bar(np.arange(1,13),v,color=np.where(v>=0,TEAL,BROWN),width=.68)
        ax.axhline(0,color=GRAY,lw=.8);ax.set(ylim=(-1.2,3.2),xticks=range(1,13),xlabel="Transformer 编码块")
        if i==0:ax.set_ylabel("有符号 logit 贡献")
        ax.grid(axis="y",color=GRID,lw=.6);ax.set_axisbelow(True);ax.tick_params(labelsize=8)
        logit=float(r["max_logit"]);bias=float(r["bias"]);boundary=np.log(t/(1-t))
        assert abs(v.sum()+bias-logit)<1e-5
        fig.text(left+.045,.058,f"总 logit {logit:.3f}；偏置 {bias:+.3f}\nlogit 边界 {boundary:.3f}；判定余量 {logit-boundary:+.3f}",
                 fontsize=8.25,color=GRAY,linespacing=1.35)
    save(fig,out)

if __name__ == "__main__":
    ART.mkdir(parents=True, exist_ok=True)
    style()
    agg, cls = result_tables()
    coverage(ART/"图4_接受与误收",agg)
    per_label(ART/"图7_逐类误收",cls)
    layer_cases(ART/"图8_重晶石逐层贡献")
