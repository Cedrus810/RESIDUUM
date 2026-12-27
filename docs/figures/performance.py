"""Regenerate figures from the checked-in benchmark tables with Matplotlib."""
from pathlib import Path
import re
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
EXP = OUT.parents[1] / "experiments"
RAW = EXP / "2026-12-23_opt_protocol/raw"
ink, blue, green, red, gray = "#192D42", "#0F4D92", "#007968", "#B64342", "#737D89"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9CAAB5",
    "text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
    "axes.axisbelow": True, "svg.fonttype": "none", "pdf.fonttype": 42,
    "svg.hashsalt": "residuum", "legend.frameon": False})


def rows(path):
    for line in path.read_text().splitlines():
        if line.startswith("| "):
            yield [v.strip() for v in line.strip("|").split("|")]


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def gemm():
    methods = ["RESIDUUM", "cuBLAS 模拟", "cuBLAS 原生", "GEMMul8 事后最优，满足契约界"]
    styles = [(blue, "o", "-"), (red, "s", "--"), (gray, "^", ":"), (green, "D", "-.")]
    names = ["RESIDUUM", "cuBLAS emulation", "cuBLAS native", "GEMMul8 (post hoc)"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.85))
    fig.subplots_adjust(left=.083, right=.982, top=.775, bottom=.16, wspace=.18, hspace=.3)
    fig.text(.027,.937,"Matrix multiplication on the RTX 5090", weight="bold", size=19)
    fig.legend([Line2D([], [], color=c, marker=m, ls=l, lw=2) for c,m,l in styles],
               names, loc="center", bbox_to_anchor=(.5,.885), ncol=4)
    for i, path in enumerate(["dgemm/table.md","zgemm/table_z.md"]):
        data = {(r[0],int(r[1]),r[2]): r for r in rows(RAW/path) if r[2] in methods}
        assert len(data) == 48
        for j, dist in enumerate(["uniform","normal","phi=2","phi=4"]):
            ax = axes[i,j]
            if not i:
                ax.set_title(["Uniform","Normal","φ = 2","φ = 4"][j], pad=9, weight="bold")
            ax.set(xlim=(-.21,2.21), ylim=(0, 40 if not i else 72))
            ax.set_xticks(range(3), ["2048","4096","8192"])
            ax.set_yticks(range(0,41,10) if not i else range(0,71,20))
            ax.tick_params(length=3, labelsize=10, labelleft=not j)
            ax.grid(axis="y",color="#E0E6EC")
            if not j:
                ax.set_ylabel(("DGEMM" if not i else "ZGEMM")+"\nEffective TFLOP/s")
            for k in reversed(range(4)):
                color, marker, ls = styles[k]
                points = []
                for x,n in enumerate([2048,4096,8192]):
                    r = data[dist,n,methods[k]]
                    if r[6] == "—":
                        assert i == 1 and j == 3 and k == 3 and x < 2
                        continue
                    rate = float(r[6])
                    med,lo,hi = map(float,re.findall(r"[0-9.]+",r[4]))
                    work = (8 if i else 2)*n**3 / 1e9
                    assert abs(rate*med/work - 1) < .005
                    x += (0, -.065, 0, .065)[k]  # Separate near ties at each N.
                    points.append((x,rate))
                    ax.vlines(x,work/hi,work/lo,color=color,lw=1.5)
                    ax.plot(x,rate,marker=marker,ms=6.8 if k==0 else 6,
                            mec=color,mew=1.4,mfc="white" if "不满足" in r[7] else color,
                            zorder=7-k)
                ax.plot(*zip(*points), color=color,ls=ls,lw=2.2 if k==0 else 1.6)
    fig.text(.53,.075,"Matrix order N",ha="center",weight="bold")
    fig.text(.027,.021,"Hollow markers exceed the sampled error threshold. Missing GEMMul8 points have no qualifying configuration.",size=10)
    save(fig,"gemm")


def df64():
    data = [r for r in rows(EXP/"2026-12-25_balance/summary.md")
            if len(r)==7 and "×" in r[4] and "×" in r[5]]
    assert len(data)==5 and [float(r[1]) for r in data]==[58.4,37.3,155,416.8,60.6]
    labels = ["16 H₂O · def2-TZVPP","4 H₂O · cc-pVQZ","Mixed cluster · def2-TZVPP",
              "Ferrocene · def2-TZVPP","8 H₂O · aug-cc-pVTZ"]
    fig, axes = plt.subplots(1,2,figsize=(12,4.65),sharey=True)
    fig.subplots_adjust(left=.245,right=.975,bottom=.19,top=.73,wspace=.16)
    fig.text(.027,.89,"B3LYP energy and gradient on the RTX 5090",weight="bold",size=19)
    for idx,(ax,title,col,color) in enumerate(zip(axes,["Task splitting with FP64","df64 with identical splitting"],[4,5],[green,blue])):
        ax.set_title(title,weight="bold",pad=10)
        ax.set(xlim=(.75,7.25),ylim=(-.6,4.6))
        ax.set_xticks(range(1,8), [f"{x}×" for x in range(1,8)])
        ax.set_yticks(range(5),labels[::-1])
        ax.tick_params(axis="y",length=0,pad=12)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x",color="#E0E6EC")
        ax.axvline(1,color=gray,lw=1.2)
        for y,r in enumerate(data[::-1]):
            label = r[col].strip("*")
            v = float(label.rstrip("×"))
            assert abs(float(r[1+idx])/float(r[2+idx])/v-1)<.02
            ax.hlines(y,1,v,color=color,lw=3)
            ax.plot(v,y,"o",ms=9,color=color)
            ax.text(v+.19,y,label,va="center",color=color,weight="bold")
    fig.text(.027,.038,"Speedup in SCF plus gradient time. The two panels use different baselines. 16 H₂O was timed twice, other systems once.",size=10)
    save(fig,"df64")


if __name__ == "__main__":
    gemm()
    df64()
