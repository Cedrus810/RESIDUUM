"""Regenerate figures from the checked-in benchmark tables with Matplotlib."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import csv
import re
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
EXP = OUT.parents[1] / "experiments"
RAW = EXP / "2026-12-23_opt_protocol/raw"
TWO = EXP / "2027-01-01_dgemm_p2/raw/final_all4.csv"
FP32_D3 = EXP / "2026-12-29_fp32_d3/raw_tf32"
DISTS, SIZES = ["uniform","normal","phi=2","phi=4"], [2048,4096,8192]
ink, blue, green, red, gray, amber = "#192D42", "#0F4D92", "#007968", "#B64342", "#737D89", "#C47A1D"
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
    """DGEMM at the accuracy of native FP64, and at 15 moduli against GEMMul8."""
    groups = defaultdict(list)
    for r in csv.DictReader(TWO.open(newline="")):
        assert r["status"] == "ok"
        if r["method"] == "gemmul8_int8" and not (r["moduli"] == "15" and r["fast"] == "1"):
            continue
        groups[r["dist"],int(r["n"]),r["method"]].append(r)
    def point(dist, n, method):
        rs = groups[dist,n,method]
        assert len(rs) == 3
        ms = sorted(float(t) for r in rs for t in r["ms"].split())
        lo,hi = (ms[int(p*(len(ms)-1)+.5)] for p in (.1,.9))
        work = 2*n**3/1e9
        return work/median(ms), work/hi, work/lo, max(float(r["wide_e_elem"]) for r in rs)
    panels = [[("residuum","RESIDUUM",blue,"o","-"),("cublas_emulated","cuBLAS emulation",red,"s","--"),
               ("cublas_native","cuBLAS native",gray,"^",":")],
              [("residuum_fixed","RESIDUUM, 15 moduli",blue,"o","-"),("gemmul8_int8","GEMMul8, 15 moduli",green,"D","-.")]]
    heads = ["Error no larger than native FP64","Both with 15 moduli, no accuracy target"]
    fig, axes = plt.subplots(2,4,figsize=(12,7.7))
    fig.subplots_adjust(left=.083,right=.982,top=.79,bottom=.135,wspace=.18,hspace=.62)
    fig.text(.027,.945,"DGEMM on the RTX 5090",weight="bold",size=19)
    for i,methods in enumerate(panels):
        y = (.888,.462)[i]
        fig.text(.027,y,heads[i],weight="bold",size=13,va="center")
        fig.legend([Line2D([],[],color=c,marker=m,ls=l,lw=2) for _,_,c,m,l in methods],
                   [name for _,name,*_ in methods],loc="center right",bbox_to_anchor=(.99,y),ncol=3)
        for j,dist in enumerate(DISTS):
            ax = axes[i,j]
            ax.set_title(["Uniform","Normal","φ = 2","φ = 4"][j],pad=9,weight="bold",size=11)
            ax.set(xlim=(-.21,2.21),ylim=(0,50))
            ax.set_xticks(range(3),SIZES)
            ax.set_yticks(range(0,46,10))
            ax.tick_params(length=3,labelsize=10,labelleft=not j)
            ax.grid(axis="y",color="#E0E6EC")
            if not j:
                ax.set_ylabel("Effective TFLOP/s")
            for k,(method,_,color,marker,ls) in enumerate(methods):
                points = []
                for x,n in enumerate(SIZES):
                    rate,lo,hi,error = point(dist,n,method)
                    native = point(dist,n,"cublas_native")
                    points.append((x,rate))
                    ax.vlines(x,lo,hi,color=color,lw=1.5)
                    ax.plot(x,rate,marker=marker,ms=6.8 if k==0 else 6,mec=color,mew=1.4,
                            mfc="white" if error > native[3] else color,zorder=7-k)
                    if method == "residuum":
                        assert error <= native[3]
                        ax.annotate(f"{rate/native[0]:.0f}×",(x,hi),xytext=(0,7),textcoords="offset points",
                                    ha="center",color=color,weight="bold",size=10)
                ax.plot(*zip(*points),color=color,ls=ls,lw=2.2 if k==0 else 1.6,zorder=3-k)
    fig.text(.53,.068,"Matrix order N",ha="center",weight="bold")
    fig.text(.027,.021,"Labels: speedup over native FP64. Hollow markers: largest error of 16384 sampled elements exceeds that of native FP64.",size=10)
    save(fig,"gemm")


def gemm_proved():
    """The stricter NATIVE_COMPAT contract, DGEMM and ZGEMM."""
    methods = ["RESIDUUM", "cuBLAS 模拟", "cuBLAS 原生", "GEMMul8 事后最优，满足契约界"]
    styles = [(blue, "o", "-"), (red, "s", "--"), (gray, "^", ":"), (green, "D", "-.")]
    names = ["RESIDUUM", "cuBLAS emulation", "cuBLAS native", "GEMMul8 (post hoc)"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.85))
    fig.subplots_adjust(left=.083, right=.982, top=.775, bottom=.16, wspace=.18, hspace=.3)
    fig.text(.027,.937,"Matrix multiplication on the RTX 5090, NATIVE_COMPAT contract", weight="bold", size=19)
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
    save(fig,"gemm_proved")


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


def fp32_gemm():
    """FP32 SGEMM via fused 6xINT8 (D3) vs native FP32 and single-pass TF32 on RTX 5090."""
    shapes = [
        ("sq2048_nt", "2048³"),
        ("sq4096_nt", "4096³"),
        ("sq8192_nt", "8192³"),
        ("m4096_n1024_k1024_nt", "4096×1024²"),
        ("m16384_n1024_k1024_nt", "16k×1024²"),
        ("m32768_n1024_k512_nt", "32k×1024×512"),
    ]
    times = defaultdict(list)
    for p in range(3):
        with (FP32_D3 / f"p{p}.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                times[r["name"], r["method"]].append(float(r["ms"]))
    errs = {}
    for line in (FP32_D3 / "run.log").read_text().splitlines():
        m = re.match(r"^(\S+):.*relative RMS error ([0-9.eE+-]+), native ([0-9.eE+-]+), TF32 ([0-9.eE+-]+)", line)
        if m:
            errs[m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw=dict(width_ratios=[2.05, 1]))
    fig.subplots_adjust(left=.058, right=.985, top=.73, bottom=.19, wspace=.20)
    fig.text(.022, .93, "FP32 SGEMM on the RTX 5090 (6×INT8 fused vs native FP32 & TF32)", weight="bold", size=17)

    methods = [
        ("interface_prepared", "RESIDUUM (prepared)", blue),
        ("interface", "RESIDUUM (pack both)", "#4B86C4"),
        ("tf32", "cuBLAS TF32 (1×)", red),
    ]
    w = 0.265
    for i, (meth, label, color) in enumerate(methods):
        for k, (key, _) in enumerate(shapes):
            base = median(times[key, "native"])
            v = sorted(times[key, meth])
            mid = median(v)
            lo = v[int(0.1 * (len(v) - 1) + 0.5)]
            hi = v[int(0.9 * (len(v) - 1) + 0.5)]
            sp = base / mid
            x = k + (i - 1) * w
            axes[0].bar(x, sp, w * 0.88, color=color, label=label if not k else None)
            axes[0].vlines(x, base / hi, base / lo, color=ink, lw=1.1)
            axes[0].text(x, max(sp, base / lo) + 0.06, f"{sp:.2f}×", ha="center", size=7.8,
                         color=ink, weight="bold" if i == 0 else "normal")
    axes[0].axhline(1.0, color=gray, lw=1.0, ls=":")
    axes[0].set(ylabel="Speedup over native FP32", ylim=(0, 3.55))
    axes[0].set_title("Speed (NT forward, median of 3 processes)", weight="bold", pad=8, loc="left", size=11.5)
    axes[0].set_xticks(range(len(shapes)), [lbl for _, lbl in shapes], fontsize=9.5)
    axes[0].set_xlabel("Matrix shape (M×N×K)")
    axes[0].grid(axis="y", color="#E0E6EC")
    axes[0].tick_params(length=3)

    # Right panel: log-scale RMS error vs FP64
    err_styles = [
        (1, "Native FP32", gray, "^"),
        (0, "RESIDUUM (6×INT8)", blue, "o"),
        (2, "cuBLAS TF32 (1×)", red, "s"),
    ]
    for idx, label, color, mk in err_styles:
        xs = [k + (idx - 1) * 0.14 for k in range(len(shapes))]
        ys = [errs[key][idx] for key, _ in shapes]
        axes[1].plot(xs, ys, mk, ms=7, color=color, label=label)
    axes[1].set_yscale("log")
    axes[1].set(ylabel="Relative RMS error vs FP64", ylim=(1e-7, 1e-3), xlim=(-0.5, len(shapes) - 0.5))
    axes[1].set_title("Accuracy (280–550× better than TF32)", weight="bold", pad=8, loc="left", size=11.5)
    axes[1].set_xticks(range(len(shapes)), ["2k³", "4k³", "8k³", "4k", "16k", "32k"], fontsize=9.5)
    axes[1].set_xlabel("Matrix shape")
    axes[1].grid(axis="y", which="both", color="#E0E6EC")
    axes[1].tick_params(length=3)

    h0, l0 = axes[0].get_legend_handles_labels()
    h0.append(Line2D([], [], color=gray, marker="^", ls="None", ms=7))
    l0.append("Native FP32 (1.0×)")
    fig.legend(h0, l0, loc="center", bbox_to_anchor=(0.5, 0.84), ncol=4)
    fig.text(.022, .025, "Normal distribution, cuBLAS 13.8.0 (TF32 disabled for native). Error bars: p10–p90 across 3 processes.", size=9.5)
    save(fig, "fp32_gemm")


if __name__ == "__main__":
    gemm()
    gemm_proved()
    df64()
    fp32_gemm()
