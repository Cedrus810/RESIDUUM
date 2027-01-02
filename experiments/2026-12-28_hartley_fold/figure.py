"""Performance figure of the FP32 tail kernels from raw_fold3 (96, 128, 192) and raw_256 (256): python3 figure.py [OUTDIR]"""
import csv
from collections import defaultdict
from pathlib import Path
import statistics as st
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
ink, blue, green, red, gray, light_blue = "#192D42", "#0F4D92", "#007968", "#B64342", "#737D89", "#7BA7D7"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#9CAAB5", "text.color": ink,
    "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
    "axes.axisbelow": True, "svg.fonttype": "none", "pdf.fonttype": 42,
    "svg.hashsalt": "residuum", "legend.frameon": False,
})

WAYS = {
    "cublas": ("Dense cuBLAS (baseline)", gray),
    "cufft": ("cuFFT", red),
    "folded": ("Folded 2-stage (old non-FFT)", light_blue),
    "fold3": ("Fold3 (new non-FFT)", blue),
    "lines": ("Two-stage lines (FFT)", green),
}
MESHES = ((96, "raw_fold3"), (128, "raw_fold3"), (192, "raw_fold3"), (256, "raw_256"))

time, error = defaultdict(list), {}
for n, raw in MESHES:
    for r in csv.DictReader((HERE / raw / f"{n}.csv").open()):
        if r["way"] in WAYS:
            time[n, r["way"]].append(float(r["us"]))
    for line in (HERE / raw / "run.log").read_text().splitlines():
        w = line.split()
        if line.startswith(f"{n}^3 modes") and w[3] in WAYS:
            error[n, w[3]] = float(w[6].rstrip(","))
assert len(time) == len(error) == len(MESHES) * len(WAYS)
assert all(len(v) == 20 for v in time.values())

fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.3), gridspec_kw=dict(width_ratios=[1.9, 1]))
fig.subplots_adjust(left=.058, right=.985, top=.73, bottom=.17, wspace=.18)
fig.text(.02, .93, "Long-range tail of STRATA in FP32 on the RTX 5090", weight="bold", size=17)

width = 0.165
markers = ["o", "s", "^", "P", "D"]
for i, (way, (name, color)) in enumerate(WAYS.items()):
    for k, (n, _) in enumerate(MESHES):
        v = time[n, way]
        mid, base = st.median(v), st.median(time[n, "cublas"])
        q = st.quantiles(v, n=10, method="inclusive")
        x = k + (i - 2.0) * width
        axes[0].bar(x, base / mid, width * 0.9, color=color, label=name if not k else None)
        axes[0].vlines(x, base / q[8], base / q[0], color=ink, lw=1.0)
        lbl = f"{mid:.0f}" if mid >= 100 else f"{mid:.1f}"
        axes[0].text(
            x, max(base / mid, base / q[0]) + 0.06, lbl,
            ha="center", size=8.5, color=ink,
            weight="bold" if way == "fold3" else "normal",
            bbox=dict(fc="white", ec="none", pad=0.4),
        )
        axes[1].plot(
            k + (i - 2.0) * 0.12, 1e7 * error[n, way],
            markers[i], ms=8.5 if way == "fold3" else 7.2, color=color,
        )

axes[0].axhline(1, color=ink, lw=0.8, ls=":")
axes[0].set(ylabel="Speedup over dense cuBLAS", ylim=(0, 5.0))
axes[0].set_title("Speed (labels: µs per tail)", weight="bold", pad=8, loc="left", size=11.5)
axes[1].set(ylabel="Relative RMS error (10⁻⁷)", ylim=(0, 4.6), xlim=(-0.5, len(MESHES) - 0.5))
axes[1].set_title("Error against FP64", weight="bold", pad=8, loc="left", size=11.5)

for ax in axes:
    ax.set_xticks(range(len(MESHES)), [f"{n}³" for n, _ in MESHES])
    ax.set_xlabel("Tail mesh")
    ax.grid(axis="y", color="#E0E6EC")
    ax.tick_params(length=3)

fig.legend(*axes[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(0.5, 0.845), ncol=5, fontsize=9.8)
fig.text(
    .02, .025,
    "Median of 20 samples, bars p10–p90. Fold3 is pure non-FFT (3-stage fold + frequency pairing, 6 warps, 0 spill).",
    size=9.5,
)
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"tail_kernels.{ext}", dpi=300 if ext == "png" else None, facecolor="white")
