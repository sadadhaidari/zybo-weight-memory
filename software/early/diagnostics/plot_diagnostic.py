"""Make a static diagnostic from saved measurements and marked scenarios."""

from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
v = json.loads((ROOT / "verification.json").read_text())
d = json.loads((ROOT / "diagnostic.json").read_text())
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    }
)
fig, (a, b) = plt.subplots(
    1, 2, figsize=(7.05, 2.8), gridspec_kw={"width_ratios": [1.35, 1]}
)
fig.subplots_adjust(left=0.10, right=0.99, bottom=0.29, top=0.85, wspace=0.40)
others = (v["active_text_weight_bytes"] - v["head_weight_bytes"] + 2176) / 1e9
head = v["head_weight_bytes"] / 1e9
adaptive = head - d["saved_bytes_per_token_mean"] / 1e9
a.barh(
    [1, 0], [others, others], height=0.42, color="#8494A5", label="Other text weights"
)
a.barh(
    [1, 0],
    [head, adaptive],
    left=others,
    height=0.42,
    color="#245A81",
    label="Head weights",
)
a.add_patch(
    Rectangle(
        (others + adaptive, -0.21),
        head - adaptive,
        0.42,
        facecolor="#E7F3EB",
        edgecolor="#23824C",
        hatch="///",
        label="Skipped reads",
    )
)
a.set_yticks([1, 0], ["Full 8-bit", "Controller"])
a.set_xlim(0, 2.12)
a.set_ylim(-0.45, 1.9)
a.set_xticks([0, 0.5, 1, 1.5, 2])
a.set_xlabel("Modeled weight reads per token (GB)")
a.set_title("A. Full-model read cost", loc="left", fontsize=10)
a.text(
    1.0,
    1.5,
    "253.6 MB fewer per token",
    ha="center",
    color="#17663B",
    fontweight="bold",
)
a.text(0.08, 1, "2.001 GB", va="center", color="white", fontweight="bold")
a.text(0.08, 0, "1.747 GB", va="center", color="white", fontweight="bold")
a.legend(
    loc="lower left",
    bbox_to_anchor=(-0.03, -0.48),
    frameon=False,
    ncol=2,
    fontsize=7.7,
    handlelength=1.3,
    columnspacing=0.8,
)
fractions = np.linspace(0, 50, 101)
r = v["head_read_reduction_percent_mean"] / 100
b.plot(fractions, fractions * r, color="#245A81", lw=2)
b.scatter(
    [5, 27.003], [5 * r, 27.003 * r], s=32, color=["#8494A5", "#23824C"], zorder=3
)
b.annotate(
    "5% head: 2.35% cut",
    xy=(5, 5 * r),
    xytext=(8, 8),
    fontsize=8,
    arrowprops={"arrowstyle": "-", "color": "#8494A5"},
)
b.annotate(
    "This model:\n27% head, 12.7% cut",
    xy=(27.003, 27.003 * r),
    xytext=(14, 19),
    fontsize=8,
    color="#17663B",
    arrowprops={"arrowstyle": "-", "color": "#23824C"},
)
b.set_xlim(0, 50)
b.set_ylim(0, 26)
b.set_xticks([0, 10, 20, 30, 40, 50])
b.set_yticks([0, 5, 10, 15, 20, 25])
b.set_xlabel("Head share of active weights (%)")
b.set_ylabel("Full-model read cut (%)")
b.set_title("B. Head share sets the gain", loc="left", fontsize=9.5)
b.grid(alpha=0.18)
b.text(
    0.5,
    -0.38,
    "Same 46.9% head saving assumed;\nother model sizes are not tested.",
    transform=b.transAxes,
    ha="center",
    va="top",
    fontsize=7.5,
)
OUT.mkdir(exist_ok=True)
fig.canvas.draw()
for ax in (a, b):
    for text in [
        ax.title,
        ax._left_title,
        ax._right_title,
        ax.xaxis.label,
        ax.yaxis.label,
        *ax.texts,
    ]:
        if not text.get_text():
            continue
        box = text.get_window_extent(fig.canvas.get_renderer())
        assert (
            box.x0 >= 0
            and box.y0 >= 0
            and box.x1 <= fig.bbox.width
            and box.y1 <= fig.bbox.height
        ), text.get_text()
fig.savefig(OUT / "03_diagnostic.pdf")
fig.savefig(OUT / "03_diagnostic.png", dpi=220)
labels = (
    "\n".join(
        t.get_text()
        for ax in (a, b)
        for t in [ax._left_title, ax.xaxis.label, ax.yaxis.label, *ax.texts]
    )
    + "\nOther text weights\nHead weights\nSkipped reads\nFull 8-bit\nController"
)
(ROOT / "diagnostic_labels.txt").write_text(labels, encoding="utf-8")
assert "y" not in labels
