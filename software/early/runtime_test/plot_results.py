from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
m = json.loads((ROOT / "comparison.json").read_text())
a = next(c for c in m["comparisons"] if c["tag"] == "final")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    }
)
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), layout="constrained")
series = [
    (
        [a["raw_peak_working_set"] / 1e9, a["compressed_peak_working_set"] / 1e9],
        "Peak process RAM (GB)",
        2.6,
    ),
    (
        [a["raw_decode_tokens_per_second"], a["compressed_decode_tokens_per_second"]],
        "Token generation (tokens/s)",
        23,
    ),
]
for ax, (values, label, limit) in zip(axes, series):
    ax.bar([0, 1], values, width=0.55, color=["#757575", "#2b6186"])
    ax.set_xticks([0, 1], ["Raw weights", "Packed weights"])
    ax.set_ylabel(label)
    ax.set_ylim(0, limit)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    for i, v in enumerate(values):
        ax.text(i, v + limit * 0.025, f"{v:.3f}", ha="center", va="bottom")
axes[0].set_title("(a) 28.35 MB less RAM", loc="left", fontsize=11)
axes[1].set_title("(b) Restore cost slows generation", loc="left", fontsize=11)
fig.savefig(ROOT / "live_inference.png", dpi=220)
fig.savefig(ROOT / "live_inference.svg")
