import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

channels = [32, 16, 8, 4]
x = np.arange(len(channels))

data = {
    "TDS Convolution": {
        "train": [10.70, 12.30, 20.68, 45.53],
        "val":   [19.63, 20.05, 25.10, 48.80],
        "color": "#0072B2",
        "marker": "o",
    },
    "Modified MyoText": {
        "train": [13.60, 16.94, 22.81, 40.07],
        "val":   [15.53, 17.15, 21.25, 40.39],
        "color": "#D55E00",
        "marker": "s",
    },
    "Conformer": {
        "train": [12.03, 14.26, 19.06, 30.15],
        "val":   [14.71, 15.75, 19.69, 33.01],
        "color": "#009E73",
        "marker": "^",
    },
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig1, ax1 = plt.subplots(figsize=(5.6, 3.8))

for model, vals in data.items():
    ax1.plot(
        x, vals["train"],
        linestyle="--", marker=vals["marker"], color=vals["color"],
        markerfacecolor="white", markeredgewidth=1.6,
        linewidth=1.8, markersize=6
    )
    ax1.plot(
        x, vals["val"],
        linestyle="-", marker=vals["marker"], color=vals["color"],
        linewidth=2.2, markersize=6.5
    )

ax1.set_ylim(5, 55)
ax1.set_yticks([10, 20, 30, 40, 50])

legend_handles = [
    Line2D([0], [0], color=vals["color"], marker=vals["marker"], lw=2.2, label=model)
    for model, vals in data.items()
] + [
    Line2D([0], [0], color="#333333", linestyle="-", marker="o", lw=2.2, label="Validation"),
    Line2D([0], [0], color="#333333", linestyle="--", marker="o",
           markerfacecolor="white", markeredgewidth=1.6, lw=1.8, label="Train"),
]

ax1.set_title("Train vs. Validation CER Across Channel Counts", pad=10)
ax1.set_xlabel("Number of Electrode Channels")
ax1.set_ylabel("Character Error Rate (CER %)")
ax1.set_xticks(x)
ax1.set_xticklabels(channels)
ax1.grid(axis="y", linestyle=":", alpha=0.5)
ax1.legend(handles=legend_handles, frameon=False, ncol=2, loc="upper left")

fig1.tight_layout()
fig1.savefig("ablation_train_val.pdf", bbox_inches="tight")
plt.close(fig1)