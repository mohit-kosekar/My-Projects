"""Regenerate the held-out comparison from recorded metrics."""

import json
import matplotlib.pyplot as plt
from pathlib import Path

root = Path("results")
data = json.loads((root / "metrics.json").read_text())
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9))
ink = "#16324a"
fig.subplots_adjust(left=0.08, right=0.97, bottom=0.23, top=0.69, wspace=0.28)
fig.text(
    0.038,
    0.89,
    "A second head reduces false entries but misses more crossings",
    fontsize=16,
    weight="bold",
    color=ink,
)
fig.text(
    0.038,
    0.81,
    "Synthetic test  •  600 sessions per condition  •  0.6 second matching deadline",
    fontsize=11,
    color="#4d667a",
)
for ax, key, title, denom in [
    (a, "false_entry_sessions", "False entries", "500 non-entry sessions"),
    (b, "missed", "Missed crossings", "200 true events"),
]:
    for j, (model, hue) in enumerate([("single", "#476793"), ("dual", "#007567")]):
        y = [
            data["events"][model][condition][key]
            for condition in ["standard", "stress"]
        ]
        bar = ax.bar(
            [i + (j - 0.5) * 0.32 for i in (0, 1)],
            y,
            width=0.30,
            color=hue,
            label=model.title() + " head",
        )
        ax.bar_label(bar, padding=2, fontsize=10, weight="bold", color=ink)
    ax.set_title(
        title + " / " + denom, loc="left", fontsize=11, color=ink, weight="bold", pad=10
    )
    ax.set_xticks([0, 1], ["Standard", "Higher noise"])
    ax.set_ylim(0, 35 if ax is a else 70)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=ink, length=0, pad=5)
    ax.grid(axis="y", color="#dde6eb")
    ax.set_axisbelow(True)
fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
fig.savefig(root / "tradeoff.png", dpi=130)
