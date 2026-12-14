"""Recreate the example chart with matplotlib."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from main import bearings


def plot():
    angles, truth = bearings(20, 100, 0.78)
    passes = ~truth.any(1)
    selected = [
        np.flatnonzero(passes & (angles > 0).any(1))[0],
        np.flatnonzero(~passes)[0],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    ink = "#183246"
    fig.suptitle(
        "A noisy bearing can cross zero before a tag enters",
        fontsize=18,
        weight="bold",
        color=ink,
        ha="left",
        x=0.075,
        y=0.98,
    )
    for ax, idx, title, color in zip(
        axes, selected, ["Hallway pass", "Room entry"], ["#c35622", "#087a78"]
    ):
        if truth[idx].any():
            start = np.argmax(truth[idx]) - 0.5
            ax.axvspan(start, 31, color="#ddf4ed", lw=0)
            ax.text(start + 0.6, -30, "Inside room", color="#087a78", fontsize=10)
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=8)
        ax.axhline(0, ls="--", lw=1, color="#648198")
        ax.plot(np.degrees(angles[idx]), lw=2.5, marker="o", ms=3, color=color)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", c="#cedae2", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 31)
        ax.set_ylim(-41, 46)
        ax.set_xlabel("Frame", color=ink)
        ax.tick_params(colors=ink, length=0, pad=6)
        ax.xaxis.set_major_locator(MaxNLocator(7, integer=True))
    axes[0].set_ylabel("Estimated angle (degrees)", color=ink)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.75, bottom=0.23, wspace=0.09)
    fig.text(
        0.075,
        0.02,
        "Simulated BLE walks  •  The dashed line marks zero degrees. Shading shows the true indoor interval.",
        color="#486175",
        fontsize=10,
    )
    fig.savefig(Path(__file__).with_name("walks.png"), dpi=130)


if __name__ == "__main__":
    plot()
