"""Plot paired changes in chat accuracy and benchmark passes across sizes."""

from math import ceil
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiments.fast_study.value_analysis import LABELS, LARGE, RESULTS, ROOT, VALUE_TRIALS
from training import common


COLORS = ("#1768ac", "#0c7861", "#ae531d")


def plot(runs, output):
    panels = [[sorted((r for r in runs if r["size"] == s and r["arm"] == key), key=lambda r: r["seed"])
               for key in VALUE_TRIALS] for s in LARGE]
    if any([r["seed"] for r in group] != [0, 1, 2] for panel in panels for group in panel):
        raise ValueError("The figure requires three seeds per candidate and size")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7))
    fig.subplots_adjust(left=.09, right=.97, top=.75, bottom=.14, wspace=.23, hspace=.31)
    fig.text(.035, .91, "Can the new decoders beat Packed?", fontsize=21, weight="bold", color="#12283d")
    fig.text(.037, .855, "0.23.0   /   Ten epochs plus chat   /   Positive values favor the candidate",
             fontsize=10.5, color="#42546a")
    fig.legend([Line2D([0], [0], color=c, lw=3) for c in COLORS], [LABELS[k] for k in VALUE_TRIALS],
               loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(.98, .957),
               handlelength=1.5, columnspacing=1.2)
    for i, (metric, ylabel, tick) in enumerate([("probe", "Exact chat (pp)", 1), ("all", "Passes out of 881", 10)]):
        limit = max(abs(r["changes"]["packed"][metric]) for r in runs)
        tick *= max(1, ceil(limit / (3 * tick)))
        n = max(1, ceil(limit / tick))
        for j, (s, panel) in enumerate(zip(LARGE, panels, strict=True)):
            ax = axes[i, j]
            if not i:
                ax.set_title(s.upper(), color="#12283d", fontsize=13, fontweight="bold", pad=10)
            if not j:
                ax.set_ylabel(ylabel, fontsize=11, color="#21384e")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(length=0, labelcolor="#45556c", labelsize=10, pad=5)
            ax.grid(axis="y", color="#dde6ed", linewidth=.7)
            ax.set_axisbelow(True)
            ax.set_xticks(range(3), [LABELS[k] for k in VALUE_TRIALS])
            ax.set_xlim(-.48, 2.48)
            ax.set_yticks(range(-n * tick, n * tick + 1, tick))
            ax.set_ylim(-(n + .25) * tick, (n + .25) * tick)
            ax.axhline(0, color="#526981", linewidth=1.1)
            for x, (group, color) in enumerate(zip(panel, COLORS, strict=True)):
                points = [r["changes"]["packed"][metric] for r in group]
                ax.plot([x - .22, x + .22], [mean(points)] * 2, color=color, lw=3, solid_capstyle="round")
                ax.plot([x - .13, x, x + .13], points, "o", ms=6.3, markerfacecolor="white", mew=1.6, color=color)
    fig.text(.036, .044, "Each point compares a run to Packed with the same seed (0, 1, 2 from left to right). "
             "Bars show the mean. Chat changes are percentage points.",
             fontsize=10, color="#42546a")
    fig.savefig(output, dpi=145, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    plot(common.read_json(RESULTS / "value_summary.json"), ROOT / "value_changes.png")
