"""Plot three-seed chat curves and the paired changes on the final 881 checks."""

from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from experiments.fast_study.report import NAMES
from training import common

ROOT = common.REPO / "experiments" / "fast_study"
COLORS = dict(q="#374861", packed="#216fae", value1="#067963", parallel="#ba541c")


def plot(result, path):
    fig, grid = plt.subplots(2, 3, figsize=(12, 6.6), height_ratios=(1.6, 1))
    fig.subplots_adjust(left=.077, right=.97, top=.775, bottom=.137, wspace=.23, hspace=.51)
    fig.text(.028, .934, "How quickly do the decoders learn?", fontsize=20, weight="bold", color="#12283d")
    fig.text(.03, .884, "Release 0.23.0    /    Three seeds per size    /    Four languages    /    Epoch 10 includes chat tuning",
             fontsize=10, color="#42546a")
    fig.legend([Line2D([0], [0], color=c, lw=2.2, marker="o", markersize=4) for c in COLORS.values()],
               NAMES.values(), loc="upper right", ncol=4, frameon=False, bbox_to_anchor=(.98, .982),
               handlelength=1.6, columnspacing=1.35)
    sizes = list(result["full"])
    maximum = max(abs(run["changes"][k]["all"])
                  for part in ("full", "followup") for group in result[part].values()
                  for run in group["runs"] for k in run["changes"] if k.endswith("-q"))
    lim = 5 * (1 + int(maximum / 5))
    for j, size in enumerate(sizes):
        ax, bx = grid[:, j]
        for pane in (ax, bx):
            for spine in pane.spines.values():
                spine.set_visible(False)
            pane.tick_params(length=0, labelcolor="#45556c", labelsize=9.5, pad=5)
            pane.grid(axis="y", color="#dde6ed", linewidth=.7)
            pane.set_axisbelow(True)
        ax.set_title(size.upper(), color="#12283d", fontsize=13, fontweight="bold", pad=10)
        ax.set_ylim(30, 80)
        ax.set_yticks(range(30, 81, 10))
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Epoch", color="#45556c")
        ax.axvspan(9.65, 10.35, color="#f0f3f5")
        ax.set_xlim(.7, 10.35)
        bx.set_ylim(-lim, lim)
        bx.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True))
        bx.set_xticks([1, 2, 3], [NAMES[k] for k in list(NAMES)[1:]])
        bx.set_xlim(.45, 3.55)
        bx.axhline(0, lw=1.1, color="#7b8ea3")
        if not j:
            ax.set_ylabel("Exact chat answers (%)", color="#21384e")
            bx.set_ylabel("Checks vs Qwen3", color="#21384e")
        for i, (arm, color) in enumerate(COLORS.items()):
            group = result["followup" if arm == "parallel" else "full"][size]
            curves = [run["curves"][arm] for run in group["runs"]]
            ax.plot(range(1, 11), [mean(c[e]["probe"] for c in curves) for e in range(10)],
                    lw=1.9, color=color, marker="o", markersize=3.2, linestyle="--" if arm == "q" else "-")
            if arm == "q":
                continue
            values = [run["changes"][arm + "-q"]["all"] for run in group["runs"]]
            bx.plot([i-.12, i, i+.12], values, "o", ms=5.8, mfc="white", mew=1.5, color=color)
            bx.plot([i-.21, i+.21], [mean(values)]*2, lw=2.7, color=color, solid_capstyle="round")
    fig.text(.031, .032, "Top · Mean held-out accuracy.     Bottom · Additional passes out of 881 after training. "
             "Circles show seeds 0, 1 and 2 from left to right. Bars show their mean.",
             color="#42546a", fontsize=9.6)
    fig.savefig(path, dpi=155, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    plot(common.read_json(ROOT / "results/summary.json"), ROOT / "curves.png")
