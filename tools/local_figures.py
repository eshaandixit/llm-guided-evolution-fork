"""Slide figures for the local racing and motif experiments."""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from local_racing_analysis import hv_at
from local_compare import COLORS, LABELS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "slides")


def load(d):
    runs = {}
    for p in glob.glob(os.path.join(ROOT, d, "*_s*.json")):
        r = json.load(open(p))
        runs[(r["arm"], r["seed"])] = r
    return runs


def curves(ax, runs, arms, budget=3000, thin=False):
    seeds = sorted({s for a, s in runs if a == arms[0]})
    grid = np.linspace(0, budget, 150)
    for a in arms:
        c = np.array([[hv_at(runs[(a, s)], x) for x in grid] for s in seeds])
        if thin:
            for row in c:
                ax.plot(grid, row, color=COLORS[a], alpha=0.12, lw=0.7)
        ax.plot(grid, c.mean(0), color=COLORS[a], lw=2.6, label=LABELS[a])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_xlim(0, budget)
    ax.set_xlabel("Training runs spent")


small, big = load("experiments/local_racing"), load("experiments/local_big")
plt.rcParams.update({"font.size": 10})

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), dpi=200, sharey=False)
curves(axes[0], small, ["baseline", "racing"], thin=True)
axes[0].set_ylim(0.62, 0.80)
axes[0].set_title("Small space: 1,920 circuits", fontsize=10, loc="left")
axes[0].set_ylabel("Pareto-front hypervolume")
curves(axes[1], big, ["baseline", "racing"], thin=True)
axes[1].set_ylim(0.62, 0.86)
axes[1].set_title("Big space: ~52 million circuits", fontsize=10, loc="left")
axes[1].axvline(1000, color="#888888", lw=0.8, ls=":")
axes[1].text(1050, 0.632, "1,000 runs: racing ahead\nin 9 of 10 pairs", fontsize=8, color="#555555")
axes[0].legend(frameon=False, loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "local_racing_two_spaces.png"))

fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
curves(ax, big, ["baseline", "racing", "motifs", "racing_motifs"])
ax.set_ylim(0.62, 0.84)
ax.set_ylabel("Pareto-front hypervolume (mean of 10 seeds)")
ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "local_motifs_four_arms.png"))
print("ok")
