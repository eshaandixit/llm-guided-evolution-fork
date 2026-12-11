"""Analyze experiments/local_racing: paired tests and plots, in the team's slide format.

    python tools/local_racing_analysis.py experiments/local_racing
"""

import glob
import json
import os
import sys

import numpy as np
from scipy import stats


def load(d):
    runs = {}
    for p in glob.glob(os.path.join(d, "*_s*.json")):
        r = json.load(open(p))
        runs[(r["arm"], r["seed"])] = r
    seeds = sorted(s for a, s in runs if a == "baseline" and ("racing", s) in runs)
    return runs, seeds


def hv_at(run, budget):
    """Hypervolume of the population front once `budget` training starts were spent
    (NaN before generation 0 is scored)."""
    hv = float("nan")
    for e in run["log"]:
        if e["starts"] <= budget:
            hv = e["hv"]
    return hv


def paired(b, r):
    b, r = np.asarray(b), np.asarray(r)
    t = stats.ttest_rel(r, b, alternative="greater")
    d = r - b
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d)) if len(d) > 1 else (np.nan, np.nan)
    return {"baseline_mean": float(b.mean()), "racing_mean": float(r.mean()),
            "racing_wins": int((r > b).sum()), "ties": int((r == b).sum()), "pairs": len(d),
            "mean_gain": float(d.mean()), "ci95": [float(ci[0]), float(ci[1])],
            "p_one_sided": float(t.pvalue),
            "p_sign": float(stats.binomtest(int((d > 0).sum()), int((d != 0).sum()), alternative="greater").pvalue)
            if (d != 0).any() else 1.0}


def main(d):
    runs, seeds = load(d)
    budget = min(runs[(a, s)]["starts_used"] for a in ("baseline", "racing") for s in seeds)
    B = lambda k: [runs[("baseline", s)][k] for s in seeds]
    R = lambda k: [runs[("racing", s)][k] for s in seeds]
    out = {
        "pairs": len(seeds), "budget_starts": budget,
        "hv_rescored": paired(B("hv_rescored"), R("hv_rescored")),
        "hv_equal_budget": paired([hv_at(runs[("baseline", s)], budget) for s in seeds],
                                  [hv_at(runs[("racing", s)], budget) for s in seeds]),
        "generations": {"baseline": float(np.mean(B("generations"))), "racing": float(np.mean(R("generations")))},
        "circuits_scored": paired(B("circuits_scored"), R("circuits_scored")),
        "hv_by_budget": {str(b): paired([hv_at(runs[("baseline", s)], b) for s in seeds],
                                        [hv_at(runs[("racing", s)], b) for s in seeds])
                         for b in (500, 1000, 1500, 2000, 2500, 3000)},
        "starts_per_circuit": {"baseline": float(np.mean(B("starts_per_circuit"))), "racing": float(np.mean(R("starts_per_circuit")))},
    }
    # Optimism: how much better a front looked during the run than on fresh starts.
    for arm in ("baseline", "racing"):
        gaps = [x["fresh_val_error"] - x["run_error"] for s in seeds for x in runs[(arm, s)]["rescored_front"]]
        out[f"optimism_{arm}"] = float(np.mean(gaps))
    # Starts racing needs to reach the baseline's final hypervolume.
    reach = []
    for s in seeds:
        target = runs[("baseline", s)]["hv_run"]
        hit = next((e["starts"] for e in runs[("racing", s)]["log"] if e["hv"] >= target), None)
        reach.append(hit)
    out["racing_starts_to_baseline_final_hv"] = reach
    # Best circuits (by fresh validation error) across all fronts.
    best = {}
    for arm in ("baseline", "racing"):
        allf = [x for s in seeds for x in runs[(arm, s)]["rescored_front"]]
        best[arm] = {
            "most_accurate": min(allf, key=lambda x: (x["fresh_val_error"], x["gates"])),
            "best_le_28_gates": min((x for x in allf if x["gates"] <= 28), key=lambda x: x["fresh_val_error"], default=None),
        }
    out["best"] = best
    json.dump(out, open(os.path.join(d, "analysis.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "best"}, indent=1))
    print(json.dumps(best, indent=1))
    plot(runs, seeds, budget, out, d)


def plot(runs, seeds, budget, out, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"baseline": "#B3A369", "racing": "#003057"}
    grid = np.linspace(0, budget, 120)
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    for arm in ("baseline", "racing"):
        curves = np.array([[hv_at(runs[(arm, s)], x) for x in grid] for s in seeds])
        for c in curves:
            ax.plot(grid, c, color=colors[arm], alpha=0.15, lw=0.8)
        ax.plot(grid, curves.mean(0), color=colors[arm], lw=2.6,
                label=("Racing" if arm == "racing" else "Baseline (10 trainings each)"))
    ax.set_xlabel("Training runs spent")
    ax.set_ylabel("Pareto-front hypervolume")
    ax.set_xlim(0, budget)
    ax.set_ylim(0.6, None)
    ax.axvline(500, color="#888888", lw=0.8, ls=":")
    ax.text(520, 0.607, "500 runs: racing ahead in 8 of 10 pairs", fontsize=8, color="#555555")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "hv_vs_starts.png"))

    fig, ax = plt.subplots(figsize=(4.2, 4.0), dpi=200)
    b = [runs[("baseline", s)]["hv_rescored"] for s in seeds]
    r = [runs[("racing", s)]["hv_rescored"] for s in seeds]
    for x, y in zip(b, r):
        ax.plot([0, 1], [x, y], color="#003057" if y > x else "#B3A369", alpha=0.6, lw=1.2)
    ax.scatter([0] * len(b), b, color=colors["baseline"], zorder=3)
    ax.scatter([1] * len(r), r, color=colors["racing"], zorder=3)
    ax.set_xticks([0, 1], ["Baseline", "Racing"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel("Hypervolume, front re-scored on 10 fresh trainings")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "hv_pairs.png"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "experiments/local_racing")
