"""Compare any arms of a local experiment (tools/local_racing_experiment.py) pairwise.

    python tools/local_compare.py experiments/local_big
"""

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from local_racing_analysis import hv_at, paired  # noqa: E402

COMPARISONS = [("baseline", "racing"), ("baseline", "motifs"),
               ("racing", "racing_motifs"), ("baseline", "racing_motifs")]
COLORS = {"baseline": "#B3A369", "racing": "#003057", "motifs": "#8FA8C8", "racing_motifs": "#C8102E"}
LABELS = {"baseline": "Baseline (10 trainings each)", "racing": "Racing",
          "motifs": "Motif library", "racing_motifs": "Racing + motif library"}


def main(d):
    runs = {}
    for p in glob.glob(os.path.join(d, "*_s*.json")):
        r = json.load(open(p))
        runs[(r["arm"], r["seed"])] = r
    arms = [a for a in LABELS if any(k[0] == a for k in runs)]
    seeds = sorted({s for _, s in runs if all((a, s) in runs for a in arms)})
    budget = min(runs[(a, s)]["starts_used"] for a in arms for s in seeds)
    out = {"pairs": len(seeds), "budget": budget, "arms": {}, "comparisons": {}}
    for a in arms:
        rs = [runs[(a, s)] for s in seeds]
        out["arms"][a] = {k: float(np.mean([r[k] for r in rs])) for k in
                          ("hv_rescored", "hv_run", "generations", "circuits_scored", "starts_per_circuit")}
        mu = [r["motif_use"] for r in rs if r.get("motif_use")]
        if mu:
            out["arms"][a]["share_of_mutations_taking_a_motif"] = float(
                np.mean([m["took_a_motif"] / max(m["mutations"], 1) for m in mu]))
            libs = {}
            for m in mu:
                for x in m["final_library"][:5]:
                    libs[f'{x["field"]}={x["value"]}'] = libs.get(f'{x["field"]}={x["value"]}', 0) + 1
            out["arms"][a]["common_top_motifs"] = sorted(libs.items(), key=lambda kv: -kv[1])[:6]
        allf = [x for r in rs for x in r["rescored_front"]]
        out["arms"][a]["most_accurate"] = min(allf, key=lambda x: (x["fresh_val_error"], x["gates"]))
        out["arms"][a]["best_le_28_gates"] = min((x for x in allf if x["gates"] <= 28),
                                                 key=lambda x: x["fresh_val_error"], default=None)
    for a, b in COMPARISONS:
        if a not in arms or b not in arms:
            continue
        key = f"{b}_vs_{a}"
        out["comparisons"][key] = {
            "hv_rescored": paired([runs[(a, s)]["hv_rescored"] for s in seeds],
                                  [runs[(b, s)]["hv_rescored"] for s in seeds]),
            "hv_by_budget": {str(x): paired([hv_at(runs[(a, s)], x) for s in seeds],
                                            [hv_at(runs[(b, s)], x) for s in seeds])
                             for x in (500, 1000, 1500, 2000, 3000)},
            "circuits_scored": paired([runs[(a, s)]["circuits_scored"] for s in seeds],
                                      [runs[(b, s)]["circuits_scored"] for s in seeds]),
        }
    json.dump(out, open(os.path.join(d, "analysis.json"), "w"), indent=1, default=str)
    print(f"{len(seeds)} seeds, budget {budget}")
    for a, v in out["arms"].items():
        print(f"  {a:14s} HV re-scored {v['hv_rescored']:.3f}  run {v['hv_run']:.3f}  gens {v['generations']:.0f}"
              f"  circuits {v['circuits_scored']:.0f}  motif-take {v.get('share_of_mutations_taking_a_motif', '-')}")
    for k, v in out["comparisons"].items():
        h = v["hv_rescored"]
        print(f"  {k:28s} {h['baseline_mean']:.3f} -> {h['racing_mean']:.3f}  wins {h['racing_wins']}/{h['pairs']}"
              f" ties {h['ties']}  p={h['p_one_sided']:.4f}  | by budget: " +
              " ".join(f"{x}:{y['racing_wins']}/{y['p_one_sided']:.3f}" for x, y in v["hv_by_budget"].items()))
    plot(runs, seeds, arms, budget, d)
    return out


def plot(runs, seeds, arms, budget, d, name="hv_vs_starts.png", show=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = np.linspace(0, budget, 150)
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    lo = 1.0
    for a in (show or arms):
        curves = np.array([[hv_at(runs[(a, s)], x) for x in grid] for s in seeds])
        mean = curves.mean(0)
        lo = min(lo, np.nanmin(mean))
        ax.plot(grid, mean, color=COLORS[a], lw=2.6, label=LABELS[a])
    ax.set_xlabel("Training runs spent")
    ax.set_ylabel("Pareto-front hypervolume (mean of 10 seeds)")
    ax.set_xlim(0, budget)
    ax.set_ylim(np.floor(lo * 50) / 50, None)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(d, name))
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "experiments/local_big")
