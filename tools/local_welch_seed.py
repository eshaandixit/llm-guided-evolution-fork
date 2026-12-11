"""Welch's t-tests and seed-domination rates for the local racing and motif runs.

Welch's one-sided t-test on re-scored hypervolume is the team's standard test
(alongside the paired test in local_racing_analysis.py / local_compare.py).
A run "dominates the seed" if its re-scored final front has a circuit with
no more gates than the seed (28) and no higher fresh validation error, and is
strictly better on one of the two. The seed is scored on the same 10 fresh
starts (seeds offset by 1000) as the fronts.

    python tools/local_welch_seed.py
"""
import glob, json, os
import numpy as np
from scipy import stats

SEED_GATES = 28
SEED_ERR = 0.2566666666666666   # seed on fresh starts 1000..1009, both spaces
OUT = "experiments/welch_seed.json"


def load(d):
    runs = {}
    for p in glob.glob(os.path.join(d, "*_s*.json")):
        r = json.load(open(p))
        runs.setdefault(r["arm"], {})[r["seed"]] = r
    return runs


def welch(test, control):
    t, p = stats.ttest_ind(test, control, equal_var=False, alternative="greater")
    v1, v2 = np.var(test, ddof=1) / len(test), np.var(control, ddof=1) / len(control)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (len(test) - 1) + v2 ** 2 / (len(control) - 1))
    sp = np.sqrt(((len(test) - 1) * np.var(test, ddof=1) + (len(control) - 1) * np.var(control, ddof=1))
                 / (len(test) + len(control) - 2))
    n = len(test) + len(control)
    g = (np.mean(test) - np.mean(control)) / sp * (1 - 3 / (4 * n - 9))
    return {"test_mean": float(np.mean(test)), "control_mean": float(np.mean(control)),
            "t": float(t), "df": float(df), "p_one_sided": float(p), "hedges_g": float(g)}


def seed_check(run):
    front = run["rescored_front"]
    dom = [x for x in front if x["gates"] <= SEED_GATES and x["fresh_val_error"] <= SEED_ERR
           and (x["gates"] < SEED_GATES or x["fresh_val_error"] < SEED_ERR)]
    at_size = [1 - x["fresh_val_error"] for x in front if x["gates"] <= SEED_GATES]
    as_good = [x["gates"] for x in front if x["fresh_val_error"] <= SEED_ERR]
    return {"dominates": bool(dom), "n_dominating": len(dom),
            "best_acc_at_seed_size": max(at_size) if at_size else None,
            "fewest_gates_as_accurate": min(as_good) if as_good else None}


def main():
    out = {"seed": {"gates": SEED_GATES, "fresh_val_acc": 1 - SEED_ERR}}
    for name, d, pairs in [("small", "experiments/local_racing", [("racing", "baseline")]),
                           ("big", "experiments/local_big", [("racing", "baseline"), ("motifs", "baseline"),
                                                            ("racing_motifs", "baseline"),
                                                            ("racing_motifs", "racing")])]:
        runs = load(d)
        hv = {a: [runs[a][s]["hv_rescored"] for s in sorted(runs[a])] for a in runs}
        res = {"welch": {f"{a}_vs_{b}": welch(hv[a], hv[b]) for a, b in pairs}, "seed": {}}
        for a in runs:
            checks = [seed_check(runs[a][s]) for s in sorted(runs[a])]
            res["seed"][a] = {
                "runs": len(checks),
                "runs_dominating_seed": sum(c["dominates"] for c in checks),
                "mean_front_circuits_dominating": float(np.mean([c["n_dominating"] for c in checks])),
                "mean_best_acc_at_seed_size": float(np.mean([c["best_acc_at_seed_size"] for c in checks])),
                "mean_fewest_gates_as_accurate": float(np.mean([c["fewest_gates_as_accurate"] for c in checks])),
            }
        # Exploratory, chosen after the results: fewest gates on the front that
        # still match the seed's accuracy, test arm vs its control.
        res["fewest_gates_welch"] = {}
        for a, b in pairs:
            fa = [seed_check(runs[a][s])["fewest_gates_as_accurate"] for s in sorted(runs[a])]
            fb = [seed_check(runs[b][s])["fewest_gates_as_accurate"] for s in sorted(runs[b])]
            res["fewest_gates_welch"][f"{a}_vs_{b}"] = {
                "test_mean": float(np.mean(fa)), "control_mean": float(np.mean(fb)),
                "test_runs_at_12": fa.count(12.0), "control_runs_at_12": fb.count(12.0),
                "p_one_sided_fewer": float(stats.ttest_ind(fb, fa, equal_var=False, alternative="greater").pvalue)}
        out[name] = res
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({k: v.get('fewest_gates_welch') for k, v in out.items() if k != 'seed'}, indent=1))


if __name__ == "__main__":
    main()
