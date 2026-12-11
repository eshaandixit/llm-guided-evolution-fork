"""Local, LLM-free paired experiment: baseline (10 starts per circuit) vs racing.

PACE was down the night before the final presentation, so this runs the racing
comparison on a laptop. Llama's block edits are replaced by random block edits
(EXAQC-style): a circuit is a choice for each of the seed's evolvable blocks
(feature map, variational rotations, entanglement pattern, two-qubit gate, number
of layers, final rotation layer), and a mutation re-picks one or two of them.

Everything else is the real pipeline:
  - training, scoring and the protected header come from sota/QuantumVQC/network.py
    (same data split, COBYLA budget, early stopping, start k uses seed 42 + k);
  - racing's decision rule is src/racing.uncertain_genes (3 starts, +3 while
    +/-2 SE could change a Pareto rank of 0 or 1, at most 10);
  - selection is NSGA-II (DEAP's selNSGA2), population 12, 12 children a generation.

Both arms of a pair share generation 0 and the evolution seed. Each run stops after
the same number of training starts (the compute budget). At the end every run's
final front is re-scored with 10 fresh starts (seeds 1042..1051) that neither arm
saw, so racing gets no credit for lucky 3-start estimates.

    python tools/local_racing_experiment.py --pairs 10 --budget 1500 --out experiments/local_racing
"""

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import racing  # noqa: E402

BLOCKS = {
    "fmap": ["ry", "rx", "ry_rz", "h_rz"],
    "rot": ["ry", "ry_rz", "rx_ry", "rx_ry_rz", "rz"],
    "ent": ["ring", "linear", "pairs", "all", "none", "ring_rev"],
    "gate2": ["cx", "cz"],
    "layers": [1, 2, 3, 4],
    "final": [False, True],
}
SEED_GENOME = ("ry", "ry_rz", "ring", "cx", 2, False)   # the seed network.py circuit

# The "big" space gives every layer its own rotation and entanglement block and adds
# data re-uploading, so the search no longer runs out of new circuits (about 52 million
# against 1,920). The seed is the same circuit.
ROT, ENT = BLOCKS["rot"], BLOCKS["ent"]
BLOCKS_BIG = {"fmap": BLOCKS["fmap"], "gate2": BLOCKS["gate2"], "layers": [1, 2, 3, 4],
              "final": [False, True], "reupload": [False, True],
              **{f"rot{i}": ROT for i in range(1, 5)}, **{f"ent{i}": ENT for i in range(1, 5)}}
SEED_BIG = ("ry", "cx", 2, False, False) + ("ry_rz",) * 4 + ("ring",) * 4
SPACES = {"small": (BLOCKS, SEED_GENOME), "big": (BLOCKS_BIG, SEED_BIG)}
SPACE = "small"
BLOCKS_NOW, SEED_NOW = BLOCKS, SEED_GENOME
NAMES = list(BLOCKS)
MOTIF_START, MOTIF_EVERY, MOTIFS_PER_PROMPT, MOTIF_TAKE = 2, 2, 3, 0.5


def use_space(name):
    global SPACE, BLOCKS_NOW, SEED_NOW, NAMES
    SPACE = name
    BLOCKS_NOW, SEED_NOW = SPACES[name]
    NAMES = list(BLOCKS_NOW)


def layer_plan(genome):
    """(fmap, gate2, final, reupload, [(rot, ent) per layer]) for either space."""
    g = dict(zip(SPACES["small" if len(genome) == 6 else "big"][0], genome))
    if len(genome) == 6:
        return g["fmap"], g["gate2"], g["final"], False, [(g["rot"], g["ent"])] * g["layers"]
    return (g["fmap"], g["gate2"], g["final"], g["reupload"],
            [(g[f"rot{i}"], g[f"ent{i}"]) for i in range(1, g["layers"] + 1)])


def active(genome):
    """Block names that change the circuit (unused layers' blocks don't)."""
    if len(genome) == 6:
        return list(BLOCKS)
    layers = dict(zip(BLOCKS_BIG, genome))["layers"]
    return [n for n in BLOCKS_BIG if not (n[:3] in ("rot", "ent") and int(n[3]) > layers)]
POP, CHILDREN, STEP, CAP, Z, MAX_RANK = 12, 12, 3, 10, 2.0, 1
RESCORE_OFFSET, RESCORE_STARTS = 1000, 10
HV_REF = (1.0, 100.0)    # error 1.0, 100 gates; the team's hypervolume box

_net = None
_data = None


def net():
    global _net, _data
    if _net is None:
        spec = importlib.util.spec_from_file_location(
            "vqc_network", os.path.join(ROOT, "sota", "QuantumVQC", "network.py"))
        _net = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_net)
        _data = _net.load_data()
    return _net


def build(genome):
    n = net()
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    fmap, gate2, final, reupload, plan = layer_plan(genome)
    q = n.N_QUBITS
    n_w = sum(len(rot.split("_")) for rot, _ in plan) * q
    if final:
        n_w += len(plan[-1][0].split("_")) * q
    xp, wp = ParameterVector("x", q), ParameterVector("w", n_w)
    qc = QuantumCircuit(q)

    def feature_map():
        for i in range(q):
            if fmap == "h_rz":
                qc.h(i)
                qc.rz(xp[i], i)
            else:
                for g in fmap.split("_"):
                    getattr(qc, g)(xp[i], i)

    def pairs(ent):
        return {"ring": [(i, (i + 1) % q) for i in range(q)],
                "ring_rev": [((i + 1) % q, i) for i in range(q)],
                "linear": [(i, i + 1) for i in range(q - 1)],
                "pairs": [(0, 1), (2, 3)],
                "all": [(i, j) for i in range(q) for j in range(i + 1, q)],
                "none": []}[ent]
    k = 0

    def rotations(rot):
        nonlocal k
        for i in range(q):
            for g in rot.split("_"):
                getattr(qc, g)(wp[k], i)
                k += 1

    feature_map()
    for layer, (rot, ent) in enumerate(plan):
        if reupload and layer > 0:
            feature_map()
        rotations(rot)
        for a, b in pairs(ent):
            getattr(qc, gate2)(a, b)
    if final:
        rotations(plan[-1][0])
    return qc, list(xp), list(wp)


def train_start(genome, k, _cache={}):
    """(val_accuracy, test_accuracy) of training start k (seed 42 + k)."""
    key = (genome, k)
    if key in _cache:
        return _cache[key]
    n = net()
    X_tr, X_va, X_te, y_tr, y_va, y_te = _data
    qc, xp, wp = build(genome)
    n.TRAIN_BUDGET_EVALS = 178
    n._PASS_LIMIT = n.TRAIN_BUDGET_EVALS * len(X_tr)
    n.SEED = 42 + k
    n._PASSES = 0
    n._BEST = [float("inf"), None]
    n._TRAINING_CURVE.clear()
    n._COUNTING = True
    try:
        w = n.train_angles(qc, xp, wp, X_tr, y_tr, X_va, y_va)
    except n.BudgetSpent:
        w = n._BEST[1]
    finally:
        n._COUNTING = False
        n.SEED = 42
    w = np.asarray(w, dtype=float)
    out = (n.accuracy(qc, xp, wp, w, X_va, y_va), n.accuracy(qc, xp, wp, w, X_te, y_te))
    _cache[key] = out
    return out


def gates(genome, _cache={}):
    if genome not in _cache:
        _cache[genome] = net().gate_count(build(genome)[0])
    return _cache[genome]


def hypervolume(points, ref=HV_REF):
    """Share of the (error, gates) box below ref that the points dominate."""
    pts = sorted({(e, g) for e, g in points if e < ref[0] and g < ref[1]}, key=lambda p: (p[1], p[0]))
    area, best_err = 0.0, ref[0]
    for i, (e, g) in enumerate(pts):
        best_err = min(best_err, e)
        nxt = pts[i + 1][1] if i + 1 < len(pts) else ref[1]
        area += (ref[0] - best_err) * (nxt - g)
    return area / (ref[0] * ref[1])


class Run:
    def __init__(self, arm, seed, budget):
        self.arm, self.budget = arm, budget
        self.rng = random.Random(seed)
        self.starts = {}          # genome -> list of val accuracies (start k = index k)
        self.used = 0             # training starts spent
        self.log = []
        self.motifs_on = "motifs" in arm
        self.library = []         # [{"field", "value", ...}] best first
        self.edits = []           # one record per mutation: child, parent, fields, offered
        self.offered_now = []

    def give(self, genome, n):
        have = len(self.starts.setdefault(genome, []))
        for k in range(have, have + n):
            self.starts[genome].append(train_start(genome, k)[0])
            self.used += 1

    def err(self, g):
        return 1.0 - float(np.mean(self.starts[g]))

    def evaluate(self, genomes, pool):
        new = [g for g in dict.fromkeys(genomes) if g not in self.starts]
        for g in new:
            self.give(g, 3 if "racing" in self.arm else 10)
        if "racing" in self.arm:
            while True:
                stats = {}
                for g in dict.fromkeys(pool):
                    e = [1.0 - a for a in self.starts[g]]
                    sd = float(np.std(e, ddof=1)) if len(e) > 1 else 0.0
                    stats[g] = (float(np.mean(e)), sd, len(e), gates(g))
                todo = racing.uncertain_genes(stats, z=Z, max_rank=MAX_RANK, max_starts=CAP)
                if not todo:
                    break
                for g in todo:
                    self.give(g, min(STEP, CAP - len(self.starts[g])))

    def mutate(self, g):
        parent, g = tuple(g), list(g)
        fields, offered = self.rng.sample(active(parent), self.rng.choice([1, 1, 2])), []
        for name in fields:
            i = NAMES.index(name)
            choices = [v for v in BLOCKS_NOW[name] if v != g[i]]
            if self.motifs_on:
                # Stand-in for the LLM: the prompt offers up to 3 motifs for this block,
                # and the "LLM" takes one of them half the time.
                offer = [m for m in self.library if m["field"] == name and m["value"] != g[i]]
                offer = offer[:MOTIFS_PER_PROMPT]
                offered += [(m["field"], m["value"]) for m in offer]
                if offer and self.rng.random() < MOTIF_TAKE:
                    g[i] = self.rng.choice(offer)["value"]
                    continue
            g[i] = self.rng.choice(choices)
        child = tuple(g)
        if self.motifs_on:
            self.edits.append({"child": child, "parent": parent, "fields": fields, "offered": offered})
        return child

    # Motif library: the rules of src/motif_library.py with a block's value as its code.
    def stats(self, g):
        return self.err(g), len(self.starts[g]), gates(g)

    def rebuild_library(self):
        genomes = list(self.starts)
        ranks = dict(zip(genomes, racing.nondominated_ranks([(self.err(g), gates(g)) for g in genomes])))
        seed = dict(zip(NAMES, SEED_NOW))
        cands = {}
        for g in genomes:                       # front evidence
            if ranks[g] > MAX_RANK:
                continue
            for name in active(g):
                v = dict(zip(NAMES, g))[name]
                if v != seed[name]:
                    cands.setdefault((name, v), {"front": 0, "edits": []})["front"] += 1
        for e in self.edits:                    # edit evidence
            if e["child"] not in self.starts or e["parent"] not in self.starts:
                continue
            (ec, nc, gc), (ep, np_, gp) = self.stats(e["child"]), self.stats(e["parent"])
            for name in e["fields"]:
                v = dict(zip(NAMES, e["child"]))[name]
                if v != seed[name]:
                    cands.setdefault((name, v), {"front": 0, "edits": []})["edits"].append(
                        (ec - ep, gc - gp, np_ * nc / (np_ + nc)))
        wmean = lambda xs, i: (sum(x[i] * x[2] for x in xs) / sum(x[2] for x in xs)) if xs else None
        kept = []
        for (name, v), c in cands.items():
            d_err, d_gates = wmean(c["edits"], 0), wmean(c["edits"], 1)
            improved = d_err is not None and (d_err < 0 or (d_gates < 0 and d_err <= 0.02))
            if c["front"] < 1 and not improved:
                continue
            kept.append({"field": name, "value": v, "front": c["front"], "d_err": d_err, "d_gates": d_gates})
        kept.sort(key=lambda m: (-m["front"], m["d_err"] if m["d_err"] is not None else 1.0,
                                 m["d_gates"] if m["d_gates"] is not None else 0.0))
        # Credit: children whose prompt offered the motif and took it up.
        used = {(m["field"], m["value"]): [] for m in kept}
        for e in self.edits:
            if e["child"] not in self.starts or e["parent"] not in self.starts:
                continue
            c, par = dict(zip(NAMES, e["child"])), dict(zip(NAMES, e["parent"]))
            for key in e["offered"]:
                if key in used and c[key[0]] == key[1] and par[key[0]] != key[1]:
                    (ec, nc, gc), (ep, np_, gp) = self.stats(e["child"]), self.stats(e["parent"])
                    used[key].append((ec - ep, gc - gp, np_ * nc / (np_ + nc)))
        lib = []
        for m in kept:
            u = used[(m["field"], m["value"])]
            de, dg = wmean(u, 0), wmean(u, 1)
            if len(u) >= 3 and de is not None and de > 0 and (dg or 0) >= 0:
                continue                        # prune: made its users worse
            lib.append(dict(m, used=len(u), used_d_err=de))
        self.library = lib[:12]

    def crossover(self, a, b):
        return tuple(x if self.rng.random() < 0.5 else y for x, y in zip(a, b))


def nsga2(genomes, fit, k):
    from deap import base, creator, tools
    if not hasattr(creator, "FitMin"):
        creator.create("FitMin", base.Fitness, weights=(-1.0, -1.0))
        creator.create("Ind", list, fitness=creator.FitMin)
    inds = []
    for g in genomes:
        ind = creator.Ind([g])
        ind.fitness.values = fit(g)
        inds.append(ind)
    return [ind[0] for ind in tools.selNSGA2(inds, k)]


def front(genomes, fit):
    pts = {g: fit(g) for g in genomes}
    return [g for g in pts if not any(racing._dominates(pts[h], pts[g]) for h in pts if h != g)]


def run_one(arm, seed, budget, space="small"):
    use_space(space)
    t0 = time.time()
    r = Run(arm, seed, budget)
    gen0 = random.Random(10_000 + seed)
    pop = [SEED_NOW]
    while len(pop) < POP:
        g = tuple(gen0.choice(BLOCKS_NOW[n]) for n in NAMES)
        if g not in pop:
            pop.append(g)
    fit = lambda g: (r.err(g), gates(g))
    r.evaluate(pop, pop)
    gen = 0

    def record():
        f = front(pop, fit)
        r.log.append({"gen": gen, "starts": r.used,
                      "hv": hypervolume([fit(g) for g in f]),
                      "front": [[list(g), fit(g)[0], fit(g)[1], len(r.starts[g])] for g in f]})

    record()
    while r.used < budget:
        gen += 1
        if r.motifs_on and gen >= MOTIF_START and gen % MOTIF_EVERY == 0:
            r.rebuild_library()
        children = []
        for _ in range(CHILDREN):
            a, b = r.rng.sample(pop, 2)
            child = r.crossover(a, b) if r.rng.random() < 0.3 else a
            children.append(r.mutate(child))
        r.evaluate(children, pop + children)
        pop = nsga2(list(dict.fromkeys(pop + children)), fit, POP)
        record()
    # Re-score the final front on fresh starts nobody trained on during the run.
    final = front(pop, fit)
    rescored = []
    for g in final:
        res = [train_start(g, RESCORE_OFFSET + k) for k in range(RESCORE_STARTS)]
        rescored.append({"genome": list(g), "gates": gates(g), "starts_in_run": len(r.starts[g]),
                         "run_error": r.err(g),
                         "fresh_val_error": 1.0 - float(np.mean([v for v, _ in res])),
                         "fresh_test_acc": float(np.mean([t for _, t in res]))})
    true_front = front([tuple(x["genome"]) for x in rescored],
                       lambda g: next((x["fresh_val_error"], x["gates"]) for x in rescored
                                      if tuple(x["genome"]) == g))
    motif_use = None
    if r.motifs_on:
        took = sum(1 for e in r.edits if any(dict(zip(NAMES, e["child"]))[f] == v for f, v in e["offered"]))
        motif_use = {"mutations": len(r.edits), "offered": sum(1 for e in r.edits if e["offered"]),
                     "took_a_motif": took, "final_library": r.library}
    return {"arm": arm, "seed": seed, "budget": budget, "space": space, "generations": gen,
            "motif_use": motif_use,
            "starts_used": r.used, "circuits_scored": len(r.starts),
            "starts_per_circuit": r.used / len(r.starts),
            "hv_run": r.log[-1]["hv"],
            "hv_rescored": hypervolume([(x["fresh_val_error"], x["gates"]) for x in rescored]),
            "rescored_front": rescored, "true_front": [list(g) for g in true_front],
            "log": r.log, "seconds": time.time() - t0}


def _job(args):
    return run_one(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "local_racing"))
    ap.add_argument("--space", choices=list(SPACES), default="small")
    ap.add_argument("--arms", default="baseline,racing",
                    help="comma list of baseline, racing, motifs, racing_motifs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs = [(arm, s, args.budget, args.space) for s in range(args.first_seed, args.first_seed + args.pairs)
            for arm in args.arms.split(",")]
    with ProcessPoolExecutor(args.workers) as ex:
        for res in ex.map(_job, jobs):
            path = os.path.join(args.out, f"{res['arm']}_s{res['seed']}.json")
            with open(path, "w") as f:
                json.dump(res, f, indent=1)
            print(f"{res['arm']:13s} seed {res['seed']:2d}: {res['generations']:3d} gens, "
                  f"{res['circuits_scored']:3d} circuits, HV run {res['hv_run']:.3f}, "
                  f"re-scored {res['hv_rescored']:.3f}  ({res['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
