<details>
<summary>September 14, 2026</summary>

## Weekly Summary

### General Meeting Notes
* Got feedback on our subteam's initial proposal. Four open threads came out of it: how we design our evaluation, dimensionality versus anchoring to a fixed setup, RAG-guided evolution, and anchoring our work to the source papers (EXAQC and LCES).

## Individual Work
I went through the LLM-GE codebase end to end ([`run_improved.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/run_improved.py), [`src/llm_mutation.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/llm_mutation.py), the QuantumVQC seed in [`sota/QuantumVQC/network.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/sota/QuantumVQC/network.py)) to see where a search-side change could fit. A few ideas I considered:
* **Top-k scored examples** in the prompt (like OPRO / FunSearch). Dropped because it overlaps with the MAP-Elites and EoT style work.
* **A hypothesis ledger** where the LLM keeps track of design rules. Interesting, but hard to evaluate objectively.
* **Compiler-in-the-loop** simplification of circuits. Kept as a later extension.
* **Racing**, from algorithm configuration (Hoeffding races, F-Race, irace): only spend extra training on circuits whose ranking is still uncertain.
* **A motif library**: collect circuit patterns that worked and offer them in later prompts.

I chose racing and the motif library. Racing targets a real cost in our pipeline: every circuit is trained 10 times from random starting angles and averaged, even when it is clearly worse than its parent. The motif library gives the search a memory across the population, which none of the per-prompt methods do.

### References
* LLM-GE, the framework we build on: Morris, Jurado, Zutty, [LLM Guided Evolution: The Automation of Models Advancing Models](https://arxiv.org/abs/2403.11446) (GECCO 2024).
* EXAQC, the source paper for our seeds: [Investigating Quantum Circuit Designs Using Neuro-Evolution](https://arxiv.org/abs/2602.03840).
* Top-k examples in prompts: [OPRO, Large Language Models as Optimizers](https://arxiv.org/abs/2309.03409) and [FunSearch](https://doi.org/10.1038/s41586-023-06924-6) (Nature 2024).
* Racing for algorithm configuration: [irace, iterated racing](https://mlopez-ibanez.github.io/irace/) (López-Ibáñez et al., [Operations Research Perspectives 2016](https://doi.org/10.1016/j.orp.2016.09.002)), which builds on Hoeffding races (Maron and Moore, NeurIPS 1993) and F-Race (Birattari et al., GECCO 2002).
* MAP-Elites, which Deshna is using: [Illuminating search spaces by mapping elites](https://arxiv.org/abs/1504.04909).

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Run full LCES sweep (1–20 qubits, 10 seeds) on PACE | Completed | September 7, 2026 | September 14, 2026 | September 14, 2026 |
| Read `run_improved.py`, `llm_mutation.py` and the QuantumVQC seed end to end | Completed | September 7, 2026 | September 14, 2026 | September 14, 2026 |
| Shortlist search-side ideas and check each for overlap with teammates' features | Completed | September 7, 2026 | September 14, 2026 | September 14, 2026 |
| Choose individual contribution (racing + motif library) | Completed | September 14, 2026 | September 14, 2026 | September 14, 2026 |
| Read the irace / F-Race papers and decide the racing rule (which circuits get more starts) | Not Started | September 14, 2026 | September 21, 2026 | --- |
| Switch the seed circuit from Wine (8 qubits) to Iris (4 qubits) | Not Started | September 14, 2026 | September 21, 2026 | --- |
| Implement racing in `run_improved.py` behind a flag | Not Started | September 14, 2026 | September 28, 2026 | --- |
| Prepare project proposal | Started | August 31, 2026 | October 16, 2026 | --- |

</details>

<details>
<summary>September 21, 2026</summary>

## Weekly Summary

### General Meeting Notes
* To understand what RAG actually adds, we should try different literature in what it retrieves.
* Do one-off tests with evolution to see if we can force out the behavior we want before building a full feature around it.
* Show the code being evolved in subteam reports, and test direct queries to see if the LLM can generate valid Qiskit code at all.
* The LLM might not be changing the circuit deliberately, so we should look into the circuits it produces and why.
* Use the source paper's local optimization for the weights, and check training and validation error curves to make sure training works and isn't running longer than needed.

### Subteam Meeting Notes
* Aadharsh shared his multi-generation LLM-GE branch for Breast Cancer as a template the rest of us can adapt to our datasets.
* Rishi got the first multi-generation Iris output (run 5872577). Only 2 of 4 front circuits were real architecture changes, which lines up with the question of whether the LLM is actually changing the circuit.

## Individual Work
**Iris switch** ([`ef5c1f3`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/ef5c1f3)): Iris only has 4 features, so the old 8-component PCA in the seed would fail. I changed the seed to one qubit per feature and updated the prompt templates, the constant rules and the critic prompt to describe Iris on 4 qubits.

```python
from sklearn.datasets import load_iris

N_QUBITS = 4               # one qubit per Iris feature
N_CLASSES = 3
READOUT = [0, 1]           # two readout qubits represent the three classes

def load_data():
    """Iris (150 samples, 4 features, 3 classes) -> 90 train / 30 val / 30 test."""
    X, y = load_iris(return_X_y=True)
    ...
    reducer = PCA(n_components=N_QUBITS, random_state=SEED).fit(X_tr)
```

Seed check on Iris, 3 training starts: **72.2% mean validation accuracy, 28 gates**, with the per-start accuracies at 70.0%, 66.7% and 80.0%. That spread from the starting angles alone is what made racing worth doing.

**Setup work:**
* Put the code under git and made two branches on [my fork](https://github.com/eshaandixit/llm-guided-evolution-fork): `quantum-iris` (Iris switch, fixes, racing) and `motif-library` (everything plus the library).
* Found that `src/cfg/constants.py` had been flattened into a text file instead of a symlink, so every config import was failing. Restored it ([`bc6cec3`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/bc6cec3)).
* Made the mutation job receive its prompt type (`--mutation_type`), so anything I add to prompts can skip EoT prompts ([`f37cab6`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/f37cab6), [`run_improved.py` line 226](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/run_improved.py#L226)).
* The original Wine seed is kept as its own commit ([`e7102a5`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/e7102a5)) so the Iris diff is easy to read.

### Issues and Solutions
| Issue | Cause | Solution |
|----|----|----|
| Seed crashed on Iris | 8-component PCA on a 4-feature dataset | One qubit per feature, `N_QUBITS = 4` ([`network.py` line 60](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/sota/QuantumVQC/network.py#L60)) |
| Every `from src.cfg import constants` failed | `constants.py` had been committed as a text file holding the symlink's path | Restored the symlink to `constants_Mujoco.py` ([`bc6cec3`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/bc6cec3)) |

### How to Reproduce
```bash
git clone https://github.com/eshaandixit/llm-guided-evolution-fork.git && cd llm-guided-evolution-fork
git checkout quantum-iris
python sota/QuantumVQC/network.py   # seed check: 3 starts, prints per-start accuracy and gate count
```

### References
* [scikit-learn `load_iris`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html), the dataset loader used by the seed.
* [Qiskit SDK documentation](https://docs.quantum.ibm.com/api/qiskit), for the circuit API the seed uses.

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Prepare project proposal | Started | August 31, 2026 | October 16, 2026 | --- |
| Switch the seed from Wine to Iris (data loader, `N_QUBITS`, readout) | Completed | September 14, 2026 | September 21, 2026 | September 21, 2026 |
| Update prompt templates, constant rules and critic prompt for Iris | Completed | September 14, 2026 | September 21, 2026 | September 21, 2026 |
| Restore `src/cfg/constants.py` symlink | Completed | September 21, 2026 | September 21, 2026 | September 21, 2026 |
| Pass `--mutation_type` to the mutation job | Completed | September 21, 2026 | September 21, 2026 | September 21, 2026 |
| Write `src/racing.py`: per-circuit mean/SE and the uncertain-rank rule | Started | September 14, 2026 | September 28, 2026 | --- |
| Hook racing into `run_improved.py` (extra starts, merging results) | Not Started | September 21, 2026 | September 28, 2026 | --- |
| Write a no-LLM racing check that runs on PACE | Not Started | September 21, 2026 | September 28, 2026 | --- |

</details>

<details>
<summary>September 28, 2026</summary>

## Weekly Summary

### General Meeting Notes
* We need to verify that our Pareto metrics are valid objective functions. Several teams already had individuals "beating" the paper, which more likely means the metrics are off than that we won.
* Consider VLMs for circuit evolution, since there were a lot of invalid individuals.
* No meeting next week because of Fall Break, so tasks span two weeks.

### Subteam Meeting Notes
* Split the Fall Break work so everyone runs their own dataset through LLM-GE and we have per-dataset baselines before proposals: Seeds for Deshna, Iris for Rishi, Wine for Parth and Breast Cancer for Aadharsh.
* Rishi found an off-by-one in `src/llm_crossover.py` that broke every crossover child in his runs. Aadharsh fixed it along with an `update_ancestry` KeyError on his branch.
* Agreed to move to multi-start averaging for obj1 after Rishi's restart results.

## Individual Work
**Racing** ([`e35cb6d`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/e35cb6d); [`src/racing.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/racing.py), switched on with `LLMGE_RACING=1`, [settings](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/cfg/constants_Mujoco.py#L140-L147)):
* Each child is trained 3 times instead of 10.
* After a generation, I estimate each circuit's error and standard error and check whether its Pareto rank would change between an optimistic (−2 SE) and a pessimistic (+2 SE) estimate. Gate count is exact, so only error is uncertain.
* Uncertain circuits get 3 more starts, up to 10. Extra starts continue the seed sequence (start *k* always uses seed + *k*), so nothing is repeated.

```python
def uncertain_genes(stats, z=2.0, max_rank=1, max_starts=10):
    ...
    for i, g in enumerate(genes):
        mean, sd, n, _ = stats[g]
        if n >= max_starts:
            continue
        se = max(sd, floor_sd) / math.sqrt(n)
        best = _rank_of(i, points, mean - z * se)
        worst = _rank_of(i, points, mean + z * se)
        if best != worst and best <= max_rank:
            out.append(g)
```

The racing loop is [`race_population()` in `run_improved.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/run_improved.py#L709), which calls [`uncertain_genes()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/racing.py#L105) after each generation and submits extra starts with [`submit_extra_starts()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/run_improved.py#L678); [`merge_starts()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/racing.py#L138) folds them into the circuit's score. Unit tests: [`tests/test_racing.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/tests/test_racing.py).

To check the merge logic, I ran the seed with 2 starts and then 1 extra start separately. The merged result matched a single 3-start run exactly (error 0.2778).

**Racing check on PACE** ([`2d0d51e`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/2d0d51e), [`tools/racing_smoke.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/tools/racing_smoke.py)): six hand-edited variants of the seed, no LLM involved, real Slurm jobs:

| Variant | Gates | Starts | Error Before | Error After |
|----|----|----|----|----|
| three_layers | 40 | 10 | 0.2222 | 0.2300 |
| one_layer | 16 | 3 | 0.2333 | 0.2333 |
| seed | 28 | 10 | 0.3333 | 0.2967 |
| linear_chain | 26 | 9 | 0.2444 | 0.3074 |
| cz_ring | 28 | 10 | 0.3222 | 0.3367 |
| one_layer_cz | 16 | 3 | 0.7889 | 0.7889 |

* 45 training starts instead of 60, and the clearly worse variant stopped at 3.
* `linear_chain` looked like the 2nd best after 3 starts but was really the luckiest; after 9 starts it fell behind the seed. This is exactly the kind of mis-ranking racing is meant to catch.

### How to Reproduce
```bash
pytest tests/test_racing.py                       # merge logic and the uncertain-rank rule
python tools/racing_smoke.py                      # 6 hand-made variants, real Slurm jobs, no LLM
LLMGE_RACING=1 LLMGE_RACING_Z=2.0 python run_improved.py ...   # racing in a normal run
```
| Setting | Default | Meaning |
|----|----|----|
| `LLMGE_RACING_INITIAL_STARTS` | 3 | starts every child gets |
| `LLMGE_RACING_STEP` | 3 | starts added per round |
| `LLMGE_RACING_MAX_STARTS` | 10 | cap per circuit |
| `LLMGE_RACING_Z` | 2.0 | standard errors either way |
| `LLMGE_RACING_MAX_RANK` | 1 | only race circuits that could reach this Pareto rank |

### References
* Racing rule adapted from [irace](https://mlopez-ibanez.github.io/irace/) and F-Race: stop spending evaluations on candidates that are clearly out of contention.
* Pareto ranks use non-dominated sorting from NSGA-II: Deb et al., [A fast and elitist multiobjective genetic algorithm: NSGA-II](https://doi.org/10.1109/4235.996017) (IEEE TEC 2002).

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Prepare project proposal | Started | August 31, 2026 | October 16, 2026 | --- |
| Write `src/racing.py` (`summarize`, `uncertain_genes`, `merge_starts`) | Completed | September 14, 2026 | September 28, 2026 | September 28, 2026 |
| Hook racing into `run_improved.py` (`race_population`, `submit_extra_starts`) | Completed | September 21, 2026 | September 28, 2026 | September 28, 2026 |
| Unit tests for racing (`tests/test_racing.py`) | Completed | September 21, 2026 | September 28, 2026 | September 28, 2026 |
| Run `tools/racing_smoke.py` on PACE and check the mis-ranking case | Completed | September 21, 2026 | September 28, 2026 | September 28, 2026 |
| Write `tools/racing_full_run.sh` for a short evolution with racing on | Not Started | September 28, 2026 | October 5, 2026 | --- |
| Run a short evolution with racing and inspect every accepted mutation | Not Started | September 28, 2026 | October 5, 2026 | --- |

</details>

<details>
<summary>October 5, 2026</summary>

## Weekly Summary

### General Meeting Notes
* No meeting this week due to Fall Break.
* Aaron sent feedback to the team: a quantum circuit gives a distribution over outputs, not one answer. We should visualize that distribution for one validation sample with the seed and build it into our metrics. A sample can count as correct by the probability of the right answer (soft) or when the right answer is the most likely (hard), so we should record more than one metric and check how the literature evaluates circuits.

### Subteam Meeting Notes
* No subteam meeting over Fall Break; we kept up in the group chat.
* Rishi and Aadharsh shared their two pipeline fixes (the crossover off-by-one in `src/llm_crossover.py` and the `update_ancestry` KeyError in `run_improved.py`) so everyone could pull them in.
* Rishi flagged bad GPUs on coe-gpu that kill LLM jobs within seconds ("CUDA-capable device(s) is/are busy or unavailable").
* Aadharsh moved to dynamic RAG, with retrieval inside each LLM job, and to a weighted gate count.

## Individual Work
**Problem 1: whole-program replies.** The first run (launched with [`tools/racing_full_run.sh`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/7c385db)) made almost no valid children: only **3 of 48** mutations were accepted. Llama 3.3 kept rewriting the entire program (redefining `load_data`, `N_QUBITS = 4`, `main`) instead of the one block it was given, so the mutation job rejected it. I wrote [`src/block_fit.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/block_fit.py) ([`fit_to_block()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/block_fit.py#L138)) to cut the reply down to the requested block ([`0355f8b`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/0355f8b), [`6e9037a`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/6e9037a), [`d889cf1`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/d889cf1)):
* drops anything that redefines code from elsewhere in the file
* restores settings the block owns, like `N_LAYERS = 2`, if the reply dropped them
* salvages replies cut off by the token limit, and drops demo code and Qiskit 0.x imports (`from qiskit import execute`) that crash on import
* rejects replies that rename the block's function (e.g. `readout_probabilities`), via [`missing_functions()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/block_fit.py#L210)
* unit tests: [`tests/test_block_fit.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/tests/test_block_fit.py)

Replaying the 40 rejected replies from the first runs, 22 became valid circuits. On the next run, **13 of 16** mutations were accepted.

**Problem 2: scores depended on the node.** A run's 13 "different" children were actually one program, but their scores differed. Every job on an Intel node gave one set of accuracies and every job on an AMD node gave another:

| Node | Seed 43 | Seed 44 |
|----|----|----|
| Intel Xeon Gold 6226 | 66.7% | 63.3% |
| AMD EPYC 7513 | 70.0% | 73.3% |
| Intel, AVX2 pinned | 70.0% | 73.3% |

numpy and OpenBLAS use AVX-512 on the Intel nodes, and COBYLA amplifies the rounding differences into different trained angles. Pinning both to AVX2 before numpy is imported made the two node types agree exactly ([`95aee92`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/95aee92), [`network.py` lines 37–42](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/sota/QuantumVQC/network.py#L37-L42)):

```python
os.environ.setdefault("NPY_DISABLE_CPU_FEATURES",
                      "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
```

### Issues and Solutions
| Issue | How I found it | Solution |
|----|----|----|
| Only 3 of 48 mutations accepted | Read every rejected reply: Llama rewrote the whole file | `block_fit.fit_to_block()` keeps only the requested block ([`0355f8b`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/0355f8b)) |
| Replies cut off at the token limit or importing Qiskit 0.x | Replayed the 40 rejected replies | Salvage truncated code, drop imports that fail ([`6e9037a`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/6e9037a)) |
| Children that renamed the block's function crashed later | Traced `NameError`s in evaluation logs | Reject them up front ([`d889cf1`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/d889cf1)) |
| Same program scored differently | Grouped scores by node CPU from Slurm logs | AVX2 pin in the seed header ([`95aee92`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/95aee92)) |

### How to Reproduce
```bash
pytest tests/test_block_fit.py
# Intel vs AMD check: run the seed with seeds 43 and 44 on each node type
srun -C intel python sota/QuantumVQC/network.py
srun -C amd   python sota/QuantumVQC/network.py
```

### References
* [NumPy CPU dispatch options](https://numpy.org/doc/stable/reference/simd/build-options.html) (`NPY_DISABLE_CPU_FEATURES`).
* [OpenBLAS usage](https://github.com/OpenMathLib/OpenBLAS/blob/develop/USAGE.md) (`OPENBLAS_CORETYPE`).
* [SciPy COBYLA](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-cobyla.html), the optimizer that amplifies the rounding differences.

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Prepare project proposal | Started | August 31, 2026 | October 16, 2026 | --- |
| Run short evolution with racing (`tools/racing_full_run.sh`) | Completed | September 28, 2026 | October 5, 2026 | October 5, 2026 |
| Write `src/block_fit.py` to trim whole-program replies | Completed | October 5, 2026 | October 5, 2026 | October 5, 2026 |
| Replay the 40 rejected replies through `block_fit` (22 recovered) | Completed | October 5, 2026 | October 5, 2026 | October 5, 2026 |
| Reject children missing their block's functions | Completed | October 5, 2026 | October 5, 2026 | October 5, 2026 |
| Find and fix the Intel/AMD score mismatch (AVX2 pin) | Completed | October 5, 2026 | October 5, 2026 | October 5, 2026 |
| Find out why 13 "different" children score alike | Started | October 5, 2026 | October 12, 2026 | --- |
| Write `src/motif_library.py`: evidence, scoring, crediting, pruning | Started | September 14, 2026 | October 12, 2026 | --- |

</details>

<details>
<summary>October 12, 2026</summary>

## Weekly Summary

### General Meeting Notes
Each member presented a report and got feedback:
* Rishi (Iris) retrained the seed and front circuits 20 times each and found that some wins were lucky random starts. Every circuit now trains from the same 10 starts and is scored on the average, which cut the variance from ±6.2 to ±2.0 points. Feedback: use Gemma instead of Qwen, feed back to the LLM what it did wrong, and make mean performance and variance two separate objectives.
* Deshna (Seeds) ran a baseline of 1,409 circuits, 565 valid, with 93 beating the seed on both objectives. A single-class 16-gate circuit made the front just for being small, and crossover children were only 11.5% valid versus about 50% for mutations. Feedback: add multi-trial evaluation and consider a weighted gate count.
* Aadharsh (Breast Cancer) compared RAG and no-RAG over 40 generations. RAG found 8 Pareto circuits versus 4, with similar hypervolume, and about 40% of circuits failed from hallucinated imports and APIs. Feedback: different initial seeds make RAG versus no-RAG an unfair comparison.
* Team-wide: keep baselines the same across everyone so results can be compared. Proposals are due Friday, October 16.

### Subteam Meeting Notes
* Locked in who owns which feature for the proposals so nothing overlaps in the merged run: Aadharsh RAG, Rishi VLM feedback, Parth the critic model, Deshna MAP-Elites parent selection, and me execution time (racing) and the pattern (motif) library.
* Deshna and I checked that MAP-Elites and my motif library don't overlap. My library learns from good edits, while MAP-Elites changes which circuits get to be parents, so the two can stack.
* Deshna's fingerprint analysis found that 78–82% of live circuits duplicate another circuit, and that the repo's `remove_duplicates` only compares gene IDs. That matches the duplicate children I found in my own runs.
* Everyone submitted their research proposals on October 16.

## Individual Work
**No-op mutations** ([`5e7662e`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/5e7662e)): Looking at the accepted mutations from the last run, **16 of 19 changed nothing that runs**. The LLM kept the block's real function the same and added an unused helper next to it (usually a `TwoLocal` "variational block" that nothing called). Now:
* unused new functions are dropped from the reply
* if every definition in the block is unchanged ([`is_noop()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/block_fit.py#L247)), the mutation job asks the LLM again (up to 2 times, `LLMGE_NOOP_RETRIES`), naming the function it needs to change ([`llm_mutation.py` lines 162–198](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/llm_mutation.py#L162-L198))
* if it still changes nothing, the mutation is rejected before an evaluation is spent on it

**Duplicate removal** (`LLMGE_DEDUPE=1`; [`d13a3a4`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/d13a3a4), [`2137758`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/2137758); [`fingerprint()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/racing.py#L211) and [`group_duplicates()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/racing.py#L232)): two genes count as the same program when they build the same compiled circuit (saved QASM) and their readout and training code match. Racing trains each program once and copies the result to its duplicates, and selection keeps one per group. On the earlier run's files, all 13 "different" children were correctly grouped into one program.

**Motif library** (`LLMGE_MOTIFS=1`, [`db53c03`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/db53c03) on branch [`motif-library`](https://github.com/eshaandixit/llm-guided-evolution-fork/tree/motif-library), [`src/motif_library.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/src/motif_library.py)):
* Every 2 generations ([`update_motif_library()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/run_improved.py#L802)), collects blocks ([`gather_evidence()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/src/motif_library.py#L106)) that differ from the seed and appear in Pareto-front circuits, or that were written by mutations that improved on their parent.
* Weights each parent-to-child score change by how many training starts measured it ([`score_candidates()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/src/motif_library.py#L162)).
* Checks each motif by building it into the seed ([`validate()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/src/motif_library.py#L253)), has the LLM name it, and offers up to 3 ([`select_for_block()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/src/motif_library.py#L349)) in normal (non-EoT) prompts for the block being edited.
* Tracks whether children used the motifs they were shown ([`credit()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/src/motif_library.py#L202)) and drops motifs whose users did worse ([`prune()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/src/motif_library.py#L239)).

40 unit tests pass across racing, block trimming and the motif library ([`tests/test_racing.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/tests/test_racing.py), [`tests/test_block_fit.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/tests/test_block_fit.py), [`tests/test_motif_library.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/tests/test_motif_library.py)).

### Issues and Solutions
| Issue | Solution |
|----|----|
| 16 of 19 accepted mutations changed nothing that runs | Drop unused new functions; re-ask the LLM, then reject before evaluation ([`5e7662e`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/5e7662e)) |
| Identical programs raced against each other | Group by compiled QASM + readout/training code, race each group once ([`d13a3a4`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/d13a3a4), [`2137758`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/2137758)) |
| Repo's `remove_duplicates` only compares gene IDs | Behavior-based grouping above; selection keeps one per group |

### How to Reproduce
```bash
pytest tests/                                     # on quantum-iris
git checkout motif-library && pytest tests/test_motif_library.py
LLMGE_DEDUPE=1 LLMGE_RACING=1 LLMGE_MOTIFS=1 python run_improved.py ...   # all three on
```

### References
* MAP-Elites (Deshna's feature, checked for overlap with the library): [Mouret and Clune 2015](https://arxiv.org/abs/1504.04909).
* [Qiskit QASM export](https://docs.quantum.ibm.com/api/qiskit/qasm2), used to fingerprint compiled circuits.

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Prepare project proposal | Completed | August 31, 2026 | October 16, 2026 | October 16, 2026 |
| Explain the 13 duplicate children (one program) | Completed | October 5, 2026 | October 12, 2026 | October 12, 2026 |
| Re-ask the LLM on no-op mutations (`is_noop`, `LLMGE_NOOP_RETRIES`) | Completed | October 12, 2026 | October 12, 2026 | October 12, 2026 |
| Behavior-based duplicate removal (`LLMGE_DEDUPE`) | Completed | October 12, 2026 | October 12, 2026 | October 12, 2026 |
| Motif library: evidence, scoring, validation, naming, crediting, pruning | Completed | September 14, 2026 | October 12, 2026 | October 12, 2026 |
| Unit tests for all three (40 passing) | Completed | October 12, 2026 | October 12, 2026 | October 12, 2026 |
| Check overlap between the motif library and MAP-Elites with Deshna | Completed | October 12, 2026 | October 12, 2026 | October 12, 2026 |
| Experiment launcher `tools/racing_experiment.sh` (arms share one LLM server) | Not Started | October 12, 2026 | October 19, 2026 | --- |
| Re-scoring tool `tools/rescore_front.py` (30 fresh starts) | Not Started | October 12, 2026 | October 19, 2026 | --- |
| Analysis tool `tools/racing_analysis.py` (hypervolume vs training starts) | Not Started | October 12, 2026 | October 19, 2026 | --- |
| Run racing pilot (1 run per arm) | Not Started | October 12, 2026 | October 19, 2026 | --- |

</details>

<details>
<summary>October 19, 2026</summary>

## Weekly Summary

### General Meeting Notes
* The midterm presentation is Monday, October 26, and it covers our merged run, with everyone's features in one evolutionary run, rather than individual results.
* What to include: the Qiskit code next to the circuits it builds, a clear introduction to the problem, and an explanation of how we train and evaluate circuits, since that works differently from a normal ML problem. This should also help new members follow along.
* Feedback to Deshna: revisit the EoT prompts later, since a quantum-specific EoT on top of MAP-Elites would be interesting.
* Feedback to Aadharsh: his runs failing and resuming around generation 25 are most likely LLM server timeouts rather than a structural bug. On his current front no-RAG still dominates RAG, but the hypervolume trend looks promising.

### Subteam Meeting Notes
* Talked through merging everyone's features into one run before the midterm. Each feature stays behind its own flag and is off by default, so the merged run can turn them all on without breaking anyone's individual runs. Mine are `LLMGE_RACING`, `LLMGE_DEDUPE` and `LLMGE_MOTIFS`.
* The shared files most likely to conflict are `run_improved.py`, `src/cfg/constants_quantum_vqc.py` and the fixed header in `network.py`. Since each of us has a different seed, header changes like my AVX2 pin need to be copied into every dataset's seed.
* Deshna also measured the LLM server as the main bottleneck: about 17–19 minutes per generation, and 422 requests averaging 113 seconds in one 8-hour server job. That matches what I found in my full-run attempt. She also found a bad GPU node (atl1-1-03-014-16-0) to exclude when submitting.

## Individual Work
**Experiment tooling:**
* [`tools/racing_experiment.sh`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/tools/racing_experiment.sh) ([`436c162`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/436c162), [`6b237e6`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/6b237e6)): launches any set of arms (control, racing, motifs) against one shared LLM server and cancels the server when every run ends.
* Each run logs training starts used, the population and the Pareto front every generation (`progress.jsonl`).
* [`tools/rescore_front.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/tools/rescore_front.py): re-trains every final front circuit with 30 fresh starts on unused seeds.
* [`tools/racing_analysis.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/tools/racing_analysis.py) ([`d5203ee`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/d5203ee); tests in [`tests/test_racing_analysis.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/tests/test_racing_analysis.py)): hypervolume against training starts, comparison at equal compute, and how far reported errors were from re-scored ones.

**Pilot (one run per arm, code at [`436c162`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/436c162), settings in `experiments/pilot/config.txt`):**

| Arm | Generations | Training Starts | Best Circuit (re-scored) | Hypervolume @ 550 starts (re-scored) |
|----|----|----|----|----|
| Control (10 starts per circuit) | 4 | 550 | 28 gates, error 0.297 (the seed) | 19.69 |
| Racing | 12 | 508 | 24 gates, error 0.177 | 26.35 |

<img width="800" alt="Pilot hypervolume vs training starts" src="[upload experiments/pilot/hypervolume.png]" />
<img width="800" alt="Seed circuit vs racing's 24-gate circuit" src="[upload experiments/pilot/circuits.png]" />

**Findings:**
* Racing found the 24-gate circuit after only **129 training starts**. It uses CNOTs on qubit pairs 0–1 and 2–3 instead of a ring of four, and reached 81.8% test accuracy over 30 fresh starts. The control never improved on the seed.
* The 24-gate circuit was never raced because it has the fewest gates (its rank was certain at 3 starts). Its 3-start error of 0.167 was slightly optimistic but held up at 0.177 after re-scoring.
* Both arms took about 10 minutes per generation. Wall time is dominated by the LLM and queueing, not training, so racing saves compute rather than time per generation.
* This is still only one run per arm, so it's a pilot, not a result.

**Full racing experiment (first attempt):** 3 control runs (8 generations) and 3 racing runs (up to the control's compute), all sharing one LLM server. Every job hit PACE's **8-hour limit** after only 2–5 generations. Nothing crashed, but generations took **60–156 minutes** instead of the ~10 from the pilot.

The bottleneck was the single LLM server:
* 327 mutation jobs; with the new no-op retries, 170 needed 2 attempts and 112 needed 3, so roughly 720 LLM requests in total
* batches of 8 requests took 80–290 seconds each, with 17–36 requests waiting in the queue
* the pilot only had 2 runs and no retries, so this was about 3x the runs and up to 3x the requests per run

**Fix for the rerun:**
* fewer runs per server (2–4 instead of 6)
* cap retries at 1 (`LLMGE_NOOP_RETRIES=1`, [setting](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/cfg/constants_Mujoco.py#L150))
* a second LLM server if our GPU allocation allows it

### How to Reproduce
```bash
RUNS=1 CONTROL_GENS=4 bash tools/racing_experiment.sh pilot      # pilot, one run per arm
ARMS="racing" RUNS=2 bash tools/racing_experiment.sh more         # any subset of arms
python tools/rescore_front.py experiments/pilot                   # 30 fresh starts per front circuit
python tools/racing_analysis.py experiments/pilot                 # hypervolume.png, analysis.json
```
Full settings and outputs are documented in [`docs/racing_and_motifs.md`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/docs/racing_and_motifs.md) ([`4496d9d`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/4496d9d)); the motifs arm was added in [`b08efb4`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/b08efb4).

### References
* Hypervolume indicator: Zitzler and Thiele, [Multiobjective evolutionary algorithms: a comparative case study and the strength Pareto approach](https://doi.org/10.1109/4235.797969) (IEEE TEC 1999).

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Experiment launcher, re-scoring and analysis tools | Completed | October 12, 2026 | October 19, 2026 | October 19, 2026 |
| Document settings and outputs in `docs/racing_and_motifs.md` | Completed | October 12, 2026 | October 19, 2026 | October 19, 2026 |
| Run racing pilot (1 run per arm) and re-score both fronts | Completed | October 12, 2026 | October 19, 2026 | October 19, 2026 |
| Draw the pilot's 24-gate circuit next to the seed | Completed | October 19, 2026 | October 19, 2026 | October 19, 2026 |
| Cap no-op retries and split runs across servers for reruns | Not Started | October 19, 2026 | October 26, 2026 | --- |
| Run full racing experiment (3 runs per arm) | Started | October 19, 2026 | November 2, 2026 | --- |
| Run first motif library experiment | Not Started | October 19, 2026 | November 2, 2026 | --- |
| Prepare midterm slides: racing, motif library, pilot results | Started | October 19, 2026 | October 26, 2026 | --- |
| Merge racing, dedup and motif flags into the team run | Not Started | October 19, 2026 | October 26, 2026 | --- |
| Port header changes (AVX2 pin) into every dataset's seed | Not Started | October 19, 2026 | October 26, 2026 | --- |

</details>

<details>
<summary>October 26, 2026</summary>

## Weekly Summary

### General Meeting Notes
* This week was the VIP midterm presentations. I presented racing and the motif library as part of the Qiskit subteam's talk.
* Feedback on our subteam's presentation:
  * We need a way to account for variance, either by adding variance as an objective or by working further on racing and MAP-Elites. Both should also help with the duplicate problem.
  * Prioritize a merged run, with a clean way to turn each feature on and off. The run with everything off is the control experiment, and the run with everything on is the merged run.
  * Look into the cross-folding from Bootcamp 2.
* Feedback to other teams that applies to us:
  * Jailbreaking: NSGA-II is multi-objective, so use a metric like hypervolume that still means something when comparing different Pareto fronts. Also think about hidden variables that might be confounding results.
  * MuJoCo beat the XQC baseline on HalfCheetah (12,598 vs 12,528) within a 100k-step budget, and is ready to write a paper.
  * Object Detection evolved YOLO-11 and RT-DETR for drone tracking, cutting RT-DETR from 20 million to 7.8 million parameters.

### Subteam Meeting Notes
* Rishi launched the merged run (ASCII view + RAG + Deshna's MAP-Elites + dedup, run 6590841) on October 25.
* Aadharsh fixed the truncated RAG answers by stopping each LLM answer at its first closed code block and raising the output limit to 2,048 tokens. He also added a flag for every part of RAG, which is the pattern we'll use for every feature in the merged run.
* Since my features already sit behind `LLMGE_RACING`, `LLMGE_DEDUPE` and `LLMGE_MOTIFS`, they can be added to the merged run without changing anyone's defaults.

## Individual Work
**Midterm presentation:** I presented two sections:
* **Racing:** why a circuit's score depends on its random starting angles (the seed ranged from 66.7% to 80.0% across 3 starts), how racing decides who gets more training ([`uncertain_genes()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/racing.py#L105)), and the pilot result: hypervolume **26.35 vs 19.69** at 550 training starts, with racing finding a 24-gate circuit (81.8% test accuracy) after 129 starts while the control never improved on the seed.
* **Motif library:** the five steps (collect, check, name, offer, credit) and how it stacks with MAP-Elites.
* Slides and speaker notes: `slides/midterm_slides.pptx` and `slides/eshaan_talking_points.md`.

<img width="800" alt="Midterm racing slide: pilot hypervolume vs training starts" src="[upload experiments/pilot/hypervolume.png]" />

**Lighter LLM load for reruns:** the no-op retry cap is now a setting (`LLMGE_NOOP_RETRIES`, [line 150](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/src/cfg/constants_Mujoco.py#L150)), and the launcher can run any subset of arms ([`6b237e6`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/6b237e6)), so each LLM server can serve 2–4 runs instead of 6.

**Responding to the variance feedback:** racing is our direct answer to "account for variance": it measures each circuit's standard error and adds training only where noise could change the Pareto rank. But one pilot pair can't show that racing beats the control. The plan for the second half:
* a **controlled experiment** that isolates racing from LLM noise, with enough paired seeds for a real hypothesis test
* both arms at **equal training compute**, final fronts re-scored on fresh starts
* hypervolume as the metric, as suggested to the Jailbreaking team

### Issues and Solutions
| Issue | Solution |
|----|----|
| One pilot pair can't separate racing's effect from luck | Controlled experiment with 10 paired seeds per search space (built in the Nov 2 entry) |
| Too many runs per LLM server | Retry cap setting and subset-of-arms launcher ([`6b237e6`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/6b237e6)) |

### References
* Our midterm framing of variance follows the racing literature: [irace](https://mlopez-ibanez.github.io/irace/) ([López-Ibáñez et al. 2016](https://doi.org/10.1016/j.orp.2016.09.002)).
* Hypervolume as a Pareto-front metric: [Zitzler and Thiele 1999](https://doi.org/10.1109/4235.797969).

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Prepare midterm slides: racing, motif library, pilot results | Completed | October 19, 2026 | October 26, 2026 | October 26, 2026 |
| Present racing and motif library at the midterm | Completed | October 19, 2026 | October 26, 2026 | October 26, 2026 |
| Cap no-op retries and split runs across servers for reruns | Completed | October 19, 2026 | October 26, 2026 | October 26, 2026 |
| Run full racing experiment (3 runs per arm) | Replaced by the controlled experiment (10 pairs per space) | October 19, 2026 | November 2, 2026 | --- |
| Design the controlled racing experiment (equal compute, paired seeds, re-scoring) | Started | October 26, 2026 | November 2, 2026 | --- |
| Build the controlled experiment harness | Not Started | October 26, 2026 | November 2, 2026 | --- |
| Run first motif library experiment | Not Started | October 19, 2026 | November 30, 2026 | --- |
| Merge racing, dedup and motif flags into the team run | Started | October 19, 2026 | October 26, 2026 | --- |
| Port header changes (AVX2 pin) into every dataset's seed | Started | October 19, 2026 | October 26, 2026 | --- |

</details>

<details>
<summary>November 2, 2026</summary>

## Weekly Summary

### General Meeting Notes
* Short meeting with no major updates or new feedback for our team.

### Subteam Meeting Notes
* Rishi's merged run (ASCII + RAG + MAP-Elites + dedup, run 6590841) finished at generation 65. He found and fixed a bug where the dedup port's `# --OPTION--` text inside a string split the seed into an extra block.
* We're sending new members a guide to the four datasets so they can replicate our results on PACE.
* Jonathan and Naisha will work with Aadharsh on RAG.
* Aadharsh is taking over integration: merging his code with Rishi's and Deshna's, with a fine-grained on/off flag for each part, like he did for RAG. My `LLMGE_RACING`, `LLMGE_DEDUPE` and `LLMGE_MOTIFS` flags already follow that pattern.

## Individual Work
All of the controlled-experiment code, results and slides from November and December are in commit [`a1c6d6d`](https://github.com/eshaandixit/llm-guided-evolution-fork/commit/a1c6d6d).

**Controlled experiment harness** ([`tools/local_racing_experiment.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_racing_experiment.py)): the pilot was one run per arm, and each LLM run mixes racing's effect with LLM noise. To test racing on its own with many paired seeds, I built a harness where everything except the mutation operator is the real pipeline:
* training, scoring and data come straight from [`sota/QuantumVQC/network.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/sota/QuantumVQC/network.py) (each start is [`train_start()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_racing_experiment.py#L155)) (COBYLA, early stopping, start *k* uses seed 42 + *k*)
* mutations are random block edits (EXAQC-style) instead of LLM calls, so the only difference between arms is how many trainings each circuit gets
* NSGA-II selection ([DEAP `selNSGA2`](https://deap.readthedocs.io/en/master/api/tools.html), [`nsga2()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_racing_experiment.py#L317)), population 12, 12 children per generation, crossover probability 0.3, each mutation changes 1–2 blocks
* each circuit is a genome of 6 blocks ([`BLOCKS`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_racing_experiment.py#L40), built into Qiskit by [`build()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_racing_experiment.py#L106)): feature map, rotation, entangler, two-qubit gate, number of layers and a final rotation layer, giving **1,920 possible circuits**

```python
BLOCKS = {
    "fmap":   ["ry", "rx", "ry_rz", "h_rz"],
    "rot":    ["ry", "ry_rz", "rx_ry", "rx_ry_rz", "rz"],
    "ent":    ["ring", "linear", "pairs", "all", "none", "ring_rev"],
    "gate2":  ["cx", "cz"],
    "layers": [1, 2, 3, 4],
    "final":  [False, True],
}
SEED_GENOME = ("ry", "ry_rz", "ring", "cx", 2, False)
```

Seed check: the harness gives the seed exactly the same per-start accuracies as `network.py` (70.0%, 66.7%, 80.0%, 28 gates), so the scores are the pipeline's own.

### Issues and Solutions
| Issue | Solution |
|----|----|
| Racing's effect is mixed with LLM noise in full runs | Random block edits replace the LLM, so the arms differ only in how many trainings each circuit gets |
| Unused layer blocks could be "mutated" with no effect | [`active()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_racing_experiment.py#L81) excludes blocks for layers the circuit doesn't use |
| Need to trust that the harness scores like the pipeline | Seed check: identical per-start accuracies to `network.py` |

### How to Reproduce
```bash
pip install qiskit scikit-learn scipy deap matplotlib
python tools/local_racing_experiment.py --pairs 1 --budget 300 --space small --out /tmp/check   # quick check
```

### References
* Random block edits follow the mutation style of EXAQC: [Investigating Quantum Circuit Designs Using Neuro-Evolution](https://arxiv.org/abs/2602.03840).
* NSGA-II: [Deb et al. 2002](https://doi.org/10.1109/4235.996017); implementation from [DEAP](https://deap.readthedocs.io/en/master/api/tools.html).

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Build the controlled experiment harness (`tools/local_racing_experiment.py`) | Completed | October 26, 2026 | November 2, 2026 | November 2, 2026 |
| Check the harness gives the seed the same scores as `network.py` | Completed | October 26, 2026 | November 2, 2026 | November 2, 2026 |
| Fix the equal-compute budget (3,000 training starts) and re-scoring plan | Not Started | November 2, 2026 | November 9, 2026 | --- |
| Run 10 seed pairs in the small space (1,920 circuits) | Not Started | November 2, 2026 | November 9, 2026 | --- |
| Run first motif library experiment | Not Started | October 19, 2026 | November 30, 2026 | --- |
| Merge racing, dedup and motif flags into the team run | Started | October 19, 2026 | October 26, 2026 | --- |
| Port header changes (AVX2 pin) into every dataset's seed | Started | October 19, 2026 | October 26, 2026 | --- |

</details>

<details>
<summary>November 9, 2026</summary>

## Weekly Summary

### General Meeting Notes
* Rishi presented the merged run, its test results, why some circuits fix their own training start, and the marker bug.
* Feedback from Dr. Zutty: **start running real experiments** instead of comparing single runs.
  * Each trial is one full evolution run. Run several trials of a control arm and a test arm.
  * Use the statistics from the "Statistics for EMADE" lecture (`stats_for_emade.pptx`), which uses a Welch's t-test.
  * The graph he wants: time on the x-axis (generations or compute), a Pareto-front metric on the y-axis (we use hypervolume), each arm's mean and confidence interval, and the p-value over time.
  * Also collect the compute time per training and how many circuits join the Pareto front each generation.
  * When testing a specific operator rather than the whole run, an isolated experiment can work instead of full runs. This is the approach my controlled racing experiment takes.
* Plan: first baseline (everything off) vs everything on, then one feature at a time.

### Subteam Meeting Notes
* Meeting on November 14. Attendance: Aadharsh, Rishi, Deshna, Parth, Naisha, Jonathan, Santoshi.
* New members replicated the setup guide locally and got similar results. Next they need to run jobs on PACE by Monday.
* We want to start the t-tests Dr. Zutty suggested right away. Each person runs trials with their own feature's flags, plus a few runs with all flags on, so the results can be pooled for the t-tests.

## Individual Work
**Experiment design (equal compute):**
* Both arms start from the same generation 0 and stop after the same budget of **3,000 training starts**. The baseline trains every circuit 10 times; racing trains 3, then adds 3 at a time up to 10 while ±2 standard errors could change the circuit's Pareto rank.
* At the end ([`run_one()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_racing_experiment.py#L368)), every final front circuit is re-trained on **10 fresh starts** that neither arm saw (seeds offset by 1,000), so racing gets no credit for lucky 3-start estimates.
* Hypervolume ([`hypervolume()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_racing_experiment.py#L189)) uses the reference point (error 1.0, 100 gates), normalized to 0–1.
* Hypothesis test: one-sided paired t-test on re-scored hypervolume, one pair per seed, reject H₀ if p < 0.05. I also report a sign test and a 95% confidence interval.

**Runs:** 10 seed pairs (20 runs) in the small space. Each training start takes 0.13–0.35 seconds, so a full pair finishes in minutes.

**Analysis** ([`tools/local_racing_analysis.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_racing_analysis.py)): paired statistics, hypervolume at fixed training budgets (500, 1,000, … 3,000 starts), circuits scored, and the optimism check (re-scored error minus in-run error).

### How to Reproduce
```bash
python tools/local_racing_experiment.py --pairs 10 --budget 3000 --space small \
    --arms baseline,racing --workers 8 --out experiments/local_racing
python tools/local_racing_analysis.py experiments/local_racing    # analysis.json, hv_vs_starts.png, hv_pairs.png
```
Each run writes one JSON (`<arm>_s<seed>.json`) with per-generation starts, hypervolume and front, plus the re-scored front.

### References
* [SciPy `ttest_rel`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html) (paired t-test) and [`binomtest`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) (sign test).
* Hypervolume: [Zitzler and Thiele 1999](https://doi.org/10.1109/4235.797969).

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Fix the budget (3,000 starts), re-scoring (10 fresh starts) and hypervolume reference | Completed | November 2, 2026 | November 9, 2026 | November 9, 2026 |
| Write down H₀, H₁ and the decision rule before looking at results | Completed | November 2, 2026 | November 9, 2026 | November 9, 2026 |
| Run 10 seed pairs in the small space | Completed | November 2, 2026 | November 9, 2026 | November 9, 2026 |
| Write `tools/local_racing_analysis.py` (paired tests, fixed-budget checkpoints, optimism) | Completed | November 9, 2026 | November 9, 2026 | November 9, 2026 |
| Plot hypervolume vs training starts for all 20 runs | Not Started | November 9, 2026 | November 16, 2026 | --- |
| Interpret small-space results | Not Started | November 9, 2026 | November 16, 2026 | --- |
| Run first motif library experiment | Not Started | October 19, 2026 | November 30, 2026 | --- |
| Merge racing, dedup and motif flags into the team run | Started | October 19, 2026 | October 26, 2026 | --- |
| Port header changes (AVX2 pin) into every dataset's seed | Started | October 19, 2026 | October 26, 2026 | --- |

</details>

<details>
<summary>November 16, 2026</summary>

## Weekly Summary

### General Meeting Notes
* Dr. Zutty went over the "Statistics for EMADE" slides:
  * Run EMADE several times (e.g. 10) and compute the mean, variance and standard deviation.
  * Pick a significance level α before testing; 0.05 is common.
  * Use a one-tailed test when the hypothesis is that one mean is greater than the other, and a two-tailed test when showing two distributions differ.
  * Think about how many trials it would take for a result to be significant.
* Follow the graphs Aadharsh made for showing our results.
* Feedback to Aadharsh: his hypervolume plot and Welch p-value plot didn't line up, so his t-test code or setup needed checking.

### Subteam Meeting Notes
* Aadharsh switched to a one-sided Welch's t-test with Hedges' g for effect size. Merged vs no-RAG is significant.
* Rishi fixed his experiment so merged and baseline use the same seeds.
* Rishi moved the starting angles into the protected header, so every circuit trains from the same 10 sets of angles and every score can be replayed.
* For the final presentation runs: every circuit trains from the same protected starting angles, and every trial runs about 35 generations.

## Individual Work
**Small-space results (1,920 circuits, 10 pairs, 3,000 training starts each):**

| Metric | Baseline | Racing | Paired Result |
|----|----|----|----|
| Re-scored hypervolume | 0.745 | 0.748 | racing won 7 of 10 (1 tie), p = 0.28, 95% CI −0.009 to +0.015 |
| Circuits scored | 301 | 455 | **+51%**, racing won 10 of 10, p = 2×10⁻¹⁰ |
| Generations | 42 | 90 | |
| Training starts per circuit | 10 | 6.6 | |
| Hypervolume at 500 starts | 0.701 | 0.716 | racing won 8 of 10, p = 0.014 |

<img width="800" alt="Small space: hypervolume vs training starts" src="[upload experiments/local_racing/hv_vs_starts.png]" />

**Findings:**
* **Fail to reject H₀** at the end: both arms reach about the same final front.
* Racing gets there sooner. It was ahead in all 10 pairs at 300 starts (p = 0.001) and in 8 of 10 at 500 (p = 0.014); from 1,000 starts on the baseline catches up.
* Racing is not fooled by its own noisy estimates: re-scored errors came out slightly *better* than in-run errors for both arms (−0.003 baseline, −0.020 racing).
* Most accurate circuit: 44 gates, 90.3% validation and 83.0% test accuracy over the 10 fresh starts.

**Plot fix** ([`hv_at()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_racing_analysis.py)): the first version of the hypervolume curve counted zero before generation 0 finished, which inflated the area under the curve. Points before generation 0 are now left blank. With that fixed, area under the curve was not significant (p = 0.07), so I only report fixed-budget checkpoints.

**Next:** the small space can be searched almost exhaustively in 3,000 starts, so both arms are bound to converge. A bigger space should show whether racing's extra circuits matter more when the search can't cover everything.

### Issues and Solutions
| Issue | Solution |
|----|----|
| Curve counted 0 hypervolume before generation 0 finished, inflating area-under-curve | `hv_at()` returns NaN before generation 0; area-under-curve claim dropped (p = 0.07) |
| Small space is nearly exhausted in 3,000 starts | Build a much larger space (Nov 23) |

### How to Reproduce
Results: `experiments/local_racing/analysis.json`; figures: `experiments/local_racing/hv_vs_starts.png`, `hv_pairs.png`. Re-run the analysis with the command from the Nov 9 entry.

### References
* [SciPy `ttest_rel`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html), used for the paired test and confidence interval.

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Interpret small-space results (final, fixed-budget, circuits scored) | Completed | November 9, 2026 | November 16, 2026 | November 16, 2026 |
| Plot hypervolume vs training starts | Completed | November 9, 2026 | November 16, 2026 | November 16, 2026 |
| Fix the pre-generation-0 plotting bug and re-check area-under-curve | Completed | November 16, 2026 | November 16, 2026 | November 16, 2026 |
| Check re-scored vs in-run error (optimism) for both arms | Completed | November 16, 2026 | November 16, 2026 | November 16, 2026 |
| Design the big search space (per-layer blocks, re-upload) | Started | November 16, 2026 | November 23, 2026 | --- |
| Run 10 seed pairs in the big space | Not Started | November 16, 2026 | November 23, 2026 | --- |
| Run first motif library experiment | Not Started | October 19, 2026 | November 30, 2026 | --- |
| Merge racing, dedup and motif flags into the team run | Started | October 19, 2026 | October 26, 2026 | --- |
| Port header changes (AVX2 pin) into every dataset's seed | Started | October 19, 2026 | October 26, 2026 | --- |

</details>

<details>
<summary>November 23, 2026</summary>

## Weekly Summary

### General Meeting Notes
* Aadharsh's hypervolume plot, with lines joining each seed's baseline and all-on runs, got positive feedback.
* Rishi's t-test plot had the same problem as Aadharsh's from last week: all-on was significantly ahead from the very start.
* Consider running on other datasets and doing more analysis of the underlying data with the same statistical tests.
* We need to explain the evaluation process and give an exact number of seeds needed to account for variance.
* All runs need to be standardized, with everyone using the same seeds, so results can be aggregated.

### Subteam Meeting Notes
* No regular meeting this week due to Thanksgiving. Aadharsh shared Dr. Zutty's feedback with the team.
* Everyone should model their figures on Aadharsh's, where the same seed's runs in both arms are clearly linked. My paired racing figures already pair arms by seed and share generation 0.
* We need a standard number of seeds for every experiment. Aadharsh is running a study to set it, and everyone will adjust their runs to match.
* We'll focus on integration before the next experiments so everyone runs the same version of the code.

## Individual Work
**Big search space (~52 million circuits,** [`BLOCKS_BIG`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_racing_experiment.py#L54)**):** every layer now gets its own rotation and entangler block (`rot1`–`rot4`, `ent1`–`ent4`), plus an option to re-upload the features before each layer after the first. Blocks for layers that aren't used are skipped by mutation. The seed is the same circuit in both spaces and gets the same scores (70.0%, 66.7%, 80.0%, 28 gates).

```python
SEED_BIG = ("ry", "cx", 2, False, False) + ("ry_rz",) * 4 + ("ring",) * 4
#           fmap gate2 layers reupload final    rot1-4          ent1-4
```

**Racing vs baseline, big space (10 pairs, 3,000 training starts each):**

| Metric | Baseline | Racing | Paired Result |
|----|----|----|----|
| Re-scored hypervolume | 0.808 | 0.809 | racing won 5 of 10, p = 0.46, 95% CI −0.023 to +0.025 |
| Circuits scored | 306 | 419 | **+37%**, racing won 10 of 10, p = 2×10⁻⁶ |
| Generations | 28 | 41 | |
| Training starts per circuit | 10 | 7.3 | |
| Hypervolume at 1,000 starts | | | racing ahead in **9 of 10**, p = 0.003 |

**Findings:**
* **Fail to reject H₀** in the big space too: same final front.
* The early lead is stronger and lasts longer here: 9 of 10 pairs ahead at 1,000 starts, versus 7 of 10 in the small space. With more to explore, scoring 37% more circuits pays off for longer.
* Racing needs more starts per circuit here (7.3 vs 6.6), because more circuits are close to the front and stay uncertain.
* Re-scored errors again held up (−0.009 baseline, −0.027 racing).
* Best circuit at or below the seed's 28 gates: racing found a **20-gate** circuit at 95.3% validation accuracy.
* Caveat: I chose the 500 and 1,000 start checkpoints after seeing the curves, so the early-lead results are exploratory.

### How to Reproduce
```bash
python tools/local_racing_experiment.py --pairs 10 --budget 3000 --space big \
    --arms baseline,racing --workers 8 --out experiments/local_big
python tools/local_compare.py experiments/local_big
```
`--first-seed` resumes from a given seed if a batch is interrupted (e.g. `--first-seed 8 --pairs 3`).

### References
* Data re-uploading as a circuit option: see the team's RAG note [`docs/qiskit_rag/data_reuploading.md`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/d5203ee/docs/qiskit_rag/data_reuploading.md).

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Design the big search space (per-layer rotations/entanglers, re-upload) | Completed | November 16, 2026 | November 23, 2026 | November 23, 2026 |
| Check the seed scores the same in both spaces | Completed | November 16, 2026 | November 23, 2026 | November 23, 2026 |
| Run 10 seed pairs in the big space | Completed | November 16, 2026 | November 23, 2026 | November 23, 2026 |
| Write `tools/local_compare.py` for multi-arm comparisons | Completed | November 23, 2026 | November 23, 2026 | November 23, 2026 |
| Port the motif library's rules into the harness | Not Started | November 23, 2026 | November 30, 2026 | --- |
| Run motifs and racing + motifs arms (10 seeds each) | Not Started | October 19, 2026 | November 30, 2026 | --- |
| Merge racing, dedup and motif flags into the team run | Started | October 19, 2026 | October 26, 2026 | --- |
| Port header changes (AVX2 pin) into every dataset's seed | Started | October 19, 2026 | October 26, 2026 | --- |

</details>

<details>
<summary>November 30, 2026</summary>

## Weekly Summary

### General Meeting Notes
* Feedback on Aadharsh's seed study (3 training starts per circuit): ranking circuits is the right question, but it would be better to look at it in multiple dimensions, i.e. how many starts are needed to be confident about a circuit's rank on the Pareto front.
* We need to be able to explain every metric in the final presentation.

### Subteam Meeting Notes
* Aadharsh's seed study found that **3 training starts are enough to rank circuits** (5 starts order 98% of circuit pairs correctly), while the variance objective would need 16. This is the same number racing uses for its first round of training, and racing adds starts only where the Pareto rank is still in question, which is the multi-dimensional version Dr. Zutty described.
* The team's standard setup is now fixed: every run starts from the Iris seed (89% validation, 28 gates), evolves 35 generations, scores circuits on 10 trainings from the protected starting angles, pairs the two arms on the same generation 0, and compares hypervolume at the last generation with a one-sided Welch's t-test (α = 0.05).
* Aadharsh moved circuit scoring from GPUs to CPUs, since scoring doesn't use the GPU and the GPU queue was making circuits time out.
* Aadharsh and Rishi are pooling their baseline vs all-on pairs.

## Individual Work
**Motif library, controlled test:** I added two arms to the big-space experiment, motifs and racing + motifs, to test the library's selection rules separately from the LLM. The rules mirror [`src/motif_library.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/src/motif_library.py) and are implemented in the harness's [`mutate()` and `rebuild_library()`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_racing_experiment.py#L238-L316):
* a block counts as evidence if it appears in a circuit of Pareto rank ≤ 1, or if an edit that wrote it improved on its parent
* each parent-to-child change is weighted by n_parent·n_child / (n_parent + n_child), so edits measured with more starts count more
* motifs are rebuilt from generation 2, every 2 generations, at most 12 kept, up to 3 offered per block
* motifs whose users did worse (used ≥ 3 times, error up, gates not down) are dropped
* the LLM's decision to use an offered motif is replaced by a coin flip (50%)

**Results (big space, 10 pairs, re-scored hypervolume):**

| Arm | Hypervolume | Circuits Scored | vs Baseline |
|----|----|----|----|
| Baseline | 0.808 | 306 | — |
| Racing | 0.809 | 419 | won 5 of 10, p = 0.46 |
| Motifs | 0.786 | 306 | won 3 of 10, p = 0.92 |
| Racing + motifs | 0.799 | 400 | won 4 of 10, p = 0.71 |

<img width="800" alt="Four arms: hypervolume vs training starts" src="[upload slides/local_motifs_four_arms.png]" />

**Findings:**
* **Fail to reject H₀:** the selection rules alone don't improve the front. Adding motifs to racing didn't help either (5 of 10 vs racing, p = 0.78), although racing + motifs was still ahead of the baseline early (9 of 10 at 1,000 starts, p = 0.002).
* About half of all mutations took a motif (49% and 47%), as designed.
* Every library converged on the same top motif: **`layers=1` in all 10 seeds**, followed by `rot1=ry`, `final=True` and `fmap=rx`. One-layer circuits dominate the front on gate count, so copying motifs blindly pulled the search toward small circuits and it explored less.
* The motif arms did find the most accurate circuit of any arm: **96.7% validation accuracy at 22 gates** (baseline best: 96.0% at 24 gates).
* Takeaway: whether the library helps depends on the LLM using motifs selectively rather than always, which is what the Llama run will test.

### Issues and Solutions
| Issue | Solution / Next Step |
|----|----|
| Every library converged on `layers=1`, pulling the search toward small circuits | Rank motifs by accuracy evidence instead of front count, or cap gate-count-only motifs |
| The coin flip takes motifs blindly | The Llama run will test whether selective use helps |

### How to Reproduce
```bash
python tools/local_racing_experiment.py --pairs 10 --budget 3000 --space big \
    --arms motifs,racing_motifs --workers 8 --out experiments/local_big
python tools/local_compare.py experiments/local_big     # four-arm analysis.json
python tools/local_figures.py                           # slides/local_motifs_four_arms.png
```

### References
* Motif library design: [`src/motif_library.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/src/motif_library.py) and [`docs/racing_and_motifs.md`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/cb51da7/docs/racing_and_motifs.md).
* Related idea of reusing good program fragments: [FunSearch](https://doi.org/10.1038/s41586-023-06924-6).

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Port the motif library's rules into the harness | Completed | November 23, 2026 | November 30, 2026 | November 30, 2026 |
| Run motifs and racing + motifs arms (10 seeds each) | Completed | October 19, 2026 | November 30, 2026 | November 30, 2026 |
| Four-arm comparison and figure | Completed | November 30, 2026 | November 30, 2026 | November 30, 2026 |
| Count which motifs each library ended with | Completed | November 30, 2026 | November 30, 2026 | November 30, 2026 |
| Build my final slides from the team deck's layouts | Started | November 30, 2026 | December 11, 2026 | --- |
| Merge racing, dedup and motif flags into the team run | Started | October 19, 2026 | October 26, 2026 | --- |
| Port header changes (AVX2 pin) into every dataset's seed | Started | October 19, 2026 | October 26, 2026 | --- |

</details>

<details>
<summary>December 7, 2026</summary>

## Weekly Summary

### General Meeting Notes
* Show results relative to the seed circuit, such as the probability that a run finds a circuit dominating the seed on both objectives.
* Final presentation: a few slides on the problem and our objectives, but the main focus should be research since the midterm, our experimental setup and our trials.
* The same set of trials can be used for every metric; we don't need separate runs for each analysis.

### Subteam Meeting Notes
* More baseline vs all-on pairs came in from Aadharsh, Rishi and Santoshi. On 5 pairs, all-on beat the baseline in every pair (hypervolume 0.815 vs 0.721, p = 0.006).
* Aadharsh checked that this isn't just because all-on writes about 3 times as many circuits: compared at the same number of circuits, all-on still wins (p = 0.017). This is the same equal-budget idea as my racing experiment, which compares arms at the same number of training starts.
* The result holds when dropping pairs one at a time or scoring with 3 or 5 trainings instead of 10.
* Everyone is finishing their sections of the final presentation.

## Individual Work
**Final presentation slides** ([`tools/build_final_slides.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/build_final_slides.py)): a script that builds my section from the team deck's own slides, so fonts, colors and layout match:
* **Racing** and **Motif Library** overview slides with the midterm pilot and final results
* **Baseline vs Racing** hypothesis, hypervolume and decision slides, in the same format as the team's other experiments
* **Motif Library: Controlled Test** with the four-arm comparison
* a comparison table of every feature against its baseline

<img width="800" alt="Racing vs baseline in both search spaces" src="[upload slides/local_racing_two_spaces.png]" />

**Comparison with the team's features:**

| Feature | Pairs | Final HV: Baseline → Feature | Result |
|----|----|----|----|
| RAG only | 3 | 0.71 → 0.85 | p = 0.009, significant |
| All-on (ASCII + RAG + MAP-Elites + dedup) | 8 | 0.741 → 0.827 | p = 0.0001, significant |
| ASCII only | 11 | 0.723 → 0.713 | p = 0.68 |
| MAP-Elites + dedup | 3 | 0.739 → 0.741 | p = 0.60 |
| Racing, small space | 10 | 0.745 → 0.748 | p = 0.33, +51% circuits scored |
| Racing, big space | 10 | 0.808 → 0.809 | p = 0.46, +37% circuits scored |
| Motif library rules | 10 | 0.808 → 0.786 | p = 0.94, best circuit 96.7% at 22 gates |

My rows use the one-sided Welch's t-test. The team rows are LLM runs and mine are controlled runs, so the verdicts compare but the raw hypervolumes don't.

**Welch's t-test (team standard):** my main tests used a paired t-test, since each pair shares generation 0. To match the team's protocol, I reran every comparison with the one-sided Welch's t-test ([`tools/local_welch_seed.py`](https://github.com/eshaandixit/llm-guided-evolution-fork/blob/a1c6d6d/tools/local_welch_seed.py), results in `experiments/welch_seed.json`). The verdicts don't change:

| Comparison (re-scored hypervolume) | Means | Paired p | Welch p | t (df) | Hedges' g |
|----|----|----|----|----|----|
| Racing vs baseline, small space | 0.748 vs 0.745 | 0.28 | 0.33 | 0.44 (15.2) | 0.19 |
| Racing vs baseline, big space | 0.809 vs 0.808 | 0.46 | 0.46 | 0.10 (17.4) | 0.04 |
| Motifs vs baseline, big space | 0.786 vs 0.808 | 0.92 | 0.94 | −1.64 (16.3) | −0.70 |
| Racing + motifs vs baseline, big space | 0.799 vs 0.808 | 0.71 | 0.75 | −0.67 (16.6) | −0.29 |
| Racing + motifs vs racing, big space | 0.799 vs 0.809 | 0.78 | 0.76 | −0.71 (17.8) | −0.30 |

**Results relative to the seed (Dr. Zutty's feedback):** I scored the seed on the same 10 fresh starts as the final fronts (74.3% validation, 28 gates). A run dominates the seed if its front has a circuit with no more gates and no lower accuracy, and is strictly better on one.

| Arm | Runs Dominating the Seed | Front Circuits Dominating It (mean) | Best Accuracy at ≤ 28 Gates | Fewest Gates Matching the Seed's Accuracy |
|----|----|----|----|----|
| Baseline, small | 10 / 10 | 3.5 | 83.0% | 15.8 |
| Racing, small | 10 / 10 | 4.7 | 83.3% | **12.0** |
| Baseline, big | 10 / 10 | 4.4 | 90.9% | 13.2 |
| Racing, big | 10 / 10 | 4.9 | 88.2% | **12.0** |
| Motifs, big | 10 / 10 | 3.7 | 85.4% | 14.2 |
| Racing + motifs, big | 10 / 10 | 3.5 | 86.9% | 13.4 |

* The probability of dominating the seed is **100% in every arm** (10 of 10 runs), so this metric doesn't separate the arms in these experiments. The seed is easy to beat in 3,000 training starts.
* Where the arms differ is how small they can go: racing found a **12-gate circuit as accurate as the 28-gate seed in all 10 runs** in both spaces, while the baseline did in 5 of 10 (small space, Welch p = 0.008) and 8 of 10 (big space, p = 0.08). I chose this check after seeing the results, so it's exploratory.
* The baseline's best circuit at the seed's size was slightly more accurate in the big space (90.9% vs 88.2%, not significant).

**Overall findings for the semester:**
* Racing reaches the same final front as the baseline in both spaces, but gets there sooner and scores 37–51% more circuits for the same training compute, in every pair.
* Racing's fronts hold up on fresh starts, so its 3-start estimates aren't misleading selection.
* Every run in every arm dominates the seed. Racing reaches the seed's accuracy at 12 gates more reliably than the baseline (exploratory).
* The motif library's rules alone push the search toward one-layer circuits; the benefit, if any, has to come from the LLM choosing which motifs to use.
* Racing makes each circuit cheaper to score, while RAG and ASCII make each circuit more likely to work, so they should stack.

**Next steps:**
* Racing added to the all-on team run with Llama, where every circuit also costs an LLM call
* The motif library with Llama choosing motifs, compared against the coin-flip result
* A cap on one-layer motifs, or offering motifs by accuracy instead of front count

### How to Reproduce
```bash
python tools/local_welch_seed.py                     # Welch tests + seed comparison -> experiments/welch_seed.json
python tools/local_figures.py                        # slide figures
python tools/build_final_slides.py ~/Downloads/Final-Quantum-Optimization-Presentation.pptx
```
Every number in my slides comes from `experiments/local_racing/analysis.json`, `experiments/local_big/analysis.json` or `experiments/welch_seed.json`.

### References
* [SciPy `ttest_ind`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html) with `equal_var=False` (Welch's t-test), as in the "Statistics for EMADE" lecture.
* [python-pptx](https://python-pptx.readthedocs.io/), used to build slides from the team deck.

### Action Items:

| Task | Current Status | Date Assigned | Suspense Date | Date Resolved |
|----|----|----|----|----|
| Build my final slides from the team deck's layouts | Completed | November 30, 2026 | December 11, 2026 | December 7, 2026 |
| Comparison table of every feature vs its baseline | Completed | December 7, 2026 | December 11, 2026 | December 7, 2026 |
| Rerun all tests with Welch's t-test | Completed | December 7, 2026 | December 11, 2026 | December 10, 2026 |
| Score the seed on fresh starts and report results relative to it | Completed | December 7, 2026 | December 11, 2026 | December 10, 2026 |
| Merge racing, dedup and motif flags into the team run | Started | October 19, 2026 | October 26, 2026 | --- |
| Port header changes (AVX2 pin) into every dataset's seed | Started | October 19, 2026 | October 26, 2026 | --- |
| Run racing in the all-on team run with Llama | Not Started | December 7, 2026 | Next semester | --- |
| Run the motif library with Llama choosing motifs | Not Started | December 7, 2026 | Next semester | --- |
| Try ranking motifs by accuracy instead of front count | Not Started | December 7, 2026 | Next semester | --- |

</details>

