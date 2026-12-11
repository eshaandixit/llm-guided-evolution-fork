# Midterm talking points

## Why Quantum Machine Learning

- A quantum circuit works in a state space that doubles with every qubit: 4 qubits give 16 dimensions, 8 give 256.
- That lets a small circuit build feature maps that are hard for classical models to copy, which is the hope behind quantum ML.
- Today's hardware is small and noisy, so useful circuits have to be shallow: every extra gate adds error.
- Variational quantum classifiers are the standard near-term approach: a small circuit trained by a classical optimizer.
- So our goal is circuits that are accurate and small, found automatically instead of by hand.

## What a Variational Quantum Circuit Is

- Think of it as a neural network where the weights are rotation angles on qubits.
- Step 1, encode: each feature becomes a rotation angle on its own qubit, here RY(x).
- Step 2, trainable layers: rotations with learnable angles, plus CNOTs that entangle the qubits.
- Step 3, measure: qubits 0 and 1 give probabilities for the 3 classes.
- A classical optimizer, COBYLA, compares those probabilities with the labels and updates the angles, over and over.
- Architecture means which gates go where; that's what our evolution searches over.

_We simulate the circuit exactly on PACE's CPUs (statevector), so there's no shot noise; the noise we fight comes from the random starting angles._

## Sample Qiskit Code and Corresponding Circuit

- This is our Iris seed: the starting circuit every Iris run evolves from.
- Each function is one block the LLM is allowed to edit; everything else in the file is protected.
- build_feature_map: one RY rotation per feature, the 4 purple x gates on the left.
- build_variational_layer: a trainable RY and RZ on every qubit, the w gates.
- build_entanglement: a ring of 4 CNOTs. Two layers of this gives 28 gates in total.
- When the LLM edits a block, it changes one part of this picture; for example, our racing pilot found that CNOT pairs instead of a ring did better with fewer gates.

## Why Focus On Circuit Architecture

- Same Iris data, same training, same number of starts; the only thing we changed is the circuit's layout.
- Validation accuracy goes from 26% to 85% just by changing the layout, so architecture matters more than tuning.
- And bigger isn't better: the best layout, CNOT pairs, has 24 gates, fewer than the 28-gate seed.
- Hand-designing layouts doesn't scale as qubit counts grow, which is why we search for them automatically.

_These numbers are from a local simulation on my laptop, 5 to 10 training starts per layout; error bars are one standard deviation across starts._

## Quantum Architecture Search & Prior Work

- Searching for circuit architectures automatically is called quantum architecture search.
- QuantumNAS trains one large supercircuit and searches inside it, with hardware noise in mind.
- EXAQC evolves circuit structure and reports accuracy alongside gate count; it's the paper our seeds follow.
- LCES evolves which qubits a local cost function measures, to get around barren plateaus.
- LLM-GE, our framework from this VIP, uses an LLM to write the mutations; FunSearch and AlphaEvolve showed LLM-written mutations work at scale.
- The gap we fill: LLM-guided search for quantum circuits, with every result reported with its variance and compared at equal training cost.

## Our Approach using LLM-GE & Setup

- We start from a hand-written seed circuit in Qiskit for each dataset.
- Each generation, Llama 3.3 70B, running on two H200 GPUs on PACE, rewrites one block of a parent circuit, or merges two parents.
- Every child runs as its own Slurm job: it's trained from several random starting angles and scored on validation error and gate count.
- NSGA-II keeps the best trade-offs between the two, and those become the next parents.
- Each of us has our own dataset and our own feature, each behind a flag, so the merged run can turn them all on together.

## Racing: Adaptive Training Budget

- Every circuit's accuracy depends on its random starting angles. Here's the same circuit trained 10 times: anywhere from 57% to 83%.
- So the team trains every child 10 times and averages. That wastes runs on children that are clearly bad, and close calls can still flip on luck.
- Racing starts every child at 3 runs. It only adds runs, 3 at a time up to 10, when a circuit's Pareto rank could change within two standard errors.
- Gate count has no noise, so only accuracy gets extra runs.
- It runs before selection, so it works with NSGA-II or Deshna's MAP-Elites. It's turned on with the LLMGE_RACING flag.

## How Racing Decides Who Gets More Runs

- After 3 training starts, each circuit has an average accuracy and an error bar: two standard errors either way.
- Racing asks one question per circuit: could that much noise change its Pareto rank? If yes, it gets 3 more runs.
- In this example on the Iris variants, the seed, the CZ ring and the 3-layer circuit get more runs, because their ranks could flip.
- CNOT pairs is safely on the front, the 1-layer circuit has the fewest gates, and the CNOT chain and 1-layer CZ are clearly behind, so all four stop at 3 runs.
- That's where the savings come from: compute goes to the close calls, not the obvious winners and losers.

_Decisions in the figure come from the actual racing code run on local Iris results, using each circuit's first 3 starts._

## Individual Results of Racing

- This is a pilot, one run each, comparing racing with the team's 10 runs per circuit on Iris, at the same total compute.
- Left: Pareto-front quality against training runs used. Racing jumps ahead at 129 runs; the control never gets past the seed.
- Right: the circuit racing found. The only change is CNOT pairs instead of a ring: 24 gates instead of 28.
- I re-scored both fronts with 30 fresh training runs so the numbers aren't luck: 82.3% vs 70.3% validation.
- It's one run per arm, so it's not proven yet. The full 3-run study timed out because six runs overloaded the shared LLM server; it's being rerun with fewer at a time.

## Motif Library: Memory for the Search

- Right now each mutation prompt shows the LLM one block of one parent. It never learns what worked elsewhere in the run.
- The motif library collects small code patterns, which I call motifs, that good circuits share, and offers them in later prompts.
- Every two generations it does five things: collect blocks from Pareto-front circuits or from edits that beat their parent; check each one still builds a valid circuit; have the LLM name it; offer up to three for the block being edited; and track whether children that used it did better, dropping the ones that don't help.
- On the right is what the LLM would see, using the CNOT-pairs pattern racing found in the pilot as the example.
- It's different from Deshna's MAP-Elites: MAP-Elites chooses which circuits become parents, the library tells the LLM which edits have paid off, so the two can run together.
- Status: built and tested, behind the LLMGE_MOTIFS flag; its first real run comes after the racing rerun.

## Making Runs Trustworthy

- Three fixes that matter for everyone's runs, including the merged run.
- First: PACE's Intel and AMD nodes scored the exact same circuit and seed differently, because numpy uses AVX-512 on Intel. Pinning it to AVX2 makes every node agree. This has to go into every dataset's seed.
- Second: Llama kept rewriting the whole program instead of one block, so only 6% of mutations were usable at first. Trimming the reply to the requested block brought that to 81%.
- Third: 16 of 19 accepted edits changed nothing that runs: Llama added an unused helper next to an unchanged function. Those now get re-asked.

## Goals for Finals

- As a team, we want the merged run finished on all four datasets with every feature on, plus a no-feature baseline at the same budget.
- Every configuration should run at least 3 times so we can report the average and the spread, not one lucky run.
- Shared fixes, like the AVX2 numerics and the header changes, need to be in every seed, and we need to pick one duplicate check.
- Individually, each of us has a next step, listed on the right.

_DRAFT: confirm each person's line with them before presenting._

