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

## Racing: Spend Training Where It Matters

- Every circuit's accuracy depends on its random starting angles: the same Iris circuit scored anywhere from 57% to 83% across 10 starts.
- So the team trains every child 10 times and averages. That's expensive for obvious losers, and close calls can still flip on luck.
- Racing trains each child 3 times. Then it asks one question: could the noise, two standard errors either way, change this circuit's Pareto rank? If yes, 3 more runs, up to 10.
- The chart is the real racing code on 7 Iris circuits: the seed, the CZ ring and the 3-layer circuit get more runs; the clear winner, the smallest circuit and the clear losers stop at 3.
- Gate count has no noise, so only accuracy gets extra runs. It runs before selection, so it works with NSGA-II or Deshna's MAP-Elites.

_The 57-83% spread and the chart come from local Iris runs on my laptop; the decisions use the actual racing code on each circuit's first 3 starts._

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

