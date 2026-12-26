# Experiments: where everything is

The original project (BOLD, the note `deep_boolean.typ`, the Coq proofs `bool_diff.v`) lies one folder up.
Everything here was added in December 2026. Most programs explain themselves in their first lines, and those with a
`check` argument test themselves (`python NAME.py check`).

| Place | What it holds |
|---|---|
| `*.py`, `*.c` | the programs; they import each other, so they stay in one folder |
| `claims/` | the Dialectic store: claims, predictions written before runs, outcomes |
| `batches/*.txt` | lists of runs; `batches/run.py` works through them, `batches/setup.sh` prepares a machine |
| `batches/logs/` | designs, frozen settings, raw results and reports, one text file each; corrections stand at the end of a file |
| `batches/through_test/` | the programs of the tests with a chain of two blocks; `blocks_unknown.py` learns the unknown lower block from the ends alone (from here: `PYTHONPATH=batches/through_test:. python batches/through_test/run4.py 24 0 200 out tied`, needs the folder `out`) |
| `shared_function.py`, `shared_fold.py` | one hidden function used by many tasks and never labelled; one hidden machine that takes each task's own function as its argument and applies it along a sequence |
| `shared_slots.py`, `shared_count.py` | several shared functions, or none: how many there are and which task uses which |
| `shared_net.py`, `fold_net.py`, `modules_net.py` | the neural networks these are compared with |
| `shared_local.py`, `local_test.py`, `warn.py` | the shared function learned by a local rule with small counters; signals that warn when a learned function is wrong |
| `batches/splits/` | circuits that find the position themselves: `split.py` learns one and keeps going after a stop, `splitp.py` adds the control without splits. Run with `PYTHONPATH` = that folder and `experiments` |
| `batches/walkers/` | rules with hidden memory in small grids, learned from 3 or 10 pairs: exact search, averaged and random proposals, a small neural automaton (`run.sh` is the scored run) |
| `batches/shared_images/` | the scored test of a function shared by 40 image tasks (`scored.py`) and its network opponents (`nets.py`); the learner is `shared_g.py`; `scored_lib.py` there learns several functions one after another and one on top of another (its `library.py` is not the one in this folder); `source.py` learns one from photographs, drawings or both |
| `batches/shared_images/figures.py`, `compose.py`, `scored_b.py`, `judge_b.py`, `nets_b2.py`, `nets_long.py` | drawings that need two shared layers, with a known answer: tables learned one layer after the other, and real and binary networks. Run with `PYTHONPATH` = that folder and `experiments` |
| `batches/network_scaling/` | the analysis of circuits against networks at 8,000 to 32,000 curves; it needs the saved answers, which are not in git; the table of runs is `batches/logs/network_scaling_table.txt` |
| `circuits/`, `saved/` | saved circuits (`saved/` is not in git) |
| `RELATED.md` | related work, and what is known already |

## The present line: one learner for bits and structure

| Program | What it does |
|---|---|
| `fast_place.py` | learns one circuit shared by all positions; the main learner for curves |
| `structure_learner.py` | one learner for every kind of structure change: copies are tried on new data, the better one goes on |
| `predict_rule.py` | the version for regions, tested on fresh data; `structure_learner.py` reproduces it |
| `free_by_trial.py` | keeps a proposed sharing map, or forgets it |
| `discover_sharing.py`, `big.py` | gates start shared and split off where it pays; large circuits |
| `joint.py` | option: judges the best changes of a gate exactly; faster early, the same error at the end |

## Composition: blocks that call each other

| Program | What it does |
|---|---|
| `compose.py` | circuits made of definitions that call each other |
| `through.py` | the signal that passes through a known block to the blocks beneath it |
| `read_sums.py` | reads two curves and learns to add from sums alone |
| `rule_calls.py`, `rule_shapes.py` | the same with blocks that can be called: written by the plain search, and one unknown block repeated in one of four ways |
| `free_wiring.py` (`audit_wiring.py` counts its costs again from scratch) | one unknown block, called with wiring that nobody lists: ports, block and digit codes are found together; `rate` measures how the time grows with longer sums |
| `read_loop.py` | reads sequences of any length; finds which steps share a rule |
| `loop_circuit.py` | the same loop, started with one reader and one table; which steps need their own is found by trials while it learns (`batches/loop_test.sh` is its registered test) |
| `unseen_pairs.py` | regions known only by number, each a hidden pair of a turn and a renaming; are pairs never shown got right? With neural networks as opponents |
| `ask_curves.py` | the learner asks for the sums that would decide between its own explanations |
| `library.py` | a second task may reuse the gates of a first one for free (saves few examples) |
| `adder_calls.py` | whole calls as proposals (`arguments.py` beside it is a stand-in for a longer file) |

## Foundations, in the order they were made

- Exact effects of flips: `exact_flips.py`, `exact_flips_jax.py`, `flip_signals.py`, `try_flips.py`
- Floating point numbers and the optimizer as gates: `float_gates.py`, `float_bit_descent.py`, `optimizer_gates.py`
- Small circuits and any length: `minimal_circuits.py`, `guided_gates.py`, `repeating_block.py`,
  `discover_repetition.py`, `own_blocks.py`, `reuse_descent.py`, `population_descent.py`, `state_machines.py`
- Square root and products, with independent checks: `root_*.py`, `*_descent.py`, `check_*.py`
- Scaling on MNIST-1D: `scaling.py`, `shared_scaling.py`, `input_bits.py`, `stacked.py`, `counting.py`, `images*.py`
- Regions and other hidden structure: `known_structure.py`, `many_regions.py`, `strange*.py`, `zones_*.py`, `relays*.py`,
  `frames.py`, `from_scratch.py`, `image_shifts.py`
- Opponents (networks, trees, relaxed gates): `baselines.py`, `real_net.py`, `anneal.py`, `edge.py`, `bpac/`
- ARC-AGI: `arc_tasks.py` fixes which tasks count as simple and which may be looked at

## Not here yet

Programs still being worked on in other sessions arrive when their test is done: the learner for an unknown block, the
loop whose structure changes while it learns, the ARC learner, the stricter rule for accepting changes in `structure_learner.py`.
Several helper scripts exist only as text inside a report in `batches/logs/`.
