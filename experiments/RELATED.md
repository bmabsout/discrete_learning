# Related work, as of 24 December 2026

From about 20 searches; "not found" does not mean that it doesn't exist. (r) relevant pages were read, (a) abstract only.

## Exact effects of flips, scores for all gates and wires: known
- B-PAC, 2026, https://arxiv.org/abs/2612.23184 (r): the same signal and the same four counts, also re-simulation on free wiring. No sharing across positions, no description length.
- SOMO, 2020, https://arxiv.org/abs/2004.11018 (r): forces a gate input to 0 and 1, re-simulates, scores every wire; one gate at a time.
- Patarnello and Carnevali, 1987, https://doi.org/10.1209/0295-5075/4/4/020 (a): networks of Boolean gates trained by annealing on addition.
- BoolGPT, 2026, https://arxiv.org/abs/2612.25444 (r): direct edits at 155 million gates, approximate signal between layers.

## One description length for gates, wiring and reuse, right at any length: partly known
- MDL recurrent networks, 2022, https://arxiv.org/abs/2111.00600 (r): addition from examples with a proof for all lengths; repetition is built in, genetic search.
- MDL decision graphs, 1996, https://doi.org/10.1007/BF00115299 (r): local edits accepted if graph and exceptions get shorter.
- Self-modifying CGP, 2010, https://doi.org/10.1007/s10710-010-9114-1 (a): evolved adders and parity for any size.
- Length generalization, 2025, https://arxiv.org/abs/2506.03085 (r): why the simplest hypothesis extends to longer inputs.
- Learning finite-state machines from examples is the classical route; a serial adder has two states.
- Not found: gates, wiring and reuse chosen by a single descent on description length.

## Start shared, then split: the principle is known, this form was not found
- d'Ascoli et al., 2019, https://arxiv.org/abs/1906.06766 (r): train a convolution, then untie everything at once; better than starting untied.
- Learned layer-wise equivariances, 2023, https://arxiv.org/abs/2310.06131 (r): marginal likelihood decides per layer how convolutional it is.
- HybrID, 2017, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5363933/ (r, in part): evolve a regular network, then exceptions.
- Low-rank local connectivity, 2020, https://arxiv.org/abs/2002.02959 (r): mixtures of shared filters per position.

## What this means for our experiments
Candidate claim: one description length decides gate by gate and position by position where sharing is broken.
Still needed: release everything at once after a shared start; random splits at the same description length;
a well-tuned merge; differentiable logic gates and B-PAC at the same number of gates and the same time.
