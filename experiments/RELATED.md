# Related work, as of 26 December 2026

(r) relevant pages were read, (p) read in part, (a) abstract only. "Not found" does not mean that it doesn't exist. The arXiv links and titles were checked.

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
- HybrID, 2017, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5363933/ (r, in part): evolve a regular network, then exceptions.
- Low-rank local connectivity, 2020, https://arxiv.org/abs/2002.02959 (r): mixtures of shared filters per position.

## Description length or evidence decides sharing: the principle is known
- Learned layer-wise equivariances, 2023, https://arxiv.org/abs/2310.06131 (r): approximate marginal likelihood chooses sharing per layer. The same criterion as ours in principle; Gaussian weights, no zones, not per gate.
- Immer et al., 2022, https://arxiv.org/abs/2202.10638 (p): invariances by marginal likelihood without validation data; names the link to description length.
- Nowlan and Hinton, 1991, https://papers.neurips.cc/paper_files/paper/1991/file/05f971b5ec196b8c65b75d2ef8267331-Paper.pdf (p): soft weight sharing as a complexity term.
- Yeh et al., 2022, https://arxiv.org/abs/2204.03640 (r): learns which weights are equal, judged on validation data; measures recovery by partition distance.
- Not found: sharing per gate, zone and unit in a discrete circuit under one exact code.

## Regions with their own version of one rule: partly known
- Dryden and Hoefler, 2022, https://arxiv.org/abs/2211.13491 (r): routes each location to one of a few filters, recovers the region map; number of filters given.
- van der Linden et al., 2024, https://arxiv.org/abs/2412.04594 (r): versions are learned soft permutations of one filter, per layer.
- Mori and Weber, 2026, https://arxiv.org/abs/2610.30118 (a): how much sharing over P positions can save, a factor P at best.
- Surgical fine-tuning, 2023, https://arxiv.org/abs/2210.11466 (p): for a changed input, tune only the first block.
- Le Roux et al., 2007, https://proceedings.neurips.cc/paper/2007/hash/7fa732b517cbed14a48843d74526c11a-Abstract.html (p): layout of permuted pixels from correlations, without labels.
- Efe and Ozakin, 2026, https://arxiv.org/abs/2606.17782 (p): the same goal for bit-scrambled images, by symmetry discovery.

## Convolution from scratch: known, partly solved
- Neyshabur, 2020, https://arxiv.org/abs/2007.13657 (r): bound counts the length of the sharing map; the method learns locality, not sharing.
- Weight-sharing regularization, 2024, https://arxiv.org/abs/2311.03096 (p): a penalty that ties weights exactly; convolution-like filters, also on shuffled pixels.
- Ingrosso and Goldt, 2022, https://arxiv.org/abs/2202.00565 (r): local, tiling filters emerge from the data statistics alone.
- Convolutional logic gate networks, 2024, https://arxiv.org/abs/2411.04732 (p): sharing is given.
- Not found: logic gates that buy "the same gate, k places on" one by one.

## Libraries and nested definitions: known for programs and for small circuits
- Dechter et al., 2013, https://ijcai.org/proceedings/2013/196 (p): search and compression in turn, tested on Boolean circuits.
- Liang, Jordan and Klein, 2010, https://icml.cc/imls/conferences/2010/papers/568.pdf (p): prior with shared subprograms, sampled with refactoring moves.
- DreamCoder, 2020, https://arxiv.org/abs/2006.08381 (p) and Stitch, 2022, https://arxiv.org/abs/2211.16605 (p): library chosen by total description length after refactoring.
- Embedded CGP, 2008, https://gpbib.cs.ucl.ac.uk/gp-html/Walker_2008_TEC.html (a): evolved modules for adders and multipliers.
- Not found: a library taken from one noisy classifier.

## New combinations: networks often fail, not always
- SCAN, 2018, https://arxiv.org/abs/1711.00350 (p) and COGS, 2020, https://arxiv.org/abs/2010.05465 (a): near perfect inside, poor on new combinations.
- Redhardt et al., 2025, https://arxiv.org/abs/2507.07207 (p): plain networks succeed with scale if training covers the task space.
- Pruthi et al., 2026, https://arxiv.org/abs/2611.13498 (p): many successes are new sequences that equal a trained function; our left-out pairs must be checked for this.

## Reading and calculating together: known, also with the rule learned
- Deep Symbolic Learning, 2023, https://arxiv.org/abs/2208.11561 (r): nameless symbols and a free table from sums only; carry learned too.
- Liu et al., 2023, http://starai.cs.ucla.edu/papers/LiuAAAI23.pdf (r): reader and addition rule; one training set lacks all pairs with first digit below second.
- Dai and Muggleton, 2021, https://arxiv.org/abs/2010.03514 (r): recursive program and reader; addition is a given primitive.
- Bortolotti et al., 2026, https://arxiv.org/abs/2502.11245 (r): when labels fix both symbols and rule.
- DeepProbLog, 2018, https://arxiv.org/abs/1805.10872 (p): rule given; the upper reference.
- Not found: the rule as gates chosen by description length.

## The honest price of a circuit: ingredients known, the measurement was not found
- Blier and Ollivier, 2018, https://arxiv.org/abs/1802.07044 (r): the prequential code is far shorter than the variational one (4.1 against 22.2 kbits on MNIST).
- Buzaglo et al., 2024, https://arxiv.org/abs/2402.06323 (r): random fitting networks generalise as the prior mass of the right function says.
- Circuit prior, 2023, https://arxiv.org/abs/2306.14087 (p): mixture over Boolean circuits, theory only.
- Bidirectional Monte Carlo, 2015, https://arxiv.org/abs/1511.02543 (p): two-sided evidence, exact on simulated data only.
- PAC-Bayes on quotient spaces, 2026, https://arxiv.org/abs/2607.18422 (a): symmetries should not be paid; continuous case.
- Bayesian logic regression, 2020, https://arxiv.org/abs/1705.07616 (p): Boolean formulas by approximate evidence.

## Logic gates that learn their wiring: known
- Mommen et al., 2026, https://arxiv.org/abs/2607.09399 (p): gates and connections by gradient, 98.45% on MNIST with 8000 gates in one layer.
- DiffLUT-Net, 2026, https://arxiv.org/abs/2609.09254 (a): tables with six inputs and their sources.

## What this means for our experiments
Not claims: description length decides sharing; convolution emerges; libraries by compression; reader and rule from sums; learned wiring.
Candidate claim: one exact code decides, gate by gate and zone by zone, what is shared in a discrete circuit, including number and borders of the zones.
Still needed: routed filters with the number of regions given; a weight-tying penalty on the same curves; the prequential code beside loss + code; partition distance; left-out pairs without a shown mirror; a library learner in compose; and, from before, release everything at once, random splits at the same length, a well-tuned merge, differentiable gates and B-PAC at equal gates and time.
