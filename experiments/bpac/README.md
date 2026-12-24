# Comparison with B-PAC (arXiv 2612.23184)

A separate study with B-PAC's public code (commit cc64f79, unmodified, not included here). Equal gates, one CPU
thread, no more CPU time for ours. Settings chosen on data seed 7 for both, then once on data seed 55, 3 seeds.
MNIST-1D as 320 bits, 4000 examples, percent wrong on unseen curves:

| gates | ours | B-PAC | B-PAC with our loss and rising sharpness |
|---|---|---|---|
| 2048 | 44.0 | 53.6 | 50.3 |
| 8192 | 42.5 | 46.6 | 44.0 |
| 512, shared by all windows | 30.0 | 32.6 (our adaptation) | |
| 2048, shared by all windows | 27.2 | 30.0 (our adaptation) | |

Whole words wrong on unseen inputs, 6 seeds: adding 8 bits (5% of the inputs seen) 0.0 against 41.6; square root of
10 bits (75% seen) 1.8 against 9.5. With 16 times the gates B-PAC reaches 6.9 and 3.3 (3 seeds).

What accounts for it at 2048 gates (tuning data): wires to any earlier gate instead of chains (5.6 points; 13.9 if new
wires come from inputs only), votes that sharpen over time (2.7), all examples instead of a locked 20% (4.0), drawing unused
gates anew (3.5). The loss per class matters without sharing (5.7), not with sharing. Many gates per step cost little
accuracy (42.7, 43.7, 43.4 for 8, 40, 200 gates) and take 52, 24, 18 s.

Against it: one final data set; our defaults had been tuned on seed 7 before; B-PAC is made for much larger widths and
GPUs, and the gap shrinks with size; more than 8192 gates were not tested; equal gates means equal places, of which
B-PAC uses nearly all and ours 55 to 70%; the shared version of B-PAC is our adaptation.

Run with REPO set to `experiments/` and BPAC to a clone of B-PAC: `compare2.py`, `bundles.py`, `arith.py`,
`shared.py`; `mixed3.py` exchanges single parts; `mean.py` averages logs.
