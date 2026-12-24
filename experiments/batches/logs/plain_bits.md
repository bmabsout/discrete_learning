# Circuits that only see plain measurements (tuning data, 2 seeds, percent wrong)

Input: is the curve above level k at this place (32 levels). No slopes, no comparisons of places. Three shared layers of 512 gates:

| change | test | train |
|---|---|---|
| windows of 16, stride 2 (starting point) | 13.3 | 4.1 |
| 64 levels | 12.9 | 3.3 |
| twice the steps | 13.0 | 1.9 |
| 60% of the tried wires from inputs, not 30% | 13.9 | 5.0 |
| five layers | 13.7 | 1.3 |
| 1024 gates per layer | 11.2 | 0.7 |
| windows of 12, stride 1 | 10.5 | 5.0 |

More positions and more gates help, more depth or finer levels don't. The gap to hand-made inputs is still there: with the same windows
of 12, stride 1, one shared layer with slopes and comparisons gets 5.5 to 6.3 (good_bits_shape.txt).
**Correction:** the message of commit 2fc76dd says these changes close most of the gap. That compared different windows and is wrong.
