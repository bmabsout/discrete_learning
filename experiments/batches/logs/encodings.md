# How to give numbers to a circuit as bits (study in a separate session, `input_bits.py`)

MNIST-1D, 4000 examples, window 16, stride 2. Final test, data seed 51, used once, 3 seeds, 2048 gates, 6000 steps:

| Input | % wrong |
|---|---|
| 8 quantile bits per number (as in all earlier experiments) | 23.7 (23.7 24.8 22.6) |
| the same plus threshold units chosen during the descent (`--free 32:7:3 --change .5 --inputs .5`) | 7.4 (6.7 7.2 8.2) |

Written down before: about 8 and about 23; held if at most 12 and at least 8 points better.

Tuning data (seed 7), 2 seeds, 4 settings compared at 2048 gates: old 22.2, 1024 random units 10.9, fixed bank
`levels:16+slope:16:1,2,3+compare:16:2,3,4` 9.2, free units 7.2.
Networks on the same bits, tuning data: CNN 22.6 on the old bits, 10.5 on the original numbers, 5.1 on the fixed bank,
5.1 on the units the circuits chose. Forest 40.2, 21.1, 22.4, 12.2.

- Better inputs help every method. On good inputs the circuits are 2 to 4 points behind a CNN.
- Free units are not two-input gates: w.x > t with up to three real weights. About 1000 gates and 710 units were in use.
- 47 settings were compared by test error on seed 7. The final test compares whole packages, not single parts.
