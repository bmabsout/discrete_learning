# Baselines for MNIST-1D: final report (part 1 of 2; part 2 is the file)

**Result:** your comparisons did need stronger baselines.
- **CNN:** a tuned CNN gets 11.0% error from the same 320 bits and 1.0% from the original numbers (ordinary curves, 4000 examples).
- **Logic-gate network trained by relaxation:** 23.7% after making it discrete, with 165,600 gate places. At 25,200 places (yours: 26,624) it gets 34.8%.
- **Shuffled curves:** a random forest is the best model from bits (32.3%). The CNN loses its advantage (51.6%), and the gate net gets 53.4%.
- I did not run your circuits, so put your own numbers beside these.

**How to read the tables.** Test error in %: mean over data seeds 50 and 53, 3 model seeds each. In brackets: mean +- standard deviation over the 3 model seeds, for seed 50 / seed 53. "Tried" = number of settings tried. "Time" = training seconds per run on one thread, with 4 processes busy. Settings were fixed on the training set of data seed 7. "CNN + shifts" is the separately marked variant: it sees curves moved by up to 2 numbers in training.

## (a) Tables

**Ordinary curves, 4000 examples**
| model | inputs | error | seed 50 / 53 | tried | time | setting |
|---|---|---|---|---|---|---|
| CNN + shifts | bits | 9.0 | 9.6+-0.2 / 8.3+-0.5 | 7 on top of the CNN | 142 | C1, shift 2 |
| CNN | bits | 11.0 | 11.0+-0.1 / 11.1+-0.2 | 32 | 151 | C1 |
| gate net, discrete | bits | 23.7 | 24.7+-0.2 / 22.8+-0.2 | 91 | 564 | G1 |
| forest | bits | 32.1 | 32.0+-0.0 / 32.2+-0.3 | 17 | 35 | max_features .4, leaf 1 |
| gate net of your size, discrete | bits | 34.8 | 34.9+-2.1 / 34.7+-2.0 | 4 (counted in the 91) | 261 | G2 |
| boosting | bits | 40.5 | 39.8+-0.9 / 41.2+-0.5 | 10 | 18 | B1 |
| MLP | bits | 50.3 | 50.5+-0.7 / 50.2+-0.7 | 30 | 2 | M1 |
| CNN | numbers | 1.0 | 1.0+-0.1 / 1.1+-0.2 | 30 | 24 | C2 |
| CNN + shifts | numbers | 1.1 | 1.0+-0.3 / 1.2+-0.1 | 7 on top | 23 | C2, shift 2 |
| forest | numbers | 19.7 | 19.6+-0.2 / 19.8+-0.1 | 17 | 114 | max_features .7, leaf 1 |
| MLP | numbers | 24.0 | 23.4+-0.1 / 24.6+-0.1 | 30 | 130 | M2 |
| boosting | numbers | 25.6 | 26.8+-0.0 / 24.4+-0.0 | 10 | 8 | B2 |

**Half-mirrored, 4000 examples**
| model | inputs | error | seed 50 / 53 | tried | time | setting |
|---|---|---|---|---|---|---|
| CNN | bits | 16.1 | 15.9+-0.4 / 16.2+-0.6 | 18 | 145 | C1 |
| gate net, discrete | bits | 31.5 | 30.9+-1.0 / 32.1+-0.3 | 7 | 313 | G1 with wd .02, 8000 steps |
| forest | bits | 32.8 | 33.3+-0.4 / 32.3+-0.7 | 17 | 58 | max_features .7, leaf 1 |
| boosting | bits | 40.6 | 40.2+-0.5 / 41.1+-0.6 | 10 | 17 | B1 |
| MLP | bits | 50.8 | 51.0+-0.8 / 50.6+-0.7 | 16 | 26 | M3 |
| CNN | numbers | 2.9 | 2.9+-0.2 / 2.8+-0.2 | 16 | 137 | C1 |
| forest | numbers | 19.9 | 19.7+-0.1 / 20.1+-0.1 | 17 | 104 | max_features .4, leaf 1 |
| MLP | numbers | 23.8 | 23.1+-0.5 / 24.4+-0.4 | 16 | 138 | M2 |
| boosting | numbers | 26.3 | 26.6+-0.0 / 25.9+-0.0 | 10 | 5 | B2 |

I tried noise on the bits as a marked variant here. It did not help in tuning (19.6 against 18.4), so I did not test it.

**Shuffled, 4000 examples**
| model | inputs | error | seed 50 / 53 | tried | time | setting |
|---|---|---|---|---|---|---|
| forest | bits | 32.3 | 32.2+-0.3 / 32.3+-0.3 | 17 | 33 | max_features .4, leaf 1 |
| boosting | bits | 40.9 | 40.5+-0.0 / 41.2+-0.0 | 10 | 27 | B2 |
| MLP | bits | 50.4 | 50.0+-0.5 / 50.9+-1.2 | 16 | 24 | M3 |
| CNN | bits | 51.6 | 51.6+-1.0 / 51.6+-0.8 | 10 | 80 | C3 |
| gate net, discrete | bits | 53.4 | 53.7+-0.2 / 53.2+-1.6 | 11 | 401 | G3 |
| forest | numbers | 19.9 | 19.9+-0.3 / 20.0+-0.2 | 17 | 61 | max_features .4, leaf 1 |
| CNN | numbers | 20.2 | 19.9+-0.7 / 20.4+-0.8 | 10 | 189 | C4 |
| MLP | numbers | 23.8 | 22.7+-0.3 / 24.8+-0.4 | 16 | 119 | M2 |
| boosting | numbers | 25.2 | 26.1+-0.0 / 24.4+-0.0 | 10 | 6 | B2 |

**Ordinary curves, 1000 and 16000 examples.** Only the best 4 (1000) or 2 (16000) settings from 4000 examples were tried again; gate nets 2 and 3.
| model | inputs | 1000: error, seed 50 / 53, time | 16000: error, seed 50 / 53, time |
|---|---|---|---|
| CNN + shifts (shift 2 carried over, not tuned here) | bits | 13.5, 14.1+-0.3 / 12.8+-0.6, 36 | 7.2, 8.3+-0.4 / 6.2+-0.2, 742 |
| CNN (C1) | bits | 21.8, 22.6+-0.1 / 21.0+-0.9, 38 | 7.7, 8.7+-0.2 / 6.8+-0.2, 613 |
| gate net, discrete | bits | 40.0, 39.8+-1.6 / 40.1+-0.6, 336 (G1 with wd .1, 8000 steps) | 18.0, 19.0+-0.5 / 17.1+-0.6, 631 (G4) |
| forest | bits | 58.6, 59.8+-0.9 / 57.4+-0.7, 7 (.4, leaf 2) | 22.5, 22.9+-0.2 / 22.1+-0.2, 239 (.4, leaf 1) |
| boosting | bits | 64.4, 64.8+-0.8 / 64.1+-0.8, 11 (B1) | 23.0, 23.3+-0.0 / 22.8+-0.0, 68 (B2) |
| MLP (M1) | bits | 69.7, 69.7+-0.9 / 69.8+-0.5, <1 | 38.6, 39.8+-1.9 / 37.5+-2.0, 23 |
| CNN + shifts (not tuned here) | numbers | 1.5, 1.6+-0.2 / 1.5+-0.1, 33 | 0.8, 0.8+-0.1 / 0.7+-0.1, 758 |
| CNN (C1) | numbers | 2.4, 2.6+-0.2 / 2.3+-0.2, 32 | 0.7, 0.8+-0.0 / 0.7+-0.0, 663 |
| boosting | numbers | 53.4, 53.4+-0.6 / 53.4+-0.5, 1 (B1) | 8.5, 9.6+-0.0 / 7.5+-0.0, 12 (B2) |
| forest | numbers | 45.8, 47.4+-0.6 / 44.2+-0.5, 5 (.2, leaf 1) | 10.5, 10.9+-0.2 / 10.1+-0.0, 349 (.4, leaf 1) |
| MLP | numbers | 45.4, 45.9+-0.2 / 45.0+-0.3, 24 (M2) | 20.3, 20.0+-1.2 / 20.6+-0.5, 15 (M1) |

**Settings**
- CNNs: AdamW, cosine decay after a 5% warm-up, batch 100, mean over positions before the output layer.
  - C1: width 128, depth 4, kernel 5, batch norm, dropout .6 before the output and .1 in the convolutions, wd .3, lr .01, 120 epochs. Width 256 was tried for bits at 4000 and was no better (12.5 against 11.4 ordinary, 19.3 against 18.4 half-mirrored, 5 folds).
  - C2: width 64, depth 4, kernel 5, batch norm, dropout .3 / .2, wd 1, lr .003, 50 epochs.
  - C3: width 64, depth 6, kernel 7, batch norm, dropout .6 / .1, wd .3, lr .003, 120 epochs.
  - C4: width 128, depth 6, kernel 7, no norm, dropout 0 / .1, wd .3, lr .01, 120 epochs.
- MLPs, all depth 3 and lr .003. M1: width 256, norm, no dropout, wd 3, 30 epochs. M2: width 1024, no norm, dropout .2, wd 3, 100 epochs. M3: width 1024, norm, no dropout, wd 1e-4, 30 epochs.
- Boosting (sklearn HistGradientBoosting), 15 leaves, l2 0. B1: rate .2, 200 rounds, max_features .1, leaf 5. B2: rate .1, 400 rounds, all features, leaf 50. B2 has no randomness, hence +-0.0.
- Forests: 1000 trees.
- Gate nets: residual start (z), Adam with cosine decay, lr .03, batch 64, tau in units of sqrt(votes per class).
  - G1: convolutional tree net, 256 channels, 3 blocks of depth-3 trees with OR pooling, random layers of 8000 and 4000 gates, tau .6, z 5, wd .05, 14000 steps.
  - G2: 32 channels, random layers 4000 and 2000, wd .05, 60000 steps.
  - G3: no windows, 6 random layers of 16000 gates, tau .6, z 2, no wd, 8000 steps.
  - G4: G1 with 512 channels, wd .02, 8000 steps.

Total tuning time in CPU minutes: gate nets 490, CNN 299, MLP 222, CNN variants 50, forest 120, boosting 25.

## (b) Logic-gate network before and after making it discrete
"In use" = the votes depend on the gate. "Both inputs" = also really depends on both inputs, which I take to match your `size`.
| data | before | after | gate places | in use | both inputs |
|---|---|---|---|---|---|
| ordinary 4000 | 22.5 | 23.7 | 165,600 | 104,601 | 62,055 |
| ordinary 4000, your size | 31.5 | 34.8 | 25,200 | 19,007 | 11,925 |
| half-mirrored 4000 | 30.3 | 31.5 | 165,600 | 100,476 | 47,449 |
| shuffled 4000 | 53.0 | 53.4 | 96,000 | 73,795 | 23,544 |
| ordinary 1000 | 37.4 | 40.0 | 165,600 | 96,055 | 54,883 |
| ordinary 16000 | 16.3 | 18.0 | 319,200 | 163,143 | 78,466 |

These are places, so a shared gate counts once per position. OR pooling gates are included. With your exact shape (2048 gates per position, windows of 16, stride 2) the best relaxed net got 41.9% in tuning on one fold; the tree shape was clearly better at the same size.

## (c) What speaks against a fair comparison
In favour of the baselines:
1. The large gate nets have 6 times your gate places (12 times at 16000). The row "your size" is the equal-size comparison.
2. The gate net has the convolutional shape from the paper, which suits these curves. Relative to flat nets that is a large part of its result.

Against the baselines:
3. Gate nets trained 5-11 minutes per run, not 15. Validation error was flat over the last steps of the chosen large nets, and tripling the steps of the small net at wd .02 changed nothing, but I did not run a 15-minute version.
4. Gate settings were compared on one fold of 800 examples (standard error about 1.5 points; 3200 examples at 16000), never on five folds. Most of the effort went into ordinary curves: 91 settings, against 7 half-mirrored and 11 shuffled. The last two could improve with more tuning.
5. Several choices are at the edge of what I tried: wd .05 for the small gate net, wd .1 at 1000 examples, 512 channels at 16000.
6. The settings for 1000 and 16000 come from 4000 examples. The MLP at 16000 is clearly too constrained (training error 22% on bits, 16% on numbers), so do not use it as a strong baseline.
7. The wires of the gate nets are random and fixed, as in the papers; yours are learned.

Other points:
8. Shapes differ between data kinds: tree nets for ordinary and half-mirrored curves, a flat net for shuffled ones, because tree nets were worse there.
9. The options `sharp`, `noise` (Gumbel) and `tied` are mine, not from the papers. None is used in a final setting. The same holds for the weight decay values, which are larger than in the papers (0 to .002).
10. Two data seeds are few: seeds 50 and 53 differ by up to 2.4 points for the same model. Seed 50 was already used in your scaling batches.
11. I tested the small gate net last, after seeing the other test results. Its setting came from data seed 7 only.
12. The bit thresholds are computed on the whole training set, including the held-out fold (no labels involved). This affects tuning only.
13. Only test seeds 50 and 53 were used, once per final setting: 312 runs, none failed.

Checks: the environment fingerprints match batches/README.md for seeds 7 and 50. `baselines.py check` passes (slopes against finite differences, discrete evaluation against a separate one, bits against numbers for all three kinds). The work took about 10 hours instead of 5. Nothing was committed or pushed; the file is untracked in my checkout.

One thing the file does not record: the gate settings, the wider CNNs and the forests with max_features .7 and 1 were given by hand through `--settings`.
