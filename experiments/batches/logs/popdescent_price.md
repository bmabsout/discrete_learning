# Can PopDescent choose the price of a split? (separate study, population_sharing.py)

```
RESULT: No. PopDescent did not reach the hand-set price, and success as defined beforehand was missed at both sizes. It works on ordinary curves with 2048 gates (20.3 % against 20.2 %). On half-mirrored curves its price collapses to 0.01-0.06 and it overfits. Side finding, probably more useful: with price 0.3, keeping the vote sharpness constant at 0.7 instead of raising it from 0.03 to 1 lowers the test error by 2.4 to 7.4 points in all four final settings.

== (a) TABLES ==

FINAL TEST, data seed 52, seeds 1 2 3, 4000 examples, 48000 gate-steps in total per run for every method. Seed 52 was not used before; settings, prediction and code hashes were written down first.
pop: 4 circuits, elite 2, 10 rounds, first half of the gate-steps; then the best circuit continues alone for the second half on all 4000 examples. 1000 held out in the first half, gate mutation 0.05*(1-fitness), no sharpness schedule.
random: the same without selection and mutation.
single: price 0.3, sharpness 1, the usual schedule. steady: price 0.3, constant sharpness 0.7 (my choice on seed 7).

% wrong on test data (seeds 1 2 3 | mean), final prices
gates 512, half mirrored
  pop     44.4 41.4 43.9 | 43.2   price 0.021 0.061 0.039   train 0.0 3.5 0.0
  random  44.0 39.7 47.9 | 43.9   price 0.073 0.35 0.081
  single  45.5 46.2 44.7 | 45.5
  steady  39.0 37.4 37.9 | 38.1
gates 512, ordinary
  pop     25.6 24.9 34.9 | 28.5   price 8.6 0.4 0.11
  random  27.3 24.8 26.9 | 26.3   price 0.49 0.4 0.43
  single  32.5 31.4 30.9 | 31.6
  steady  25.8 25.4 27.4 | 26.2
gates 2048, half mirrored
  pop     42.4 41.6 39.9 | 41.3   price 0.012 0.01 0.01     train 0.0 0.0 0.0
  random  43.1 44.1 42.7 | 43.3   price 0.023 0.017 0.044
  single  36.0 36.0 37.0 | 36.3
  steady  32.1 30.6 33.0 | 31.9
gates 2048, ordinary
  pop     20.8 20.1 20.0 | 20.3   price 0.71 5.7 1.7
  random  23.5 20.2 22.2 | 22.0   price 0.74 5.7 4.7
  single  23.6 21.5 22.6 | 22.6
  steady  20.8 19.7 20.2 | 20.2
Both curves together: 512 gates: pop 35.9, random 35.1, single 38.5, steady 32.2. 2048 gates: pop 30.8, random 32.6, single 29.5, steady 26.1.
Your baseline (b) "as many times larger" for the 512 gate population is the 2048 gate single run at the same gate-steps: 29.5 (steady 26.1) against 35.9.

Prices over the 10 rounds, final test: best circuit | geometric mean of the population
512 half 1:  .073 .073 .035 .035 .035 .035 .035 .035 .035 .021 | .88 .15 .14 .057 .04 .028 .035 .042 .044 .043
512 half 2:  .19 .38 .22 .061 .061 .061 .061 .061 .061 .061 | .28 .57 .29 .14 .13 .089 .11 .067 .048 .034
512 half 3:  .081 .018 .018 .018 .056 .056 .056 .056 .039 .039 | .52 .11 .15 .048 .059 .068 .053 .039 .05 .069
512 ord 1:   1.8 1.8 4.8 4.8 4.8 4.8 4.8 4.8 4.8 8.6 | .88 1.4 2.8 5.4 5.4 4.6 4.3 6.5 6.3 6.7
512 ord 2:   .19 .4 .4 .4 .4 .4 .4 .4 .24 .4 | .28 .28 .38 .34 .54 .34 .34 .38 .27 .3
512 ord 3:   .081 .073 .1 .11 .11 .15 .15 .11 .15 .11 | .52 .24 .24 .095 .098 .095 .099 .12 .098 .13
2048 half 1: .023 .023 .023 .023 .017 .017 .017 .017 .017 .012 | .091 .023 .024 .026 .03 .025 .014 .011 .012 .012
2048 half 2: .017 .017 .01 .01 .01 .01 .01 .01 .01 .01 | .61 .15 .065 .015 .01 .017 .012 .012 .016 .021
2048 half 3: .012 .01 .01 .01 .01 .01 .01 .01 .01 .01 | .09 .021 .015 .016 .022 .021 .017 .02 .012 .011
2048 ord 1:  .023 .74 .74 .74 .74 .52 .52 .52 .88 .71 | .091 .064 .19 .21 .41 .74 .6 .94 1.1 .73
2048 ord 2:  5.7 5.7 5.7 5.7 5.7 3.9 5.7 5.7 5.7 5.7 | .61 3.9 4.6 7.4 6.7 6.5 5.5 4.4 5.1 5.9
2048 ord 3:  4.7 4.7 4.7 3 4.7 4.7 1.4 1.4 1.7 1.7 | .09 .072 .41 1.7 3.1 2.3 1.8 2.6 2 2.3
(0.01 is the lower limit of the price.)

TUNING, data seed 7, 48000 gate-steps, 62 runs, ONE seed per column. h1, h2: half mirrored, seeds 1, 2; o1: ordinary, seed 1. "-": not run. 10 pop configurations were tried at 512 gates, 5 random ones, and 8 single settings (4 prices x 2 sharpness schemes; 0.7 is the only constant sharpness tried).
512 gates                                  h1    h2    o1    mean
 pop, usual schedule                       46.0  -     -
 pop, usual schedule, refit .3             44.6  -     -
 pop, no schedule                          42.1  42.4  29.8  38.1
 same, 5 rounds                            -     41.4  30.0
 same, 1000 held out                       -     40.2  28.2
 same, gate mutation .05                   -     39.5  28.9
 same, refit .3                            42.5  39.7  25.4  35.9
 refit .3, 1000 held out, mutation .05     42.4  41.3  28.1  37.3
 refit .5, 1000 held out                   43.0  39.9  26.7  36.5
 refit .5, 1000 held out, mutation .05     43.3  37.2  25.3  35.3  <- used for the test
 random, usual schedule                    49.6  -     -
 random, usual schedule, refit .3          46.4  -     -
 random, no schedule                       44.8  40.8  27.5  37.7
 random, refit .3                          42.4  39.6  26.0  36.0
 random, refit .5, 1000 held out           42.1  38.6  27.2  36.0  <- used for the test
 single, usual schedule, price .1          47.0  -     -
   price .3                                44.5  47.5  31.6  41.2
   price 1                                 43.6  -     -
   price 3                                 43.7  -     -
 steady (constant .7), price .1            42.8  -     36.6
   price .3                                39.6  38.8  25.8  34.7
   price 1                                 36.4  -     26.2
   price 3                                 43.2  -     24.9
2048 gates
 pop as tested                             42.8  41.3  21.3  35.1
 pop, usual schedule, refit .3             44.5  -     -
 random as tested                          34.5  42.9  24.9  34.1
 single, price .3, usual schedule          35.1  35.9  23.1  31.4
 steady, price .3                          30.1  31.5  21.1  27.6
(refit R: the last share R of all gate-steps goes to the best circuit alone, on all 4000 examples.)

== (b) CONCLUSIONS ==

Written down before the test: "I expect PopDescent to miss the best hand-set run (steady) by about 1 point at 512 gates and by more than 5 points at 2048 gates on half-mirrored curves, where its price collapses to about 0.01, and not to beat random settings clearly; success would be a mean test error, at each size averaged over both kinds of curves and 3 seeds, at most 1 point above the better of the two single runs and at least 1 point below random."

Outcome:
- Success: no. Against the better single run (steady) pop is 3.7 points worse at 512 gates and 4.7 at 2048. Against random it is 0.8 worse at 512 and 1.8 better at 2048.
- The prediction held for 2048 half mirrored (9.4 points behind, price 0.01) and for "no clear win over random". It was wrong for 512 gates: 3.7 points behind, not about 1.
- Pop does beat the single run on the usual schedule at 512 gates (35.9 against 38.5). I would NOT credit PopDescent: random settings get 35.1, and a constant sharpness explains more than the whole gain.

Likely cause of the collapse (interpretation, not isolated by an experiment): selection is greedy. Low prices reduce the held-out loss fastest in early rounds, so they win before their overfitting shows; after that few or no circuits with a high price are left. Random runs end at low prices on half-mirrored curves too, so the early or noisy held-out comparison is part of the problem, not only the mutation. On ordinary curves the choice of price works at 2048 gates.

What speaks against these conclusions:
- 3 seeds on one test data seed. The 512 ordinary result of pop depends on one bad seed (34.9). Pop against random is within the noise at 512 gates.
- "steady" was found by me by hand during this work, as a control. It is hand tuning on seed 7 and not in your original comparison. Without it, pop beats the given hand-set run at 512 gates and loses at 2048 (30.8 against 29.5).
- 0.3 is not shown to be the best price for constant sharpness: on seed 7, one seed each, price 1 was better on h1 and price 3 on o1. The gap to the best hand-set price may be larger than reported.
- Pop and random also vary the pick; the single runs have it fixed (4 at 512 gates, 8 at 2048).
- Equal gate-steps are not equal time: pop took more CPU time (512 gates: 489 s against 352 s for steady; 2048: 983 against 789), which favours pop.
- "Random" has the refit phase here, so it is stronger than your baseline (a) read literally. Without refit it had 37.7 on tuning data.
- The population still has settings of its own (size, rounds, held-out share, refit, mutation, ranges), so "no hand tuning left" is not reached either.
- The initial settings depend only on the run seed and the number of gates, so seeds 1 and 2 start from the same prices in the final test as in tuning.

Not tried: judging a price by continuing longer, a population of more than 4, larger budgets per circuit at 2048 gates, a higher lower limit of the price, the 1024 gate size, an ensemble of the population.

Incidents: the final batch hit its 2 hour limit with 44 of 48 runs logged. The 4 interrupted runs (2048, ordinary, seed 3) had printed nothing and were repeated with identical commands. No run failed.

Checks: data fingerprints match the README. learn() was changed to run in pieces (first, last); on random data with 6 sets of options the old version, the new one and the new one cut into 4 pieces give identical circuits. discover_sharing.py prints the same results before and after for 4 kinds of data. Both `check` modes pass.
Nothing was committed or pushed.
```
