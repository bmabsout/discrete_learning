# Merging against splitting: a separate study (data seed 54, 3 seeds, choices frozen on seed 7)

"pool": positions learn apart for 30% of the steps, then one pattern is built from the best voting gates (with
all gates that feed them) of all 13 positions, then the usual descent lets gates split off. Price 0.3, --free-pattern.
Mean objective / percent wrong; M = half mirrored, O = ordinary.

| examples, gates, steps | split (--together) | pool | best single circuit |
|---|---|---|---|
| 4000, 512, 3000, M | 4042 / 46.3 | 3915 / 45.5 | 4079 / 45.8 |
| 4000, 512, 3000, O | 3058 / 34.2 | 2832 / 33.0 | 3020 / 33.4 |
| 4000, 2048, 5000, M | 2521 / 37.6 | 2556 / 37.1 | 2484 / 36.2 |
| 4000, 2048, 5000, O | 1508 / 24.3 | 1453 / 24.4 | 1500 / 23.8 |
| 16000, 512, 3000, M | 14738 / 31.4 | 14040 / 30.5 | |
| 16000, 512, 3000, O | 12326 / 27.3 | 11501 / 26.2 | |
| 4000, 512, 9000, M | 3759 / 47.8 | 3578 / 45.0 | |
| 4000, 512, 9000, O | 2730 / 33.2 | 2588 / 31.6 | |

Its criterion, written down before seed 54 was used (lower objective in 3 of 4 cells and 9 of 12 pairs at 4000
examples), was met: 3 of 4 and 10 of 12. Merging gate by gate stayed worse than splitting, also with matching.
Not tested there: several shared starts pooled the same way.

It also questioned our earlier gap of 11898 against 20446. Rightly: those merging runs used --ramp and the
splitting runs did not. The prediction `start_together` is marked uninformative; `ramp_fix.txt` repeats it cleanly.

## What helps: the time apart, or choosing among parts? (data seed 63, 512 gates, 3 seeds, registered)

| | split | pool of 13 circuits that learned apart | pool of 3 shared starts, same steps |
|---|---|---|---|
| ordinary | 2955 / 34.7 | 2705 / 32.2 | 2781 / 32.2 |
| half mirrored | 3885 / 47.1 | 3776 / 45.3 | 3766 / 45.4 |

Prediction `pool_starts_63` (apart is better) failed: 3 of 6 pairs. Choosing among parts is what helps; it beats
plain splitting in 12 of 12 pairs. Pooling several times (--cycles 2 or 3, tuning data, one seed) did not help:
2796 and 3001 against 2734 and 2736 for pooling once after 60% and 30% of the steps.

## The first comparison without its mistake (tuning data, 16000 examples, 512 gates, one seed, objective at price 0.3)

| start | in order | in order, price grows (--ramp) | scrambled | scrambled, price grows |
|---|---|---|---|---|
| shared | 11898 | 14660 | 17218 | 18914 |
| apart | 12521 | 20446 | 18288 | 22745 |

Like with like, starting shared is 5 to 6% better with a constant price and 28 and 17% with a growing one.

## With 2048 gates and better input bits the gain from pooling is gone (tuning data, 2 seeds, objective / percent wrong)

| | split | pool, learned apart | pool, 3 shared starts |
|---|---|---|---|
| ordinary | 494 / 10.2 | 479 / 9.0 | 515 / 9.5 |
| half mirrored | 1400 / 22.3 | 1623 / 22.1 | 1455 / 21.4 |
| scrambled | 2792 / 48.0 | 2871 / 47.8 | 2935 / 48.9 |

So pooling helps small circuits (512 gates). Size and inputs changed together here, so which of them matters is open.
