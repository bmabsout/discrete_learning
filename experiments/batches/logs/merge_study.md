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
