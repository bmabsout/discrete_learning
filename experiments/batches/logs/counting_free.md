COUNTING GATES THAT CHOOSE THEIR OWN COMPARISONS, part 1 of 4: results (2: logs, 3 and 4: diff of counting.py)

ANSWER
It works, on tuning data. With no prepared inputs at all, 1024:8:1 at 10000 steps gets 3.25 % and 3.45 % wrong in its two main variants, against 4.40 % for the ready-made bank on the same 6-bit numbers (4.35 % on real numbers, your runs). 512:8:1 at 4000 steps: 3.40 % and 3.75 %, against 5.25 % (4.85 % on real numbers) and 10.90 % for plain thresholds. Two seeds each, data 7, settings compared on its test curves, no fresh data.

FULL LENGTH, 1024:8:1, votes 64, 10000 steps, --round 6, test % (seeds 1, 2)
free, --free 32:7, whole comparison inside the window of 8 | 3.45 (3.4, 3.5) | train 1.35 | 340 comparators | 1886 s
free, --free 0:7 --beyond, all comparisons tried | 3.25 (3.4, 3.1) | train 1.35 | 347 comparators | 1818 s
free with bends, --free 32:7 --beyond --forms one,pair,bend | 3.30 (3.5, 3.1) | train 1.15 | 1208 comparators | 1971 s
ready-made bank | 4.40 (3.9, 4.9) | train 1.95 | 1650 s
half the gates, 512:8:1, votes 32, 10000 steps, --free 32:7 | 3.65 (4.1, 3.2) | train 2.0 | 290 comparators | 1290 s

512:8:1, votes 32, 4000 steps, --round 6, test % (seeds 1, 2)
plain thresholds, levels:32 | 10.90 (10.7, 11.1)
ready-made bank | 5.25 (5.0, 5.5)
control, levels:16+compare:16:1,2,3,4,5,6 | 5.75 (5.3, 6.2)
free alone, 32:7, inside the window | 3.75 (3.5, 4.0)
free alone, 32:7 --beyond | 4.25 (4.2, 4.3)
free alone, 0:7 --beyond | 3.40 (3.6, 3.2)
free 32:7 --beyond + levels:32 | 4.65 (4.9, 4.4)
free 32:7 --beyond with bends | 4.15 (3.8, 4.5)
free 32:7 --beyond with bends, sums of 3, slopes | 4.30 (4.1, 4.5)

FIRST LOOK, 1000 examples, 1000 steps, seed 1, test %
levels:32 14.9 | bank 9.3 | free 32:7 6.7 | 32:7 --beyond 6.9 | 8:7 --beyond 6.7 | 0:7 --beyond 6.0 | 32:7 --beyond --change .5 6.5 | 32:7 --beyond + levels:32 6.7

WHY IT HELPS
- Not a wider view. The bank anchors its first number in the window, so slope:3 reaches 5 places past it: a gate with window 8 sees 13 places. The free gates of the first row see only 8, and are still better.
- Not more lags. The control with ready-made lags 1 to 6 is no better than the bank (5.75 against 5.25).
- What remains: thresholds on every whole number instead of 16 quantiles, and the search for the best threshold together with the gate's own wires. I have not separated these two. A ready-made bank with all thresholds of all lags would do it.

WHAT IT CHOOSES (1024 gates, all comparisons offered equally often, seed 1; seed 2 alike)
wires on inputs, of 2966: x>=t 810, lag 1 591, lag 2 419, lag 3 243, lag 4 297, lag 5 250, lag 6 356
- Lag 1 is preferred: 1.6 times the average of the lags. Lag 2 follows, then lag 6, the longest allowed, so longer ones may be worth a try. In the runs with random draws the falling numbers mostly mirror what is offered: inside the window, short lags are drawn more often.
- Thresholds of the differences are spread around 0, with the middle half between about -11 and 13 of 64. Only 8 to 22 % are within 3 of 0, so it rarely asks just "rising or falling?" but "by this much?".
- Plain thresholds make up 27 % of the input wires, middle half 21 to 41.
- Only a partial rediscovery of our slopes. Of the 696 gates with two or more differences, 66 have two of the same lag and direction at neighbouring offsets, which is roughly what an averaged slope does. 89 use one lag only; most mix lags. I did not compute how often that happens by chance.
- Offered bends, it uses them on 41 % of the input wires, but the error stays the same (3.30 against 3.25), at five times the gates.
- Offered levels:32 as well, it uses 5 to 8 prepared bits. So 4.65 against 4.25 there is probably noise between runs, which tells you how large that noise is.

COST in two-input gates (Net, equal parts built once)
per place of the curve, each comparator built once: free 32:7 4078 and 4248, free 0:7 4287 and 4237, with bends 22369 and 21332
the whole ready-made bank: 2414 for 112 bits (109 different); control 1903; levels:32 70
- So the better error costs about 1.7 times the comparison gates of the bank. That compares comparators in use with the complete bank; I didn't save the bank circuits, so what they use of it is unknown.
- Built separately for one window: 12848 (32:7) and 18257 (0:7), seed 1. The counting gates themselves are not included.
- Many gates are dead: in the free 1024 runs I looked at, 324 to 453 of the 1024 hidden gates reach a vote. The vote gates read many inputs directly. I didn't check this for the bank.

WHAT SPEAKS AGAINST THE RESULT
- Two seeds, one data set, and the settings were compared on the same 2000 test curves. The best of several settings is flattered. One percentage at 3.5 % has a standard error of about 0.4 points from the test curves alone.
- At full length the worst free run is 3.5 and the best bank run 3.9, so the gap between single runs can be small.
- The order among the free variants is not settled: 3.25, 3.30 and 3.45 are the same within noise. 32:7 --beyond was the weakest plain variant at 4000 steps; I did not run it at full length.
- Rounding may handicap the bank: averaged slopes tie exactly with their quantile thresholds, and float noise decides. Hence your real-number runs as a second baseline.
- Free gates see many more candidates per step. In seconds the cost is small: 10 to 14 % at full length with 4 jobs side by side.
- Training error is lower too (1.35 against 1.95), so part of it is simply a better fit.

SETTINGS TRIED: 22, 8 short with one seed, 9 at 4000 steps, 5 at 10000 steps, 36 runs in all, none left out. Same data throughout. --grid other than 1, other widths, --slots and more than one layer are untested in learning runs.

THE CODE
- `--free draws:width` (0 draws: all), `--forms`, `--beyond`, `--change`, `--grid`, `--slots`, `--round`, `--keep`. A comparator is an input channel, so gates share it at any offset; equal ones are one channel; the direction is fixed (x_j - x_i with i < j) because wires can be inverted.
- Exact gain: one histogram per comparison, split by the 2^k values of the gate's own wires. It gives every threshold for every replaced wire, plain or inverted, with the gate's threshold moved by -1, 0 or 1. Time and memory grow with 2^k, so it suits about 8 wires at most.
- `counting.py check` passes: bits against plain loops; windows; gains against direct evaluation, and none of 1560 other choices better; slots always hold the bits of their units, also when slots are used again; 300 comparators built from two-input gates.
- Off by default. Old and new file print the same for one 300-step run with two hidden layers, losses and errors at 10 points.

FILES, sha256
5646dcbaed3b6f109c0f3b6f4423a0c16d9644e1f266a3dcc3cdbf1c0366f930  counting.py after the diff
b069a78f56640e29c950aa9c8ce1eded5be91cd6cd75e356ce2ceff173712079  counting.diff (against c3aae96)
7d736608acd259077c3accfa38103a8c1f2177182e1d7731553aa06cefcf14b4  trial1.txt
a9eda1a0656efb8dc0bb67a8535c687e57b7e028c1a75bf4154692738701565e  free512.txt
83cd70eb98764aa0cb256229bb8917c635768bf96cbb40c8e5fd30a6b82ded70  free1024.txt
(in the logs only the folder in --keep is shortened to kept/)
Nothing committed, pushed or posted. counting.py is changed but uncommitted in my checkout.

Part 2 of 4: complete logs

=== trial1.txt
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --examples 1000 --steps 1000 --round 6 --encoding levels:32 || positions [33, 33] | seed 1 | wrong: train   0.6% test  14.9% | 832 shared gates with 4 wires | 103 s
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --examples 1000 --steps 1000 --round 6 || positions [33, 33] | seed 1 | wrong: train   0.0% test   9.3% | 832 shared gates with 4 wires | 107 s
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --examples 1000 --steps 1000 --round 6 --encoding none --free 32:7 --beyond || positions [33, 33] | seed 1 | wrong: train   0.0% test   6.9% | 832 shared gates with 4 wires | 132 s | 314 comparators on 1668 wires, 3943 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --examples 1000 --steps 1000 --round 6 --encoding none --free 32:7 || positions [33, 33] | seed 1 | wrong: train   0.0% test   6.7% | 832 shared gates with 4 wires | 136 s | 292 comparators on 1712 wires, 3711 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --examples 1000 --steps 1000 --round 6 --encoding none --free 32:7 --change .5 --beyond || positions [33, 33] | seed 1 | wrong: train   0.0% test   6.5% | 832 shared gates with 4 wires | 125 s | 313 comparators on 1714 wires, 4008 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --examples 1000 --steps 1000 --round 6 --encoding none --free 0:7 --beyond || positions [33, 33] | seed 1 | wrong: train   0.0% test   6.0% | 832 shared gates with 4 wires | 135 s | 314 comparators on 1761 wires, 3991 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --examples 1000 --steps 1000 --round 6 --encoding none --free 8:7 --beyond || positions [33, 33] | seed 1 | wrong: train   0.0% test   6.7% | 832 shared gates with 4 wires | 121 s | 307 comparators on 1742 wires, 3948 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --examples 1000 --steps 1000 --round 6 --encoding levels:32 --free 32:7 --beyond || positions [33, 33] | seed 1 | wrong: train   0.0% test   6.7% | 832 shared gates with 4 wires | 131 s | 302 comparators on 1620 wires, 3842 two-input gates per place | 12 prepared bits on 12 wires

=== free512.txt
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --seeds 1 || positions [33, 33] | seed 1 | wrong: train   2.7% test   5.0% | 832 shared gates with 4 wires | 397 s
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding levels:32 --seeds 1 || positions [33, 33] | seed 1 | wrong: train   7.6% test  10.7% | 832 shared gates with 4 wires | 411 s
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding none --free 32:7 --beyond --keep kept/f32b --seeds 1 || positions [33, 33] | seed 1 | wrong: train   2.3% test   4.2% | 832 shared gates with 4 wires | 481 s | 315 comparators on 1514 wires, 3948 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding none --free 32:7 --keep kept/f32 --seeds 1 || positions [33, 33] | seed 1 | wrong: train   1.9% test   3.5% | 832 shared gates with 4 wires | 497 s | 304 comparators on 1490 wires, 3847 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding levels:16+compare:16:1,2,3,4,5,6 --seeds 1 || positions [33, 33] | seed 1 | wrong: train   3.1% test   5.3% | 832 shared gates with 4 wires | 368 s
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding levels:32 --free 32:7 --beyond --keep kept/f32b_plain --seeds 1 || positions [33, 33] | seed 1 | wrong: train   2.3% test   4.9% | 832 shared gates with 4 wires | 442 s | 310 comparators on 1508 wires, 3939 two-input gates per place | 5 prepared bits on 5 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding none --free 32:7 --beyond --forms one,pair,bend --keep kept/bend --seeds 1 || positions [33, 33] | seed 1 | wrong: train   1.9% test   3.8% | 832 shared gates with 4 wires | 483 s | 749 comparators on 1507 wires, 14816 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding none --free 0:7 --beyond --keep kept/f0b --seeds 1 || positions [33, 33] | seed 1 | wrong: train   1.9% test   3.6% | 832 shared gates with 4 wires | 505 s | 307 comparators on 1453 wires, 3949 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding none --free 32:7 --beyond --forms one,pair,bend,sum,slope --keep kept/all --seeds 1 || positions [33, 33] | seed 1 | wrong: train   2.1% test   4.1% | 832 shared gates with 4 wires | 533 s | 923 comparators on 1461 wires, 15155 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding none --free 32:7 --beyond --keep kept/f32b --seeds 2 || positions [33, 33] | seed 2 | wrong: train   1.9% test   4.3% | 832 shared gates with 4 wires | 481 s | 311 comparators on 1572 wires, 3975 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --seeds 2 || positions [33, 33] | seed 2 | wrong: train   2.8% test   5.5% | 832 shared gates with 4 wires | 369 s
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding none --free 32:7 --keep kept/f32 --seeds 2 || positions [33, 33] | seed 2 | wrong: train   1.9% test   4.0% | 832 shared gates with 4 wires | 460 s | 295 comparators on 1556 wires, 3789 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding levels:32 --seeds 2 || positions [33, 33] | seed 2 | wrong: train   8.6% test  11.1% | 832 shared gates with 4 wires | 309 s
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding levels:16+compare:16:1,2,3,4,5,6 --seeds 2 || positions [33, 33] | seed 2 | wrong: train   3.0% test   6.2% | 832 shared gates with 4 wires | 347 s
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding levels:32 --free 32:7 --beyond --keep kept/f32b_plain --seeds 2 || positions [33, 33] | seed 2 | wrong: train   2.3% test   4.4% | 832 shared gates with 4 wires | 432 s | 303 comparators on 1565 wires, 3873 two-input gates per place | 8 prepared bits on 9 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding none --free 0:7 --beyond --keep kept/f0b --seeds 2 || positions [33, 33] | seed 2 | wrong: train   1.8% test   3.2% | 832 shared gates with 4 wires | 455 s | 309 comparators on 1504 wires, 3945 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding none --free 32:7 --beyond --forms one,pair,bend --keep kept/bend --seeds 2 || positions [33, 33] | seed 2 | wrong: train   1.4% test   4.5% | 832 shared gates with 4 wires | 450 s | 740 comparators on 1510 wires, 14511 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --round 6 --encoding none --free 32:7 --beyond --forms one,pair,bend,sum,slope --keep kept/all --seeds 2 || positions [33, 33] | seed 2 | wrong: train   2.3% test   4.5% | 832 shared gates with 4 wires | 461 s | 921 comparators on 1441 wires, 14633 two-input gates per place | 0 prepared bits on 0 wires

=== free1024.txt
counting.py learn --data 7 --single --wires 4 --layers 1024:8:1 --votes 64 --steps 10000 --round 6 --encoding none --free 0:7 --beyond --keep kept/big_f0b --seeds 1 || positions [33, 33] | seed 1 | wrong: train   1.4% test   3.4% | 1664 shared gates with 4 wires | 1751 s | 347 comparators on 2966 wires, 4287 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 1024:8:1 --votes 64 --steps 10000 --round 6 --encoding none --free 32:7 --keep kept/big_f32 --seeds 2 || positions [33, 33] | seed 2 | wrong: train   1.5% test   3.5% | 1664 shared gates with 4 wires | 1881 s | 346 comparators on 3194 wires, 4248 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 1024:8:1 --votes 64 --steps 10000 --round 6 --encoding none --free 0:7 --beyond --keep kept/big_f0b --seeds 2 || positions [33, 33] | seed 2 | wrong: train   1.3% test   3.1% | 1664 shared gates with 4 wires | 1884 s | 346 comparators on 3065 wires, 4237 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 1024:8:1 --votes 64 --steps 10000 --round 6 --encoding none --free 32:7 --keep kept/big_f32 --seeds 1 || positions [33, 33] | seed 1 | wrong: train   1.2% test   3.4% | 1664 shared gates with 4 wires | 1890 s | 333 comparators on 3206 wires, 4078 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 10000 --round 6 --encoding none --free 32:7 --keep kept/long_f32 --seeds 1 || positions [33, 33] | seed 1 | wrong: train   2.1% test   4.1% | 832 shared gates with 4 wires | 1297 s | 295 comparators on 1481 wires, 3789 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 1024:8:1 --votes 64 --steps 10000 --round 6 --seeds 1 || positions [33, 33] | seed 1 | wrong: train   1.8% test   3.9% | 1664 shared gates with 4 wires | 1527 s
counting.py learn --data 7 --single --wires 4 --layers 1024:8:1 --votes 64 --steps 10000 --round 6 --seeds 2 || positions [33, 33] | seed 2 | wrong: train   2.1% test   4.9% | 1664 shared gates with 4 wires | 1772 s
counting.py learn --data 7 --single --wires 4 --layers 1024:8:1 --votes 64 --steps 10000 --round 6 --encoding none --free 32:7 --beyond --forms one,pair,bend --keep kept/big_bend --seeds 1 || positions [33, 33] | seed 1 | wrong: train   1.1% test   3.5% | 1664 shared gates with 4 wires | 1884 s | 1246 comparators on 3095 wires, 22369 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --steps 10000 --round 6 --encoding none --free 32:7 --keep kept/long_f32 --seeds 2 || positions [33, 33] | seed 2 | wrong: train   1.9% test   3.2% | 832 shared gates with 4 wires | 1283 s | 285 comparators on 1532 wires, 3649 two-input gates per place | 0 prepared bits on 0 wires
counting.py learn --data 7 --single --wires 4 --layers 1024:8:1 --votes 64 --steps 10000 --round 6 --encoding none --free 32:7 --beyond --forms one,pair,bend --keep kept/big_bend --seeds 2 || positions [33, 33] | seed 2 | wrong: train   1.2% test   3.1% | 1664 shared gates with 4 wires | 2057 s | 1170 comparators on 3021 wires, 21332 two-input gates per place | 0 prepared bits on 0 wires
