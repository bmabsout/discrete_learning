# The best window network and the best discrete circuit on the same bits, tuning data

Round 4, part 2 is done: the best window network now has 1.6 on the kept-out examples (2.2 before). For the final test I'd send that one and the 4096-gate circuit with the bank and constant sharpness (3.1).

**Window network.** All tuning data (data 7, 2000 kept-out examples, pool 16000), 8 new settings, 2 seeds each. All use `window --round 6 --encoding whole:4+pairs:2:1,2,3,4 --stride 1`. The base is width 256, window 8, rate 1e-3, 100 epochs, decay 1; each row lists only what differs from it.

| setting | train | held, seeds 1 / 2 | mean | the 2 added |
|---|---|---|---|---|
| base (round 3, 4 seeds) | 0.5-0.6 | 1.9 2.5 2.4 2.1 | 2.21 | 2.12 |
| window 5 | 0.4 | 2.1 / 2.1 | 2.12 | 1.95 |
| window 11 | 0.9 | 2.7 / 2.6 | 2.65 | 2.60 |
| width 512 | 0.1 | 1.9 / 1.8 | 1.85 | 1.70 |
| rate 3e-4, 200 epochs | 0.2 | 2.2 / 2.2 | 2.20 | 2.15 |
| 300 epochs | 0.0 | 1.9 / 2.1 | 2.00 | 2.00 |
| decay 4 | 6.4 | 6.0 / 6.7 | 6.38 | 6.25 |
| width 512, window 5 | 0.0 | 1.7 / 1.7 | 1.68 | 1.75 |
| **width 512, window 5, 300 epochs** | 0.0 | 1.7 / 1.6 | **1.62** | 1.50 |

The first six settings were fixed in advance. The last two were chosen from the held errors: first the combination of width 512 and window 5, then 300 epochs on top. The single errors come from the saved votes; the log rounds some of them differently in the last digit.

**For the final test**

1. Circuit: `circuit --round 6 --inputs .5 --window 8 --stride 1 --single --gates 4096 --pick 32 --steps 1000 --batch 2000 --encoding whole:4+pairs:2:1,2,3,4 --sharp0 1.4 --sharp 1.4`. It has the lowest mean of the four in part 1 (3.4 / 2.8), and needs about 5400 gates for its inputs instead of about 13000 with own comparisons. About 36 minutes per seed with 4 running at once.
2. Window network: `window --round 6 --encoding whole:4+pairs:2:1,2,3,4 --stride 1 --width 512 --window 5 --rate 1e-3 --epochs 300 --decay 1`. It has the lowest mean, and takes about 8 minutes per seed. With 100 epochs it is practically as good (1.68, a difference of about one example) in a third of the time.

Both get the same input bits. I'd use at least 3 seeds each, and register both the single errors and the added members.

**What I conclude:** on the same bits, the window network is about 1.5 points better than the best circuit (1.6 against 3.1), so more tuning of the network did not close the gap but widened it: in round 3 it was 2.2 against 3.6 for the best two-input circuit. Width clearly helped, and shorter windows helped a little. Longer windows and stronger decay hurt.

**What speaks against it**
- 2 seeds per setting, and 0.1 point is 2 examples. On 2000 examples the standard error is about 0.3 at 1.6% and 0.4 at 3.1%. The order of the top three networks, and of bank against own comparisons, is not established. The seeds share the same held examples, so they don't show this error.
- The same 2000 examples have been used to choose in rounds 3 and 4. The window network has now had 18 settings in total (10 before). Expect the final errors to be somewhat higher than these.
- Window 8 against window 5: the circuit still uses windows of 8, and I did not try 5 with 4096 two-input gates.
- The CNN (2.6 at width 256, 4 seeds) did not get this extra tuning. If it is in the final test too, its comparison with the window network is not a fair one.
- Width 512 was the widest tried and helped, so the network may not be at its best yet.

No files in the repository were changed (so no diff), nothing was committed, pushed or posted, and data seed 66 was not touched. None of my processes are still running.
