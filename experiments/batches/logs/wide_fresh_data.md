# Many gates with reuse, fresh data: the search is the limit

# Report, part 1 of 3: the gate is not passed (a * b at most 1/4), so no square root

## Result

The same setting (K = 96, fresh=64 both=4, data=fresh, 360 s) solves a + b + c 4/4 and a * b 0/4. At 1080 s, a * b reaches 1/4. The gate needs at least 3/4 on both, so I did not go on to the square root.

What limits a * b at K = 96 is the search, not memorizing. With fresh data, which cannot be memorized, the runs fall short of fitting even their own training lengths:
- At 360 s, 18–54% of common-set numbers are wrong.
- At 1080 s, 0–32% are wrong.
- Right answers at 12 bits rise with time on 3 of 4 seeds.
- With all 256 four-bit pairs as fixed training, 3 of 4 runs don't even fit the 4-bit table (4–41% wrong).

So my earlier claim that "K = 96 memorizes" is only half right. With 147 pairs, the circuit fits the sample without the rule. With the full table, fitting would need the rule, and the search does not find it in this time.

## Predictions (r7/PREDICTION.txt, written before each step) and outcomes

| prediction | outcome |
|---|---|
| fresh a * b: 2/4 or better | wrong: 0/4 |
| all4: at most 1/4, by fitting 4 bits and failing at 8 and 12 | count right (1/4), reason wrong: 3 runs don't fit 4 bits |
| a + b + c fresh: 3/4 | 4/4 |
| a * b at 1080 s: more right at 12 bits than at 360 s on 3/4 seeds, at most 2/4 solved | both held (3/4 seeds; 1/4 solved) |

Before any run I amended one thing: fresh data uses 64 new numbers per length, drawn again every 30 s. With 512 per length a run got only about 900 steps in 360 s, against about 8,500 for fixed data. The kept circuit is chosen on a separate common set of 512 numbers per length (seed + 10^6). The checkers draw their own numbers; at 4 bits they test all 256 pairs, which necessarily include training pairs.

## Tables, seeds 900–903

Setup: K = 96, 13 votes, fresh=64 both=4, 1 thread per run, 4 runs at a time. Fresh data has operands of 2–6 bits side by side, and a step is accepted on the batch it was computed on.

a * b, products right at 4 / 8 / 12 bits (of 256 / 1001 / 1001):

| run | 900 | 901 | 902 | 903 | solved |
|---|---|---|---|---|---|
| fresh, 360 s | 249/444/84 | 249/757/573 | 229/351/58 | 236/627/346 | 0/4 |
| all4 (fixed, mult=4), 360 s | 248/320/42 | 161/127/11 | **256/1001/1001** | 236/263/26 | 1/4 |
| fresh, 1080 s | **256/1001/1001** | 256/824/464 | 250/353/32 | 249/870/805 | 1/4 |

Slots used and common-set numbers wrong, a * b:

| run | 900 | 901 | 902 | 903 |
|---|---|---|---|---|
| fresh, 360 s | 95 / 38% | 85 / 18% | 96 / 54% | 48 / 41% |
| all4, 360 s | 84 / 4% | 48 / 41% | 22 / 0% | 80 / 9% |
| fresh, 1080 s | 21 / 0% | 54 / 7% | 95 / 32% | 37 / 14% |

a + b + c with fresh data, 360 s: 4/4. Every seed got 1004 of 1004 right at 12, 16, 64 and 200 bits, using 35, 42, 39 and 39 slots, with 0% of the common set wrong.

Every solved circuit so far uses 21–42 slots of 96 (a * b 21 and 22; a + b + c 35–42). Every failed a * b run with 85–96 slots used is stuck.

## What speaks against this

- Single solves (1/4) are within seed noise.
- The 1080 s runs are 3× the time of the gate, so "the search is too slow" rests on one doubling of right answers at 12 bits, not on a solved rate.
- I didn't vary K for a * b on fresh data. Whether K = 24 or 48 does better there is open; at K = 24 on fixed data it was 3/4.

## What I would try next (not done)

a * b, fresh data, K = 24 and 48, same time. In every run here, a solution uses few slots. A large K mostly gives room to grow tangled circuits, which then get stuck.

## Files (new and untracked in experiments/; parts 2 and 3 carry the text)

| file | bytes | sha256 |
|---|---|---|
| wide_descent.py | 21992 | 9170bf2d5ddba82b47bb69fe7932d2da3564747642e521d7be0e5ebe0557792e |
| wide_search.py (new: mult, cper) | 4454 | 375dd51f79367018908027c1349a2746655116abeac3c6adc712454f4c6bc5b3 |
| check_root_wide.py | 2747 | 00a0e07caee6118e2b680f13f55bb77ddf308694750e8016dd32c8138b46a0c9 |
| check_sum_wide.py | 1852 | 0ca395dd5176646c538f5c2d3d65f5d89faf7e0ef3845253e14f3ae6ce575973 |
| check_product_wide.py | 2418 | dca21f0c76b8362a4cbbef885aaf1145755ebb7d559a804701f6d4206ea26040 |

Checks run in experiments/:
- `python wide_descent.py check` passes.
- check_sum_wide and check_product_wide reproduce the solved runs.
- wide_search with data=fresh runs.

To reproduce the a + b + c row: `python wide_search.py 'a + b + c' K=96 fresh=64 both=4 seconds=360 seed=900 data=fresh top=6 per=64 cper=512 save=x.npz`, then `python check_sum_wide.py x.npz`.

No commits, pushes or posts.
