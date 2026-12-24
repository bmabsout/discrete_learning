# Many gates with reuse: fresh gates as candidates

# Final report, round 4: the regression is not reached, so I stopped there

## Result

With two-gate moves, the wide engine solves a + b + c 4/4 at K = 96, and a * b 3/4 at K = 24. No setting reaches 4/4 on both tasks at either K within the roughly 90 minutes (13:52 to 15:26 UTC). As you asked, I stopped there: no square-root trend and no own-gates comparison. The square-root finals I had started before your redirect were stopped after K = 48 and never checked; I report none of their numbers.

The two failures have different causes:
- K = 24, a + b + c: the search stalls. Runs stay at 13–50% of the common set wrong.
- K = 96, a * b: the circuit memorizes. It fits the training numbers (seed 901: 0 wrong) using 58–93 slots, and gets only 2–43 of 1001 12-bit products right. The one K = 96 a * b run that did generalize, a trial on seed 900, used 24 slots.

So reuse alone does not stop a wide cell from fitting the fixed training set of a * b without the rule. That bears on your question: at K = 96, wider cells did not dilute the search with fresh gates, but they did memorize.

## Regression table

Seeds 900–903, training data from repeat_exchange, 1 thread per run, 4 runs at a time. A run counts as solved if every tested length is fully right (check_sum_wide 12/16/64/200 bits, check_product_wide 4/8/12 bits). Each list shows, per seed, the fewest right at any tested length (out of 1004 for sums; out of 256 at 4 bits or 1001 at 8 and 12 bits for products).

| moves | s | K | a + b + c | a * b |
|---|---|---|---|---|
| single-gate only (earlier) | 120 | 24 | 2/4 | 1/4 |
| single-gate only, heat 3 single (earlier) | 120 | 96 | 0/4 | 0/4 |
| fresh=64 | 120 | 24 | 2/4 [3,3,1004,1004] | 2/4 [256,54,30,256] |
| fresh=64 | 120 | 96 | 2/4 [8,1004,54,1004] | 0/4 [21,12,8,9] |
| both=4 | 120 | 24 | 0/4 [23,380,383,0] | 1/4 [10,256,33,12] |
| both=4 | 120 | 96 | 1/4 [3,5,4,1004] | 0/4 [11,18,78,11] |
| fresh=64 both=4 | 120 | 24 | 2/4 [3,1004,424,1004] | 1/4 [251,256,21,255] |
| fresh=64 both=4 | 120 | 96 | 2/4 [840,1004,1004,3] | 0/4 [12,19,50,3] |
| fresh=64 both=4 | 360 | 24 | 1/4 [3,50,488,1004] | 3/4 [256,256,20,256] |
| **fresh=64 both=4** | **360** | **96** | **4/4** [all 1004] | **0/4** [16,2,43,2] |
| fresh=64 both=4, priced=1 | 360 | 24 | 1/4 [4,1004,75,4] | 2/4 [256,23,11,256] |
| fresh=64 both=4, priced=1 | 360 | 96 | 2/4 [1004,3,1004,3] | 0/4 [11,11,11,148] |

Footnotes:
- At K = 24, a * b products are 4 bits wide, so 256 means fully right there; the later lengths decide.
- priced=1 means the step itself pays price × (2 ln codes + ln 16) per used slot, not only the selection of the kept circuit.
- The ablations of each move alone at 360 s were stopped to make room for the priced runs, so the only ablations are at 120 s.

Diagnostic runs outside the table (a * b, K = 96, seed 900, fresh=64 both=4):
- 360 s: fully right at 4/8/12 bits, 24 slots.
- 120 s with 5 votes: 137 of 1001 right at 8 bits.
- 120 s with sharp=3: 82 right.
- 120 s with pick=48: 126 right.

## What each move contributes

These counts are from the 120 s runs at K = 96, a + b + c, seed 903, which was stuck at chance before (87% wrong):
- Fresh gates alone (fresh=16) take that seed to 28–38% wrong; fresh=64 takes it to 0% wrong on the training set.
- Both wires at once alone (both=4): also 0% wrong.
- Together, 0% wrong.

Over the 360 s combined runs at K = 96, kept changes split as follows:
- 22–49% include a fresh gate.
- 1–2% change both wires.
- The rest are ordinary single-wire changes.

So fresh gates do most of the work. Both-wires moves are rare but each one is a step that single-wire moves cannot take.

Across the 120 s grid, neither move alone beats the other consistently. Both turn the stuck a + b + c state into a solvable one, and this partly answers your parity question: a fresh gate does get a direct gain on the 3-input parity. What neither fixes is a * b memorizing at K = 96. Putting the price into each step makes things worse there: 0/4, with 19–33 slots but 25–62% of products wrong.

## What speaks against this

- Seeds alone change a lot: the same settings give 2/4 or 4/4 on a + b + c. The 4/4 row is one batch of 4 seeds, not a confirmed rate.
- 360 s is 3× the time replica exchange gets. At 120 s, K = 96 lags because it takes fewer steps (about 2,000–5,000 against 5,000–8,000 at K = 24).
- The a * b memorizing diagnosis rests on slot counts and training error from the logs. I did not test it directly, for example with more training numbers.
- Engine bugs are unlikely: `wide_descent.py check` passes in the experiments folder (5 circuits; loss, wrong answers and flip effects agree with plain numpy to 1e-4).

## Files

These are new and untracked in experiments/. Nothing is committed.

| file | sha256 |
|---|---|
| wide_descent.py (engine with fresh gates and both-wire moves) | 9170bf2d5ddba82b47bb69fe7932d2da3564747642e521d7be0e5ebe0557792e |
| wide_search.py (options fresh, both, priced, inputs, own, top) | fbc8c8b4eea596649e0cc0b9f2723f2610c174dbe8745fe177cc97fafcbed816 |
| check_root_wide.py | 00a0e07caee6118e2b680f13f55bb77ddf308694750e8016dd32c8138b46a0c9 |
| check_sum_wide.py | 0ca395dd5176646c538f5c2d3d65f5d89faf7e0ef3845253e14f3ae6ce575973 |
| check_product_wide.py | dca21f0c76b8362a4cbbef885aaf1145755ebb7d559a804701f6d4206ea26040 |

To reproduce the bold row: `python wide_search.py 'a + b + c' K=96 data=fixed fresh=64 both=4 seconds=360 seed=900 save=x.npz`, then `python check_sum_wide.py x.npz`.

## Next step I'd suggest

Run a * b at K = 96 with more training numbers per length, or with freshly drawn numbers (data=fresh). It's a cheap way to tell whether the K = 96 failure is memorizing. If it is, the square-root measurement with fresh data, which is what the round asked for, would no longer have this problem, because fresh data can't be memorized.

No commits, pushes or posts.
