# Third report, part 1 of 3: three-input gates

**Result: 0 of 4 for every method** on seeds 908–911 (20 min, 1 thread per batch), so no method succeeded.
- Three-input gates do about as well as two-input gates with the same 24 slots.
- Two-input gates with 48 slots do best on every partial measure, which points to capacity, not the operator.
- The diagnosis says why. The bigger operator shortens the path to the right circuit, but the right step is as invisible to the first-order gradient as before, and now among 30 times more candidates.

## 1. The reference in three-input gates (gate3_reference.py)

12 gates against 16, of which 9 are outside the vote buffers:
- R, D: an OR of two signals each
- P: a buffer
- x = b ^ D
- borrow: bo = b ^ ((b ^ D) & ~(b ^ R)), one gate on (g1.bo, R, D)
- dec = g1.dec | (in01 & g2.bo)
- Rn = g2.R ^ (g2.x & ~dec), the choice between subtracting and keeping
- m = in21 & ~dec
- Qn = g3.P | m

The 3 extra votes are buffers of m. I didn't get below 9: x must exist on its own because the next row reads it through g2.x, and P is needed because Qn reads g3.P.

check_root3.py shares no code with the search. It gives 256/256 at 8 bits and 1004/1004 at 24 and 32 bits.

Energy at the honest price, on root_data's common set for seed 904. The price is 0.2 × description; a three-input gate's description is 3 ln(codes) + ln 256 = 20.1 nats, a two-input gate's is 12.5.

| reference | loss | gates × price | total | wrong |
|---|---|---|---|---|
| two-input (16 gates) | 1040 | 16 × 2.50 = 40 | **1080** | 0 |
| three-input (12 gates) | 1040 | 12 × 4.03 = 48 | **1088** | 0 |

Practically equal: the objective neither gains nor loses from the bigger operators.

## 2. Diagnosis

### Rank of the right repair (gate3_barrier.py rank)

Setup:
- One damaged gate, with 256 cases of 10-bit numbers.
- 36 damage cases per loss: 4 seeds, each of the 9 core gates once.
- A triple's value is the first-order value of its best table, from the exact flip effects of the slot in every cell. The right gate is scored with its own table.
- Each slot has between 198k and 333k triples.

| loss | median rank, as share of all triples | right repair in the best 64 | in the best 1000 |
|---|---|---|---|
| summed | 0.6–1.0 per slot (for slots R, dec, m and Qn: 1.0, i.e. last) | 1 of 36 | 3 of 36 |
| up to the first mistake | 0.36 (per-slot medians 0.001–1.0) | 4 of 36 | 6 of 36 |

- This is as bad as with two-input gates (median 5886 of about 6000 pairs), with over 30 times more candidates.
- The first-order value of the right gate is often negative. Changing one slot changes it in every cell at once, and the single-flip effects don't add up to that.
- So the wider operator doesn't make the right step visible to the gradient.

### Repair by steepest descent (gate3_barrier.py steep)

Setup:
- 256 cases of 10-bit numbers.
- At each step, for every free slot in use, all triples are screened by first-order value and the best 64 are scored exactly. The best change over all slots is taken, for up to 30 steps.
- Success means right on 200 random 12-bit numbers (check_root3.py).

| damaged gates | 1 | 2 | 4 |
|---|---|---|---|
| three-input, recovered | 1 of 8 | 0 of 8 | 0 of 8 |
| two-input (last report, exact best over all pairs) | 8 of 8 | 0 of 8 | 0 of 8 |

- Caveat: this is not the same test. For two-input gates, draw scored every pair exactly. Exact scoring of every triple (about 200k per slot, times 12 slots, per step) didn't fit in the time. The right repair is almost never in the first-order top 64, so it is the screen that fails here.
- In a debug run with 128 cases, one single-damage case reached exactly the reference's energy, but with a different circuit that is wrong at 12 bits: it changed vote slots instead of the damaged gate. On 10-bit training numbers such a circuit is as good to the objective as the general one. The 8-case runs didn't log energies, so I can't say how often this happened there.
- So bigger operators bring the right circuit nearer in steps but make each step harder to find. The candidates grow from n² to n³, and the first-order values don't sharpen.

## 3. Regression

Setup: 120 s, 1 thread per batch, seeds 900–903, repeat_exchange's training data, three-input gates with K=24.

| task | solved | check |
|---|---|---|
| a + b + c | **4/4** | check_sum3.py: 1004/1004 at 12, 16, 64 and 200 bits, all four (one pattern for every cell) |
| a * b | **4/4** | check_product3.py: 256/256 at 4 bits, 1001/1001 at 8 and 12 bits, all four |

- The kept circuits use 8–11 slots for a + b + c and 6–7 for a * b.
- Last time two-input gates also reached 4/4 on both, in the same time but with 4 threads.
- So three-input gates keep the tasks that already work.

## 4. Tuning

Setup: seeds 51 and 52, 600 s, 1 thread, root_data's fresh data. "Right" counts are of 1004 numbers at 16/24/32 bits; energy is on that seed's common set.

| run | 16 | 24 | 32 | energy | slots |
|---|---|---|---|---|---|
| g3 K=24 sweeps=4, seed 51 | 230 | 12 | 4 | 1730 | 24 |
| g3 K=24 sweeps=4, seed 52 | 190 | 8 | 5 | 2103 | 24 |
| g3 K=24 sweeps=1, seed 51 | 183 | 13 | 2 | 1950 | 24 |
| g2 K=48, seed 51 | 248 | 11 | 2 | **1374** | 48 |

- I kept sweeps=4 for the three-input gates.
- I didn't try "both kinds of output from the same three wires" (your item 3, if time allows): there wasn't time.

## 5. Finals

The prediction was written at 11:50 UTC (fin/PREDICTION.txt), before any final run:
- 0/4 for each method.
- At 16 bits g2k48 above g3 (median), and g3 at most 30 numbers above g2k24.
- The lowest energy for g2k48 on at least 3 of 4 seeds.

**All parts held.**

Each cell gives the numbers right of 1004 at 16/24/32 bits (check_root3.py for g3, check_root.py for the others), then the energy on that seed's common set:

| method | 908 | 909 | 910 | 911 | solved |
|---|---|---|---|---|---|
| g3 (three-input, K=24) | 185/18/3, 1962 | 242/8/1, 1616 | 179/18/1, 1623 | 234/27/3, 1936 | **0/4** |
| g2k48 (two-input, K=48) | 285/17/2, 1407 | 291/19/2, 1374 | 339/35/4, 1352 | 300/16/2, 1408 | **0/4** |
| g2k24 (two-input, K=24) | 230/14/3, 1857 | 163/13/2, 1907 | 211/22/4, 1687 | 192/12/1, 1857 | **0/4** |

- Medians at 16 bits: g3 210, g2k48 296, g2k24 202. The references score 1080 (two-input) and 1088 (three-input).
- Sweeps per batch: g3 about 24k, g2k48 about 27k, g2k24 about 127k.
- All kept circuits use all their slots.
- g3 against g2k24 (same 24 slots): lower energy on 2 seeds and higher on 2. It is slightly ahead at 24 bits (median 18 against 13.5), but not at 16 or 32 bits.
- g2k48 is the clear winner on the partial measures, but it is still far from the general circuit: its energy is about 300 above the reference's.

## 6. What speaks against it

- Different repair tests: the steepest-descent test for three-input gates screens by first order, the two-input one didn't.
- Sweeps differ in cost: g3 makes about 24k in 20 min against 127k for g2k24 (with 4 against 10 sweeps per climb call). The three-input engine is plain 64-bit C, not AVX-512 like pair_descent.c, so a faster one could change the picture.
- Little tuning: I tried only 3 settings for three-input gates (two values of sweeps, two seeds). Pairs of new wires use the best 12 singles (T=12), untuned.
- Threads: the regression used 1 thread against 4 last time and was still 4/4, so this doesn't flatter three-input gates.
- Cheap capacity: the price per used slot is about 2.5 nats, small against losses in the hundreds. K=48 may win just by fitting more of the training lengths, without being nearer to the general circuit; its answers at 32 bits are no better.
- Not run: three-input gates at K=48, so it's open whether the wider operator helps at equal large capacity.

Parts 2 and 3 follow with the new files as text and their sha256. No existing file was changed. Nothing was committed, pushed or posted.

---
Checked here: all eight files had the sums of part 2 (afterwards one docstring line of gate3_barrier.py was corrected: its steepest descent is screened by first order). The engine agrees with plain evaluation, the reference gives 256 of 256 at 8 bits and 1004 of 1004 at 24 and 32 bits, the two reference energies agree, and one 60 s search for a + b + c (seed 7) is right on all 4016 test sums of 12 to 200 bits. The long searches were not repeated here.
