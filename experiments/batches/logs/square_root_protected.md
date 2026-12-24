# Follow-up report, part 1 of 3: findings, tables, conclusions

Summary: a clear no on both questions within this budget. Protection widens the funnel around the solution: steepest descent repairs 8/8 with 2 or 4 damaged gates, against 0/8 in the plain form. But the first right copy earns no credit, and the protected search from random starts solved 0/4. The larger data of B removes the memorising optimum: the reference now beats every circuit found by 500 to 1100 nats. Still 0/4 for all three methods. The prediction (0/4 each) held. Nothing was committed, pushed or posted. The new files are untracked in experiments/.

## A. Redundant block (majority of 3 copies)

### A1. Diagnosis with the reference (no search)

Protected form of the reference (`triple_reference.py`, K = 80):
- Every signal another cell reads (R, P, x, bo, dec, Rn, Qn: 9 distinct reads) comes from 3 copies.
- Each copy has its own copy of the whole chain (all 13 non-vote gates), to avoid the trap of identical copies that fail together.
- The reader sees the majority: 4 fixed 2-input gates per read in the reader cell, 36 in all. The votes are m1, m2, m3, m1, m2, also fixed.
- Damage and repair touch only the 33 copies of the 11 non-vote signals.
- check_root.py: 256/256 at 8 bits, 1004/1004 at 24 bits.

Equal conditions for both forms: 5 rows, loss up to the first mistake, the same engine (pair_descent.c) and the same code (`protect_barrier.py`, `protect_rank.py`).

| test | plain reference (16 gates) | protected (3 chains + majority) |
|---|---|---|
| one random damaged gate: extra loss / raw loss, quartiles (4 seeds × 4 draws per gate, 256 cases) | 1.00 / 1.02 / 1.22; never 0 | 0 / 0 / 0; 86 % of draws cost nothing (masked) |
| exact steepest descent (every gate on any two signals for every free slot, exact energy, price 0.16), k random damaged gates, seeds 0–7: recovered (right at 24 bits) | k=1: 8/8, k=2: 0/8, k=4: 0/8 | k=1: 8/8, k=2: **8/8**, k=4: **8/8** |
| rank of the right repair under the first-order score, 22 cases, 200 examples. Plain: one slot damaged. Protected: copies 1 and 2 of one signal damaged, rank of the repair of copy 1 | summed loss: median 5886 of ~6000 candidates (best 12: 2/22). Up to the first mistake: median 5995 (best 12: 4/22) | summed: median 23971 of ~70000 (1/22). Up to the first mistake: median 23259 (4/22) |
| the trap: loss / raw with 0, 1, 2, 3 right copies, the other chains random (16 seeds, medians) | – | 1.08, **1.15**, 0.24, 0.15 |

Reading:
- **The funnel gets wider** around the solution: 2 and 4 damaged gates are now repaired one exact step at a time.
- **The first-order score barely improves.** The rank as a share of the candidates falls from ~98 % to ~33 %, but the right repair is in the top 12 just as rarely (1 to 4 of 22). The protected candidate space is also 12× larger.
- **The trap you predicted is fully there.** One right copy next to two random ones earns no credit (1.15 against 1.08 with none right). Only the second right copy pays. Protection makes a found solution robust, but gives no partial credit on the way to it.

### A2. Search from random starts, protected form

Engine: `protected_descent.c` is pair_descent.c plus one slot kind. A slot with table MAJ (16) is the fixed majority of the 3 slots just before it in the same cell. The diff is about 40 lines; see part 3.

Layout, the same for every task (`protected_descent.py`):
- K = 48: 8 blocks of [free, copy, copy, copy, MAJ], then 3 free slots, then 5 votes.
- Other cells can read only MAJ slots: every other neighbour slot reads as 0. Within a cell every slot can be read.

This form differs from A1's. The majority is computed in the producing cell, and the search chooses the copies freely, so they may be identical. A1's widening may not carry over fully.

Checks:
- `test_protected.py`: the engine's wrong numbers and its loss after climbing agree with `check_root_protected.py` on 18 random and climbed circuits of 2, 3 and 4 rows. That checker is independent and shares no code.
- `protected_reference.py`: the hand-made pattern written in this layout (identical copies, 39 slots in use). check_root_protected.py gives 256/256 at 8 bits and 1004/1004 at 24 bits, so the search space contains a general circuit. Used only for this check and for energies.

A2 ran only on B's data, as the third method of the final runs (table below).

## B. Data that can't be memorized (a different task from the 400 draws of 8 bits)

`root_data.py`:
- Training lengths 2, 3, 4, 5, 6 rows (4 to 12 bits) side by side, 512 random numbers per length. Growth adds the lengths one at a time.
- New numbers every 30 s (about 40 draws in 20 min).
- The kept circuit is the one with the lowest loss + description on one common set, drawn once per seed with the same lengths.
- `old=1` runs repeat_exchange.py unchanged on one draw of the same scheme. Its data function is replaced from outside; its code is untouched.
- `protect=8 K=48` is A2.
- Price 0.2 and all other settings are repeat_exchange.py's defaults. Nothing was tuned beyond 4 pilots.

Tested at 16, 24 and 32 bits: 1000 random numbers plus 4 edge cases each, checked with check_root.py (old, new) or check_root_protected.py (prot). Every run used 1 thread per batch, 4 batches at a time on this 4-CPU machine, 20 min each.

| | method | seeds | budget | solved (all right at 24 and 32 bits) | right of 1004 at 16 / 24 / 32 bits |
|---|---|---|---|---|---|
| tuning | old | 51 | 600 s | 0/1 | 180 / 18 / 3 |
| tuning | new | 51 | 600 s | 0/1 | 147 / 11 / 3 |
| tuning | prot | 51, 52 | 600 s | 0/2 | 248 / 21 / 4; 225 / 10 / 4 |
| **final** | old = repeat_exchange.py | 904–907 | 1200 s | **0/4** | 137/5/3, 195/13/4, 208/12/3, 165/14/3 |
| **final** | new | 904–907 | 1200 s | **0/4** | 244/9/2, 255/28/4, 210/15/2, 214/17/4 |
| **final** | prot (A2) | 904–907 | 1200 s | **0/4** | 253/16/3, 237/22/3, 254/20/4, 255/21/4 |

Prediction, written at 10:07 UTC before the final runs (fin/PREDICTION.txt): "no method keeps a circuit that is right on all 1004 tested numbers at 24 and 32 bits in any of its 4 batches (0/4 each); success for a method = at least 1 of 4 such circuits ... Secondary, weak expectation from the tuning runs: prot gets more numbers right at 16 bits than old and new." Both held. Mean right at 16 bits: old 176, new 231, prot 250 of 1004.

Energies on each seed's common set (`root_data_energy.py`; loss + description at price 0.2; share of numbers with any wrong output):

| seed | plain reference | protected reference | old | new | prot |
|---|---|---|---|---|---|
| 904 | 1080 (16 slots, 0 %) | 1148 (39 slots, 0 %) | 2221 (64 %) | 1588 (33 %) | 1667 (31 %) |
| 905 | 1080 | 1148 | 1954 (48 %) | 1618 (35 %) | 1561 (29 %) |
| 906 | 1080 | 1148 | 2077 (54 %) | 1970 (47 %) | 1655 (34 %) |
| 907 | 1080 | 1148 | 2013 (49 %) | 1783 (40 %) | 1580 (28 %) |

With this data the objective clearly prefers the general circuit, by 400 to 1100 nats. The failure is now purely one of search. Sweeps per batch: old ~130k, new ~110k, prot ~35k (K = 48 is slower).

## Conclusions

1. **Protection (A).** It turns the barriers of 2 to 4 gates near the solution into single-step repairs. That is real widening, but only around a circuit that already works. From random starts it doesn't help: the first right copy earns nothing, and the search solved 0/4. It improved the partial measures (16-bit accuracy, share wrong, energy) over new and old.
2. **Unmemorizable data (B).** It removes the cheap memorising optimum I found at 8 bits. The reference is now far below everything found. Fresh draws and the common-set choice improved the partial measures over repeat_exchange.py on the same scheme (energy lower in 4/4 seeds; 16-bit accuracy higher in 4/4). But they solve nothing at 24 or 32 bits.
3. What still blocks the search is the barrier itself: changes of 2 or more gates that must happen together, starting far from the solution. Neither the better objective nor redundancy gives the gradient a path into the funnel from outside it.

What speaks against this:
- **Capacity confound.** prot has K = 48 against 24 for old and new. Its better partial numbers may come from capacity, not protection. I did not run new with K = 48.
- **Different protected forms.** A2's form (producer-side majority, freely chosen and possibly identical copies) differs from A1's (independent chains, reader-side majority). A1's widening may not carry over.
- **Only the square root.** The protected engine is generic, but I did not run it on a + b + c or a * b, so "keeps the tasks that work" is untested for A2 and B.
- **Load during the old batches.** For about 2 minutes during the old batches, my own checks ran on one core. That slightly handicapped the old method.
- **Small samples.** 4 batches per method; the partial-measure differences are not significance-tested. The new method had 40 draws, so it saw more distinct numbers than the old one.
- **One damage scheme in A1.** The descent test used price 0.16 and 8 seeds per cell. The protected runs used about 11 minutes per k, so I didn't repeat them at price 1.
- **The rank test** compares different damage setups between forms (one slot against two copies), so equal conditions there are only approximate.

Parts 2 and 3 follow: the new files as text with sha256.

Checked here: all ten files have the sums above (protected_descent.c through the diff); test_protected.py passes; both references give 256 of 256 at 8 bits and 1004 of 1004 at 24 bits. The long searches were not repeated here.
