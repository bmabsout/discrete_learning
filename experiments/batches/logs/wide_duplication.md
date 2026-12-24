# Duplication, and a repeat of small starts with halving on fresh seeds

# Round 8 report. No square root: C fails the gate on 904–907.

Predictions were written before each run, in scratch r10/PREDICTION.txt and r10/PRED_part1.txt. No commits, pushes or posts.

## Part 2: repeat of plain C, seeds 904–907, 360 s
Prediction: a + b + c 2/4, a * b 3/4; C passes with p ≈ 0.4.

| task | solved | per-seed results (904/905/906/907) |
|---|---|---|
| a + b + c | 3/4 | 906 ends with 0.4% of numbers wrong (30 slots) |
| a * b | 2/4 | 904: 44% wrong; 906: 7.8% wrong |

- a + b + c failures: on 906, every lowest wrong bit has carry-in 2 (114 cases) or 1 (48). The 16-bit sums are right 2838 of 3000 times.
- a * b failures: I wrote product_tally.py, the counterpart of carry_tally. It reports the lowest wrong bit of an 8-bit product, with that column's partial-product count and the true carry into it.
  - 904 (905 of 2000 wrong), 906 (298) and round 7's 903 (289): the lowest wrong bit is always in the high half.
  - Carry-in there is mostly 1–2, sometimes 3. Typical cases: (1 partial product, carry 1), (2, 2), (1, 2), (0, 1).
  - So these runs lack a multi-bit carry through the upper columns. The low columns, which only need column sums, are right. This is the same kind of gap as the stuck adders.
  - For contrast, the round-6 A24_ab_902 fails in the low half: 737 of its 1214 wrong products are wrong first at a low column with 2 partial products and carry 0.
- Over three rounds, C solves 8/12 on a + b + c and 9/12 on a * b.

## Part 1: duplication
duplicate.py:
- `duplicate(k)` first calls make_room. It then copies k into a free slot that sits above k's own inputs. Readers in neighbour cells move to the copy; readers in the same cell and the votes keep the original.
- An option draws a random split of the readers instead.
- `split_all` applies the move to every slot with a double role.

Check: 27 duplications over the three tasks, plus split_all after each test circuit. Loss and every cell's values equal a plain gate-by-gate evaluation, and the copy computes the original's value in every cell.

There is no price exemption for copies yet: they only went into the start circuits, and the tests below have no price on slots beyond the step's own.

**Exact demand before → after splitting every double role** (cases with a gain from flipping, total gain):

| circuit | duplications | before | after |
|---|---|---|---|
| C_abc_902 | 4 | 0 | 0 |
| C_abc_900 | 2 | 0 | 45 cases, gain 5.9 |
| A48_abc_902 | 5 | 175 cases, gain 300 | 181 cases, gain 315 |

On C_abc_902 the demand stays zero because the votes form a chain. At a wrong case, vote 94 = XOR(95's input, 93) and vote 93 = OR(90, 94). Flipping one vote changes the margin of the next output too. At a wrong output with margin −1 inside a prefix row whose margins are [5, 5, 3, −1, −5], the 5 votes' q values are 0, +0.63, +1.20, −1.40, −0.63. The gain is real but split across votes with both signs. Duplicating output from state does not cut this vote-to-vote coupling.

**Descent from the stuck circuits:** plain wide_grow, 1 start, fresh data, 300 s, heat 0.2. I added init= to start from a circuit.

| setting | a + b + c fully right | details |
|---|---|---|
| unsplit, no cap | 2/3 | A48_abc_902 at 1% wrong |
| split, no cap | 3/3 | 1004/1004 right up to 200 bits |
| unsplit, second seed (C_abc_902, rng 7) | not right | 1.6% wrong |
| unsplit, cap fixed at used + 4, no growth | 1/3 | C_abc_902 right; C_abc_900 and A48 at 0.6% wrong |

- My prediction was neither solves, with split no better than unsplit. It was wrong: both get out quickly.
- My follow-up guess that the cap was the trap is also refuted, since the fixed-cap runs nearly get out too.
- Main confound: the C runs used heat 1.0, while these used heat 0.2 on a single start with 300 s more time. "Stuck" in round 6 meant no single change and no sampled pair helps. Continued descent at low heat does leave these circuits, though not reliably (5 of 9 runs fully right).
- Split vs unsplit is 3/3 vs 2/3, too few runs to say duplication helps. So I left it out of part 2.

## What I'd test next (not run)
1. C with a final low-heat phase: heat 1.0 → 0.2 for the last part of the time, or for the last halving round. This is the cleanest lead from part 1.
2. Copy exemption, if you still want it: price-free copies for N steps. The descent result says the copies themselves are not the bottleneck.

Files (scratch, untracked): duplicate.py, product_tally.py, and wide_grow.py with init=; logs and circuits in r10/. Code text on request.

Correction sent with the code: wide_grow already anneals (the threshold falls from `heat` to 0 at 80% of the time), so
the descent tests did not "end low" but heated again: a second anneal from 0.2 down to 0 over 300 s, from the end state.
