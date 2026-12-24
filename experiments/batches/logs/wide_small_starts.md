# Small starts, growing caps and halving; what stuck adders lack

# Round 6, part 1 of 2: the gate is not passed. Stuck a + b + c circuits fail on carry 2

(Parts 2 and 3 of the last report, the five files, went out at about 16:10, so they probably crossed with your message.)

## Result

At 360 s, solved runs out of 4:

| setting | a + b + c | a * b |
|---|---|---|
| A24, K = 24 fixed | 3 | 2 |
| A48, K = 48 fixed | 1 | 3 |
| B, K = 96 with a growing cap | 3 | 2 |
| C, as B with successive halving 6→3→2→1 | 2 | **4** |

No setting reaches 3 of 4 on both tasks. a * b is solved in some settings, so the 720 s repeat wasn't triggered.

What the round does show:
- Starting small and keeping the best of several starts is the first setting that solves a * b 4/4. Its 4 circuits use 11–16 slots.
- a + b + c now fails in a different way. The stuck sums are nearly right: about 950 of 1004 right at 12 bits, falling with length.
- In 3 of 4 stuck runs, every wrong sum is first wrong at a position where the carry coming in is 2.
- Exhaustive single changes find no fix: 12,000–16,000 per circuit, none lowers the common-set loss. Neither do pairs: about 50,000 "new gate + reader" pairs and 200,000 random pairs of changes per circuit, none lowers it.

## Setup and predictions (r8/PREDICTION.txt, written before the runs)

- Data: fresh, lengths 2–6, 64 new numbers per length every 30 s.
- Selection: the kept circuit is picked on a separate common set of 512 numbers per length, never by the checkers.
- Votes: 5 in every setting, so that only size differs.
- Moves: fresh=64 both=4.
- Seeds 900–903, 4 runs at a time.
- B starts with a cap of 16 slots in use. The cap rises by 4 after 30 s without improvement of the best energy. When an equal or better circuit uses fewer slots, it falls back to slots in use + 4.
- C uses the same cap, with 6 starts, equal time per round (90 s), and the better half kept by common-set energy each round.

Predicted solved (a + b + c / a * b) against actual:

| setting | predicted | actual |
|---|---|---|
| A24 | 2/1 | 3/2 |
| A48 | 3/1 | 1/3 |
| B | 3/2 | 3/2 |
| C | 4/2 | 2/4 |

- "No setting passes": held.
- "C has more right products at 12 bits than A24 on at least 3 of 4 seeds": held. C got 1001 on all four; A24 got 1001, 1001, 264 and 596.
- "Every solved circuit uses at most 45 slots": held (11–31).

## Per run, right at each tested length

a + b + c is tested at 12/16/64/200 bits (of 1004); a * b at 4/8/12 bits (of 256/1001/1001). "slots" is slots used; "wrong" is the common-set share wrong. Solved runs in bold.

| run | 900 | 901 | 902 | 903 |
|---|---|---|---|---|
| A24 a + b + c | **all**, 24 slots | **all**, 16 | 955/929/732/363, 23 slots, 10% wrong | **all**, 17 |
| A24 a * b | **all**, 12 | **all**, 13 | 176/401/264, 14 slots, 83% wrong | 254/857/596, 20 slots, 8% wrong |
| A48 a + b + c | 944/902/568/172, 29 slots, 0.2% wrong | **all**, 28 | 956/918/657/246, 24 slots, 1.6% wrong | 954/920/664/248, 31 slots, 1.6% wrong |
| A48 a * b | **all**, 12 | **all**, 13 | **all**, 12 | 256/974/874, 30 slots, 0.6% wrong |
| B a + b + c | 546/441/42/3, 15 slots, 58% wrong | **all**, 19 | **all**, 23 | **all**, 23 |
| B a * b | 199/377/106, 28 slots, 71% wrong | 203/334/85, 24 slots, 72% wrong | **all**, 13 | **all**, 15 |
| C a + b + c | 798/722/233/10, 31 slots, 24% wrong | **all**, 22 | 938/901/586/187, 24 slots, 8% wrong | **all**, 16 |
| C a * b | **all**, 11 | **all**, 16 | **all**, 13 | **all**, 15 |

- In B and C the cap reached 24–56 slots, but the kept circuits use far fewer.
- Steps per run: 2,000–20,000, fewest in C, where they are split over 6 starts.

## What stuck runs look like: carry_tally.py, 3000 random 16-bit sums each

For each wrong sum, I tallied the carry coming into the lowest wrong bit:

| circuit | wrong of 3000 | carry into the lowest wrong bit |
|---|---|---|
| C_abc_902 | 326 | 2 in all 326 |
| C_abc_900 | 854 | 2 in all 854 |
| A24_abc_902 | 226 | 2 in all 226 |
| A48_abc_900 | 282 | 1 in 174, 2 in 100, 0 in 8 |
| A48_abc_902 | 223 | 1 in 61, 2 in 162 |

So the typical stuck a + b + c circuit is a correct adder for carries 0 and 1 that has no state for carry 2. A carry of 2 happens when 4 or more ones meet at one position (three bits plus a carry). Representing it needs a second carry wire between cells, plus the gates that compute it and the gates that read it.

## The exhaustive search over changes (stuck_pairs.py, on the common set)

Example, C_abc_902: loss 2014.1, 8.2% of common-set numbers wrong, 24 of 96 slots used.
- All 12,048 single changes (wire A, wire B or table of a used slot): none lowers the loss. The best are +0.0, which are neutral rewirings.
- 47,040 pairs "new gate (14 tables, random wires) in an unused slot + a used slot reads it (either side, all 16 tables)": none lowers it.
- 198,021 random pairs (two changes on different slots, or both wires and the table of one slot): none lowers it.

C_abc_900 is the same: 16,219 single changes, 55,552 new-gate pairs and 198,472 random pairs; none lowers the loss.

So these are strict local minima for every move of one or two gates that I can enumerate. The fix needs a new carry bit, which takes at least two new gates in the sending cell and a changed reader in the receiving cell: three or more changes at once.

Two runs are different:
- A48_abc_900: 9 of 198,479 random pairs lower the loss, by 1.5 at most. B21=37 alone also gives −1.5. A very flat basin.
- B_ab_900 (a * b) is not stuck at all. Single changes give up to −16.8 and pairs up to −38.8. It ran out of time under a cap that grew too slowly.

## What speaks against this

- These are 4 seeds per cell with differences of 1–2 runs, so A24 against B against C on a + b + c is within noise. Only C's 4/4 on a * b stands out, and that is one batch.
- The pair search is exhaustive for single changes only. Pairs are sampled: about 250,000 of the roughly 10^8 possible. "No pair helps" means none found.
- I didn't test my reading of the carry-2 failure by building the fix, for example by hand-adding a second carry wire to C_abc_902 and checking that the loss drops.

## Next, if wanted

- A move that adds a 3-gate chain at once (a fresh gate read by a fresh gate read by a used slot).
- Or a + b + c training that oversamples carry-2 cases, to give a partial fix a gradient.
- Better: try the hand-built second carry wire on C_abc_902 first, as a direct test of the diagnosis.
