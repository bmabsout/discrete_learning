# Why the search for a square root with reuse is stuck (separate study)

Task: one repeating pattern of gates that takes the whole square root for numbers of any length, learned from 400 draws
of 8-bit numbers. Success: right on all unseen 8-bit numbers and on 1000 numbers of 24 bits. The hand-made pattern
(16 gates) was rebuilt only to diagnose, never as a start.

**Result: not solved.** 0 of 4 batches of 20 minutes on fresh seeds (900 to 903), and none of about 130 tuning runs. The kept
circuits get 47 of 50 to 56 of 57 unseen 8-bit numbers right, but 1 to 7 of 1000 numbers of 24 bits.

**Why.**
1. Two or more gates must change together. Exact steepest descent repairs the reference with 1 damaged gate in 12 of 12
   cases, with 2 or more in 0 of 12. One wrong gate in the pattern spoils every later row, so there is no partial credit, and
   the structure gradient ranks the right repair at median 5886 of about 6000 gates (904 if the loss counts only up to
   the first wrong output bit).
2. At price 1 the objective itself prefers circuits that don't generalize: a 13-gate circuit costs 189 to 198 nats, the
   reference 200, but it is wrong for 7 of 256 numbers. With the same numbers also laid out in 4 and 6 bits and a price
   below about 0.35, the reference is the cheapest circuit known.

**Tried without success:** annealing, moves of two gates, low price first, growing lengths, replica exchange, loss up to
the first wrong bit, true earlier bits as inputs, weighting hard examples, exact draws of a whole slot (these cross
barriers of two gates in 4 of 8 cases instead of 0 of 8, but cost 50 to 100 times more).

**Side result.** The new engine for one repeating pattern solves a + b + c in 4 of 4 batches of 120 s and a * b in 4 of 4,
checked independently, against 1 and 3 of 4 for population_descent.py. It only covers patterns without deviations, and
the gain comes from the faster code and that restriction together.

Not affected: circuits of fixed size without reuse learn the square root of 10 bits from 75% of the inputs with 1.8% of unseen
words wrong (bpac/README.md).

Code: pair_descent.c/.py (engine and its tests), repeat_exchange.py (the search), root_reference.py, root_barrier.py (diagnosis),
check_root.py and check_product.py (checks that share no code with the search). Rerun here before adding: the engine agrees with
plain evaluation in all 16 test configurations, the reference is right at 8 and 24 bits, and the solved a * b circuit below gets all tested
products of 4, 8 and 12 bits right.

    A = [24, 11, 2, 56, 26, 54, 37, 16, 12, 29, 43, 54, 13, 70, 26, 95, 26, 84, 98, 99, 97, 101, 100, 101]
    B = [26, 34, 1, 29, 3, 78, 28, 28, 77, 11, 18, 83, 68, 51, 11, 11, 11, 97, 80, 83, 100, 89, 34, 101]
    T = [11, 11, 8, 4, 5, 7, 12, 4, 6, 11, 1, 12, 6, 7, 2, 1, 1, 9, 6, 6, 12, 10, 10, 10]
