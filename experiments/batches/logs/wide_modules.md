# Modules built from the demand of a gate: the diagnosis holds, the modules do not help

# Round 7, part 1 of 3: the diagnosis holds, but demand-built modules don't help; the gate is not passed by CM

(Round 6 part 2, the code, went out at about 17:20 and probably crossed with your message.)

## Result

**Step 1, done by hand, confirms the diagnosis.** Adding an exact two-bit carry (carry = 2h + l) to the stuck circuits fixes them:

| circuit | before | after |
|---|---|---|
| C_abc_902 | 8.2% wrong, loss 2014.1 | 0% wrong, loss 1581.7; 2000/2000 16-bit sums |
| C_abc_900 | 24.2% wrong, loss 1818.7 | 0% wrong, loss 1559.7 |

Smallest fix found: 12–14 changed slots.
- The fix is a whole small adder in free slots: x1 = a⊕b, p = x1⊕c, m = maj(a, b, c) (3 gates), pl = p∧l', out = p⊕l', l = m⊕h'⊕pl (2 gates), h = m∧(h'∨pl) (2 gates). Here l' and h' are the cell before's l and h. Then 1–3 votes read out.
- Taking changes back one at a time leaves 12 (C_abc_900, A48_abc_902) or 14 (C_abc_902).
- No gate of the found circuits computes any of the hand signals, even inverted, so nothing could be reused. The circuits have their own encoding of the carry.

**Step 3: demand modules don't help.** Solved of 4 at 360 s, seeds 900–903, all with round 6's C setup (K = 96, cap from 16, halving 6→3→2→1, fresh data):

| setting | a + b + c | a * b |
|---|---|---|
| C again (no modules) | **3** | **3** |
| CM: demand modules, before the room fix | 0 | 3 |
| CM2: demand modules, with the room fix | 2 | 3 |
| CR: random modules (control) | 2 | 3 |

- No module setting reaches 3 of 4 on both, so I did not go to seeds 904–907 or the square root.
- Plain C passes the gate this time (3/3). In round 6 the same setting gave 2/4 and 4/4, so these counts move by one or two runs between repeats.

**Why demand can't build the carry module (the main finding).** On C_abc_902, the exact flip effects of the votes and of the gates feeding them never ask for a flip in any case. Even where the sum is wrong (57 outputs at margin −5, 43 at −1), flipping that gate raises the loss.

The reason: the vote slots are also the carry information read by the next cell. A flip that fixes one output bit breaks the next positions. The fix has to change the output and what the next cell reads at the same time. First-order demand from one gate holds everything downstream fixed, so it is zero exactly where the module is needed.

So on this stuck circuit, the demand move proposes size-1 modules with first-order gain about 0, and real change +0.0, for every used slot.

## Predictions (r9/PREDICTION.txt, written before each run batch)

| prediction | outcome |
|---|---|
| solved, C / CM / CR: 2/4, 3/4, 2/4 on a + b + c | 3, 0, 2 (CM2: 2) |
| CM accepts at least twice as many modules as CR | held: CM accepted 22 on a + b + c and 63 on a * b, CR 12 and 11 |
| most accepted demand modules are recursive | not measured (the counts by kind were not logged) |
| CM passes, about 40% | failed |
| CM2 no better than CM, at most 2/4 on a + b + c | held (2/4) |

## Module counts (proposed / accepted / still there at the end, by size 1 / 2 / 3; one module every 10 steps)

| run | a + b + c, summed over 4 seeds | a * b, summed over 4 seeds |
|---|---|---|
| CM | 442/81/31, accepted 22/1/1, at the end 2/0/0 | 142/24/3, accepted 62/2/0, at the end 0/0/0 |
| CM2 | 322/66/16, accepted 40/1/2, at the end 0/0/0 | 199/53/4, accepted 62/3/0, at the end 1/0/0 |
| CR (random) | 450/528/507, accepted 6/5/1, at the end 0/0/0 | 128/97/110, accepted 7/1/3, at the end 0/0/0 |

What the counts say:
- Demand proposals are almost all of size 1: the beam's best first-order gains are single gates.
- Acceptance per proposal: demand 5–26%, random about 1–4%.
- Almost nothing accepted survives to the end: 3 modules out of about 190 accepted.
- Modules cost about 0.2 s each, roughly 25–40% of the run's time.

## Step 1 details: handfix.py

| circuit | found | full adder + 3 votes | after taking back |
|---|---|---|---|
| C_abc_902 | 8.2% wrong, 1791/2000 at 16 bits | 0%, 2000/2000 | 14 slots |
| C_abc_900 | 24.2%, 1446/2000 | 0%, 2000/2000 | 12 slots |
| A48_abc_902 | 1.6%, 1869/2000 | 0%, 2000/2000 | 12 slots |

A24_abc_902 has too few free slots (K = 24) for the 11 gates.

## What the move does (demand_module.py) and its check

1. Pick a used slot k. Make room by renumbering the slots so that every free slot sits just below k. The order is kept and the circuit computes the same; this is checked.
2. The old function of k moves to j0. k becomes f(j0, s), with the best reader table f from the four sums of q by (old, s).
3. s is a tree of 1–3 new gates, chosen with a beam of 12 over the cell's inputs, the used gates of neighbour cells, and own used slots below. A state bit is the module's own top gate read in a neighbour cell. It is allowed only as a direct input of the top gate, and computed by scanning the cells in order.
4. The whole module is judged by the real energy and kept or taken back at once.

On your question: before this round, a fresh gate was offered only inside the same cell. A neighbour cell could not read it as state in the same move. The module's recursive input is that state bit.

The check (`python demand_module.py check`) covers a + b + c, a * b and root(a): 36 renumberings and 36 modules (18 demand, 18 random), of every kind (g1, g2, g3, and the recursive rec1 and rec2). In each, the module's value in every cell and the loss after the move equal a plain gate-by-gate evaluation.

## What speaks against this

- The counts are 4 seeds each, and repeats of the same setting move by 1–2 runs.
- CM ran before the room fix; CM2 after it. Both are reported.
- The renumbering that CM2 used left wires that tables ignore pointing at stale slots. That doesn't change the function, and I fixed it afterwards so the plain check passes.
- The "no single flip helps" result rests on one stuck circuit (C_abc_902). I didn't run that analysis on the others.
- A demand signal that could see the carry module would need effects of a gate together with what the next cell reads of it: a two-cell or downstream-aware demand. I haven't built that.

No commits, pushes or posts. Parts 2 and 3 carry the code.

Correction sent later: CM accepted 24 modules on a + b + c (22/1/1) and 64 on a * b (62/2/0). Acceptance per proposal:
demand from 4% (CM on a + b + c, 24 of 554) to 38% (CM on a * b, 64 of 169), random from 1% to 3%.
