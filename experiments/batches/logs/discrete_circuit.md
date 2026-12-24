# How good can a purely discrete circuit be?

How good can a purely discrete circuit be: results (message 1 of 2, the git diff follows in message 2).

SHORT
- Final test, data seed 67, 3 seeds, run once, all learners on the same 6-bit integers: circuit of two-input gates 3.7 % alone and 3.0 % for three added; CNN 3.5 alone, 2.8 added; window network 2.7 alone, 2.6 added.
- So a circuit of comparisons and gates is level with the CNN within the uncertainty (difference 0.2, 95 % interval -0.5 to 0.9). It is still clearly behind the window network (difference 1.0, interval 0.4 to 1.6).
- --single is a big step: 1000 steps now do better than 6000 before.
- Counting gates learn much faster, but need about four times the two-input gates for the same or a slightly higher error.

Everything is based on 8a4cbdd. Tuning on data seed 7, 4000 examples unless stated, measured on the 2000 kept-out examples (--held 2000 --pool 16000), 2 seeds. Bank everywhere unless stated: --round 6 --encoding whole:4+pairs:2:1,2,3,4. "2 added" = votes of both seeds. Gates | comparators = two-input gates per window. No commits or pushes.

1. TWO-INPUT GATES WITH --single (10 settings)
Base: windows of 8, stride 1, 2048 gates, pick 16, 1000 steps, 2000 examples per step.
                          train  held (each)     2 added   gates | comparators   s per run
  base                    2.2    4.7 (5.0 4.5)   3.6       1113 | 4557           485
  windows of 16           2.7    6.3 (6.5 6.1)   5.5       1045 | 7301           365
  3000 steps              1.3    4.1 (3.5 4.5)   3.6       1108 | 4670           1480
  1024 gates, pick 8      5.7    7.2 (6.9 7.4)   6.2       546 | 3432            150
  4096 gates, pick 32     0.6    3.6 (3.9 3.2)   3.0       2180 | 5348           1790   <- chosen
  8000 examples           3.2    4.4 (4.3 4.3)   3.8       1070 | 4511           514
  16000 examples          4.2    4.9 (4.9 5.0)   4.0       1045 | 4632           531
  price 1                 4.6    6.5 (6.9 6.0)   5.4       303 | 3072            546
  price 4                 7.8    9.8 (8.9 10.7)  7.8       111 | 2266            545
  free comparators        1.9    4.8 (4.6 4.9)   4.1       930 | 8614            717
Before those, 4 test runs with 1 seed to find speed (steps 1000): windows of 8, pick 8, all examples 5.5; pick 16 with batch 2000 5.0; pick 8, batch 1000, 3000 steps 5.9; windows of 16, pick 8, all examples 5.9.
- Without --single, 2048 gates and stride 1 had 5.6 after 6000 steps with windows of 16. The same window with --single has 5.9 to 6.3 after 1000 steps. Windows of 8 are what is better here, by 1.6 points.
- More examples do not help at 1000 steps: the training error rises to 3-4 % and the circuit is limited by steps or size. I had planned 16000 examples with 3000 steps, but did not get to it, so your question whether they were short of steps is still open for this learner.
- Price: 303 gates at 6.5 against 546 at 7.2 without a price, so it finds better small circuits. But it charges only for gates, and the comparators are ten times as many then. A price for comparators would be the next step for small sizes.
- Free comparators: no better than the bank and nearly twice the comparator gates.

2. COUNTING GATES ON THE 6-BIT BANK (10 settings)
Base: --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000. "In use" = shared counting gates in use.
                          train  held (each)     2 added   in use = gates | comparators   s per run
  base                    2.6    4.4 (4.6 4.1)   3.6       689 = 4062 | 7181              395
  256:8:1, 16 votes       3.5    5.9 (6.2 5.5)   4.9       344 = 1966 | 5888              249
  1024:8:1, 64 votes      2.1    4.0 (4.0 3.9)   3.3       1443 = 8504 | 8164             584
  2 wires                 5.7    7.1 (7.3 6.8)   6.5       583 = 561 | 4642               312
  8 wires                 2.3    5.0 (4.8 5.3)   4.2       799 = 17512 | 8275             446
  windows of 5            2.5    3.8 (3.6 4.0)   3.5       702 = 4166 | 5071              391
  12000 steps             2.4    4.4 (4.2 4.5)   3.3       693 = 4094 | 7314              1167
  16000 examples          4.2    4.6 (4.5 4.8)   4.3       708 = 4105 | 7363              404
  batch 4000              0.1    4.0 (4.0 4.0)   3.5       685 = 3983 | 7096              1965
  1024:5:1, 64 votes      1.7    3.6 (3.4 3.8)   2.9       1431 = 8448 | 5257             830    <- chosen
Your 4.8 / 4.9 were on test curves with the real-valued bank, mine are on kept-out examples, so don't compare them directly.
Cost: each counting gate is built from the cheapest of 4 constructions (adders, or one wire after the other, each also for the inverted question), equal parts are built once, constants and doubled wires are folded. That gives about 6 gates per counting gate with 4 wires and 22 with 8 wires. The construction is not minimal, so these are upper bounds.
- At the same held error of 3.6: 2180 two-input gates against 8448 (with comparators 7528 against 13705). Two-input gates win on size, counting gates on time (half as long).
- 2 wires per counting gate need only 561 gates (AND, OR with inversions) for 7.1, about the level of 546 two-input gates (7.2).

3. ADDED VOTES
Tuning, held error, mean over all choices of members:
                                             1      2      3      6
  counting 256:8:1 (6 seeds)                 5.6    4.4    4.2    3.7
  CNN width 128, 100 epochs (6 seeds)        3.2    2.6    2.4    2.4
  CNN width 256 (4 seeds)                    2.6    2.4    2.4
  window network, windows of 16 (6 seeds)    4.0    3.7    3.6    3.5
  window network, windows of 8 (4 seeds)     2.2    2.1    2.0
For networks I added the logarithms of their probabilities.
One large or several added?
  counting: one of three times the size and steps (768:8:1, 48 votes, 12000 steps) 3.8 (3.6 3.9), 6294 gates | 7876; three added 4.2, about 5850 gates | 17400 if comparators are not shared. One large is a bit better.
  two-input gates, factor two instead of three: one with 4096 gates 3.6, two added with 2048 gates 3.6. Equal. I had no time for the factor three there.
So added votes are not a trick of their own: they do about what the same number of gates does in one circuit. They can be learned in parallel, and the large ones gain from adding too (4096: 3.6 to 3.0).

4. NETWORKS ON THE SAME BITS (10 settings each)
8 each from the last report (same examples, same kept-out ones), plus two each now:
  CNN: width 256, 100 epochs 2.6; width 128, 200 epochs 2.9; best before 3.0 (with 6 seeds 3.2).
  Window network: windows of 8, rate 1e-3 2.2; rate 3e-3 4.5; best before 4.3 (with 6 seeds 4.0).
Correction to my last report: I called the window network worse than the CNN there. That was only because I had given it windows of 16. With windows of 8, which also help the circuits, it is the best learner here.

EXPECTATION, written 13:21 UTC before any run on seed 67:
"Circuit of two-input gates 3.8 (between 3.0 and 5.0), 3 added 2.9; counting gates 3.8, 3 added 2.8; CNN 2.8, 3 added 2.5; window network 2.4, 3 added 2.1. Main claims: both networks alone are better than the single circuit; adding three circuits closes most of the distance to a single CNN (within 0.5 points); adding helps circuits more than networks."
The two chosen circuits were tied on the kept-out examples (3.6). I named the two-input one as the main choice beforehand because it is smaller.

FINAL TEST, data seed 67, 4000 training examples, 2000 test curves, 3 seeds, each command once:
                                     alone (each)        3 added   size of one
  circuit, 4096 two-input gates      3.7 (3.5 3.8 3.8)   3.0       2169 gates + 5323 for comparators
  1664 counting gates                4.1 (4.2 4.4 3.7)   3.5       8566 gates + 5282 for comparators
  CNN, width 256                     3.5 (2.9 3.9 3.7)   2.8       785418 weights
  window network, windows of 8       2.7 (2.7 2.9 2.5)   2.6       254986 weights
Differences in points, 95 % interval from drawing the 2000 test curves again (it does not contain the variation between data seeds, and only 3 learning seeds):
  circuit - CNN 0.2 (-0.5 to 0.9) | circuit - window network 1.0 (0.4 to 1.6) | circuit - counting -0.4 (-0.9 to 0.1)
  3 circuits - 1 CNN -0.5 (-1.2 to 0.2) | 3 circuits - 1 window network 0.3 (-0.3 to 0.9) | 3 circuits - 3 CNNs 0.2 (-0.6 to 1.0) | 3 circuits - 3 window networks 0.4 (-0.2 to 1.1)
  1 circuit - 3 circuits 0.7 (0.3 to 1.1)

Expectation against result: the circuit was right (3.8 expected, 3.7 found; 2.9 and 3.0 added). The first claim holds for the window network, but not clearly for the CNN. The second held. The third was wrong for the CNN: it gains as much from adding (0.7) as the circuit; only the window network gains little (0.1). Counting gates and the CNN were worse than expected.

WHAT SPEAKS AGAINST IT
- One final data seed. The CNN's three seeds differ by 1.0 there. "Level with the CNN" means that I can't see a difference, not that there is none; on the kept-out examples the CNN was 1.0 points better (2.6 against 3.6).
- The networks are probably still not tuned to the end. Two more settings each improved both, the window network by 2 points. No windows of 5, no larger width and no other regularisation were tried for them. The best circuits (4096 gates, 1024:5:1) were also the largest I tried, so they are not at their limit either.
- 10 settings each is the same number, not the same effort: a circuit run takes about 30 min, a CNN about 1 to 3.
- 2 seeds per tuning setting, differences below about 0.7 points mean little. The kept-out examples have now been used for three rounds of choices, so the held numbers of the winners are too good; the final test is not affected by that.
- Size leaves out the adding of the votes, and that is not small: 4096 gates give about 1020 votes per window. By my estimate about 5 gates per vote for a tree of adders, so about 5000 more, plus the sums over 33 places. That estimate is not built or checked. The rounding to 6 bits is also left out.
- Counting gates with windows of 8 (5) read bits whose comparisons reach up to 4 numbers further, so they see 12 (9) numbers. The circuits of input_bits.py never look outside their window. The windows are therefore not the same size.
- I did not run the circuits with 4096 gates for longer, although 3000 steps helped the smaller ones.

NOT DONE: 16000 examples with 3000 steps; seeds 3 to 6 of the 512:8:1 counting circuit; 1536:8:1 with 12000 steps (replaced by the smaller test with 256 and 768).

CHECKS
- `input_bits.py check` and `counting.py check` pass (the latter with 1 and 4 threads). New in the latter: 3000 random counting gates with equal, inverted and constant wires give the right output for all inputs when built from two-input gates; and a whole learned circuit built from two-input gates reading the bits of the numbers gives exactly the votes of the learned one.
- counting.py with default settings gives the same errors as before the change (a run with 64:8:1, 60 steps: 38.5 / 47.0 before and after).
- With 4 other processes running, `counting.py check` with all threads took more than 3 minutes instead of 4 seconds, because its threads wait for each other. It is not a fault, but use NUMBA_NUM_THREADS=1 on a busy machine.
- The code did not change between the expectation and the end of the final test.

COMMANDS OF THE FINAL TEST (--data 67 --round 6 --encoding whole:4+pairs:2:1,2,3,4, seeds 1 2 3; --votes / --save FILE for adding)
  input_bits.py circuit ... --inputs .5 --stride 1 --single --window 8 --gates 4096 --pick 32 --steps 1000 --batch 2000
  counting.py learn ... --single --wires 4 --layers 1024:5:1 --votes 64 --steps 4000
  input_bits.py cnn ... --width 256 --epochs 100 --decay 1
  input_bits.py window ... --width 256 --window 8 --stride 1 --rate 1e-3 --epochs 100
