# Inputs made only of comparisons (separate study, learning loop without --single)

Follow-up on input bits: results (message 1 of 2; the full text of input_bits.py follows in message 2).

SHORT
- Purely discrete inputs (6-bit integers, only x_i >= t and x_i - x_j >= t) come out within noise of the units with real weights.
- Final test, data seed 58, 3 seeds, run once: circuit 6.0 % (6.2 5.5 6.2); CNN on the original numbers 7.6 % (7.2 7.5 8.2).
- On the SAME discrete inputs the networks are clearly better: CNN 3.1 %, window network 3.8 %.
- The comparators cost about six times as many two-input gates as the circuit itself (about 6300 against 1050 per window).

Seed 57 was not used. Seed 58 was used only by the 7 command lines of the final test. All tuning is on data seed 7, measured on 2000 examples kept out of training (--held 2000). 4000 training examples unless stated. No commits, no pushes.

1. DISCRETE INPUTS
Tuning, 512 gates, 3000 steps, pick 4, 2 seeds each, 16 settings compared. Columns: held error % (each) | gates in the circuit | gates for the comparators.
Real weights or real thresholds
  levels:8 + free 32:7:3, original numbers              14.1 (13.7 14.5) | 262
  the same on 6-bit numbers                             16.9 (17.3 16.4) | 267
  bank levels:16+slope:16:1,2,3+compare:16:2,3,4        19.3 (18.4 20.2) | 296
  the same on 6-bit numbers                             19.4 (20.9 17.9) | 294
Free units that only compare (whole:4 + free 32:7:2, change .5)
  6 bits, grid 1                                        13.1 (13.5 12.7) | 264 | 2966
  6 bits, grid 2                                        16.1 (16.5 15.7) | 276 | 2406
  6 bits, grid 4                                        15.3 (16.1 14.4) | 266 | 2074
  6 bits, grid 2, 12 neighbours                         16.6 (15.2 18.1) | 260 | 2304
  8 bits, whole:16, grid 4                              15.2 (14.5 16.0) | 261 | 3587
  5 bits, whole:2, grid 1                               16.4 (16.2 16.7) | 264 | 2368
Fixed discrete banks
  6 bits, whole:4+pairs:2:1,2,3,4                       14.8 (15.1 14.4) | 298 | 2794
  6 bits, whole:4+pairs:2:1,2                           15.0 (14.8 15.2) | 298 | 2141
  6 bits, whole:4+pairs:1:1,2,3,4                       15.3 (15.4 15.1) | 297 | 3616
  6 bits, whole:4+pairs:2:1,2,3,4,5,6                   16.3 (16.3 16.3) | 300 | 3216
  6 bits, whole:4+pairs:4:1,2,3,4                       18.1 (18.5 17.8) | 294 | 2124
  8 bits, whole:16+pairs:8:1,2,3,4                      16.8 (17.1 16.5) | 292 | 3224
With 2048 gates, pick 8, 6000 steps, 2 seeds: free comparators 6.7 (6.2 7.1), free units with real weights 6.6 (6.8 6.4), fixed discrete bank 7.7 (7.7 7.7; seeds 3 and 4: 8.2 7.1).

Cost of one comparator in two-input gates (AND and XOR, inversions free, my own construction, not minimised):
                                     6 bits             8 bits
  x_i >= constant                    4.1, at most 5     6.0, at most 7
  x_i >= x_j                         21                 29
  x_i >= x_j + t, |t| <= half range  30, at most 32     42, at most 44
"Gates for the comparators" builds equal parts once within a window. It does not share work between neighbouring windows, so it is too high for a circuit that slides.

2. WHAT REDUCES OVERFITTING AT 2048 GATES
Tuning, bank whole:4+pairs:2:1,2,3,4 on 6-bit numbers, pick 8, 6000 steps, 2 seeds. "2 added" = votes of the two circuits added up.
                                   train   held (each)       2 added   gates | comparators
  base (4 seeds)                   1.1     7.7 (7.7 7.7 8.2 7.1)  6.4 (mean of 6 pairs)   1140 | 7242
  stride 1                         1.8     5.6 (5.5 5.8)     4.8       1052 | 6508
  8000 examples, batch 4000        4.4     6.4 (6.6 6.2)     5.6       1015 | 6946
  16000 examples, batch 4000       6.2     7.3 (7.5 7.1)     6.5       966 | 6936
  same, 12000 steps                5.8     6.7 (6.8 6.7)     5.8       970 | 7028
  batch 2000 of the 4000           4.8     8.4 (8.6 8.3)     7.2       960 | 7192
  1024 gates                       4.8     9.6 (9.8 9.3)     7.3       564 | 4662
  512 gates, 3000 steps (4 seeds)  12.8    15.3 (15.8 14.1 15.6 15.6)  11.8 (mean of 6 pairs)   290 | 2864
  price 2 nats                     5.2     9.1 (8.8 9.3)     7.3       345 | 4340
  price 8 nats                     11.0    13.6 (13.5 13.6)  11.2      106 | 3046
  final sharpness .3               8.2     10.8 (10.8 10.8)  9.3       978 | 4748
  free comparators, stride 2       0.4     6.7 (6.2 7.1)     5.9       1042 | 9140
  free comparators, stride 1       1.0     6.1 (6.4 5.8)     5.3       1000 | 8169
  free real units, stride 2        0.2     6.6 (6.8 6.4)     5.6       996
Adding votes: 3 circuits 6.1 and 4 circuits 5.9 for base. Four circuits of 512 gates added up give 10.2, worse than one of 2048 gates (7.7).
- Helps: stride 1 (-2.1 points), adding votes (-1.3 for two, at twice the size), 8000 examples (-1.3).
- Does not help: fewer gates, a price, smaller batches, softer votes. They close the gap between train and held only by raising the training error. The price is good for size, though: 345 gates at 9.1 % against 564 at 9.6 %.
- 16000 examples were worse than 8000. Training error is then about 6 %, so those circuits look short of steps or gates, not of data; twice the steps gave 6.7.
14 settings at this stage (13 more than those of question 1, because the 512-gate bank is the same setting as there).

3. SAME INPUTS, 8 SETTINGS PER LEARNER
Tuning, 2 seeds per setting, held error of the best setting (range over the 8 settings).
                                  circuit           CNN              window network
  bank whole:4+pairs:2:1,2,3,4    5.6 (5.6-15.3)    3.0 (3.0-7.3)    4.3 (4.3-9.7)
  original numbers                -                 6.9 (6.9-15.5)   6.5 (6.5-15.5)
Circuit settings: base, stride 1, batch 2000, price 2, price 8, 1024 gates, 512 gates, sharpness .3.
CNN: width 64/128 x epochs 30/100 x decay .01/1, rate 3e-3. Best on both inputs: 128, 100, 1.
Window network: width 256, stride 1/2 x rate 1e-3/3e-3 x epochs 30/100. Best: stride 1, 100 epochs, rate 1e-3 on the bank and 3e-3 on the numbers.
Not part of the equal comparison: networks on the comparators that the free circuits (stride 1) chose, one setting each: CNN 3.2 (2.9 3.5), window network 4.3 (1 seed).

EXPECTATION, written 10:05 UTC before any run on seed 58, code sha256 0caf265a...a147fc:
"Circuit 6.5 % (between 5 and 8); CNN on the original numbers 7.5 %; the circuit is not worse than that CNN. Secondary: the CNN on the same discrete inputs is clearly better than the circuit (about 3.5 %); votes of the 3 circuits added up: about 5.3 %."
Choice = lowest mean held error among the circuits with 4000 examples: the fixed bank, 2048 gates, stride 1.

FINAL TEST, data seed 58, 2000 test curves, 3 seeds, each command run once:
  circuit, discrete bank            6.0 (6.2 5.5 6.2) | 1045 gates + 6339 for the comparators
  CNN, original numbers             7.6 (7.2 7.5 8.2) | 171274 weights
  window network, original numbers  6.8 (7.1 6.7 6.7) | 72714 weights
  CNN, same discrete bank           3.1 (3.1 3.1 3.2) | 228874 weights
  window network, same bank         3.8 (3.8 3.8 3.6) | 441354 weights
  votes of the 3 circuits added up  4.2
The main expectation held. The added votes were better than I expected (4.2 against 5.3).

CONCLUSIONS
a) Real weights are not needed for the inputs: comparing whole numbers does as well here.
b) The inputs matter more than the learner. The same bank takes the CNN from 7.6 to 3.1. So "the circuit beats the CNN" is true only for a CNN on the original numbers and is mostly a statement about the inputs. With equal inputs the circuit has about twice the CNN's errors.
c) What remains is probably partly variance between runs: adding up three circuits removes 1.8 points on the final data. That is an interpretation; I did not add up networks for comparison.

WHAT SPEAKS AGAINST IT
- 2 seeds per tuning setting. Settings of question 1 differ between their two seeds by up to 3 points, so the order within a group there means little. In particular 13.1 for grid 1 is the best of 16 and grids 2 and 4 gave 16.1 and 15.3. I also can't say that free comparators beat the fixed bank: they were better at stride 2 (6.7 against 7.7) and worse at stride 1 (6.1 against 5.6).
- The held examples chose the settings, so the held numbers of the winners are somewhat too good. The final test does not have this problem, but it is one data seed; 2000 curves alone give about 0.5 points of uncertainty.
- Question 1 used other training and held examples (drawn without --pool) than questions 2 and 3. The bank with 512 gates gave 14.8 there and 15.0 for the same two seeds here. Don't compare across the two tables more finely than that.
- With 8000 and 16000 examples only a batch of 4000 was used at a time, so "more data" is mixed with "changing batches".
- 8 settings each is equal in number, not in kind: the circuit's 8 were chosen to study overfitting, those of the networks to get a low error. Several circuit settings outside the 8 were also tried (free units, more data).
- The window network has another width and other rates than the CNN. Its 6.8 on the original numbers is also better than the CNN's 7.6, so 7.6 is not the best a network can do there.
- "Gates" exclude adding up the votes and the rounding to 6 bits, whose range comes from the training curves.
- Size: 1045 gates plus about 6300 is the honest size per window. The bank with lags 1,2 at 512 gates needed fewer comparator gates (2141 against 2794) at about the same error; I did not try it at 2048 gates.

FAILURES AND CHECKS
- The container restarted at about 10:30. All 7 final lines were already complete in the log and were not repeated. Two side runs (networks on the chosen comparators, seed 7) were started again.
- `input_bits.py check` passes with 1 and with 2 threads on the final file: old bits identical, gains of discrete units exact, 258 comparators built from gates right for all 6-bit numbers and pairs, order of the bank right.
- The code did not change between the expectation and the final test (same sha256 afterwards).

FOR MERGING: your branch changed input_bits.py in the meantime (--single, --sharp0). My file does not have those, so please merge instead of replacing: learn(), Free.best() and the arguments are the places that overlap. My --price adds a cost to the test that accepts a step, exactly where your --single changed the loop. All my results come from the loop without --single.

COMMANDS (from experiments/, one thread per process)
  python input_bits.py circuit --data 58 --round 6 --encoding whole:4+pairs:2:1,2,3,4 --inputs .5 --gates 2048 --pick 8 --steps 6000 --stride 1 --seeds 1 --votes FILE     (also seeds 2, 3; 21 min each)
  python input_bits.py cnn --data 58 --encoding real --width 128 --epochs 100 --decay 1 --seeds 1 2 3
  python input_bits.py window --data 58 --encoding real --width 256 --stride 1 --rate 3e-3 --epochs 100 --seeds 1 2 3
  python input_bits.py cnn --data 58 --round 6 --encoding whole:4+pairs:2:1,2,3,4 --width 128 --epochs 100 --decay 1 --seeds 1 2 3
  python input_bits.py window --data 58 --round 6 --encoding whole:4+pairs:2:1,2,3,4 --width 256 --stride 1 --rate 1e-3 --epochs 100 --seeds 1 2 3
Tuning: the same with --held 2000 --pool 16000 and data seed 7.

## Merged and checked here
input_bits.py (checksum equal) was merged with --single and --sharp0. Three commands of either version give the same line as before, `check` passes.
First looks with --single, data 7, 1000 examples, 512 gates, 500 steps, windows of 8 at every place, 6-bit numbers, one seed (test / train):
bank whole:4+pairs:2:1,2,3,4: 31.1 / 26.9 without, 12.7 / 8.5 with --single (20 and 31 s). Only free comparators, --single: 15.0 / 8.8; the same with price 1: 17.8 / 12.7 with about half the comparator gates (1493 against 2885).
