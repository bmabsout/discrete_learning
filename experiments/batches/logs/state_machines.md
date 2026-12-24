# State machines against repeating circuits (separate study)

RESULT
On every task that one pass can do, state-machine learners beat ours clearly: fewer examples, a small fraction of a second instead of 10-100 s, smaller solutions. Exact learners do fail with noise, but a simple state-machine learner with a description length does not, and it also beats ours there. Multiplication needs a two-dimensional machine. With a two-bit cell and one table per bit, that is also learned from about 50 examples, and with 10 % noise, better than ours. What remains for ours is generality: it was not told about states, one-step memory or repetition.

Prediction, written before the main runs: "on the one-pass tasks the state machines need 5 to 10 times fewer examples than ours (about 10 against 50 to 100) and a thousandth of the time. With noise, merge and smallest fail already at 1 %; ours survives 1 and 3 % with 200 or more examples and mostly 10 % on addition, but the two noise-tolerant state machines do too, with fewer examples."
It held for a+b, a-b, 5*a, and for the machines with noise. It was too kind to ours on a+b+c, a>b and max. I predicted nothing for the 2D machines.

METHODS (same training sets, 12-bit numbers, seeds 1200-1207)
- merge: red-blue evidence-driven state merging for Mealy machines, no error allowed.
- smallest: smallest consistent Mealy machine by SAT, k = 1, 2, ... 8 states, so the size is proven minimal. Limit 60 s clean, 20 s with noise.
- merge-mdl: same merging, but by marginal likelihood (Beta prior). Tolerates noise.
- table-mdl: annealing over the transition table for each k, least description of table + exceptions. This is our criterion on the classical representation. Tolerates noise.
- ours: population_descent.run, method pop, unchanged, 10 s on all 4 CPUs. a+b+c never worked in 10 s, so it also got 100 s.
Same information: the symbol of step i is the cell's own input bits, the output of step i is the bit the cell votes for. The flipped bits are the same for all methods.
a > b: one output, only at the last step; the machine sees "unknown" before it, our loss only uses the last cell.
max(a, b): read from the HIGHEST digit in both methods. From the lowest digit no causal machine exists, and none in our layout either, since cells only read earlier cells.

(a) TABLES
Right out of 8 training sets. Columns: number of examples. Time: median (longest) in seconds. Size: median of the right ones, states / nats for machines, gates per cell / nats for ours. "-" = not run.

No noise
| task | method | 5 | 10 | 20 | 50 | 100 | 200 | 500 | 1000 | time | size |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a+b | merge | 8 | 8 | 8 | 8 | 8 | 8 | 8 | - | .0002 (.001) | 2 / 11 |
| a+b | smallest | 8 | 8 | 8 | 8 | 8 | 8 | 8 | - | .009 (.06) | 2 / 11 |
| a+b | merge-mdl | 8 | 8 | 8 | 8 | 8 | 8 | 8 | - | .0015 (.01) | 2 / 11 |
| a+b | table-mdl | 8 | 8 | 8 | 8 | 8 | 8 | 8 | - | .0005 (.13) | 2 / 11 |
| a+b | ours | 0 | 0 | 6 | 8 | 8 | 8 | 8 | - | 10 | 9 / 104 |
| a-b | all four machines | 8 | 8 | 8 | 8 | 8 | 8 | 8 | - | .0002-.009 (.09) | 2 / 11 |
| a-b | ours | 0 | 2 | 5 | 8 | 8 | 8 | 8 | - | 10 | 8 / 92 |
| 5*a | merge | 7 | 8 | 8 | 8 | 8 | 8 | 8 | - | .0002 (.001) | 5 / 23 |
| 5*a | smallest | 8 | 8 | 8 | 8 | 8 | 8 | 8 | - | .04 (.24) | 5 / 23 |
| 5*a | merge-mdl | 7 | 8 | 8 | 8 | 8 | 8 | 8 | - | .004 (.03) | 5 / 23 |
| 5*a | table-mdl | 8 | 8 | 8 | 8 | 8 | 8 | 8 | - | .13 (1.2) | 5 / 23 |
| 5*a | ours | 0 | 1 | 6 | 8 | 8 | 8 | 7 | - | 10 | 9 / 103 |
| a+b+c | all four machines | 0 | 1 | 7 | 8 | 8 | 8 | 8 | - | .0004-.04 (.46) | 3 / 43 |
| a+b+c | ours 10 s | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - | 10 | - |
| a+b+c | ours 100 s | - | - | - | 1 | 4 | 5 | 3 | - | 100 | 14 / 191 |
| a>b | merge | 0 | 0 | 0 | 5 | 7 | 8 | 8 | 8 | .0002 (.01) | 2 / 11 |
| a>b | smallest | 0 | 0 | 1 | 6 | 5 | 8 | 8 | 8 | .01 (.12) | 2 / 11 |
| a>b | merge-mdl | 0 | 0 | 0 | 5 | 7 | 8 | 8 | 8 | .001 (.01) | 2 / 11 |
| a>b | table-mdl | 0 | 0 | 0 | 6 | 7 | 8 | 8 | 8 | .0004 (.1) | 2 / 11 |
| a>b | ours | 0 | 0 | 0 | 0 | 1 | 0 | 7 | 8 | 10 | 4 / 81 |
| max | merge | 0 | 2 | 6 | 8 | 8 | 8 | 8 | 8 | .0003 (.003) | 3 / 22 |
| max | smallest | 2 | 5 | 7 | 8 | 8 | 8 | 8 | 8 | .02 (.22) | 3 / 22 |
| max | merge-mdl | 0 | 0 | 5 | 8 | 8 | 8 | 8 | 8 | .003 (.05) | 3 / 22 |
| max | table-mdl | 0 | 3 | 6 | 8 | 8 | 8 | 8 | 8 | .05 (.66) | 3 / 22 |
| max | ours | 0 | 0 | 0 | 1 | 7 | 5 | 5 | 3 | 10 | 12 / 141 |

Noise. Each entry: right of 8 at 5, 10, 20, 50, 100, 200, 500 examples. Ours was only run at 50 / 200 / 500 (a+b+c: only 500, with 100 s).
| task | method | 1 % | 3 % | 10 % |
|---|---|---|---|---|
| a+b | merge, smallest | 3 1 1 0 0 0 0 | all 0 | all 0 |
| a+b | merge-mdl | 8 8 8 8 8 8 8 | 6 6 8 8 8 8 8 | 0 1 5 7 7 8 8 |
| a+b | table-mdl | 8 8 8 8 8 8 8 | 8 8 8 8 8 8 8 | 6 8 8 8 8 8 8 |
| a+b | ours 50/200/500 | 7 8 8 | 7 8 8 | 6 8 8 |
| a-b | merge, smallest | 3 1 1 0 0 0 0 | all 0 | all 0 |
| a-b | merge-mdl | 8 7 8 8 8 8 8 | 6 5 8 8 8 8 8 | 2 2 5 7 8 8 8 |
| a-b | table-mdl | 8 8 8 8 8 8 8 | 8 8 8 8 8 8 8 | 8 8 8 8 8 8 8 |
| a-b | ours 50/200/500 | 8 7 8 | 7 8 7 | 6 8 7 |
| 5*a | merge, smallest | 3 1 1 0 0 0 0 | all 0 | all 0 |
| 5*a | merge-mdl | 5 8 8 8 8 8 8 | 5 8 8 8 8 8 8 | 3 4 8 8 8 8 8 |
| 5*a | table-mdl | 8 8 8 8 8 8 8 | 8 8 8 8 8 8 8 | 4 8 8 8 8 8 8 |
| 5*a | ours 50/200/500 | 7 7 7 | 7 8 7 | 5 8 7 |
| a+b+c | merge, smallest | all 0 | all 0 | all 0 |
| a+b+c | merge-mdl | 0 1 6 7 8 8 8 | 0 0 2 6 6 8 7 | 0 0 0 0 0 2 1 |
| a+b+c | table-mdl | 0 1 7 8 8 8 8 | 0 1 7 8 8 8 8 | 0 0 5 8 8 8 8 |
| a+b+c | ours 500, 100 s | 1 | 3 | 5 |
| a>b | merge | 0 0 0 3 1 1 0 | 0 0 0 1 0 0 0 | all 0 |
| a>b | smallest | 0 0 1 3 1 1 0 | 0 0 0 1 0 0 0 | all 0 |
| a>b | merge-mdl | 0 0 0 4 7 8 8 | 0 0 0 3 6 7 7 | 0 0 0 2 2 6 6 |
| a>b | table-mdl | 0 0 0 6 7 8 8 | 0 0 0 6 7 7 7 | 0 0 0 6 6 7 6 |
| a>b | ours 50/200/500 | 0 2 6 | 0 0 6 | 0 0 2 |
| max | merge | 0 1 1 0 0 0 0 | all 0 | all 0 |
| max | smallest | 1 1 1 0 0 0 0 | all 0 | all 0 |
| max | merge-mdl | 0 0 5 7 8 8 8 | 0 0 3 7 8 8 8 | 0 0 0 2 7 8 8 |
| max | table-mdl | 0 5 6 8 8 8 8 | 0 5 6 8 8 8 8 | 0 2 7 8 8 8 8 |
| max | ours 50/200/500 | 0 4 8 | 0 6 6 | 1 4 5 |
Times with noise: merge-mdl median 1-26 ms, at most 0.2 s; table-mdl median 0.01-0.7 s, at most 7.3 s; sizes as without noise.

Multiplication: why one pass is not enough
- Counting (Myhill-Nerode): after n digits of a and b, lowest first, 4, 16, 64, 256, 1024 different states are needed for n = 1..5, so 4^n and no finite machine. Addition always needs 2.
- Square root, highest digits first: 4, 16, 61, 244, 970. From the lowest digit it is not causal at all.
- Machines fitted to ALL n-bit products grow without end: state merging gives 1, 7, 25, 93, 357 states (n = 1..5). SAT proves 7 is minimal for n = 2; for n >= 3 it found none with up to 12 states.

Two-dimensional machines on the grid of reuse_descent.py, trained on 4-bit products, tested on 12 bits. Checked again on 32 bits; the verdicts were the same.
| method | 5 | 10 | 20 | 50 | 100 | 200 | time | size |
|---|---|---|---|---|---|---|---|---|
| fewest states, SAT | 0 | 0 | 0 | 0 | 0 | 0 | .06 (6) | - |
| two state bits, fewest table entries, SAT | 0 | 0 | 4 | 7 | 8 | 8 | 0.6 (1.4) | 24 entries / 22 nats |
| same, may also read the cell above, SAT | 0 | 0 | 4 | 7 | 8 | 8 | 12 (18) | 24 / 25 |
| two state bits, annealed table + exceptions | 0 | 0 | 6 | 8 | 8 | 8 | 10, 1 CPU | 24 / 22 |
| same, may also read the cell above | 0 | 1 | 6 | 8 | 8 | 8 | 10, 1 CPU | 24 / 25 |
| ours, 25 s on 4 CPUs | 0 | 0 | 0 | 1 | 4 | 5 | 25 | 8.5 gates / 104 |

With noise (examples 50 / 100 / 200)
| method | 1 % | 3 % | 10 % |
|---|---|---|---|
| all exact 2D learners (only 200 run) | 0 | 0 | 0 |
| annealed | 7 8 8 | 7 8 8 | 8 8 8 |
| annealed, may read above | 8 8 8 | 7 8 8 | 8 8 8 |
| ours (only 200 run) | 3 | 4 | 4 |

(b) WHERE BETTER, WHERE WORSE, WHY
Worse:
- All one-pass tasks. All 8 sets right from: a+b and a-b 5 examples against 50; 5*a 5-10 against 50; a+b+c 50 against never; a>b 200 against 1000; max 50 against never (best 7 of 8, at 100 examples).
- For a+b+c, a>b (200 or more examples) and max, the cause is mostly the search, not the criterion. Wrong solutions usually have a clearly higher loss than right ones: a+b+c at 500 examples 817-1208 nats wrong against 222-531 right; a>b at 200 examples 71-102, against 59 for a right circuit at 100. In max at 500, three wrong circuits had no training errors at all but were longer (167-202 against 134-189, partly overlapping).
- More examples can hurt ours at a fixed time (max: 7, 5, 5, 3 of 8 at 100, 200, 500, 1000). Probably because each step costs more, so the search gets less far; I did not test this separately.
- With 50 examples or fewer on a>b, the examples themselves do not determine the answer (one bit per example). Machines fail there too.
Better:
- Than the exact learners, as soon as there is noise. Your expectation is right there: at 200-500 examples ours still gets a+b, a-b and 5*a right in 7-8 of 8 even at 10 % noise. But that advantage belongs to the description length, not to circuits: table-mdl does the same with 5-10 examples.
- Than the fewest-states 2D machine on multiplication (5 against 0 of 8 at 200 examples). That machine fits every example and is still wrong on longer numbers, because the number of states does not charge for table entries that no example visits. Counting table entries, or gates as we do, fixes it. This is the best argument for a gate or table description that I found.
- In generality: the same code does one pass, one answer, the other direction and the grid, and finds repetition and wiring itself.

(c) WHAT SPEAKS AGAINST THE COMPARISON
1. The machines get more prior knowledge: one rule for every step, memory from one step to the next only, a fixed start state. Ours may differ per cell at a price and also reads two cells back. The 2D cell knows even more from me: exactly two state bits, output = first bit, which neighbours exist. So this measures how much that knowledge is worth, not only which search is better.
2. Our time is a fixed budget, not the time to the solution, and uses 4 CPUs; the machines use one. The ratio of about 1000 or more is therefore only an upper limit.
3. The settings of ours were tuned at 200-1000 examples and used at 5-500. a+b+c got 100 s because 10 s never worked; its 4800-step setting from the docstring did not finish a batch in 100 s and was not tested.
4. Only 8 training sets: 5 against 7 of 8 means nothing. The noise levels share the seeds, so they are not independent.
5. Tasks with few states favour machines. I did not test a task with many states but a small circuit; that is where circuits should win, and the comparison worth doing next.
6. The annealed 2D learner was added after I had seen the other 2D results. I tried it on seeds 900 and 901 first and did not change it afterwards. The factored cell, too, was only built after the fewest-states version had failed.
7. Size in nats is not on one scale: ours describes wiring among 24 gates and 5 votes, the machines a small table.

CHECKS
check_machines.py shares no code with the learners. It proves one-pass machines right for every length by following all reachable pairs with the true rule, and does the same for our circuits (every length from the training length on). Products are tested on random 32-bit numbers, not proven.
It disagreed with my logs in 2 cases, where the ~2000 long test numbers had missed a rare error: smallest, a>b, 1 %, 200 examples, seed 1200; and ours, a>b, 3 %, 500 examples, seed 1203. Both count as wrong above. Three circuits (ours, a>b, 50 examples, with noise) had too many states for the proof; they fail on test numbers anyway. The fewest-states 2D machines were only judged by state_machines.py itself (they failed there).

State: two new files, state_machines.py (901 lines) and check_machines.py, untracked in experiments/. No existing file changed; nothing committed, pushed or posted. python-sat is needed in addition to numpy and numba.

Rerun here before adding the files (checksums equal): `state_machines.py check` passes, and a + b + c and max(a, b) with 20 and 50 examples, without
noise and with 10%, give exactly the counts of the tables above. check_machines.py agrees with all verdicts. Needs python-sat.
Correction from the study: the 3 right solutions of merge-mdl for a + b + c at 10% noise had a median of 5 states / 92 nats.

## Interim result of the follow-up (reported by the study, proofs still to run)
repeat_exchange.py unchanged, 10 s on 4 CPUs, same training sets, right out of 8 at 5 / 10 / 20 / 50 / 100 / 200 / 500 examples (- not run):
a + b 2 8 8; a - b 0 8 8; 5 * a 4 8 8; a + b + c - - 0 8 - 8 8; max(a, b) - - 2 8 - 8 8; a > b - - - 0 4 6 8.
Before (population_descent.py, 10 s): a + b 0 0 6, a - b 0 2 5, 5 * a 0 1 6 at 5, 10, 20; a + b + c 0 everywhere; max 0 1 5 5 at 20, 50, 200, 500; a > b 0 1 0 7 at 50, 100, 200, 500.
The new engine searches faster and allows strictly repeating patterns only, as the state machines do. Which of the two helped is not separated.
