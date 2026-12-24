# Many states, small circuit

REPORT, part 1 of 3: MANY STATES, SMALL CIRCUIT. Parts 2 and 3 are the files.

RESULT
- Against tables of states: yes, clearly. With 500 examples our circuits solve 3 adders (8 states, 512 table entries) 8/8 and 5 parities (32 states) 7/8, where all four table learners get 0/8. State merging needs 5000 examples for 3 adders (6/8); ours gets 7/8 with 100.
- Against a factored machine (state bits with their own tables, one output table): ours is better where the OUTPUT mixes many parts (3 adders 8/8 against 2/8, parities 5: 7/8 against 0/8). On plain delays the factored machine is as good and quicker, with a shorter description.
- Against the same machine whose tables may read each other within a step ("layered", really a circuit of small tables): equal on 3 adders with 500 examples, no clear difference on parities 5 and 6. Ours is ahead on adders with few examples (100 examples: 7/8 against 0/8). That is a difference of search, not of what can be written down.
So most of the gain belongs to factoring plus depth within a step, not to 2-input gates as such.

TASKS, 16 steps, one output per step. States proven by partition refinement: exactly 2^m, all reached.
  adders m    (a1+b1) xor (a2+b2) xor ..., 2m inputs. Table entries: m=2: 64, 3: 512, 4: 4096
  parities m  each step names one of m counters and says whether it counts; output is that counter mod 2, 0 for an unused name. m=3: 64, 4: 128, 5: 512, 6: 1024, 8: 4096
  delay m     input xor input m steps ago. m=6: 128, 8: 512, 10: 2048, 12: 8192
A cell sees its inputs plus inputs and gates of ONE cell before, the same view as the machines have.

(a) TABLES. Successes of 8 seeds (1300-1307), 500 examples. Annealed learners: 30 s limit, 4 CPUs. Table learners: 30 s limit, 1 CPU, 4 runs in parallel.
| task | ours (exchange) | layered | factored | merge | merge-mdl | smallest | table-mdl |
|---|---|---|---|---|---|---|---|
| adders 1 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |
| adders 2 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |
| adders 3 | 8 | 8 | 2 | 0 | 0 | 0 | 0 |
| parities 2 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |
| parities 3 | 8 | 8 | 8 | 8 | 8 | 8 | 5 |
| parities 4 | 8 | 8 | 8 | 8 | 8 | 0 | 0 |
| parities 5 | 7 | 4 | 0 | 0 | 0 | 0 | 0 |
| parities 6 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| delay 2 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |
| delay 4 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |
| delay 6 | 8 | 8 | 8 | 8 | 6 | 0 | 0 |
| delay 8, 32 steps * | 8 | 8 | 8 | 0 | 0 | - | - |
| delay 10, 32 steps * | 8 | 8 | 8 | 0 | 0 | - | - |
| delay 12, 32 steps * | 8 | 8 | 8 | 0 | 0 | - | - |
Two seeds, 120 s: adders 4 (16 states): ours 1/2, layered 0/2, factored 0/2. parities 8: 0/2 for all three (ours with K=72).
* My mistake: 16 steps do not determine delay m for 2m >= 16, because a chain of the last m OUTPUTS is the same function up to there. In the first runs with 16 steps delay 8 / 12 gave ours 3 / 0, layered 8 / 5, factored 4 / 5. All 21 wrong solutions that could be judged are proven right on every 16-step input (2 more had too many states to judge). I repeated them with 32 steps. `merge` gave up there at my limit of 300 states, close above the 256 of delay 8, so its 0 on delay 8 says little.

Examples needed (successes of 8; population_descent 30 s in the last row):
| task | learner | 20 | 50 | 100 | 200 | 500 | 1000 | 2000 | 5000 | 20000 |
|---|---|---|---|---|---|---|---|---|---|---|
| adders 2 | ours | 5 | 8 | 8 | - | 8 | | | | |
| adders 2 | layered | 0 | 2 | 8 | - | 8 | | | | |
| adders 2 | factored | 0 | 5 | 8 | - | 8 | | | | |
| adders 2 | merge | 0 | 0 | 3 | 6 | 8 | | | | |
| adders 3 | ours | - | 3 | 7 | 7 | 8 | | | | |
| adders 3 | layered | - | 0 | 0 | 1 | 8 | | | | |
| adders 3 | merge (60 s) | - | - | - | - | 0 | 0 | 0 | 6 | - |
| parities 3 | ours | 0 | 8 | 8 | - | 8 | | | | |
| parities 3 | layered | 1 | 7 | 8 | - | 8 | | | | |
| parities 3 | factored | 0 | 8 | 8 | - | 8 | | | | |
| parities 3 | merge | 0 | 1 | 5 | 8 | 8 | | | | |
| parities 4 | merge | 0 | 0 | 0 | 4 | 8 | | | | |
| parities 5 | merge | - | - | - | - | 0 | 0 | 0 | 0 | 8 |
| parities 6 | merge | - | - | - | - | 0 | 0 | 0 | 0 | - |
| delay 6 | ours, layered, factored (each) | 8 | 8 | 8 | - | 8 | | | | |
| delay 6 | merge | 0 | 0 | 0 | 1 | 8 | | | | |
| pop, 500 examples | | adders 2: 0/8 | parities 3: 1/8 | delay 4: 8/8 | | | | | | |

Size of right solutions, middle, units / nats (500 examples; delay 12 with 32 steps):
| task | ours, gates | layered, tables | factored, tables | smallest machine, states |
|---|---|---|---|---|
| adders 2 | 14 / 169 | 4 / 30 | 4 / 27 | 4 / 133 |
| adders 3 | 24 / 292 | 5 / 40 | 6 / 48 | 8 / 1420 |
| adders 4 | 30 / 367 (one run) | - | - | 16 / 14196 |
| parities 4 | 27.5 / 331 | 8.5 / 50 | 5.5 / 39 | 16 / 444 |
| parities 5 | 31 / 374 | 14 / 90 | - | 32 / 2129 |
| delay 12 | 15 / 179 | 11 / 28 | 11 / 27 | 4096 / 73817 |
Nats are not comparable between the columns: the tables' nats are at price .5 and leave out the output entries, which the loss counts separately; ours include 5 votes.
Time: merge takes milliseconds to 2 s with 500 examples. The annealed learners stop only after a solution has been stable for 3 times the time it took to find (at least 5 s), so read their times as limits. Time to FIND for ours on adders 3: 0.8 to 29 s; on adders 4: 97 s.

STEP 3, repeat_exchange.py unchanged on the six old tasks, same training sets (seeds 1200-1207), 10 s, 4 CPUs; in brackets population_descent at 10 s:
| task | 5 | 10 | 20 | 50 | 100 | 200 | 500 |
|---|---|---|---|---|---|---|---|
| a+b | 2 (0) | 8 (0) | 8 (6) | | | | |
| a-b | 0 (0) | 8 (2) | 8 (5) | | | | |
| 5*a | 4 (0) | 8 (1) | 8 (6) | | | | |
| a+b+c | | | 0 (0) | 8 (0) | | 8 (0) | 8 (0) |
| max | | | 2 (0) | 8 (1) | | 8 (5) | 8 (5) |
| a>b | | | | 0 (0) | 4 (1) | 6 (0) | 8 (7) |
So most of the old gap was the slow search. What remains: state merging still needs fewer examples there, and milliseconds. The wrong a>b solutions at 100 and 200 examples have no training errors and the same length as the right ones: ties that the examples do not decide. NOT DONE: the 100 s runs of this step; 10 s was already enough nearly everywhere and the time went into the delay repeat.

PROOFS: check_many.py (shares no code) explores all joint states with the true rule. Every verdict in the logs agrees, except 2 delay 12 solutions with too many states to judge, which the test numbers already show wrong. check_machines.py confirms all 168 verdicts of step 3.

PREDICTION, written before seeds >= 1300 (in the docstring), against the outcome
- Right: merging solves adders 2 and delay 6 and fails adders 3, parities 6, delay 10. Factored solves no parities from 5 on, and all delays once they are determined. Layered gets about half of parities 5. Ours gets all of adders 3 and most of parities 5.
- Wrong: merging fails parities 5. Factored gets 2/8 on adders 3, not most. Ours gets only 1/8 on parities 6, which is hardly "some".
- Wrong, and the interesting one: I expected merging to need the fewest examples for small m. On these tasks it needs the most, already at 4 states.
- Second prediction, before the repeats and the adders 3 / merge curves: right on delays for the annealed learners and on 2000 or more examples for merging adders 3. Wrong: merging on delay 8; layered from 100 examples (it needs 500); ours in most runs from 50 (3/8); merging parities 5 at 1000 (0/8 up to 5000, 8/8 at 20000).

(b) WHY
- Tables: every entry has to be seen, and the entries are the product. Merging has no training errors on adders 3 and parities 5, but is left with 34 to 89 states instead of 8 or 32: the evidence per pair of states is too thin, so it merges wrongly or not at all.
- Factored: the state is now a sum, but the output table still has to read all parts at once, so WITHIN a step it is a product again. In 4 of its 6 failures on adders 3 it has no training errors, but entries nobody saw.
- Layered against ours: with 50 to 200 examples of adders 3 layered nearly always stays at the EMPTY solution. Its loss there is e.g. 1114 nats at 100 examples, a right solution would be far below. So the examples are enough and its search fails: an xor of three sums gives a table learner no partial credit. Ours gets out. I did NOT separate which of our parts does that (descent over all changes of a gate, votes with graded loss, loss only up to the first wrong output).
WHAT IS LEFT THAT ONLY GATES DO: nothing in what can be expressed; small tables that read each other are circuits. What I measured is an advantage in search on adders with few examples and on 4 adders. Whether it comes from gates or from our engine is open. The clean test would be the exchange engine with small tables in place of gates, or the layered machine with votes and the loss up to the first wrong output.

(c) WHAT SPEAKS AGAINST THE COMPARISON
- The factored and layered learners are mine and new, tuned on a few seeds (20-25) with about as many trials as ours. A better search could close the gap on few examples.
- Ours uses the loss up to the first wrong output; the rivals do not. All three get growing lengths (1, 2, 4, 8, all steps).
- Annealed learners use 4 CPUs, table learners 1. The limit of 30 s decides parities 5 and 6: failures there have training errors, so they are unfinished searches. 7/8 against 4/8 is not significant with 8 seeds.
- Only 2 seeds for adders 4 and parities 8, so 1/2 against 0/2 is an existence proof and no more.
- Merging is greedy: its need for examples is not a bound for every table learner. Limit 300 states, 60 s in the long curve (at 2000 examples of adders 3 some runs hit the time).
- The delay repeat, the adders 3 curve and the long merging runs were added after seeing the main results. population_descent ran on three small tasks only.
- The families are made for this question: independent bits and an xor. Nothing here says how often real tasks look like that. No noise was tested.
- My queues were stopped twice by a 2 hour limit and resumed; finished runs were not repeated. One proof (7 s, low priority) ran beside timed runs.

FILES (experiments/, untracked, nothing committed or posted; no existing file changed)
18db474ce77fddf1b3e629c67ece24b205a349b2c2ec7736d761e8f490aef7c8  many_states.py (28137 bytes)
b21002044a16e2114c735ba46ba4a21195173ed83b914519b72f28bafbc72b33  factored_machine.c (7749 bytes)
8dd8d23b25078bdef056eed7b2a13ea05ecf2734c0bced4ffec9c0d4ad068905  check_many.py (8144 bytes)
`many_states.py check` says "all right" for this version. During the runs I added --steps (default 16, unchanged behaviour), a stage of 16 steps that is only used for longer examples, the record of the steps in the log, and the note on delay in the docstring.
