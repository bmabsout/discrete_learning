# One automatic rule with the recipe of the main learner, on unused data (seed 71)

TASK D, REPORT (part 1 of 2; part 2 is the complete file)

MAIN QUESTION: is the rule's mean over the three kinds lower than that of the best single way? YES on data seed 71: 15.78 against 20.95 for learned .3. Nearly all of the gain is on half-mirrored curves (5.05 against 10.95) and scrambled curves (38.70 against 48.95). On ordinary curves the rule is slightly worse (3.60 against 2.95), and one of its two decisions there was wrong.

FINAL TEST, data seed 71, once, percent wrong, seeds 1 / 2. All arms: window 8, stride 1, sharpness 1.4 throughout, 2048 gates, 5000 steps, pick 8, 4000 examples, better bits; references with --single.

                       ordinary          half-mirrored       scrambled          MEAN    seed 1, seed 2
rule                   4.1  3.1   3.60    5.6  4.5   5.05   38.9 38.5  38.70   15.78   16.20 15.37
control (--stay)       3.9  3.1   3.50   28.4 30.3  29.35   53.6 54.4  54.00   28.95   28.63 29.27
fixed                  3.4  3.0   3.20   28.7 28.6  28.65   54.3 53.8  54.05   28.63   28.80 28.47
learned .3             3.0  2.9   2.95   11.2 10.7  10.95   47.9 50.0  48.95   20.95   20.70 21.20
released .75          11.7 12.4  12.05   15.2 15.4  15.30   37.2 36.0  36.60   21.32   21.37 21.27

The best reference for each kind gives a mean of 16.83, so the rule is 1.05 below even that. This comes entirely from half-mirrored curves; on the other two kinds the best reference is better than the rule.

DECISION OR PROGRAM? The control you asked for is my program with full sharing to the end and everything else as in the rule. Its mean is 28.95, against 28.63 for fixed. So my program by itself brings nothing, and the whole gain comes from the decision. That also answers caveat 3 of my last report, for this recipe.

THE RULE NOW (option --groups)
- One circuit for all until 30% of the steps, 10% of the examples kept out until then.
- The ways compared on the kept-out examples: one circuit; 2, 3 or 4 groups of positions, each sharing one circuit; one circuit per position.
- The groups come from a clustering (average linkage) of the positions by how well the gains at one position on the learning examples agree with the gains at another on the kept-out ones.
- Decision at 30%: if equal weights are worth at least as much as separate ones, keep one circuit to the end. Otherwise take the fewest groups that bring 60% of what separate circuits bring beyond one circuit. If none does, separate circuits.
- One run, no branching, no test error used, same steps and gates.

WHAT IT DECIDED ON 71 (worth at the decision, best = 100: one circuit / 2 / 3 / 4 groups / separate)
ordinary 1:       2 groups, WRONG     30 47 55 65 54   positions 0-28 and 29-32
ordinary 2:       one circuit         60 72 77 77 54
half-mirrored 1:  3 groups            20 51 78 86 89   0-12 with 30-32, 13-19, 20-29
half-mirrored 2:  3 groups             8 45 75 81 88   0-13, 14-19, 20-32
scrambled 1:      separate            43 45 49 54 89
scrambled 2:      separate            38 49 54 58 89
(100 is the regression, which is only printed and cannot be chosen.)

AGAINST THE PREDICTION (written 15:44 UTC, before seed 71 was used)
- mean: rule about 16 (15.8), learned about 22 (20.95), released 21-23 (21.3), fixed about 29 (28.6), rule better by about 5 (5.2): yes.
- ordinary, "one circuit, within .5 of fixed and learned, control identical to the rule": partly wrong. Seed 1 split into 2 groups; the rule is .4 above fixed but .65 above learned. In seed 2 control and rule both give 3.1.
- half-mirrored, "3 groups, 5 to 8%, at least 3 below learned, control about 28": yes (5.05, 5.9 below).
- scrambled, "separate, 37 to 40, about 10 below learned, within 2 of released, control about 55": yes, except that it is 2.1 behind released, just outside.
- I named scrambled curves as the largest risk. The wrong decision came on ordinary curves instead.

WHAT SPEAKS AGAINST THE RESULT
1. The decision formula was found after all 10 tuning runs, from their logged numbers. Its first full run on a hard case was the final test itself.
2. "Stay with one circuit" is not reliable on ordinary curves: wrong in 1 of 2 runs on seed 71. It cost only .2 against the control (4.1 against 3.9), because two groups of ordinary positions are nearly harmless. Separate circuits would have been expensive.
3. On ordinary curves learned splits beat the rule in both seeds, and fixed beats it in one and trails it slightly in none (3.4 / 3.0 against 4.1 / 3.1).
4. On scrambled curves released is better in both seeds (by 1.7 and 2.5). It separates at 75% instead of 30%, so a later separation may be better there.
5. In half-mirrored seed 1 the last three positions (30-32) were put with the left region, which is not how the data were made. It still gave 5.6.
6. The groups suit half-mirrored data: a few regions of alike positions is exactly what "2 to 4 groups" assumes. I limited the number to 4 after 8 groups did badly on scrambled curves in tuning. Data with many small groups would not fit.
7. Two seeds, one source of data, one size.
8. The rule takes more time: 1340-1534 s per run against 858-1122 for the references, 4 at once with one thread each. Steps and gates are equal.
9. The final test ran in two parts (19 + 11 runs), same list, log and unchanged files, no failures. I looked at no result before all 30 were in.

TUNING, data seed 7, exactly 10 full runs (percent wrong). Your references there: ordinary fixed 3.65, learned 3.55; half-mirrored learned 11.85; scrambled separate 39.0.
Line = share of the best way that is enough to take a way with fewer circuits (the earlier form of the decision).
 1 half-mirrored s1, at .15, line 33%      2 circuits                       12.7
 2 half-mirrored s1, at .3, line 33%       2 circuits (left with right)     12.0
 3 scrambled s1, at .3, line 33%           one circuit (wrong)              55.6
 4 ordinary s1, at .3, line 33%            one circuit                       3.7
 5 half-mirrored s1, line 70%              3 groups                          5.9
 6 scrambled s1, line 70%                  8 groups                         45.6
 7 scrambled s1, line 100%                 separate                         37.9
 8 ordinary s2, line 70%                   one circuit                       3.6
 9 half-mirrored s2, line 67%, 2-4 groups  3 groups                          5.9
10 scrambled s2, line 67%, 2-4 groups      one circuit (wrong)              55.8
Runs 1-8 could also take 6, 8, 12 or 16 groups. Besides these there were three very short runs on data 7: one of 100 steps to see that the program works, and two of 200 steps with 256 gates to confirm that the old mode gives the same result as the committed file.

YOUR POINTS
- The 33% line does not carry over. At 30% of the steps one circuit was worth 40-56% of the regression on scrambled curves and 64-67% on ordinary ones; without the regression as a way, scrambled seed 2 (82%) was even above ordinary (78%). No such line is safe.
- Comparing "all together" with "each alone" directly orders all 18 logged cases of tuning correctly (3 kinds, 2 seeds, after 500, 1000 and 1500 steps). On 71 it was right in 5 of 6.
- An earlier decision works: at 30% the groups are already clear, and 70% of the steps remain to specialise. At 15% the 2-group result was slightly worse (12.7 against 12.0, one run each).
- Your idea of groups that keep sharing completely is what made the difference: 2 groups 12.0, 3 groups 5.9 on the same seed. The third group is the border, where windows see both halves.

A NEXT STEP, IF YOU WANT ONE (not tried): learned splits inside each group should help on ordinary curves, where they beat full sharing here (2.95 against 3.20).

CHECKS: "weigh_evidence.py check" passes with 1 and 4 threads; it now also tests that positions in one group keep one circuit, that planted groups are found, and the decision itself. Without --groups the rule is the one of Task C.

FILES: only experiments/weigh_evidence.py changed, 21254 bytes, sha256 0992f0a561cd9a6786c7e60ba0c1357eb4e431a6c2826d8caea19488f17b7241, based on 11022a2. discover_sharing.py unchanged (sha256 b6389452...). Nothing was committed, pushed or posted.

Commands of the final test, COMMON = --data 71 --examples 4000 --steps 5000 --gates 2048 --pick 8 --encoding levels:16+slope:16:1,2,3+compare:16:2,3,4 --inputs 0.5 --window 8 --stride 1 --sharp0 1.4 --sharp 1.4, plus nothing, --half-mirrored or --shuffled, and --seeds 1 or 2:
rule:       weigh_evidence.py learn --groups --verbose --begin 0.3 COMMON
control:    weigh_evidence.py learn --groups --verbose --begin 0.3 --stay COMMON
references: discover_sharing.py learn --free-pattern --single COMMON with --price 1000 --together | --price 0.3 --together | --price 0 --together --release 0.75

Correction sent later, on point 3 of "what speaks against the result": on ordinary curves both learned splits and fixed are
better than the rule in both seeds (fixed 3.4 / 3.0, learned 3.0 / 2.9, rule 4.1 / 3.1). All tables are right.
