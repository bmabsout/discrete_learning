# One rule that decides how much positions share

TASK C, REPORT (part 1 of 2; part 2 is the complete code)

RESULT: success by your criterion on data seed 65. The rule's mean error over the three kinds is 20.31. The best reference for each kind gives a mean of 21.29 (the limit was 23.29), and the best single fixed choice, released, gives 23.18. The clearest gain is on half-mirrored curves, but only in 2 of 3 seeds. On scrambled curves the rule is level with released.

THE RULE (new file weigh_evidence.py, one run, one decision)
- One shared circuit until 70% of the steps. Until then 10% of the examples take no part in learning.
- At every step, 7 ways of weighing the evidence of all positions say which change they would choose for each position: equal weights; extra weight on itself of .05, .1, .2, .4; only itself (1.0); and a regression without negative weights of the held-out gains at p on the training gains of all positions. What each choice is worth on the held-out examples is added up (memory 500 steps).
- At 70%: stay with one circuit if equal weights are worth at least 33% of the best way, otherwise take the best way. The weights then stay fixed and all examples take part.
- Nothing is branched, no run is chosen afterwards, no test error is used. Same 5000 steps x 8 gates per run as the references.

FINAL TEST, data seed 65, percent wrong, seeds 1 / 2 / 3. 2048 gates, 5000 steps, pick 8, 4000 examples, the better input bits, all references with --single (commit 7457bf9).

            ordinary               half-mirrored           scrambled               MEAN    mean per seed
rule        7.9  8.6  8.4   8.30   14.8 15.3 19.0  16.37   36.2 37.0 35.6  36.27   20.31   19.6 20.3 21.0
fixed       9.2  8.9  8.6   8.90   28.5 27.9 27.5  27.97   51.7 53.8 51.2  52.23   29.70   29.8 30.2 29.1
learned .3  9.4 10.2  9.7   9.77   18.1 20.9 20.2  19.73   47.0 49.8 47.6  48.13   25.88   24.8 27.0 25.8
released   14.3 15.2 14.2  14.57   19.1 19.1 17.8  18.67   36.9 35.7 36.3  36.30   23.18   23.4 23.3 22.8
separate   24.7 26.1 25.9  25.57   24.3 25.0 24.1  24.47   37.2 36.4 36.7  36.77   28.93   28.7 29.2 28.9

Against released, the rule's mean over the kinds is lower for each of the 3 seeds (by 3.8, 3.0, 1.8).

WHAT IT DECIDED (worth of equal weights as a share of the best way, last printed value before the decision, rounded)
ordinary:       shared, shared, shared             about 33%, 50%, 58%
half-mirrored:  regression, regression, only itself    3%, 3%, 2%
scrambled:      only itself, three times               7%, 5%, 5%

AGAINST THE PREDICTION (written 11:05 UTC, before seed 65 was used)
- ordinary: "stays shared, within 1 point of fixed": yes, 0.6 better.
- half-mirrored: "level with or up to 2 points better than released": 2.3 better, slightly outside.
- scrambled: "separate weights, within 1.5 points of the better of released and separate": yes, level with released.
- mean "0 to 1 point above the best way of each kind": wrong, it is 1.0 below.
- "about 2 points below released": 2.9 below.

WHAT SPEAKS AGAINST THE RESULT
1. The decision on ordinary curves is close. In seed 1 equal weights stood at about 33% (rounded values 8 against 24) with the line at 33%, so it could have gone the other way. On tuning data the wrong choice there (regression) cost about 1.7 points (10.6 / 10.2 instead of 8.3 / 9.0), so one such error would move the overall mean by only about 0.2. The line itself was set on seed 7 with 2 runs.
2. The half-mirrored gain is 4.3 and 3.8 points in two seeds and a loss of 1.2 in the third. In that third run the rule took "only itself" instead of the regression; the two were worth the same to the printed precision. Only 3 seeds.
3. Part of the gain may come from my program, not from the decision. On ordinary curves the rule stays shared, like fixed, and still is 0.6 better. My program differs: wires in use at other positions are extra candidates (a few more than 128), 10% of the examples are unused until 70%, and separation starts at 70% instead of 75%. I ran no fixed or released arm in my own program on seed 65, so I can't separate these effects.
4. On scrambled curves the decision finds the right side but gains nothing over released.
5. In very short runs (300 steps, 512 gates) the rule wrongly stayed shared on scrambled curves. It needs a trained circuit before the evidence is clear.
6. One source of data (MNIST-1D), one size, one schedule (rising sharpness; I did not use your constant-sharpness finding, the final run had already started).
7. The final test was stopped by the 2-hour limit for background commands after 28 of 45 runs and continued with the same list, log and unchanged files. No run failed. I did not look at results in between.

TUNING, data seed 7 only, percent wrong (seeds 1, 2 where two values). About 9 settings of the rule were tried, plus the controls.
                                              ordinary     half-mirrored  scrambled
first version (weights keep adapting, old acceptance), seed 1:
  begin .2                                    16.2         24.2           38.4
  begin .6                                    11.9         18.7           40.6
  ridge 1                                     11.4         19.9           not run
one decision, --single acceptance:
  decide at .7, no loyalty                    10.6, 10.2   16.8, 18.2     35.1, 35.2
  the same with loyal .33 = FINAL             8.3, 9.0     (as above)     (as above)      mean about 20.4
  decide at .5                                12.5         20.7           34.4
  ridge 1                                     10.1         19.8           35.1
  regression always                           -            18.0 (seed 2)  38.8, 40.2
controls:
  separate from .7                            15.4, 14.8   18.7, 20.2     33.9, 37.0
  weight .3 on itself from .7                 10.0         16.8           42.9
  always shared                               9.2          28.1           53.0
  always shared, 10% kept out                 8.3          28.2           54.9
"(as above)": not rerun with loyal .33. I inferred they are unchanged, because equal weights were worth at most 17% of the best way there. One further variant never switched its weights on because of a bug; it is the last control row.

WHAT I LEARNED
- Weights that keep adapting after separation drift towards "only myself", because positions that have diverged can no longer use each other's evidence. That hurt ordinary curves. Deciding once, while there is still one circuit, avoids it.
- The held-out worth of equal weights separates ordinary curves (33-58% here, 41-53% in tuning) from the other two kinds (at most 7% here, 17% in tuning).
- Taking the best way without loyalty costs about 2 points on ordinary curves: held-out worth favours splitting slightly too early.

RUN TIME, mean seconds per run, 4 processes at once with one thread each: rule 559-612, fixed 1154-1392, learned 1175-1333, released 966-1135, separate 503-509. Gate-steps are equal; the time differences come from the programs.

CHECKS: "weigh_evidence.py check" passes (gains against direct evaluation, equal weights keep one circuit, step-by-step signals equal a separate evaluation, the regression finds hidden weights).

A TRAP IN MY EARLIER FILE: merge_sharing.py (Task A) has buffers in sweep_layer sized for one thread, np.zeros((1, ...)). With more than one numba thread this can corrupt memory. The same mistake crashed an early version of this file 3 of 3 times with 4 threads. Results are not affected, since batches/run.py uses one thread. Size them with get_num_threads() before using the file otherwise. weigh_evidence.py is fixed (3 of 3 passes with 4 threads).

FILES: only one new file, experiments/weigh_evidence.py, 17155 bytes, sha256 09c022192a11de4c4b61644fc114b32b2665e61b9f8c5278c69c1d8c4cfc177a. discover_sharing.py is unchanged from 7457bf9. Nothing was committed, pushed or posted.

Commands of the final test: python weigh_evidence.py learn --data 65 [--half-mirrored | --shuffled] --seeds N, with all other settings at their defaults; references as in your message with --single --data 65.
