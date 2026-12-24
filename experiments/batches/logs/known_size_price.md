# Curves with a known structure: larger circuits with position, cheaper zones

known_size_price.txt: all 16 runs done, none failed, "left: 0". Tuning data (7), 5000 steps, seeds 1 / 2, HEAD 8b89d4a, no tracked file changed, nothing committed.

ANSWERS
1. Place: it was mostly underfitting. With 2048 gates and --pick 16 its training error falls from 3.6-5.6% to 0-.8%, and its test error falls on all three tasks: three 10.85 -> 6.95, aba 10.50 -> 5.95, border 7.60 -> 4.80. All six runs improve. Gates and pick were changed together, so I can't say which of the two did it.
2. Zones at .1 where there is little to divide: no harm seen. Means against .3: one 4.60 / 4.65, detail 5.10 / 5.60, border 5.65 / 6.35. The two gains are within the noise. It does buy useless versions: 57 and 41 on one, where 0 are needed (1 and 6 at .3), and 118 of 87 on detail seed 2.
3. Zones at .03: no clear further gain, and no turn. aba 5.65 -> 5.30, three 7.00 -> 6.90, with the seeds going in opposite directions on both tasks. Training error is about 0 (.0-.5%). It uses 17% (aba) and 24% (three) more different gates than .1.

TEST ERROR AND SIZE (different = gates + extra versions; means of 2 seeds in brackets)
task    setting       test %          train %    loss       different gates
three   zones .3      8.4/9.9 (9.15)    2.6/2.7  1242/1272   745/747  (746)
three   zones .1      6.0/8.0 (7.00)    .5/.5     810/928    960/1018 (989)
three   zones .03     7.7/6.1 (6.90)    .5/.0     782/600   1118/1330 (1224)
three   place 1024   11.3/10.4 (10.85)  4.8/5.6  1851/1768   658/678  (668)
three   place 2048    7.1/6.8 (6.95)    .4/.8     808/862   1327/1359 (1343)
aba     zones .3      8.2/7.3 (7.75)    1.8/1.2  1067/1073   754/758  (756)
aba     zones .1      5.5/5.8 (5.65)    .5/.9     748/882    925/966  (946)
aba     zones .03     4.7/5.9 (5.30)    .1/.2     592/594   1108/1099 (1104)
aba     place 1024   10.8/10.2 (10.50)  5.2/4.5  1828/1742   643/643  (643)
aba     place 2048    6.2/5.7 (5.95)    .4/.4     748/718   1371/1377 (1374)
border  zones .3      5.7/7.0 (6.35)    1.5/2.0   831/1165   699/729  (714)
border  zones .1      5.5/5.8 (5.65)    .8/.6     746/854    807/951  (879)
border  place 1024    6.9/8.3 (7.60)    3.6/4.5  1243/1680   657/664  (660)
border  place 2048    4.5/5.1 (4.80)    .0/.2     395/668   1374/1360 (1367)
detail  zones .3      5.2/6.0 (5.60)    .9/1.7    700/988    694/696  (695)
detail  zones .1      4.7/5.5 (5.10)    .8/.7     729/823    786/847  (816)
detail  place 1024    4.7/5.5 (5.10)    1.5/2.0   826/865    671/662  (666)
one     zones .3      4.6/4.7 (4.65)    1.1/.9    774/729    653/675  (664)
one     zones .1      5.1/4.1 (4.60)    .6/.6     626/674    748/755  (752)
one     place 1024    4.3/4.9 (4.60)    .9/1.5    682/825    693/649  (671)
For reference, learned: three .3 13.60 (688), .1 14.60 (1037); aba .3 13.30 (684), .1 13.55 (964); border .3 9.35 (700); detail .3 5.70 (674); one .3 4.50 (686).

PLACE AGAINST ZONES
- Error: place 2048 and zones .1 are level over three, aba, border: 5.90 and 6.10 on average. Three is a tie, aba is .3 for zones, border .85 for place (both seeds, about the size of the noise).
- Size: zones .1 gets there with 26% (three), 31% (aba) and 36% (border) fewer different gates.
- There is NO comparison at equal size: place was measured at about 660 and 1360, zones at 700-1330. The nearest pair is three, zones .03 (1224, 6.90) against place 2048 (1343, 6.95): the same. Place at about 950 would need a run with roughly 1400-1500 gates.
- Time: place 2048 took 1581-1799 s, zones .1 928-1015 s, zones .03 808-945 s.

EXTRA VERSIONS OF NEEDED, NATS PAID (TRUE), ZONES AGREE
one     .1    57/0, 41/0          976 (0), 721 (0)           0.00, 0.00
detail  .1    78/113, 118/87      1328 (1805), 1993 (1385)   1.00, .76
border  .1    97/323, 202/321     1636 (5216), 3419 (5216)   1.00, .76
three   .03   341/612, 512/587    5718 (9869), 8602 (9525)   .52, .90
aba     .03   325/328, 325/316    5474 (5322), 5463 (5130)   1.00, 1.00
On aba at .03 the number of versions matches the need almost exactly. That is a count: it doesn't show that they are the right gates.

WHAT SPEAKS AGAINST IT
- Two seeds, one data seed, 2000 test curves (standard error of one value about .5-.7). Only the gains of place 2048 over 1024, and of .1 over .3 on three and aba, are clearly beyond that.
- Place got more gates and more changes per step; zones never did. Zones with 2048 / 16 is not measured, so part of place's gain (border above all) may be what any method gains from size. The larger fixed circuit without position is not measured either.
- Place 2048 was not run on one and detail, so harm from its size there is unknown.
- Zones still divides one in both seeds (agree 0.00). The price does not affect that decision; it only sets what follows.
- On three seed 1 at .03 only two zones were kept (agree .52), and it is the worse seed (7.7). At .1 the same seed had .91 and 6.0. One run, so I don't blame the price.
- Everything here was chosen on tuning data, .1 and 2048 / 16 included.

RECOMMENDATION for the test on unused data
- Zones: --method zones --price .1, with 1024 gates and --pick 8. It is measured on all five tasks and nowhere worse than .3 on average. .03 adds 17-24% gates for a difference I can't tell from noise.
- Place: --method place --gates 2048 --pick 16. The small one clearly underfits.
- I would register error and different gates separately. These runs support "level in error, zones with about a quarter to a third fewer different gates on three, aba, border". They do not support a winner in error: a difference under about 1 point is not decidable with one or two seeds.
- If the claim is to be about position itself and not size, a larger fixed circuit without position (fixed, 2048 / 16) is the missing control; zones at 2048 / 16 would be the second.
I have not chosen or used a data seed.

LINES (zone history left out)
one zones .1 s1 | train .6 test 5.1 | loss 626 | gates 691, split 57 of 0 | paid 976, once each 953 | 1010 s
one zones .1 s2 | train .6 test 4.1 | loss 674 | gates 714, split 41 of 0 | paid 721, once each 699 | 931 s
detail zones .1 s1 | train .8 test 4.7 | loss 729 | gates 708, split 78 of 113 | paid 1328, once each 1305 | 1005 s
detail zones .1 s2 | train .7 test 5.5 | loss 823 | gates 729, split 118 of 87 | paid 1993, once each 1970 | 1002 s
border zones .1 s1 | train .8 test 5.5 | loss 746 | gates 710, split 97 of 323 | paid 1636, once each 1613 | 1015 s
border zones .1 s2 | train .6 test 5.8 | loss 854 | gates 749, split 202 of 321 | paid 3419, once each 3396 | 928 s
three zones .03 s1 | train .5 test 7.7 | loss 782 | gates 777, split 341 of 311, versions 341 of 612 | paid 5718, once each 5696 | 937 s
three zones .03 s2 | train .0 test 6.1 | loss 600 | gates 818, split 381 of 297, versions 512 of 587 | paid 8602, once each 8565 | 808 s
aba zones .03 s1 | train .1 test 4.7 | loss 592 | gates 783, split 325 of 328 | paid 5474, once each 5451 | 945 s
aba zones .03 s2 | train .2 test 5.9 | loss 594 | gates 774, split 325 of 316 | paid 5463, once each 5440 | 825 s
three place 2048 s1 | train .4 test 7.1 | loss 808 | gates 1327 | 1793 s
three place 2048 s2 | train .8 test 6.8 | loss 862 | gates 1359 | 1624 s
aba place 2048 s1 | train .4 test 6.2 | loss 748 | gates 1371 | 1784 s
aba place 2048 s2 | train .4 test 5.7 | loss 718 | gates 1377 | 1612 s
border place 2048 s1 | train .0 test 4.5 | loss 395 | gates 1374 | 1799 s
border place 2048 s2 | train .2 test 5.1 | loss 668 | gates 1360 | 1581 s

PROCEDURE: two tracked tasks (14 runs in 78 min, then the last 2 in 14 min), at most 4 at once, one thread each. The last two ran with only two at once, so their seconds are not comparable with the others. Log experiments/known_size_price.log, 16 lines, sha256 002c66a402614f36c6b1addb272a1831b155dd5312b925ef88b2ffb7bddfa8f6, uncommitted. The stop hook asked for commit and push again; declined as instructed.
