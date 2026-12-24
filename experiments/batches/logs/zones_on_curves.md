# One division of the positions for all gates, on the real curves

ZONES ON THE REAL CURVES: report (part 1 of 2; part 2 is the file)
20 of 20 runs, none failed, 85 min at 4 at a time (17:00 to 18:22 UTC). Repository at 547ac38, untouched, nothing committed or pushed. Data 7 only, seeds 1 and 2, 2048 gates, 5000 steps, your recipe.

SHORT ANSWERS
1. Border at 20: yes, found by evidence alone. The first division, at step 30, falls between windows 16 and 17 in all 4 mirrored runs (window 16 has 4 places on each side of the border). Without the crossing windows it agrees fully with the truth. The price plays no part before the first division, so these are 2 independent findings, not 4. Test error 8.1 (price .3) and 7.95 (price .1), against 9.35 for place and 11.85 for gates that split. Every zones run is below every place run, but the gap to place is only 1.3 points on two seeds.
2. Ordinary curves: seed 1 stays undivided, seed 2 is divided falsely at step 50. No cost is visible: 3.7 and 3.5 in the divided runs, 3.5 in the undivided ones, 3.7 for the same code never divided.
3. Scrambled curves: it makes one division at step 50 or 70 and then stops at 2 zones. Test 52.25 / 51.9, so practically one shared circuit (53.2). It does not get towards one circuit per position (39.0).

TABLE (test error %, seed 1 / seed 2, mean; "different gates" = distinct versions summed over gates)
curves     method        test          mean    train       gates that split  different gates  zones  agreement*
mirrored   zones .3      8.4 / 7.8     8.10    1.5 / 1.5   54 / 61           1372 / 1361      3 / 4  .93 / .86
mirrored   zones .1      7.2 / 8.7     7.95    0.3 / 0.3   202 / 224         1596 / 1601      3 / 3  .85 / .93
mirrored   place 1000    9.7 / 9.0     9.35    earlier log
mirrored   gates split                 11.85   your figure
ordinary   zones .3      3.5 / 3.7     3.60    0.0 / 0.1   0 / 1             1384 / 1325      1 / 2  -
ordinary   zones .1      3.5 / 3.5     3.50    0.0 / 0.1   0 / 18            1384 / 1368      1 / 2  -
ordinary   whole .3      3.5 / 3.9     3.70    0.0 / 0.2   0 / 0             1347 / 1363      -      -
ordinary   place 1000    3.5 / 3.5     3.50    earlier log
scrambled  zones .3      52.7 / 51.8   52.25   22.6 / 23.5 28 / 25           1429 / 1420      2 / 2  -
scrambled  zones .1      51.4 / 52.4   51.90   16.1 / 16.1 236 / 271         1699 / 1738      2 / 2  -
scrambled  place 1000    52.8 / 53.6   53.20   earlier log
scrambled  learned .3    49.4 / 52.1   50.75   earlier log
scrambled  price 0       39.9 / 38.1   39.00   earlier log
aba        zones .1      11.1 / 10.4   10.75   1.0 / 1.1   224 / 230         1606 / 1630      2 / 2  1.00 / .79
aba        place 1000    14.2 / 12.9   13.55   5.1 / 4.3   0 / 0             1273 / 1282      -      -
aba        learned .3    14.6 / 15.7   15.15   4.5 / 4.3   3 / 10            1338 / 1356      -      -
* ADJUSTED Rand index of the final zones over the windows that do not cross a border. The label in the log lines only says "agree". Unrounded: mirrored .3 .926, .857; .1 .846, .926; aba 1.000, .790.

ZONES AGAINST THE TRUE BORDER
truth (mirrored)   AAAAAAAAAAAAA.......BBBBBBBBBBBBB
zones .3 seed 1    AAAAAAAAAAAAAAAABBBBCCCCCCCCCCCBC
zones .3 seed 2    AAAAAAAAAAAAAABBBCCCDDDDDDDDDDDBC
zones .1 seed 1    AAAAAAAAAAAAAAAAABBBCCCCCCCCCCCCA
zones .1 seed 2    AAAAAAAAAAAAAABBBCCCCCCCCCCCCCBCC
The extra zones sit on the crossing windows. The errors in the pure part are windows 30 to 32, 1 or 2 per run.
truth (aba)        AAAAAA.......BBBBBBB.......AAAAAA
zones .1 seed 1    AAAAAAAAAAABBBBBBBBBBBBBAAAAAAAAA
zones .1 seed 2    AAAAAAAAABBBBBBBBBBBBBBAAAAAAABAA
The two outer regions were put in one zone at the first division (step 30) in both seeds.

PREDICTIONS (file written 16:56:43 UTC, before the full runs; sha256 8303c960c77ade13fc68229cb2531c58c4c42a6de2f089e0a0ac7be75b5381a8; I had seen 100-step trials with seed 9 and the earlier reports)
1 mirrored, border: HELD. First division 1.00 in every run by step 50; final >= .85 in 3 of 4 (the fourth is .846); 3 or more zones in all.
2 mirrored, error: HELD in range. Predicted .3 7.5 (6.3 to 8.7), .1 6.8 (5.6 to 8.0); got 8.10 and 7.95, both worse than my central values. The advantage I expected of .1 over .3 did not show.
3 ordinary: PART FAILED. I predicted a false division in all 4 runs; it was 2 of 4 (seed 2 only). No significant cost: held.
4 whole within .5 of 3.65: HELD (3.70).
5 scrambled: FAILED. I predicted 5 zones and 48 / 45; got 2 zones and 52.25 / 51.9. Not level with learned .3 either, 1.5 worse. Only "below 53.2" and "far above 39.0" held.
6 aba: order HELD (10.75 < 13.55 < 15.15; I predicted 8.5, 12, 16). Agreement >= .8 in both seeds FAILED narrowly (1.00 and .79: one pure window, 30, is misplaced).
7 mirrored .1 has at least twice the extra versions of .3: HELD (212 / 239 against 58 / 65).

WHAT SPEAKS AGAINST IT
- Two seeds and one data set. One run near 8% on 2000 test examples has a sampling error of about .6 points; the runs share the test examples, so differences are less noisy than that, but I made no paired test. The zones .1 seeds differ by 1.5 points, more than the 1.3 between the means of zones and place.
- Fewer independent runs than it looks: with the same seed, .3 and .1 are the same run until the first division. The two undivided ordinary runs are one run. So "leaves ordinary curves undivided" is 1 of 2, and the evidence rule (3 standard errors) gave a false alarm in 1 of 2.
- The harmlessness of a false division is shown for one seed and one false division only.
- Mirrored curves at 8% remain far from ordinary curves at 3.5%. Finding the border does not remove most of that gap. Train error at .1 is 0.3% with no better test error than at .3 (1.5%), so the extra versions mostly fit the training examples.
- Same on scrambled curves: .1 lowers train error from 23 to 16 and leaves test error where it was.
- On scrambled curves the rule never passes again: the last evidence is a gain of -.32 to .43 nats per gate where 1 is asked. That is an average over all steps since the division, so it also reacts slowly late in a run. I did not test whether a lower --worth or --sure, or more than 5 zones, would help. The settings are the defaults: 5 zones at most, sure 3, worth 1, tries 2.
- The aba comparison uses different prices (.1, 1000, .3), as asked, so method and price are not separated there. Price .1 was chosen earlier with test errors in view.
- learn_zones and learn are not the same procedure. Left different: learn takes wires to keep from the common version only, learn_zones offers those of all zones (same with one zone); learn charges per deviating position, learn_zones once per version plus P ln(zones); learn_zones moves positions, 2 tries per step; random numbers are drawn in another order, so equal seeds are not equal runs. `whole` shows the two agree when nothing is divided (3.70 against 3.65), only on ordinary curves.

ADDED BY ME: `whole` on ordinary curves, 2 runs, the same code with at most one zone. It is the direct control for the cost of a false division. Nothing else was added.

CHECKS (repeated on the final file after the runs): zones_on_curves.py check, known_structure.py check and discover_sharing.py check all exit 0. The own check compares loss and nats with a direct evaluation after every evaluation: division 3, no change 102, one gate 139, one gate with zones differing 505, position 310, several gates 395; largest difference 6e-10 of the loss and 2e-13 nats. Bits equal the main learner's. Two errors planted on purpose (a position not updated with its zone; nats off by 0.1%) were both caught.

ALL LOG LINES (without the leading "zones_on_curves.py learn --curves .. --method .. --price .. --seed .. ||", which repeats the same settings)
ordinary, zones, price 0.3 | seed 1 | wrong: train 0.0% test 3.5% | loss 391 | description 0 nats | gates 1384, split 0, different gates 1384, at work per position 1384 | zones 1 AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA | last evidence: zone 0: gain 0.04 on 1.39, pays 2%, 39440 | 1023 s
scrambled, zones, price 0.3 | seed 1 | wrong: train 22.6% test 52.7% | loss 3654 | description 485 nats | gates 1401, split 28, different gates 1429, at work per position 1393 | zones 2 ABABABBBBBAAABABABBBBAABBBAAABBBA | step 70 divided ABABABBBBBAAABABABBBBBABABBBABBBB | last evidence: zone 0: gain 0.43 on -2.88, pays 5%, 38964; zone 1: gain 0.26 on -3.82, pays 8%, 38751 | 1068 s
mirrored, zones, price 0.3 | seed 1 | wrong: train 1.5% test 8.4% | loss 1121 | description 988 nats | gates 1314, split 54, different gates 1372, at work per position 1286 | zones 3 AAAAAAAAAAAAAAAABBBBCCCCCCCCCCCBC, true AAAAAAAAAAAAA.......BBBBBBBBBBBBB, agree 0.93 without the windows that cross | step 30 divided AAAAAAAAAAAAAAAAABBBBBBBBBBBBBBBB (zone 0: gain 12.92 on 114.10, pays 64%, 80) | step 60 divided AAAAAAAAAAAAAAAAABBBCCCCCCCCCCCCA (zone 0: gain 2.25 on 30.95, pays 24%, 79; zone 1: gain 3.53 on 22.39, pays 30%, 80) | last evidence: zone 0: gain -0.14 on 0.28, pays 1%, 37919; zone 2: gain -0.07 on 0.17, pays 1%, 38016 | 1090 s
mirrored, zones, price 0.1 | seed 1 | wrong: train 0.3% test 7.2% | loss 855 | description 3597 nats | gates 1384, split 202, different gates 1596, at work per position 1284 | zones 3 AAAAAAAAAAAAAAAAABBBCCCCCCCCCCCCA, true AAAAAAAAAAAAA.......BBBBBBBBBBBBB, agree 0.85 without the windows that cross | step 30 divided AAAAAAAAAAAAAAAAABBBBBBBBBBBBBBBB (zone 0: gain 12.92 on 114.10, pays 76%, 80) | step 60 divided AAAAAAAAAAAAAAAAABBBCCCCCCCCCCCCC (zone 0: gain 2.40 on 27.30, pays 46%, 80; zone 1: gain 3.38 on 25.01, pays 54%, 79) | last evidence: zone 0: gain -0.23 on -0.14, pays 7%, 36293; zone 2: gain -0.07 on -0.25, pays 5%, 35446 | 1100 s
ordinary, whole, price 0.3 | seed 1 | wrong: train 0.0% test 3.5% | loss 389 | description 0 nats | gates 1347, split 0, different gates 1347, at work per position 1347 | 704 s
ordinary, zones, price 0.1 | seed 1 | wrong: train 0.0% test 3.5% | loss 391 | description 0 nats | gates 1384, split 0, different gates 1384, at work per position 1384 | zones 1 AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA | last evidence: zone 0: gain 0.04 on 1.39, pays 10%, 39440 | 910 s
scrambled, zones, price 0.1 | seed 1 | wrong: train 16.1% test 51.4% | loss 3244 | description 4027 nats | gates 1463, split 236, different gates 1699, at work per position 1346 | zones 2 ABABABBBBBAAABABABBBBBABBBBBABBBB | step 70 divided ABABABBBBBAAABABABBBBBABABBBABBBB | last evidence: zone 0: gain -0.16 on -2.38, pays 17%, 36482; zone 1: gain -0.22 on -4.05, pays 23%, 36632 | 962 s
aba, zones, price 0.1 | seed 1 | wrong: train 1.0% test 11.1% | loss 1104 | description 3817 nats | gates 1382, split 224, different gates 1606, at work per position 1243 | zones 2 AAAAAAAAAAABBBBBBBBBBBBBAAAAAAAAA, true AAAAAA.......BBBBBBB.......AAAAAA, agree 1.00 without the windows that cross | step 30 divided AAAAAAAAAAABBBBBBBBBBBBBAAAAAAAAA (zone 0: gain 18.05 on 75.77, pays 81%, 80) | last evidence: zone 0: gain -0.15 on -0.30, pays 13%, 35523; zone 1: gain -0.17 on -0.27, pays 6%, 36104 | 990 s
aba, place, price 1000 | seed 1 | wrong: train 5.1% test 14.2% | loss 1851 | description 0 nats | gates 1273, split 0, different gates 1273, at work per position 1273 | 916 s
aba, learned, price 0.3 | seed 1 | wrong: train 4.5% test 14.6% | loss 1682 | description 608 nats | gates 1300, split 3, different gates 1338, at work per position 1300 | 932 s
mirrored, zones, price 0.3 | seed 2 | wrong: train 1.5% test 7.8% | loss 1080 | description 1100 nats | gates 1296, split 61, different gates 1361, at work per position 1269 | zones 4 AAAAAAAAAAAAAABBBCCCDDDDDDDDDDDBC, true AAAAAAAAAAAAA.......BBBBBBBBBBBBB, agree 0.86 without the windows that cross | step 30 divided AAAAAAAAAAAAAAAAABBBBBBBBBBBBBBBB (zone 0: gain 15.79 on 89.50, pays 68%, 80) | step 70 divided AAAAAAAAAAAAAAAAABBBCCCCCCCCCCCAC | step 110 divided AAAAAAAAAAAAAABBBCCCDDDDDDDDDDDAC | last evidence: zone 0: gain -0.23 on 0.11, pays 1%, 37598; zone 2: gain -0.09 on 0.03, pays 0%, 37591 | 1003 s
ordinary, zones, price 0.3 | seed 2 | wrong: train 0.1% test 3.7% | loss 367 | description 41 nats | gates 1324, split 1, different gates 1325, at work per position 1324 | zones 2 AAAAAAAAABABBAABAAAAABABBBBBBBBBB | step 50 divided AAAAAAAAAAAAAAAAAAAAAAAABBBBBBBBB (zone 0: gain 2.11 on 78.68, pays 20%, 240) | last evidence: zone 0: gain -0.15 on 0.37, pays 0%, 38467; zone 1: gain -0.06 on -0.31, pays 0%, 37096 | 992 s
scrambled, zones, price 0.3 | seed 2 | wrong: train 23.5% test 51.8% | loss 3691 | description 430 nats | gates 1395, split 25, different gates 1420, at work per position 1392 | zones 2 AABABABBABAAAABABABBBBBABBBAAABBB | step 50 divided AAABABABAAAAAAABABABBAABABAAABAAA (zone 0: gain 2.66 on 59.26, pays 23%, 240) | last evidence: zone 0: gain 0.23 on -3.43, pays 5%, 38916; zone 1: gain 0.19 on -2.91, pays 4%, 38928 | 956 s
mirrored, zones, price 0.1 | seed 2 | wrong: train 0.3% test 8.7% | loss 866 | description 4057 nats | gates 1362, split 224, different gates 1601, at work per position 1237 | zones 3 AAAAAAAAAAAAAABBBCCCCCCCCCCCCCBCC, true AAAAAAAAAAAAA.......BBBBBBBBBBBBB, agree 0.93 without the windows that cross | step 30 divided AAAAAAAAAAAAAAAAABBBBBBBBBBBBBBBB (zone 0: gain 15.79 on 89.50, pays 81%, 80) | step 60 divided AAAAAAAAAAAAAABBBCCCCCCCCCCCCCBCC (zone 0: gain 3.31 on 27.65, pays 55%, 78; zone 1: gain 2.55 on 24.54, pays 49%, 77) | last evidence: zone 0: gain -0.22 on -0.27, pays 5%, 35601; zone 1: gain -0.12 on -0.33, pays 7%, 35113 | 955 s
ordinary, zones, price 0.1 | seed 2 | wrong: train 0.1% test 3.5% | loss 387 | description 340 nats | gates 1350, split 18, different gates 1368, at work per position 1339 | zones 2 AAAAAAAAAAAAAAAAAAAAAAAAAAABBBBBB | step 50 divided AAAAAAAAAAAAAAAAAAAAAAAABBBBBBBBB (zone 0: gain 2.11 on 78.68, pays 41%, 240) | last evidence: zone 0: gain -0.25 on 0.34, pays 3%, 38872; zone 1: gain -0.07 on -0.04, pays 1%, 37855 | 983 s
scrambled, zones, price 0.1 | seed 2 | wrong: train 16.1% test 52.4% | loss 3243 | description 4624 nats | gates 1467, split 271, different gates 1738, at work per position 1344 | zones 2 AAAAABABBAAABAABABABBAABABAAAAAAA | step 50 divided AAABABABAAAAAAABABABBAABABAAABAAA (zone 0: gain 2.66 on 59.26, pays 45%, 240) | last evidence: zone 0: gain -0.10 on -4.02, pays 25%, 36308; zone 1: gain -0.32 on -2.42, pays 12%, 36530 | 957 s
ordinary, whole, price 0.3 | seed 2 | wrong: train 0.2% test 3.9% | loss 417 | description 0 nats | gates 1363, split 0, different gates 1363, at work per position 1363 | 800 s
aba, zones, price 0.1 | seed 2 | wrong: train 1.1% test 10.4% | loss 1074 | description 3916 nats | gates 1400, split 230, different gates 1630, at work per position 1277 | zones 2 AAAAAAAAABBBBBBBBBBBBBBAAAAAAABAA, true AAAAAA.......BBBBBBB.......AAAAAA, agree 0.79 without the windows that cross | step 30 divided AAAAAAAABBBBBBBBBBBBBAAAAAAAAAAAA (zone 0: gain 16.03 on 62.72, pays 81%, 80) | last evidence: zone 0: gain -0.24 on -0.27, pays 7%, 35907; zone 1: gain -0.15 on -0.42, pays 12%, 36382 | 1075 s
aba, place, price 1000 | seed 2 | wrong: train 4.3% test 12.9% | loss 1743 | description 0 nats | gates 1282, split 0, different gates 1282, at work per position 1282 | 1050 s
aba, learned, price 0.3 | seed 2 | wrong: train 4.3% test 15.7% | loss 1581 | description 879 nats | gates 1311, split 10, different gates 1356, at work per position 1296 | 1038 s
