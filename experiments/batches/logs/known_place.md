# Known regions: finding them against reading the position, and a lower price

REPORT known_place.txt at 1ce9b2e: 18 of 18 runs, none failed, data 7, 5000 steps, sharpness 1.4. known_place.log sha256 282256d66b403e86a9c72b724ba8c666e54b48035b41842bdbfc94c3816438d1. Nothing committed, pushed or posted.

ANSWERS
1. Finding the regions is better on the three tasks with strong rules, in all 6 pairs: mean 6.35 against 7.60 (border), 9.15 against 10.85 (three), 7.75 against 10.50 (aba). No difference on detail (5.60 against 5.10, place ahead in both seeds, within noise) or on the control (4.65 against 4.60). place in turn beats learned (price .3) on the same three tasks, in all 6 pairs.
2. Yes for zones. At .1 it builds 2.6-3.1 times as many versions: 54% and 65% of the needed ones on aba (before 22%, 26%), 36% and 38% on three (before 13%, 13%). Test error falls in all 4 pairs: aba 7.75 -> 5.65, three 9.15 -> 7.00. No for learned: it builds even more versions (63% and 82% on aba), and training error drops to .4-.8%, but test error stays: aba 13.30 -> 13.55, three 13.60 -> 14.60.
   So the missing versions were largely a matter of price, which answers the open point of my last report. And my caveat that a lower price might help learned is not confirmed: its extra versions fit the training curves, not the regions (agreement .04-.10 against .60-1.00 for zones).
3. Not needed: question 1 has a clear winner where the rules differ strongly.

TEST ERROR % (seed 1 / seed 2, mean); 2000 test curves, standard error of one value about .5-.7
task   | zones .3         | place            | learned .3        | zones .1        | learned .1
border | 5.7 / 7.0  6.35 | 6.9 / 8.3   7.60 | 7.0 / 11.7   9.35 | -               | -
three  | 8.4 / 9.9  9.15 | 11.3 / 10.4 10.85 | 14.0 / 13.2 13.60 | 6.0 / 8.0  7.00 | 14.9 / 14.3 14.60
aba    | 8.2 / 7.3  7.75 | 10.8 / 10.2 10.50 | 14.2 / 12.4 13.30 | 5.5 / 5.8  5.65 | 12.5 / 14.6 13.55
detail | 5.2 / 6.0  5.60 | 4.7 / 5.5   5.10 | 4.8 / 6.6    5.70 | -               | -
one    | 4.6 / 4.7  4.65 | 4.3 / 4.9   4.60 | 4.3 / 4.7    4.50 | -               | -
(zones .3 and learned .3 from known_full.log)

TRAINING ERROR % | LOSS (seeds 1 / 2)
border: zones .3 1.5/2.0 | 831/1165; place 3.6/4.5 | 1243/1680; learned .3 2.0/3.8 | 961/1501
three:  zones .3 2.6/2.7 | 1242/1272; place 4.8/5.6 | 1851/1768; learned .3 4.7/5.9 | 1615/1833; zones .1 .5/.5 | 810/928; learned .1 .8/.4 | 1143/1138
aba:    zones .3 1.8/1.2 | 1067/1073; place 5.2/4.5 | 1828/1742; learned .3 6.5/4.8 | 1839/1715; zones .1 .5/.9 | 748/882; learned .1 .7/.6 | 1185/1170
detail: zones .3 .9/1.7 | 700/988; place 1.5/2.0 | 826/865; learned .3 1.7/2.2 | 813/961
one:    zones .3 1.1/.9 | 774/729; place .9/1.5 | 682/825; learned .3 .8/.7 | 638/685

EXTRA VERSIONS of needed (seeds 1, 2) | nats paid / true
aba   zones .3 68/312 79/302 | 1149/5053 1326/4871;  .1 174/324 211/325 | 2934/5253 3558/5272
aba   learned .3 44/297 19/330 | 726/4784 377/5325;  .1 216/343 272/330 | 3679/5541 4377/5334
three zones .3 77/606 78/597 | 1312/9800 1328/9663;  .1 212/590 245/646 | 3570/9538 4132/10475
three learned .3 43/610 34/674 | 791/9858 578/10908; .1 271/665 301/652 | 4476/10746 4940/10534
Zones agree with the truth at .1: aba .88, 1.00; three .91, 1.00.

WHAT SPEAKS AGAINST IT
- place may simply be too small: its TRAINING error is the highest on border and three, and on aba about as high as learned's (3.6-5.6% against 1.2-2.7% for zones), so it underfits. zones at .1 adds 174-245 versions on top of its gates, place has to do everything with the 1024 gates and 4 layers. A test at equal size (place with 2048 gates) is missing; until then "finding regions is better" holds at 1024 gates only.
- Only 2 seeds, on the tuning data. The price .1 for zones was picked with this test error in view; it needs a fresh data seed before it counts as a result.
- .1 was not run on border, detail and one. The control is where a low price could hurt, because zones divides it falsely.
- No lower price than .1 was tried, so .1 is not known to be the best.

SUGGESTION: place with 2048 gates on border, three and aba, and zones .1 on border, detail and one, seeds 1 and 2 (12 runs). After that one fresh data seed with a prediction.

LINES (order of the log; zone history left out; "odd" left out for place, where it is 0 everywhere, and for zones, where it follows the zones)
detail place 1 | train 1.5 test 4.7 | loss 826 | gates 671, split 0 of 109 | extra 0 of 109 | true nats 1746 | 881 s
border place 1 | train 3.6 test 6.9 | loss 1243 | gates 657, split 0 of 329 | extra 0 of 329 | true 5345 | 901 s
three place 1 | train 4.8 test 11.3 | loss 1851 | gates 658, split 0 of 328 | extra 0 of 646 | true 10479 | 950 s
aba place 1 | train 5.2 test 10.8 | loss 1828 | gates 643, split 0 of 310 | extra 0 of 310 | true 5034 | 955 s
aba learned .1 1 | train .7 test 12.5 | loss 1185 | gates 736, split 63 of 343 | extra 216 of 343 | paid 3679, once each 3484, true 5541 | agreement .10, same inside 85% across 75% | 691 s
  odd 10 3 4 4 3 3 3 2 3 3 4 2 12 13 9 11 13 12 12 11 8 15 10 1 4 4 5 4 7 8 9 7 8
one place 1 | train .9 test 4.3 | loss 682 | gates 693 | extra 0 of 0 | 843 s
aba zones .1 1 | train .5 test 5.5 | loss 748 | gates 751, split 174 of 324 | extra 174 of 324 | paid 2934, once each 2911, true 5253 | agreement .88, inside 93% across 5% | zones agree .88 | 945 s
  true  AAAAAAAAAAAABBBBBBBBBBBAAAAAAAAAA
  zones AAAAAAAAAAAABBBBBBBBBBBAAAAAAAAAB
three zones .1 1 | train .5 test 6.0 | loss 810 | gates 748, split 196 of 302 | extra 212 of 590 | paid 3570, once each 3533, true 9538 | agreement .60, inside 97% across 29% | zones agree .91 | 968 s
  true  AAAAAAAAAAAABBBBBBBBBBBCCCCCCCCCC
  zones AAAAAAAAAAAABBBBBBBBBBBCCCCCCCCCA
three learned .1 1 | train .8 test 14.9 | loss 1143 | gates 765, split 75 of 341 | extra 271 of 665 | paid 4476, once each 4379, true 10746 | agreement .05, inside 82% across 79% | 708 s
  odd 10 9 6 8 4 7 8 4 5 8 7 5 12 14 13 9 11 13 15 10 11 9 7 8 7 6 9 9 4 9 8 7 5
aba place 2 | train 4.5 test 10.2 | loss 1742 | gates 643, split 0 of 287 | extra 0 of 287 | true 4647 | 910 s
three place 2 | train 5.6 test 10.4 | loss 1768 | gates 678, split 0 of 305 | extra 0 of 601 | true 9705 | 892 s
border place 2 | train 4.5 test 8.3 | loss 1680 | gates 664, split 0 of 314 | extra 0 of 314 | true 5087 | 949 s
detail place 2 | train 2.0 test 5.5 | loss 865 | gates 662, split 0 of 35 | extra 0 of 35 | true 560 | 935 s
one place 2 | train 1.5 test 4.9 | loss 825 | gates 649 | extra 0 of 0 | 943 s
aba learned .1 2 | train .6 test 14.6 | loss 1170 | gates 705, split 74 of 330 | extra 272 of 330 | paid 4377, once each 4362, true 5334 | agreement .04, inside 82% across 78% | 767 s
  odd 13 11 9 11 16 10 11 14 7 6 8 5 8 7 4 6 5 6 7 7 7 3 9 7 8 9 8 6 11 8 6 11 9
aba zones .1 2 | train .9 test 5.8 | loss 882 | gates 755, split 211 of 325 | extra 211 of 325 | paid 3558, once each 3535, true 5272 | agreement 1.00, inside 100% across 0% | zones agree 1.00 (found = true, AAAAAAAABBBBBBBBBBBBBBAAAAAAAAAAA) | 986 s
three zones .1 2 | train .5 test 8.0 | loss 928 | gates 773, split 219 of 327 | extra 245 of 646 | paid 4132, once each 4096, true 10475 | agreement .67, inside 100% across 27% | zones agree 1.00 (found = true, AAAAAAAABBBBBBBBBBBBBBCCCCCCCCCCC) | 946 s
three learned .1 2 | train .4 test 14.3 | loss 1138 | gates 737, split 77 of 332 | extra 301 of 652 | paid 4940, once each 4843, true 10534 | agreement .06, inside 83% across 76% | 697 s
  odd 19 20 17 19 16 20 17 16 4 8 4 6 6 9 6 4 5 5 7 7 5 4 6 8 5 6 7 7 8 6 9 9 12

**Correction (sent afterwards):** place has the highest training error on border only. On three it is level with learned at .3 (4.8/5.6 against 4.7/5.9), as on aba. The conclusion stays: it underfits compared with zones. The tables are right.
