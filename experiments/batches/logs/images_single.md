# Shared circuits on images with the repaired loop

Report of the study, lines shortened by it.

RESULT, part 1 of 2 (part 2: all 44 lines). The batch is complete (44 of 44, "left: 0", about 80 minutes; commit bc2ee97, no code changed, check passed, tuning images only, no commits or pushes).

IN SHORT: my main finding holds in direction but was too large. With --single, the gain from learned exceptions at regions 1 shrinks from 4.9 to 3.5 points on Fashion and from 3.2 to 1.7 on digits, because the fixed circuit had been held back by idle steps. At regions 2, exceptions still add nothing measurable. Scrambling costs the fixed circuit about 1 point on digits: the same sign in all four pairs of runs, but small.

ERROR ON THE 2000 TUNING IMAGES, % (1024 gates, 10000 training examples, 3000 steps; seeds 1 / 2, then mean; "idle" = share of steps without a change in the last fifth of the run)

| images, regions | version | without --single | idle | with --single | idle | change of mean | training error, without -> with |
|---|---|---|---|---|---|---|---|
| Fashion, 1 | fixed | 20.95 / 21.25 = 21.10 | 79% | 20.95 / 19.30 = 20.13 | 9% | -0.98 | 18.7 -> 15.8 |
| Fashion, 1 | learned | 16.10 / 16.25 = 16.18 | 34% | 16.45 / 16.80 = 16.63 | 0% | +0.45 | 6.6 -> 4.8 |
| Fashion, 2 | fixed | 16.60 / 16.05 = 16.33 | 36% | 16.10 / 16.55 = 16.33 | 0% | 0.00 | 8.4 -> 7.3 |
| Fashion, 2 | learned | 15.65 / 15.75 = 15.70 | 33% | 16.15 / 15.50 = 15.83 | 0% | +0.13 | 7.0 -> 6.2 |
| digits, 1 | fixed | 9.80 / 9.85 = 9.83 | 59% | 8.15 / 7.55 = 7.85 | 0% | -1.98 | 8.2 -> 5.6 |
| digits, 1 | learned | 6.75 / 6.50 = 6.63 | 8% | 6.10 / 6.20 = 6.15 | 0% | -0.48 | 0.5 -> 0.5 |
| digits, 2 | fixed | 3.60 / 3.55 = 3.58 | 15% | 3.35 / 3.30 = 3.33 | 0% | -0.25 | 0.6 -> 0.4 |
| digits, 2 | learned | 3.85 / 4.50 = 4.18 | 17% | 4.15 / 4.15 = 4.15 | 0% | -0.03 | 0.2 -> 0.1 |

The four Fashion regions-2 runs without --single give exactly my earlier numbers (16.60, 16.05, 15.65, 15.75).

DO THE DIFFERENCES CHANGE? Fixed minus learned, points (positive = learned better):

| images, regions | without --single | with --single |
|---|---|---|
| Fashion, 1 | 4.93 | 3.50 |
| digits, 1 | 3.20 | 1.70 |
| Fashion, 2 | 0.63 | 0.50 (seeds -0.05, +1.05) |
| digits, 2 | -0.60 | -0.83 (seeds -0.80, -0.85) |

At regions 1 learned wins in both seeds either way. --single does remove idle steps, but that becomes a lower tuning error only for the fixed circuit at regions 1. Elsewhere it mostly fits the training images better (Fashion learned, regions 1: training error down 1.7, tuning error not better).

Free: this batch has free runs only on scrambled digits, so I cannot give a new fixed or learned against free difference on plain images. Compared with free on scrambled digits:

SCRAMBLED DIGITS (all with --single; "plain" is the --single value from above)

| regions | version | scrambled, seeds = mean | plain | cost of scrambling, seeds = mean |
|---|---|---|---|---|
| 1 | fixed | 8.90 / 8.50 = 8.70 | 7.85 | +0.75 / +0.95 = +0.85 |
| 1 | learned | 6.55 / 6.00 = 6.28 | 6.15 | +0.45 / -0.20 = +0.13 |
| 1 | free | 3.90 / 3.60 = 3.75 | not run | |
| 2 | fixed | 4.90 / 4.55 = 4.73 | 3.33 | +1.55 / +1.25 = +1.40 |
| 2 | learned | 5.00 / 4.75 = 4.88 | 4.15 | +0.85 / +0.60 = +0.73 |
| 2 | free | 3.70 / 3.35 = 3.53 | not run | |

Does it hurt the fixed circuit? Probably a little: 0.85 and 1.40 points, same sign in all four pairs. But both seeds use the same 2000 tuning images and the same single scrambling, so they are not independent evidence, and I called differences below about 1.5 points noise before. It is certainly not a collapse: a shared circuit copes with a lower half whose pixels have all moved. Learned loses less in the means, but two seeds do not show that exceptions repair the damage: at regions 2 learned is still no better than fixed (4.88 against 4.73). Free is best on scrambled digits: 5.0 points ahead of fixed and 2.5 ahead of learned at regions 1, 1.2 and 1.35 at regions 2.

WHICH OF MY CONCLUSIONS STILL HOLD
1. "Splitting off about 5% of the gates gains 3.4 to 4.1 points at regions 1": holds in direction, NOT in size. About 1.5 points of the difference (1.4 Fashion, 1.5 digits) came from the learner's idle steps, not from sharing. Those 3.4 to 4.1 points are official test results of the old learner; please do not quote them as the value of exceptions without saying so. The new sizes, 3.5 and 1.7, are from tuning images. I have no test result with --single and would not subtract one from the other.
2. "About 11 times fewer different gates than free": still about right. Learned at regions 1 has 1150 to 1295 different gates, free 13839 on scrambled digits (11.7 times). But the fixed circuit has only about 780, so learned is not the same size as fixed: 1.5 to 1.65 times as many different gates.
3. "Votes per region are the simpler and stronger fix, and exceptions then add nothing measurable": holds, and is now the best supported one. With --single, fixed goes from 20.13 to 16.33 on Fashion and from 7.85 to 3.33 on digits. Note that regions 2 also uses depth 4 instead of 3 and about 1730 different gates instead of about 780, so this is not the effect of regions alone. Exceptions on top: +0.50 on Fashion with seeds that disagree, and 0.83 WORSE on digits.
4. "Free is best": holds on scrambled digits. For plain images it rests on the earlier runs. On plain digits at regions 2, fixed with --single (3.33) is as low as free has been in any digit run of mine, so I would no longer claim free wins there; a direct free run is missing.
5. "Free learns faster": idle steps slowed fixed and learned in the old runs, so part of that statement was about the learner. This batch has only final values, so I cannot say how much remains.
6. "Exceptions sit in early layers and are spread evenly over positions": holds at regions 1 with --single (layers 25 to 41%, 5 to 15%, 0%; positions 3 to 7%). Scrambling does not concentrate them in the lower half either. At regions 2 there are too few (under 1%) to say much.
7. "The inversion was a weak test": still my view. Scrambling is not a strong one either.

LIMITS: two seeds, one set of tuning images, one scrambling. Depth, sharpness and price were chosen with the old learner; with --single other values may be best, for fixed as well as learned. Fashion regions 1 fixed is the one case still 7 to 11% idle at the end, and its two seeds differ by 1.65, so 3.50 is the least certain number here.

If you want one more batch, the most useful runs would be free on plain digits and plain Fashion with the same settings, and more seeds of fixed and learned at regions 1. I have not started anything.

```
RESULT, part 2 of 2: all 44 lines, sorted, nothing left out, only shortened. Every command begins with "images.py learn --folder ../../images_data --bits 4 --examples 10000 --gates 1024 --pick 8 --images ", every line had "25 positions". split = split off, work = at work per position, diff = different gates, pos = split per position (rows of the image separated by commas), layer = per layer, idle = steps without a change.

fashion --regions 1 --version fixed --depth 3 --seed 1 || tuning 20.95% train 18.89% | split 0.00% | work 757, diff 757 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 9 49 72 78% | 609 s
fashion --regions 1 --version fixed --depth 3 --seed 2 || tuning 21.25% train 18.59% | split 0.00% | work 728, diff 728 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 7 42 73 80% | 596 s
fashion --regions 1 --version fixed --depth 3 --single --seed 1 || tuning 20.95% train 15.57% | split 0.00% | work 792, diff 792 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 0 0 9 7% | 631 s
fashion --regions 1 --version fixed --depth 3 --single --seed 2 || tuning 19.30% train 16.02% | split 0.00% | work 788, diff 788 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 0 0 10 11% | 615 s
fashion --regions 1 --version learned --depth 3 --sharp .4 --price .1 --seed 1 || tuning 16.10% train 6.11% | split 4.53% | work 545, diff 1264 | pos 4 4 5 5 5 , 3 4 5 4 5 , 4 5 4 5 5 , 5 4 5 4 4 , 5 5 5 5 4 | layer 18.5 6.3 0.0 | idle 0 0 3 24 29% | 645 s
fashion --regions 1 --version learned --depth 3 --sharp .4 --price .1 --seed 2 || tuning 16.25% train 7.00% | split 4.50% | work 573, diff 1313 | pos 4 5 5 5 5 , 4 4 3 5 4 , 5 5 5 4 4 , 5 4 4 4 5 , 5 4 5 5 4 | layer 17.1 5.7 0.0 | idle 0 0 6 35 38% | 600 s
fashion --regions 1 --version learned --depth 3 --sharp .4 --price .1 --single --seed 1 || tuning 16.45% train 4.73% | split 5.28% | work 508, diff 1308 | pos 4 4 6 5 5 , 5 5 5 6 6 , 5 6 5 5 5 , 6 5 7 7 4 , 5 5 6 6 5 | layer 24.8 8.5 0.0 | idle 0 0 0 0 0% | 640 s
fashion --regions 1 --version learned --depth 3 --sharp .4 --price .1 --single --seed 2 || tuning 16.80% train 4.90% | split 5.44% | work 494, diff 1282 | pos 5 5 5 6 6 , 5 6 6 5 5 , 5 5 5 6 5 , 6 5 5 6 5 , 5 5 5 6 5 | layer 28.8 8.4 0.0 | idle 0 0 0 0 0% | 649 s
fashion --regions 2 --version fixed --depth 4 --seed 1 || tuning 16.60% train 8.35% | split 0.00% | work 709, diff 1730 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 4 25 36% | 269 s
fashion --regions 2 --version fixed --depth 4 --seed 2 || tuning 16.05% train 8.53% | split 0.00% | work 699, diff 1724 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 6 23 36% | 254 s
fashion --regions 2 --version fixed --depth 4 --single --seed 1 || tuning 16.10% train 7.42% | split 0.00% | work 728, diff 1743 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 280 s
fashion --regions 2 --version fixed --depth 4 --single --seed 2 || tuning 16.55% train 7.23% | split 0.00% | work 737, diff 1742 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 278 s
fashion --regions 2 --version learned --depth 4 --price .3 --seed 1 || tuning 15.65% train 7.04% | split 0.62% | work 673, diff 1827 | pos 1 1 1 1 1 , 1 1 1 0 0 , 1 1 1 0 1 , 0 1 0 0 0 , 1 0 1 0 0 | layer 1.9 0.4 0.1 0.0 | idle 0 1 4 26 35% | 255 s
fashion --regions 2 --version learned --depth 4 --price .3 --seed 2 || tuning 15.75% train 7.05% | split 0.62% | work 680, diff 1823 | pos 1 1 1 0 1 , 1 1 1 0 1 , 1 1 1 0 1 , 0 1 1 0 0 , 0 1 0 0 1 | layer 2.0 0.4 0.0 0.0 | idle 0 0 4 24 30% | 245 s
fashion --regions 2 --version learned --depth 4 --price .3 --single --seed 1 || tuning 16.15% train 6.22% | split 0.54% | work 690, diff 1836 | pos 1 1 1 0 1 , 1 1 1 0 1 , 0 1 1 0 1 , 0 1 0 0 0 , 0 0 0 1 0 | layer 1.7 0.4 0.0 0.0 | idle 0 0 0 0 0% | 282 s
fashion --regions 2 --version learned --depth 4 --price .3 --single --seed 2 || tuning 15.50% train 6.08% | split 0.56% | work 716, diff 1840 | pos 1 1 1 1 1 , 1 1 1 0 1 , 1 1 1 0 1 , 0 1 0 0 0 , 1 1 0 0 0 | layer 1.8 0.4 0.0 0.0 | idle 0 0 0 0 0% | 257 s
mnist --change scrambled --regions 1 --version fixed --depth 3 --single --seed 1 || tuning 8.90% train 6.05% | split 0.00% | work 777, diff 777 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 0 0 1 1% | 665 s
mnist --change scrambled --regions 1 --version fixed --depth 3 --single --seed 2 || tuning 8.50% train 5.85% | split 0.00% | work 775, diff 775 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 0 0 0 0% | 637 s
mnist --change scrambled --regions 1 --version free --depth 4 --sharp .4 --single --seed 1 || tuning 3.90% train 0.00% | split 99.59% | work 552, diff 13808 | pos 100 100 100 99 99 , 100 99 100 99 99 , 100 99 99 100 100 , 100 100 99 99 100 , 100 100 99 100 100 | layer 99.4 99.4 99.8 99.7 | idle 0 0 0 0 0% | 237 s
mnist --change scrambled --regions 1 --version free --depth 4 --sharp .4 --single --seed 2 || tuning 3.60% train 0.00% | split 99.66% | work 555, diff 13870 | pos 100 100 100 100 99 , 99 99 99 100 100 , 100 100 100 100 99 , 99 100 100 100 99 , 100 100 99 100 100 | layer 99.3 99.5 99.7 99.9 | idle 0 0 0 0 0% | 250 s
mnist --change scrambled --regions 1 --version learned --depth 3 --sharp .4 --price .1 --single --seed 1 || tuning 6.55% train 0.48% | split 5.03% | work 479, diff 1209 | pos 3 4 5 5 5 , 4 6 6 6 5 , 5 5 6 5 6 , 5 6 5 5 5 , 5 6 5 4 5 | layer 32.7 8.0 0.0 | idle 0 0 0 0 0% | 596 s
mnist --change scrambled --regions 1 --version learned --depth 3 --sharp .4 --price .1 --single --seed 2 || tuning 6.00% train 0.72% | split 5.05% | work 464, diff 1155 | pos 3 5 6 6 5 , 5 6 4 6 5 , 6 6 5 5 5 , 4 6 4 5 5 , 6 5 5 4 5 | layer 41.0 6.6 0.0 | idle 0 0 0 0 0% | 656 s
mnist --change scrambled --regions 2 --version fixed --depth 4 --single --seed 1 || tuning 4.90% train 0.83% | split 0.00% | work 716, diff 1734 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 235 s
mnist --change scrambled --regions 2 --version fixed --depth 4 --single --seed 2 || tuning 4.55% train 0.98% | split 0.00% | work 711, diff 1735 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 232 s
mnist --change scrambled --regions 2 --version free --depth 4 --sharp .4 --single --seed 1 || tuning 3.70% train 0.00% | split 99.10% | work 575, diff 14374 | pos 99 99 99 99 99 , 98 99 99 99 99 , 99 100 98 99 99 , 99 99 99 99 99 , 99 99 99 99 99 | layer 99.0 98.9 99.5 99.1 | idle 0 0 0 0 0% | 145 s
mnist --change scrambled --regions 2 --version free --depth 4 --sharp .4 --single --seed 2 || tuning 3.35% train 0.00% | split 99.17% | work 582, diff 14562 | pos 99 99 99 99 100 , 99 99 99 98 99 , 99 99 100 99 99 , 99 99 99 99 98 , 99 98 100 100 99 | layer 98.8 99.2 99.4 99.2 | idle 0 0 0 0 0% | 148 s
mnist --change scrambled --regions 2 --version learned --depth 4 --price .3 --single --seed 1 || tuning 5.00% train 0.23% | split 0.91% | work 677, diff 1879 | pos 1 1 1 0 1 , 1 1 1 1 1 , 1 1 1 1 1 , 1 1 1 1 1 , 1 1 1 0 1 | layer 2.4 1.2 0.3 0.0 | idle 0 0 0 0 0% | 253 s
mnist --change scrambled --regions 2 --version learned --depth 4 --price .3 --single --seed 2 || tuning 4.75% train 0.34% | split 0.97% | work 674, diff 1883 | pos 1 1 1 1 1 , 1 1 1 1 1 , 1 1 1 1 1 , 1 2 1 0 0 , 1 1 1 1 0 | layer 2.3 1.6 0.3 0.0 | idle 0 0 0 0 0% | 242 s
mnist --regions 1 --version fixed --depth 3 --seed 1 || tuning 9.80% train 8.15% | split 0.00% | work 742, diff 742 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 3 11 54 61% | 613 s
mnist --regions 1 --version fixed --depth 3 --seed 2 || tuning 9.85% train 8.18% | split 0.00% | work 726, diff 726 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 2 14 51 56% | 582 s
mnist --regions 1 --version fixed --depth 3 --single --seed 1 || tuning 8.15% train 5.52% | split 0.00% | work 779, diff 779 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 0 0 0 0% | 702 s
mnist --regions 1 --version fixed --depth 3 --single --seed 2 || tuning 7.55% train 5.72% | split 0.00% | work 776, diff 776 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 0 0 0 0% | 589 s
mnist --regions 1 --version learned --depth 3 --sharp .4 --price .1 --seed 1 || tuning 6.75% train 0.56% | split 4.68% | work 479, diff 1129 | pos 3 5 4 5 5 , 5 5 5 6 5 , 5 5 5 5 4 , 4 5 6 5 4 , 4 5 6 4 4 | layer 33.4 5.2 0.0 | idle 0 0 1 5 7% | 728 s
mnist --regions 1 --version learned --depth 3 --sharp .4 --price .1 --seed 2 || tuning 6.50% train 0.41% | split 5.16% | work 450, diff 1191 | pos 5 5 5 5 5 , 5 6 6 6 6 , 4 6 6 6 5 , 5 6 6 5 4 , 4 5 5 5 4 | layer 34.1 13.7 0.0 | idle 0 0 1 6 8% | 564 s
mnist --regions 1 --version learned --depth 3 --sharp .4 --price .1 --single --seed 1 || tuning 6.10% train 0.62% | split 4.53% | work 494, diff 1132 | pos 3 4 4 4 5 , 3 5 5 5 5 , 5 4 5 5 5 , 4 5 5 6 4 , 4 5 5 5 4 | layer 28.8 4.8 0.0 | idle 0 0 0 0 0% | 747 s
mnist --regions 1 --version learned --depth 3 --sharp .4 --price .1 --single --seed 2 || tuning 6.20% train 0.40% | split 4.96% | work 452, diff 1167 | pos 4 5 4 5 4 , 5 5 6 6 5 , 4 5 6 6 4 , 5 6 6 5 5 , 5 5 5 5 4 | layer 29.7 14.5 0.0 | idle 0 0 0 0 0% | 560 s
mnist --regions 2 --version fixed --depth 4 --seed 1 || tuning 3.60% train 0.65% | split 0.00% | work 713, diff 1723 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 11 15% | 219 s
mnist --regions 2 --version fixed --depth 4 --seed 2 || tuning 3.55% train 0.60% | split 0.00% | work 708, diff 1724 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 9 14% | 223 s
mnist --regions 2 --version fixed --depth 4 --single --seed 1 || tuning 3.35% train 0.52% | split 0.00% | work 715, diff 1725 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 227 s
mnist --regions 2 --version fixed --depth 4 --single --seed 2 || tuning 3.30% train 0.36% | split 0.00% | work 711, diff 1732 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 254 s
mnist --regions 2 --version learned --depth 4 --price .3 --seed 1 || tuning 3.85% train 0.22% | split 0.91% | work 666, diff 1859 | pos 1 1 2 1 1 , 1 1 1 1 1 , 1 2 2 2 1 , 1 1 1 0 0 , 1 1 1 0 0 | layer 2.3 1.4 0.4 0.0 | idle 0 0 1 10 17% | 234 s
mnist --regions 2 --version learned --depth 4 --price .3 --seed 2 || tuning 4.50% train 0.21% | split 0.90% | work 666, diff 1865 | pos 1 1 1 1 1 , 1 1 1 1 0 , 1 1 2 1 1 , 1 1 1 0 1 , 0 1 1 0 0 | layer 2.4 1.5 0.1 0.0 | idle 0 0 0 11 16% | 246 s
mnist --regions 2 --version learned --depth 4 --price .3 --single --seed 1 || tuning 4.15% train 0.11% | split 0.81% | work 673, diff 1845 | pos 1 1 1 1 1 , 1 1 1 1 1 , 1 1 1 1 1 , 1 1 1 1 0 , 0 0 1 0 0 | layer 2.3 1.0 0.2 0.0 | idle 0 0 0 0 0% | 245 s
mnist --regions 2 --version learned --depth 4 --price .3 --single --seed 2 || tuning 4.15% train 0.11% | split 0.84% | work 672, diff 1845 | pos 1 1 1 2 1 , 1 1 1 1 0 , 1 1 1 1 1 , 0 1 0 0 1 , 1 0 1 0 0 | layer 2.1 1.4 0.1 0.0 | idle 0 0 0 0 0% | 260 s
```
