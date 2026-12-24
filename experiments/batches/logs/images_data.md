# Three times the training images

LIST 2 (images_data.txt: 30000 training images, 6000 steps) is complete: 12 of 12, "left: 0", commit e46c834, no code changed, tuning images only, no commits, pushes or posts. Memory was only 2.2 GB per run, not 4, so I ran the last four together (--jobs 4). Times: 32 to 34 minutes for fixed and learned, 17 to 20 for free.

IN SHORT: everybody gains from more data. The order stays the same on Fashion (free, learned, fixed). On digits free, which was level with fixed, is now ahead by 0.7 points. So free does not lose its lead with three times the data, and sharing does not catch up. Exceptions still show no reliable gain at regions 2.

ERROR ON THE 2000 TUNING IMAGES, % (regions 2, 1024 gates, depth 4, --single, seeds 1 / 2 = mean)

| images | version | 10000 images, 3000 steps | 30000 images, 6000 steps | change of mean | training error | different gates |
|---|---|---|---|---|---|---|
| Fashion | fixed | 16.10 / 16.55 = 16.33 | 14.50 / 13.00 = 13.75 | -2.58 | 7.3 -> 10.3 | 1742 -> 1751 |
| Fashion | learned | 16.15 / 15.50 = 15.83 | 12.95 / 13.05 = 13.00 | -2.83 | 6.2 -> 7.8 | 1838 -> 2164 |
| Fashion | free | 14.55 / 14.50 = 14.53 | 12.15 / 12.30 = 12.23 | -2.30 | 0.4 -> 3.1 | 14914 -> 14922 |
| digits | fixed | 3.35 / 3.30 = 3.33 | 2.90 / 3.10 = 3.00 | -0.33 | 0.4 -> 1.2 | 1728 -> 1732 |
| digits | learned | 4.15 / 4.15 = 4.15 | 3.55 / 3.35 = 3.45 | -0.70 | 0.1 -> 0.3 | 1845 -> 2184 |
| digits | free | 3.35 / 3.35 = 3.35 | 2.25 / 2.40 = 2.33 | -1.03 | 0.0 -> 0.0 | 14450 -> 14100 |

DIFFERENCES, points (seeds 1, 2 with the large data in brackets)

| images | pair | 10000 | 30000 |
|---|---|---|---|
| Fashion | fixed minus free | 1.80 | 1.53 (2.35, 0.70) |
| Fashion | fixed minus learned | 0.50 | 0.75 (1.55, -0.05) |
| Fashion | learned minus free | 1.30 | 0.78 (0.80, 0.75) |
| digits | fixed minus free | -0.03 | 0.68 (0.65, 0.70) |
| digits | fixed minus learned | -0.83 | -0.45 (-0.65, -0.25) |
| digits | learned minus free | 0.80 | 1.13 (1.30, 0.95) |

DOES THE ORDER CHANGE?
- Fashion: no. Free is best in both seeds. Learned before fixed rests on seed 1 alone (fixed 14.50; its other seed, 13.00, equals learned).
- Digits: the tie of fixed and free is broken in favour of free, in both seeds. Learned stays last, though closer to fixed. All of these are at most about 1 point, so I would call it "free is probably ahead", not more: 0.68 points is about 14 of 2000 images.

WHAT I MAKE OF IT
1. One could expect sharing to help most with little data. The digits fit that: free gains 1.03 points from more data, fixed 0.33. Fashion does not: all three gain about the same (2.3 to 2.8). So this is no general rule from these runs.
2. A likely reason for the fixed circuit to fall behind on digits is room, not idle steps (0% idle everywhere now): its training error rises to 1.2% while free still fits all 30000 images. I did not test this; more gates for fixed at 30000 images would.
3. Free pays for its lead with 8.1 to 8.5 times as many different gates as fixed and 6.5 to 6.9 times as many as learned. Gates at work per position are fewer (564 to 597, against 728 to 746 for fixed).
4. Learned splits off about four times as many gates with more data on Fashion (0.55% -> 2.4%) and 3.5 times on digits (0.8% -> 2.9%), and now has 1.25 times the different gates of fixed. This is at least partly mechanical: in the code the price is added to a loss SUMMED over the examples, so with three times the examples the same price .3 weighs about a third as much. The learned rows therefore do not compare like with like in this respect. The extra exceptions still buy no reliable gain over fixed, which agrees with my conclusion that votes per region already do the job.

LIMITS: two seeds, the same 2000 tuning images, only regions 2. Examples and steps were changed together, so the gain cannot be assigned to data alone. Sharpness and price were chosen at small data and with the old learner. No test images were used, so none of these numbers should be set beside the official test results.

ALL 12 LINES, only shortened. Every command begins "images.py learn --folder ../../images_data --bits 4 --gates 1024 --pick 8 --single --examples 30000 --steps 6000 --images ", every line had "25 positions"; short names as before.

fashion --regions 2 --version fixed --depth 4 --seed 1 || tuning 14.50% train 10.40% | split 0.00% | work 749, diff 1747 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 1935 s
fashion --regions 2 --version fixed --depth 4 --seed 2 || tuning 13.00% train 10.23% | split 0.00% | work 744, diff 1755 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 2042 s
fashion --regions 2 --version free --depth 4 --sharp .4 --seed 1 || tuning 12.15% train 3.01% | split 99.54% | work 596, diff 14899 | pos 99 100 99 100 100 , 100 100 100 99 100 , 99 100 99 100 100 , 100 99 100 99 100 , 99 100 100 99 100 | layer 99.5 99.6 99.6 99.6 | idle 0 0 0 0 0% | 1023 s
fashion --regions 2 --version free --depth 4 --sharp .4 --seed 2 || tuning 12.30% train 3.12% | split 99.60% | work 598, diff 14944 | pos 100 100 100 99 99 , 100 100 100 100 100 , 99 100 100 100 99 , 99 100 100 100 100 , 100 100 99 100 99 | layer 99.4 99.7 99.6 99.7 | idle 0 0 0 0 0% | 1015 s
fashion --regions 2 --version learned --depth 4 --price .3 --seed 1 || tuning 12.95% train 7.74% | split 2.44% | work 700, diff 2165 | pos 3 3 3 2 3 , 3 2 3 2 2 , 3 3 3 2 3 , 3 2 2 2 2 , 2 2 2 2 2 | layer 6.7 2.6 0.4 0.0 | idle 0 0 0 0 0% | 1935 s
fashion --regions 2 --version learned --depth 4 --price .3 --seed 2 || tuning 13.05% train 7.77% | split 2.44% | work 693, diff 2164 | pos 3 3 3 4 3 , 3 3 3 3 2 , 3 2 3 3 2 , 2 2 1 2 1 , 2 2 2 2 2 | layer 6.6 2.5 0.9 0.0 | idle 0 0 0 0 0% | 2070 s
mnist --regions 2 --version fixed --depth 4 --seed 1 || tuning 2.90% train 1.22% | split 0.00% | work 729, diff 1740 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 1865 s
mnist --regions 2 --version fixed --depth 4 --seed 2 || tuning 3.10% train 1.18% | split 0.00% | work 727, diff 1724 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 2004 s
mnist --regions 2 --version free --depth 4 --sharp .4 --seed 1 || tuning 2.25% train 0.00% | split 99.62% | work 564, diff 14093 | pos 99 100 100 100 100 , 100 100 100 100 100 , 100 99 100 99 100 , 100 100 99 99 100 , 100 100 99 99 99 | layer 99.4 99.6 99.7 99.8 | idle 0 0 0 0 0% | 1128 s
mnist --regions 2 --version free --depth 4 --sharp .4 --seed 2 || tuning 2.40% train 0.00% | split 99.59% | work 564, diff 14106 | pos 99 100 99 99 99 , 100 100 100 99 100 , 100 100 100 99 100 , 100 100 100 100 99 , 99 99 100 99 100 | layer 99.4 99.6 99.7 99.6 | idle 0 0 0 0 0% | 1212 s
mnist --regions 2 --version learned --depth 4 --price .3 --seed 1 || tuning 3.55% train 0.32% | split 2.84% | work 635, diff 2176 | pos 2 4 4 3 2 , 3 3 4 3 2 , 3 4 4 3 3 , 3 3 3 2 1 , 3 3 3 1 1 | layer 6.4 5.6 1.2 0.0 | idle 0 0 0 0 0% | 1911 s
mnist --regions 2 --version learned --depth 4 --price .3 --seed 2 || tuning 3.35% train 0.33% | split 2.91% | work 636, diff 2193 | pos 2 3 4 3 3 , 3 4 4 3 3 , 3 3 4 4 3 , 3 3 3 2 1 , 2 3 3 2 1 | layer 7.9 3.4 1.7 0.0 | idle 0 0 0 0 0% | 2046 s
