# Separate circuits on plain images, and more seeds (repaired loop, tuning images)

LIST 1 (images_free.txt) is complete: 16 of 16, "left: 0", 32 minutes, commit e46c834, check passed, no code changed, tuning images only. List 2 is started; I report it separately.

IN SHORT: free is clearly best on Fashion, and on digits when votes are added over the whole image. On digits with votes per region, fixed equals free (3.33 against 3.35) with about 8 times fewer different gates. With four seeds the gain from learned exceptions at regions 1 is 3.1 points on Fashion and 1.8 on digits.

ERROR ON THE 2000 TUNING IMAGES, %, all with --single (1024 gates, 10000 training examples, 3000 steps). Seeds in order; seeds 1 and 2 of fixed and learned are from the previous batch.

| images, regions | version | seeds | mean | training error | different gates |
|---|---|---|---|---|---|
| Fashion, 1 | fixed | 20.95 19.30 19.25 19.90 | 19.85 | 15.7 | 792 |
| Fashion, 1 | learned | 16.45 16.80 16.40 17.55 | 16.80 | 5.0 | 1284 |
| Fashion, 1 | free | 14.30 14.55 | 14.43 | 0.2 | 14205 |
| Fashion, 2 | fixed | 16.10 16.55 | 16.33 | 7.3 | 1742 |
| Fashion, 2 | learned | 16.15 15.50 | 15.83 | 6.2 | 1838 |
| Fashion, 2 | free | 14.55 14.50 | 14.53 | 0.4 | 14914 |
| digits, 1 | fixed | 8.15 7.55 7.55 8.30 | 7.89 | 5.8 | 772 |
| digits, 1 | learned | 6.10 6.20 5.70 6.20 | 6.05 | 0.6 | 1141 |
| digits, 1 | free | 3.30 3.50 | 3.40 | 0.0 | 13792 |
| digits, 2 | fixed | 3.35 3.30 | 3.33 | 0.4 | 1728 |
| digits, 2 | learned | 4.15 4.15 | 4.15 | 0.1 | 1845 |
| digits, 2 | free | 3.35 3.35 | 3.35 | 0.0 | 14450 |

WHAT IT SAYS
1. Exceptions at regions 1, fixed minus learned per seed: Fashion 4.50, 2.50, 2.85, 2.35, mean 3.05; digits 2.05, 1.35, 1.85, 2.10, mean 1.84. All eight positive. Please use 3.1 and 1.8 instead of the 3.5 and 1.7 I sent from two seeds; as I suspected, the Fashion number was pulled up by seed 1.
2. Free against learned at regions 1: 2.4 points better on Fashion, 2.7 on digits, with 11 to 12 times as many different gates. Exceptions close more than half of the gap from fixed to free on Fashion (3.05 of 5.4) and about 40% on digits (1.84 of 4.5).
3. At regions 2, free is 1.8 points ahead of fixed on Fashion, in both seeds, but level with it on digits. So my "free is best" needs that exception.
4. Votes per region do nothing for free (Fashion 14.43 and 14.53, digits 3.40 and 3.35), as expected: it can already treat every place differently.
5. Scrambling, now that free has a plain reference: free loses 0.35 at regions 1 (3.40 -> 3.75; seeds +0.60, +0.10) and 0.18 at regions 2 (3.35 -> 3.53; seeds +0.35, 0.00). Fixed lost 0.85 and 1.40 on seeds 1 and 2. That agrees with scrambling hurting sharing in particular, but all these numbers are small.

LIMITS: two seeds for free and for all of regions 2, the same 2000 tuning images everywhere, settings chosen with the old learner. The versions also differ in depth (3 for fixed and learned at regions 1, 4 for free) and sharpness, so the comparison is of tuned versions, not of sharing alone. Free fits the training images almost perfectly, so more data may help it most; list 2 should show that.

ALL 16 LINES, only shortened. Every command begins "images.py learn --folder ../../images_data --bits 4 --gates 1024 --pick 8 --single --examples 10000 --images ", every line had "25 positions"; short names as in my last message.

fashion --regions 1 --version fixed --depth 3 --seed 3 || tuning 19.25% train 15.62% | split 0.00% | work 782, diff 782 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 0 0 13 8% | 768 s
fashion --regions 1 --version fixed --depth 3 --seed 4 || tuning 19.90% train 15.48% | split 0.00% | work 805, diff 805 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 0 1 10 8% | 686 s
fashion --regions 1 --version free --depth 4 --sharp .4 --seed 1 || tuning 14.30% train 0.16% | split 99.61% | work 569, diff 14215 | pos 99 100 99 100 100 , 100 100 100 100 100 , 99 99 100 100 100 , 99 100 99 100 100 , 99 100 100 99 99 | layer 99.3 99.4 99.9 99.7 | idle 0 0 0 0 0% | 251 s
fashion --regions 1 --version free --depth 4 --sharp .4 --seed 2 || tuning 14.55% train 0.21% | split 99.58% | work 568, diff 14195 | pos 100 100 99 100 99 , 100 99 99 100 99 , 100 99 100 99 99 , 99 100 100 100 99 , 99 100 100 100 100 | layer 99.3 99.5 99.7 99.7 | idle 0 0 0 0 0% | 258 s
fashion --regions 1 --version learned --depth 3 --sharp .4 --price .1 --seed 3 || tuning 16.40% train 5.34% | split 4.76% | work 524, diff 1258 | pos 4 4 5 5 5 , 5 5 5 5 5 , 5 5 5 4 4 , 5 5 4 5 4 , 5 4 5 6 5 | layer 23.6 5.5 0.0 | idle 0 0 0 0 0% | 744 s
fashion --regions 1 --version learned --depth 3 --sharp .4 --price .1 --seed 4 || tuning 17.55% train 5.04% | split 5.14% | work 523, diff 1288 | pos 5 6 5 6 5 , 4 5 5 5 5 , 5 5 5 5 6 , 6 5 6 5 5 , 5 6 5 6 5 | layer 26.4 5.5 0.0 | idle 0 0 0 0 0% | 684 s
fashion --regions 2 --version free --depth 4 --sharp .4 --seed 1 || tuning 14.55% train 0.39% | split 99.02% | work 593, diff 14822 | pos 99 99 99 99 99 , 100 99 99 99 99 , 99 99 99 99 99 , 99 99 99 99 100 , 99 99 99 99 99 | layer 98.4 99.0 99.4 99.2 | idle 0 0 0 0 0% | 188 s
fashion --regions 2 --version free --depth 4 --sharp .4 --seed 2 || tuning 14.50% train 0.32% | split 98.96% | work 600, diff 15005 | pos 98 99 100 99 100 , 99 99 99 98 99 , 100 99 99 99 100 , 99 99 99 99 99 , 99 98 99 99 98 | layer 98.5 99.0 99.3 99.1 | idle 0 0 0 0 0% | 162 s
mnist --regions 1 --version fixed --depth 3 --seed 3 || tuning 7.55% train 5.87% | split 0.00% | work 784, diff 784 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 0 0 1 0% | 744 s
mnist --regions 1 --version fixed --depth 3 --seed 4 || tuning 8.30% train 5.95% | split 0.00% | work 747, diff 747 | pos all 0 | layer 0.0 0.0 0.0 | idle 0 0 0 0 0% | 674 s
mnist --regions 1 --version free --depth 4 --sharp .4 --seed 1 || tuning 3.30% train 0.00% | split 99.66% | work 553, diff 13833 | pos 100 100 100 100 99 , 100 100 99 100 100 , 100 100 100 100 99 , 99 100 99 100 100 , 99 100 99 100 99 | layer 99.4 99.6 99.6 99.8 | idle 0 0 0 0 0% | 253 s
mnist --regions 1 --version free --depth 4 --sharp .4 --seed 2 || tuning 3.50% train 0.00% | split 99.48% | work 550, diff 13752 | pos 99 100 100 99 100 , 99 100 100 100 99 , 99 100 99 99 99 , 100 99 99 99 99 , 100 99 100 100 99 | layer 99.1 99.6 99.6 99.6 | idle 0 0 0 0 0% | 270 s
mnist --regions 1 --version learned --depth 3 --sharp .4 --price .1 --seed 3 || tuning 5.70% train 0.58% | split 4.41% | work 491, diff 1134 | pos 3 5 4 4 4 , 4 5 5 5 4 , 4 5 5 4 4 , 4 4 5 5 4 , 4 4 5 4 4 | layer 25.2 6.2 0.0 | idle 0 0 0 0 0% | 725 s
mnist --regions 1 --version learned --depth 3 --sharp .4 --price .1 --seed 4 || tuning 6.20% train 0.63% | split 4.91% | work 462, diff 1131 | pos 3 4 5 5 5 , 5 5 6 5 5 , 5 6 6 5 5 , 5 5 5 6 4 , 4 5 6 5 4 | layer 36.9 7.0 0.0 | idle 0 0 0 0 0% | 655 s
mnist --regions 2 --version free --depth 4 --sharp .4 --seed 1 || tuning 3.35% train 0.00% | split 98.88% | work 576, diff 14395 | pos 98 99 99 99 99 , 100 99 98 98 99 , 98 100 99 99 99 , 99 99 99 99 99 , 99 99 98 99 98 | layer 98.6 98.6 99.2 99.0 | idle 0 0 0 0 0% | 178 s
mnist --regions 2 --version free --depth 4 --sharp .4 --seed 2 || tuning 3.35% train 0.00% | split 98.95% | work 580, diff 14505 | pos 98 99 100 99 98 , 99 99 99 98 99 , 99 99 98 99 99 , 99 99 99 99 99 , 99 98 100 99 99 | layer 98.7 98.6 98.8 99.3 | idle 0 0 0 0 0% | 187 s
