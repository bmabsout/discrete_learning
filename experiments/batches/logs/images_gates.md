# Images: more gates for one shared circuit, for learned exceptions and for separate circuits

images_gates.txt is complete: 16 of 16 lines, each once, all with the full 3000 steps, so your 1024-gate reference applies as it is. Commit 3548e1c, check passed, no code changed, tuning images only, no commits, pushes or posts, tracked tasks only.

MAIN ANSWER: yes, as far as two seeds can show. One shared circuit with 8192 gates is as good as 25 separate circuits of 1024 gates, with about 15% FEWER different gates: Fashion 14.53 against 14.63, digits 2.55 against 2.95. The price is computation: it has about 9 times as many gates at work at every position.

ERROR ON THE 2000 TUNING IMAGES, % (regions 2, depth 4, 10000 images, --single, constant sharpness .4 Fashion / .8 digits; seeds 1 / 2 = mean). The 1024 rows are your reference from logs/images_sharp.md.

| images | version | gates | tuning error | training error | different gates | at work per position |
|---|---|---|---|---|---|---|
| Fashion | fixed | 1024 | 16.30 / 16.80 = 16.55 | 11.3 | 1743 | 669 |
| Fashion | fixed | 4096 | 14.75 / 15.35 = 15.05 | 3.6 | 7090 | 2926 |
| Fashion | fixed | 8192 | 14.20 / 14.85 = 14.53 | 0.8 | 14127 | 5888 |
| Fashion | learned | 1024 | 15.20 / 15.15 = 15.18 | 9.3 | 1826 | 636 |
| Fashion | learned | 4096 | 14.65 / 14.70 = 14.68 | 3.3 | 7128 | 2879 |
| Fashion | free | 1024 | 13.85 / 15.40 = 14.63 | 0.1 | 16476 | 659 |
| Fashion | free | 4096 | 14.20 / 14.85 = 14.53 | 0.0 | 67211 | 2688 |
| digits | fixed | 1024 | 3.60 / 3.55 = 3.58 | 0.8 | 1736 | 721 |
| digits | fixed | 4096 | 2.90 / 2.60 = 2.75 | 0.0 | 7094 | 2999 |
| digits | fixed | 8192 | 2.65 / 2.45 = 2.55 | 0.0 | 14068 | 5842 |
| digits | learned | 1024 | 4.00 / 4.15 = 4.08 | 0.5 | 1829 | 679 |
| digits | learned | 4096 | 2.85 / 2.35 = 2.60 | 0.0 | 7072 | 2928 |
| digits | free | 1024 | 3.00 / 2.90 = 2.95 | 0.0 | 16695 | 667 |
| digits | free | 4096 | 2.65 / 2.70 = 2.68 | 0.0 | 65120 | 2620 |

WHAT I MAKE OF IT
1. Same number of different gates (fixed 8192 against free 1024): level on Fashion (the seeds disagree: 14.20 against 13.85, 14.85 against 15.40); on digits shared is 0.35 and 0.45 points better in the two seeds. 0.4 points is 8 of 2000 images, so I say "at least as good", not "better".
2. Even half the different gates nearly suffice: fixed 4096 has 43% of the different gates of free 1024 and gets 15.05 against 14.63 on Fashion, 2.75 against 2.95 on digits.
3. Fixed was short of room. Its error falls with every step in size (16.55, 15.05, 14.53 and 3.58, 2.75, 2.55), and so does its training error on Fashion. This supports my guess, but for 10000 images; at 30000, where I made it, it is still untested.
4. Free gains little from four times the gates: 14.63 -> 14.53 and 2.95 -> 2.68. At 4096 gates per circuit, fixed is behind it by 0.53 on Fashion and 0.08 on digits, with 9 times fewer different gates. So my earlier "free is best" was mostly a statement about small circuits.
5. Which one is cheaper depends on what is counted. By different gates (what has to be stored or described) sharing wins or ties. By gates at work per position (what has to be computed, or built if all positions run at once) free 1024 is far cheaper: about 660 against 5850. At EQUAL gates per position, 1024 each, free is better by 1.9 and 0.6 points.
6. Learned at 4096 has practically no exceptions left (0.05 to 0.07% on Fashion, 0.00 to 0.01% on digits), so it is almost the fixed circuit. That it still differs from fixed by 0.38 and 0.15 points gives an idea of how large the noise is. With enough gates the learner hardly uses exceptions at price .3; I did not test a lower price.

LIMITS: two seeds, the same 2000 tuning images, only regions 2 and one sharpness per image set, chosen at 1024 gates. "Level" means I cannot see a difference with this many images, not that there is none. "Fixed" here has separate last layers for the 4 regions, so it is not shared everywhere.

TIME AND MEMORY: 8192 gates: 42 to 61 minutes, 4.7 GB. 4096: 21 to 25 minutes for fixed and learned, 16 to 23 for free, 2.6 GB. Timed first at 100 and 400 steps (80 and 402 s for the first line, 34 and 136 s for free). One mishap: I started two 8192 runs beside two small ones, and the kernel killed three 8192 runs in their first minutes; the limit for all my processes is about 14 GB, not 16. I also stopped and restarted the small runs once, a few minutes in, to run three at a time. Nothing had been logged for any of these, and all were run again in full. For the same machine: one 8192 run beside three 4096 runs, or two 8192 runs alone. I used the same command lines, split over several lists and logs.

ALL 16 LINES, only shortened. Every command begins "images.py learn --folder ../../images_data --bits 4 --single --examples 10000 --steps 3000 --regions 2 --depth 4 ", every line had "25 positions"; short names as before ("pos all 0" for learned is the rounded output).

--gates 4096 --pick 32 --version fixed --images fashion --sharp0 .4 --sharp .4 --seed 1 || tuning 14.75% train 3.73% | split 0.00% | work 2920, diff 7087 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 1496 s
--gates 4096 --pick 32 --version fixed --images fashion --sharp0 .4 --sharp .4 --seed 2 || tuning 15.35% train 3.38% | split 0.00% | work 2931, diff 7093 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 1429 s
--gates 4096 --pick 32 --version fixed --images mnist --sharp0 .8 --sharp .8 --seed 1 || tuning 2.90% train 0.00% | split 0.00% | work 2990, diff 7103 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 1527 s
--gates 4096 --pick 32 --version fixed --images mnist --sharp0 .8 --sharp .8 --seed 2 || tuning 2.60% train 0.00% | split 0.00% | work 3008, diff 7086 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 1249 s
--gates 4096 --pick 32 --version free --images fashion --sharp0 .4 --sharp .4 --seed 1 || tuning 14.20% train 0.00% | split 99.35% | work 2689, diff 67230 | pos 99 99 99 99 99 , 99 99 100 99 99 , 99 100 100 99 99 , 99 99 99 99 99 , 99 100 100 99 99 | layer 99.1 99.4 99.4 99.4 | idle 0 0 0 0 0% | 958 s
--gates 4096 --pick 32 --version free --images fashion --sharp0 .4 --sharp .4 --seed 2 || tuning 14.85% train 0.00% | split 99.30% | work 2688, diff 67192 | pos 99 99 99 99 99 , 99 99 99 99 99 , 99 99 99 99 99 , 99 99 99 100 100 , 99 99 99 99 99 | layer 99.1 99.2 99.5 99.4 | idle 0 0 0 0 0% | 985 s
--gates 4096 --pick 32 --version free --images mnist --sharp0 .8 --sharp .8 --seed 1 || tuning 2.65% train 0.00% | split 92.23% | work 2618, diff 65032 | pos 92 92 94 93 92 , 92 92 93 93 93 , 92 93 94 93 92 , 92 93 92 91 91 , 92 92 91 91 90 | layer 94.3 92.7 92.3 90.6 | idle 0 0 0 0 0% | 1399 s
--gates 4096 --pick 32 --version free --images mnist --sharp0 .8 --sharp .8 --seed 2 || tuning 2.70% train 0.00% | split 92.35% | work 2621, diff 65208 | pos 92 92 93 92 93 , 93 93 94 93 92 , 92 94 93 93 92 , 92 94 93 92 91 , 90 92 93 91 91 | layer 94.3 93.1 92.5 90.7 | idle 0 0 0 0 0% | 1196 s
--gates 4096 --pick 32 --version learned --price .3 --images fashion --sharp0 .4 --sharp .4 --seed 1 || tuning 14.65% train 3.26% | split 0.07% | work 2864, diff 7127 | pos all 0 | layer 0.2 0.0 0.0 0.0 | idle 0 0 0 0 0% | 1439 s
--gates 4096 --pick 32 --version learned --price .3 --images fashion --sharp0 .4 --sharp .4 --seed 2 || tuning 14.70% train 3.34% | split 0.05% | work 2894, diff 7129 | pos all 0 | layer 0.2 0.0 0.0 0.0 | idle 0 0 0 0 0% | 1414 s
--gates 4096 --pick 32 --version learned --price .3 --images mnist --sharp0 .8 --sharp .8 --seed 1 || tuning 2.85% train 0.00% | split 0.00% | work 2936, diff 7066 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 1504 s
--gates 4096 --pick 32 --version learned --price .3 --images mnist --sharp0 .8 --sharp .8 --seed 2 || tuning 2.35% train 0.00% | split 0.01% | work 2921, diff 7077 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 1325 s
--gates 8192 --pick 64 --version fixed --images fashion --sharp0 .4 --sharp .4 --seed 1 || tuning 14.20% train 0.85% | split 0.00% | work 5873, diff 14138 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 3009 s
--gates 8192 --pick 64 --version fixed --images fashion --sharp0 .4 --sharp .4 --seed 2 || tuning 14.85% train 0.84% | split 0.00% | work 5903, diff 14116 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 2511 s
--gates 8192 --pick 64 --version fixed --images mnist --sharp0 .8 --sharp .8 --seed 1 || tuning 2.65% train 0.00% | split 0.00% | work 5838, diff 14055 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 2908 s
--gates 8192 --pick 64 --version fixed --images mnist --sharp0 .8 --sharp .8 --seed 2 || tuning 2.45% train 0.00% | split 0.00% | work 5847, diff 14081 | pos all 0 | layer 0.0 0.0 0.0 0.0 | idle 0 0 0 0 0% | 3667 s
