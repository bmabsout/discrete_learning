# Images with constant sharpness

images_sharp: all 36 of 36 runs done, no failures, no retries, left: 0 after one pass. Commit 2825d1c, `images.py check` passed. 4 CPUs, --jobs 4 --minutes 75, 13:43:35 to 14:25:20 UTC (42 min). No host was refused; all 8 data files match your sha256 prefixes (Fashion taken from a clone of zalandoresearch/fashion-mnist). Repository unchanged. Nothing unusual.

TABLE, wrong on the 2000 tuning images in % (one image = 0.05), in brackets wrong in training. "schedule" = the numbers in the first line of the list; that line doesn't say how many seeds they are from.

data | version | sharpness | seed 1 | seed 2 | mean | schedule
fashion | fixed | 0.4 | 16.30 (11.32) | 16.80 (11.36) | 16.55 | 16.33
fashion | fixed | 0.8 | 16.90 (8.03) | 15.10 (7.87) | 16.00 | 16.33
fashion | fixed | 1.6 | 17.05 (6.55) | 17.10 (6.98) | 17.08 | 16.33
fashion | learned | 0.4 | 15.20 (9.32) | 15.15 (9.23) | 15.18 | 15.83
fashion | learned | 0.8 | 16.25 (6.79) | 15.05 (7.08) | 15.65 | 15.83
fashion | learned | 1.6 | 16.65 (6.04) | 16.20 (5.57) | 16.43 | 15.83
fashion | free | 0.2 | 14.35 (3.23) | 14.40 (3.01) | 14.38 | 14.53
fashion | free | 0.4 | 13.85 (0.11) | 15.40 (0.16) | 14.63 | 14.53
fashion | free | 0.8 | 14.95 (0.00) | 15.15 (0.00) | 15.05 | 14.53
mnist | fixed | 0.4 | 4.15 (3.29) | 4.60 (3.12) | 4.38 | 3.33
mnist | fixed | 0.8 | 3.60 (0.83) | 3.55 (0.86) | 3.58 | 3.33
mnist | fixed | 1.6 | 3.25 (0.01) | 3.65 (0.04) | 3.45 | 3.33
mnist | learned | 0.4 | 4.20 (2.02) | 4.65 (2.03) | 4.43 | 4.15
mnist | learned | 0.8 | 4.00 (0.48) | 4.15 (0.43) | 4.08 | 4.15
mnist | learned | 1.6 | 3.55 (0.04) | 3.55 (0.02) | 3.55 | 4.15
mnist | free | 0.2 | 3.80 (0.41) | 3.95 (0.31) | 3.88 | 3.35
mnist | free | 0.4 | 2.80 (0.00) | 3.15 (0.00) | 2.98 | 3.35
mnist | free | 0.8 | 3.00 (0.00) | 2.90 (0.00) | 2.95 | 3.35

LINES, in the order they finished, only "split per position" dropped. To keep it short, the part that is the same in all 36 commands is written once here and as "..." below: "images.py learn --folder ../../images_data --bits 4 --gates 1024 --pick 8 --single --examples 10000 --steps 3000 --regions 2 --depth 4". Every line also has "25 positions", left out below. The untouched log is kept here if you want it.

... --images fashion --version fixed --sharp0 0.4 --sharp 0.4 --seed 1 || tuning 16.30% train 11.32% | split off 0.00% | at work per position 682, different gates 1742 | per layer 0.0 0.0 0.0 0.0 | steps without a change 0 0 0 0 0% | 246 s
... --images fashion --version learned --price .3 --sharp0 0.4 --sharp 0.4 --seed 1 || tuning 15.20% train 9.32% | split off 0.68% | at work per position 633, different gates 1827 | per layer 1.8 1.0 0.1 0.0 | steps without a change 0 0 0 0 0% | 254 s
... --images fashion --version fixed --sharp0 0.8 --sharp 0.8 --seed 1 || tuning 16.90% train 8.03% | split off 0.00% | at work per position 713, different gates 1734 | per layer 0.0 0.0 0.0 0.0 | steps without a change 0 0 0 0 0% | 284 s
... --images fashion --version fixed --sharp0 1.6 --sharp 1.6 --seed 1 || tuning 17.05% train 6.55% | split off 0.00% | at work per position 719, different gates 1742 | per layer 0.0 0.0 0.0 0.0 | steps without a change 1 1 0 0 0% | 320 s
... --images fashion --version free --sharp0 0.2 --sharp 0.2 --seed 1 || tuning 14.35% train 3.23% | split off 99.52% | at work per position 594, different gates 14853 | per layer 99.2 99.7 99.5 99.6 | steps without a change 0 0 0 0 0% | 212 s
... --images fashion --version free --sharp0 0.4 --sharp 0.4 --seed 1 || tuning 13.85% train 0.11% | split off 99.52% | at work per position 658, different gates 16447 | per layer 99.5 99.4 99.8 99.5 | steps without a change 0 0 0 0 0% | 234 s
... --images fashion --version learned --price .3 --sharp0 0.8 --sharp 0.8 --seed 1 || tuning 16.25% train 6.79% | split off 0.59% | at work per position 698, different gates 1834 | per layer 1.8 0.4 0.1 0.0 | steps without a change 0 0 0 0 0% | 357 s
... --images fashion --version learned --price .3 --sharp0 1.6 --sharp 1.6 --seed 1 || tuning 16.65% train 6.04% | split off 0.56% | at work per position 714, different gates 1845 | per layer 1.6 0.5 0.0 0.0 | steps without a change 0 1 0 0 0% | 371 s
... --images fashion --version free --sharp0 0.8 --sharp 0.8 --seed 1 || tuning 14.95% train 0.00% | split off 99.27% | at work per position 701, different gates 17525 | per layer 99.0 99.3 99.5 99.3 | steps without a change 0 0 0 0 0% | 238 s
... --images mnist --version fixed --sharp0 0.4 --sharp 0.4 --seed 1 || tuning 4.15% train 3.29% | split off 0.00% | at work per position 657, different gates 1712 | per layer 0.0 0.0 0.0 0.0 | steps without a change 0 0 0 0 0% | 279 s
... --images mnist --version fixed --sharp0 0.8 --sharp 0.8 --seed 1 || tuning 3.60% train 0.83% | split off 0.00% | at work per position 722, different gates 1744 | per layer 0.0 0.0 0.0 0.0 | steps without a change 0 0 0 0 0% | 295 s
... --images mnist --version fixed --sharp0 1.6 --sharp 1.6 --seed 1 || tuning 3.25% train 0.01% | split off 0.00% | at work per position 729, different gates 1742 | per layer 0.0 0.0 0.0 0.0 | steps without a change 0 0 0 0 0% | 314 s
... --images mnist --version learned --price .3 --sharp0 0.4 --sharp 0.4 --seed 1 || tuning 4.20% train 2.02% | split off 1.13% | at work per position 583, different gates 1855 | per layer 3.3 1.2 0.8 0.0 | steps without a change 0 0 0 0 0% | 312 s
... --images mnist --version free --sharp0 0.2 --sharp 0.2 --seed 1 || tuning 3.80% train 0.41% | split off 99.48% | at work per position 565, different gates 14131 | per layer 99.1 99.5 99.6 99.6 | steps without a change 0 0 0 0 0% | 228 s
... --images mnist --version learned --price .3 --sharp0 0.8 --sharp 0.8 --seed 1 || tuning 4.00% train 0.48% | split off 0.56% | at work per position 686, different gates 1820 | per layer 1.7 0.5 0.1 0.0 | steps without a change 0 0 0 0 0% | 371 s
... --images mnist --version free --sharp0 0.4 --sharp 0.4 --seed 1 || tuning 2.80% train 0.00% | split off 99.34% | at work per position 622, different gates 15553 | per layer 99.0 99.5 99.4 99.4 | steps without a change 0 0 0 0 0% | 245 s
... --images mnist --version learned --price .3 --sharp0 1.6 --sharp 1.6 --seed 1 || tuning 3.55% train 0.04% | split off 0.23% | at work per position 724, different gates 1777 | per layer 0.6 0.2 0.1 0.0 | steps without a change 0 0 0 0 0% | 406 s
... --images mnist --version free --sharp0 0.8 --sharp 0.8 --seed 1 || tuning 3.00% train 0.00% | split off 99.46% | at work per position 667, different gates 16684 | per layer 99.4 99.5 99.3 99.5 | steps without a change 0 0 0 0 0% | 250 s
... --images fashion --version fixed --sharp0 0.4 --sharp 0.4 --seed 2 || tuning 16.80% train 11.36% | split off 0.00% | at work per position 656, different gates 1743 | per layer 0.0 0.0 0.0 0.0 | steps without a change 0 0 0 0 0% | 302 s
... --images fashion --version fixed --sharp0 0.8 --sharp 0.8 --seed 2 || tuning 15.10% train 7.87% | split off 0.00% | at work per position 719, different gates 1748 | per layer 0.0 0.0 0.0 0.0 | steps without a change 0 0 0 0 0% | 360 s
... --images fashion --version fixed --sharp0 1.6 --sharp 1.6 --seed 2 || tuning 17.10% train 6.98% | split off 0.00% | at work per position 734, different gates 1745 | per layer 0.0 0.0 0.0 0.0 | steps without a change 0 0 0 0 0% | 366 s
... --images fashion --version learned --price .3 --sharp0 0.4 --sharp 0.4 --seed 2 || tuning 15.15% train 9.23% | split off 0.67% | at work per position 638, different gates 1824 | per layer 2.2 0.4 0.1 0.0 | steps without a change 0 0 0 0 0% | 287 s
... --images fashion --version learned --price .3 --sharp0 0.8 --sharp 0.8 --seed 2 || tuning 15.05% train 7.08% | split off 0.61% | at work per position 691, different gates 1843 | per layer 1.8 0.6 0.0 0.0 | steps without a change 0 0 0 0 0% | 314 s
... --images fashion --version free --sharp0 0.2 --sharp 0.2 --seed 2 || tuning 14.40% train 3.01% | split off 99.51% | at work per position 592, different gates 14799 | per layer 99.1 99.5 99.7 99.7 | steps without a change 0 0 0 0 0% | 163 s
... --images fashion --version free --sharp0 0.4 --sharp 0.4 --seed 2 || tuning 15.40% train 0.16% | split off 99.41% | at work per position 660, different gates 16504 | per layer 99.3 99.5 99.5 99.4 | steps without a change 0 0 0 0 0% | 187 s
... --images fashion --version learned --price .3 --sharp0 1.6 --sharp 1.6 --seed 2 || tuning 16.20% train 5.57% | split off 0.62% | at work per position 706, different gates 1853 | per layer 1.5 0.5 0.4 0.1 | steps without a change 0 1 0 0 0% | 299 s
... --images fashion --version free --sharp0 0.8 --sharp 0.8 --seed 2 || tuning 15.15% train 0.00% | split off 99.23% | at work per position 708, different gates 17689 | per layer 99.1 99.3 99.4 99.2 | steps without a change 0 0 0 0 0% | 211 s
... --images mnist --version fixed --sharp0 0.4 --sharp 0.4 --seed 2 || tuning 4.60% train 3.12% | split off 0.00% | at work per position 662, different gates 1715 | per layer 0.0 0.0 0.0 0.0 | steps without a change 0 0 0 0 0% | 241 s
... --images mnist --version fixed --sharp0 0.8 --sharp 0.8 --seed 2 || tuning 3.55% train 0.86% | split off 0.00% | at work per position 720, different gates 1728 | per layer 0.0 0.0 0.0 0.0 | steps without a change 0 0 0 0 0% | 288 s
... --images mnist --version fixed --sharp0 1.6 --sharp 1.6 --seed 2 || tuning 3.65% train 0.04% | split off 0.00% | at work per position 744, different gates 1741 | per layer 0.0 0.0 0.0 0.0 | steps without a change 0 0 0 0 0% | 282 s
... --images mnist --version learned --price .3 --sharp0 0.4 --sharp 0.4 --seed 2 || tuning 4.65% train 2.03% | split off 1.10% | at work per position 583, different gates 1857 | per layer 3.2 1.7 0.2 0.0 | steps without a change 0 0 0 0 0% | 231 s
... --images mnist --version learned --price .3 --sharp0 0.8 --sharp 0.8 --seed 2 || tuning 4.15% train 0.43% | split off 0.65% | at work per position 672, different gates 1837 | per layer 2.3 0.2 0.1 0.0 | steps without a change 0 0 0 0 0% | 252 s
... --images mnist --version free --sharp0 0.2 --sharp 0.2 --seed 2 || tuning 3.95% train 0.31% | split off 99.51% | at work per position 571, different gates 14266 | per layer 99.2 99.6 99.7 99.6 | steps without a change 0 0 0 0 0% | 156 s
... --images mnist --version free --sharp0 0.4 --sharp 0.4 --seed 2 || tuning 3.15% train 0.00% | split off 99.48% | at work per position 623, different gates 15579 | per layer 99.3 99.5 99.5 99.6 | steps without a change 0 0 0 0 0% | 158 s
... --images mnist --version learned --price .3 --sharp0 1.6 --sharp 1.6 --seed 2 || tuning 3.55% train 0.02% | split off 0.33% | at work per position 732, different gates 1795 | per layer 0.9 0.4 0.0 0.0 | steps without a change 0 0 0 0 0% | 261 s
... --images mnist --version free --sharp0 0.8 --sharp 0.8 --seed 2 || tuning 2.90% train 0.00% | split off 99.35% | at work per position 668, different gates 16705 | per layer 99.3 99.2 99.4 99.4 | steps without a change 0 0 0 0 0% | 168 s
