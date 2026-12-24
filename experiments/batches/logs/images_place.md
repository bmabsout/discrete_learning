# Images: one shared circuit that reads its position, and four times the gates

images_place, FINAL: all 20 of 20 runs done, no failures or retries, the 8 large ones with the full 3000 steps. With 4096 gates the shared circuit (with place) reaches the separate ones on digits and comes close on Fashion. The gates do that, not demonstrably the place. Nothing committed or pushed, working tree clean.

TABLE, wrong on tuning images in %, regions 2, 3000 steps. seed 1 / seed 2 = mean. * = from the earlier list.
version | gates | Fashion | digits | different gates at work
fixed * | 1024 | 14.00 / 13.25 = 13.63 | 3.00 / 3.25 = 3.13 | about 1700
fixed, place | 1024 | 14.30 / 14.30 = 14.30 | 3.05 / 3.20 = 3.13 | about 1700
free * | 1024 | 12.60 / 11.70 = 12.15 | 2.75 / 2.50 = 2.63 | about 14200 to 14700
fixed, place | 4096 | 12.80 / 12.95 = 12.88 | 2.40 / 2.55 = 2.48 | about 7050
free | 4096 | 12.45 / 12.05 = 12.25 | 2.50 / 2.50 = 2.50 | about 62000
(regions 1, 1024 gates, is in the interim report: fixed 17.88 and 8.23, with place 17.28 and 6.48.)

- Four times the gates help fixed+place: Fashion 1.43 points, digits .65, in both seeds.
- They don't help free: Fashion 12.15 -> 12.25, digits 2.63 -> 2.50. Training error is 0.00 there.
- Gap fixed+place to free at 4096: Fashion .35 and .90 by seed; digits -.10 and +.05, so none.

WHAT SPEAKS AGAINST READING MORE INTO IT
- The list has no 4096-gate fixed run WITHOUT place. At 1024 gates and regions 2 place gave nothing, so the improvement here can't be credited to it. Four such runs (2 data sets, 2 seeds) would settle that; I have not run them.
- 4096 gates also used --pick 32 instead of 8, so gates and changes per step grew together.
- Same 2000 tuning images as always, 2 seeds; the Fashion gap of .63 is within the seed differences seen before (up to 1.55), though both seeds point the same way.
- The free 4096 circuits hardly improved after 100 steps: Fashion seed 1 12.10 at 100 steps, 12.45 at 3000; digits seed 1 2.75 and 2.50 (one seed each).

LINES, in the order they finished. Same in every command: "images.py learn --folder ../../images_data --bits 4 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 --single --examples 10000 --steps 3000 --depth 4 --gates 4096 --pick 32". Same in every result: "25 positions", "steps without a change 0 0 0 0 0%". "split per position" dropped.
--version free --regions 2 --images fashion --sharp0 .4 --sharp .4 --seed 1 || tuning 12.45% train 0.00% | split off 99.40% | at work per position 2482, different gates 62056 | per layer 99.0 99.3 99.5 99.6 | 524 bits per window | 714 s
--version fixed --regions 2 --place --images fashion --sharp0 .4 --sharp .4 --seed 1 || tuning 12.80% train 0.97% | split off 0.00% | at work per position 2679, different gates 7041 | per layer 0.0 0.0 0.0 0.0 | 532 bits per window | 1010 s
--version free --regions 2 --images mnist --sharp0 .8 --sharp .8 --seed 1 || tuning 2.50% train 0.00% | split off 91.73% | at work per position 2489, different gates 61872 | per layer 93.7 92.5 92.1 90.1 | 524 bits per window | 1023 s
--version fixed --regions 2 --place --images mnist --sharp0 .8 --sharp .8 --seed 1 || tuning 2.40% train 0.00% | split off 0.00% | at work per position 2814, different gates 7059 | per layer 0.0 0.0 0.0 0.0 | 532 bits per window | 1146 s
--version free --regions 2 --images fashion --sharp0 .4 --sharp .4 --seed 2 || tuning 12.05% train 0.00% | split off 99.42% | at work per position 2489, different gates 62225 | per layer 99.2 99.3 99.5 99.6 | 524 bits per window | 643 s
--version fixed --regions 2 --place --images fashion --sharp0 .4 --sharp .4 --seed 2 || tuning 12.95% train 0.95% | split off 0.00% | at work per position 2655, different gates 7060 | per layer 0.0 0.0 0.0 0.0 | 532 bits per window | 962 s
--version free --regions 2 --images mnist --sharp0 .8 --sharp .8 --seed 2 || tuning 2.50% train 0.00% | split off 91.82% | at work per position 2494, different gates 61975 | per layer 93.7 92.4 92.1 90.3 | 524 bits per window | 954 s
--version fixed --regions 2 --place --images mnist --sharp0 .8 --sharp .8 --seed 2 || tuning 2.55% train 0.00% | split off 0.00% | at work per position 2802, different gates 7063 | per layer 0.0 0.0 0.0 0.0 | 532 bits per window | 1095 s

4 CPUs, 4 jobs, one thread each, 15:47:33 to 16:22:54 UTC. Commit f7fe4a2, images.py sha256 b5d3c151....
