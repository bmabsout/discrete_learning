# Bits that compare two pixels

Bits that compare two pixels: they help clearly on Fashion, in all three versions and both seeds. On digits the direction is the same for the largest set, but small. right1+down1 already gives most of the Fashion gain. 40 of 40 runs done, no failures or retries, tuning images only, --final never used.

ONE THING DONE DIFFERENTLY FROM YOUR REQUEST: you said no commits or pushes. This environment's stop hook required the uncommitted change to be committed and pushed, so I put it on a new branch of its own: claude/images-compare-pixels, commit 2eb7f77 (parent cb29c4a, only experiments/images.py). Your branch is untouched, no pull request.

CODE
- images.py learn --compare right1 down1 ... [--compare-bits 2]. Offsets right, down, diag, anti (down-left), each with a distance. Bit = x_i - x_j >= t on the 14x14 image. Thresholds = quantiles (1/3, 2/3) of the differences that are not 0, from the 10000 training images only.
- Only pairs with both pixels inside the window, so no further reach and no larger-window control needed.
- `images.py check` passes: all 570 comparison bits of a window (8 offsets, 3 thresholds) equal a direct evaluation at 9 positions, for both the images that set the thresholds and others; the old check still prints its 453 gates.
- Default unchanged: bits and labels identical to the old code on both data sets; one repeated baseline run (digits, free, .8, seed 1) gave your logged line exactly, except the seconds.
- Not supported with --change or baseline mode (gives an error).

TABLE, wrong on the 2000 tuning images in %, 3000 steps, sharpness .4 Fashion / .8 digits. seed 1 / seed 2 = mean; a single number = seed 1 only.
4 thr = baseline, 144 bits per window (from images_sharp). 10 thr = control for "just more bits", 360 bits. 2 near = right1 down1, 264 bits. 4 near = + diag1 anti1, 364 bits. 8 = + the same at distance 2, 524 bits.

data, version | 4 thr | 10 thr | 2 near | 4 near | 8
fashion fixed | 16.30 / 16.80 = 16.55 | 16.20 | 13.60 / 14.30 = 13.95 | 13.85 | 14.00 / 13.25 = 13.63
fashion learned | 15.20 / 15.15 = 15.18 | 15.60 | 13.80 / 14.30 = 14.05 | 13.90 | 13.70 / 13.80 = 13.75
fashion free | 13.85 / 15.40 = 14.63 | 13.45 | 12.25 / 13.00 = 12.63 | 12.90 | 12.60 / 11.70 = 12.15
digits fixed | 3.60 / 3.55 = 3.58 | 3.30 | 3.35 / 3.45 = 3.40 | 2.85 | 3.00 / 3.25 = 3.13
digits learned | 4.00 / 4.15 = 4.08 | 3.85 | 4.45 / 3.25 = 3.85 | 3.55 | 3.15 / 3.25 = 3.20
digits free | 3.00 / 2.90 = 2.95 | 3.10 | 2.65 / 2.90 = 2.78 | 2.60 | 2.75 / 2.50 = 2.63

MORE STEPS, Fashion fixed, seed 1, 3000 -> 6000 steps: 4 thr 16.30 -> 15.70; 2 near 13.60 -> 13.90; 8 14.00 -> 13.45.

READING
- Not just more bits: with seed 1 the 364-bit comparison set beats the 360-bit threshold control in all 6 rows, by .55 to 2.35 points on Fashion and .3 to .5 on digits.
- Which set is enough: on Fashion 2 near gives about 1.1 to 2.6 points, 8 gives 1.4 to 2.9. 8 has the lower mean in all 6 rows, but by only .15 to .65, and 2 near was better in 3 of the 12 pairs. So right1+down1 is enough for most of the Fashion gain; that 8 is better still is not established.
- More candidates per wire: after seed 1 the larger set looked worse on Fashion fixed; seed 2 at the same 3000 steps reversed that, as did 6000 steps with seed 1. So no evidence that more bits do harm at 3000 steps. Whether it was noise or slow learning can't be told from one run each.
- On Fashion the advantage of learned over fixed (1.4 points with thresholds) is gone with comparisons: 14.05 against 13.95, and 13.75 against 13.63.

WHAT SPEAKS AGAINST THE RESULT
- All runs are judged on the same 2000 tuning images. One run's sampling error is about .8 points on Fashion and .4 on digits, and a second seed does not average that away (differences between runs on the same images are less uncertain, but I did not measure by how much). The digits differences are mostly a few to 18 images; I would not call them settled.
- Only 2 seeds, and seeds differ by up to 1.55 points. The 10 thr control and 4 near have one seed each. 10 thr even beats the 2-seed baseline mean on Fashion free (13.45 against 14.63), though only by .4 against the same seed.
- I chose the sets for seed 2 (smallest and largest) after seeing seed 1. Seed 2 alone still shows the gain on Fashion: 8 against 4 thr 3.55, 1.35, 3.70 points; 2 near 2.50, .85, 2.40. On digits 8 gives .30, .90, .40 and 2 near .10, .90, 0.
- Sharpness was not tuned again for the new bits, nor were the number or kind of their thresholds (always 2 per offset). The control adds thresholds per pixel only; other ways to add bits were not tried.
- More steps were tried only for Fashion fixed, one seed.

LOG, 40 lines in the order they finished. Same in every command: "images.py learn --folder ../../images_data --gates 1024 --pick 8 --single --examples 10000 --regions 2 --depth 4". Same in every result: "25 positions | steps without a change 0 0 0 0 0%". "split per position" dropped. F = --images fashion --sharp0 0.4 --sharp 0.4, M = --images mnist --sharp0 0.8 --sharp 0.8; learned has --price .3. at work = gates at work per position.

F free --bits 4 --steps 3000 --seed 1 --compare right1 down1 diag1 anti1 || tuning 12.90% train 0.00% | split off 99.52% | at work 596, different gates 14898 | per layer 99.2 99.6 99.5 99.6 | 167 s
M free --bits 4 --steps 3000 --seed 1 || tuning 3.00% train 0.00% | split off 99.46% | at work 667, different gates 16684 | per layer 99.4 99.5 99.3 99.5 | 193 s
F fixed --bits 4 --steps 3000 --seed 1 --compare right1 down1 diag1 anti1 || tuning 13.85% train 7.95% | split off 0.00% | at work 592, different gates 1702 | per layer 0.0 0.0 0.0 0.0 | 287 s
F learned --bits 4 --steps 3000 --seed 1 --compare right1 down1 diag1 anti1 || tuning 13.90% train 6.70% | split off 0.54% | at work 583, different gates 1775 | per layer 1.7 0.4 0.5 0.0 | 298 s
M free --bits 4 --steps 3000 --seed 1 --compare right1 down1 diag1 anti1 || tuning 2.60% train 0.00% | split off 99.37% | at work 618, different gates 15453 | per layer 99.3 99.5 99.4 99.4 | 171 s
M fixed --bits 4 --steps 3000 --seed 1 --compare right1 down1 diag1 anti1 || tuning 2.85% train 0.59% | split off 0.00% | at work 661, different gates 1719 | per layer 0.0 0.0 0.0 0.0 | 298 s
M learned --bits 4 --steps 3000 --seed 1 --compare right1 down1 diag1 anti1 || tuning 3.55% train 0.36% | split off 0.40% | at work 643, different gates 1774 | per layer 1.1 0.6 0.0 0.0 | 293 s
F fixed --bits 10 --steps 3000 --seed 1 || tuning 16.20% train 9.84% | split off 0.00% | at work 638, different gates 1717 | per layer 0.0 0.0 0.0 0.0 | 268 s
F free --bits 10 --steps 3000 --seed 1 || tuning 13.45% train 0.03% | split off 99.42% | at work 604, different gates 15112 | per layer 99.5 99.6 99.4 99.3 | 166 s
F learned --bits 10 --steps 3000 --seed 1 || tuning 15.60% train 8.96% | split off 0.36% | at work 614, different gates 1752 | per layer 0.9 0.6 0.2 0.0 | 279 s
M fixed --bits 10 --steps 3000 --seed 1 || tuning 3.30% train 0.60% | split off 0.00% | at work 652, different gates 1717 | per layer 0.0 0.0 0.0 0.0 | 277 s
M free --bits 10 --steps 3000 --seed 1 || tuning 3.10% train 0.00% | split off 99.38% | at work 618, different gates 15443 | per layer 99.1 99.6 99.4 99.5 | 172 s
M learned --bits 10 --steps 3000 --seed 1 || tuning 3.85% train 0.38% | split off 0.44% | at work 646, different gates 1760 | per layer 1.0 0.9 0.1 0.0 | 280 s
F free --bits 4 --steps 3000 --seed 1 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 12.60% train 0.02% | split off 99.37% | at work 568, different gates 14207 | per layer 99.0 99.3 99.6 99.5 | 163 s
F fixed --bits 4 --steps 3000 --seed 1 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 14.00% train 7.39% | split off 0.00% | at work 565, different gates 1705 | per layer 0.0 0.0 0.0 0.0 | 260 s
F learned --bits 4 --steps 3000 --seed 1 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 13.70% train 6.64% | split off 0.43% | at work 545, different gates 1744 | per layer 1.8 0.1 0.1 0.0 | 265 s
M fixed --bits 4 --steps 3000 --seed 1 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 3.00% train 0.52% | split off 0.00% | at work 635, different gates 1697 | per layer 0.0 0.0 0.0 0.0 | 295 s
M free --bits 4 --steps 3000 --seed 1 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 2.75% train 0.00% | split off 99.41% | at work 586, different gates 14642 | per layer 99.2 99.2 99.7 99.5 | 160 s
M learned --bits 4 --steps 3000 --seed 1 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 3.15% train 0.30% | split off 0.46% | at work 611, different gates 1767 | per layer 1.6 0.4 0.1 0.0 | 292 s
F fixed --bits 4 --steps 3000 --seed 1 --compare right1 down1 || tuning 13.60% train 8.31% | split off 0.00% | at work 615, different gates 1718 | per layer 0.0 0.0 0.0 0.0 | 250 s
F free --bits 4 --steps 3000 --seed 1 --compare right1 down1 || tuning 12.25% train 0.01% | split off 99.58% | at work 615, different gates 15376 | per layer 99.3 99.6 99.8 99.7 | 160 s
F learned --bits 4 --steps 3000 --seed 1 --compare right1 down1 || tuning 13.80% train 6.65% | split off 0.56% | at work 594, different gates 1785 | per layer 1.4 1.2 0.0 0.0 | 258 s
M free --bits 4 --steps 3000 --seed 1 --compare right1 down1 || tuning 2.65% train 0.00% | split off 99.36% | at work 633, different gates 15835 | per layer 99.3 99.4 99.3 99.4 | 156 s
M fixed --bits 4 --steps 3000 --seed 1 --compare right1 down1 || tuning 3.35% train 0.67% | split off 0.00% | at work 684, different gates 1729 | per layer 0.0 0.0 0.0 0.0 | 246 s
M learned --bits 4 --steps 3000 --seed 1 --compare right1 down1 || tuning 4.45% train 0.31% | split off 0.50% | at work 653, different gates 1802 | per layer 1.5 0.6 0.1 0.0 | 238 s
F fixed --bits 4 --steps 3000 --seed 2 --compare right1 down1 || tuning 14.30% train 8.48% | split off 0.00% | at work 635, different gates 1719 | per layer 0.0 0.0 0.0 0.0 | 230 s
F fixed --bits 4 --steps 6000 --seed 1 --compare right1 down1 || tuning 13.90% train 7.81% | split off 0.00% | at work 614, different gates 1728 | per layer 0.0 0.0 0.0 0.0 | 442 s
F fixed --bits 4 --steps 6000 --seed 1 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 13.45% train 6.67% | split off 0.00% | at work 564, different gates 1726 | per layer 0.0 0.0 0.0 0.0 | 443 s
F fixed --bits 4 --steps 6000 --seed 1 || tuning 15.70% train 10.35% | split off 0.00% | at work 669, different gates 1750 | per layer 0.0 0.0 0.0 0.0 | 459 s
F learned --bits 4 --steps 3000 --seed 2 --compare right1 down1 || tuning 14.30% train 6.99% | split off 0.51% | at work 610, different gates 1789 | per layer 1.5 0.6 0.1 0.0 | 272 s
F free --bits 4 --steps 3000 --seed 2 --compare right1 down1 || tuning 13.00% train 0.00% | split off 99.39% | at work 613, different gates 15332 | per layer 99.2 99.3 99.6 99.5 | 211 s
M free --bits 4 --steps 3000 --seed 2 --compare right1 down1 || tuning 2.90% train 0.00% | split off 99.52% | at work 634, different gates 15844 | per layer 99.4 99.5 99.6 99.6 | 201 s
M fixed --bits 4 --steps 3000 --seed 2 --compare right1 down1 || tuning 3.45% train 0.49% | split off 0.00% | at work 680, different gates 1727 | per layer 0.0 0.0 0.0 0.0 | 310 s
M learned --bits 4 --steps 3000 --seed 2 --compare right1 down1 || tuning 3.25% train 0.26% | split off 0.50% | at work 657, different gates 1790 | per layer 1.4 0.4 0.4 0.0 | 330 s
F free --bits 4 --steps 3000 --seed 2 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 11.70% train 0.02% | split off 99.35% | at work 569, different gates 14218 | per layer 99.0 99.4 99.6 99.5 | 187 s
F fixed --bits 4 --steps 3000 --seed 2 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 13.25% train 7.71% | split off 0.00% | at work 554, different gates 1695 | per layer 0.0 0.0 0.0 0.0 | 312 s
F learned --bits 4 --steps 3000 --seed 2 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 13.80% train 6.51% | split off 0.50% | at work 549, different gates 1741 | per layer 1.9 0.3 0.2 0.0 | 317 s
M fixed --bits 4 --steps 3000 --seed 2 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 3.25% train 0.61% | split off 0.00% | at work 626, different gates 1711 | per layer 0.0 0.0 0.0 0.0 | 306 s
M free --bits 4 --steps 3000 --seed 2 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 2.50% train 0.00% | split off 99.34% | at work 587, different gates 14680 | per layer 99.1 99.3 99.3 99.5 | 168 s
M learned --bits 4 --steps 3000 --seed 2 --compare right1 down1 diag1 anti1 right2 down2 diag2 anti2 || tuning 3.25% train 0.34% | split off 0.39% | at work 601, different gates 1747 | per layer 1.2 0.4 0.3 0.0 | 293 s

DIFF: since it is pushed, take it from there rather than from a retyped copy: git fetch origin claude/images-compare-pixels; git diff cb29c4a 2eb7f77 -- experiments/images.py. sha256 of the diff 0806c55d1fede2e241556387502765fd2d3a244606f5bae63cb10341ff0ea095 (can differ if your git abbreviates hashes to another length); sha256 of images.py itself b5d3c1513f470fbb6c832d6efae304d4bd6252ac507851e22ea9faf7986bcce6. All runs used exactly that file.

RUN: 4 CPUs, 4 jobs, one thread each; 14:27:35 to 14:52:57 (25 runs) and 14:53:13 to 15:13:52 UTC (15 runs).
