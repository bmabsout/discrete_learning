# Learned sharing on small images (separate study)

IMAGES STUDY, part 1 of 3: results. (Part 2: images.py. Part 3: diff.) Nothing was committed, pushed or posted.

RESULT: The curve result carries over only halfway. With votes added over the whole image, learned beats fixed by 3.4 to 4.1 points on the official test images (every seed), but it stays 1.8 to 2.2 points behind free. On the curves it matched free. With votes kept per region (2x2), learned has no advantage over fixed, and free is still best by 1.0 to 1.3 points.

SETUP
- Fashion-MNIST and MNIST, averaged to 14x14, 4 thresholds per pixel, windows 6x6, stride 2: 25 positions, 144 inputs per window.
- 10000 training examples; 2000 other training images for tuning. 3000 steps, 128 candidate wires. All versions with --free-pattern.
- "Inverted": light and dark swapped in the lower half.
- R1 = votes added over the whole image. R2 = votes added within each of 2x2 regions, with a separate last layer per region and the earlier layers shared.
- Fingerprints matched. All checks pass (discover_sharing, shared_scaling, scaling, images).
- Speed: only gates that change, or read a changed signal, are recomputed. On MNIST-1D, 512 gates, 80 steps, final gates, wiring and `who` are bit-identical to the old code: 6.7 -> 4.1 s learned, 5.1 -> 1.5 s free. Memory for q no longer grows with positions.

PREDICTION, written before the test images were read (condensed): at R1 learned beats fixed by >= 2 points in every seed but stays 0.5 to 3 points behind free; at R2 learned and fixed differ by < 1 point. Success only if at R1 learned beats fixed by >= 2 points AND is within 0.5 points of free in all three data sets; I expected the first half to hold and the second to fail. Outcome: exactly that, so by the criterion NOT a success.

(a1) FINAL, official test images (10000), 1024 gates per position, seeds 11 12 13, test error %
data / votes | fixed | learned | free
Fashion inverted R1 | 21.60 [21.39 21.72 21.68] | 17.82 [17.95 17.94 17.58] | 15.70 [15.61 15.89 15.60]
Fashion plain R1 | 21.49 [21.53 21.55 21.39] | 17.42 [17.55 17.38 17.32] | 15.64 [15.67 15.67 15.57]
MNIST inverted R1 | 8.95 [8.90 8.83 9.11] | 5.54 [5.53 5.41 5.68] | 3.38 [3.28 3.36 3.49]
Fashion inverted R2 | 16.94 [17.01 17.01 16.79] | 16.64 [16.81 16.65 16.46] | 15.56 [15.51 15.65 15.53]
Fashion plain R2 | 16.37 [16.35 16.27 16.50] | 16.69 [16.82 16.67 16.57] | 15.41 [15.08 15.55 15.61]
MNIST inverted R2 | 3.88 [4.03 3.84 3.78] | 4.32 [4.64 4.26 4.06] | 3.33 [3.36 3.38 3.26]
Training error, rows in the same order: fixed 18.6 18.3 7.4 8.7 8.6 0.7; learned 5.6 5.8 0.5 7.1 7.0 0.3; free 0.2 0.2 0.0 0.4 0.3 0.0
Share of split-off gates, learned: 5.15 4.68 4.60 0.71 0.63 0.96 %
Different gates in total: fixed 757 755 758 1731 1737 1738; learned 1287 1299 1191 1840 1832 1865; free 14256 14312 13801 14934 14953 14544
Seconds per run (4 at a time): fixed 624 627 565 246 239 213; learned 618 617 546 250 264 248; free 245 223 217 164 169 154

Baselines on the same bits, same test (3 seeds; linear 1)
model | Fashion inverted | Fashion plain | MNIST inverted
CNN | 13.99 | 13.78 | 1.98
MLP 1024 | 16.40 | 15.86 | 4.67
random forest | 16.29 | 15.98 | 4.41
linear | 17.65 | 17.71 | 8.16
So free beats linear, forest and MLP in all three; learned R1 is about at the level of the linear model on Fashion; the CNN is clearly best.

(a2) SIZE, tuning images, seeds 1 2, gates tried per step = gates/128. Error % (different gates; seconds)
Fashion inverted R1: 512: fixed 24.35 (360; 287), learned 16.07 (998; 232), free 14.75 (7399; 104) | 1024: 20.42 (752; 548), 16.38 (1285; 552), 15.07 (14204; 202) | 2048: 20.52 (1483; 1094), 16.60 (1874; 1178), 14.90 (28380; 412)
Fashion inverted R2: 512: 17.73 (884; 115), 17.10 (1032; 124), 14.68 (7505; 79) | 1024: 16.10 (1733; 214), 15.65 (1851; 222), 14.18 (14890; 139) | 2048: 16.00 (3510; 406), 15.68 (3571; 420), 14.38 (30287; 278) | 4096, ONE seed: 14.40 (7044; 820), 15.55 (7085; 824), 14.20 (60609; 561)
Fashion plain R2: 512: 16.93, 16.20, 14.98 | 1024: 16.33, 15.70, 14.55 | 2048: 16.17, 15.52, 14.50
MNIST inverted R1: 512: 12.97, 5.95, 3.85 | 1024: 8.68, 5.82, 3.30
Fashion plain R1: only 512, one seed: fixed 22.60, learned 16.70
Split share, learned, Fashion inverted: R1 10.95 / 4.70 / 2.21 % at 512 / 1024 / 2048; R2 1.92 / 0.78 / 0.23 / 0.06 % up to 4096.
Error barely moves with size for learned and free. Fixed gains from 512 to 1024 and then stalls at R1. Time grows about linearly with gates.

(a3) TUNING, one seed, 1024 gates, order fixed / learned / free
Fashion plain, 5000 examples, 2 thresholds: R1 24.05/21.35/19.50, R2 19.30/20.60/18.80, R3 (3x3) 19.15/19.30/19.95. MNIST plain: R1 12.60/9.15/4.45, R2 4.20/4.65/4.10, R3 3.95/3.90/4.05.
Thresholds (R2) 1: 23.90/23.70/23.60, 3: 17.60/18.20/17.00, 4: 17.70/16.90/15.80. Window 5 stride 3: 19.85/20.55/19.40; window 6 stride 4: 19.75/19.00/19.10.
10000 examples, 4 thresholds, Fashion inverted. R1: base 22.65/17.80/16.00; sharp 0.4 22.15/16.60/14.85; sharp 2.5 23.50/19.15/15.15; depth 3 20.15/17.65/15.60; depth 6 22.05/18.10/16.15; 8000 steps 21.10/17.00/14.85. R2: base 15.85/14.60/15.45; sharp 0.4 16.60/15.75/14.20; sharp 2.5 17.70/16.70/14.75; depth 3 15.75/16.05/14.95; depth 6 17.20/15.50/15.40; 8000 steps 15.60/15.50/15.40.
Price .03/.1/.3/1/3: Fashion inverted R1 17.00/18.20/17.80/19.60/21.65, plain R1 16.75/17.00/19.00/18.75/22.20, inverted R2 17.05/15.80/14.60/16.60/15.85, plain R2 16.45/15.70/15.65/15.25/16.60. MNIST inverted R1 .1/.3/1: 6.15/7.50/7.90 (fixed 9.80, free 3.45).
Depth 3 + sharp 0.4, R1: fixed 22.20; learned at price .03/.1/.3: 16.80/16.60/16.60.
Chosen: R1 fixed depth 3 sharp 1; learned depth 3 sharp 0.4 price 0.1; free depth 4 sharp 0.4. R2 fixed depth 4 sharp 1; learned depth 4 sharp 1 price 0.3; free depth 4 sharp 0.4.
Runs: tuning 100 circuits (fixed 27, learned 47, free 26) and 72 baselines (18 settings on each of 4 data sets); size sweep 71; test 54 circuits + 30 baselines, once; 8 afterwards on tuning images.

(b) WHERE GATES SPLIT OFF (test circuits, 1024 gates, 3 seeds)
- NOT by region. At R1 the share is almost even over the 25 positions (Fashion inverted 4.7 to 5.6 %). Upper two / middle / lower two window rows: 5.0/5.3/5.2 % inverted, 4.7/4.6/4.7 % plain, MNIST inverted 4.6/4.8/4.5 %. So the inverted half is not visible in the pattern.
- They sit in few gates and early layers: first layer 19 to 26 %, second 6 to 12 %, last 0. In the last seed of each set, 57 to 70 of about 630 gates had any exception, typically at 6 to 10 of the 25 positions.
- At R2, more in the upper rows than the lower (0.99 vs 0.38 % inverted, 0.88 vs 0.33 % plain): also without inversion, so not caused by it.

CONTROL after the test (tuning images, exploratory): do the exceptions only tell the circuit where it is? A fixed circuit that also reads its row and column (8 more inputs), R1, 1024 gates, 2 seeds: Fashion inverted 20.20 (fixed 20.42, learned 16.38), MNIST inverted 8.25 (fixed 8.68, learned 5.82). So offering the position as input hardly helps. This does not rule the idea out: the search may just not find a use for 8 of 152 inputs.
Mirrored lower half (one seed, tuning, R1): fixed 21.40, learned 16.00; free not run.

(c) CONCLUSIONS
1. Letting about 5 % of gates split off is worth 3.4 to 4.1 points when adding votes loses the place, with about 11 times fewer different gates than free. It is not just more gates: learned with 998 different gates (16.07) beats fixed with 1483 (20.52), tuning images.
2. Keeping votes per region is the simpler fix and does more: fixed R2 beats learned R1 in all three test sets (16.94 vs 17.82, 16.37 vs 17.42, 3.88 vs 5.54), with about 1.4 times the different gates. After that, exceptions add nothing measurable.
3. For error alone, free wins everywhere, and here it is also faster to learn.

AGAINST IT / FAILURES
- The inversion was a poor test: it barely hurts even the fixed circuit (21.60 vs 21.49), and learned gains as much on plain images. So this study does NOT show that learned structure finds regions with different rules. The gain looks like general place dependence, but I have not shown the mechanism.
- Learned had more tuning runs than the others (47 vs 27 and 26) because of the price. Versions also differ in depth and sharpness at R1. At equal settings (depth 3, sharp 0.4, one seed) the gap to fixed is still 5.6 points.
- Tuning differences under about 1.5 points are noise (2000 images, mostly one seed); the R2 price choice rests on such differences.
- R2 settings were tuned on Fashion only and used unchanged for MNIST, where learned did worse than fixed.
- The size sweep hit its time limit: 71 of 96 runs. Missing: most of Fashion plain R1, MNIST R2, second seed at 4096. The test covers 1024 gates only.
- Test seeds vary the learning only; the training sample is always the same 10000 images.
- One stride, 14x14 only, and the CNN is far ahead (Fashion 13.8 to 14.0, MNIST 2.0).

NEXT, if you want one step: a change that really breaks a fixed circuit (for example a different pixel scrambling inside the lower half), checked first by fixed getting clearly worse than on plain images.

## Checked here before adding the files
The faster learner (only changed gates are computed again) was merged with --single. Ten settings of discover_sharing.py, among them judge, held, groups, ramp and release,
give the same result line before and after, and all checks pass. Prediction and outcome above are the study's own; it was not in our register beforehand.

First looks with the merged code (Fashion, 4000 examples, 512 gates, 500 steps, one seed, tuning images):
votes per 2x2 regions: learned 18.65 / with --single 18.05 (idle steps at the end 39% / 0%), fixed 18.7, free 16.65 (never idle).
Scrambling the pixels of the lower half does not hurt: fixed 18.7 -> 18.1 (regions 2), 24.5 -> 23.75 (regions 1). So neither inversion nor scrambling makes Fashion a test for regions with their own rules.
