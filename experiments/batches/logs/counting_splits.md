# Counting gates that learn where to split (data 7)

COUNTING GATES THAT LEARN WHERE TO SPLIT: done. 34 of 34 full-length runs finished, none failed. Tuning data 7 only.

RESULT. On half-mirrored curves the learned splits work: 36.2 -> 16.8 percent wrong with only 5 of 832 gates split (price 0.3), mostly along the border between the regions. Ordinary curves stay fully shared at price 0.3 (0 gates split, 4.85, same as fixed). Shuffled curves do NOT give up sharing at 0.3. Main reservation: a released control with full batches gets 16.9 on half mirrored, so there the learned splits match late freedom rather than beat it.

1. MAIN TABLE. Percent wrong on test, mean (seed 1, seed 2) / train mean. 4000 examples, batches of 1000, 4000 steps, --single --wires 4 --layers 512:8:1 --votes 32.

| setting | ordinary | half mirrored | shuffled |
|---|---|---|---|
| fixed | 4.85 (4.8, 4.9) / 2.9 | 36.15 (35.9, 36.4) / 27.2 | 58.80 (57.9, 59.7) / 52.8 |
| learned, price 0.3 | 4.85 (4.8, 4.9) / 2.9 | 16.80 (16.1, 17.5) / 11.8 | 57.60 (58.7, 56.5) / 49.5 |
| learned, price 0.03 | 5.90 (5.9, 5.9) / 2.5 | 15.45 (16.2, 14.7) / 8.4 | 53.60 (54.0, 53.2) / 41.6 |
| released at 75% | 38.75 (38.9, 38.6) / 4.3 | 36.85 (37.2, 36.5) / 2.3 | 56.30 (56.7, 55.9) / 12.2 |
| free from the start | 42.30 (44.0, 40.6) / 4.0 | 41.20 (41.6, 40.8) / 3.9 | 57.15 (57.7, 56.6) / 11.5 |
| your two-input gates, learned | 8.75 | 20.7 | 48.35 |
| your two-input gates, other | 8.70 fixed | 19.05 released | 37.05 free |

Copies at work that use the common version, and gates split (of 832), seeds 1 / 2:
- price 0.3: ordinary 100%, 0 / 0 gates; half mirrored 99.6%, 5 / 5; shuffled 99.4%, 10 / 8
- price 0.03: ordinary 90.2 / 90.8%, 124 / 113; half mirrored 69.3 / 68.3%, 359 / 364; shuffled 57.8 / 60.5%, 497 / 489
Description nats, seeds 1 / 2, price 0.3: half mirrored 371 / 408, shuffled 570 / 470. Price 0.03: ordinary 5138 / 4830, half mirrored 20347 / 20166, shuffled 31281 / 29980.

2. CONTROLS
- Released at 75% with batches of all 4000 (seed 1 only): half mirrored 16.9 (batches of 1000: 37.2), ordinary 12.3 (38.9). So most of the failure of the released rows above is small batches, not freedom as such: a free copy chooses on 1000 cases, a shared gate on 33000. Those rows are not a fair comparison.
- Price 0.03 without the second-batch test, half mirrored: 21.9 / 24.9 instead of 16.2 / 14.7, about 700 gates split instead of 360.
- Fixed, but with one more input bit saying whether a place is in the second half: half mirrored 14.1 / 15.1, ordinary 4.5 (seed 1). This gives the region away. The learned splits (16.8) recover most of that gain but not all.

3. INSIDE
Half mirrored, price 0.3: all split gates are in the first layer, and few gates do the work. Each digit is the version at one of the 33 positions; windows 13-19 straddle the border.
  seed 1, gate 202 (90 vote wires) 111111111111111130332222222222222
          gate 180 (38)           222222222220000003331111111111100
          gate 89  (15)           000000000000000000111111111111111
          gate 78  (15)           000000000000000001111111111111010
  seed 2, gate 313 (62)           222222222222200000001111111111111
          gate 148 (44)           000000000000002222221111111111122
          gate 111 (62)           222022202222200000331111111120000
Undoing one split raises the error from 16.1 to 27.7 (gate 202) or 23.9 (180); undoing all gives 46.5 (seed 1) and 42.7 (seed 2). My reading: they act as region signals. Several are on at clearly different rates in the two halves (gate 180: about 0.7 against 0.1), and many votes read them. None is a pure place detector (always on in one part, always off in another).
Share of all version changes at the 8 of 32 neighbour pairs 12-20, against the same versions shuffled over positions (0.25):
- half mirrored 0.3: 0.63 / 0.33 (sd 0.03). Clear in seed 1, weaker in seed 2, where gates 111, 328 and 452 also change elsewhere.
- half mirrored 0.03: 0.266 / 0.270 (sd 0.004). Barely above chance: most of those splits have nothing to do with the border.
- ordinary 0.03: 0.236 / 0.241. Shuffled 0.3: 0.254 / 0.250; 0.03: 0.250 / 0.252.
Your three questions: (a) border: yes for the important gates at 0.3, hardly at 0.03. (b) ordinary stays shared: yes at 0.3; at 0.03 no, 9-10% of copies split and it costs 1 point. (c) shuffled gives up sharing: no at 0.3, partly at 0.03 (about 40% of copies split).

4. HOW IT WORKS
- A gate has a common version and up to 3 exceptions, whole gates with their own wires, turns and threshold at a subset of positions. For every wire swap and threshold move the exact gains per position are sorted, so the best subset of each size is found for all candidates of a step. Other moves: change the common version (exceptions that share that wire follow), change an exception, move positions to a version that exists.
- Description of an exception: ln 832 for the gate + ln 33 + ln C(33, n) for the positions + for every wire, turn or threshold that differs its place and new value + an end mark. This is NOT the code of discover_sharing.py (one full gate per position), so 0.3 does not mean the same price there. The common version is free, as with --free-pattern.
- Batches: price * batch / examples keeps the objective at total loss + price * nats. A move that changes the description or the positions is chosen on the step's batch, then must beat both no change and the best plain change on a second, disjoint batch. That second batch is still training data.
- Checks pass: circuit against the definition, description by hand on a small case, 450 gains against real changes one position at a time, no better subset found by trying all of them on small gates. Price off, or 1e9: identical to the old code (small random case bit for bit; printed results on real data at 800 steps). Fixed ordinary gives 4.8 / 4.9 as in your log.

5. SETTINGS TRIED: prices 0.3, 0.1, 0.03, 0.01, 0. In all 4 pilots (800 steps), 21 short runs (1000 examples, batch 500, 1200 steps, seed 1), 34 full runs, 8 runs to look inside (5 repeat earlier circuits, 3 have the region bit). The price 0.03 was chosen on test error of the tuning data. Versions per gate, the edit code and the second-batch rule were set once and not tuned.
Short runs, test error at fixed / 0.1 / 0.03 / 0.01 / 0 / released / free: ordinary 8.6 / 8.6 / 8.6 / 8.6 / 15.1 / 41.3 / 57.2; half mirrored 47.9 / 33.2 / 27.7 / 29.2 / 37.0 / 50.0 / 56.5; shuffled 61.1 / 61.1 / 59.9 / 58.4 / 59.1 / 61.0 / 65.2.

6. WHAT SPEAKS AGAINST IT
- No single price does everything: 0.3 keeps ordinary curves whole but shares on shuffled ones; 0.03 is better on the other two and loses a point on ordinary ones.
- The full-batch released control (16.9, one seed) equals the learned result on half mirrored. The learned one is better on ordinary curves (4.85 against 12.3) and uses far fewer distinct gates. Shuffled was not run with full batches.
- Shuffled is far worse than your two-input gates (53.6 at best against 37.05). Windows of 8 instead of 16 may be a reason, untested; so windows, gates and batches all differ in the comparison with your numbers.
- Two seeds, tuning data, prices chosen there. 16.8 against 15.45 is within what seeds do.
- Half mirrored is built with exactly one border, which suits a few region signals.
- A visited gate makes only its single best move per step, so split gates learn more slowly. Learned runs take about 1.6 to 2.5 times as long as fixed ones (430-683 s against 240-336 s).

NEXT, if you want it: released and free with full batches at 2 seeds on all three curves, and shuffled with windows of 16. Those two decide the main reservations.

7. FILES. Only experiments/counting.py changed (+415 -28 against 74dca0c; the working tree equals commit 72dcd39, nothing pushed since). Instead of retyping a 32 KB diff by hand, which could introduce errors, I point to that commit: git diff 74dca0c 72dcd39. If you want it as text anyway, say so and I send it in parts.
sha256
- output of that git diff: 3fc02a09fe52c9cf0827eef574e90eb5ac3785d2ec59be27b10ea74f3e0f9b4d
- experiments/counting.py: 92fbf8a43a2d74a7f084e69b7f0d4e9652e1726c4e17ae4ceff073cfee0e8266
- full.log (34 lines): 9c3ac52bceed22231e4db91201002bc5ee4f73f2e739a7302c427813e2f3b829
- short.log (21 lines): a896c9892cf972436410611f7f372ac9f959be8ddb3024ee065f10f3850cc9df
The logs, the saved versions and the script for part 3 (inside.py, not in the repository) are only in this container; I can send any of them as text.
