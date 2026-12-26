# Our circuits and the baselines on the same 320 old bits

STEP 1 IS DONE: your circuits on my 320 old bits. All 24 runs of batches/same_bits.txt finished ("left: 0").

**Result: at 4000 examples your circuits beat the relaxed gate network on ordinary and half-mirrored curves, with fewer gates. On shuffled curves the relaxed network wins by about 2 points. The CNN beats your circuits on all three kinds; on shuffled curves the forest beats everything.**

Test error in %, mean of 6 runs (data 50 and 53, seeds 1 to 3). My rows are the final tests I reported earlier.

| learner, same bits | ordinary | half-mirrored | shuffled |
|---|---|---|---|
| your circuits, --price .3 --together | **15.8** | **26.0** | 62.1 |
| your circuits, --price 0 | not run | not run | 55.3 |
| relaxed gate network, made discrete | 23.7 | 31.5 | 53.4 |
| the same before it is made discrete | 22.5 | 30.3 | 53.0 |
| CNN | 11.0 | 16.1 | 51.6 |
| forest | 32.1 | 32.8 | 32.3 |

Your circuits per data seed (mean ± standard deviation over 3 seeds):

| | data 50 | data 53 | training error |
|---|---|---|---|
| ordinary, price .3 | 16.0 ± 0.4 | 15.7 ± 0.6 | 7.3 |
| half-mirrored, price .3 | 26.2 ± 1.1 | 25.7 ± 0.5 | 13.1 |
| shuffled, price .3 | 62.4 ± 0.1 | 61.8 ± 0.6 | 27.7 |
| shuffled, price 0 | 55.7 ± 0.4 | 55.0 ± 0.5 | 0.0 |

On ordinary and half-mirrored curves, every run of yours is better than every run of the relaxed network (worst of yours 16.4 and 27.5; best of the relaxed network 22.6 and 29.9). On shuffled curves the runs overlap a little (yours 54.6 to 55.9, relaxed 51.65 to 54.9).

Single runs, seeds 1, 2, 3:
- ordinary: data 50: 16.4 15.9 15.7; data 53: 16.1 15.0 16.0
- half-mirrored: data 50: 27.5 25.8 25.4; data 53: 26.2 25.2 25.7
- shuffled, price .3: data 50: 62.4 62.3 62.4; data 53: 62.5 61.3 61.6
- shuffled, price 0: data 50: 55.2 55.9 55.9; data 53: 54.6 55.5 54.8

SIZES (means). "In use" means a vote depends on the gate. "Both inputs" means the gate also really needs both of its inputs. "Distinct" counts a gate shared between positions once.

| circuit | places built | in use: places | in use: distinct | both inputs: places | both inputs: distinct |
|---|---|---|---|---|---|
| yours, ordinary, price .3 | 67,584 | 53,025 | 1,622 | 51,772 | 1,584 |
| yours, half-mirrored, price .3 | 67,584 | 50,448 | 1,663 | 48,402 | 1,598 |
| yours, shuffled, price .3 | 67,584 | 53,144 | 1,815 | 51,564 | 1,766 |
| yours, shuffled, price 0 | 67,584 | 51,194 | 51,183 | 50,604 | 50,594 |
| relaxed, ordinary | 165,600 | 104,601 | about 17,600* | 62,055 | not logged |
| relaxed, half-mirrored | 165,600 | 100,476 | about 16,800* | 47,449 | not logged |
| relaxed, shuffled | 96,000 | 73,795 | 73,795 | 23,544 | 23,544 |

*The old log left the OR gates out of the distinct count, so these two are slightly too low. Step 2 counts them.

In distinct gates your circuits are about 10 times smaller. In places that need both inputs they are only slightly smaller on ordinary curves and about equal on half-mirrored ones.

WHAT SPEAKS AGAINST THIS COMPARISON
- Against you: your learner was not tuned on these bits (its settings come from the new ones), while mine were.
- Against me: the relaxed network was tuned by a limited search, and its size was my choice. I have no relaxed network of your size on these bits; the small one I tested (25,200 places) got 34.8 on ordinary curves. Step 2 includes your size.
- Only two data seeds, so the ± values show differences between runs, not how much results vary between data sets.
- For shuffled curves you have two settings. 55.3 is the better one, but I know that only from the test. Choose price 0 because of data 7 or because of your theory, not because of this table.
- On shuffled curves neither gate learner is good: the forest's 32.3 is far ahead of both.

ONE CHANGE TO YOUR CODE: I ran a copy of 778392b in which discover_sharing.py also prints the sizes at the end of each line. The learner is unchanged and its `check` passes. I will send that small change with the code at the end. The runs took 5 to 16 minutes each, 4 at a time.

STEP 2 is running now: tuning on data 7 only, with your new bits. One addition I plan: your logs have your learner on the new bits for data 50, seeds 1 and 2 only (3.8, 3.8 ordinary; 11.8, 12.3 half-mirrored). For a fair table I will run it on data 50 and 53 with seeds 1 to 3, both kinds, 12 runs with sizes. That uses no other data seeds.

Nothing was committed, pushed or posted.

> **Correction (26 Dec):** on half-mirrored curves a larger relaxed network, trained with sharpening, now has a lower error than the circuits (10.51 against 11.65 %) with about 12 times the gates in use. See relaxed_2048.txt.
