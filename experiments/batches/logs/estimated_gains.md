# Why estimated gains fail with several shared layers

# Report: why estimated gains fail with several shared layers, and what fixes it

**Result.** The estimates fail because the effects of a gate's copies are added up one by one, while the loss of an example saturates when many copies change it together. Testing gate by gate gives 40 to 65% more steps in the same time in stacked.py and helps short runs. **At full length no remedy lowers the test error reliably, and depth still does not help.** The deeper layouts end at 4.9 to 5.8%. One shared layer in counting.py ends at 4.2 to 5.1%.

Everything is on tuning data 7, with 4000 training and 2000 test examples. At 5% error the sampling error of one test result is about 0.5 points.

## 1. Measurement
stacked.py --single, 2500 steps, 1 seed per layout, 128 candidates, up to 14 gates per layer at each point of the run.
- never = `512:8:1 512:1:1 512:1:1` (copies never meet in a gate)
- once = `256:5:1 256:1:1 256:4:1 256:1:1 256:1:1`
- every = 4 x `256:3:1`

| progress | real gain of the best estimate <= 0 (never / once / every) | gates with no candidate of positive estimate |
|---|---|---|
| 10% | 0 / 6 / 6% | 34 / 42 / 31% |
| 30% | 14 / 19 / 24% | 62 / 56 / 51% |
| 50% | 48 / 38 / 44% | 59 / 62 / 61% |
| 70% | 64 / 62 / 56% | 50 / 50 / 61% |
| 90% | 77 / 67 / 58% | 61 / 57 / 66% |
| 100% | 79 / 65 / 72% | 66 / 73 / 64% |

The failure shares count only gates that have a candidate.

**Cause: overshoot in the softmax, not copies meeting in gates.** If I add up the vote changes of the copies and apply the softmax once, the sign agrees with the real gain in every group, except for 3% of cases in one group (every, 30%).

Failures from 70% of the run on, by the mean number of copies that change per touched example:

| copies | never | once | every |
|---|---|---|---|
| up to 1.2 | 0% | 0% | 0% |
| 1.2-2 | 30% | 18% | 14% |
| 2-4 | 43% | 47% | 50% |
| 4-8 | 78% | 72% | 67% |
| over 8 | 97% | 98% | 90% |

- **By layer (late):** never 53/58/73/89%, once 23/29/60/86/67/88%, every 42/17/67/60/76%. The voting layer is worst in all three.
- **Share of positions that change:** 85-100% almost everywhere, so it explains little. The number of copies per example does.
- **Position count:** not separated. It is 33-36 in the first two layouts, and I did not vary it on its own.
- **Would the 2nd to 10th candidate have worked?** In 4-27% of the late failures. Up to the 32nd: 4-29%. A candidate that changes at most half (a quarter, ...) of the cases: 14-44%.

Late share of gates with a candidate where a rule finds a real gain:

| rule | never | once | every |
|---|---|---|---|
| best estimate | 28% | 36% | 38% |
| first of 10 that helps | 41% | 42% | 47% |
| first of 32 | 45% | 42% | 49% |
| fewer changed cases | 54% | 54% | 58% |
| estimate / changed cases | 49% | 49% | 55% |

These late figures rest on 19-42 gates per layout.

## 2. Remedies at equal time
420 s of processor time, seed 1. Cells: test / train / steps.

| way | stacked, `256:5:1` layout | counting, `512:5:1 512:4:1` |
|---|---|---|
| present `--single` | 7.6 / 3.7 / 930 | 5.9 / 2.8 / 2199 |
| `first --tries 1` (only the gate-by-gate test) | 5.2 / 1.0 / 1454 | 5.8 / 2.7 / 1754 |
| `first --tries 10` (a) | 4.9 / 0.6 / 1471 | 6.0 / 2.9 / 1878 |
| `best --tries 10` (b) | 5.8 / 0.6 / 1406 | 6.8 / 2.6 / 1670 |
| `votes --tries 32` (d) | 7.6 / 1.8 / 797 | 7.0 / 3.1 / 1045 |
| `small --tries 6` (c), first version | 5.8 / 1.1 / 851 | 10.0 / 4.9 / 1020 |
| `small --tries 6`, faster version | 5.7 / 0.6 / 1089 | 8.7 / 4.0 / 1212 |

Stacked over seeds 1-3, mean test / train: `first 1` 5.4 / 1.2, `first 10` 5.4 / 0.8, `small` 5.5 / 0.9. So most of the gain comes from the gate-by-gate test; the choice of candidate lowers only the training error. The penalty (estimate / changed cases) was only measured, not trained with. I took `first --tries 10` to full length.

## 3. Full length
Baselines: 5000 steps (stacked) and 10000 (counting). The other runs got the mean run time of the two baselines of their layout (wall time; as processor time it is nearly the same, one thread per run). Cells: seeds 1 / 2.

Test error:

| layout | `--single` | `first --tries 1` | `first --tries 10` |
|---|---|---|---|
| stacked `256:5:1 256:1:1 256:4:1 256:1:1 256:1:1` | 5.5 / 5.5 | 5.4 / 5.5 | 5.4 / 5.8 |
| stacked `512:8:1 512:1:1 512:1:1` | 5.5 / 5.8 | 5.8 / 4.9 | 5.2 / 5.3 |
| counting `512:8:1`, 32 votes | 4.3 / 5.1 | not run | 4.2 / 4.6 |
| counting `512:5:1 512:4:1`, 64 votes | 4.5 / 4.8 | not run | 5.1 / 5.5 |

Training error and steps:

| layout | `--single` | `first --tries 1` | `first --tries 10` | seconds |
|---|---|---|---|---|
| stacked `256:5:1` ... | 0.0 / 0.0, 5000 | 0.0 / 0.0, 7210 / 7127 | 0.0 / 0.0, 7578 / 7627 | 1992 |
| stacked `512:8:1` ... | 0.1 / 0.1, 5000 | 0.0 / 0.1, 7720 / 7686 | 0.0 / 0.0, 8241 / 8381 | 2224 |
| counting `512:8:1` | 2.6 / 2.5, 10000 | not run | 2.4 / 2.3, 10007 / 9806 | 1650 |
| counting `512:5:1 512:4:1` | 2.3 / 2.1, 10000 | not run | 1.8 / 1.9, 9626 / 9512 | 2593 |

**Does depth help once steps work? No, not here.**
- In counting.py, two layers against one is 4.65 against 4.7% with `--single`, and 5.3 against 4.4% with the remedy. The two-layer circuit has twice the gates and 1.6 times the time.
- The stacked layouts reach about 0% training error even with `--single`. What limits them at full length is generalization, not failed steps.
- With the remedy the training error is lower or equal in every run, but the test error follows in only two of four layouts.
- Idle steps in the last fifth: stacked 50-53% with `--single`, 66-76% with the gate-by-gate ways, which run more steps and end at a lower training error. counting.py has 0-1%, so there was no idling to cure.

## 4. Your question: what does the exact loss from summed vote changes cost?
Median milliseconds on one thread, 4000 examples, only gates with a real candidate; range over the layers of the two stacked layouts:

| part | ms |
|---|---|
| per gate: effects of all copies | 1.8-3.9 |
| per gate: the same, also storing the vote changes | 1.3-3.5 (a different kernel, not slower) |
| per gate: estimates of 128 wires | 3.0-3.8 |
| per candidate: which cases change | 0.06-0.10 |
| per candidate: add up the vote changes | 0.21-0.28 |
| per candidate: loss | 0.27-0.31 |
| per candidate: follow all copies for real | 0.05-0.50; 0.72 and 1.36 in layers 2 and 1 of the `256:5:1` layout |

- **Cost:** about 0.6 ms per candidate, so about 6 ms for the best 10. That is roughly as much as all other scoring of the gate. Not included: about 2.6 MB per gate for the stored vote changes.
- **Best 10 only:** yes, `--way votes --tries 10` does exactly that. I did not train with it, only with 32.
- **Little to gain:** the real test (which cases change + follow + loss) costs 0.4-1.7 ms and is exact even if copies meet. It is as cheap or cheaper in most layers; adding votes only wins in the two lowest layers of the `256:5:1` layout. In the measurement the best of 10 by summed votes was also the best of 10 by real loss, and in most late failures none of the 10 helps.
- **What could still pay:** using the exact loss, or a second-order term, to score all 128 wires, not just the best 10. Not tried.

## 5. How much was tried, and what speaks against the result
- **Runs:** 3 measurement runs, 20 pilots (the present way plus 5 ways on 2 layouts, a faster version of `small`, more seeds) and 20 full-length runs. None failed. I did not tune `--tries`, pick, votes or the schedule.
- **Only 2 seeds** at full length. Seeds of the same setting differ by up to 0.9 points, as much as any difference between ways. "No reliable gain" does not mean "no effect".
- **The remedy was chosen from the pilots**, on the same tuning data and partly the same seeds.
- **Time:** a baseline is fixed in steps, the others in time, and the load of the machine changes the step count (seeds 2 and 3 of the pilot ran in a later batch).
- **stacked.py against counting.py** also differ in gate type, votes, batch and pick, so only the comparison within counting.py speaks about depth, and even that changes votes and gate count too.
- **Idle steps in discover_sharing:** it picks 32 gates per step, stacked.py only 8. That alone may explain much of the difference; not tested.

## 6. Checks
- **Defaults unchanged:** 6 fingerprints of learned circuits (stacked with heat 0 and .3, and counting, each with and without `--single`; 1000 examples, 150 steps, small layers) equal the original code, repeated on the final version. The result line of counting.py now also prints "steps without a change", so its text differs from old logs.
- **Self-checks:** both `check` commands pass, also with bounds checking. All four ways ran on small circuits in both files without an access out of range.
- A timing script of mine crashed at first because it passed a wrong vote count, and its first figures for the real test were wrong because they included gates without a candidate. The table in section 4 is from the corrected script.

## 7. Diff and checksums
Not pasted here, so that no copying error creeps in. The code is commit da114e27736d9f50a844b03cd9421f99c744cdda, the unchanged tip of claude/estimated-gains-1798111590. Nothing was committed or pushed since your message.

`git diff c3aae96 da114e2 -- experiments/stacked.py experiments/counting.py` gives 28004 bytes (399 insertions, 13 deletions). If you want it as text, say so and I send it in one part.

```
cb27c8bad7ac6cad547e448797949a67d866ff13c2debd619a753407eeb866a6  the diff
cddaa613ce1f34b50a9f39abe22a81731ed3f3da80fe43992b3f2f74ba60f325  experiments/stacked.py
d3a1fe328ebd6ed4c4f205c534fa916384c49d0b6f7237e2e98ec1ea711097a7  experiments/counting.py
42f005b5a164ac6780f69c728027bceabc0757e431ea0a878fec1a3ae427f9ba  full_base.log
e1fb56b97e116161be75f5c13d0a2d464b78a51594cbe3e7b75019b38e939583  full_first10.log
00e483e1938dfae7ab67b47c0df30a0db7bf605a5afbd81e6354bdd3d948e974  full_first1.log
0095b33a7df93e0a76ea72c35929eaf2282d0cacc22c5cf66a15ae101758d35e  pilot.log
fb54760d8879a1286b59be65de16d184223810363e5090fbaef1f6eb5d1ee215  pilot2.log
46d2df47154b0f2e679460a1113717ddaf3808a1cb3d700788b569a7fc06b197  p_never.npz
b965efc1fc73111ea108f9203c5df78daa85b67f4a8990c611b99bfa5760f4e4  p_once.npz
09714963477d26cfed1282a7f94e0f1f220a4377ea1d1c1be6b19fbb12af6015  p_every.npz
```

The logs and measurements exist only in this session's container, which will be reclaimed after a while. If you want to keep any of them, tell me soon.
