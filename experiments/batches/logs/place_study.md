# The place of the window as an input of counting gates

FINAL REPORT, "place of the window" study. The circuit finds the border itself: half mirrored curves 25.6 -> 10.8% wrong, as good as with the region bit given away (11.2), and 9.2 with the larger circuit. On ordinary curves it costs about 0.4 points. The code follows in the next message.

Tuning data 7, 4000 examples, no fresh seeds. 512:8:1, votes 32, 4000 steps, --single --free 0:7 --beyond, windows of 8, unless stated. Test % wrong, mean (seeds) / train mean.

curves             | without place              | place                      | place20 (bit given)    | place-test             | price 3
ordinary, 2 seeds  | 3.40 (3.6 3.2) / 1.9       | 4.15 (4.3 4.0) / 2.0       | -                      | 4.50 (4.8 4.2) / 2.2   | 4.05 (4.1 4.0) / 2.1
mirrored 20:40     | 25.60 (24.8 26.4) / 19.0   | 10.80 (11.8 9.8) / 7.6     | 11.20 (10.8 11.6) / 8.0 | 11.10 (10.7 11.5) / 7.7 | 13.05 (12.3 13.8) / 10.1
shuffled           | 52.60 (53.4 51.8) / 43.8   | 52.80 (52.2 53.4) / 45.1   | -                      | -                      | -
A,B,A (13:27)      | 30.35 (30.7 30.0) / 22.0   | 16.60 (15.7 17.5) / 11.9   | -                      | -                      | -

New since the interim report:
1. Large, 1024:8:1, votes 64, 10000 steps, with place (2700-2970 s per run):
   mirrored 9.15 (9.4 8.9) / train 5.05; ordinary 3.30 (3.2 3.4) / train 1.2.
   I did not run the large size WITHOUT place, so these do not show what place adds at that size.
2. Ordinary curves, seeds 3-6 added at 512:
   without: 3.6 3.2 4.6 4.0 3.9 3.8, mean 3.85, train 1.9
   place:   4.3 4.0 4.6 4.1 4.4 4.0, mean 4.23, train 2.1
   Per seed +0.7 +0.8 0.0 +0.1 +0.5 +0.2, mean +0.38, paired t = 2.8 (5 df, p about 0.04). Never better in any seed. But seeds 1 and 2 are what made me look; the four later seeds alone give +0.20, t = 1.9, p about 0.16. So: probably a small real cost, 0.2 to 0.4, not proven.

YOUR QUESTIONS
Does it find the border? Yes. A window of 8 crosses place 20 when it begins at 13-20. Layer 1 thresholds there: 61 of 71 and 68 of 80 wires (512), 110 of 131 and 113 of 141 (1024), most often 18 in all four runs. How soon: 80-100 place wires after 5% of the steps, 120-135 after 10%, then flat (1024: 183/203, then 246/258). How many gates: about 122 at 512, 230-247 at 1024. With price 3 only 11 and 14 wires are left, layer 1 at 14, 16, 18, 20, and it still gets 13.05.
A,B,A: two groups in layer 1, 6-13 (peak 13) and 20-25 (peak 25), as they should be for borders at 13 and 27.
What does it cost on ordinary curves? See 2. Train error is not lower with place (2.1 against 1.9), so it does not look like overfitting the places; it looks more like a slightly worse search. Unexplained: price 3 leaves 0 place wires in the finished ordinary circuits and still gives 4.05 (2 seeds).
Remedies: neither helps on ordinary curves (4.50, 4.05, against 4.15). place-test keeps the gain when mirrored (11.10) and leaves fewer place wires on ordinary curves (7 each). Price 3 costs 2 points when mirrored. I would keep plain place. Offering place less often: not tried.
Shuffled: no help, as expected.

COMPARISON, half mirrored: my splits 16.8; two-input gates that split 11.9; place 10.8 at 512, 9.15 at 1024. Sizes, steps and numbers of seeds differ between these, so 10.8 against 11.9 is not a fair win; against 16.8 the gap is large.

HOW MANY SETTINGS: 15 (setting x kind of curve), 38 full runs, no failures, none left out, plus a few 300-step or 1000-example trials. Price 3 was picked from those trials (10 removed all place wires).

AGAINST THE RESULT: tuning data only; 2 seeds nearly everywhere; one position of the border and one A,B,A; borders that are sharp and at the same place in every curve, exactly what a threshold on place can say; mirrored is still far worse than ordinary (10.8 against 4.2, 9.2 against 3.3), so the regions do not come for free; the price was run in full at one value only.

CHECKS on the final code: `counting.py check` passes (place bits and gains, none of 18240 alternatives better; 5 learning cases, with price and with test, second-batch losses recomputed from the wires). Repeated today after my last small fixes, 300 steps on real data, seed 1: without place the same result line as b7ac8ca (7.0 / 9.2); with place the same as the step 2 version (23.1 / 29.8, same thresholds). That compares printed results, not every wire.

sha256
diff against b7ac8ca (27029 bytes) 7b8fd0cceb46ac0e1ddce2989ae63097aa5b3423bbbd95ec6357693b43fb1d38
counting.py after it (47899 bytes) 9584c7008a728a292fc678eb117cfa8b7ec70c43580a3043266b1ca6000ed9ab
place.log  4eeb4a70c6dce4a9ebcfb57b84a1c2dc136579700991f4cf2989f0adb9a9a6f1
place3.log 3db97855e237de8344e51c259836317da4656607270274cee5aee7b28642afa0
place4.log 5adb03a551c82849b6d1f615d154f9cb5adb073e0e47d74f10beb1889346416a
Logs (25 KB together) as text if you want them.

About git: nothing of this study is committed or pushed from here. When the stop hook asked, I tried once to push to a new branch; the permission check in this session denied it, and the question is with the user. I am not asking you to push it in my place; weigh that when you decide what to do with the diff.
