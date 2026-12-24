# Does the structure gradient find structure that is known to be there?

REPORT 1 of 3: CAN THE STRUCTURE GRADIENT FIND STRUCTURE THAT WE KNOW IS THERE?

RESULT
- Yes for positions, only partly for gates. The gradients show which positions belong together, but the present method (exceptions paid per gate and position) hardly uses that: it splits 2-6% of the gates that need it.
- Your guess for A B A was right. Once one division of the positions is shared by all gates, and a version is paid once, the regions are found within 30 steps. On data 69 test error fell from 9.8 to 6.7 (aba), 12.9 to 7.8 (three) and 9.0 to 6.5 (border).
- No gain where the rule differs in a detail (5.1 against 5.9, within noise) or not at all (4.0 against 4.0).
- Even the best version builds only 13-25% of the versions that the true structure has on the strong rules. Telling it the regions does not change that.

FINAL RUN, data 69, --seed 5, 5000 steps, one run each (test %, 2000 test curves; standard error of one value about .5-.7)
task   | zones | learned | told | zones agree with truth (adj. Rand) | extra versions of needed: zones / learned
border | 6.5 | 9.0  | -   | .88  | 75 of 306 / 30 of 312
three  | 7.8 | 12.9 | 7.1 | 1.00 | 78 of 595 / 62 of 586
aba    | 6.7 | 9.8  | 6.5 | 1.00 | 67 of 299 / 27 of 303
detail | 5.1 | 5.9  | -   | .66  | 13 of 55 / 1 of 54
one    | 4.0 | 4.0  | -   | 0 (falsely divided) | 4 of 0 / 0 of 0

PREDICTION (written before, in batches/known_final_69.txt): 5 of 6 held.
1 zones at least 2 points better on border, three, aba: held (2.5, 5.1, 3.1)
2 detail and one less than 1 point apart: held (.8, .0)
3 told within 1.5 points of zones: held (.2, .7)
4 agreement >= .8 on border, aba, detail, >= .75 on three, third region found: FAILED on detail (.66; three positions near the end in the wrong zone). Held for the others
5 control falsely divided, at most 15 extra versions: held (4)
6 zones less than a third of the needed versions, learned none or nearly none on detail: held
The numbers themselves were too pessimistic for learned (predicted border 11, aba 13; got 9.0, 9.8) and for zones on three (9.5; got 7.8).
The stopped start: with --seed 3, a few seconds, no output, no log. Reason and note as in my last message. Only the seed was changed.

FULL LENGTH, data 7, 5000 steps, seeds 1/2 (test %)
task   | zones | learned | zones agree | extra of needed, zones | extra of needed, learned
border | 5.7/7.0 | 7.0/11.7  | 1.00/.84 | 34 of 322, 68 of 303 | 13 of 341, 48 of 310
three  | 8.4/9.9 | 14.0/13.2 | 1.00/.92 | 77 of 606, 78 of 597 | 43 of 610, 34 of 674
aba    | 8.2/7.3 | 14.2/12.4 | .88/.88  | 68 of 312, 79 of 302 | 44 of 297, 19 of 330
detail | 5.2/6.0 | 4.8/6.6   | 1.00/1.00 | 10 of 98, 21 of 51 | 0 of 100, 0 of 47
one    | 4.6/4.7 | 4.3/4.7   | 0/0 | 1 of 0, 6 of 0 | 0, 0
learned minus zones, all three full-length pairs: border 1.3 4.7 2.5 | three 5.6 3.3 5.1 | aba 6.0 5.1 3.1 | detail -.4 .6 .8 | one -.3 .0 .0
Agreement of the split gates' own grouping with the truth (data 7 s1, s2, data 69): zones border 1.00 .82 .88; three .59 .61 .58 (told .58: most gates have two versions, not three, so 1 is out of reach); aba .88 .88 1.00; detail 1.00 1.00 .66. learned border .34 .43 .31; three .10 .06 .08; aba .22 .08 .26; detail none none .10.
Description, nats paid / true structure: zones border 584/5191 1161/4910 1269/4956; three 1312/9800 1328/9663 1336/9622; aba 1149/5053 1326/4871 1139/4819; detail 186/1551 370/816 234/878. learned border 203/5497 824/5008 484/5043; three 791/9858 578/10908 1047/9447; aba 726/4784 377/5325 573/4875; detail 0 0 16/862. told (data 69) aba 1107/5371, three 1546/10241.
Time per run: zones 870-1130 s, learned 720-990 s, told 610-630 s, 4 at once.

PICTURES (33 positions; "odd" = how many split gates differ there from the version most positions use), data 69
aba    true    AAAAAAAABBBBBBBBBBBBAAAAAAAAAAAAA
       zones   AAAAAAAABBBBBBBBBBBBAAAAAAAAAAAAA   divided once, at step 30
       odd zones   0 (8 times) 67 (12 times) 0 (13 times)
       odd learned 1 0 0 1 1 1 1 1 2 2 2 2 2 2 2 2 2 2 2 2 0 0 1 1 1 1 0 0 0 0 1 1 0
three  true    AAAAAAAABBBBBBBBBBBBCCCCCCCCCCCCC
       zones   AAAAAAAABBBBBBBBBBBBCCCCCCCCCCCCC   divided at steps 30 and 180
border true    AAAAAAAAABBBBBBBBBBBBBBBBBBBBBBBB
       zones   AAAAAAAAABBBBBBBBBBBBBBBBBBBBBBAB
detail true    AAAAAAAAABBBBBBBBBBBBBBBBBBBBBBBB
       zones   AAAAAAAAABBBBBBBBBBBBBBBBBBBBAABA
one    true    AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
       zones   AAAABAABAAAAAAAAAAAAAAAABBBABBABB   false
Data 7, less good: border seed 2 found AAAAAAAAAABBBBBBBBBBBBBBBBBBBCBCB (three zones, two are true); aba has one stray position at the end in both seeds.
The learned method does see the regions: its few exceptions rise in the right places (odd above). It cannot afford them.

THE METHOD "zones"
1. All gates share one division of the positions into zones. A gate has one version per group of zones; each version beyond the first is paid once (price .3), not at every position. A new zone starts as a copy, so it costs nothing until gates differ.
2. Proposal: for a gate, the gains of all other wires and tables are a vector at every position. Products of these vectors between positions, added up over gates and steps, give a 33 x 33 matrix; its main direction divides a zone in two. The order of the positions is never used, so A B A is as easy as A B.
3. Decision: best separate versions and best common one are chosen on one half of the examples and compared on the other. A zone is divided when that gain is 3 standard errors above 1 nat per gate.
4. Then every step two positions try another zone for real.
This is the strong form of your idea: one list of regions for all gates, and the reference costs nothing. I did NOT try your exact form (a list of regions with a cheap reference per gate).

REPORT 2 of 3: SHORT RUNS, RULES, SETTINGS, WHAT SPEAKS AGAINST IT

ALL METHODS, SHORT: 1000 steps, data 7, seed 1, sharpness 1.4 (test %)
task   | fixed | learned | types | late | free | zones* | told
border | 12.8 | 9.9  | 22.4 | 13.5 | 23.1 | 9.3  | 9.0
three  | 39.6 | 21.5 | 29.2 | 19.7 | 24.3 | 12.4 | 12.6
aba    | 44.4 | 23.6 | 28.2 | 19.6 | 23.5 | 11.2 | 10.4
detail | 9.2  | 8.8  | 22.1 | 13.2 | 24.3 | 8.4  | 9.1
one    | 6.9  | 8.4  | 21.2 | 11.8 | 23.9 | 8.5  | -
* first form: divided at fixed times (5% and 15% of the steps), at most 3 zones. types = --groups 2 --types. late = all released at .75.

MEANS OF SEEDS 1 AND 2, 1000 steps, zones by evidence (chosen form)
border fixed 22.3, learned 13.8, zones 9.8, told 10.0 | three 40.2, 21.8, 13.1, 13.2 | aba 43.1, 23.1, 10.9, 10.9 | detail 9.9, 9.7, 8.5, 9.7 | one 6.8, 7.7, 7.6, -

SHARPNESS CHECK (1.4 -> 1.4 against .03 -> 1; seed 1, 1000 steps, test %)
border: late 13.5 / 13.9, free 23.1 / 26.9, learned 9.9 / 11.1, zones 9.3 / 10.9
aba:    late 19.6 / 17.2, free 23.5 / 27.4, learned 23.6 / 20.0, zones 11.2 / 16.1
So 1.4 is right for free and zones on both tasks and for all four on border, but on aba the old schedule was better for late and for learned. One seed only. It means the short comparison on aba is somewhat unkind to learned (zones 11.2 is still far below its better value, 20.0). Not repeated at full length.

THE RULES (each an exact signed permutation of the prepared bits of a window and its own inverse, so any circuit for one rule can be rewired for another without new errors, and the needed versions are known exactly)
One circuit learned on plain curves (300 steps, 12.8% wrong), read through each rule:
upside    changes 53.2% of the bits, 97.9% wrong; same bits as the really mirrored curve in 99.6%
backwards changes 34.8%, 50.5% wrong; same bits as the really reversed window in 99.8%
detail    (only the slope over neighbours, 1 of 7 filters, upside down) changes 9.9%, 46.5% wrong
Dropped, none of them run: shift of the values (no exact counterpart as a permutation of the bits, so the truth would not be known); arbitrary scrambling of the bits (not a change of the curves); sign of small bumps by smoothing (same reason as the shift; replaced by detail).
Borders are drawn away from the middle and the ends. "Told" is the reference for the error; "one" shows what one rule gives.

SETTINGS TRIED
- When to divide: 4 rules. Fixed times; 4 standard errors above 0; 3 above the price of a version (about 4.5 nats); 3 above 1 nat (chosen).
- At most 3, 4 or 5 zones. Sharpness: 2. Price .3 and 2 trial positions per step were never varied.
- Runs: 46 exploratory of 150-300 steps, 42 + 34 logged short, 20 full on data 7, 12 final on data 69.
- Price of a version against 1 nat (1000 steps, seeds 1/2, test %): border 8.8/10.8 both; three 14.2/15.2 against 13.6/12.6; aba 11.1/10.6 both; detail 9.5/11.5 against 7.7/9.3; one 8.2/7.9 against 7.5/7.6.
- Held-out gain of separate versions, nats per gate: border 8 to 27, three and aba at the first split 26 to 43, detail 1.7 to 5.1, control 2.0 to 4.1; second split where a third region exists 1.4 to 2.0, where none exists -.1 to 1.0. Control and detail overlap, so NO threshold separates them. The price keeps the control whole but misses "backwards" and sometimes detail; 1 nat finds all of them and divides the control.

WHAT SPEAKS AGAINST THE RESULT
1. The control is always divided falsely (5 of 5 runs with the chosen form). Its ends do differ (the curves carry less there) and the error did not suffer, but "zones found something" does not prove that a different rule is there.
2. Few of the needed versions are built, told or not. So finding the regions is solved much better than using them. I did not find out why: the price, too few steps, and gates that manage with a compromise are all possible.
3. The threshold was chosen on data 7 with the test error in view. Zones, unlike learned, had this tuning. The learned method's price was not tuned here, and a lower one might help it.
4. One run per cell on data 69, three full-length pairs in total. Border differs by only 1.3 in one of them.
5. The rules act on each window as a whole, so no window mixes two rules at a border. Real data are harder.
6. One division for all gates fits these tasks by design: here all gates do change at the same places. With gates that need different divisions, zones could do worse; not tested.
7. At most 5 zones, and all ways to group them are tried for each gate; this grows fast with more zones.
8. fixed, late, free and types were not run at full length, told only on data 69 for aba and three. fixed is best on the control in the short runs (6.8 against 7.6). types was tried with 2 groups and 1 seed.
9. My first test of the measure was wrong (it counted versions that differ only in a wire the gate ignores) and was corrected before any logged run.

NEXT, if you want one: the price of a version in zones and learned alike (.1, .3), on aba and three, to see if the missing versions are a matter of price.
