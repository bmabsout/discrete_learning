Registered test racing_copies_186_193, data 186-193 (seed = data), 7 tasks, 4 methods, about 2000 curves, 224 runs. Written before any run.
C = predict_rule.py 736f74b2 (copies that learn are judged on new curves), frozen since 944069e; zones and D as on 146-149; told-blocks = strange_blocks.py 75babbe6, reported only.
List: racing_copies_186_193.txt, sha256 37010ab4 (made by registered2.py). Verdict by racing_copies_verdict.py, sha256 c1dce982.
(a) C errs less than zones: over the 8 data sets, mean of (C - zones over 7 tasks) + 1.895 sd / sqrt(8) < 0.
(b) C is safe, all three: `one` divided at the end in at most 1 of 8; `three` exact in at least 6 of 8; on no task is C's mean more than 1.0 above zones' mean.
All 224 runs must finish, nothing added or replaced, results read only when all are done.
Odds of the session that runs it: (a) 97 %, (b) 45 %. The control on tuning data (logs/racing_copies_control.txt) came first: growing blocks alone gain nothing.
