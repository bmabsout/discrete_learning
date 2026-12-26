Circuits against networks at 8,000, 16,000 and 32,000 curves (report: `../logs/network_scaling_final.txt`).

`net_scaling.py` is kept as it ran. To repeat the runs: copy it into `experiments/` beside `real_net.py`, set `S` in it to a folder of
yours, and run `python net_scaling.py go TUNE_LOG FINAL_LOG` again and again until it prints "finished" (about 7 hours on 4 processors).
The usage line in its first lines is out of date: the modes are `check`, `time` and `go`. `check` and the two analysis programs also need the
saved answers of the 12 circuits, which are not in git. Whether seed 3 runs is decided by the clock (8 hours).
Used with Python 3.13 and torch 2.16.
