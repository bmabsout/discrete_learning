# Batches for several machines

    bash batches/setup.sh ENV          # the fingerprints must be 9e5c06bcce920e42 (seed 7) and 7f384764cac33d4f (seed 50)
    ENV/bin/python batches/run.py batches/NAME.txt LOG --minutes 110    # repeat until "left: 0"

Run from `experiments/`. Data seeds: 7 for tuning, 42 for the main test, 50 for the scaling batches,
51 encodings, 52 choice of the price, 53 baselines and the comparison with them, 54 to 65, 67, 68 and 70 used, 69 and 71 promised to studies, 66 kept for the test of the best circuit, 72 in place_fresh.txt, next free 73. A test seed is used once, after all choices are made.

Long runs of `input_bits.py circuit` can be interrupted: with `KEEP_STATE=FOLDER` in the environment each run saves
its state every four minutes, and the same command of `run.py` continues it with exactly the same result.
