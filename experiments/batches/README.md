# Batches for several machines

    bash batches/setup.sh ENV          # the fingerprints must be 9e5c06bcce920e42 (seed 7) and 7f384764cac33d4f (seed 50)
    ENV/bin/python batches/run.py batches/NAME.txt LOG --minutes 110    # repeat until "left: 0"

Run from `experiments/`. Data seeds: 7 for tuning, 42 for the main test, 50 for the scaling batches,
51 encodings, 52 choice of the price, 53 baselines, 54 to 64 and 68 used, 65 to 67, 69 and 70 promised to studies. A test seed is used once, after all choices are made.
