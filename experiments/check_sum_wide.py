"""
Wide cells (any K, `votes` stored in the file). Checks a saved circuit for a + b + c with its own reading of the layout. It shares no code with
the experiments, so that a mistake there cannot hide here.

  python check_circuits.py [circuits/three_numbers_700.npz ...]

The circuit is the kept one of
  python population_descent.py compare --names 'a + b + c' --methods pop --steps 4800 --batches 1 --seed 700 --save FOLDER
"""
import random
import sys

import numpy as np

SLOTS, VOTES = None, None


def add(circuit, numbers, n):
    """The sum of n-bit numbers. For longer numbers the middle cell is repeated"""
    A, B, T = (np.atleast_2d(circuit[k]).tolist() for k in 'ABT'); SLOTS, VOTES = len(A[0]), int(circuit['votes'])
    half = len(A) // 2
    order = list(range(half)) + [half] * (n + 2 - len(A)) + list(range(half, len(A)))
    gates, inputs, out = [[0] * SLOTS] * 2, [[0] * 3] * 2, 0  # of the two cells before
    for i, cell in enumerate(order):
        x = [v >> i & 1 for v in numbers]
        signals = [0] + x + inputs[0] + inputs[1] + gates[0] + gates[1]
        for k in range(SLOTS):
            signals.append(T[cell][k] >> (signals[A[cell][k]] + 2 * signals[B[cell][k]]) & 1)
        own = signals[-SLOTS:]
        out |= (2 * sum(own[-VOTES:]) > VOTES) << i
        gates, inputs = [own, gates[0]], [x, inputs[0]]
    return out


if __name__ == '__main__':
    rng = random.Random(7)
    for path in sys.argv[1:] or ['circuits/three_numbers_700.npz']:
        circuit = np.load(path)
        for n in (12, 16, 64, 200):
            tests = [[rng.getrandbits(n) for _ in range(3)] for _ in range(1000)]
            tests += [[2 ** n - 1] * 3, [2 ** n - 1, 1, 0], [2 ** n - 1, 2 ** n - 1, 1], [0, 0, 0]]
            print(f'{path}, {n} bits: {sum(add(circuit, t, n) == sum(t) for t in tests)} of {len(tests)} sums right')
