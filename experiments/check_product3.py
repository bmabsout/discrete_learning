"""
Three-input gates (keys A B C T, bit x + 2y + 4z). Checks a circuit for a * b with its own reading of the grid layout of reuse_descent.py (task 'a * b').
It shares no code with the search.

Cell (i, j), for i < n and j <= n, gets bit j of a and bit i of b. It reads the constant 0, the two
inputs of itself and of the cells (i, j-1), (i-1, j), (i-1, j+1), the gates of those three cells,
and its own earlier gates. The last 5 gates of cell (i, 0) vote on bit i of the product, those of
cell (n-1, j) on bit n-1+j. The circuit has one row of gates per cell of the trained size, or one row
in all. For longer numbers the middle cell is used everywhere, as the search does.

  python check_product.py circuit.npz
"""
import random
import sys

import numpy as np

VOTES, TRAINED = 5, 4


def product(circuit, a, b, n):
    A, B, C, T = (np.atleast_2d(circuit[k]).tolist() for k in 'ABCT')
    K = len(A[0])
    middle = TRAINED * (TRAINED + 1) // 2 + (TRAINED + 1) // 2
    pick = lambda i, j: 0 if len(A) == 1 else (i * (n + 1) + j if n == TRAINED else middle)
    gates, inputs, out = {}, {}, 0
    for i in range(n):
        for j in range(n + 1):
            inputs[i, j] = [a >> j & 1, b >> i & 1]
            near = [(i, j - 1), (i - 1, j), (i - 1, j + 1)]
            near = [c if c[0] >= 0 and 0 <= c[1] <= n else None for c in near]
            signals = [0] + inputs[i, j]
            for c in near:
                signals += inputs[c] if c else [0, 0]
            for c in near:
                signals += gates[c] if c else [0] * K
            q = pick(i, j)
            own = []
            for k in range(K):
                v = signals + own
                own.append(T[q][k] >> (v[A[q][k]] + 2 * v[B[q][k]] + 4 * v[C[q][k]]) & 1)
            gates[i, j] = own
            bit = 2 * sum(own[-VOTES:]) > VOTES
            if j == 0:
                out |= bit << i
            elif i == n - 1:
                out |= bit << (n - 1 + j)
    return out


if __name__ == '__main__':
    rng = random.Random(13)
    for path in sys.argv[1:]:
        circuit = np.load(path)
        for n in (4, 8, 12):
            tests = [(a, b) for a in range(16) for b in range(16)] if n == 4 else [(rng.getrandbits(n), rng.getrandbits(n)) for _ in range(1000)] + [(2 ** n - 1, 2 ** n - 1)]
            print(f'{path}, {n} bits: {sum(product(circuit, a, b, n) == a * b for a, b in tests)} of {len(tests)} products right')
