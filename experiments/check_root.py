"""
Checks a circuit for the rounded-down square root with its own reading of the layout of reuse_descent.py
(task 'root(a)'). It shares no code with the search. One pattern of gates is used in every cell.

The number a has 2n bits. Row i of cells is passed twice: up (columns 0 .. n+1) and then down (n+1 .. 0).
In the up pass of row i the cell in column j gets bit 2(n-1-i)+j of a, for j = 0 and 1, and the first
cell of each pass gets a 1 as its second input. A cell reads: the constant 0, the two inputs of itself,
of the cell before it in the same pass, and of the cells in columns j, j-1, j-2 of the pass before; the
gates of those four cells; and its own earlier gates. The last 5 gates of the last cell of a down pass
(column 0) vote on bit n-1-i of the root.

  python check_root.py circuit.npz [8 24]
"""
import math
import random
import sys

import numpy as np

VOTES = 5


def root(circuit, a, n):
    A, B, T = (list(map(int, circuit[k])) for k in 'ABT')
    K, W = len(A), n + 2
    gates, inputs = {}, {}  # (pass, column) -> values
    out = 0
    for p in range(2 * n):
        row, down = p // 2, p % 2
        for s in range(W):
            j = W - 1 - s if down else s
            x = [0, 0]
            if not down and j < 2:
                x[0] = a >> (2 * (n - 1 - row) + j) & 1
            if s == 0:
                x[1] = 1
            inputs[p, j] = x
            near = [(p, j + (1 if down else -1)) if s > 0 else None] + [(p - 1, j - o) if p > 0 and j - o >= 0 else None for o in range(3)]
            signals = [0] + x
            for c in near:
                signals += inputs[c] if c else [0, 0]
            for c in near:
                signals += gates[c] if c else [0] * K
            own = []
            for k in range(K):
                v = signals + own
                own.append(T[k] >> (v[A[k]] + 2 * v[B[k]]) & 1)
            gates[p, j] = own
            if down and j == 0:
                out |= (2 * sum(own[-VOTES:]) > VOTES) << (n - 1 - row)
    return out


if __name__ == '__main__':
    path = sys.argv[1]
    circuit = np.load(path)
    rng = random.Random(11)
    for bits in map(int, sys.argv[2:] or [8, 24]):
        n = bits // 2
        tests = range(2 ** bits) if bits <= 12 else [rng.getrandbits(bits) for _ in range(1000)] + [2 ** bits - 1, 0, 4 ** (n - 1), (2 ** n - 1) ** 2 - 1]
        bad = [a for a in tests if root(circuit, a, n) != math.isqrt(a)]
        print(f'{path}, {bits} bits: {len(tests) - len(bad)} of {len(tests)} roots right', f'(wrong for {bad[:8]})' if bad else '')
