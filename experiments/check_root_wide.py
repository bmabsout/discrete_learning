"""
check_root.py for wide cells, on many numbers at once (numpy): any K, `votes` (stored in the file) majority
votes, one pattern for all cells (A, B, T of shape (1, K)) or one per cell (own=1, then only for its length and on the numbers it never saw).
Shares no code with the search. Prints the share of numbers and of output bits right.
  python check_root_wide.py circuit.npz [8 12 16 24 32]
"""
import math, random, sys
import numpy as np


def roots(z, numbers, n):
    A, B, T = (np.atleast_2d(z[k]).astype(np.int64) for k in 'ABT')
    votes, K, W, N = int(z['votes']), A.shape[1], n + 2, len(numbers)
    a = np.array(numbers, dtype=object)
    bit = lambda e: np.array([int(x) >> e & 1 for x in a], np.uint8)
    zero = np.zeros(N, np.uint8); one = np.ones(N, np.uint8)
    gates, inputs, out = {}, {}, np.zeros((n, N), np.uint8)
    cell = 0
    for p in range(2 * n):
        row, down = p // 2, p % 2
        for s in range(W):
            j = W - 1 - s if down else s
            x = [zero, zero]
            if not down and j < 2:
                x = [bit(2 * (n - 1 - row) + j), zero]
            if s == 0:
                x = [x[0], one]
            inputs[p, j] = x
            near = [(p, j + (1 if down else -1)) if s > 0 else None] + [(p - 1, j - o) if p > 0 and j - o >= 0 else None for o in range(3)]
            signals = [zero] + x
            for c in near:
                signals += inputs[c] if c else [zero, zero]
            for c in near:
                signals += gates[c] if c else [zero] * K
            r = 0 if len(A) == 1 else cell
            own = []
            for k in range(K):
                v = signals + own
                idx = v[A[r, k]] + 2 * v[B[r, k]]
                own.append((T[r, k] >> idx.astype(np.int64) & 1).astype(np.uint8))
            gates[p, j] = own
            if down and j == 0:
                out[n - 1 - row] = 2 * np.sum(own[-votes:], 0) > votes
            cell += 1
    return out


if __name__ == '__main__':
    path = sys.argv[1]
    z = np.load(path)
    rng = random.Random(11)
    for bits in map(int, sys.argv[2:] or [8, 12, 16, 24, 32]):
        n = bits // 2
        if len(np.atleast_2d(z['A'])) > 1 and n != int(z['top']): continue
        tests = [rng.getrandbits(bits) for _ in range(1000)] + [2 ** bits - 1, 0, 4 ** (n - 1), (2 ** n - 1) ** 2 - 1]
        if 'held' in z: tests = sorted(set(int(x) for x in z['held']))  # own gates: only numbers never trained on
        out = roots(z, tests, n)
        want = np.array([[math.isqrt(a) >> i & 1 for a in tests] for i in range(n)], np.uint8)
        print(f'{path}, {bits} bits: {int((out == want).all(0).sum())} of {len(tests)} roots right, {100 * (out == want).mean():.1f}% of bits right', flush=True)
