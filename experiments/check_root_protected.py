"""
check_root.py for the protected form: a slot with table 16 is the majority of the three slots before it in
the same cell. Shares no code with the search. python check_root_protected.py circuit.npz [16 24 32]
"""
import math, random, sys
import numpy as np
VOTES, MAJ = 5, 16


def root(circuit, a, n):
    A, B, T = (list(map(int, circuit[k])) for k in 'ABT')
    K, W = len(A), n + 2
    gates, inputs, out = {}, {}, 0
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
            for c in near:  # other cells: only their protected slots, the others read as 0
                signals += [g if c and T[k] == MAJ else 0 for k, g in enumerate(gates[c] if c else [0] * K)]
            own = []
            for k in range(K):
                if T[k] == MAJ:
                    own.append(int(sum(own[k - 3:k]) >= 2))
                else:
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
    for bits in map(int, sys.argv[2:] or [16, 24, 32]):
        n = bits // 2
        tests = range(2 ** bits) if bits <= 12 else [rng.getrandbits(bits) for _ in range(1000)] + [2 ** bits - 1, 0, 4 ** (n - 1), (2 ** n - 1) ** 2 - 1]
        bad = [a for a in tests if root(circuit, a, n) != math.isqrt(a)]
        print(f'{path}, {bits} bits: {len(tests) - len(bad)} of {len(tests)} roots right', f'(wrong for {bad[:8]})' if bad else '')
