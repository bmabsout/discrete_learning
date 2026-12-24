"""The hand-made square-root pattern (root_reference.py, 16 two-input gates) written in three-input gates: 12 gates,
9 of them outside the votes. Diagnosis only: no search starts from it.
  python gate3_reference.py   # writes gate3_ref.npz (keys A B C T), check with check_root3.py
"""
import numpy as np
K = 24; U = 2
inp = lambda o, u: 1 + o * U + u
g = lambda o, k: 1 + 5 * U + (o - 1) * K + k
own = lambda k: 1 + 5 * U + 4 * K + k


def tab(f):  # table of f(x, y, z), bit x + 2y + 4z
    return sum(f(x, y, z) << (x + 2 * y + 4 * z) for x in (0, 1) for y in (0, 1) for z in (0, 1))


def build():
    R, D, P, x, bo, dec, Rn = range(7); m, Qn = 19, 20
    p = {R: (inp(0, 0), g(4, Rn), 0, tab(lambda a, b, c: a | b)),
         D: (inp(0, 1), g(4, Qn), 0, tab(lambda a, b, c: a | b)),
         P: (g(2, Qn), 0, 0, tab(lambda a, b, c: a)),
         x: (g(1, bo), own(D), 0, tab(lambda a, b, c: a ^ b)),
         bo: (g(1, bo), own(R), own(D), tab(lambda b, r, d: b ^ ((b ^ d) & (1 - (b ^ r))))),   # borrow: b ^ (x & ~v)
         dec: (g(1, dec), inp(0, 1), g(2, bo), tab(lambda e, i, b: e | (i & b))),
         Rn: (g(2, R), g(2, x), own(dec), tab(lambda r, x, e: r ^ (x & (1 - e)))),           # choice: subtract or keep
         m: (inp(2, 1), own(dec), 0, tab(lambda i, e, c: i & (1 - e))),
         Qn: (g(3, P), own(m), 0, tab(lambda a, b, c: a | b))}
    for k in (21, 22, 23): p[k] = (own(m), 0, 0, tab(lambda a, b, c: a))
    a = np.zeros((4, K), np.int64)
    for k, q in p.items(): a[:, k] = q
    return a


if __name__ == '__main__':
    a = build(); np.savez('gate3_ref.npz', A=a[0], B=a[1], C=a[2], T=a[3])
