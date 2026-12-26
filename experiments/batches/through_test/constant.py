"""The control: the same proposals, but an open input is a constant (the best 0 or 1) instead of a coin. Everything else as in Through"""
import math
import numpy as np
from numba import njit
from through import Through


@njit(cache=True)
def flips(T, U, known, K, Y, tail):
    n, m, E = known.shape; bad = 0
    for e in range(E):
        c = 0
        for i in range(n):
            v = 0
            for j in range(m): v |= (known[i, j, e] if known[i, j, e] >= 0 else K[i, j]) << j
            bad += U[c, v] != Y[i, e]; c = T[c, v]
        if tail: bad += c != Y[n, e]
    return bad


@njit(cache=True)
def best_constants(T, U, known, K, Y, tail):
    """changes K, one or two constants at a time, until nothing helps"""
    n, m, E = known.shape; free = [(i, j) for i in range(n) for j in range(m) if known[i, j, 0] < 0]
    now = flips(T, U, known, K, Y, tail); again = True
    while again:
        again = False
        for a in range(len(free)):
            for b in range(a, len(free)):
                K[free[a]] ^= 1
                if b != a: K[free[b]] ^= 1
                z = flips(T, U, known, K, Y, tail)
                if z < now: now, again = z, True
                else:
                    K[free[a]] ^= 1
                    if b != a: K[free[b]] ^= 1
    return now


class Constant(Through):
    def fit(self, ch, known, P, r, iters, some=None):
        T, U = self.tables(ch); Y = np.ascontiguousarray(self.Y[::ch[4]])
        if some: known, Y = np.ascontiguousarray(known[:, :, :some]), np.ascontiguousarray(Y[:, :some])
        K = (P > .5).astype(np.int64); bad = best_constants(T, U, known, K, Y, ch[5]); N = (len(known) + ch[5]) * known.shape[2]
        r = min(max(bad / N, 1e-4), .5)
        return -bad * math.log(r) - (N - bad) * math.log(1 - r) + self.rate + math.log(2) * (known[:, :, 0] < 0).sum(), np.where(K == 1, 1 - 1e-6, 1e-6), r
