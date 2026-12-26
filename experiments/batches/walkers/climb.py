"""exact changes of single rows, and steps that change the structure"""
import math, numpy as np
from numba import njit
import core as C


@njit(cache=True)
def climb(A, X, O, Y, N, row, sweeps):
    """single rows (colour, move, new state together) of the rows in use, best value first; the cost is exact. A is changed. Returns cost, wrong cells, rows"""
    H = len(A); c, m, u = C.cost(A, X, O, Y, N, row)
    for _ in range(sweeps):
        used = C.draws(A, X, O)[1]; better = False; cells = [(h, r) for h in range(H) for r in range(16) if used[h, r]]
        for i in np.random.permutation(len(cells)):
            h, r = cells[i]; old = A[h, r].copy(); b = c - 1e-9; best = old.copy()
            for w in range(2):
                for d in range(5):
                    for g in range(H):
                        if d == 4 and g: continue
                        A[h, r, 0] = w; A[h, r, 1] = d; A[h, r, 2] = g; v = C.cost(A, X, O, Y, N, row)[0]
                        if v < b: b = v; best[:] = A[h, r]
            A[h, r] = best
            if b < c - 1e-9: better = True; c = b
        if not better: break
    return C.cost(A, X, O, Y, N, row)


@njit(cache=True)
def seed(s): np.random.seed(s)


@njit(cache=True)
def random_starts(X, O, Y, N, row, H, tries, kick):
    """random tables, climbed; then kicks of the best: some rows made random, climbed again"""
    best = 1e18; B = np.zeros((H, 16, 3), np.int64); A = B.copy()
    for t in range(tries):
        if t < tries // 2 or not kick:
            for h in range(H):
                for r in range(16): A[h, r, 0] = np.random.randint(2); A[h, r, 1] = np.random.randint(5); A[h, r, 2] = np.random.randint(H)
        else:
            A[:] = B
            for h in range(H):
                for r in range(16):
                    if np.random.random() < .25: A[h, r, 0] = np.random.randint(2); A[h, r, 1] = np.random.randint(5); A[h, r, 2] = np.random.randint(H)
        c = climb(A, X, O, Y, N, row, 30)[0]
        if c < best - 1e-9: best = c; B[:] = A
    return best, B


def total(A, X, Y, mask):
    """nats to write Y down, with everything"""
    H = len(A); return C.cost(A, X, C.readings(X, mask), Y, C.ncells(X), C.rowprice(H))[0] + C.fixed(H)


def nothing(X, Y): return float(C.errcode(int((X != Y).sum()), C.ncells(X)))
