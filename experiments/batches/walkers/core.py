"""
Walkers with hidden bits. A grid has empty cells (0), walls (1), seeds (2); drawn colours are 3 and 4. A walker starts on every seed with hidden state 0.
On a cell it reads which of the four neighbours are blocked (wall or border; only those in the reading set), looks up row (hidden state, reading) and gets: a colour for this cell, a move
(up, right, down, left, stop), a new hidden state. Walkers do not see drawings. A cell keeps the FIRST colour drawn; seeds keep theirs. A walk ends at a stop, at a move into a blocked cell, or when (cell, state) repeats.
Grids are 14 x 14 with a border of walls (196 numbers). Table: int array [states, 16 readings, 3] = colour 0/1, move, new state; -1 = not decided.
"""
import math
import numpy as np
from numba import njit
S = 14; STEP = np.array([-S, 1, S, -1, 0]); LG = np.array([math.lgamma(i + 1) for i in range(20000)])


@njit(cache=True)
def readings(X, mask):
    O = np.zeros(X.shape, np.int64)
    for p in range(len(X)):
        for c in range(S * S):
            if X[p, c] != 1:
                for d in range(4):
                    if mask >> d & 1 and X[p, c + STEP[d]] == 1: O[p, c] |= 1 << d
    return O


@njit(cache=True)
def draw(A, x, o, pic, used, info):
    """draws one grid into pic, marks used rows. info: [cells visited more than once by one walker (not seeds), cells visited by several walkers]"""
    H = len(A); pic[:] = x; seen = np.zeros((S * S, H), np.uint8); by = np.zeros(S * S, np.int64); k = 0
    for s in range(S * S):
        if x[s] != 2: continue
        k += 1; c, h = s, 0; seen[:] = 0
        while not seen[c, h]:
            if x[c] == 0:
                if by[c] == k: info[0] += 1
                elif by[c]: info[1] += 1
            by[c] = k; seen[c, h] = 1; r = o[c]; used[h, r] += 1
            if A[h, r, 1] < 0: break  # a row never learned: the walk ends
            if pic[c] == 0: pic[c] = 3 + max(A[h, r, 0], 0)
            m = A[h, r, 1]
            if m == 4 or x[c + STEP[m]] == 1: break
            if A[h, r, 2] < 0: break
            c += STEP[m]; h = A[h, r, 2]


@njit(cache=True)
def draws(A, X, O):
    P = np.zeros_like(X); used = np.zeros((len(A), 16), np.int64); info = np.zeros((len(X), 2), np.int64)
    for p in range(len(X)): draw(A, X[p], O[p], P[p], used, info[p])
    return P, used, info


@njit(cache=True)
def errcode(m, N): return LG[N] - LG[m] - LG[N - m] + math.log(N + 1) + m * math.log(2.)


@njit(cache=True)
def cost(A, X, O, Y, N, row):
    """nats to write down Y: wrong cells, plus row per used row. Returns total, wrong cells, used rows"""
    P, used, _ = draws(A, X, O); m = 0; u = 0
    for p in range(len(X)):
        for c in range(S * S): m += P[p, c] != Y[p, c]
    for h in range(len(A)):
        for r in range(16): u += used[h, r] > 0
    return errcode(m, N) + row * u, m, u


def rowprice(H): return math.log(10 * H)


def fixed(H): return math.log(16) + math.log(2) * (1 + round(math.log2(H)))  # which readings, how many bits


def ncells(X): return int((X == 0).sum())


@njit(cache=True)
def dfs(A, X, O, Y, top, lim, best, found, keep):
    """all tables that draw Y without a mistake, with at most best[0] rows. A is decided only where a walk needs it. lim: [nodes so far, most nodes]. keep: tables found"""
    lim[0] += 1
    if lim[0] > lim[1]: return
    H = len(A); rows = 0
    for h in range(H):
        for r in range(16): rows += A[h, r, 1] >= 0
    if rows > best[0]: return
    pic = np.zeros(S * S, np.int64); seen = np.zeros((S * S, H), np.uint8); hs, rs = -1, -1; und = [(0, 0)]; und.pop(); fail = False; cc = 0
    for p in range(len(X)):
        x = X[p]; o = O[p]; y = Y[p]; pic[:] = x
        for s in range(S * S):
            if x[s] != 2: continue
            c, h = s, 0; seen[:] = 0
            while not seen[c, h]:
                seen[c, h] = 1; r = o[c]
                if pic[c] == 0:
                    if y[c] == 0: fail = True; break
                    if A[h, r, 0] < 0: A[h, r, 0] = y[c] - 3; und.append((h, r))
                    if A[h, r, 0] != y[c] - 3: fail = True; break
                    pic[c] = y[c]
                m = A[h, r, 1]
                if m < 0: hs, rs, cc = h, r, c; break
                if m == 4 or x[c + STEP[m]] == 1: break
                if A[h, r, 2] < 0: hs, rs, cc = h, r, c; break
                c += STEP[m]; h = A[h, r, 2]
            if fail or hs >= 0: break
        if fail or hs >= 0: break
        for c in range(S * S):
            if pic[c] != y[c]: fail = True
        if fail: break
    if not fail:
        if hs < 0:
            if rows < best[0]: best[0] = rows; found[0] = 0
            if found[0] < len(keep): keep[found[0]] = A
            found[0] += 1
        elif A[hs, rs, 1] >= 0:  # the move was decided where it ended a walk; here the new state is needed
            for g in range(min(H, top + 2)): A[hs, rs, 2] = g; dfs(A, X, O, Y, max(top, g), lim, best, found, keep)
            A[hs, rs, 2] = -1
        elif rows < best[0]:
            for m in range(5):
                n = cc + STEP[m]; end = m == 4 or x[n] == 1
                if not end and x[n] == 0 and y[n] == 0: continue
                A[hs, rs, 1] = m
                if end: dfs(A, X, O, Y, top, lim, best, found, keep)
                else:
                    for g in range(min(H, top + 2)):  # a new state only after the ones before it
                        A[hs, rs, 2] = g; dfs(A, X, O, Y, max(top, g), lim, best, found, keep)
                A[hs, rs, 2] = -1
            A[hs, rs, 1] = -1
    for h, r in und: A[h, r, 0] = -1


def exact(X, Y, H, masks, most=16, nodes=2000000, keep=64):
    """fewest rows of a table without mistakes for every reading set: list of (rows, count, mask, tables, finished)"""
    out = []
    for mask in masks:
        A = np.full((H, 16, 3), -1); b, f, l, K = np.array([most]), np.zeros(1, np.int64), np.array([0, nodes]), np.zeros((keep, H, 16, 3), np.int64)
        dfs(A, X, readings(X, mask), Y, 0, l, b, f, K)
        out.append((int(b[0]) if f[0] else None, int(f[0]), mask, K[:min(keep, f[0])], l[0] <= nodes))
    return out


@njit(cache=True)
def fb(X, O, Y, W, M, r, slack, cw, cm):
    """
    forward-backward over (step, cell, state), one chain per seed. W[row, colour], M[row, move, new state] with row = state * 16 + reading are rates; r: share of cells drawn wrongly.
    Every visit counts by P(Y | drawn) / P(Y | not drawn): exact if no cell is visited twice. cw, cm get the expected counts. Returns ln likelihood
    """
    H = M.shape[2]; L = 0.; hit = math.log((1 - r) / (r / 2)); 
    for p in range(len(X)):
        x, y, o = X[p], Y[p], O[p]; cells = np.nonzero(x != 1)[0]; n = 0; free = 0
        for c in cells: n += y[c] > 2; free += x[c] == 0
        L += (free - n) * math.log(1 - r) + n * math.log(r / 2); T = n + slack
        em = np.zeros((S * S, H, 2)); e = np.zeros((S * S, H))
        for c in cells:
            for h in range(H):
                for w in range(2):
                    q = 1. if x[c] == 2 else (r / 2) / (1 - r) if y[c] == 0 else (1 - r) / (r / 2) if y[c] == 3 + w else 1.
                    em[c, h, w] = W[h * 16 + o[c], w] * q
                e[c, h] = em[c, h, 0] + em[c, h, 1]
        g = np.zeros((T + 1, S * S, H))  # g[t]: weight of everything from a visit at step t on, this cell included. The last step may end anywhere
        for c in cells:
            for h in range(H): g[T, c, h] = e[c, h]
        for t in range(T - 1, -1, -1):
            for c in cells:
                for h in range(H):
                    v = 0.; R = h * 16 + o[c]
                    for m in range(5):
                        d = c + STEP[m]
                        if m == 4 or x[d] == 1:
                            for k in range(H): v += M[R, m, k]
                        else:
                            for k in range(H): v += M[R, m, k] * g[t + 1, d, k]
                    g[t, c, h] = v * e[c, h]
        for s in cells:
            if x[s] != 2: continue
            Z = g[0, s, 0]; L += math.log(Z); f = np.zeros((S * S, H)); f[s, 0] = 1 / Z
            for t in range(T + 1):
                f2 = np.zeros((S * S, H))
                for c in cells:
                    for h in range(H):
                        a = f[c, h]
                        if a * g[t, c, h] < 1e-9: continue
                        R = h * 16 + o[c]; post = a * g[t, c, h]
                        if x[c] == 0 and y[c] > 2:
                            for w in range(2): cw[R, w] += post * em[c, h, w] / e[c, h]
                        if t == T: continue
                        a *= e[c, h]
                        for m in range(5):
                            d = c + STEP[m]; end = m == 4 or x[d] == 1
                            for k in range(H):
                                z = a * M[R, m, k]; cm[R, m, k] += z * (1. if end else g[t + 1, d, k])
                                if not end: f2[d, k] += z
                f = f2
    return L


# ---- worlds
def grid(rng, n=12, dens=.12, seeds=(1, 3)):
    x = np.ones((S, S), int); a = (rng.random((n, n)) < dens).astype(int); s = rng.permutation(n * n)[:rng.integers(seeds[0], seeds[1] + 1)]; a.flat[s] = 2; x[1:n + 1, 1:n + 1] = a
    return x.ravel()


def grids(rng, m, **k): return np.array([grid(rng, **k) for _ in range(m)])


def random_table(rng, k):
    H = 1 << k; mask = int(rng.choice([m for m in range(16) if bin(m).count('1') in (1, 2)])); A = np.zeros((H, 16, 3), int)
    for h in range(H):
        for r in range(16): A[h, r] = rng.integers(2), rng.choice(5, p=[.24] * 4 + [.04]), rng.integers(H)
    for r in range(16): A[:, r] = A[:, r & mask]
    return A, mask


def by_hand(name):
    A = np.zeros((2, 16, 3), int)
    if name == 'turn': mask = 2; A[0, :, 1:] = 1, 0; A[0, [r for r in range(16) if r & 2], 1:] = 2, 1; A[1, :, 1:] = 2, 1
    else: mask = 0; A[0, :, 1:] = 1, 1; A[1, :, 1:] = 2, 0
    return A, mask


def world(i, log=None):
    """world i: k = i mod 3 hidden bits. Rejected: too few or many drawn cells, a state hardly used, or a table with one bit less (all four readings) draws the same on 60 fresh grids"""
    if isinstance(i, str): A, mask = by_hand(i); return A, mask, 1
    k = i % 3; rng = np.random.default_rng([i, 777]); tries = [0, 0, 0]
    while True:
        tries[0] += 1; A, mask = random_table(rng, k); X = grids(rng, 60); P, used, _ = draws(A, X, readings(X, mask)); n = (P > 2).sum(1)
        share = np.array([np.mean([used_one(A, x, mask)[h] for x in X[:30]]) for h in range(1 << k)])
        rows = (used > 0).sum(); 
        if not (4 <= n.mean() <= 40) or (n == 0).mean() > .1 or share.min() < .3 or (k == 0 and rows < 2): continue
        tries[1] += 1
        if k:
            res = exact(X, P, 1 << k - 1, [15], most=99, nodes=300000, keep=1)[0]
            if res[1] or not res[4]: tries[2] += 1; continue
        if log is not None: log.append(tries)
        return A, mask, k


def used_one(A, x, mask): return draws(A, x[None], readings(x[None], mask))[1].sum(1) > 0


def data(i, A, mask, pairs, test=200):
    """training pairs (the first of a fixed list of 10) and fresh inputs of world i"""
    a = np.random.default_rng([i if not isinstance(i, str) else 5000 + len(i), 11]); X = grids(a, 10)[:pairs]; Z = grids(np.random.default_rng([i if not isinstance(i, str) else 5000 + len(i), 12]), test)
    return X, draws(A, X, readings(X, mask))[0], Z, draws(A, Z, readings(Z, mask))[0]


def show(x): return '\n'.join(''.join('.#SabXY'[v] for v in x[i * S + 1:i * S + 13]) for i in range(1, 13))
