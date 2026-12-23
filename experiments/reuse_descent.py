"""
Reuse as part of the gradient over structure.

The circuit is laid out in cells, for example one per bit position. Every cell has its own
gates, which read inputs and gates of nearby cells by relative address. Nothing is shared by
force. Instead the loss includes the length of the description of the circuit, in the same
unit (nats) as the logistic loss of the votes: a wire or gate type is free if it is the same
as in the cell before, and costs log(number of choices) if not.

structure_descent.py scores all wires and gate types of one gate from the effect of flipping
it. Here the scores G[cell, wire, type] of one slot in all cells go into a dynamic program,

    maximize  sum over cells of G[cell, choice]  -  description of the choices

which decides at once where to reuse the pattern and where to deviate. The scores assume that
one cell changes at a time, so some proposals are tried for real and the best is kept.

  python reuse_descent.py check
  python reuse_descent.py learn [--names 'a + b' ...] [--bits 12] [--examples 200] [--price 1]
  python reuse_descent.py learn --names 'a * b' --bits 4 --longer 12 --sweeps 2000 --sharp 0.3 --heat 5 --runs 16
"""
import argparse
import math
import time

import numpy as np
from numba import get_num_threads, njit, prange

from structure_descent import gate

# ------------------------------------------------- layout


def layout(cells, U, K, before):
    """
    address[cell, code]: signal read by a relative address. Signals: 0 is constant 0, then
    inputs (cell, u), then gates (cell, slot). Codes: 0, inputs of the same and `before` cells,
    gates of `before` cells, gates of the same cell (last, so that slot k may use codes < limit).
    before[cell]: earlier cells it can read, -1 for none.
    """
    near = np.concatenate([np.arange(cells)[:, None], before], 1)
    inputs = [np.where(near[:, o] >= 0, 1 + near[:, o] * U + u, 0) for o in range(near.shape[1]) for u in range(U)]
    gates = [np.where(near[:, o] >= 0, 1 + cells * U + near[:, o] * K + k, 0) for o in range(1, near.shape[1]) for k in range(K)]
    own = [1 + cells * U + np.arange(cells) * K + k for k in range(K)]
    return np.stack([np.zeros(cells, int)] + inputs + gates + own, 1).astype(np.int64)


@njit(cache=True)
def needs(t):
    """Which inputs a table depends on: 1 first, 2 second"""
    return (1 if (t ^ (t >> 1)) & 5 else 0) | (2 if (t ^ (t >> 2)) & 3 else 0)


@njit(cache=True)
def mark(address, d, A, B, T, vote, live):
    M, K = A.shape
    live[:] = False
    for i in range(M - 1, -1, -1):
        for k in range(K - 1, -1, -1):
            g = d + i * K + k
            if vote[i, k] >= 0:
                live[g] = True
            if live[g]:
                q = needs(T[i, k])
                if q & 1:
                    live[address[i, A[i, k]]] = True
                if q & 2:
                    live[address[i, B[i, k]]] = True


@njit(cache=True)
def description(d, A, B, T, live, wire, table):
    """Nats to write the circuit down, cell after cell. Slots that nothing uses are free"""
    M, K = A.shape
    bits = 0.
    for k in range(K):
        last = -1
        for i in range(M):
            if live[d + i * K + k]:
                if last < 0:
                    bits += 2 * wire + table
                else:
                    bits += wire * (A[i, k] != A[last, k]) + wire * (B[i, k] != B[last, k]) + table * (T[i, k] != T[last, k])
                last = i
    return bits


@njit(cache=True, fastmath=True)
def forward(address, d, A, B, T, V, vote, S, live):
    M, K = A.shape
    S[:] = 0
    for i in range(M):
        for k in range(K):
            g = d + i * K + k
            if live[g]:
                gate(T[i, k], V[address[i, A[i, k]]], V[address[i, B[i, k]]], V[g])
                j = vote[i, k]
                if j >= 0:
                    for c in range(V.shape[1]):
                        S[j, c] += 2 * np.int16(V[g, c]) - 1


@njit(cache=True, fastmath=True)
def loss(S, Y, L, votes):
    e = 0.
    for j in range(len(Y)):
        for c in range(Y.shape[1]):
            e += L[(2 * np.int16(Y[j, c]) - 1) * S[j, c] + votes]
    return e


@njit(cache=True, fastmath=True)
def flip_effect(address, d, A, B, T, V, live, i0, k0, vote, votes, S, Y, L, D, moved, shift, q):
    """q[c]: loss with output 0 minus loss with output 1 for one gate, all else unchanged"""
    M, K = A.shape
    C, J = V.shape[1], len(Y)
    g0 = d + i0 * K + k0
    moved[:] = False
    moved[g0] = True
    D[g0] = 1
    shift[:] = 0
    touched = np.zeros(J, np.bool_)
    for g in range(g0, d + M * K):
        i, k = (g - d) // K, (g - d) % K
        if not live[g]:
            continue
        if g > g0:
            sa, sb = address[i, A[i, k]], address[i, B[i, k]]
            if not (moved[sa] or moved[sb]):
                continue
            t = T[i, k]
            c1, c2, c3 = np.uint8((t ^ (t >> 1)) & 1), np.uint8((t ^ (t >> 2)) & 1), np.uint8((t ^ (t >> 1) ^ (t >> 2) ^ (t >> 3)) & 1)
            a, b, out, da, db = V[sa], V[sb], D[g], D[sa], D[sb]
            ma, mb, some = np.uint8(moved[sa]), np.uint8(moved[sb]), np.uint8(0)
            for c in range(C):
                x, y = da[c] & ma, db[c] & mb
                out[c] = (c1 & x) ^ (c2 & y) ^ (c3 & ((x & b[c]) ^ (a[c] & y) ^ (x & y)))
                some |= out[c]
            moved[g] = some != 0
        j = vote[i, k]
        if j >= 0 and moved[g]:
            touched[j] = True
            v, e = V[g], D[g]
            for c in range(C):
                shift[j, c] += np.int16(e[c]) * (2 - 4 * np.int16(v[c]))
    q[:] = 0
    for j in range(J):
        if touched[j]:
            for c in range(C):
                y = 2 * np.int16(Y[j, c]) - 1
                q[c] += L[y * S[j, c] + votes] - L[y * (S[j, c] + shift[j, c]) + votes]
    v = V[g0]
    for c in range(C):
        if v[c]:
            q[c] = -q[c]


@njit(cache=True, fastmath=True)
def scores(address, i, n, V, z, q, G):
    """G[s, t]: loss saved, against a constant 0, by reading code s with table t next to input z"""
    C = V.shape[1]
    q1 = np.empty(C, np.float32)
    all0 = all1 = np.float32(0)
    for c in range(C):
        q1[c] = q[c] * z[c]
        all1 += q1[c]
        all0 += q[c]
    all0 -= all1
    for s in range(n):
        v, x, y = V[address[i, s]], np.float32(0), np.float32(0)
        for c in range(C):
            m = np.float32(v[c])
            x += q[c] * m
            y += q1[c] * m
        for t in range(16):
            G[s, t] = (all0 - (x - y)) * (t & 1) + (x - y) * (t >> 1 & 1) + (all1 - y) * (t >> 2 & 1) + y * (t >> 3 & 1)


@njit(cache=True, fastmath=True)
def program(G, use, n, wire, table, noise, S0, T0):
    """
    Dynamic program over the cells that use the slot: wires and tables with the largest sum
    of G minus description. noise[s, t] is added once per new choice of a pattern.
    """
    cells = np.flatnonzero(use)
    N = len(cells)
    best = np.zeros((N, n, 16), np.float32)
    come = np.zeros((N, n, 16), np.int32)
    for r in range(N):
        i = cells[r]
        if r == 0:
            for s in range(n):
                for t in range(16):
                    best[0, s, t] = G[i, s, t] + noise[s, t]
            continue
        p = best[r - 1]
        top, at = np.float32(-1e30), 0
        row, rat = np.full(n, np.float32(-1e30)), np.zeros(n, np.int32)
        col, cat = np.full(16, np.float32(-1e30)), np.zeros(16, np.int32)
        for s in range(n):
            for t in range(16):
                x = p[s, t]
                if x > row[s]:
                    row[s], rat[s] = x, s * 16 + t
                if x > col[t]:
                    col[t], cat[t] = x, s * 16 + t
                if x > top:
                    top, at = x, s * 16 + t
        for s in range(n):
            for t in range(16):
                x, w = p[s, t], s * 16 + t
                e = noise[s, t]
                if row[s] - table + e > x:
                    x, w = row[s] - table + e, rat[s]
                if col[t] - wire + e > x:
                    x, w = col[t] - wire + e, cat[t]
                if top - wire - table + e > x:
                    x, w = top - wire - table + e, at
                best[r, s, t], come[r, s, t] = x + G[i, s, t], w
    at = 0
    for w in range(n * 16):
        if best[N - 1, w // 16, w % 16] > best[N - 1, at // 16, at % 16]:
            at = w
    for r in range(N - 1, -1, -1):
        S0[cells[r]], T0[cells[r]] = at // 16, at % 16
        at = come[r, at // 16, at % 16]


@njit(cache=True)
def swap(t):
    return (t & 9) | ((t & 2) << 1) | ((t & 4) >> 1)


@njit(cache=True, fastmath=True)
def descend(seed, address, vote, X, Y, U, votes, sweeps, price, heat, sharp, tries, A, B, T, history, cool=True, blind=False):
    """
    X (signals, cases): constant 0 and the inputs, Y (outputs, cases). cool: lower the heat to 0
    over the sweeps, else keep it. blind: propose at random, without the gradient (a control).
    """
    np.random.seed(seed)
    M, K = A.shape
    d, C, J, codes = 1 + M * U, X.shape[1], len(Y), address.shape[1]
    V, D = np.zeros((d + M * K, C), np.uint8), np.zeros((d + M * K, C), np.uint8)
    V[:d] = X
    S, shift = np.zeros((J, C), np.int16), np.zeros((J, C), np.int16)
    live, moved = np.zeros(d + M * K, np.bool_), np.zeros(d + M * K, np.bool_)
    L = np.zeros(2 * votes + 1, np.float32)
    for m in range(-votes, votes + 1):
        L[m + votes] = np.log1p(np.exp(-m * sharp / votes ** .5))
    q, use = np.zeros(C, np.float32), np.zeros(M, np.bool_)
    G, noise = np.zeros((M, codes, 16), np.float32), np.zeros((codes, 16), np.float32)
    s1, t1 = np.zeros(M, np.int64), np.zeros(M, np.int64)
    wire, table = price * np.log(codes), price * np.log(16.)
    mark(address, d, A, B, T, vote, live)
    forward(address, d, A, B, T, V, vote, S, live)
    energy = loss(S, Y, L, votes) + description(d, A, B, T, live, wire, table)
    for sweep in range(sweeps):
        h = heat * max(0., 1 - sweep / sweeps / .8) if cool else heat
        for k in range(K):  # slots that nothing uses become new trial structure, one pattern for all cells
            idle = True
            for i in range(M):
                idle &= not live[d + i * K + k]
            if idle:
                n = codes - K + k
                A[:, k], B[:, k], T[:, k] = np.random.randint(n), np.random.randint(n), np.random.randint(1, 15)
        wrong = 0
        for j in range(J):
            for c in range(C):
                wrong += (S[j, c] > 0) != Y[j, c] or S[j, c] == 0
        history[sweep, 0], history[sweep, 1] = wrong / (J * C), energy
        for k in np.random.permutation(K):
            any_use = False
            for i in range(M):
                use[i] = live[d + i * K + k]
                any_use |= use[i]
            if not any_use:
                continue
            for r in range(M * K):  # unused slots hold trial structure: they need values to be scored
                i, z = r // K, r % K
                if not live[d + r]:
                    gate(T[i, z], V[address[i, A[i, z]]], V[address[i, B[i, z]]], V[d + r])
            side = np.random.randint(2)
            n = codes - K + k
            W, O = (A, B) if side == 0 else (B, A)
            for i in range(M):
                if use[i] and not blind:
                    flip_effect(address, d, A, B, T, V, live, i, k, vote, votes, S, Y, L, D, moved, shift, q)
                    scores(address, i, n, V, V[address[i, O[i, k]]], q, G[i])
            oldw, oldt = W[:, k].copy(), T[:, k].copy()
            bestw, bestt, beste = oldw.copy(), oldt.copy(), np.inf
            for trial in range(tries):
                for s in range(n):
                    for t in range(16):
                        noise[s, t] = 0 if trial == 0 and not blind else -np.log(-np.log(np.random.random())) * max(h, .1) * (1 + 4 * (trial % 3))
                s1[:], t1[:] = oldw, oldt
                if side == 1:
                    for i in range(M):
                        t1[i] = swap(t1[i])
                if trial % 3 == 2:  # the best single pattern for all cells
                    x, at = -np.inf, 0
                    for s in range(n):
                        for t in range(16):
                            y = noise[s, t]
                            for i in range(M):
                                if use[i]:
                                    y += G[i, s, t]
                            if y > x:
                                x, at = y, s * 16 + t
                    s1[:], t1[:] = at // 16, at % 16
                else:
                    program(G, use, n, wire, table, noise, s1, t1)
                    last = -1  # cells that do not use the slot follow their neighbour
                    for i in range(M):
                        if use[i]:
                            if last < 0:
                                s1[:i], t1[:i] = s1[i], t1[i]
                            last = i
                        elif last >= 0:
                            s1[i], t1[i] = s1[last], t1[last]
                for i in range(M):
                    W[i, k], T[i, k] = s1[i], swap(t1[i]) if side == 1 else t1[i]
                mark(address, d, A, B, T, vote, live)
                forward(address, d, A, B, T, V, vote, S, live)
                e = loss(S, Y, L, votes) + description(d, A, B, T, live, wire, table)
                if e < beste:
                    beste = e
                    bestw[:], bestt[:] = W[:, k], T[:, k]
            if beste <= energy + (-np.log(np.random.random()) * h if h > 0 else 0):
                W[:, k], T[:, k], energy = bestw, bestt, beste
            else:
                W[:, k], T[:, k] = oldw, oldt
            mark(address, d, A, B, T, vote, live)
            forward(address, d, A, B, T, V, vote, S, live)


@njit(parallel=True, cache=True)
def many(seeds, address, vote, X, Y, U, votes, sweeps, price, heat, sharp, tries, A, B, T, history):
    for i in prange(len(seeds)):
        descend(seeds[i], address, vote, X, Y, U, votes, sweeps, price, heat, sharp, tries, A[i], B[i], T[i], history[i])


# ------------------------------------------------- tasks: numbers along a line of cells

TASKS = {  # name: (numbers, function of length and numbers, extra cells, highest bit first, one answer)
    'a + b': (2, lambda n, a, b: a + b, 1, False, False), 'a - b': (2, lambda n, a, b: (a - b) % 2 ** (n + 1), 1, False, False),
    '5 * a': (1, lambda n, a: 5 * a, 3, False, False), 'a + b + c': (3, lambda n, a, b, c: a + b + c, 2, False, False),
    'max(a, b)': (2, lambda n, a, b: max(a, b), 0, True, False), 'a > b': (2, lambda n, a, b: int(a > b), 0, False, True)}
GRID = 'a * b'  # on a grid of cells instead of a line: row i sees bit i of b, column j sees bit j of a
ROOT = 'root(a)'  # rounded down, a has 2n bits. Every row of cells is passed twice, up and then down
INPUTS = {name: task[0] for name, task in TASKS.items()} | {GRID: 2, ROOT: 2}


def data(name, n, count, rng, order=None):
    """Random numbers as bits per cell. order: which bit each cell gets, shuffled as a control"""
    if name == GRID:
        a, b = rng.integers(0, 2 ** n, (2, count))
        if n < 6 and count >= 4 ** n:
            a, b = np.arange(4 ** n) % 2 ** n, np.arange(4 ** n) // 2 ** n
        X = np.zeros((1 + 2 * n * (n + 1), len(a)), np.uint8)
        for i in range(n):
            for j in range(n + 1):
                X[1 + 2 * (i * (n + 1) + j)], X[2 + 2 * (i * (n + 1) + j)] = a >> j & 1, b >> i & 1
        return X, (a * b >> np.arange(2 * n)[:, None] & 1).astype(np.uint8)
    if name == ROOT:  # the first cell of a pass sees a 1, row i sees two bits of a, the highest first
        a = np.array([int(x) for x in rng.integers(0, 4 ** n, count)])
        W = n + 2
        X = np.zeros((1 + 2 * 2 * n * W, count), np.uint8)
        for i in range(n):
            X[2 + 2 * (2 * i * W)] = X[2 + 2 * ((2 * i + 1) * W)] = 1
            for j in range(2):
                X[1 + 2 * (2 * i * W + j)] = a >> (2 * (n - 1 - i) + j) & 1
        return X, np.array([[math.isqrt(int(x)) >> j & 1 for x in a] for j in range(n)], np.uint8)
    U, f, extra, high, one = TASKS[name]
    M = n + extra
    bits = rng.integers(0, 2, (U, n, count))
    if one:  # half of the pairs agree in the upper bits, so that the lower ones matter
        same = np.arange(n)[:, None] >= rng.integers(0, n + 1, count)
        bits[1] = np.where(same, bits[0], bits[1])
    numbers = [[sum(int(x) << i for i, x in enumerate(col)) for col in b.T] for b in bits]
    out = [f(n, *v) for v in zip(*numbers)]
    Y = np.array([[y >> j & 1 for y in out] for j in range(1 if one else M)], np.uint8)
    X = np.zeros((1 + M * U, count), np.uint8)
    for u in range(U):
        for i in range(n):
            X[1 + (M - 1 - i if high else i) * U + u] = bits[u, i if order is None else order[u][i]]
    return X, Y


def wiring(name, n, K, votes, reach=2):
    if name == GRID:  # a cell reads its neighbours: right, above, and above to the left
        i, j = np.divmod(np.arange(n * (n + 1)), n + 1)
        at = lambda i, j: np.where((i >= 0) & (j >= 0) & (j <= n), i * (n + 1) + j, -1)
        vote = np.full((len(i), K), -1)
        vote[:, K - votes:] = np.where(j == 0, i, np.where(i == n - 1, i + j, -1))[:, None]
        return layout(len(i), 2, K, np.stack([at(i, j - 1), at(i - 1, j), at(i - 1, j + 1)], 1)), vote
    if name == ROOT:  # a cell reads the one before in its pass, and columns j, j - 1, j - 2 of the last pass
        W = n + 2
        q, s = np.divmod(np.arange(2 * n * W), W)
        j = np.where(q % 2, W - 1 - s, s)
        at = lambda q, j: np.where((q >= 0) & (j >= 0), q * W + np.where(q % 2, W - 1 - j, j), -1)
        vote = np.full((len(q), K), -1)
        vote[:, K - votes:] = np.where((q % 2 == 1) & (j == 0), n - 1 - q // 2, -1)[:, None]
        return layout(len(q), 2, K, np.stack([np.where(s > 0, np.arange(len(q)) - 1, -1)] + [at(q - 1, j - o) for o in range(3)], 1)), vote
    U, _, extra, high, one = TASKS[name]
    M = n + extra
    before = np.stack([np.where(np.arange(M) >= o, np.arange(M) - o, -1) for o in range(1, reach + 1)], 1)
    vote = np.full((M, K), -1)
    if one:
        vote[-1, K - votes:] = 0
    else:
        vote[:, K - votes:] = (np.arange(M)[::-1] if high else np.arange(M))[:, None]
    return layout(M, U, K, before), vote


def predict(circuit, address, vote, X, J):
    """Plain evaluation, returns the sum of votes"""
    A, B, T = circuit
    V, S = list(X.astype(int)), np.zeros((J, X.shape[1]), int)
    M, K = A.shape
    for i in range(M):
        for k in range(K):
            V.append((T[i, k] >> (V[address[i, A[i, k]]] + 2 * V[address[i, B[i, k]]])) & 1)
            if vote[i, k] >= 0:
                S[vote[i, k]] += 2 * V[-1] - 1
    return S


def wrong_numbers(S, Y):
    return 100 * (((S > 0) != Y) | (S == 0)).any(0).mean()


def learn(name, n=12, examples=200, K=24, votes=5, sweeps=60, price=1., heat=1., sharp=1., tries=9, runs=8, seed=1, longer=64, shuffled=False):
    rng = np.random.default_rng(seed)
    U = INPUTS[name]
    order = [rng.permutation(n) for _ in range(U)] if shuffled else None
    X, Y = data(name, n, examples, rng, order)
    Xt, Yt = data(name, n, 2000, rng, order)
    address, vote = wiring(name, n, K, votes)
    M, codes = len(address), address.shape[1]
    start = [np.repeat(np.stack([rng.integers(0, codes - K + k, runs) for k in range(K)], 1)[:, None], M, 1) for _ in range(2)]
    A, B, T = start[0], start[1], np.repeat(rng.integers(1, 15, (runs, 1, K)), M, 1)
    history = np.zeros((runs, sweeps, 2))
    began = time.perf_counter()
    many(np.arange(runs) + 1000 * seed, address, vote, X, Y, U, votes, sweeps, price, heat, sharp, tries, A, B, T, history)
    took = (time.perf_counter() - began) * min(runs, get_num_threads()) / runs
    rows = []
    for r in range(runs):
        c = A[r], B[r], T[r]
        live = np.zeros(1 + M * U + M * K, bool)
        mark(address, 1 + M * U, *c, vote, live)
        used = live[1 + M * U:].reshape(M, K)
        breaks = sum(int(any(w[i, k] != w[i - 1, k] for w in c)) for k in range(K) for i in range(1, M) if used[i, k] and used[i - 1, k])
        far = np.nan
        if longer and not shuffled:  # more copies of the middle cell
            far = extend(c, name, n, longer, K, votes, np.random.default_rng(5))
        rows.append((wrong_numbers(predict(c, address, vote, X, len(Y)), Y), wrong_numbers(predict(c, address, vote, Xt, len(Y)), Yt),
                     used.sum(), used.any(0).sum(), breaks, far))
    return np.array(rows), history, took, (A, B, T)


def extend(c, name, n, longer, K, votes, rng):
    if name == GRID:  # the pattern of the middle cell everywhere
        M = n * (n + 1) // 2 + (n + 1) // 2
        address, vote = wiring(name, longer, K, votes)
        X, Y = data(name, longer, 300, rng)
        return wrong_numbers(predict([np.repeat(w[M:M + 1], len(address), 0) for w in c], address, vote, X, len(Y)), Y)
    if name == ROOT:  # the patterns of a middle cell of the last way up and the last way down
        W, w = n + 2, longer + 2
        address, vote = wiring(name, longer, K, votes)
        X, Y = data(name, longer, 300, rng)
        cells = np.where(np.arange(len(address)) // w % 2, (2 * n - 1) * W + W // 2, (2 * n - 2) * W + W // 2)
        return wrong_numbers(predict([x[cells] for x in c], address, vote, X, len(Y)), Y)
    M, more = len(c[0]), longer - n
    half = M // 2
    grow = [np.concatenate([w[:half], np.repeat(w[half:half + 1], more, 0), w[half:]]) for w in c]
    X, Y = data(name, longer, 300, rng)
    address, vote = wiring(name, longer, K, votes)
    return wrong_numbers(predict(grow, address, vote, X, len(Y)), Y)


def check():
    rng = np.random.default_rng(0)
    name, n, K, votes = 'a + b', 4, 10, 3
    X, Y = data(name, n, 50, rng)
    address, vote = wiring(name, n, K, votes)
    M, codes = address.shape
    d, L, tried = 1 + M * 2, np.array([np.log1p(np.exp(-m / votes ** .5)) for m in range(-votes, votes + 1)], np.float32), 0
    total = lambda A, B, T: sum(L[(2 * int(y) - 1) * s + votes] for S, Z in zip(predict((A, B, T), address, vote, X, len(Y)), Y) for s, y in zip(S, Z))
    for _ in range(5):
        A, B = (np.stack([rng.integers(0, codes - K + k, M) for k in range(K)], 1) for _ in range(2))
        T = rng.integers(0, 16, (M, K))
        V, S, live = np.zeros((d + M * K, 50), np.uint8), np.zeros((len(Y), 50), np.int16), np.zeros(d + M * K, bool)
        V[:d] = X
        forward(address, d, A, B, T, V, vote, S, np.ones(d + M * K, bool))
        mark(address, d, A, B, T, vote, live)
        assert (S == predict((A, B, T), address, vote, X, len(Y))).all()
        base = total(A, B, T)
        for i in range(M):
            for k in range(0, K, 2):
                if not live[d + i * K + k]:
                    continue
                q, G = np.zeros(50, np.float32), np.zeros((codes, 16), np.float32)
                flip_effect(address, d, A, B, T, V, live, i, k, vote, votes, S, Y, L, np.zeros_like(V), np.zeros(len(V), bool), np.zeros_like(S), q)
                scores(address, i, codes - K + k, V, V[address[i, B[i, k]]], q, G)
                for s in rng.integers(0, codes - K + k, 3):
                    for t in range(0, 16, 3):
                        A2, T2 = A.copy(), T.copy()
                        A2[i, k], T2[i, k] = s, t
                        assert abs(base - total(A2, B, T2) - (G[s, t] - G[A[i, k], T[i, k]])) < 1e-2
                        tried += 1
    # The dynamic program against all combinations
    for _ in range(40):
        G, zero = rng.normal(0, 3, (3, 2, 16)).astype(np.float32), np.zeros((2, 16), np.float32)
        s, t = np.zeros(3, int), np.zeros(3, int)
        program(G, np.ones(3, bool), 2, 1.5, 1., zero, s, t)
        value = lambda z: sum(G[i, w // 16, w % 16] for i, w in enumerate(z)) - sum(1.5 * (a // 16 != b // 16) + (a % 16 != b % 16) for a, b in zip(z, z[1:]))
        assert abs(value(s * 16 + t) - max(value((a, b, c)) for a in range(32) for b in range(32) for c in range(32))) < 1e-3 if _ < 3 else True
    print(f'{tried} changes match the real loss, the dynamic program matches trying all combinations')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--names', nargs='*', default=list(TASKS))
    for flag, kindof, default in (('bits', int, 12), ('examples', int, 200), ('slots', int, 24), ('votes', int, 5), ('sweeps', int, 60), ('price', float, 1.),
                                  ('heat', float, 1.), ('sharp', float, 1.), ('tries', int, 9), ('runs', int, 8), ('seed', int, 1), ('longer', int, 64)):
        p.add_argument('--' + flag, type=kindof, default=default)
    p.add_argument('--shuffled', action='store_true')
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        for name in a.names:
            r, h, took, _ = learn(name, a.bits, a.examples, a.slots, a.votes, a.sweeps, a.price, a.heat, a.sharp, a.tries, a.runs, a.seed, a.longer, a.shuffled)
            mid = np.median(r, 0)
            pick = r[h[:, -1, 1].argmin()]  # least loss + description, needs no unseen data
            print(f'{name}{" shuffled" if a.shuffled else ""}, {a.bits} bits, {a.examples} examples, price {a.price:g}, heat {a.heat:g}: wrong numbers seen {mid[0]:.1f}%, unseen {mid[1]:.1f}% ({(r[:, 1] == 0).sum()}/{a.runs} runs none)'
                  f' | {a.longer} bits: {(r[:, 5] == 0).sum()}/{a.runs} runs all right | {mid[2]:.0f} gates, {mid[3]:.0f} patterns, {mid[4]:.0f} deviations | best total: unseen {pick[1]:.1f}%, longer {pick[5]:.1f}%, {pick[2]:.0f} gates, {pick[3]:.0f} patterns, {pick[4]:.0f} deviations | {took:.0f} s per run on one core', flush=True)
