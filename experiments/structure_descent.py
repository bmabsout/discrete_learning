"""
Descent over bits and structure: one rule that learns redundant circuits for any task.

A wide circuit of two-input gates. Several gates vote on each output bit, and the loss is a
smooth function of the count of votes, so partial progress is visible.

The derivative. For a gate g and a case c let q(c) be how much the loss drops if g gives 1
instead of 0 there, found by flipping g and following the change to the votes. For a wire s
that g could read next to its other input o,

    Q[s, i, j] = sum of q(c) over the cases with s = i and o = j

is the derivative of the loss with respect to structure: a gate with truth table t on (s, o)
gives the loss  const - sum of t[i, j] * Q[s, i, j].  The best table is simply 1 where Q > 0,
so four numbers per wire cover all rewirings, all gate types, removing a gate (a constant or
a plain wire) and adding one (a constant that becomes a gate), each with a price per gate.

One sweep takes a step for every gate in turn. Gates that nothing uses are not updated but
re-drawn at random: they are free trial structure that others can connect to.

The parallel form (--parallel) is the usual recipe of deep learning: one forward pass, one
backward pass with the Boolean chain rule for q of all gates, the structure gradient of all
gates as one matrix product q V', then a step for the percentage of gates that gain most.

  python structure_descent.py check
  python structure_descent.py learn [--names 'square root 8' ...] [--votes 8] [--gates 300]
"""
import argparse
import math
import time

import numpy as np
from numba import get_num_threads, njit, prange


@njit(cache=True, fastmath=True)
def gate(t, a, b, out):
    # Truth table as a polynomial over bits: c0 ^ c1 a ^ c2 b ^ c3 ab
    t0, t1, t2, t3 = t & 1, (t >> 1) & 1, (t >> 2) & 1, (t >> 3) & 1
    c0, c1, c2, c3 = np.uint8(t0), np.uint8(t0 ^ t1), np.uint8(t0 ^ t2), np.uint8(t0 ^ t1 ^ t2 ^ t3)
    for c in range(len(out)):
        out[c] = c0 ^ (c1 & a[c]) ^ (c2 & b[c]) ^ (c3 & a[c] & b[c])


@njit(cache=True)
def kind(t):
    if t == 0 or t == 15:
        return 0
    if t == 10 or t == 5:
        return 1
    if t == 12 or t == 3:
        return 2
    return 3


@njit(cache=True)
def liveness(d, A, B, T, first, live):
    """Marks what the votes depend on, returns the number of real gates in use"""
    live[:] = False
    live[d + first:] = True
    size = 0
    for k in range(len(A) - 1, -1, -1):
        if live[d + k]:
            q = kind(T[k])
            size += q == 3
            if q & 1:
                live[A[k]] = True
            if q & 2:
                live[B[k]] = True
    return size


@njit(cache=True, fastmath=True)
def flip_effect(d, A, B, T, V, live, g, first, votes, S, Y, L, D, moved, shift, q):
    """q[c]: loss with output 0 minus loss with output 1, for gate g"""
    K, C, J = len(A), V.shape[1], len(Y)
    moved[:] = False
    moved[d + g] = True
    D[d + g] = 1
    shift[:] = 0
    touched = np.zeros(J, np.bool_)
    for k in range(g, K):
        if k > g:
            if not live[d + k] or not (moved[A[k]] or moved[B[k]]):
                continue
            t = T[k]
            c1, c2, c3 = np.uint8((t ^ (t >> 1)) & 1), np.uint8((t ^ (t >> 2)) & 1), np.uint8((t ^ (t >> 1) ^ (t >> 2) ^ (t >> 3)) & 1)
            a, b, out = V[A[k]], V[B[k]], D[d + k]
            some = np.uint8(0)
            ma, mb = np.uint8(moved[A[k]]), np.uint8(moved[B[k]])
            da, db = D[A[k]], D[B[k]]
            for c in range(C):  # exact, also if both inputs change together
                x, y = da[c] & ma, db[c] & mb
                out[c] = (c1 & x) ^ (c2 & y) ^ (c3 & ((x & b[c]) ^ (a[c] & y) ^ (x & y)))
                some |= out[c]
            moved[d + k] = some != 0
        if k >= first and moved[d + k]:
            j = (k - first) // votes
            touched[j] = True
            v, e = V[d + k], D[d + k]
            for c in range(C):
                shift[j, c] += np.int16(e[c]) * (2 - 4 * np.int16(v[c]))
    q[:] = 0
    for j in range(J):
        if touched[j]:
            for c in range(C):
                y = 2 * np.int16(Y[j, c]) - 1
                q[c] += L[y * S[j, c] + votes] - L[y * (S[j, c] + shift[j, c]) + votes]
    v = V[d + g]
    for c in range(C):
        if v[c]:
            q[c] = -q[c]


@njit(cache=True, fastmath=True)
def structure_gradient(V, n, o, q, Q):
    """Q[s, i, j] for all wires s < n next to the other input o"""
    C = V.shape[1]
    z = V[o]
    q1 = np.empty(C, np.float32)
    all0 = all1 = np.float32(0)
    for c in range(C):
        q1[c] = q[c] * z[c]
        all1 += q1[c]
        all0 += q[c]
    all0 -= all1
    for s in range(n):
        v, x, y = V[s], np.float32(0), np.float32(0)
        for c in range(C):
            m = np.float32(v[c])
            x += q[c] * m
            y += q1[c] * m
        Q[s, 1, 1] = y
        Q[s, 1, 0] = x - y
        Q[s, 0, 1] = all1 - y
        Q[s, 0, 0] = all0 - (x - y)


@njit(cache=True, fastmath=True)
def forward(d, A, B, T, V, first, votes, S, start):
    for k in range(start, len(A)):
        gate(T[k], V[A[k]], V[B[k]], V[d + k])
    S[:] = 0
    for k in range(first, len(A)):
        j = (k - first) // votes
        for c in range(V.shape[1]):
            S[j, c] += 2 * np.int16(V[d + k, c]) - 1


@njit(cache=True)
def wrong_bits(S, Y):
    e = 0
    for j in range(len(Y)):
        for c in range(Y.shape[1]):
            e += (S[j, c] > 0) != Y[j, c] or S[j, c] == 0
    return e


@njit(cache=True, fastmath=True)
def descend(seed, X, Y, K, votes, sweeps, batch, price, heat, sharp, wires, A, B, T, history):
    """
    wires False: a control that only changes gate types and keeps the random wiring.
    X (inputs, cases), Y (outputs, cases). price: per gate in use, growing from 0 to price[1]
    over the last part. heat: loss units of noise on the choice, cooling to 0.
    """
    np.random.seed(seed)
    d, J, N = len(X), len(Y), X.shape[1]
    C, first = min(batch, N), K - J * votes
    V, D = np.zeros((d + K, C), np.uint8), np.zeros((d + K, C), np.uint8)
    S, shift, y = np.zeros((J, C), np.int16), np.zeros((J, C), np.int16), np.zeros((J, C), np.uint8)
    live, moved = np.zeros(d + K, np.bool_), np.zeros(d + K, np.bool_)
    q, Q = np.zeros(C, np.float32), np.zeros((d + K, 2, 2), np.float32)
    L = np.zeros(2 * votes + 1, np.float32)  # logistic loss of the margin of the vote
    for m in range(-votes, votes + 1):
        L[m + votes] = np.log1p(np.exp(-m * sharp / votes ** .5))
    size = liveness(d, A, B, T, first, live)
    for sweep in range(sweeps):
        f = sweep / sweeps
        h = heat * max(0., 1 - f / .8)
        cost = price * min(1., max(0., (f - .4) / .4))
        if C < N:
            pick = np.random.randint(0, N, C)
            for i in range(d):
                for c in range(C):
                    V[i, c] = X[i, pick[c]]
            for j in range(J):
                for c in range(C):
                    y[j, c] = Y[j, pick[c]]
        elif sweep == 0:
            V[:d], y[:] = X, Y
        for k in range(K):  # new trial structure
            if wires and not live[d + k]:
                A[k], B[k], T[k] = np.random.randint(d + k), np.random.randint(d + k), np.random.randint(1, 15)
        forward(d, A, B, T, V, first, votes, S, 0)
        history[sweep, 0], history[sweep, 1] = wrong_bits(S, y) / (J * C), size
        for g in np.random.permutation(K):
            if not live[d + g]:
                continue
            flip_effect(d, A, B, T, V, live, g, first, votes, S, y, L, D, moved, shift, q)
            side = np.random.randint(2)
            o = B[g] if side == 0 else A[g]
            n = d + g
            structure_gradient(V, n, o, q, Q)
            best, bs, bt = -np.inf, 0, 0
            now = A[g] if side == 0 else B[g]
            for s in range(0 if wires else now, n if wires else now + 1):
                noise = -np.log(-np.log(np.random.random())) * h if h > 0 else np.random.random() * 1e-4
                for t in range(16):  # bit i + 2 j of the table for s = i, other = j
                    gain = noise if wires or h == 0 else -np.log(-np.log(np.random.random())) * h
                    if t & 1:
                        gain += Q[s, 0, 0]
                    if t & 2:
                        gain += Q[s, 1, 0]
                    if t & 4:
                        gain += Q[s, 0, 1]
                    if t & 8:
                        gain += Q[s, 1, 1]
                    if kind(t) == 3:
                        gain -= cost
                    if gain > best:
                        best, bs, bt = gain, s, t
            if side == 0:
                A[g] = bs
            else:
                B[g] = bs
                bt = (bt & 9) | ((bt & 2) << 1) | ((bt & 4) >> 1)
            T[g] = bt
            # Make the step: update everything that reads this gate
            moved[:] = False
            moved[d + g] = True
            gate(T[g], V[A[g]], V[B[g]], V[d + g])
            for k in range(g + 1, K):
                if moved[A[k]] or moved[B[k]]:
                    gate(T[k], V[A[k]], V[B[k]], V[d + k])
                    moved[d + k] = True
            S[:] = 0
            for k in range(first, K):
                j = (k - first) // votes
                for c in range(C):
                    S[j, c] += 2 * np.int16(V[d + k, c]) - 1
            size = liveness(d, A, B, T, first, live)


@njit(cache=True, fastmath=True)
def backward(d, A, B, T, V, live, first, votes, S, Y, L, E):
    """
    E[k, c]: change of the loss if signal k flips, by the chain rule: the sum over the readers
    that would flip along. One pass for all gates. Exact unless paths meet again.
    """
    K, C = len(A), V.shape[1]
    E[:] = 0
    for k in range(K - 1, -1, -1):
        e, v = E[d + k], V[d + k]
        if k >= first:
            j = (k - first) // votes
            for c in range(C):
                y = 2 * np.int16(Y[j, c]) - 1
                e[c] += L[y * (S[j, c] + 2 - 4 * np.int16(v[c])) + votes] - L[y * S[j, c] + votes]
        if not live[d + k]:
            continue
        t = T[k]
        c1, c2, c3 = np.uint8((t ^ (t >> 1)) & 1), np.uint8((t ^ (t >> 2)) & 1), np.uint8((t ^ (t >> 1) ^ (t >> 2) ^ (t >> 3)) & 1)
        a, b, ea, eb = V[A[k]], V[B[k]], E[A[k]], E[B[k]]
        for c in range(C):
            ea[c] += e[c] * np.float32(c1 ^ (c3 & b[c]))
            eb[c] += e[c] * np.float32(c2 ^ (c3 & a[c]))


@njit(cache=True, fastmath=True)
def choose(g, n, x, y, all1, all0, now, table, cost, h):
    """Best wire and table for gate g from its row of the matrix products, and the gain over now"""
    best, bs, bt, was = np.float32(-1e30), 0, 0, np.float32(0)
    for s in range(n):
        q11, q10 = y[s], x[s] - y[s]
        q01, q00 = all1 - q11, all0 - q10
        noise = np.float32(-np.log(-np.log(np.random.random())) * h) if h > 0 else np.float32(0)
        gain, t = np.float32(0), 0
        if q00 > 0:
            gain += q00
            t |= 1
        if q10 > 0:
            gain += q10
            t |= 2
        if q01 > 0:
            gain += q01
            t |= 4
        if q11 > 0:
            gain += q11
            t |= 8
        if cost > 0 and kind(t) == 3:
            gain -= cost
            for u, z in ((0, np.float32(0)), (15, q00 + q01 + q10 + q11), (10, q10 + q11), (5, q00 + q01), (12, q01 + q11), (3, q00 + q10)):
                if z > gain:
                    gain, t = z, u
        if s == now:
            was = (q00 if table & 1 else 0) + (q10 if table & 2 else 0) + (q01 if table & 4 else 0) + (q11 if table & 8 else 0)
            if kind(table) == 3:
                was -= cost
        if gain + noise > best:
            best, bs, bt = gain + noise, s, t
    return best - was, bs, bt


@njit(cache=True, fastmath=True)
def total_loss(S, Y, L, votes):
    e = np.float32(0)
    for j in range(len(Y)):
        for c in range(Y.shape[1]):
            e += L[(2 * np.int16(Y[j, c]) - 1) * S[j, c] + votes]
    return e


@njit(cache=True, fastmath=True)
def descend_parallel(seed, X, Y, K, votes, steps, batch, price, heat, sharp, ratio, exact, verify, A, B, T, history):
    """All gates get their gradient from the same state, the share `ratio` with most gain moves"""
    np.random.seed(seed)
    d, J, N = len(X), len(Y), X.shape[1]
    C, first = min(batch, N), K - J * votes
    V, D = np.zeros((d + K, C), np.uint8), np.zeros((d + K, C), np.uint8)
    S, shift, y = np.zeros((J, C), np.int16), np.zeros((J, C), np.int16), np.zeros((J, C), np.uint8)
    live, moved = np.zeros(d + K, np.bool_), np.zeros(d + K, np.bool_)
    E, F = np.zeros((d + K, C), np.float32), np.zeros((d + K, C), np.float32)
    q, qz = np.zeros((K, C), np.float32), np.zeros((K, C), np.float32)
    L = np.zeros(2 * votes + 1, np.float32)
    for m in range(-votes, votes + 1):
        L[m + votes] = np.log1p(np.exp(-m * sharp / votes ** .5))
    gain, wire, table, side = np.zeros(K), np.zeros(K, np.int64), np.zeros(K, np.int64), np.zeros(K, np.int64)
    size = liveness(d, A, B, T, first, live)
    for step in range(steps):
        f = step / steps
        h, cost = heat * max(0., 1 - f / .8), price * min(1., max(0., (f - .4) / .4))
        for c in range(C):
            i = np.random.randint(N) if C < N else c
            V[:d, c] = X[:, i]
            y[:, c] = Y[:, i]
        for k in range(K):
            if not live[d + k]:
                A[k], B[k], T[k] = np.random.randint(d + k), np.random.randint(d + k), np.random.randint(1, 15)
        forward(d, A, B, T, V, first, votes, S, 0)
        history[step, 0], history[step, 1] = wrong_bits(S, y) / (J * C), size
        if not exact:
            backward(d, A, B, T, V, live, first, votes, S, y, L, E)
        n = 0
        for g in range(K):
            if live[d + g]:
                side[g] = np.random.randint(2)
                o = V[B[g] if side[g] == 0 else A[g]]
                if exact:
                    flip_effect(d, A, B, T, V, live, g, first, votes, S, y, L, D, moved, shift, q[n])
                else:
                    e, v = E[d + g], V[d + g]
                    for c in range(C):  # loss with output 0 minus loss with output 1
                        q[n, c] = e[c] * (2 * np.float32(v[c]) - 1)
                for c in range(C):
                    qz[n, c] = q[n, c] * o[c]
                n += 1
        for i in range(d + K):
            for c in range(C):
                F[i, c] = V[i, c]
        P, R = np.dot(q[:n], F.T), np.dot(qz[:n], F.T)  # the gradient over all structure
        n = 0
        for g in range(K):
            gain[g] = 0
            if live[d + g]:
                all1 = qz[n].sum()
                t = T[g] if side[g] == 0 else (T[g] & 9) | ((T[g] & 2) << 1) | ((T[g] & 4) >> 1)
                gain[g], wire[g], table[g] = choose(g, d + g, P[n], R[n], all1, q[n].sum() - all1, A[g] if side[g] == 0 else B[g], t, cost, h)
                n += 1
        count = max(1, int(ratio * n * (1 - f) + .5))
        order = np.argsort(-gain)
        before = total_loss(S, y, L, votes) + cost * size
        A0, B0, T0 = A.copy(), B.copy(), T.copy()
        while True:  # with verify: take fewer gates until the loss really goes down
            for g in order[:count]:
                if gain[g] > 0:
                    if side[g] == 0:
                        A[g], T[g] = wire[g], table[g]
                    else:
                        B[g], T[g] = wire[g], (table[g] & 9) | ((table[g] & 2) << 1) | ((table[g] & 4) >> 1)
            size = liveness(d, A, B, T, first, live)
            if not verify:
                break
            forward(d, A, B, T, V, first, votes, S, 0)
            if total_loss(S, y, L, votes) + cost * size <= before + h:
                break
            A[:], B[:], T[:] = A0, B0, T0
            if count == 1:
                size = liveness(d, A, B, T, first, live)
                break
            count //= 2


@njit(parallel=True, cache=True)
def many_parallel(seeds, X, Y, K, votes, steps, batch, price, heat, sharp, ratio, exact, verify, A, B, T, history):
    for i in prange(len(seeds)):
        descend_parallel(seeds[i], X, Y, K, votes, steps, batch, price, heat, sharp, ratio, exact, verify, A[i], B[i], T[i], history[i])


@njit(parallel=True, cache=True)
def many(seeds, X, Y, K, votes, sweeps, batch, price, heat, sharp, wires, A, B, T, history):
    for i in prange(len(seeds)):
        descend(seeds[i], X, Y, K, votes, sweeps, batch, price, heat, sharp, wires, A[i], B[i], T[i], history[i])


def predict(circuit, X, votes, J):
    """Plain evaluation: votes for each output"""
    A, B, T = circuit
    V = list(X.astype(bool))
    for a, b, t in zip(A, B, T):
        V.append((int(t) >> (V[a] + 2 * V[b].astype(int))) & 1 == 1)
    return np.stack(V[-J * votes:]).reshape(J, votes, -1).sum(1) * 2 - votes


# ------------------------------------------------- tasks: functions of whole numbers

TASKS = {  # name: (bits of each input, function, output bits)
    'square root 6': ([6], lambda a: math.isqrt(a), 3), 'square root 8': ([8], lambda a: math.isqrt(a), 4),
    'square root 10': ([10], lambda a: math.isqrt(a), 5), 'square root 12': ([12], lambda a: math.isqrt(a), 6),
    'divide 4': ([4, 4], lambda a, b: a // b if b else 0, 4), 'gcd 4': ([4, 4], math.gcd, 4),
    'multiply 4': ([4, 4], lambda a, b: a * b, 8), 'add 5': ([5, 5], lambda a, b: a + b, 6)}


def data(name):
    if name == 'digits':  # 1797 handwritten digits of 8 x 8 pixels, each pixel as 3 bits, one output per class
        from sklearn.datasets import load_digits
        x, y = load_digits(return_X_y=True)
        return np.concatenate([x > t for t in (3, 7, 11)], 1).T.astype(np.uint8), (y == np.arange(10)[:, None]).astype(np.uint8)
    widths, f, J = TASKS[name]
    N = sum(widths)
    X = ((np.arange(2 ** N) >> np.arange(N)[:, None]) & 1).astype(np.uint8)
    numbers, at = [], 0
    for w in widths:
        numbers.append((2 ** np.arange(w)) @ X[at:at + w].astype(int))
        at += w
    Y = np.array([f(*map(int, v)) for v in zip(*numbers)])
    return X, ((Y >> np.arange(J)[:, None]) & 1).astype(np.uint8)


def learn(name, K, votes, sweeps, batch, price, heat, sharp, runs, seed=1, share=1., wires=True, ratio=0., exact=False, verify=False):
    X, Y = data(name)
    order = np.random.default_rng(seed).permutation(X.shape[1])
    seen, new = np.split(order, [int(share * len(order))])
    d, J = len(X), len(Y)
    K = K + J * votes
    rng = np.random.default_rng(seed)
    A = np.stack([rng.integers(0, d + k, runs) for k in range(K)], 1)
    B = np.stack([rng.integers(0, d + k, runs) for k in range(K)], 1)
    T, history = rng.integers(1, 15, (runs, K)), np.zeros((runs, sweeps, 2))
    start = time.perf_counter()
    args = np.arange(runs) + 1000 * seed, np.ascontiguousarray(X[:, seen]), np.ascontiguousarray(Y[:, seen]), K, votes, sweeps, batch, price, heat, sharp
    many_parallel(*args, ratio, exact, verify, A, B, T, history) if ratio else many(*args, wires, A, B, T, history)
    took = (time.perf_counter() - start) * min(runs, get_num_threads()) / runs
    errors, sizes = [], []
    for i in range(runs):
        S = predict((A[i], B[i], T[i]), X, votes, J)
        bad = ((S > 0) != Y) | (S == 0)
        if name == 'digits':  # the class with most votes
            bad = np.repeat((S.argmax(0) != Y.argmax(0))[None], J, 0) * (np.arange(J) == 0)[:, None]
        errors.append((int(bad[:, seen].sum()), 100 * float(bad[:, new].any(0).mean()) if len(new) else 0.))
        sizes.append(liveness(d, A[i], B[i], T[i], K - J * votes, np.zeros(d + K, bool)))
    return np.array(errors), np.array(sizes), history, took, (A, B, T)


def check():
    """The structure gradient against really making every change"""
    rng, tried = np.random.default_rng(0), 0
    X, Y = data('square root 6')
    d, J, votes, K, sharp = 6, 3, 3, 25, 1.
    first, C = K - J * votes, X.shape[1]
    L = np.array([np.log1p(np.exp(-m * sharp / votes ** .5)) for m in range(-votes, votes + 1)], np.float32)
    total = lambda c: sum(L[(2 * int(y) - 1) * s + votes] for S, Yj in zip(predict(c, X, votes, J), Y) for s, y in zip(S, Yj))
    for _ in range(4):
        A, B = (np.array([rng.integers(0, d + k) for k in range(K)]) for _ in range(2))
        T = rng.integers(0, 16, K)
        V, S = np.zeros((d + K, C), np.uint8), np.zeros((J, C), np.int16)
        V[:d] = X
        forward(d, A, B, T, V, first, votes, S, 0)
        live = np.zeros(d + K, bool)
        liveness(d, A, B, T, first, live)
        base = total((A, B, T))
        for g in range(0, K, 3):
            if not live[d + g]:
                continue
            q, Q = np.zeros(C, np.float32), np.zeros((d + K, 2, 2), np.float32)
            flip_effect(d, A, B, T, V, live, g, first, votes, S, Y, L, np.zeros_like(V), np.zeros(d + K, bool), np.zeros_like(S), q)
            structure_gradient(V, d + g, B[g], q, Q)
            now = -sum(q[V[d + g] == 1])
            for s in rng.integers(0, d + g, 4):
                for t in range(16):
                    A2, T2 = A.copy(), T.copy()
                    A2[g], T2[g] = s, t
                    claimed = -now - sum(Q[s, i, j] for i in (0, 1) for j in (0, 1) if t >> (i + 2 * j) & 1)
                    assert abs(total((A2, B, T2)) - base - claimed) < 1e-2, (total((A2, B, T2)) - base, claimed)
                    tried += 1
    print(f'{tried} changes of wire and gate type: the structure gradient equals the real change of the loss')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--names', nargs='*', default=['square root 8'])
    p.add_argument('--gates', type=int, default=300)
    p.add_argument('--votes', type=int, default=7)
    p.add_argument('--sweeps', type=int, default=300)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--price', type=float, default=0.)
    p.add_argument('--heat', type=float, default=.3)
    p.add_argument('--sharp', type=float, default=1.)
    p.add_argument('--share', type=float, default=1., help='share of the cases to learn from')
    p.add_argument('--fixed-wires', action='store_true')
    p.add_argument('--parallel', type=float, default=0., help='share of gates to change in one step, --sweeps counts steps')
    p.add_argument('--exact', action='store_true', help='with --parallel: exact flips instead of one backward pass')
    p.add_argument('--verify', action='store_true', help='with --parallel: halve the step until the loss goes down')
    p.add_argument('--runs', type=int, default=8)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        for name in a.names:
            e, sizes, h, took, _ = learn(name, a.gates, a.votes, a.sweeps, a.batch, a.price, a.heat, a.sharp, a.runs, a.seed, a.share, not a.fixed_wires, a.parallel, a.exact, a.verify)
            marks = [int(a.sweeps * f) for f in (.02, .1, .3, .6)]
            print(f'{name} gates {a.gates} votes {a.votes} price {a.price:g} heat {a.heat:g}{" fixed wires" if a.fixed_wires else ""}{f" parallel {a.parallel:g} {'exact' if a.exact else 'one pass'}{' verified' if a.verify else ''}, {a.sweeps} steps" if a.parallel else ""}: {(e[:, 0] == 0).sum()}/{a.runs} right on all seen cases, wrong bits {sorted(e[:, 0].tolist())}'
                  + (f', unseen numbers wrong {np.median(e[:, 1]):.1f}%' if a.share < 1 else '')
                  + f' | gates in use {int(sizes.min())} to {int(sizes.max())} | error over time ' + ' '.join(f'{100 * h[:, m, 0].mean():.1f}%' for m in marks) + f' | {took:.0f} s per run on one core', flush=True)
