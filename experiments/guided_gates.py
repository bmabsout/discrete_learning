"""
Does an exact signal beat random flips on circuits of two-input gates?

Same circuits, price and cooling as minimal_circuits.py. Instead of trying one random
change, a guided step takes one gate and gets the real effect of all changes of one of its
inputs together with its table (16 tables x all earlier signals) and draws one of them:

  1. flip the gate on all cases and follow the change to the outputs, 64 cases at a time
  2. count, for each earlier signal, the repaired minus broken outputs in the four
     combinations of the two inputs. Every table is a sum over these four counts

  python guided_gates.py check
  python guided_gates.py compare --names 'adder 5 bits' --seconds 5
"""
import argparse
import time

import numpy as np
from numba import njit, prange

import minimal_circuits as mc
import operators  # registers the larger problems


@njit(cache=True)
def value(t, a, b):
    r = np.uint64(0)
    if t & 1:
        r |= ~a & ~b
    if t & 2:
        r |= a & ~b
    if t & 4:
        r |= ~a & b
    if t & 8:
        r |= a & b
    return r


@njit(cache=True)
def simulate(V, d, A, B, T, start):
    for k in range(start, len(A)):
        for w in range(V.shape[1]):
            V[d + k, w] = value(T[k], V[A[k], w], V[B[k], w])


@njit(cache=True)
def live_size(d, A, B, T, O, used):
    used[:] = False
    for o in O:
        used[o] = True
    size = 0
    for k in range(len(A) - 1, -1, -1):
        if used[d + k]:
            c = mc.kind(T[k])
            size += c == 3
            if c & 1:
                used[A[k]] = True
            if c & 2:
                used[B[k]] = True
    return size


@njit(cache=True)
def table_scores(V, d, A, B, T, O, Y, mask, k, side, price, size, used, scores, F, moved, tmp):
    """scores[s, t]: loss change if input `side` of gate k becomes signal s and its table becomes t"""
    K, W, m, n = len(A), V.shape[1], len(O), d + k
    other = B[k] if side == 0 else A[k]
    moved[:] = False
    moved[d + k] = True
    for w in range(W):
        F[d + k, w] = ~np.uint64(0)
    for j in range(k + 1, K):
        if used[d + j] and (moved[A[j]] or moved[B[j]]):
            some = np.uint64(0)
            for w in range(W):
                a, b = V[A[j], w], V[B[j], w]
                if moved[A[j]]:
                    a ^= F[A[j], w]
                if moved[B[j]]:
                    b ^= F[B[j], w]
                F[d + j, w] = value(T[j], a, b) ^ V[d + j, w]
                some |= F[d + j, w]
            moved[d + j] = some != 0
    # gain1[s, vs, vo]: repaired outputs if the gate gives 1 there, gain0: if it gives 0
    scores[:n] = 0
    c1, c0 = np.zeros((n, 2), np.int64), np.zeros((n, 2), np.int64)
    t1, t0 = np.zeros(2, np.int64), np.zeros(2, np.int64)
    for o in range(m):
        if not moved[O[o]]:
            continue
        for w in range(W):
            f = F[O[o], w] & mask[w]
            if not f:
                continue
            bad, z, me = V[O[o], w] ^ Y[o, w], V[other, w], V[d + k, w]
            for vo in range(2):
                here = f & (z if vo else ~z)
                for now in range(2):
                    # now = old value of the gate: it changes only where the new table differs
                    part = here & (me if now else ~me)
                    if not part:
                        continue
                    fix, spoil = part & bad, part & ~bad
                    total = t0 if now else t1
                    cell = c0 if now else c1
                    total[vo] += np.int64(mc.popcount(fix)) - np.int64(mc.popcount(spoil))
                    for s in range(n):
                        cell[s, vo] += np.int64(mc.popcount(fix & V[s, w])) - np.int64(mc.popcount(spoil & V[s, w]))
    # Sizes: they depend on which inputs the table uses
    a_old, b_old, t_old = A[k], B[k], T[k]
    T[k] = 0
    size_none = live_size(d, A, B, T, O, tmp)
    T[k] = 12 if side == 0 else 10
    size_other = live_size(d, A, B, T, O, tmp)
    for s in range(n):
        if side == 0:
            A[k] = s
        else:
            B[k] = s
        T[k] = 10 if side == 0 else 12
        size_s = live_size(d, A, B, T, O, tmp)
        T[k] = 8
        size_both = live_size(d, A, B, T, O, tmp)
        for t in range(16):
            gain = 0
            for vs in range(2):
                for vo in range(2):
                    bit = (vs + 2 * vo) if side == 0 else (vo + 2 * vs)
                    if (t >> bit) & 1:
                        gain += c1[s, vo] if vs else t1[vo] - c1[s, vo]
                    else:
                        gain += c0[s, vo] if vs else t0[vo] - c0[s, vo]
            kind = mc.kind(t)
            uses_s, uses_other = (kind & 1, kind & 2) if side == 0 else (kind & 2, kind & 1)
            new = size_both if kind == 3 else size_s if uses_s else size_other if uses_other else size_none
            scores[s, t] = price * (new - size) - gain
    A[k], B[k], T[k] = a_old, b_old, t_old


@njit(cache=True)
def draw_guided(seed, X, Y, mask, A, B, T, O, price, hot, cold, steps):
    np.random.seed(seed)
    d, K, m, W = X.shape[0], len(A), len(O), X.shape[1]
    V, F = np.zeros((d + K, W), np.uint64), np.zeros((d + K, W), np.uint64)
    V[:d] = X
    A, B, T, O = A.copy(), B.copy(), T.copy(), O.copy()
    used, tmp, moved = np.zeros(d + K, np.bool_), np.zeros(d + K, np.bool_), np.zeros(d + K, np.bool_)
    scores = np.zeros((d + K, 16))
    simulate(V, d, A, B, T, 0)
    size, wrong = live_size(d, A, B, T, O, used), 0

    def errors(o, s):
        e = 0
        for w in range(W):
            e += np.int64(mc.popcount((V[s, w] ^ Y[o, w]) & mask[w]))
        return e
    for o in range(m):
        wrong += errors(o, O[o])
    best = (wrong, size, 0, A.copy(), B.copy(), T.copy(), O.copy())
    for step in range(steps):
        heat = hot * (cold / hot) ** (step / steps)
        k = np.random.randint(K + 1)
        if k < K and not used[d + k]:  # nothing depends on it: any change is free
            what = np.random.randint(3)
            if what == 0:
                A[k] = np.random.randint(d + k)
            elif what == 1:
                B[k] = np.random.randint(d + k)
            else:
                T[k] ^= 1 << np.random.randint(4)
            continue
        if k == K:
            o, s = np.random.randint(m), np.random.randint(d + K)
            old = O[o]
            simulate(V, d, A, B, T, 0) if s >= d and not used[s] else None
            O[o] = s
            new_size = live_size(d, A, B, T, O, tmp)
            change = errors(o, s) - errors(o, old)
            if np.random.random() < np.exp(-(change + price * (new_size - size)) / heat):
                wrong, size = wrong + change, new_size
                used[:] = tmp
            else:
                O[o] = old
        else:
            # Unused gates may be stale, and any of them can become an input
            for j in range(k):
                if not used[d + j]:
                    for w in range(W):
                        V[d + j, w] = value(T[j], V[A[j], w], V[B[j], w])
            side = np.random.randint(2)
            table_scores(V, d, A, B, T, O, Y, mask, k, side, price, size, used, scores, F, moved, tmp)
            low = np.inf
            for s in range(d + k):
                for t in range(16):
                    low = min(low, scores[s, t])
            z, bs, bt = 0., 0, 0
            for s in range(d + k):
                for t in range(16):
                    f = (scores[s, t] - low) / heat
                    if f < 15:
                        p = np.exp(-f)
                        z += p
                        if np.random.random() * z < p:
                            bs, bt = s, t
            delta = scores[bs, bt]
            if side == 0:
                A[k] = bs
            else:
                B[k] = bs
            T[k] = bt
            new_size = live_size(d, A, B, T, O, used)
            wrong += np.int64(np.round(delta - price * (new_size - size)))
            size = new_size
            simulate(V, d, A, B, T, k)
        if wrong < best[0] or (price > 0 and wrong == best[0] and size < best[1]):
            best = (wrong, size, step, A.copy(), B.copy(), T.copy(), O.copy())
    return best


@njit(parallel=True, cache=True)
def many(seeds, X, Y, mask, A, B, T, O, price, hot, cold, steps, sizes, wrongs, outA, outB, outT, outO):
    for i in prange(len(seeds)):
        wrongs[i], sizes[i], _, outA[i], outB[i], outT[i], outO[i] = draw_guided(
            seeds[i], X, Y, mask, A[i], B[i], T[i], O[i], price, hot, cold, steps)


def run(X, Y, K, method, n, seed, steps, price=1., hot=2., cold=.15):
    start = mc.random_circuits(np.random.default_rng(seed), n, X.shape[1], K, Y.shape[1])
    if method == 'random':
        return mc.run_drawn(X, Y, start, seed, steps, price=price, hot=hot, cold=cold)
    (x, mask), (y, _) = mc.words(X), mc.words(Y)
    sizes, wrongs = np.zeros(n, np.int64), np.zeros(n, np.int64)
    out = tuple(np.zeros_like(c) for c in start)
    many(np.arange(n) + 1000 * seed, x, y, mask, *start, price, hot, cold, steps, sizes, wrongs, *out)
    return wrongs, sizes, out


def check():
    X, Y = mc.adder(2)
    (x, mask), (y, _) = mc.words(X), mc.words(Y)
    d, K, m, tried = 4, 10, 3, 0
    cost = lambda c: np.array(mc.measure(X, Y, tuple(p[None] for p in c)))[:, 0]
    for i in range(8):
        A, B, T, O = (p[0] for p in mc.random_circuits(np.random.default_rng(i), 1, d, K, m))
        V, F = np.zeros((d + K, 1), np.uint64), np.zeros((d + K, 1), np.uint64)
        V[:d] = x
        simulate(V, d, A, B, T, 0)
        used, tmp, moved, scores = np.zeros(d + K, bool), np.zeros(d + K, bool), np.zeros(d + K, bool), np.zeros((d + K, 16))
        size = live_size(d, A, B, T, O, used)
        base = cost((A, B, T, O))
        assert size == base[1]
        for k in range(K):
            for side in (0, 1):
                table_scores(V, d, A, B, T, O, y, mask, k, side, 1., size, used, scores, F, moved, tmp)
                for s in range(d + k):
                    for t in range(16):
                        c = [A.copy(), B.copy(), T.copy(), O]
                        c[side][k], c[2][k] = s, t
                        assert (cost(c) - base).sum() == scores[s, t]
                        tried += 1
    wrong, size, out = run(X, Y, 12, 'guided', 16, 0, 5000)
    real = mc.measure(X, Y, out)
    assert (wrong == real[0]).all() and (size == real[1]).all()
    print(f'{tried} changes: the scores always equal re-evaluation. Searches keep correct books')


def compare(names, seconds, n, hots, price, seed, methods):
    print(f'{n} runs of {seconds:g} s for each method, price {price:g} per gate')
    for name in names:
        make, hand, K = mc.PROBLEMS[name]
        X, Y = make()
        print(f'{name} ({hand} gates by hand)', flush=True)
        for hot in hots:
            for method in methods:
                trial = 50000 if method == 'random' else 1000
                run(X, Y, K, method, 4, 9, 10, price, hot)
                start = time.perf_counter()
                run(X, Y, K, method, 4, 9, trial, price, hot)
                steps = int(seconds * trial / (time.perf_counter() - start))
                start = time.perf_counter()
                wrong, size, _ = run(X, Y, K, method, n, seed, steps, price, hot, .15 * price)
                took, ok = (time.perf_counter() - start) / np.ceil(n / 4), size[wrong == 0]
                text = 'none' if not len(ok) else f'{ok.min():3} best, {np.median(ok):3.0f} middle gates'
                print(f'  heat {hot:3g} {method:7} {len(ok):3}/{n} correct | {text:26} | median {np.median(wrong):4.0f} wrong bits | {steps / 1e3:6.0f}k steps, {took:4.1f} s per run', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'compare'])
    p.add_argument('--names', nargs='*', default=['adder 4 bits', 'adder 5 bits', 'multiplier 3x3'])
    p.add_argument('--methods', nargs='*', default=['random', 'guided'])
    p.add_argument('--seconds', type=float, default=5.)
    p.add_argument('--runs', type=int, default=16)
    p.add_argument('--hot', type=float, nargs='*', default=[2.])
    p.add_argument('--price', type=float, default=1.)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    check() if a.mode == 'check' else compare(a.names, a.seconds, a.runs, a.hot, a.price, a.seed, a.methods)
