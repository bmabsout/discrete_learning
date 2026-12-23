"""
Can a loop be discovered instead of given?

A circuit is made of copies of one block of gates. Every input of every copy can be wired to
any input bit or to any output of an earlier copy, and every output bit to any copy. The total
description is what costs: gates of the block (once), and a wire only if it does not follow
the pattern of the copy before it (same signal, moved along by one). So a regular chain is
cheap, but nothing forces it, and any irregular circuit of copies can be written down.

If the wiring found is fully regular, it says how to build the circuit for any length. The
result is then compared with the true rule at lengths far beyond the examples, and for chains
proven by following all states that can occur.

  python discover_repetition.py check
  python discover_repetition.py tasks        with the price on irregular wires
  python discover_repetition.py controls     without it, and with shuffled inputs
"""
import sys
import time

import numpy as np
from numba import njit, prange

import minimal_circuits as mc
from repeating_block import block, pack, show, table

# A wire is (kind, offset): kind < U is input number `kind` at position copy + offset, kind
# U + o is output o of copy + offset. Out of range means constant 0.


@njit(cache=True)
def source(kind, off, c, U, n, M, m):
    p = c + off
    if kind < U:
        return 1 + kind * n + p if 0 <= p < n else 0
    return 1 + U * n + p * m + kind - U if 0 <= p < M else 0


@njit(cache=True)
def evaluate(G, V, U, n, A, B, T, O, kind, off, tk, to, Y, mask, used, alive, last):
    """
    Wrong bits, gates in the block, irregular wires, copies in use. Copies count from 0, output
    bits follow the pattern copy = bit + offset, or bit = the last copy if there is just one.
    """
    M, d, K, m, W = kind.shape[0], kind.shape[1], len(A), len(O), G.shape[1]
    used[:] = False
    # Which copies matter, and which outputs of the block are read at all
    read = np.zeros(m, np.bool_)
    alive[:] = False
    for j in range(len(tk)):
        c = (M - 1 if last else j) + to[j]
        if tk[j] >= U and 0 <= c < M:
            alive[c] = True
            read[tk[j] - U] = True
    changed = True
    while changed:  # wires count only if the block uses that input
        changed = False
        for o in range(m):
            if read[o]:
                used[O[o]] = True
        for k in range(K - 1, -1, -1):
            if used[d + k]:
                q = mc.kind(T[k])
                if q & 1:
                    used[A[k]] = True
                if q & 2:
                    used[B[k]] = True
        for c in range(M - 1, -1, -1):
            if alive[c]:
                for r in range(d):
                    if used[r] and kind[c, r] >= U and 0 <= c + off[c, r] < c:
                        alive[c + off[c, r]] = True
                        if not read[kind[c, r] - U]:
                            read[kind[c, r] - U] = changed = True
    size = irregular = copies = 0
    for k in range(K):
        size += used[d + k] and mc.kind(T[k]) == 3
    for c in range(M):
        if not alive[c]:
            continue
        copies += 1
        for r in range(d):
            if used[r]:
                if c == 0 or not alive[c - 1] or kind[c, r] != kind[c - 1, r] or off[c, r] != off[c - 1, r]:
                    irregular += 1
            V[r] = G[source(kind[c, r], off[c, r], c, U, n, M, m)]
        for k in range(K):
            if used[d + k]:
                for w in range(W):
                    V[d + k, w] = table(T[k], V[A[k], w], V[B[k], w])
        for o in range(m):
            if read[o]:
                G[1 + U * n + c * m + o] = V[O[o]]
    wrong = 0
    for j in range(len(tk)):
        irregular += j == 0 or tk[j] != tk[j - 1] or to[j] != to[j - 1]
        s = source(tk[j], to[j], M - 1 if last else j, U, n, M, m)
        for w in range(W):
            wrong += np.int64(mc.popcount((G[s, w] ^ Y[j, w]) & mask[w]))
    return wrong, size, irregular, copies


@njit(cache=True)
def draw(seed, G, U, n, M, d, m, K, Y, mask, last, price, wire, hot, cold, steps):
    np.random.seed(seed)
    G, J = G.copy(), len(Y)
    A, B, T, O = np.zeros(K, np.int64), np.zeros(K, np.int64), np.random.randint(0, 16, K), np.random.randint(0, d + K, m)
    for k in range(K):
        A[k], B[k] = np.random.randint(d + k), np.random.randint(d + k)
    kind, off, tk, to = np.zeros((M, d), np.int64), np.zeros((M, d), np.int64), np.zeros(J, np.int64), np.zeros(J, np.int64)

    def wire_to(c):
        """A random signal seen from copy c"""
        s = np.random.randint(U + m)
        if s < U:
            return s, np.random.randint(n) - c
        return s, -1 - np.random.randint(max(1, c))
    for c in range(M):
        for r in range(d):
            kind[c, r], off[c, r] = wire_to(c)
    for j in range(J):
        tk[j], to[j] = U + np.random.randint(m), np.random.randint(M) - (M - 1 if last else j)
    used, alive, V = np.zeros(d + K, np.bool_), np.zeros(M, np.bool_), np.zeros((d + K, G.shape[1]), np.uint64)
    args = (U, n, A, B, T, O, kind, off, tk, to, Y, mask, used, alive, last)
    wrong, size, irregular, copies = evaluate(G, V, *args)
    energy = wrong + price * (size + .1 * copies) + wire * irregular
    best, saved = np.inf, (wrong, size, irregular, copies, A.copy(), B.copy(), T.copy(), O.copy(), kind.copy(), off.copy(), tk.copy(), to.copy())
    oldk, oldo = np.zeros(max(M, J), np.int64), np.zeros(max(M, J), np.int64)
    keepk, keepo = kind.copy(), off.copy()
    for s in range(steps):
        heat = hot * (cold / hot) ** (s / steps)
        u = np.random.random()
        if u < .5:  # a gate of the block
            k = np.random.randint(K + 1)
            if k == K:
                what, k = 3, np.random.randint(m)
                old, O[k] = O[k], np.random.randint(d + K)
            else:
                what = np.random.randint(3)
                if what == 0:
                    old, A[k] = A[k], np.random.randint(d + k)
                elif what == 1:
                    old, B[k] = B[k], np.random.randint(d + k)
                else:
                    old, T[k] = T[k], T[k] ^ (1 << np.random.randint(4))
        else:  # a wire of one copy, or of all copies from there on
            outputs = u > .85
            count = J if outputs else M
            a = np.random.randint(count)
            b = a + 1 if np.random.random() < .5 else count
            if np.random.random() < .5 and b == count:
                a = 0
            if outputs:
                what, at = 5, np.random.randint(a, b)
                x, y = (U + np.random.randint(m), np.random.randint(M) - (M - 1 if last else at))
                if np.random.random() < .5:
                    z = np.random.randint(J)
                    x, y = tk[z], to[z]
                for c in range(a, b):
                    oldk[c], oldo[c], tk[c], to[c] = tk[c], to[c], x, y
            else:
                q = np.random.random()
                if q < .25:  # wire these copies in the same way as another one
                    what, z = 6, np.random.randint(M)
                    keepk[:], keepo[:] = kind, off
                    for c in range(a, b):
                        kind[c], off[c] = keepk[z], keepo[z]
                else:
                    what, r = 4, np.random.randint(d)
                    if q < .5:
                        z = np.random.randint(M)
                        x, y = kind[z, r], off[z, r]
                    else:
                        x, y = wire_to(np.random.randint(a, b))
                    for c in range(a, b):
                        oldk[c], oldo[c], kind[c, r], off[c, r] = kind[c, r], off[c, r], x, y
        w2, s2, i2, c2 = evaluate(G, V, *args)
        new = w2 + price * (s2 + .1 * c2) + wire * i2
        if new <= energy or np.random.random() < np.exp((energy - new) / heat):
            energy = new
            if new < best - 1e-9:
                best = new
                saved = (w2, s2, i2, c2, A.copy(), B.copy(), T.copy(), O.copy(), kind.copy(), off.copy(), tk.copy(), to.copy())
        elif what == 0:
            A[k] = old
        elif what == 1:
            B[k] = old
        elif what == 2:
            T[k] = old
        elif what == 3:
            O[k] = old
        elif what == 4:
            for c in range(a, b):
                kind[c, r], off[c, r] = oldk[c], oldo[c]
        elif what == 6:
            kind[:], off[:] = keepk, keepo
        else:
            for c in range(a, b):
                tk[c], to[c] = oldk[c], oldo[c]
    return saved


@njit(parallel=True, cache=True)
def many(seeds, G, U, n, M, d, m, K, Y, mask, last, price, wire, hot, cold, steps, stats, A, B, T, O, kind, off, tk, to):
    for i in prange(len(seeds)):
        w, s, r, c, A[i], B[i], T[i], O[i], kind[i], off[i], tk[i], to[i] = draw(
            seeds[i], G, U, n, M, d, m, K, Y, mask, last, price, wire, hot, cold, steps)
        stats[i] = np.array([w, s, r, c])


# ------------------------------------------------- tasks: numbers -> output bits, for any length

def bits(v, n):
    return np.array([[(int(x) >> i) & 1 for x in v] for i in range(n)], bool)


# name: (numbers, function of numbers and length, output bits for length n, one answer only?)
TASKS = {'a + b': (2, lambda n, a, b: a + b, lambda n: n + 1),
         'a - b': (2, lambda n, a, b: (a - b) % 2 ** (n + 1), lambda n: n + 1),
         '3 * a': (1, lambda n, a: 3 * a, lambda n: n + 2),
         'a > b (one answer)': (2, lambda n, a, b: int(a > b), lambda n: 1),
         'a = b (one answer)': (2, lambda n, a, b: int(a == b), lambda n: 1),
         'parity of a (one answer)': (1, lambda n, a: bin(a).count('1') % 2, lambda n: 1)}


def problem(name, n, order=None):
    """All cases of length n. order: positions of the input bits, shuffled as a control"""
    U, f, J = TASKS[name]
    X = ((np.arange(2 ** (U * n))[:, None] >> np.arange(U * n)) & 1).T.astype(bool)
    if name.startswith('a = b'):  # equal pairs are rare: repeat them, next to near misses and some others
        a, b = (2 ** np.arange(n)) @ X[:n], (2 ** np.arange(n)) @ X[n:]
        apart = np.array([bin(int(x) ^ int(y)).count('1') for x, y in zip(a, b)])
        X = X[:, np.concatenate([np.tile(np.flatnonzero(apart == 0), n), np.flatnonzero(apart == 1), np.flatnonzero(apart > 1)[::8]])]
    numbers = [[int(v) for v in (2 ** np.arange(n)) @ X[u * n:(u + 1) * n]] for u in range(U)]
    Y = bits([f(n, *v) for v in zip(*numbers)], J(n))
    if order is not None:
        X = np.concatenate([X[u * n:(u + 1) * n][o] for u, o in enumerate(order)])
    return X, Y


def run(name, n, runs, seed, steps, wire, order=None, extra=2, d=4, m=2, K=14, price=1.):
    X, Y = problem(name, n, order)
    U, J = TASKS[name][0], len(Y)
    M = J + 1 if J > 1 else n + extra  # room for a chain that starts one position late
    G = np.zeros((1 + U * n + M * m, X.shape[1]), bool)
    G[1:1 + U * n] = X
    stats = np.zeros((runs, 4), np.int64)
    out = [np.zeros((runs, *s), np.int64) for s in ((K,), (K,), (K,), (m,), (M, d), (M, d), (J,), (J,))]
    many(np.arange(runs) + 1000 * seed, pack(G), U, n, M, d, m, K, pack(Y), pack(np.ones((1, X.shape[1]), bool))[0], J == 1,
         price, wire, max(2., .2 * Y.size ** .5), .15, steps, stats, *out)
    return stats, [tuple(o[i] for o in out) for i in range(runs)], M


def loop(found, U):
    """The wiring as one rule, if every used wire follows one pattern. None otherwise"""
    A, B, T, O, kind, off, tk, to = found
    d, M = kind.shape[1], len(kind)
    if len(set(zip(tk, to))) > 1:
        return None
    G, V = np.zeros((1 + 1000, 1), np.uint64), np.zeros((d + len(A), 1), np.uint64)
    used, alive = np.zeros(d + len(A), bool), np.zeros(M, bool)
    evaluate(G, V, U, 1, A, B, T, O, kind, off, tk, to, np.zeros((len(tk), 1), np.uint64), np.zeros(1, np.uint64), used, alive, len(tk) == 1)
    live = np.flatnonzero(alive)
    if len(live) < 2:
        return None
    rule = []
    for r in range(d):
        if not used[r]:
            rule.append(None)
            continue
        wires = {(int(kind[c, r]), int(off[c, r])) for c in live}
        if len(wires) > 1:
            return None
        rule.append(wires.pop())
    return rule, (int(tk[0]), int(to[0])), int(live[0])


def unroll(found, rule, name, n, M, numbers):
    """Build the loop for another length and evaluate it in plain Python on big integers"""
    U, f, J = TASKS[name]
    m, J = len(found[3]), J(n)
    copies = {}
    wire = lambda w, c: 0 if w is None else (numbers[w[0]] >> (c + w[1])) & 1 if w[0] < U and 0 <= c + w[1] < n else \
        copies.get(c + w[1], (0,) * m)[w[0] - U] if w[0] >= U else 0
    for c in range(rule[2], M):
        copies[c] = block(found[:4], [wire(w, c) for w in rule[0]])
    return sum(wire(rule[1], M - 1 if J == 1 else j) << j for j in range(J))


def extends(found, rule, name, n, M, lengths=(3, 5, 7, 16, 64, 200), tests=60):
    """Is the loop right for other lengths? Random numbers, near misses and extreme cases"""
    rng, (U, f, _) = np.random.default_rng(0), TASKS[name]
    for length in lengths:
        top = 2 ** length - 1
        big = lambda: int.from_bytes(rng.bytes(length // 8 + 1), 'little') & top
        cases = [tuple(big() for _ in range(U)) for _ in range(tests)] + [(top,) * U, (0,) * U, (top, 1)[:U], (1, top)[:U]]
        cases += [(v, v ^ (1 << int(rng.integers(length))))[:U] for v in (big() for _ in range(tests))] + [(v, v)[:U] for v in (big(), big())]
        for c in cases:
            if unroll(found, rule, name, length, M + length - n, list(c)) != f(length, *c):
                return False
    return True


def describe(found, rule, name):
    U, m, one = TASKS[name][0], len(found[3]), TASKS[name][2](5) == 1
    at = lambda v, o: f"{v}[i{o:+d}]" if o else f'{v}[i]'
    word = lambda w: '-' if w is None else at('ab'[w[0]], w[1]) if w[0] < U else at('uv'[w[0] - U], w[1])
    end = f'answer = {"uv"[rule[1][0] - U]} of the last copy' + (f'{rule[1][1]:+d}' if rule[1][1] else '') if one else 'output[i] = ' + word(rule[1])
    return '    copy i:  ' + show(found[:4], [word(w) for w in rule[0]], ['u[i]', 'v[i]'][:m]) + f'\n    {end}'


def report(name, n, runs, seconds, wire, order=None, seed=1, text=True):
    trial = 20000
    run(name, n, 4, 9, 10, wire, order)
    start = time.perf_counter()
    run(name, n, 4, 9, trial, wire, order)
    steps = int(seconds * trial / (time.perf_counter() - start))
    start = time.perf_counter()
    stats, found, M = run(name, n, runs, seed, steps, wire, order)
    took = (time.perf_counter() - start) / np.ceil(runs / 4)
    U = TASKS[name][0]
    good = [i for i in range(runs) if stats[i, 0] == 0]
    loops = {i: loop(found[i], U) for i in good}
    loops = {i: r for i, r in loops.items() if r is not None}
    right = [i for i, r in loops.items() if order is None and extends(found[i], r, name, n, M)]
    even = [i for i, r in loops.items() if order is None and i not in right and extends(found[i], r, name, n, M, (4, 8, 16, 64, 200))]
    cheap = min(good, key=lambda i: stats[i, 1] + wire * stats[i, 2] + .1 * stats[i, 3]) if good else None
    mid = np.median(stats[good], 0) if good else [0] * 4
    print(f'{name}, length {n}: {len(good)}/{runs} fit all cases, {len(loops)} are a loop, {len(right)} right up to length 200' + (f' ({len(even)} more for even lengths only)' if even else '')
          + f' | cheapest is ' + ('right' if cheap in right else 'not')
          + f' | middle: {mid[1]:.0f} gates, {mid[2]:.0f} wires to describe, {mid[3]:.0f} copies | {took:.1f} s per run', flush=True)
    if text and right:
        i = min(right, key=lambda i: tuple(stats[i, 1:3]))
        print(describe(found[i], loops[i], name))
    return stats, found, loops, right


def check():
    """Packed evaluation against plain Python for random circuits of copies"""
    for name in ('a + b', 'a = b (one answer)'):
        n = 3
        X, Y = problem(name, n)
        U = TASKS[name][0]
        stats, found, M = run(name, n, 12, 5, 400, .5)
        for s, f in zip(stats, found):
            A, B, T, O, kind, off, tk, to = f
            wrong = 0
            for x, y in zip(X.T, Y.T):
                copies = []
                see = lambda k, p: int(x[k * n + p]) if k < U and 0 <= p < n else copies[p][k - U] if k >= U and 0 <= p < len(copies) else 0
                for c in range(M):
                    copies.append(block(f[:4], [see(kind[c, r], c + off[c, r]) for r in range(kind.shape[1])]))
                wrong += sum(see(tk[j], (M - 1 if len(tk) == 1 else j) + to[j]) != y[j] for j in range(len(tk)))
            assert wrong == s[0], (wrong, s)
    print('packed and plain evaluation of circuits with free wiring agree')


if __name__ == '__main__':
    modes = sys.argv[1:]
    if 'check' in modes:
        check()
    if 'tasks' in modes:
        for name in TASKS:
            report(name, 4 if TASKS[name][0] == 2 else 6, 16, 6, 1.)
    if 'controls' in modes:
        print('No price on irregular wires:')
        for name in ('a + b', 'a > b (one answer)'):
            report(name, 4, 16, 6, 0.)
        print('Input bits in a shuffled order:')
        rng = np.random.default_rng(3)
        report('a + b', 4, 16, 6, 1., [rng.permutation(4), rng.permutation(4)])
