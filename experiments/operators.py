"""
Operators with their own derivative, and circuits of counting gates found with them.

An operator answers: how does the loss change if my input changes by D? It is cheap as long
as few different D can occur. Adding passes D on, so flipping bit k of a number changes the
sum by 2^k, whatever the carries do. A threshold turns D back into a single bit.

  python operators.py rules      the rules against brute force, and against the chain rule on gates

A counting gate is  sum of w * input >= T  with w in -2..2. AND, OR and majority are the same
gate with other thresholds. For one gate, a histogram of how far the cases are from T gives
the effect of all changes of one weight together with the threshold. That makes three ways
to search, all drawing circuits with a price per connection while cooling down:

  random    make a random change, accept or reject it by its real effect
  exact     get the real effect of all changes of a gate, draw one of them
  smooth    predict the effect of all changes with a backward pass in which a gate counts as
            partly flipped if it is close to its threshold. Draw one, accept by the real effect

`gates` is the older random search on circuits of two-input gates (minimal_circuits.py).

  python operators.py check
  python operators.py search [--seconds 5] [--names 'adder 4 bits' ...]
"""
import argparse
import time
from functools import partial

import numpy as np
from numba import njit, prange

import minimal_circuits as mc

# ------------------------------------------------- rules of operators


def rules(rng, bits=6, n=2000):
    """a + b + c >= T for numbers of some bits: effect of flipping each input bit"""
    A = rng.integers(0, 2, (3, n, bits)).astype(bool)
    T = rng.integers(0, 3 * 2 ** bits, n)
    powers = 2 ** np.arange(bits)
    total = (A @ powers).sum(0)
    out = total >= T
    # Operator rule. The threshold answers for each change D that can occur: +-2^k
    up = np.stack([(total + p >= T) != out for p in powers], 1)
    down = np.stack([(total - p >= T) != out for p in powers], 1)
    rule = np.where(A, down, up)  # both additions pass D on
    real = np.empty_like(rule)
    for i in range(3):
        for k in range(bits):
            B = A.copy()
            B[i, :, k] ^= True
            real[i, :, k] = ((B @ powers).sum(0) >= T) != out
    # The same function from gates, with the chain rule applied gate by gate
    tape, values = [], []

    def put(v):
        values.append(v)
        return len(values) - 1

    def gate(op, a, b):
        f = {'^': np.logical_xor, '&': np.logical_and, '|': np.logical_or}[op]
        tape.append((op, a, b, put(f(values[a], values[b]))))
        return tape[-1][3]

    def add(x, y, carry):
        result = []
        for a, b in zip(x, y):
            h = gate('^', a, b)
            result.append(gate('^', h, carry))
            carry = gate('|', gate('&', a, b), gate('&', h, carry))
        return result, carry
    zero, one = put(np.zeros(n, bool)), put(np.ones(n, bool))
    inputs = [[put(A[i, :, k]) for k in range(bits)] for i in range(3)]
    w = bits + 2
    pad = lambda x: x + [zero] * (w - len(x))
    s, _ = add(pad(inputs[0]), pad(inputs[1]), zero)
    s, _ = add(s, pad(inputs[2]), zero)
    minus = [put(~((T >> k) & 1 == 1)) for k in range(w)]
    _, final = add(s, minus, one)  # carry of s - T: 1 if s >= T
    assert (values[final] == out).all()
    sens = [np.zeros(n, bool) for _ in values]
    sens[final][:] = True
    for op, a, b, o in reversed(tape):
        sens[a] = sens[a] ^ (sens[o] & (True if op == '^' else values[b] if op == '&' else ~values[b]))
        sens[b] = sens[b] ^ (sens[o] & (True if op == '^' else values[a] if op == '&' else ~values[a]))
    chain = np.stack([np.stack([sens[i] for i in row], 1) for row in inputs])
    print(f'a + b + c >= T, {bits} bits each, {real.size} flips, {100 * real.mean():.1f}% of them matter')
    print(f'  operator rule:            wrong {100 * (rule != real).mean():5.2f}%, using {2 * bits} numbers per case')
    print(f'  chain rule on {len(tape)} gates:  wrong {100 * (chain != real).mean():5.2f}%, misses {100 * (~chain & real).sum() / real.sum():.0f}% of the flips that matter')


# ------------------------------------------------- counting circuits
# Signals: d inputs, then K gates. The last m gates are the outputs.

NEAR = 3  # thresholds considered together with a weight change: up to this far from the old one
SIDE = NEAR + 4


@njit(cache=True)
def full(W, T, V, S, d):
    for k in range(len(T)):
        S[k] = 0
        for s in range(d + k):
            if W[k, s]:
                for c in range(V.shape[1]):
                    S[k, c] += W[k, s] * V[s, c]
        for c in range(V.shape[1]):
            V[d + k, c] = S[k, c] >= T[k]


@njit(cache=True)
def propagate(W, T, V, S, Y, d, k, D, moved, NS):
    """
    Gate k changes its output by D[k] (cases). Fills D and the new counts NS of all later
    gates, marks those that change in `moved`, and returns the change in wrong output bits.
    """
    K, m, C = len(T), len(Y), V.shape[1]
    worse = 0
    for j in range(k, K):
        if j > k:
            moved[j] = False
            touched = False
            for i in range(k, j):
                w = W[j, d + i]
                if w and moved[i]:
                    if not touched:
                        NS[j] = S[j]
                        touched = True
                    for c in range(C):
                        NS[j, c] += w * D[i, c]
            if not touched:
                NS[j, 0] = -30000  # marks unchanged counts
                continue
            any_ = 0
            for c in range(C):
                D[j, c] = np.int8(NS[j, c] >= T[j]) - V[d + j, c]
                any_ |= D[j, c]
            moved[j] = any_ != 0
        o = j - (K - m)
        if o >= 0 and moved[j]:
            for c in range(C):
                worse += D[j, c] * (1 - 2 * Y[o, c])
    return worse


@njit(cache=True)
def benefit_exact(W, T, V, S, Y, d, k, r):
    """r: wrong output bits repaired by flipping gate k, for every case. All cases at once"""
    K, m, C = len(T), len(Y), V.shape[1]
    D = np.zeros((K, C), np.int8)
    moved = np.zeros(K, np.bool_)
    r[:] = 0
    for c in range(C):
        D[k, c] = 1 - 2 * V[d + k, c]
    moved[k] = True
    count = np.empty(C, np.int16)
    for j in range(k, K):
        if j > k:
            touched = False
            for i in range(k, j):
                w = W[j, d + i]
                if w and moved[i]:
                    if not touched:
                        count[:] = S[j]
                        touched = True
                    for c in range(C):
                        count[c] += w * D[i, c]
            if not touched:
                continue
            for c in range(C):
                D[j, c] = np.int8(count[c] >= T[j]) - V[d + j, c]
            moved[j] = True
        o = j - (K - m)
        if o >= 0:
            for c in range(C):
                r[c] -= D[j, c] * (1 - 2 * Y[o, c])


@njit(cache=True, fastmath=True)
def backward(W, T, V, S, Y, d, width, U):
    """U: predicted number of repaired bits if a gate goes from 0 to 1"""
    K, m, C = len(T), len(Y), V.shape[1]
    U[:] = 0
    near = np.empty(C, np.float32)
    for j in range(K - 1, -1, -1):
        o = j - (K - m)
        if o >= 0:
            for c in range(C):
                U[j, c] += 2 * Y[o, c] - 1
        for c in range(C):
            near[c] = U[j, c] * max(0., 1 - abs(S[j, c] - T[j] + .5) / width)
        for i in range(j):
            w = W[j, d + i]
            if w:
                for c in range(C):
                    U[i, c] += w * near[c]


@njit(cache=True, fastmath=True)
def all_changes(W, T, V, S, d, k, r, price, scores):
    """
    Loss change for giving input s the weight w and the threshold T + t, for all s, w, t:
    scores[s, w + 2, t + NEAR]. r (cases) is the benefit of flipping this gate.
    """
    C, R = V.shape[1], 2 * SIDE + 1
    hist, below, total = np.zeros((2, R + 1)), np.zeros(2), np.zeros(R + 1)
    # Benefit of an output 1 minus that of an output 0, sorted by distance to the threshold
    for c in range(C):
        q = r[c] if V[d + k, c] == 0 else -r[c]
        u = min(max(S[k, c] - T[k] + SIDE + 1, 0), R)  # u > i: count >= T - SIDE + i
        total[u] += q
        below[0] += r[c] if V[d + k, c] else 0.
    for i in range(R - 1, -1, -1):
        total[i] += total[i + 1]
    ones = np.zeros(R + 1)
    for s in range(d + k):
        ones[:] = 0
        for c in range(C):
            q = r[c] if V[d + k, c] == 0 else -r[c]
            ones[min(max(S[k, c] - T[k] + SIDE + 1, 0), R)] += q * V[s, c]
        for i in range(R - 1, -1, -1):
            ones[i] += ones[i + 1]
        old = W[k, s]
        for w in range(-2, 3):
            cost = price * ((w != 0) - (old != 0))
            for t in range(-NEAR, NEAR + 1):
                if w == old and s > 0:
                    scores[s, w + 2, t + NEAR] = np.inf  # already listed for the first input
                    continue
                i = t + SIDE + 1
                gain = below[0] + total[i] - ones[i] + ones[i - (w - old)]
                scores[s, w + 2, t + NEAR] = cost - gain


@njit(cache=True)
def search(seed, X, Y, K, method, price, hot, cold, steps, width):
    """method 0 random, 1 exact, 2 smooth. Returns errors, connections, W, T of the best circuit"""
    np.random.seed(seed)
    d, C, m = X.shape[0], X.shape[1], len(Y)
    W, T = np.zeros((K, d + K), np.int8), np.ones(K, np.int16)
    V, S = np.zeros((d + K, C), np.int8), np.zeros((K, C), np.int16)
    V[:d] = X
    for k in range(K):  # start with two random connections per gate
        for _ in range(2):
            W[k, np.random.randint(d + k)] = 1 if np.random.random() < .5 else -1
    full(W, T, V, S, d)
    D, NS, moved = np.zeros((K, C), np.int8), np.zeros((K, C), np.int16), np.zeros(K, np.bool_)
    r, U = np.zeros(C, np.float32), np.zeros((K, C), np.float32)
    wrong, size = 0, 0
    for o in range(m):
        for c in range(C):
            wrong += V[d + K - m + o, c] != Y[o, c]
    size = (W != 0).sum()
    best = (wrong, size, 0, W.copy(), T.copy())
    scores = np.empty((d + K, 5, 2 * NEAR + 1))
    stale = True
    for step in range(steps):
        heat = hot * (cold / hot) ** (step / steps)
        k = np.random.randint(K)
        if method == 0:
            s, w, t = np.random.randint(d + k), np.random.randint(-2, 3), np.random.randint(-NEAR, NEAR + 1)
            if np.random.random() < .3:
                w = W[k, s]
        else:
            if method == 1:
                benefit_exact(W, T, V, S, Y, d, k, r)
            else:
                if stale:
                    backward(W, T, V, S, Y, d, width, U)
                    stale = False
                for c in range(C):
                    r[c] = U[k, c] if V[d + k, c] == 0 else -U[k, c]
            all_changes(W, T, V, S, d, k, r, price, scores)
            low = np.inf
            for a in range(d + k):
                for b in range(5):
                    for e in range(2 * NEAR + 1):
                        low = min(low, scores[a, b, e])
            z = 0.
            for a in range(d + k):  # draw with probability ~ exp(-score / heat)
                for b in range(5):
                    for e in range(2 * NEAR + 1):
                        f = (scores[a, b, e] - low) / heat
                        if f < 15:
                            p = np.exp(-f)
                            z += p
                            if np.random.random() * z < p:
                                s, w, t = a, b - 2, e - NEAR
        old = W[k, s]
        if w == old and t == 0:
            continue
        # The real effect of the change
        changed = 0
        for c in range(C):
            NS[k, c] = S[k, c] + (w - old) * V[s, c]
            D[k, c] = np.int8(NS[k, c] >= T[k] + t) - V[d + k, c]
            changed |= D[k, c]
        moved[k] = changed != 0
        worse = propagate(W, T, V, S, Y, d, k, D, moved, NS) if changed else 0
        grow = int(w != 0) - int(old != 0)
        change = worse + price * grow
        if method != 1 and change > 0 and np.random.random() >= np.exp(-change / heat):
            continue
        W[k, s], T[k] = w, T[k] + t
        S[k] = NS[k]
        if changed:
            for j in range(k, K):
                if j == k or NS[j, 0] != -30000:
                    S[j] = NS[j]
                if moved[j]:
                    for c in range(C):
                        V[d + j, c] += D[j, c]
        stale = True
        wrong, size = wrong + worse, size + grow
        if wrong < best[0] or (wrong == best[0] and size < best[1]):
            best = (wrong, size, step, W.copy(), T.copy())
    return best


@njit(parallel=True, cache=True)
def search_many(seeds, X, Y, K, method, price, hot, cold, steps, width, wrong, first, outW, outT):
    for i in prange(len(seeds)):
        wrong[i], _, first[i], outW[i], outT[i] = search(seeds[i], X, Y, K, method, price, hot, cold, steps, width)


# Tuned on the adders of 2 and 3 bits: heat at the start / sqrt(output bits), and price
TUNED = {'random': (.0145, .03), 'exact': (.0145, .03), 'smooth': (.13, .2)}


def run(X, Y, K, method, n, seed, steps, price=None, hot=None, cold=None, width=3.):
    X, Y = X.T.astype(np.int8).copy(), Y.T.astype(np.int8).copy()
    d, wrong, first = len(X), np.zeros(n, np.int64), np.zeros(n, np.int64)
    W, T = np.zeros((n, K, d + K), np.int8), np.zeros((n, K), np.int16)
    hot = hot or TUNED[method][0] * Y.size ** .5
    price, cold = TUNED[method][1] if price is None else price, cold or hot / 10
    search_many(np.arange(n) + 1000 * seed, X, Y, K, METHODS.index(method), price, hot, cold, steps, width, wrong, first, W, T)
    return wrong, W, T


def live(W, d, m):
    """Gates and connections that the outputs depend on"""
    K = len(W)
    used = np.zeros(d + K, bool)
    used[d + K - m:] = True
    for k in range(K - 1, -1, -1):
        if used[d + k]:
            used |= W[k] != 0
    return int(used[d:].sum()), int((W[used[d:]] != 0).sum())


def predict(W, T, X):
    V = [x.astype(int) for x in X.T]
    for w, t in zip(W, T):
        V.append((sum(a * v for a, v in zip(w, V)) >= t).astype(int))
    return np.stack(V[X.shape[1]:], 1) == 1


def show(W, T, d, m, name=None):
    K = len(T)
    used = np.zeros(d + K, bool)
    used[d + K - m:] = True
    for k in range(K - 1, -1, -1):
        if used[d + k]:
            used |= W[k] != 0
    label = lambda s: f'x{s}' if s < d else (f'out{s - d - K + m}' if s >= d + K - m else f'g{s - d}')
    for k in range(K):
        if used[d + k]:
            terms = ' '.join(f"{'+' if w > 0 else '-'}{'' if abs(w) == 1 else abs(w)}{label(s)}" for s, w in enumerate(W[k]) if w)
            print(f'    {label(d + k)} = {terms} >= {T[k]}')


METHODS = ['random', 'exact', 'smooth']
# name: (function, gates to offer, connections of the hand design)
PROBLEMS = {'full adder': (mc.full_adder, 4, 7), 'majority of 5': (partial(mc.majority, 5), 3, 5),
            'parity of 6': (partial(mc.parity, 6), 8, 25), 'multiplexer 2+4': (mc.multiplexer, 8, None),
            'adder 2 bits': (partial(mc.adder, 2), 6, 12), 'adder 3 bits': (partial(mc.adder, 3), 9, 19),
            'adder 4 bits': (partial(mc.adder, 4), 12, 26), 'adder 5 bits': (partial(mc.adder, 5), 15, 33),
            'multiplier 2x2': (partial(mc.multiplier, 2), 8, None), 'multiplier 3x3': (partial(mc.multiplier, 3), 18, None),
            'adder 6 bits': (partial(mc.adder, 6), 18, 40)}
mc.PROBLEMS.update({'adder 5 bits': (partial(mc.adder, 5), 22, 44), 'adder 6 bits': (partial(mc.adder, 6), 27, 54),
                    'multiplier 3x3': (partial(mc.multiplier, 3), 30, 60)})


def check(rng):
    """The scores of `exact` must equal re-evaluation, for every change of every gate"""
    X, Y = mc.adder(2)
    d, m, K = 4, 3, 7
    x, y = X.T.astype(np.int8).copy(), Y.T.astype(np.int8).copy()
    tried = 0
    errors = lambda W, T: (predict(W, T, X)[:, -m:] != Y).sum()
    for _ in range(12):
        W, T = np.zeros((K, d + K), np.int8), rng.integers(-1, 3, K).astype(np.int16)
        for k in range(K):
            W[k, :d + k] = rng.integers(-2, 3, d + k) * (rng.random(d + k) < .5)
        V, S = np.zeros((d + K, 16), np.int8), np.zeros((K, 16), np.int16)
        V[:d] = x
        full(W, T, V, S, d)
        base, r, scores = errors(W, T), np.zeros(16, np.float32), np.empty((d + K, 5, 2 * NEAR + 1))
        for k in range(K):
            benefit_exact(W, T, V, S, y, d, k, r)
            all_changes(W, T, V, S, d, k, r, .3, scores)
            for s in range(d + k):
                for w in range(-2, 3):
                    for t in range(-NEAR, NEAR + 1):
                        if np.isinf(scores[s, w + 2, t + NEAR]):
                            continue
                        W2, T2 = W.copy(), T.copy()
                        W2[k, s], T2[k] = w, T[k] + t
                        real = errors(W2, T2) - base + .3 * (int(w != 0) - int(W[k, s] != 0))
                        assert abs(real - scores[s, w + 2, t + NEAR]) < 1e-4, (real, scores[s, w + 2, t + NEAR])
                        tried += 1
    for method in METHODS:  # the errors tracked during a search must be real
        wrong, Ws, Ts = run(X, Y, K, method, 4, 0, 3000)
        assert all(e == errors(a, b) for e, a, b in zip(wrong, Ws, Ts)), method
    print(f'{tried} changes of counting gates: the histogram rule always equals re-evaluation. Searches keep correct books')


def gates(rng, X, Y, name, n, seconds):
    """Random flips on circuits of two-input gates (minimal_circuits.py), for the same time"""
    K, price = mc.PROBLEMS[name][2], .1 if name == 'majority of 5' else 1.
    go = lambda n, steps: mc.run_drawn(X, Y, mc.random_circuits(rng, n, X.shape[1], K, Y.shape[1]), 1, steps, price=price, cold=.15 * price)
    go(4, 10)
    start = time.perf_counter()
    go(4, 20000)
    steps = int(seconds * 20000 / (time.perf_counter() - start))
    start = time.perf_counter()
    wrong, size, _ = go(n, steps)
    took, ok = (time.perf_counter() - start) / np.ceil(n / 4), size[wrong == 0]
    text = 'none' if not len(ok) else f'{ok.min():3} best, {np.median(ok):3.0f} middle gates with two inputs'
    print(f'  gates   {len(ok):3}/{n} correct | {text:48} | median {np.median(wrong):4.0f} wrong bits | {steps / 1e3:7.0f}k steps, {took:4.1f} s per run', flush=True)


def compare(names, seconds, n, price, width, methods):
    rng = np.random.default_rng(3)
    print(f'{n} runs of {seconds:g} s for each method. Smallest and middle size of the correct circuits')
    for name in names or PROBLEMS:
        make, K, hand = PROBLEMS[name]
        X, Y = make()
        print(f"{name}{f' ({hand} connections by hand)' if hand else ''}", flush=True)
        for method in methods:
            if method == 'gates':
                gates(rng, X, Y, name, n, seconds)
                continue
            trial = 300 if method != 'random' else 3000
            run(X, Y, K, method, 4, 9, 10, price=price, width=width)
            start = time.perf_counter()
            run(X, Y, K, method, 4, 9, trial, price=price, width=width)
            steps = max(1000, int(seconds * trial / (time.perf_counter() - start)))
            start = time.perf_counter()
            wrong, W, T = run(X, Y, K, method, n, 5, steps, price=price, width=width)
            took = (time.perf_counter() - start) / np.ceil(n / 4)
            ok = [live(w, X.shape[1], Y.shape[1]) for e, w in zip(wrong, W) if e == 0]
            text = 'none' if not ok else f'{min(c for _, c in ok):3} best, {np.median([c for _, c in ok]):3.0f} middle connections ({min(g for g, _ in ok)} gates)'
            print(f'  {method:7} {len(ok):3}/{n} correct | {text:48} | median {np.median(wrong):4.0f} wrong bits | {steps / 1e3:7.0f}k steps, {took:4.1f} s per run', flush=True)
            if ok and name in ('adder 3 bits', 'multiplier 2x2') and method != 'random':
                i = min((i for i in range(n) if wrong[i] == 0), key=lambda i: live(W[i], X.shape[1], Y.shape[1])[1])
                show(W[i], T[i], X.shape[1], Y.shape[1])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['rules', 'check', 'search'])
    p.add_argument('--names', nargs='*')
    p.add_argument('--methods', nargs='*', default=METHODS + ['gates'])
    p.add_argument('--seconds', type=float, default=5.)
    p.add_argument('--runs', type=int, default=16)
    p.add_argument('--price', type=float, default=None)
    p.add_argument('--width', type=float, default=3.)
    args = p.parse_args()
    if args.mode == 'rules':
        rules(np.random.default_rng(0))
    if args.mode == 'check':
        check(np.random.default_rng(0))
    if args.mode == 'search':
        compare(args.names, args.seconds, args.runs, args.price, args.width, args.methods)
