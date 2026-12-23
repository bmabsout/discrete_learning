"""
Can a probability over structures find the smallest circuit for a function?

A circuit is a list of slots. Slot k computes any function of two earlier signals: two
connections and a truth table of 4 bits. A slot costs 1 if an output depends on it.

  soft    Every choice is a probability. Signals are expected values (as if independent),
          and the price is on the expected number of slots in use. Trained by gradients,
          which here are average effects of flips.
  drawn   Real circuits, changed by random flips of a connection or a table bit. Accepting
          by the exact effect draws circuits with probability ~ exp(-(errors + price *
          size) / heat). Cooling down concentrates this on the smallest correct ones.
  both    soft first, then drawn from what it found, starting at low heat

  python minimal_circuits.py check
  python minimal_circuits.py compare      all methods, on functions with known small circuits
  python minimal_circuits.py prices       majority of 5 with different prices per gate
  python minimal_circuits.py partial      learn from a part of the cases. Do small circuits generalize?
"""
import sys
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from numba import njit, prange

# ------------------------------------------------- functions to learn


def table(d):
    return (np.arange(2 ** d)[:, None] >> np.arange(d)) & 1 == 1


def number(bits):
    return bits @ (2 ** np.arange(bits.shape[1]))


def digits(v, n):
    return (v[:, None] >> np.arange(n)) & 1 == 1


def adder(n):
    X = table(2 * n)
    return X, digits(number(X[:, :n]) + number(X[:, n:]), n + 1)


def multiplier(n):
    X = table(2 * n)
    return X, digits(number(X[:, :n]) * number(X[:, n:]), 2 * n)


def full_adder():
    X = table(3)
    return X, digits(X.sum(1), 2)


def parity(n):
    X = table(n)
    return X, X.sum(1)[:, None] % 2 == 1


def majority(n):
    X = table(n)
    return X, X.sum(1)[:, None] > n // 2


def multiplexer():
    X = table(6)
    return X, X[np.arange(64), 2 + number(X[:, :2])][:, None]


# name: (function, gates of the usual hand design, slots to offer)
PROBLEMS = {'full adder': (full_adder, 5, 12), 'parity of 6': (partial(parity, 6), 5, 14),
            'majority of 5': (partial(majority, 5), 11, 24), 'multiplexer 2+4': (multiplexer, 9, 20),
            'multiplier 2x2': (partial(multiplier, 2), 8, 20), 'adder 2 bits': (partial(adder, 2), 7, 18),
            'adder 3 bits': (partial(adder, 3), 12, 26), 'adder 4 bits': (partial(adder, 4), 17, 36)}


def words(bits):
    """(cases, signals) booleans -> (signals, words) uint64, and the mask of real cases"""
    n = len(bits)
    pad = np.zeros((-n % 64, bits.shape[1]), bool)
    pack = lambda b: np.ascontiguousarray(np.packbits(np.concatenate([b, pad]).T, axis=1, bitorder='little')).view(np.uint64)
    return pack(bits), pack(np.ones_like(bits))[0]


# ------------------------------------------------- drawn: exact flips

@njit(cache=True)
def popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True)
def kind(t):
    """0: a constant, 1: follows the first input, 2: the second, 3: a real gate"""
    if t == 0 or t == 15:
        return 0
    if t == 10 or t == 5:
        return 1
    if t == 12 or t == 3:
        return 2
    return 3


@njit(cache=True)
def evaluate(V, d, A, B, T, O, Y, mask, used):
    """Wrong output bits and gates in use. Table bit i is the answer for first + 2 * second"""
    K, W = len(A), V.shape[1]
    used[:] = False
    for o in O:
        used[o] = True
    size = 0
    for k in range(K - 1, -1, -1):
        if used[d + k]:
            c = kind(T[k])
            size += c == 3
            if c & 1:
                used[A[k]] = True
            if c & 2:
                used[B[k]] = True
    for k in range(K):
        if used[d + k]:
            t = T[k]
            for w in range(W):
                a, b, r = V[A[k], w], V[B[k], w], np.uint64(0)
                if t & 1:
                    r |= ~a & ~b
                if t & 2:
                    r |= a & ~b
                if t & 4:
                    r |= ~a & b
                if t & 8:
                    r |= a & b
                V[d + k, w] = r
    wrong = 0
    for j in range(len(O)):
        for w in range(W):
            wrong += popcount((V[O[j], w] ^ Y[j, w]) & mask[w])
    return wrong, size


@njit(cache=True)
def draw(seed, X, Y, mask, A, B, T, O, price, hot, cold, steps):
    """
    Metropolis sampling while cooling from hot to cold. Returns the circuit with the fewest
    errors, and among those the smallest (the first one if the price is 0, so that size
    then plays no role at all)
    """
    np.random.seed(seed)
    d, K, m = X.shape[0], len(A), len(O)
    V = np.zeros((d + K, X.shape[1]), np.uint64)
    V[:d] = X
    used = np.zeros(d + K, np.bool_)
    A, B, T, O = A.copy(), B.copy(), T.copy(), O.copy()
    wrong, size = evaluate(V, d, A, B, T, O, Y, mask, used)
    best = (wrong, size, 0, A.copy(), B.copy(), T.copy(), O.copy())
    live = used.copy()
    for s in range(steps):
        heat = hot * (cold / hot) ** (s / steps)
        k = np.random.randint(K + 1)
        if k == K:
            j = np.random.randint(m)
            old, what = O[j], 3
            O[j] = np.random.randint(d + K)
        else:
            what = np.random.randint(3)
            if what == 0:
                old = A[k]
                A[k] = np.random.randint(d + k)
            elif what == 1:
                old = B[k]
                B[k] = np.random.randint(d + k)
            else:
                old = T[k]
                T[k] ^= 1 << np.random.randint(4)
            if not live[d + k]:
                continue  # a slot that nothing uses may drift for free
        w2, s2 = evaluate(V, d, A, B, T, O, Y, mask, used)
        change = (w2 - wrong) + price * (s2 - size)
        if change <= 0 or np.random.random() < np.exp(-change / heat):
            wrong, size = w2, s2
            live[:] = used
            if wrong < best[0] or (price > 0 and wrong == best[0] and size < best[1]):
                best = (wrong, size, s, A.copy(), B.copy(), T.copy(), O.copy())
        elif what == 0:
            A[k] = old
        elif what == 1:
            B[k] = old
        elif what == 2:
            T[k] = old
        else:
            O[j] = old
    return best


@njit(parallel=True, cache=True)
def draw_many(seeds, X, Y, mask, A, B, T, O, price, hot, cold, steps, sizes, wrongs, firsts, outA, outB, outT, outO):
    for i in prange(len(seeds)):
        wrongs[i], sizes[i], firsts[i], outA[i], outB[i], outT[i], outO[i] = draw(
            seeds[i], X, Y, mask, A[i], B[i], T[i], O[i], price, hot, cold, steps)


def random_circuits(rng, n, d, K, m):
    pick = lambda: np.stack([rng.integers(0, d + k, n) for k in range(K)], 1)
    return pick(), pick(), rng.integers(0, 16, (n, K)), rng.integers(0, d + K, (n, m))


def run_drawn(Xb, Yb, circuits, seed, steps, price=1., hot=None, cold=.15):
    (X, mask), (Y, _) = words(Xb), words(Yb)
    n = len(circuits[0])
    hot = hot or max(2., .01 * Yb.size)
    sizes, wrongs, firsts = (np.zeros(n, np.int64) for _ in range(3))
    out = tuple(np.zeros_like(c) for c in circuits)
    draw_many(np.arange(n) + 1000 * seed, X, Y, mask, *circuits, price, hot, cold, steps, sizes, wrongs, firsts, *out)
    return wrongs, sizes, out


def predict(circuit, Xb):
    A, B, T, O = circuit
    V = [x for x in Xb.T]
    for a, b, t in zip(A, B, T):
        V.append((t >> (V[a] + 2 * V[b].astype(int))) & 1 == 1)
    return np.stack([V[o] for o in O], 1)


# ------------------------------------------------- soft: probabilities and gradients

def soft_forward(p, X, sharp, d, K):
    """Expected outputs, and the expected number of slots in use"""
    allowed = jnp.arange(d + K) < d + jnp.arange(K)[:, None]
    choose = lambda logits: jax.nn.softmax(jnp.where(allowed, sharp * logits, -jnp.inf), 1)
    PA, PB, PO = choose(p['A']), choose(p['B']), jax.nn.softmax(sharp * p['O'], 1)
    PT = jax.nn.sigmoid(sharp * p['T'])

    def slot(V, k):
        a, b, t = V @ PA[k], V @ PB[k], PT[k]
        v = (1 - b) * ((1 - a) * t[0] + a * t[1]) + b * ((1 - a) * t[2] + a * t[3])
        return V.at[:, d + k].set(v), None
    V, _ = jax.lax.scan(slot, jnp.concatenate([X, jnp.zeros((len(X), K))], 1), jnp.arange(K))

    def use(unused, k):
        u = 1 - unused[d + k]
        return unused * (1 - u * PA[k]) * (1 - u * PB[k]), u
    _, used = jax.lax.scan(use, jnp.prod(1 - PO, 0), jnp.arange(K)[::-1])
    return V @ PO.T, used.sum()


def run_soft(Xb, Yb, K, n, seed, steps, price=.01, lr=.05):
    """n circuits at once. The price comes in after a third of the time, choices sharpen"""
    d, m = Xb.shape[1], Yb.shape[1]
    X, Y = jnp.asarray(Xb, jnp.float32), jnp.asarray(Yb, jnp.float32)
    keys = jax.random.split(jax.random.key(seed), 4)
    p = {'A': jax.random.normal(keys[0], (n, K, d + K)), 'B': jax.random.normal(keys[1], (n, K, d + K)),
         'T': jax.random.normal(keys[2], (n, K, 4)), 'O': jax.random.normal(keys[3], (n, m, d + K))}

    def loss(p, sharp, cost):
        out, size = soft_forward(p, X, sharp, d, K)
        out = jnp.clip(out, 1e-4, 1 - 1e-4)
        return -(Y * jnp.log(out) + (1 - Y) * jnp.log(1 - out)).mean() + cost * size

    @jax.jit
    def run(p):
        def step(state, t):
            p, u, v = state
            f = t / steps
            g = jax.vmap(jax.grad(loss), (0, None, None))(p, 1 + 4 * f, price * jnp.clip(3 * f - 1, 0, 1))
            u = jax.tree.map(lambda a, b: .9 * a + .1 * b, u, g)
            v = jax.tree.map(lambda a, b: .99 * a + .01 * b * b, v, g)
            p = jax.tree.map(lambda q, a, b: q - lr * a / (1 - .9 ** (t + 1)) / (jnp.sqrt(b / (1 - .99 ** (t + 1))) + 1e-8), p, u, v)
            return (p, u, v), None
        zero = jax.tree.map(jnp.zeros_like, p)
        return jax.lax.scan(step, (p, zero, zero), jnp.arange(steps, dtype=jnp.float32))[0][0]
    p = jax.tree.map(np.asarray, run(p))
    allowed = np.arange(d + K) < d + np.arange(K)[:, None]
    pick = lambda q: np.where(allowed, q, -np.inf).argmax(-1)
    return pick(p['A']), pick(p['B']), ((p['T'] > 0) * (1 << np.arange(4))).sum(-1), p['O'].argmax(-1)


def measure(Xb, Yb, circuits):
    """Wrong bits and size of given circuits, unchanged"""
    return run_drawn(Xb, Yb, circuits, 0, 0)[:2]


# ------------------------------------------------- experiments

def check(rng):
    X, Y = adder(2)
    c = random_circuits(rng, 200, 4, 12, 3)
    wrong, _ = measure(X, Y, c)
    assert all(w == (predict([p[i] for p in c], X) != Y).sum() for i, w in enumerate(wrong))
    # The textbook full adder must count as 5 gates, and soft must agree with it when certain
    A, B, T, O = np.array([[0, 0, 3, 4 - 0]]), np.array([[1, 1, 2, 5 - 0]]), np.array([[6, 8, 6, 14]]), np.array([[5, 6]])
    A, B = np.array([[0, 0, 3, 3, 4]]), np.array([[1, 1, 2, 2, 6]])
    T, O = np.array([[6, 8, 6, 8, 14]]), np.array([[5, 7]])
    X, Y = full_adder()
    wrong, size = measure(X, Y, (A, B, T, O))
    hot = lambda i, n: 200. * jax.nn.one_hot(jnp.asarray(i), n)
    p = {'A': hot(A[0], 8), 'B': hot(B[0], 8), 'O': hot(O[0], 8), 'T': 200. * (((T[0][:, None] >> np.arange(4)) & 1) - .5)}
    out, used = soft_forward(p, jnp.asarray(X, jnp.float32), 1., 3, 5)
    print(f'textbook full adder: {wrong[0]} wrong, {size[0]} gates | soft version: largest error '
          f'{float(jnp.abs(out - Y).max()):.0e}, {float(used):.2f} gates')
    assert wrong[0] == 0 and size[0] == 5 and abs(float(used) - 5) < 1e-5


def summary(wrong, size, seconds):
    ok = wrong == 0
    if not ok.any():
        return f'{"none correct":>22} ({seconds:3.0f} s)'
    return f'{size[ok].min():3} best {np.median(size[ok]):4.0f} mid {100 * ok.mean():4.0f}% ({seconds:3.0f} s)'


def compare(rng, n=32, steps=20_000_000, soft_steps=2000, names=None):
    print(f'{n} runs of each. Gates of the smallest and the middle correct circuit, and how many runs are correct')
    print(f"{'':16}{'by hand':>8} | {'soft':^33} | {'drawn':^33} | {'both':^33}")
    for name in names or PROBLEMS:
        make, hand, K = PROBLEMS[name]
        X, Y = make()
        row = []
        start = time.perf_counter()
        soft = run_soft(X, Y, K, n, 0, soft_steps)
        t = time.perf_counter() - start
        row.append(summary(*measure(X, Y, soft), t))
        start = time.perf_counter()
        row.append(summary(*run_drawn(X, Y, random_circuits(rng, n, X.shape[1], K, Y.shape[1]), 1, steps)[:2], time.perf_counter() - start))
        start = time.perf_counter()
        row.append(summary(*run_drawn(X, Y, soft, 2, steps, hot=1.)[:2], t + time.perf_counter() - start))
        print(f'{name:16}{hand:8} | ' + ' | '.join(f'{r:>33}' for r in row), flush=True)


def partial_data(names=None, n=16, steps=3_000_000, reps=5):
    """
    Learn from some of the cases, test on the others. The price is the only thing that
    differs between the two columns. Uses the run with the lowest errors + price * gates,
    which needs no knowledge of the unseen cases.
    """
    print(f'Best of {n} runs. Wrong output bits on unseen cases (gates), average of {reps} random choices of cases')
    for name in names or ('adder 3 bits', 'adder 4 bits', 'multiplexer 2+4'):
        make, hand, K = PROBLEMS[name]
        X, Y = make()
        for share in (.2, .3, .5):
            cells = []
            for price in (0., .3):
                rows = []
                for rep in range(reps):
                    order = np.random.default_rng(rep).permutation(len(X))
                    seen, new = np.split(order, [int(share * len(X))])
                    start = random_circuits(np.random.default_rng(rep + 50), n, X.shape[1], K, Y.shape[1])
                    wrong, size, out = run_drawn(X[seen], Y[seen], start, rep, steps, price=price, cold=.05)
                    i = np.argmin(wrong + price * size)
                    circuit = [c[i] for c in out]
                    rows.append((100 * (predict(circuit, X[new]) != Y[new]).mean(), size[i], wrong[i]))
                m = np.mean(rows, 0)
                cells.append(f'{m[0]:5.1f}% ({m[1]:4.1f} gates, {m[2]:.1f} seen wrong, all right {sum(r[0] == 0 for r in rows)}/{reps})')
            guess = 100 * np.minimum(Y.mean(0), 1 - Y.mean(0)).mean()
            print(f'  {name:16} {int(share * len(X)):4} of {len(X)} cases | no price {cells[0]} | price {cells[1]} | constant guess {guess:.0f}%', flush=True)


def prices(rng, name='majority of 5', n=32, steps=20_000_000):
    """A price that is too high makes a small wrong circuit cheaper than the smallest right one"""
    make, hand, K = PROBLEMS[name]
    X, Y = make()
    print(f'{name}: {n} runs per price')
    for price in (1., .5, .25, .1):
        start = time.perf_counter()
        wrong, size, out = run_drawn(X, Y, random_circuits(rng, n, X.shape[1], K, Y.shape[1]), 5, steps, price=price, cold=.15 * price)
        i = np.argmin(wrong + price * size)
        print(f'  price {price:4}: {summary(wrong, size, time.perf_counter() - start)} | cheapest: {wrong[i]} wrong, {size[i]} gates', flush=True)


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    mode = sys.argv[1]
    if mode == 'check':
        check(rng)
    if mode == 'compare':
        compare(rng, names=sys.argv[2:] or None)
    if mode == 'prices':
        prices(rng, *sys.argv[2:])
    if mode == 'partial':
        partial_data(sys.argv[2:])
