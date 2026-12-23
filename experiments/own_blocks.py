"""
Building on discovered blocks: programs whose operators are blocks found earlier.

repeating_block.py finds gate blocks for a + b, a - b and a > b from examples. Here each of
them counts as one operator on whole numbers, next to bitwise gates and "shift in one bit".
The search looks for the body of a loop: it reads the inputs of its step and some state
words, and writes an output bit and new states. It learns from inputs and outputs for small
numbers only. A flag is a word of all ones or all zeros.

  python own_blocks.py check
  python own_blocks.py find [--names divide ...]     compare with a search on plain gates
"""
import argparse
import math
import time

import numpy as np
from numba import njit, prange

import minimal_circuits as mc
import repeating_block as rb

ADD, SUB, GT, SHIFT = 16, 17, 18, 19  # 0..15 are the bitwise gates
NAMES = {ADD: '{a} + {b}', SUB: '{a} - {b}', GT: '{a} > {b}', SHIFT: '2*{a} + bit({b})'}


@njit(cache=True)
def uses(op):
    return 3 if op >= 16 else mc.kind(op)


@njit(cache=True)
def operate(op, a, b, out, full):
    for c in range(len(out)):
        x, y = a[c], b[c]
        if op == ADD:
            r = x + y
        elif op == SUB:
            r = x - y
        elif op == GT:
            r = full if x > y else np.uint32(0)
        elif op == SHIFT:
            r = (x << np.uint32(1)) | (y & np.uint32(1))
        else:
            r = np.uint32(0)
            if op & 1:
                r |= ~x & ~y
            if op & 2:
                r |= x & ~y
            if op & 4:
                r |= ~x & y
            if op & 8:
                r |= x & y
        out[c] = r & full


@njit(cache=True)
def bits_in(x):
    return np.int64(mc.popcount(np.uint64(x)))


@njit(cache=True)
def evaluate(X, start, final, per_step, V, P, A, B, T, O, full, used):
    """
    Signals of the body: 0, all ones, the inputs of the step, the states, then the slots.
    X (steps, inputs, cases), start and final (states, cases), per_step (steps, cases) bits.
    """
    steps, U, C = X.shape
    m, d, K = len(start), 2 + X.shape[1] + len(start), len(A)
    used[:] = False
    # A state matters if it is an output at the end or if the body reads it
    want = np.zeros(m, np.bool_)
    for i in range(m):
        want[i] = final[i, 0] != np.uint32(0xFFFFFFFF)
    if len(per_step):
        used[O[m]] = True
    changed = True
    while changed:
        changed = False
        for i in range(m):
            if want[i]:
                used[O[i]] = True
        for k in range(K - 1, -1, -1):
            if used[d + k]:
                q = uses(T[k])
                if q & 1:
                    used[A[k]] = True
                if q & 2:
                    used[B[k]] = True
        for i in range(m):
            if used[2 + U + i] and not want[i]:
                want[i] = changed = True
    size = 0
    for k in range(K):
        size += used[d + k] and uses(T[k]) == 3
    V[0], V[1] = 0, full
    for i in range(m):
        V[2 + U + i] = start[i]
    wrong = 0
    for t in range(steps):
        for u in range(U):
            V[2 + u] = X[t, u]
        for k in range(K):
            if used[d + k]:
                operate(T[k], V[A[k]], V[B[k]], V[d + k], full)
        if len(per_step):
            for c in range(C):
                wrong += (V[O[m], c] ^ per_step[t, c]) & np.uint32(1)
        for i in range(m):
            if want[i]:
                P[i] = V[O[i]]
        for i in range(m):
            if want[i]:
                V[2 + U + i] = P[i]
    for i in range(m):
        if final[i, 0] != np.uint32(0xFFFFFFFF):
            for c in range(C):
                wrong += bits_in(V[2 + U + i, c] ^ final[i, c])
    return wrong, size


@njit(cache=True)
def draw(seed, X, start, final, per_step, K, full, price, hot, cold, steps):
    np.random.seed(seed)
    U, C, m = X.shape[1], X.shape[2], len(start)
    d, outs = 2 + U + m, m + (1 if len(per_step) else 0)
    V, P, used = np.zeros((d + K, C), np.uint32), np.zeros((m, C), np.uint32), np.zeros(d + K, np.bool_)
    A, B, T, O = np.zeros(K, np.int64), np.zeros(K, np.int64), np.random.randint(0, 20, K), np.random.randint(0, d + K, outs)
    for k in range(K):
        A[k], B[k] = np.random.randint(d + k), np.random.randint(d + k)
    wrong, size = evaluate(X, start, final, per_step, V, P, A, B, T, O, full, used)
    live, energy = used.copy(), wrong + price * size
    best = (wrong, size, 0, A.copy(), B.copy(), T.copy(), O.copy())
    for s in range(steps):
        heat = hot * (cold / hot) ** (s / steps)
        k = np.random.randint(K + 1)
        if k == K:
            what, k = 3, np.random.randint(outs)
            old, O[k] = O[k], np.random.randint(d + K)
        else:
            what = np.random.randint(3)
            if what == 0:
                old, A[k] = A[k], np.random.randint(d + k)
            elif what == 1:
                old, B[k] = B[k], np.random.randint(d + k)
            else:
                old, T[k] = T[k], np.random.randint(16) if np.random.random() < .5 else np.random.randint(16, 20)
            if not live[d + k]:
                continue
        w2, s2 = evaluate(X, start, final, per_step, V, P, A, B, T, O, full, used)
        new = w2 + price * s2
        if new <= energy or np.random.random() < np.exp((energy - new) / heat):
            energy, live[:] = new, used
            if w2 < best[0] or (w2 == best[0] and s2 < best[1]):
                best = (w2, s2, s, A.copy(), B.copy(), T.copy(), O.copy())
        elif what == 0:
            A[k] = old
        elif what == 1:
            B[k] = old
        elif what == 2:
            T[k] = old
        else:
            O[k] = old
    return best


@njit(parallel=True, cache=True)
def many(seeds, X, start, final, per_step, K, full, price, hot, cold, steps, stats, A, B, T, O):
    for i in prange(len(seeds)):
        stats[i, 0], stats[i, 1], stats[i, 2], A[i], B[i], T[i], O[i] = draw(seeds[i], X, start, final, per_step, K, full, price, hot, cold, steps)


# ------------------------------------------------- tasks
# make(length, cases) -> width, inputs per step, start of the states, wanted end (None: free), output bit per step

def flag(bits, full):
    return [full if b else 0 for b in bits]


def divide(n, cases):
    """a / b, highest bit of a first. Wanted: a bit of the quotient per step, the remainder at the end"""
    w = n + 1
    full = 2 ** w - 1
    X = [[flag([(a >> t) & 1 for a, b in cases], full), [b for a, b in cases]] for t in reversed(range(n))]
    return w, X, [[0] * len(cases)], [[a % b for a, b in cases]], [[(a // b >> t) & 1 for a, b in cases] for t in reversed(range(n))]


def multiply(n, cases):
    """a * b, highest bit of b first. Wanted: the product at the end"""
    w = 2 * n
    X = [[flag([(b >> t) & 1 for a, b in cases], 2 ** w - 1), [a for a, b in cases]] for t in reversed(range(n))]
    return w, X, [[0] * len(cases)], [[a * b for a, b in cases]], []


def gcd(n, cases):
    """Greatest common divisor. States start as a and b, enough steps for subtracting"""
    return n, [[] for _ in range(2 ** (n + 1) - 2)], [[a for a, b in cases], [b for a, b in cases]], [[math.gcd(a, b) for a, b in cases], None], []


def root(n, cases):
    """
    Square root of a number of 2 n bits, two bits per step. Wanted: a bit of the root per step
    and the remainder at the end, as for the division
    """
    w = n + 2
    full = 2 ** w - 1
    X = [[flag([(a >> 2 * t + 1) & 1 for a, in cases], full), flag([(a >> 2 * t) & 1 for a, in cases], full)] for t in reversed(range(n))]
    return w, X, [[0] * len(cases)] * 2, [[a - math.isqrt(a) ** 2 for a, in cases], None], \
        [[(math.isqrt(a) >> t) & 1 for a, in cases] for t in reversed(range(n))]


def order(n, cases):
    """min(a, b) and max(a, b), one step"""
    return n, [[[a for a, b in cases], [b for a, b in cases]]], [[0] * len(cases)] * 2, [[min(c) for c in cases], [max(c) for c in cases]], []


pairs = lambda n, low=0: [(a, b) for a in range(low, 2 ** n) for b in range(low, 2 ** n)]
# name: (make, learn from, cases, inputs per step, slots, large length for the test, price, heat, seconds factor)
TASKS = {'order': (order, 4, pairs(4), 'ab', 10, 32, 1., 6., 1), 'multiply': (multiply, 3, pairs(3), ['bit of b', 'a'], 10, 32, 1., 4., 1),
         'divide': (divide, 4, [(a, b) for a, b in pairs(4) if b], ['bit of a', 'b'], 12, 32, 1., 6., 1),
         'gcd': (gcd, 3, pairs(3, 1), [], 10, 9, .2, 3., 5),
         'root': (root, 4, [(a,) for a in range(256)], ['bit 1', 'bit 0'], 14, 32, .5, 6., 5)}


def arrays(task):
    w, X, start, final, per_step = task
    C = len(start[0])
    word = lambda x: np.array(x, np.uint32)
    return (word(X).reshape(len(X), -1, C), word(start), word([[0xFFFFFFFF] * C if f is None else f for f in final]),
            word(per_step).reshape(-1, C)), np.uint32(2 ** w - 1)


# ------------------------------------------------- running a program with the real blocks

def discover_blocks():
    """The three gate blocks, found from examples and proven right for every length"""
    found = {}
    for op, rule in ((ADD, 'a + b'), (SUB, 'a - b'), (GT, 'a > b, low bit first')):
        wrong, size, circuits = rb.search(rb.chain(rule, 4), 20, 16, 1, 300_000)
        good = [i for i in range(16) if wrong[i] == 0 and rb.prove(rule, circuits[i])]
        i = min(good, key=lambda i: size[i])
        found[op] = circuits[i], int(size[i])
    return found


def run_block(circuit, a, b, w):
    """Chain of copies of a gate block over the bits of two numbers: word of outputs, last output"""
    state, r, out = [0] * (len(circuit[3]) - 1), 0, 0
    for i in range(w):
        out, *state = rb.block(circuit, [(a >> i) & 1, (b >> i) & 1] + state)
        r |= out << i
    return r, out


def execute(program, task, blocks=None):
    """Plain Python on integers of any width. With blocks, the operators run on discovered gates"""
    w, X, start, final, per_step = task
    A, B, T, O = program
    full, wrong = 2 ** w - 1, 0

    def apply(op, x, y):
        if op == SHIFT:
            return (x << 1 | y & 1) & full
        if op < 16:
            return ((~x & ~y if op & 1 else 0) | (x & ~y if op & 2 else 0) | (~x & y if op & 4 else 0) | (x & y if op & 8 else 0)) & full
        if blocks:
            r, last = run_block(blocks[op][0], x, y, w)
            return (full if last else 0) if op == GT else r
        return {ADD: x + y, SUB: x - y, GT: full if x > y else 0}[op] & full
    for c in range(len(start[0])):
        states = [s[c] for s in start]
        for t, step in enumerate(X):
            V = [0, full] + [x[c] for x in step] + states
            for a, b, op in zip(A, B, T):
                V.append(apply(int(op), V[a], V[b]))
            if per_step:
                wrong += (V[O[len(start)]] ^ per_step[t][c]) & 1
            states = [V[o] for o in O[:len(start)]]
        wrong += sum(bin(s ^ f[c]).count('1') for s, f in zip(states, final) if f is not None)
    return wrong


def text(program, inputs, m, per_step):
    A, B, T, O = program
    label = dict(enumerate(['0', 'ones'] + list(inputs) + [f's{i}' for i in range(m)]))
    d, lines = len(label), []

    def name(s):
        if s in label:
            return label[s]
        k = s - d
        op, q = int(T[k]), uses(int(T[k]))
        if q == 0:
            label[s] = 'ones' if op else '0'
        elif q < 3:
            x = name(int(A[k] if q == 1 else B[k]))
            label[s] = x if op in (10, 12) else '~' + x
        else:
            a, b = name(int(A[k])), name(int(B[k]))
            form = NAMES[op] if op >= 16 else {8: '{a} & {b}', 14: '{a} | {b}', 6: '{a} ^ {b}', 9: '~({a} ^ {b})', 7: '~({a} & {b})',
                                               1: '~({a} | {b})', 2: '{a} & ~{b}', 4: '~{a} & {b}', 11: '{a} | ~{b}', 13: '~{a} | {b}'}[op]
            label[s] = f'v{len(lines)}'
            lines.append(f'{label[s]} = ' + form.format(a=a, b=b))
        return label[s]
    ends = [f"s{i}' = {name(int(O[i]))}" for i in range(m)] + ([f'out = {name(int(O[m]))}'] if per_step else [])
    return '; '.join(lines + ends)


def large(name, n, count):
    import random
    rng = random.Random(1)
    number = lambda bits: rng.getrandbits(rng.choice([bits, bits, bits // 2 + 1]))
    if name == 'root':
        return [(number(2 * n),) for _ in range(count)] + [(2 ** (2 * n) - 1,), (0,), ((2 ** n - 1) ** 2,), ((2 ** n - 1) ** 2 - 1,)]
    return [(number(n) or 1, number(n) or 1) for _ in range(count)] + [(2 ** n - 1, 1), (1, 2 ** n - 1), (2 ** n - 1,) * 2]


def find(names, seconds, runs):
    blocks = discover_blocks()
    print('blocks found and proven first: ' + ', '.join(f'{NAMES[o].format(a="a", b="b")} ({s} gates per bit)' for o, (_, s) in blocks.items()), flush=True)
    for name in names or TASKS:
        make, n, cases, inputs, K, big, price, hot, factor = TASKS[name]
        task = make(n, cases)
        data, full = arrays(task)
        m, outs = len(data[1]), len(data[1]) + (len(task[4]) > 0)

        def go(runs, seed, steps):
            stats, out = np.zeros((runs, 3), np.int64), [np.zeros((runs, s), np.int64) for s in (K, K, K, outs)]
            many(np.arange(runs) + 1000 * seed, *data, K, full, price, hot, .15 * price, steps, stats, *out)
            return stats, [tuple(o[i] for o in out) for i in range(runs)]
        go(4, 9, 10)
        start = time.perf_counter()
        go(4, 9, 5000)
        steps = int(factor * seconds * 5000 / (time.perf_counter() - start))
        start = time.perf_counter()
        stats, programs = go(runs, 1, steps)
        took = (time.perf_counter() - start) / np.ceil(runs / 4)
        good = [i for i in range(runs) if stats[i, 0] == 0]
        test = make(big, large(name, big, 100))
        right = [i for i in good if execute(programs[i], test) == 0]
        print(f'{name}: learned from all {len(cases)} cases of {n} bits: {len(good)}/{runs} fit, {len(right)} of them right for {big} bits, {took:.1f} s per run', flush=True)
        if good:
            i = min(good, key=lambda i: stats[i, 1])
            real = execute(programs[i], make(big, large(name, big, 10)), blocks)
            print(f'    smallest: {stats[i, 1]} operators, ' + ('right' if i in right else 'WRONG') + f' for {big} bits, with the discovered gate blocks inside: {real} wrong bits')
            print('    ' + text(programs[i], inputs, m, len(task[4]) > 0))
        # The same function as one flat circuit of gates, for the same time
        numbers = len(cases[0])
        width = 2 * n if name == 'root' else n
        Xb = np.array([[(v >> i) & 1 for v in c for i in range(width)] for c in cases], bool)
        want = [np.array(f) for f in task[3] if f is not None] + [np.array(p) for p in task[4]]
        Yb = np.concatenate([(w[:, None] >> np.arange(task[0])) & 1 for w in want[:len(want) - len(task[4])]] + [w[:, None] for w in want[len(want) - len(task[4]):]], 1).astype(bool)
        flat = lambda runs, steps: mc.run_drawn(Xb, Yb, mc.random_circuits(np.random.default_rng(1), runs, Xb.shape[1], 80, Yb.shape[1]), 1, steps, price=.1, hot=5., cold=.015)
        flat(4, 10)
        start = time.perf_counter()
        flat(4, 20000)
        wrong, size, _ = flat(runs, int(factor * seconds * 20000 / (time.perf_counter() - start)))
        print(f'    plain gates, same time: {(wrong == 0).sum()}/{runs} fit' + (f', smallest {size[wrong == 0].min()} gates' if (wrong == 0).any() else f', best has {wrong.min()} wrong bits'), flush=True)


def check():
    import random
    blocks = discover_blocks()
    rng = random.Random(0)
    for _ in range(300):
        a, b = rng.getrandbits(32), rng.getrandbits(32)
        assert run_block(blocks[ADD][0], a, b, 32)[0] == (a + b) % 2 ** 32
        assert run_block(blocks[SUB][0], a, b, 32)[0] == (a - b) % 2 ** 32
        assert run_block(blocks[GT][0], a, b, 32)[1] == (a > b)
    for name, (make, n, cases, inputs, K, *_) in TASKS.items():
        task = make(n, cases)
        data, full = arrays(task)
        m, outs = len(data[1]), len(data[1]) + (len(task[4]) > 0)
        stats, out = np.zeros((8, 3), np.int64), [np.zeros((8, s), np.int64) for s in (K, K, K, outs)]
        many(np.arange(8), *data, K, full, 1., 5., .5, 300, stats, *out)
        for i in range(8):
            assert execute(tuple(o[i] for o in out), task) == stats[i, 0], name
    print('discovered blocks compute 32-bit sums, differences and comparisons. Fast and plain execution of programs agree')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'find'])
    p.add_argument('--names', nargs='*')
    p.add_argument('--seconds', type=float, default=6.)
    p.add_argument('--runs', type=int, default=16)
    a = p.parse_args()
    check() if a.mode == 'check' else find(a.names, a.seconds, a.runs)
