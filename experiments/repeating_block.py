"""
Find one small block that solves a task for inputs of any length.

The same block of two-input gates is used at every position. It gets the input bits of that
position and some state bits from the previous copy, and gives an output bit and new state
bits. Nobody says what the state means. Changing a gate changes all copies at once, and a
gate is paid for once, however often the block is repeated.

It learns from short numbers. Since the state is finite, following all states that can occur
next to those of the true rule shows whether it is right for every length: a proof, not a test.

  python repeating_block.py check
  python repeating_block.py chains            addition and other tasks along a chain
  python repeating_block.py examples          how few examples of 4-bit addition are enough?
  python repeating_block.py multiply          a block repeated in a grid, for multiplication
"""
import sys
import time

import numpy as np
from numba import njit, prange

import minimal_circuits as mc

# ------------------------------------------------- search
# A plan lists the copies of the block: which signals each one reads, where its outputs go.
# Signal 0 is constant 0, then the inputs, then whatever the copies write.


@njit(cache=True)
def table(t, a, b):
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
def evaluate(G, reads, writes, A, B, T, O, target, Y, mask, used, V):
    """Wrong output bits over all copies, and gates in one block"""
    d, K, W = reads.shape[1], len(A), G.shape[1]
    used[:] = False
    for o in O:
        used[o] = True
    size = 0
    for k in range(K - 1, -1, -1):
        if used[d + k]:
            c = mc.kind(T[k])
            size += c == 3
            if c & 1:
                used[A[k]] = True
            if c & 2:
                used[B[k]] = True
    for q in range(len(reads)):
        for i in range(d):
            V[i] = G[reads[q, i]]
        for k in range(K):
            if used[d + k]:
                for w in range(W):
                    V[d + k, w] = table(T[k], V[A[k], w], V[B[k], w])
        for o in range(len(O)):
            if writes[q, o] >= 0:
                G[writes[q, o]] = V[O[o]]
    wrong = 0
    for j in range(len(target)):
        for w in range(W):
            wrong += np.int64(mc.popcount((G[target[j], w] ^ Y[j, w]) & mask[j, w]))
    return wrong, size


@njit(cache=True)
def draw(seed, G, reads, writes, A, B, T, O, target, Y, mask, price, hot, cold, steps):
    np.random.seed(seed)
    d, K, m = reads.shape[1], len(A), len(O)
    G, A, B, T, O = G.copy(), A.copy(), B.copy(), T.copy(), O.copy()
    used, V = np.zeros(d + K, np.bool_), np.zeros((d + K, G.shape[1]), np.uint64)
    wrong, size = evaluate(G, reads, writes, A, B, T, O, target, Y, mask, used, V)
    live = used.copy()
    best = (wrong, size, 0, A.copy(), B.copy(), T.copy(), O.copy())
    for s in range(steps):
        heat = hot * (cold / hot) ** (s / steps)
        k = np.random.randint(K + 1)
        if k == K:
            what, j = 3, np.random.randint(m)
            old = O[j]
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
                continue
        w2, s2 = evaluate(G, reads, writes, A, B, T, O, target, Y, mask, used, V)
        change = (w2 - wrong) + price * (s2 - size)
        if change <= 0 or np.random.random() < np.exp(-change / heat):
            wrong, size = w2, s2
            live[:] = used
            if wrong < best[0] or (wrong == best[0] and size < best[1]):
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
def many(seeds, G, reads, writes, A, B, T, O, target, Y, mask, price, hot, cold, steps, wrong, size):
    for i in prange(len(seeds)):
        wrong[i], size[i], _, A[i], B[i], T[i], O[i] = draw(seeds[i], G, reads, writes, A[i], B[i], T[i], O[i], target, Y, mask, price, hot, cold, steps)


def pack(bits):
    """(signals, cases) booleans -> words"""
    pad = np.zeros((len(bits), -bits.shape[1] % 64), bool)
    return np.ascontiguousarray(np.packbits(np.concatenate([bits, pad], 1), axis=1, bitorder='little')).view(np.uint64).copy()


def search(problem, K, n, seed, steps, price=1., hot=None):
    inputs, count, reads, writes, target, Y, known = problem
    G = np.zeros((count, inputs.shape[1]), bool)
    G[1:1 + len(inputs)] = inputs
    A, B, T, O = mc.random_circuits(np.random.default_rng(seed), n, reads.shape[1], K, writes.shape[1])
    wrong, size = np.zeros(n, np.int64), np.zeros(n, np.int64)
    hot = hot or max(2., .2 * known.sum() ** .5)
    many(np.arange(n) + 1000 * seed, pack(G), reads, writes, A, B, T, O, target, pack(Y), pack(known), price, hot, .15 * price, steps, wrong, size)
    return wrong, size, [(A[i], B[i], T[i], O[i]) for i in range(n)]


def block(circuit, bits):
    """Plain evaluation of one copy: list of input bits (or arrays of bits) -> outputs"""
    V = list(bits)
    for a, b, t in zip(*circuit[:3]):
        V.append((int(t) >> (V[a] + 2 * V[b])) & 1)
    return [V[o] for o in circuit[3]]


def show(circuit, names, outs):
    A, B, T, O = circuit
    d, words = len(names), {8: '{a} & {b}', 14: '{a} | {b}', 6: '{a} ^ {b}', 9: '~({a} ^ {b})', 7: '~({a} & {b})', 1: '~({a} | {b})',
                            2: '{a} & ~{b}', 4: '~{a} & {b}', 11: '{a} | ~{b}', 13: '~{a} | {b}'}
    label, lines = {i: n for i, n in enumerate(names)}, []

    def name(s):
        if s in label:
            return label[s]
        k = s - d
        t = int(T[k])
        c = mc.kind(t)
        if c == 0:
            label[s] = '1' if t else '0'
        elif c < 3:
            x = name(A[k] if c == 1 else B[k])
            label[s] = x if t in (10, 12) else '~' + x
        else:
            a, b = name(A[k]), name(B[k])
            label[s] = f'g{len(lines)}'
            lines.append(f'{label[s]} = ' + words[t].format(a=a, b=b))
        return label[s]
    ends = [f'{o} = {name(s)}' for o, s in zip(outs, O)]
    return '; '.join(lines + ends)


# ------------------------------------------------- chains: one copy per position
# A rule is the true machine: step(state, input bits) -> (state, output bit). Only used to
# make examples and to prove the result. The search never sees its states.

def total(weights):
    """Lowest bit first: sum of weight * number, for numbers given bit by bit"""
    def step(carry, bits):
        v = carry + sum(w * b for w, b in zip(weights, bits))
        return v >> 1, v & 1
    return step


RULES = {  # name: (inputs per position, true machine, start, state bits offered)
    'a + b': (2, total((1, 1)), 0, 2),
    'a - b': (2, total((1, -1)), 0, 2),
    'a + b + c': (3, total((1, 1, 1)), 0, 2),
    '3 * a': (1, total((3,)), 0, 2),
    '5 * a': (1, total((5,)), 0, 3),
    'a > b, low bit first': (2, lambda s, x: ((x[0] if x[0] != x[1] else s),) * 2, 0, 2),
    'max(a, b), high bit first': (2, lambda s, x: ((s, x[0] if s == 1 else x[1]) if s else ((1 if x[0] > x[1] else 2 if x[1] > x[0] else 0), x[0] | x[1])), 0, 2)}


def chain(rule, length, cases=None):
    """All inputs of a length, or the given cases (cases, length, inputs)"""
    p, step, start, states = RULES[rule]
    if cases is None:
        cases = ((np.arange(2 ** (p * length))[:, None] >> np.arange(p * length)) & 1).reshape(-1, length, p)
    Y = np.zeros((length, len(cases)), bool)
    for c, x in enumerate(cases):
        s = start
        for i in range(length):
            s, Y[i, c] = step(s, [int(v) for v in x[i]])
    at = 1 + p * length  # copy i writes its output, then its states, from here on
    reads = np.array([[1 + p * i + j for j in range(p)] + ([0] * states if i == 0 else [at + (i - 1) * (1 + states) + 1 + j for j in range(states)]) for i in range(length)])
    writes = np.array([[at + i * (1 + states) + j for j in range(1 + states)] for i in range(length)])
    inputs = cases.reshape(len(cases), -1).T.astype(bool)
    return inputs, at + length * (1 + states), reads, writes, writes[:, 0], Y, np.ones_like(Y)


def prove(rule, circuit):
    """Follow every pair of (state of the block, true state) that can occur. Right for all lengths?"""
    p, step, start, states = RULES[rule]
    todo, seen = [((0,) * states, start)], set()
    while todo:
        pair = todo.pop()
        if pair in seen:
            continue
        seen.add(pair)
        assert len(seen) < 10000
        for v in range(2 ** p):
            x = [(v >> j) & 1 for j in range(p)]
            out, *new = block(circuit, x + list(pair[0]))
            true, y = step(pair[1], x)
            if out != y:
                return False
            todo.append((tuple(new), true))
    return True


def chains(seconds=4, n=16, K=20):
    print(f'One block for every position, learned from short inputs. {n} runs')
    # Length 3 is too short for a + b + c: what follows a carry of 2 is never seen there
    tasks = [(rule, {1: 8, 2: 4, 3: 3}[RULES[rule][0]], None) for rule in RULES] + [('a + b + c', 5, 512)]
    for rule, length, some in tasks:
        p, *_, states = RULES[rule]
        problem = chain(rule, length, some and np.random.default_rng(0).integers(0, 2, (some, length, p)))
        trial = 20000
        search(problem, K, 4, 9, 10)
        start = time.perf_counter()
        search(problem, K, 4, 9, trial)
        steps = int(seconds * trial / (time.perf_counter() - start))
        start = time.perf_counter()
        wrong, size, found = search(problem, K, n, 1, steps)
        took = (time.perf_counter() - start) / np.ceil(n / 4)
        good = [i for i in range(n) if wrong[i] == 0]
        proven = [i for i in good if prove(rule, found[i])]
        print(f'{rule}: learned from {some or 'all'} inputs of length {length}, {len(good)}/{n} fit all examples, {len(proven)} proven for every length, {took:.1f} s per run', flush=True)
        if proven:
            i = min(proven, key=lambda i: size[i])
            print(f'    {size[i]} gates per position: ' + show(found[i], list('abc'[:p]) + [f's{j}' for j in range(states)], ['out'] + [f"s{j}'" for j in range(states)]))


def few(n=16, K=20, steps=1_000_000, reps=8):
    print(f'4-bit addition from few random examples. The cheapest of {n} runs (errors + gates), {reps} different sets of examples')
    for m in (3, 5, 8, 12, 20, 40):
        proofs, sizes = 0, []
        for rep in range(reps):
            cases = np.random.default_rng(rep).integers(0, 2, (m, 4, 2))
            wrong, size, found = search(chain('a + b', 4, cases), K, n, rep, steps, price=.3)
            i = int(np.argmin(wrong + .3 * size))
            proofs += prove('a + b', found[i])
            sizes.append(int(size[i]))
        print(f'  {m:3} examples: proven right for every length {proofs}/{reps}, gates {sizes}', flush=True)


# ------------------------------------------------- grid: multiplication
# Copy (i, j) sees bit i of a, bit j of b, a value from the row above and one from its right

def grid(length, cases=None):
    if cases is None:
        cases = np.stack(np.meshgrid(np.arange(2 ** length), np.arange(2 ** length)), -1).reshape(-1, 2)
    n = length
    bit = lambda v, i: np.array([(int(x) >> i) & 1 for x in v], bool)
    inputs = np.stack([bit(cases[:, 0], i) for i in range(n)] + [bit(cases[:, 1], i) for i in range(n)])
    at, reads, writes = 1 + 2 * n, [], []
    down = lambda i, j: at + 2 * (j * n + i)  # each copy writes two signals: down, and left
    left = lambda i, j: down(i, j) + 1
    for j in range(n):
        for i in range(n):
            above = 0 if j == 0 else down(i + 1, j - 1) if i < n - 1 else left(n - 1, j - 1)
            reads.append([1 + i, 1 + n + j, above, left(i - 1, j) if i else 0])
            writes.append([down(i, j), left(i, j)])
    target = [down(0, j) for j in range(n)] + [down(i, n - 1) for i in range(1, n)] + [left(n - 1, n - 1)]
    product = np.array([int(a) * int(b) for a, b in cases], object)
    Y = np.stack([bit(product, k) for k in range(2 * n)])
    return inputs, at + 2 * n * n, np.array(reads), np.array(writes), np.array(target), Y, np.ones_like(Y)


def run_plain(problem, circuit):
    """Wrong bits of a block on a problem, by plain evaluation"""
    inputs, count, reads, writes, target, Y, _ = problem
    G = [np.zeros(inputs.shape[1], int)] + [x.astype(int) for x in inputs] + [None] * (count - 1 - len(inputs))
    for r, w in zip(reads, writes):
        for o, v in zip(w, block_arrays(circuit, [G[i] for i in r])):
            G[o] = v
    return int(sum((G[t] != y).sum() for t, y in zip(target, Y)))


def block_arrays(circuit, V):
    V = list(V)
    for a, b, t in zip(*circuit[:3]):
        V.append((int(t) >> (V[a] + 2 * V[b])) & 1)
    return [V[o] for o in circuit[3]]


def multiply(seconds=6, n=16, K=20):
    rng = np.random.default_rng(0)
    big = {m: grid(m, np.array([[int.from_bytes(rng.bytes(8), 'little') % 2 ** m for _ in range(2)] for _ in range(200)] + [[2 ** m - 1] * 2], object)) for m in (8, 32)}
    for length in (2, 3):
        problem = grid(length)
        search(problem, K, 4, 9, 10)
        start = time.perf_counter()
        search(problem, K, 4, 9, 20000)
        steps = int(seconds * 20000 / (time.perf_counter() - start))
        wrong, size, found = search(problem, K, n, 1, steps, price=.3)
        good = [i for i in range(n) if wrong[i] == 0]
        right = [i for i in good if all(run_plain(b, found[i]) == 0 for b in big.values())]
        # If a block always keeps  a*b + above + right = down + 2 * left,  every size follows
        law = lambda c: all((lambda o: a * b + s + r == o[0] + 2 * o[1])(block(c, [a, b, s, r])) for a in (0, 1) for b in (0, 1) for s in (0, 1) for r in (0, 1))
        proven = [i for i in right if law(found[i])]
        print(f'learned from {length} x {length} bits: {len(good)}/{n} fit all examples, {len(right)} also right on 201 products of 8 and of 32 bits, {len(proven)} proven for every size', flush=True)
        if right:
            i = min(proven or right, key=lambda i: size[i])
            print(f'    {size[i]} gates: ' + show(found[i], ['a', 'b', 'above', 'right'], ['down', 'left']))


def check():
    # The textbook blocks must pass, a wrong one must fail, and packed must equal plain evaluation
    adder = tuple(np.array(x) for x in ([0, 0, 4, 4, 5], [1, 1, 2, 2, 7], [6, 8, 6, 8, 14], [6, 8, 3]))
    assert prove('a + b', adder) and not prove('a - b', adder)
    assert run_plain(chain('a + b', 4), adder) == 0
    for problem in (chain('a + b + c', 2), chain('max(a, b), high bit first', 3), grid(3)):
        wrong, size, found = search(problem, 10, 8, 3, 300)
        assert [run_plain(problem, c) for c in found] == list(wrong)
    a, b = 123456789, 987654321
    x = np.array([[[(v >> i) & 1 for v in (a, b)] for i in range(32)]])
    _, _, _, _, _, Y, _ = chain('a + b', 32, x)
    assert sum(int(y[0]) << i for i, y in enumerate(Y)) == (a + b) % 2 ** 32
    print('textbook adder block is proven right, a wrong one is rejected, packed and plain evaluation agree')


if __name__ == '__main__':
    for mode in sys.argv[1:]:
        {'check': check, 'chains': chains, 'examples': few, 'multiply': multiply}[mode]()
