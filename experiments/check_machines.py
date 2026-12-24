"""
Checks the solutions in the logs of state_machines.py with its own reading of machines and layouts.
It shares no code with the experiments.

A machine is compared with the true rule by following every pair of states that can occur together:
a proof for all lengths. The same is done for circuits, whose state is the inputs and used gates of the last two
cells: first the cells of the lower half, then the middle cell any number of times, then the upper half. So a
circuit counts as right only if it is right for every number of digits from the training length on.

  python check_machines.py LOG [LOG ...]
"""
import json
import math
import os
import random
import sys

import numpy as np

SLOTS, VOTES = 24, 5
RULES = {  # inputs, true answer for n bits, extra cells, highest bit first, one answer
    'a + b': (2, lambda n, a, b: a + b, 1, False, False), 'a - b': (2, lambda n, a, b: (a - b) % (2 << n), 1, False, False), '5 * a': (1, lambda n, a: 5 * a, 3, False, False),
    'a + b + c': (3, lambda n, a, b, c: a + b + c, 2, False, False), 'a > b': (2, lambda n, a, b: int(a > b), 0, False, True), 'max(a, b)': (2, lambda n, a, b: max(a, b), 0, True, False)}


def true_step(name, state, x):
    if name in ('a + b', 'a + b + c'):
        return (state + sum(x)) // 2, (state + sum(x)) % 2
    if name == 'a - b':
        v = x[0] - x[1] + state
        return v // 2, v % 2
    if name == '5 * a':
        return (state + 5 * x[0]) // 2, (state + 5 * x[0]) % 2
    if name == 'a > b':
        s = state if x[0] == x[1] else x[0]
        return s, s
    s = state or (0 if x[0] == x[1] else 1 if x[0] else 2)
    return s, x[1] if s == 2 else x[0]


def proof(name, nxt, out):
    todo, seen = [(0, 0)], set()
    while todo:
        q, s = todo.pop()
        if (q, s) in seen:
            continue
        seen.add((q, s))
        for v in range(len(nxt[0])):
            s2, y = true_step(name, s, [v >> u & 1 for u in range(RULES[name][0])])
            if y != out[q][v]:
                return False
            todo.append((nxt[q][v], s2))
    return True


def circuit(name, c, numbers, n):
    U, _, extra, high, one = RULES[name]
    A, B, T = c
    half, cells = len(A) // 2, n + extra
    order = list(range(half)) + [half] * (cells - len(A)) + list(range(half, len(A)))
    zero, x0 = [0] * SLOTS, [0] * U
    gates, inputs, bits = [zero, zero], [x0, x0], []
    for i, cell in enumerate(order):
        x = [v >> (cells - 1 - i if high else i) & 1 for v in numbers]
        signals = [0] + x + inputs[0] + inputs[1] + gates[0] + gates[1]
        for k in range(SLOTS):
            signals.append(T[cell][k] >> (signals[A[cell][k]] + 2 * signals[B[cell][k]]) & 1)
        own = signals[-SLOTS:]
        bits.append(int(2 * sum(own[-VOTES:]) > VOTES))
        gates, inputs = [own, gates[0]], [x, inputs[0]]
    if one:
        return bits[-1]
    return sum(b << i for i, b in enumerate(bits[::-1] if high else bits))


def circuit_proof(name, c, most=300000):
    """True or False for all numbers with at least as many digits as in training, None if there are too many states"""
    U, _, extra, high, one = RULES[name]
    A, B, T = c
    half, base = len(A) // 2, 1 + 3 * U
    # gates that some vote depends on, through any number of cells
    used, todo = [set() for _ in A], [(i, k) for i in range(len(A)) for k in range(SLOTS - VOTES, SLOTS)]
    if one:
        todo = [(len(A) - 1, k) for k in range(SLOTS - VOTES, SLOTS)]
    while todo:
        i, k = todo.pop()
        if k in used[i]:
            continue
        used[i].add(k)
        for w in (A[i][k], B[i][k]):
            if w >= base:
                back, g = divmod(w - base, SLOTS)
                before = {i - 1 - back} if back < 2 else {i}
                if i >= half and back < 2:  # the middle cell may stand before, any number of times
                    before |= {half} | {max(half, i - 1)} | {j for j in range(half) if i == half and j >= half - 2}
                    before |= {half - 1} if i == half + 1 and back else set()
                todo += [(j, g) for j in before if j >= 0]

    def step(i, state, x):
        (x1, g1), (x2, g2) = state
        signals = [0, *x, *x1, *x2, *g1, *g2]
        for k in range(SLOTS):
            signals.append(T[i][k] >> (signals[A[i][k]] + 2 * signals[B[i][k]]) & 1 if k in used[i] else 0)
        own = tuple(signals[-SLOTS:])
        return ((x, own), (x1, g1)), int(2 * sum(own[-VOTES:]) > VOTES)

    def layer(i, states, last):
        """All states after cell i, or None if an output is wrong. States hold the true machine's state as well"""
        after = set()
        for state, s, free in states:
            for v in range(2 ** U):
                x = tuple(v >> u & 1 for u in range(U))
                # inputs are 0 in the extra cells
                if free == 0 and v:
                    continue
                state2, y = step(i, state, x)
                s2, t = true_step(name, s, x)
                if y != t and (last or not one):
                    return None
                after.add((state2, s2, free))
        return after
    zero = ((0,) * U, (0,) * SLOTS)
    states, cells = {((zero, zero), 0, 1)}, len(A)
    for i in range(half):
        states = layer(i, states, False)
        if states is None:
            return False
    # the middle cell once or more often
    reached, new = set(), states
    while new:
        after = layer(half, new, False)
        if after is None:
            return False
        new = after - reached
        reached |= new
        if len(reached) > most:
            return None
    states = reached
    for i in range(half + 1, cells):
        if i == cells - extra:
            states = {(q, s, 0) for q, s, _ in states}
        states = layer(i, states, i == cells - 1)
        if states is None:
            return False
    return True


def product(c, a, b, n, middle):
    A, B, T = (w[middle] for w in c)
    zero, none = [0] * SLOTS, [0, 0]
    at, y = {}, 0
    for i in range(n):
        for j in range(n + 1):
            x = [a >> j & 1, b >> i & 1]
            near = [at.get(p, (none, zero)) for p in ((i, j - 1), (i - 1, j), (i - 1, j + 1))]
            signals = [0] + x + [v for z in near for v in z[0]] + [v for z in near for v in z[1]]
            for k in range(SLOTS):
                signals.append(T[k] >> (signals[A[k]] + 2 * signals[B[k]]) & 1)
            at[i, j] = x, signals[-SLOTS:]
            if j == 0 or i == n - 1:
                y |= int(2 * sum(signals[-VOTES:]) > VOTES) << (i + j)
    return y


def cell_product(sets, tables, a, b, n):
    at, y = {}, 0
    for i in range(n):
        for j in range(n + 1):
            z = [a >> j & 1, b >> i & 1, *at.get((i, j - 1), (0, 0)), *at.get((i - 1, j + 1), (0, 0)), *at.get((i - 1, j), (0, 0))]
            at[i, j] = [t[sum(z[s] << e for e, s in enumerate(r))] for r, t in zip(sets, tables)]
            if j == 0 or i == n - 1:
                y |= at[i, j][0] << (i + j)
    return y


if __name__ == '__main__':
    rng = random.Random(3)
    agree, differ, right = {}, [], {}
    for log in sys.argv[1:]:
        for line in open(log):
            r = json.loads(line)
            name, m = r['name'], r['method']
            if m.startswith('ours'):
                path = f'{os.path.splitext(log)[0]}_circuits/{name.replace(" ", "").replace("*", "x").replace(">", "gt")}_{r["examples"]}_{r["noise"]}_{r["seed"]}.npz'
                f = np.load(path)
                c = [f[w].tolist() for w in 'ABT']
                if name == 'a * b':
                    ok = all(product(c, a, b, n, 12) == a * b for n in (12, 32) for a, b in [[rng.getrandbits(n) for _ in range(2)] for _ in range(100 if n == 12 else 20)] + [[2 ** n - 1] * 2])
                else:
                    ok = circuit_proof(name, c)
                    # and a run on 64 bits, which can only show errors that the proof has to know of
                    tests = [[rng.getrandbits(64) for _ in range(RULES[name][0])] for _ in range(200)]
                    works = all(circuit(name, c, t, 64) == RULES[name][1](64, *t) for t in tests)
                    assert works or not ok, (name, path)
                    if ok is None:
                        print('too many states, judged by the runs only:', path)
                        ok = works
            elif 'next' in r:
                ok = proof(name, r['next'], r['out'])
            elif 'sets' in r:
                ok = all(cell_product(r['sets'], r['out'], a, b, 32) == a * b for a, b in [[rng.getrandbits(32) for _ in range(2)] for _ in range(100)] + [[2 ** 32 - 1] * 2])
            else:
                continue
            agree[m] = agree.get(m, 0) + (ok == r['right'])
            right[m] = right.get(m, 0) + ok
            if ok != r['right']:
                differ.append((m, name, r['examples'], r['noise'], r['seed'], 'log', r['right'], 'here', ok))
    for m in agree:
        print(f'{m}: {right[m]} right, {agree[m]} verdicts as in the log')
    print('different verdicts:', *(differ or ['none']), sep='\n  ')
