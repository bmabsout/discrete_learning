"""
The classical way: learn a finite-state machine from the same examples.

A number is read digit by digit in the order of the cells of reuse_descent.py. The symbol of a step
is what the cell sees as its own inputs, the output of a step is the bit that the cell votes for, so
both methods get the same bits at the same places. The machines have more built in: one rule for all
steps, and a memory that only passes from one step to the next. In our layout both are only cheap.

  merge      state merging with evidence (red-blue, EDSM) for Mealy machines, no error allowed
  smallest   the smallest Mealy machine without an error, by SAT, tried with 1, 2, 3 ... states
  merge-mdl  the same merging, but a merge must raise the marginal likelihood of the outputs
             (Beta prior per transition, best of three priors by description length): tolerates noise
  table-mdl  annealing over the transition table for every number of states, least description of
             table + exceptions: our loss, on the classical representation. Tolerates noise
  ours       PopDescent over gates and wires (population_descent.py, method pop), files' settings

Prediction, written before the main runs (24 December 2026): on the one-pass tasks the state machines
need 5 to 10 times fewer examples than ours (about 10 against 50 to 100) and a thousandth of the time.
With noise, merge and smallest fail already at 1 %; ours survives 1 and 3 % with 200 or more examples
and mostly 10 % on addition, but the two noise-tolerant state machines do too, with fewer examples.

  python state_machines.py check
  python state_machines.py machines LOG [--noise 0 .01] [--examples 5 10] [--seeds 8]     all CPUs, one run each
  python state_machines.py ours     LOG [--seconds 10] ...                                one run on all CPUs
  python state_machines.py table    LOG [LOG ...]
  python state_machines.py onepass                       why products and roots need more than one pass
  python state_machines.py grid     LOG [--examples 5 10]    smallest two-dimensional machine for products
  python state_machines.py grid     LOG --kinds annealed --noise .01 --limit 10    the same cell with errors allowed

The kind 'annealed' was added after the other runs, so nothing was predicted for it. The verdict 'right' in the
logs comes from about 2000 samples; check_machines.py proves it for all lengths (one pass) and has the last word.
"""
import argparse
import itertools
import json
import math
import multiprocessing as mp
import os
import threading
import time

import numpy as np
from numba import njit
from pysat.solvers import Solver

import population_descent as pd
import reuse_descent as rd

NAMES = ['a + b', 'a - b', '5 * a', 'a + b + c', 'a > b', 'max(a, b)']
METHODS = ['merge', 'smallest', 'merge-mdl', 'table-mdl']
STATES = {'a + b': 2, 'a - b': 2, '5 * a': 5, 'a + b + c': 3, 'a > b': 2, 'max(a, b)': 3}  # of the smallest true machine

# ------------------------------------------------- data


def training(name, n, examples, seed, noise=0.):
    """The training set that population_descent.run draws for this seed, with some output bits flipped"""
    X, Y = rd.data(name, n, examples, np.random.default_rng(seed))
    return X, Y ^ (np.random.default_rng([seed, 77]).random(Y.shape) < noise).astype(np.uint8)


def traces(name, X, Y):
    """Steps (case, step) of symbols and of outputs, -1 where the cell has no output"""
    U, _, extra, high, one = rd.TASKS[name]
    M = (len(X) - 1) // U
    symbols = sum(X[1 + u::U].astype(np.int64) << u for u in range(U)).T
    outputs = np.full(symbols.shape, -1)
    if one:
        outputs[:, -1] = Y[0]
    else:
        outputs[:] = (Y[::-1] if high else Y).T
    return np.ascontiguousarray(symbols), outputs


def testset(name, n, count=1000):
    """Long numbers, among them hard ones: long carries, equal numbers, differences only in low bits"""
    U, f, extra, high, one = rd.TASKS[name]
    rng = np.random.default_rng(99)
    draw = lambda: sum(int(b) << i for i, b in enumerate(rng.integers(0, 2, n)))
    top = 2 ** n - 1
    cases = [[draw() for _ in range(U)] for _ in range(count)]
    cases += [[0] * U, [top] * U, [top] + [0] * (U - 1), [0] * (U - 1) + [top], [top] + [1] * (U - 1), [1] * (U - 1) + [top]]
    if U > 1:
        for _ in range(count // 2):
            a, k = draw(), int(rng.integers(0, n))
            cases.append([a, a ^ 1 << k ^ (draw() & (1 << k) - 1)] + [draw() for _ in range(U - 2)])  # equal above bit k
            cases.append([a, top - a + int(rng.integers(0, 2)) * (a > 0)] + [int(rng.integers(0, 2)) for _ in range(U - 2)])  # long carries
    M = n + extra
    X = np.zeros((1 + M * U, len(cases)), np.uint8)
    for c, v in enumerate(cases):
        for u in range(U):
            for i in range(n):
                X[1 + (M - 1 - i if high else i) * U + u, c] = v[u] >> i & 1
    out = [f(n, *v) for v in cases]
    return X, np.array([[y >> j & 1 for y in out] for j in range(1 if one else M)], np.uint8)


# ------------------------------------------------- state merging


@njit(cache=True)
def tree(symbols, outputs, S):
    size = symbols.size + 1
    nxt, count = np.full((size, S), -1, np.int64), np.zeros((size, S, 2), np.int64)
    used = 1
    for c in range(len(symbols)):
        q = 0
        for i in range(symbols.shape[1]):
            s = symbols[c, i]
            if outputs[c, i] >= 0:
                count[q, s, outputs[c, i]] += 1
            if i + 1 < symbols.shape[1]:
                if nxt[q, s] < 0:
                    nxt[q, s] = used
                    used += 1
                q = nxt[q, s]
    return nxt[:used].copy(), count[:used].copy()


@njit(cache=True)
def surprise(a, b, p):
    """Nats of a zeros and b ones in one transition, all orders alike, Beta(p, p) prior"""
    return math.lgamma(a + b + 2 * p) - math.lgamma(2 * p) - math.lgamma(a + p) - math.lgamma(b + p) + 2 * math.lgamma(p)


@njit(cache=True)
def fold(nxt, count, r, b, prior, trail, old, stack):
    """Merge the tree below b into r. Returns evidence (-inf if it contradicts) and the length of the trail for undo"""
    S, n, top, gain = nxt.shape[1], 0, 1, 0.
    stack[0, 0], stack[0, 1] = r, b
    while top:
        top -= 1
        x, y = stack[top]
        for s in range(S):
            y0, y1, x0, x1 = count[y, s, 0], count[y, s, 1], count[x, s, 0], count[x, s, 1]
            if y0 + y1 == 0 and nxt[y, s] < 0:
                continue
            trail[n, 0], trail[n, 1] = x, s
            old[n, 0], old[n, 1], old[n, 2] = nxt[x, s], x0, x1
            n += 1
            count[x, s, 0], count[x, s, 1] = x0 + y0, x1 + y1
            if y0 + y1 and x0 + x1:
                if prior > 0:
                    gain += surprise(x0, x1, prior) + surprise(y0, y1, prior) - surprise(x0 + y0, x1 + y1, prior)
                elif (x0 + y0) and (x1 + y1):
                    return -np.inf, n
                else:
                    gain += 1
            if nxt[y, s] >= 0:
                if nxt[x, s] < 0:
                    nxt[x, s] = nxt[y, s]
                else:
                    stack[top, 0], stack[top, 1] = nxt[x, s], nxt[y, s]
                    top += 1
    return gain, n


@njit(cache=True)
def undo(nxt, count, n, trail, old):
    for j in range(n - 1, -1, -1):
        x, s = trail[j]
        nxt[x, s], count[x, s, 0], count[x, s, 1] = old[j]


@njit(cache=True)
def merge(symbols, outputs, S, prior, most):
    """
    Red states are final, blue ones are their other successors. A blue state that fits no red one
    becomes red, else the merge with the most evidence is done. prior 0: outputs must agree exactly.
    Returns transitions and output counts of the red states, empty if there are more than `most`
    """
    nxt, count = tree(symbols, outputs, S)
    N = len(nxt)
    if prior == 0:
        for q in range(N):
            for s in range(S):
                if count[q, s, 0] and count[q, s, 1]:
                    return nxt[:0], count[:0]
    trail, old, stack = np.zeros((N * S, 2), np.int64), np.zeros((N * S, 3), np.int64), np.zeros((N * S + 1, 2), np.int64)
    color = np.full(N, -1)
    red = [0]
    color[0] = 0
    while True:
        bestgain, bestr, bestb, found, worst, promote = -np.inf, -1, -1, False, 0., -1
        for p in red:
            for s in range(S):
                b = nxt[p, s]
                if b < 0 or color[b] >= 0:
                    continue
                found = True
                top, at = -np.inf, -1
                for r in red:
                    nxt[p, s] = r
                    gain, n = fold(nxt, count, r, b, prior, trail, old, stack)
                    undo(nxt, count, n, trail, old)
                    nxt[p, s] = b
                    if gain > top:
                        top, at = gain, r
                if top < worst:
                    worst, promote = top, b
                    if top == -np.inf:
                        break
                if top > bestgain:
                    bestgain, bestr, bestb = top, at, b
            if worst == -np.inf:
                break
        if not found:
            break
        if promote >= 0:
            if len(red) == most:
                return nxt[:0], count[:0]
            color[promote] = len(red)
            red.append(promote)
            continue
        for p in red:
            for s in range(S):
                if nxt[p, s] == bestb:
                    nxt[p, s] = bestr
        fold(nxt, count, bestr, bestb, prior, trail, old, stack)
    k = len(red)
    a, c = np.full((k, S), -1), np.zeros((k, S, 2), np.int64)
    for q in range(k):
        for s in range(S):
            if nxt[red[q], s] >= 0:
                a[q, s] = color[nxt[red[q], s]]
            c[q, s] = count[red[q], s]
    return a, c


def complete(nxt, count):
    """Transitions that no example takes: the usual next state and output of that symbol in the other states"""
    nxt = nxt.copy()
    for s in range(nxt.shape[1]):
        seen = nxt[nxt[:, s] >= 0, s]
        nxt[nxt[:, s] < 0, s] = np.bincount(seen).argmax() if len(seen) else 0
    total = count.sum(0)
    out = np.where(count.sum(2) > 0, count[:, :, 1] > count[:, :, 0], total[:, 1] > total[:, 0])
    return nxt, out.astype(np.int64)


# ------------------------------------------------- annealing over the transition table


@njit(cache=True)
def walk(symbols, outputs, nxt, count):
    """Errors if every transition has its more common output"""
    count[:] = 0
    for c in range(len(symbols)):
        q = 0
        for i in range(symbols.shape[1]):
            s = symbols[c, i]
            if outputs[c, i] >= 0:
                count[q, s, outputs[c, i]] += 1
            q = nxt[q, s]
    e = 0
    for q in range(len(nxt)):
        for s in range(nxt.shape[1]):
            e += min(count[q, s, 0], count[q, s, 1])
    return e


@njit(cache=True)
def anneal(seed, symbols, outputs, k, S, steps, hot, cold):
    np.random.seed(seed)
    nxt, count = np.random.randint(0, k, (k, S)), np.zeros((k, S, 2), np.int64)
    e = walk(symbols, outputs, nxt, count)
    best, keep = e, nxt.copy()
    for step in range(steps):
        if best == 0 or k == 1:
            break
        heat = hot * (cold / hot) ** (step / steps)
        q, s = np.random.randint(k), np.random.randint(S)
        old = nxt[q, s]
        nxt[q, s] = (old + np.random.randint(1, k)) % k
        new = walk(symbols, outputs, nxt, count)
        if new <= e or np.random.random() < np.exp((e - new) / heat):
            e = new
            if e < best:
                best, keep = e, nxt.copy()
        else:
            nxt[q, s] = old
    walk(symbols, outputs, keep, count)
    return best, keep, count


def machine_nats(k, S):
    return k * S * (math.log(k) + math.log(2))


def exceptions(errors, labels):
    return math.log(labels + 1) + math.lgamma(labels + 1) - math.lgamma(errors + 1) - math.lgamma(labels - errors + 1)


# ------------------------------------------------- smallest machine by SAT


def solve(solver, seconds):
    """True, False, or None if the time is up"""
    if seconds <= 0:
        return None
    timer = threading.Timer(seconds, solver.interrupt)
    timer.start()
    answer = solver.solve_limited(expect_interrupt=True)
    timer.cancel()
    solver.clear_interrupt()
    return answer


def smallest(symbols, outputs, S, most=8, seconds=60):
    """States of the nodes of the prefix tree, and the table, as variables. Returns machine or a reason"""
    nxt, count = tree(symbols, outputs, S)
    if (count.min(2) > 0).any():
        return None, 'contradiction'
    N, end = len(nxt), time.perf_counter() + seconds
    for k in range(1, most + 1):
        x = lambda v, q: 1 + v * k + q
        base = N * k
        d = lambda q, s, r: 1 + base + (q * S + s) * k + r
        o = lambda q, s: 1 + base + k * S * k + q * S + s
        with Solver('glucose4') as sat:
            sat.add_clause([x(0, 0)])
            for v in range(1, N):
                sat.add_clause([x(v, q) for q in range(k)])
            for q in range(k):
                for s in range(S):
                    sat.add_clause([d(q, s, r) for r in range(k)])
                    for r in range(k):
                        for t in range(r):
                            sat.add_clause([-d(q, s, r), -d(q, s, t)])
            # Names of states in the order in which a walk through the table meets them
            if k > 2:
                top = base + k * S * k + k * S
                met = lambda j, r: 1 + top + j * k + r  # state r is a successor in the first j entries
                for j in range(k * S):
                    q, s = divmod(j, S)
                    for r in range(1, k):
                        sat.add_clause([-met(j + 1, r), met(j, r), d(q, s, r)])
                        if r > 1:
                            sat.add_clause([-d(q, s, r), met(j, r - 1), met(j, r)])
                for r in range(1, k):
                    sat.add_clause([-met(0, r)])
            for v in range(N):
                for s in range(S):
                    if count[v, s].any():
                        sign = 1 if count[v, s, 1] else -1
                        for q in range(k):
                            sat.add_clause([-x(v, q), sign * o(q, s)])
                    if nxt[v, s] >= 0:
                        w = int(nxt[v, s])
                        for q in range(k):
                            for r in range(k):
                                sat.add_clause([-x(v, q), -d(q, s, r), x(w, r)])
                                sat.add_clause([-x(v, q), d(q, s, r), -x(w, r)])
            answer = solve(sat, end - time.perf_counter())
            if answer is None:
                return None, f'time, no machine below {k} states'
            if answer:
                model = set(m for m in sat.get_model() if m > 0)
                table = np.array([[next(r for r in range(k) if d(q, s, r) in model) for s in range(S)] for q in range(k)])
                return (table, np.array([[int(o(q, s) in model) for s in range(S)] for q in range(k)])), 'proven smallest'
    return None, f'none up to {most} states'


# ------------------------------------------------- one interface


def run_machine(machine, symbols):
    nxt, out = machine
    q, Z = np.zeros(len(symbols), np.int64), np.zeros(symbols.shape, np.int64)
    for i in range(symbols.shape[1]):
        Z[:, i] = out[q, symbols[:, i]]
        q = nxt[q, symbols[:, i]]
    return Z


def errors_of(machine, symbols, outputs):
    return int(((run_machine(machine, symbols) != outputs) & (outputs >= 0)).sum())


def learn_machine(method, symbols, outputs, S, seed=0, seconds=60):
    labels, note = int((outputs >= 0).sum()), ''
    cost = lambda m: machine_nats(len(m[0]), S) + exceptions(errors_of(m, symbols, outputs), labels)
    if method == 'smallest':
        return smallest(symbols, outputs, S, seconds=seconds)
    if method == 'merge':
        found = merge(symbols, outputs, S, 0., 60)
        return (complete(*found), '') if len(found[0]) else (None, 'more than 60 states or contradiction')
    if method == 'merge-mdl':
        found = [merge(symbols, outputs, S, p, 30) for p in (.5, .1, .02)]
        found = [complete(*f) for f in found if len(f[0])]
        return (min(found, key=cost), '') if found else (None, 'more than 30 states')
    best = None
    for k in range(1, 9):
        if best and machine_nats(k, S) >= best[0]:
            break  # even without exceptions it would be longer
        for r in range(8):
            e, nxt, count = anneal(1000 * seed + 10 * k + r, symbols, outputs, k, S, 400 * k * int(S ** .5 + 1), 3 + .02 * labels, .5)
            m = complete(nxt, count)
            c = machine_nats(k, S) + exceptions(e, labels)
            if best is None or c < best[0]:
                best = c, m
            if e == 0:
                break
    return best[1], note


def one(job):
    method, name, n, examples, noise, seed, longer, seconds = job
    symbols, outputs = traces(name, *training(name, n, examples, seed, noise))
    S = 2 ** rd.TASKS[name][0]
    began = time.perf_counter()
    m, note = learn_machine(method, symbols, outputs, S, seed, seconds)
    row = dict(method=method, name=name, examples=examples, noise=noise, seed=seed, seconds=time.perf_counter() - began, note=note, right=False)
    if m is None:
        return row
    symbols2, outputs2 = traces(name, *testset(name, longer))
    seen = np.zeros(m[0].shape, bool)
    q = np.zeros(len(symbols), np.int64)
    for i in range(symbols.shape[1]):
        seen[q, symbols[:, i]] = True
        q = m[0][q, symbols[:, i]]
    row.update(right=errors_of(m, symbols2, outputs2) == 0, size=len(m[0]), nats=machine_nats(len(m[0]), S), errors=errors_of(m, symbols, outputs),
               guessed=int((~seen).sum()), next=m[0].tolist(), out=m[1].tolist())
    return row


def machines(log, a):
    warm = [one((m, 'a + b', 4, 10, 0., 1, 8, 5)) for m in METHODS]
    jobs = [(m, name, a.bits, e, z, s, a.longer, a.limit) for z in a.noise for e in a.examples for name in a.names for m in a.methods for s in range(a.first, a.first + a.seeds)]
    began = time.perf_counter()
    with mp.get_context('fork').Pool(os.cpu_count()) as pool, open(log, 'a') as f:
        for i, row in enumerate(pool.imap_unordered(one, jobs)):
            f.write(json.dumps(row) + '\n')
            f.flush()
    print(f'{len(jobs)} runs in {time.perf_counter() - began:.0f} s', flush=True)


# ------------------------------------------------- ours


def ours(log, a):
    """population_descent.run as it is. Only its training set is replaced, by the same one with the flipped bits"""
    data, folder = rd.data, os.path.splitext(log)[0] + '_circuits'
    os.makedirs(folder, exist_ok=True)
    done = {(r['name'], r['examples'], r['noise'], r['seed']) for r in map(json.loads, open(log))} if os.path.exists(log) else set()
    pd.run('a + b', 'pop', 0, .5)  # compile
    K, votes = 24, 5
    for seed in range(a.first, a.first + a.seeds):
        for z in a.noise:
            for e in a.examples:
                for name in a.names:
                    if (name, e, z, seed) in done:
                        continue
                    two = name == rd.GRID
                    n = 4 if two else a.bits
                    X, Y = training(name, n, e, seed, z)
                    first = [True]

                    def once(*args):
                        clean = data(*args)  # moves the random numbers on as before
                        if first[0]:
                            first[0] = False
                            assert (clean[0] == X).all()
                            return X, Y
                        return clean
                    rd.data = once
                    pd.TUNED[name] = (e,) + pd.TUNED[name][1:]
                    path = f'{folder}/{name.replace(" ", "").replace("*", "x").replace(">", "gt")}_{e}_{z}_{seed}.npz'
                    began = time.perf_counter()
                    unseen, far, total, perfect, heat, sharp = pd.run(name, 'pop', seed, a.seconds, save=path)
                    rd.data = data
                    c = [np.load(path)[w] for w in 'ABT']
                    address, vote = rd.wiring(name, n, K, votes)
                    U, M = rd.INPUTS[name], len(address)
                    live = np.zeros(1 + M * U + M * K, bool)
                    rd.mark(address, 1 + M * U, *c, vote, live)
                    used = live[1 + M * U:].reshape(M, K)
                    wrong = int((((s := rd.predict(c, address, vote, X, len(Y))) > 0) != Y).sum())
                    row = dict(method=f'ours {a.seconds:g} s', name=name, examples=e, noise=z, seed=seed, seconds=a.seconds, wall=time.perf_counter() - began, note='', unseen=float(unseen),
                               size=int(used[M // 2].sum()), nats=float(rd.description(1 + M * U, *c, live, np.log(address.shape[1]), np.log(16.))),
                               total=float(total), raw=Y.size * math.log(2), errors=wrong, perfect=int(perfect))
                    if two:
                        row['right'] = bool(far == 0)
                    else:
                        more, half = a.longer - n, M // 2
                        grow = [np.concatenate([w[:half], np.repeat(w[half:half + 1], more, 0), w[half:]]) for w in c]
                        address, vote = rd.wiring(name, a.longer, K, votes)
                        X2, Y2 = testset(name, a.longer)
                        row['right'] = bool(rd.wrong_numbers(rd.predict(grow, address, vote, X2, len(Y2)), Y2) == 0)
                    with open(log, 'a') as f:
                        f.write(json.dumps(row) + '\n')


# ------------------------------------------------- beyond one pass


def onepass():
    """Prefixes that need different states, since some continuation tells them apart (Myhill-Nerode)"""
    print('Different states needed after n digits, if the machine has to be right for all continuations:')
    for n in range(1, 6):
        m = n + 1
        ext = np.arange(4 ** m)
        a1, b1 = (ext % 2 ** m) << n, (ext >> m) << n
        states = {(((a1 + a) * (b1 + b)) >> n).tobytes() for a in range(2 ** n) for b in range(2 ** n)}
        # Root: highest digits first, two bits of a per step, one bit of the root per step
        low = np.arange(4 ** m)
        roots = {np.array([math.isqrt((p << 2 * m) + int(x)) % 2 ** m for x in low]).tobytes() for p in range(4 ** n)}
        adds = {((((a1 + a) + (b1 + b)) >> n)).tobytes() for a in range(2 ** n) for b in range(2 ** n)}
        print(f'  n = {n}: a * b {len(states)}, root (high digits first) {len(roots)}, a + b {len(adds)}', flush=True)
    for name, f in (('root(a), low digits first', lambda a, b: math.isqrt(a)), ('max(a, b), low digits first', max)):
        digit = {(a & 1, b & 1): set() for a in range(2) for b in range(2)}
        for a in range(64):
            for b in range(64):
                digit[a & 1, b & 1].add(f(a, b) & 1)
        print(f'  {name}: same first digits, both outputs for {sum(len(v) > 1 for v in digit.values())} of 4 first symbols, so no machine at all without looking ahead')
    print('Machines for n-bit products, all products as examples, one pass over 2n digits:')
    for n in (1, 2, 3, 4, 5):
        a, b = np.arange(4 ** n) % 2 ** n, np.arange(4 ** n) >> n
        i = np.arange(2 * n)
        symbols, outputs = (a[:, None] >> i & 1) + 2 * (b[:, None] >> i & 1), (a * b)[:, None] >> i & 1
        began = time.perf_counter()
        found = merge(symbols, outputs, 4, 0., 400)
        sat = smallest(symbols, outputs, 4, 12, 120)
        print(f'  n = {n}: state merging {len(found[0]) or "over 400"} states, SAT {len(sat[0][0]) if sat[0] else ""} {sat[1]}, {time.perf_counter() - began:.0f} s', flush=True)


def product_machine(a, b, y, n, k, seconds, above):
    """
    Smallest two-dimensional machine: every cell of the grid of reuse_descent.py has a state, a function F of its
    two input bits and the states of its neighbours: right, above to the left, and above if wanted. The output is
    a function of the state. Cells outside have state 0.
    """
    near, S = 3 if above else 2, 4
    count = [0]

    def new():
        count[0] += 1
        return count[0]
    F = np.array([new() for _ in range(S * k ** near * k)]).reshape((S,) + (k,) * near + (k,)).tolist()
    out = [new() for _ in range(k)]
    with Solver('cadical153' if seconds is None else 'glucose4') as sat:
        def pick(v):
            sat.add_clause(v)
            for i in range(k):
                for j in range(i):
                    sat.add_clause([-v[i], -v[j]])
        for idx in np.ndindex((S,) + (k,) * near):
            f = F
            for i in idx:
                f = f[i]
            pick(f)
        zero = [new() for _ in range(k)]
        pick(zero)
        sat.add_clause([zero[0]])
        for e in range(len(a)):
            at = {}
            get = lambda i, j: at.get((i, j), zero)
            for i in range(n):
                for j in range(n + 1):
                    v = at[i, j] = [new() for _ in range(k)]
                    pick(v)
                    x = (int(a[e]) >> j & 1) + 2 * (int(b[e]) >> i & 1)
                    around = [get(i, j - 1), get(i - 1, j + 1)] + ([get(i - 1, j)] if above else [])
                    for idx in np.ndindex((k,) * near):
                        f = F[x]
                        for z in idx:
                            f = f[z]
                        free = [-w[z] for w, z in zip(around, idx)]
                        for r in range(k):
                            sat.add_clause(free + [-f[r], v[r]])
                    t = i if j == 0 else i + j if i == n - 1 else -1
                    if t >= 0:
                        bit = int(y[e]) >> t & 1
                        for r in range(k):
                            sat.add_clause([-v[r], out[r] if bit else -out[r]])
        answer = solve(sat, seconds)
        if not answer:
            return answer
        model = set(m for m in sat.get_model() if m > 0)
        return (np.apply_along_axis(lambda f: next(r for r in range(k) if f[r] in model), -1, np.array(F)).tolist(), [int(o in model) for o in out])


def run_product(machine, a, b, n, above):
    F, out = np.array(machine[0]), machine[1]
    y, last = 0, [0] * (n + 2)
    for i in range(n):
        row, right = [], 0
        for j in range(n + 1):
            x = (a >> j & 1) + 2 * (b >> i & 1)
            right = int(F[x, right, last[j + 1], last[j]] if above else F[x, right, last[j + 1]])
            row.append(right)
            if j == 0 or i == n - 1:
                y |= out[right] << (i + j)
        last = row + [0]
    return y


def factored_run(sets, tables, a, b, n):
    """Outputs of a cell with two state bits. sets: which signals each one reads,
    of a, b, right 0, right 1, above-left 0, above-left 1, above 0, above 1"""
    zero = np.zeros(len(a), np.int64)
    y, last = np.zeros((2 * n, len(a)), np.int64), [(zero, zero)] * (n + 2)
    for i in range(n):
        row, right = [], (zero, zero)
        for j in range(n + 1):
            signals = (a >> j & 1, b >> i & 1) + right + last[j + 1] + last[j]
            right = tuple(np.array(t)[sum(signals[s] << z for z, s in enumerate(r))] for r, t in zip(sets, tables))
            row.append(right)
            if j == 0 or i == n - 1:
                y[i + j] = right[0]
        last = row + [(zero, zero)]
    return y


def factored_fit(sets, a, b, y, n, end):
    """Tables that give all products, by SAT on a growing part of the examples. None if there are none, 'time' if it is up"""
    count = [0]

    def new(_=0):
        count[0] += 1
        return count[0]
    F = [[new() for _ in range(2 ** len(r))] for r in sets]
    never, chosen = new(), list(range(min(4, len(a))))
    bits = (y >> np.arange(2 * n)[:, None]) & 1
    with Solver('glucose4') as sat:
        sat.add_clause([-never])
        added = 0
        while True:
            for e in chosen[added:]:
                last = [(never, never)] * (n + 2)
                for i in range(n):
                    row, right = [], (never, never)
                    for j in range(n + 1):
                        signals = (never if not a[e] >> j & 1 else -never, never if not b[e] >> i & 1 else -never) + right + last[j + 1] + last[j]
                        me = (new(), new())
                        for r, f, v in zip(sets, F, me):
                            for idx in range(2 ** len(r)):
                                miss = [-signals[s] if idx >> z & 1 else signals[s] for z, s in enumerate(r)]
                                if -never not in miss:
                                    sat.add_clause(miss + [-f[idx], v])
                                    sat.add_clause(miss + [f[idx], -v])
                        right = me
                        row.append(me)
                        if j == 0 or i == n - 1:
                            sat.add_clause([me[0] if bits[i + j, e] else -me[0]])
                    last = row + [(never, never)]
            added = len(chosen)
            answer = solve(sat, end - time.perf_counter())
            if answer is None:
                return 'time'
            if not answer:
                return None
            model = sat.get_model()
            tables = [[int(model[v - 1] > 0) for v in f] for f in F]
            wrong = np.flatnonzero((factored_run(sets, tables, a, b, n) != bits).any(0))
            if not len(wrong):
                return tables
            chosen += [int(e) for e in wrong[:2]]


def factored(a, b, y, n, seconds, signals=6):
    """
    The number of states says nothing about table entries that no example uses. So here the size is the number of
    table entries when the state is two bits and each has its own table over the signals it reads. Returns the smallest
    """
    end = time.perf_counter() + seconds
    subsets = lambda k: list(itertools.combinations(range(signals), k))
    for sizes in (((4, 4),), ((5, 4), (4, 5)), ((5, 5),), ((6, 6),)):
        # If two sets of signals are not enough, their parts are not either: start with the largest, then leave signals out
        todo, seen, good = [(p, q) for k, m in sizes for p in subsets(k) for q in subsets(m)], set(), []
        while todo:
            sets = todo.pop()
            if sets in seen:
                continue
            seen.add(sets)
            tables = factored_fit(sets, a, b, y, n, end)
            if tables == 'time':
                return None
            if tables:
                good.append((2 ** len(sets[0]) + 2 ** len(sets[1]), sets, tables))
                p, q = sets
                todo += [(tuple(z for z in p if z != s), q) for s in p] + [(p, tuple(z for z in q if z != s)) for s in q]
        if good:
            least = min(g[0] for g in good)
            return min(good, key=lambda g: g[0]) + (sum(g[0] == least for g in good),)
    return None


@njit(cache=True)
def anneal_cells(seed, a, b, bits, n, masks, tables, steps, hot, cold, wire, cell):
    """
    Annealing over the same two-bit cell, with errors allowed. masks: which signals each state bit reads, tables: 256
    entries over all signals, of which only those count where the signals that are not read are 0. cell[r]: nats of a
    table that reads r signals. An error costs `wire` nats during the search. Returns errors of the best
    """
    np.random.seed(seed)
    S, best = len(cell) - 1, np.inf
    keep_m, keep_t, errors, score = masks.copy(), tables.copy(), 0, np.inf
    index = np.array([sum([(v >> z) & 1 for z in range(S)]) for v in range(2 ** S)])
    p, q = np.zeros(n + 2, np.int64), np.zeros(n + 2, np.int64)
    for step in range(-1, steps):
        heat = hot * (cold / hot) ** (max(step, 0) / steps)
        t = np.random.randint(2)
        old_m, old_t = masks[t], tables[t].copy()
        if step >= 0:
            what = np.random.random()
            if what < .7:  # another entry
                v = np.random.randint(2 ** S) & masks[t]
                tables[t, v] ^= 1
            else:
                on, off = 1 << np.random.randint(S), 1 << np.random.randint(S)
                if what < .85 and not masks[t] & on and masks[t] & off:  # another signal in place of one
                    for v in range(2 ** S):
                        if not v & ~(masks[t] ^ off ^ on):
                            tables[t, v] = old_t[v & ~on | (off if v & on else 0)]
                    masks[t] ^= on | off
                elif masks[t] & on:  # one signal less
                    side = on if np.random.random() < .5 else 0
                    for v in range(2 ** S):
                        if not v & ~(masks[t] ^ on):
                            tables[t, v] = old_t[v | side]
                    masks[t] ^= on
                else:  # one more, so far without an effect except in one entry
                    for v in range(2 ** S):
                        if not v & ~(masks[t] | on):
                            tables[t, v] = old_t[v & ~on]
                    masks[t] |= on
                    tables[t, np.random.randint(2 ** S) & masks[t] | on] ^= 1
        wrong = 0
        for e in range(len(a)):
            p[:] = 0
            q[:] = 0
            for i in range(n):
                r0, r1, above0, above1 = 0, 0, p[0], q[0]
                for j in range(n + 1):
                    v = (a[e] >> j & 1) | (b[e] >> i & 1) << 1 | r0 << 2 | r1 << 3 | p[j + 1] << 4 | q[j + 1] << 5
                    if S == 8:
                        v |= p[j] << 6 | q[j] << 7
                    r0, r1 = tables[0, v & masks[0]], tables[1, v & masks[1]]
                    p[j], q[j] = r0, r1
                    if j == 0 or i == n - 1:
                        wrong += r0 != bits[i + j, e]
        new = wire * wrong + cell[index[masks[0]]] + cell[index[masks[1]]]
        if new <= score or np.random.random() < np.exp((score - new) / heat):
            score = new
            if new < best:
                best, errors = new, wrong
                keep_m, keep_t = masks.copy(), tables.copy()
        else:
            masks[t] = old_m
            tables[t] = old_t
    return errors, keep_m, keep_t


def factored_annealed(a, b, y, n, seconds, signals, seed):
    """Restarts until the time is up; the least description of tables + exceptions wins, as for table-mdl"""
    end, best, runs = time.perf_counter() + seconds, None, 0
    bits = (y >> np.arange(2 * n)[:, None]) & 1
    cell = np.array([math.log(math.comb(signals, r)) + 2 ** r * math.log(2) for r in range(signals + 1)])
    rng = np.random.default_rng([seed, 5])
    while time.perf_counter() < end:
        masks = np.array([sum(1 << int(z) for z in rng.choice(signals, 4, replace=False)) for _ in range(2)])
        tables = rng.integers(0, 2, (2, 2 ** signals))
        errors, m, t = anneal_cells(int(rng.integers(2 ** 31)), a, b, bits, n, masks, tables, 60000, 30., .5, 2.5, cell)
        runs += 1
        total = sum(cell[int(v).bit_count()] for v in m) + exceptions(errors, bits.size)
        if best is None or total < best[0]:
            sets = [[z for z in range(signals) if int(v) >> z & 1] for v in m]
            best = total, errors, sets, [[int(u[sum((x >> i & 1) << z for i, z in enumerate(r))]) for x in range(2 ** len(r))] for r, u in zip(sets, t)]
    return best + (runs,)


def grid_one(job):
    e, seed, kind, seconds, n, noise = job
    X, Y = training(rd.GRID, n, e, seed, noise)
    a = sum(X[1 + 2 * j].astype(int) << j for j in range(n))
    b = sum(X[2 + 2 * i * (n + 1)].astype(int) << i for i in range(n))
    y = sum(Y[t].astype(int) << t for t in range(2 * n))
    kept = {(int(u), int(v)): int(w) for u, v, w in zip(a, b, y)}
    row = dict(method='2D ' + kind, name=rd.GRID, examples=e, noise=noise, seed=seed, right=False)
    began = time.perf_counter()
    if kind.startswith('annealed'):
        signals = 8 if kind.endswith('reads above') else 6
        total, errors, sets, tables, runs = factored_annealed(a, b, y, n, seconds, signals, seed)
        row['seconds'] = time.perf_counter() - began
        p, q = np.random.default_rng(5).integers(0, 2 ** 12, (2, 300))
        p[0] = q[0] = 4095
        right = bool((factored_run(sets, tables, p, q, 12) == (p * q >> np.arange(24)[:, None] & 1)).all())
        return row | dict(note='', size=sum(map(len, tables)), nats=total - exceptions(errors, y.size * 2 * n), total=total, errors=errors, right=right, runs=runs, sets=sets, out=tables)
    if any(kept[int(u), int(v)] != int(w) for u, v, w in zip(a, b, y)):
        return row | dict(seconds=0., note='contradiction')
    u, v = np.array(list(kept)).T
    w = np.array(list(kept.values()))
    rng = np.random.default_rng(5)
    draw = lambda n: int.from_bytes(rng.bytes(8), 'little') % 2 ** n
    far, wide = [(draw(12), draw(12)) for _ in range(300)] + [(4095, 4095)], [(draw(32), draw(32)) for _ in range(50)] + [(2 ** 32 - 1, 2 ** 32 - 1)]
    above = kind.endswith('reads above')
    if kind.startswith('factored'):
        signals = 8 if above else 6
        m = factored(u, v, w, n, seconds, signals)
        row['seconds'] = time.perf_counter() - began
        if m is None:
            return row | dict(note='time or none')
        size, sets, tables, ties = m
        p, q = np.array(far).T
        right = bool((factored_run(sets, tables, p, q, 12) == (p * q >> np.arange(24)[:, None] & 1)).all())
        # every table with 2 ** r entries: which r of the signals, and one bit per entry
        nats = sum(math.log(math.comb(signals, len(s))) + len(t) * math.log(2) for s, t in zip(sets, tables))
        return row | dict(note='', size=size, nats=nats, right=right, ties=ties, sets=sets, out=tables)
    for k in range(2, 6):
        m = product_machine(u, v, w.tolist(), n, k, seconds - (time.perf_counter() - began), above)
        if m is None:
            return row | dict(seconds=time.perf_counter() - began, note=f'time at {k} states')
        if m:
            return row | dict(seconds=time.perf_counter() - began, note='', size=k, nats=4 * k ** (3 if above else 2) * math.log(k), right=all(run_product(m, p, q, 12, above) == p * q for p, q in far),
                              wide=all(run_product(m, p, q, 32, above) == p * q for p, q in wide), F=m[0], out=m[1])
    return row | dict(seconds=time.perf_counter() - began, note='none up to 5 states')


def grid(log, a):
    jobs = [(e, s, kind, a.limit, 4, z) for z in a.noise for e in a.examples for kind in a.kinds for s in range(a.first, a.first + a.seeds)]
    with mp.get_context('fork').Pool(os.cpu_count()) as pool, open(log, 'a') as f:
        for row in pool.imap_unordered(grid_one, jobs):
            f.write(json.dumps(row) + '\n')
            f.flush()


# ------------------------------------------------- report


def table(logs):
    rows = [json.loads(x) for log in logs for x in open(log)]
    order = METHODS + sorted({r['method'] for r in rows} - set(METHODS))
    for noise in sorted({r['noise'] for r in rows}):
        for name in dict.fromkeys(r['name'] for r in sorted(rows, key=lambda r: (NAMES + [rd.GRID]).index(r['name']))):
            some = [r for r in rows if r['noise'] == noise and r['name'] == name]
            if not some:
                continue
            sizes = sorted({r['examples'] for r in some})
            print(f'\n{name}, {100 * noise:g} % of the output bits flipped\n| method | ' + ' | '.join(map(str, sizes)) + ' | seconds, middle (longest) | size, middle of the right ones |\n|' + '---|' * (len(sizes) + 3))
            for m in order:
                mine = [r for r in some if r['method'] == m]
                if not mine:
                    continue
                cells = []
                for e in sizes:
                    here = [r for r in mine if r['examples'] == e]
                    cells.append(f'{sum(r["right"] for r in here)}/{len(here)}' if here else '-')
                good = [r for r in mine if r['right']]
                size = f'{np.median([r["size"] for r in good]):g} {"gates per cell" if m.startswith("ours") else "table entries" if " " in m else "states"}, {np.median([r["nats"] for r in good]):.0f} nats' if good else '-'
                t = [r['seconds'] for r in mine]
                print(f'| {m} | ' + ' | '.join(cells) + f' | {np.median(t):.2g} ({max(t):.2g}) | {size} |')


def check():
    # A known machine is found again, the evaluation agrees with rd.predict's order of bits
    true = {'a + b': ([[0, 0, 0, 1], [0, 1, 1, 1]], [[0, 1, 1, 0], [1, 0, 0, 1]]), 'max(a, b)': ([[0, 1, 2, 0], [1] * 4, [2] * 4], [[0, 1, 1, 1], [0, 1, 0, 1], [0, 0, 1, 1]]),
            'a > b': ([[0, 1, 0, 0], [1, 1, 0, 1]], [[0, 1, 0, 0], [1, 1, 0, 1]]), '5 * a': ([[(q + 5 * s) // 2 for s in range(2)] for q in range(5)], [[(q + 5 * s) % 2 for s in range(2)] for q in range(5)]),
            'a - b': ([[0, 0, 1, 0], [1, 0, 1, 1]], [[0, 1, 1, 0], [1, 0, 0, 1]]),
            'a + b + c': ([[(q + bin(s).count('1')) // 2 for s in range(8)] for q in range(3)], [[(q + bin(s).count('1')) % 2 for s in range(8)] for q in range(3)])}
    for name, m in true.items():
        m = np.array(m[0]), np.array(m[1])
        for n in (5, 64):
            assert errors_of(m, *traces(name, *testset(name, n, 100))) == 0, name
        symbols, outputs = traces(name, *training(name, 12, 300, 5))
        assert errors_of(m, symbols, outputs) == 0, name
        k = STATES[name]
        assert len(m[0]) == k
        found, note = smallest(symbols, outputs, m[0].shape[1])
        assert len(found[0]) <= k and errors_of(found, symbols, outputs) == 0
        for method in ('merge', 'table-mdl'):
            f, _ = learn_machine(method, symbols, outputs, m[0].shape[1])
            print(f'{name}: {method} {len(f[0])} states, {errors_of(f, symbols, outputs)} errors, smallest {len(found[0])} ({note})', flush=True)
    F = np.zeros((4, 4, 4), int)  # state = sum + 2 * carry, the textbook cell
    for x in range(4):
        for r in range(4):
            for d in range(4):
                F[x, r, d] = (x == 3) + (r >> 1) + (d & 1)
    m = F, [0, 1, 0, 1]
    assert all(run_product(m, p, q, 4, False) == p * q for p in range(16) for q in range(16))
    print('all right')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'machines', 'ours', 'table', 'onepass', 'grid'])
    p.add_argument('logs', nargs='*')
    p.add_argument('--names', nargs='*', default=NAMES)
    p.add_argument('--methods', nargs='*', default=METHODS)
    p.add_argument('--examples', type=int, nargs='*', default=[5, 10, 20, 50, 100, 200, 500])
    p.add_argument('--noise', type=float, nargs='*', default=[0.])
    p.add_argument('--kinds', nargs='*', default=['states', 'states, reads above', 'factored', 'factored, reads above'])
    for flag, kind, default in (('bits', int, 12), ('longer', int, 64), ('first', int, 1200), ('seeds', int, 8), ('seconds', float, 10.), ('limit', float, 60.)):
        p.add_argument('--' + flag, type=kind, default=default)
    a = p.parse_args()
    if a.mode == 'table':
        table(a.logs)
    elif a.mode in ('check', 'onepass'):
        {'check': check, 'onepass': onepass}[a.mode]()
    else:
        {'machines': machines, 'ours': ours, 'grid': grid}[a.mode](a.logs[0], a)
