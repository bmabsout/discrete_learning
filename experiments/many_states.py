"""
Many states, small circuit: do circuits need fewer examples than state machines when the memory has parts?

m independent bits of memory cost a table of states 2 ** m rows, and a circuit about c * m gates. Three families,
read in one pass from the first cell to the last, with one output per step:

  adders m     (a1 + b1) xor (a2 + b2) xor ... for m pairs of numbers: 2m inputs, m carries. Only the xor of the sums is seen
  parities m   every step names one of m counters and says whether it counts: 1 input and as many as a name needs.
               The output is that counter modulo 2, or 0 for a name that is not in use. Every counter is seen alone
  delay m      input now xor input m steps ago: 1 input, a chain of m bits that is of no use before it is complete

`states` prints the smallest number of states, by refining the partition of all states until it is stable.

A cell reads its own inputs, and inputs and gates of the ONE cell before (reuse_descent.py: two), so that it sees
what a machine with one step of memory sees. All methods get the same training sets.

  merge, smallest, merge-mdl, table-mdl   state_machines.py with higher limits (300 states, k up to 64), 1 CPU
  factored     annealed state machine whose state is up to B bits. Every bit has its own table over at most 6 signals,
               the output one over at most 12: inputs, inputs and bits of the step before, and (output only) the new bits.
               Loss: nats of the tables + Beta-binomial nats of the outputs in every entry of the output table.
               Replica exchange, factored_machine.c. An idle table that gets used starts as a new random one
  layered      the same, but tables may also read new bits of the same step: a circuit of small tables
  exchange     our circuits, strictly repeating, repeat_exchange.py with K = 48 slots and sharper votes (8)
  pop          our circuits, population_descent.py as it is, but K slots

factored, layered and exchange stop when a solution without training errors has not got shorter for twice the time it took
to find it (and 5 s have passed), else at the limit.

All three learn the first 1, 2, 4, 8 and then all steps of the examples (the next when all are right, or after a tenth
of the time). Settings were chosen on seeds 20 to 25, about as many trials for the factored machines as for ours.

Prediction, written before any run with seeds from 1300 on (24 December 2026, 11:25 UTC), for 500 examples and 30 s:
state merging is right as long as the examples show most of the table: adders 2, parities 5, delay 6, and never on
adders 3, parities 6 and delay 10. The factored machine solves every delay and most of adders 3, but no parities
from 5 on, since its output table has to read all counters. The layered one gets about half of parities 5, ours most
of parities 5, some of parities 6, and all of adders 3 and of the delays. So circuits pass the tables at 3 adders, and
what is left for gates against a factored machine is depth within a step, which a layered machine has as well. With
few examples on small m, merging needs the fewest.

Found afterwards: 16 steps do not determine delay m for 2m >= 16, since a chain of the last m OUTPUTS is the same function
up to there. Every wrong solution of delay 8 and 12 was right on all inputs of 16 steps. Use --steps 32 for them.

  python many_states.py check | states
  python many_states.py learn LOG --methods factored exchange --tasks 'adders 2' 'delay 4' --examples 500 --seconds 30
  python many_states.py machines LOG --tasks ... --examples ...
  python many_states.py old LOG --cells 'a + b + c:50,200'      repeat_exchange.py on the tasks of state_machines.py
  python many_states.py table LOG [LOG ...]
"""
import argparse
import ctypes
import json
import math
import multiprocessing as mp
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import pair_descent as pair
import population_descent as pd
import repeat_exchange as rx
import reuse_descent as rd
import state_machines as sm

BITS = 16  # steps of a training example
FAMILIES = {'adders': [1, 2, 3, 4, 5, 6], 'parities': [1, 2, 3, 4, 5, 6, 8], 'delay': [1, 2, 3, 4, 5, 6, 7, 8, 10, 12]}
TASKS = [f'{f} {m}' for f, ms in FAMILIES.items() for m in ms]


def inputs(name):
    f, m = name.split()
    return 2 * int(m) if f == 'adders' else 1 + (int(m) - 1).bit_length() if f == 'parities' else 1


def true_step(name, s, v):
    """The machine by hand: next state and output. State: carries, counters modulo 2, or the last inputs"""
    f, m = name.split()
    m, t, y = int(m), 0, 0
    if f == 'adders':
        for i in range(m):
            z = (v >> 2 * i & 1) + (v >> 2 * i + 1 & 1) + (s >> i & 1)
            t, y = t | (z >> 1) << i, y ^ z & 1
        return t, y
    if f == 'parities':
        if v >> 1 >= m:
            return s, 0
        t = s ^ (v & 1) << (v >> 1)
        return t, t >> (v >> 1) & 1
    return (s << 1 | v) & 2 ** m - 1, v ^ s >> m - 1


def answer(name):
    """The same as a function of whole numbers, bit i is step i, without the machine"""
    f, m = name.split()

    def adders(n, *v):
        y = 0
        for a, b in zip(v[::2], v[1::2]):
            y ^= a + b
        return y % 2 ** n

    def parities(n, x, *address):
        y, seen = 0, {}
        for i in range(n):
            a = tuple(w >> i & 1 for w in address)
            seen[a] = seen.get(a, 0) + (x >> i & 1)
            y |= seen[a] % 2 * (sum(b << j for j, b in enumerate(a)) < int(m)) << i
        return y
    return {'adders': adders, 'parities': parities, 'delay': lambda n, a: (a ^ a << int(m)) % 2 ** n}[f]


for task in TASKS:
    rd.TASKS[task], rd.INPUTS[task], pd.TUNED[task] = (inputs(task), answer(task), 0, False, False), inputs(task), (500, 1., 1.)
both = rd.wiring
rd.wiring = lambda name, n, K, votes, reach=None: both(name, n, K, votes, reach or (1 if name in TASKS else 2))


def data(name, examples, seed, n=BITS):
    return sm.training(name, n, examples, seed)


def states():
    """Moore's refinement: two states are the same if no continuation tells them apart. The result is exact"""
    for name in TASKS:
        m, S = int(name.split()[1]), 2 ** inputs(name)
        N = 2 ** m
        table = np.array([[true_step(name, s, v) for v in range(S)] for s in range(N)])
        found, new = {0}, [0]
        while new:
            new = sorted({int(t) for s in new for t in table[s, :, 0]} - found)
            found |= set(new)
        block, count = np.zeros(N, int), 0
        while True:
            block = np.unique(np.concatenate([block[:, None], table[:, :, 1], block[table[:, :, 0]]], 1), axis=0, return_inverse=True)[1].ravel()
            if block.max() + 1 == count:
                break
            count = block.max() + 1
        print(f'{name}: {inputs(name)} inputs, {len(found)} of {N} states reached from the start, {count} differ, table with {count * S} entries, {sm.machine_nats(count, S):.0f} nats', flush=True)


# ------------------------------------------------- factored machine

here = os.path.dirname(os.path.abspath(__file__))
BMAX, RMAX, OMAX = 40, 6, 12


class Machine(ctypes.Structure):
    _fields_ = [('r', ctypes.c_int64 * (BMAX + 1)), ('sig', ctypes.c_int64 * OMAX * (BMAX + 1)), ('tab', ctypes.c_int64 * (BMAX + 1))]


def library():
    source, lib = os.path.join(here, 'factored_machine.c'), os.path.join(here, 'libfactored_machine.so')
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(source):
        subprocess.run(['gcc', '-O3', '-march=native', '-shared', '-fPIC', '-o', lib, source, '-lm'], check=True)
    out = ctypes.CDLL(lib)
    out.anneal.restype = out.value.restype = ctypes.c_double
    return out


class Factored:
    def __init__(s, X, Y, U, own, B=16, prior=.1, rmax=6, omax=12, price=1.):
        s.n, s.U, s.B, s.own, s.rmax, s.omax, s.C = len(Y), U, B, own, rmax, omax, X.shape[1]
        assert s.C <= 512 and B <= BMAX
        s.X, s.Y, s.mask = pair.pack(X[1:]), pair.pack(Y), pair.pack(np.ones((1, s.C), np.uint8))
        lg, top = np.vectorize(math.lgamma), s.n * s.C + 1
        s.la, s.lb = lg(np.arange(top) + prior) - math.lgamma(prior), lg(np.arange(top) + 2 * prior) - math.lgamma(2 * prior)
        code = lambda z, r: math.log(math.comb(s.signals(z), r)) if r <= s.signals(z) else 1e9
        s.cost = price * np.array([[code(z, r) + 2 ** r * math.log(2) for r in range(RMAX + 1)] for z in range(B)])
        s.ocost = price * np.array([code(B, r) for r in range(OMAX + 1)])
        s.lib = library()

    def signals(s, z):
        return 2 * s.U + s.B + (s.B if z == s.B else z if s.own else 0)

    def args(s):
        return [ctypes.c_int64(v) for v in (s.n, s.U, s.B, s.own)] + [pair.P(v) for v in (s.X, s.Y, s.mask, s.la, s.lb, s.cost, s.ocost)]

    def anneal(s, seed, heat, steps, m, top, best):
        value = ctypes.c_double(best)
        e = s.lib.anneal(ctypes.c_int64(seed), *s.args(), ctypes.c_int64(min(s.rmax, RMAX)), ctypes.c_int64(s.omax), ctypes.c_double(heat), ctypes.c_int64(steps), ctypes.byref(m), ctypes.byref(top), ctypes.byref(value))
        return e, value.value

    def value(s, m):
        """Total nats, nats of the outputs, and the output table by majority: entries without examples get the more common output"""
        count, fit = np.zeros(2 << m.r[s.B], np.int32), ctypes.c_double()
        e = s.lib.value(*s.args(), ctypes.byref(m), pair.P(count), ctypes.byref(fit))
        count = count.reshape(-1, 2)
        common = int(2 * count[:, 1].sum() > count[:, 0].sum())
        table = np.where(count[:, 0] > 0, 2 * count[:, 1] > count[:, 0], common).astype(int)
        return e, fit.value, table, int(np.minimum(count[:, 1], count[:, 0] - count[:, 1]).sum()), int((count[:, 0] == 0).sum())

    def plain(s, m, table):
        """The tables in use, in order: [name, reads, table]. Signals as in factored_machine.c"""
        live, todo = {s.B}, [s.B]
        while todo:
            z = todo.pop()
            for g in m.sig[z][:m.r[z]]:
                if g >= 2 * s.U and (g - 2 * s.U) % s.B not in live:
                    live.add((g - 2 * s.U) % s.B)
                    todo.append((g - 2 * s.U) % s.B)
        return [[z, list(m.sig[z][:m.r[z]]), table.tolist() if z == s.B else [m.tab[z] >> v & 1 for v in range(2 ** m.r[z])]] for z in sorted(live)]


def finished(now, limit, perfect, found):
    return now > limit or perfect and now > max(5., 3 * found)


def schedule(n, grow, seconds):
    """First only the first steps of every example, then more: when they are all right, or at the latest after equal parts of half the time"""
    stages = [k for k in (1, 2, 4, 8, 16) if k < n] + [n] if grow else [n]
    return stages, seconds / 2 / len(stages)


def learn_factored(name, X, Y, seed, seconds, own, B=16, chains=8, lo=1., hi=20., steps=1000, threads=4, prior=.1, omax=12, price=.5, grow=1):
    f, rng = Factored(X, Y, inputs(name), own, B, prior, omax=omax, price=price), np.random.default_rng([seed, 11])
    heat, ms, tops, bests, E = np.geomspace(lo, hi, chains), [Machine() for _ in range(chains)], [Machine() for _ in range(chains)], [math.inf] * chains, np.zeros(chains)
    began, total, found, perfect, r = time.perf_counter(), math.inf, 0., False, 0
    stages, share = schedule(f.n, grow, seconds)
    f.n, since = stages[0], 0.
    with ThreadPoolExecutor(threads) as pool:
        while not finished(time.perf_counter() - began, seconds, perfect and f.n == stages[-1], found):
            now = time.perf_counter() - began
            if f.n < stages[-1] and (perfect or now - since > share):
                f.n, since, total, perfect, bests = stages[stages.index(f.n) + 1], now, math.inf, False, [math.inf] * chains
            seeds = rng.integers(1 << 30, size=chains)
            for i, (e, b) in enumerate(pool.map(lambda i: f.anneal(int(seeds[i]), heat[i], steps, ms[i], tops[i], bests[i]), range(chains))):
                E[i], bests[i] = e, b
            i = int(np.argmin(bests))
            if bests[i] < total - 1e-6:
                total, kept, found = bests[i], Machine.from_buffer_copy(tops[i]), time.perf_counter() - began
                perfect = f.value(kept)[3] == 0
            for i in range(r % 2, chains - 1, 2):
                if np.log(rng.random()) < (E[i] - E[i + 1]) * (1 / heat[i] - 1 / heat[i + 1]):
                    ms[i], ms[i + 1], E[i], E[i + 1] = ms[i + 1], ms[i], E[i + 1], E[i]
            r += 1
    took = time.perf_counter() - began
    e, fit, table, errors, unseen = f.value(kept)
    tables = f.plain(kept, table)
    return dict(seconds=took, found=found, total=e, nats=e - fit, errors=errors, empty=unseen, size=len(tables) - 1, entries=sum(len(t[2]) for t in tables), proposals=r * chains * steps, B=B, tables=tables)


def run_tables(tables, B, U, X, n):
    """Plain evaluation. X (1 + n * U, cases) as in reuse_descent.py"""
    X = X.astype(int)
    zero, out = np.zeros(X.shape[1], int), []
    old, before = {}, [zero] * U
    for i in range(n):
        x, new = [X[1 + i * U + u] for u in range(U)], {}
        for z, reads, table in tables:
            v = sum(((x + before)[g] if g < 2 * U else (old if g < 2 * U + B else new).get((g - 2 * U) % B, zero)) << e for e, g in enumerate(reads))
            new[z] = np.array(table)[v + zero]
        out.append(new[B])
        old, before = new, x
    return np.array(out)


# ------------------------------------------------- ours


def learn_exchange(name, X, Y, seed, seconds, K=48, grow=1, **settings):
    """The loop of repeat_exchange.run, with the rule for stopping. Lengths grow as in learn_factored"""
    p = rx.O | dict(K=K, sharp=8.) | settings
    task = lambda n: rx.Set(name, [(n, X[:1 + n * inputs(name)], Y[:n])], K, 5, p['mode'])
    stages, share = schedule(len(Y), grow, seconds)
    n, since, s, rng, R = stages[0], 0., task(stages[0]), np.random.default_rng(seed), p['R']
    L, heat, cs = pair.table(5, p['sharp']), np.geomspace(p['lo'], p['hi'], R), [s.random(rng) for _ in range(R)]
    lo, u, unit, r = np.zeros(R), np.zeros(R), p['price'] * (2 * np.log(s.codes) + np.log(16)), 0
    began, total, found, perfect = time.perf_counter(), math.inf, 0., False
    with ThreadPoolExecutor(p['threads']) as pool:
        while not finished(time.perf_counter() - began, seconds, perfect and n == stages[-1], found):
            now = time.perf_counter() - began
            if n < stages[-1] and (perfect or now - since > share):
                n, since, total, perfect = stages[stages.index(n) + 1], now, math.inf, False
                s = task(n)
            sd = rng.integers(1 << 30, size=R)

            def one(i):
                lo[i], u[i], _ = s.climb(int(sd[i]), L, cs[i], p['price'], p['price'], heat[i], heat[i], p['sweeps'], p['many'], p['pair'], p['cap'], 0, 0., p['exact'])
            list(pool.map(one, range(R)))
            E = lo + unit * u
            i = int(E.argmin())
            if E[i] < total - 1e-6:
                total, kept, found = E[i], [w.copy() for w in cs[i]], time.perf_counter() - began
                perfect = s.wrong(kept) == 0
            for i in range(r % 2, R - 1, 2):
                if np.log(rng.random()) < (E[i] - E[i + 1]) * (1 / heat[i] - 1 / heat[i + 1]):
                    cs[i], cs[i + 1] = cs[i + 1], cs[i]
                    for w in (lo, u, E):
                        w[[i, i + 1]] = w[[i + 1, i]]
            r += 1
    took = time.perf_counter() - began
    return dict(seconds=took, found=found, total=float(total), sweeps=r * R * p['sweeps'], K=K) | describe(name, [np.repeat(w[None], len(Y), 0) for w in kept], X, Y, K) | dict(circuit=[w.tolist() for w in kept])


def describe(name, c, X, Y, K):
    M, U = len(c[0]), inputs(name)
    address, vote = rd.wiring(name, len(Y), K, 5)
    live = np.zeros(1 + M * U + M * K, bool)
    rd.mark(address, 1 + M * U, *c, vote, live)
    return dict(size=int(live[1 + M * U:].reshape(M, K)[M // 2].sum()), nats=float(rd.description(1 + M * U, *c, live, np.log(address.shape[1]), np.log(16.))), errors=int(((rd.predict(c, address, vote, X, len(Y)) > 0) != Y).sum()))


def learn_pop(name, X, Y, seed, seconds, K=48, folder='.'):
    """population_descent.run, which draws the same training set"""
    pd.TUNED[name] = (X.shape[1], 1., 1.)
    path = f'{folder}/{name.replace(" ", "")}_{X.shape[1]}_{seed}.npz'
    began = time.perf_counter()
    unseen, far, total, *_ = pd.run(name, 'pop', seed, seconds, sizes=[len(Y)], K=K, save=path)
    c = [np.load(path)[w] for w in 'ABT']
    return dict(seconds=seconds, wall=time.perf_counter() - began, total=float(total), K=K, unseen=float(unseen), far=float(far)) | describe(name, c, X, Y, K) | dict(circuit=[w.tolist() for w in c])


# ------------------------------------------------- runs


def testset(name, n=64, count=1000):
    """Random numbers and, for carries that go far, pairs whose sum is all ones up to a few places"""
    U, f = inputs(name), answer(name)
    rng = np.random.default_rng(98)
    x = rng.integers(0, 2, (U, n, count))
    if name.startswith('adders'):
        x[1::2, :, ::2] = np.where(rng.random((U // 2, n, (count + 1) // 2)) < .1, x[1::2, :, ::2], 1 - x[0::2, :, ::2])
    numbers = [[sum(int(b) << i for i, b in enumerate(col)) for col in u.T] for u in x]
    Y = np.array([[y >> i & 1 for y in [f(n, *v) for v in zip(*numbers)]] for i in range(n)], np.uint8)
    X = np.zeros((1 + n * U, count), np.uint8)
    for u in range(U):
        X[1 + u::U] = x[u]
    return X, Y


def learn(log, a):
    folder = os.path.splitext(log)[0] + '_circuits'
    os.makedirs(folder, exist_ok=True)
    done = {(r['method'], r['name'], r['examples'], r['seed'], r.get('steps', BITS)) for r in map(json.loads, open(log))} if os.path.exists(log) else set()
    settings = {k: float(v) if '.' in v else int(v) for k, v in (x.split('=') for x in a.settings)}
    if 'pop' in a.methods:
        pd.run('a + b', 'pop', 0, .5)  # compile
    for seed in range(a.first, a.first + a.seeds):
        for name in a.tasks:
            X2, Y2 = testset(name)
            for e in a.examples:
                X, Y = data(name, e, seed, a.steps)
                for method in a.methods:
                    label = f'{method} {a.seconds:g} s' + ''.join(f' {x}' for x in a.settings)
                    if (label, name, e, seed, a.steps) in done:
                        continue
                    if method == 'pop':
                        r = learn_pop(name, X, Y, seed, a.seconds, folder=folder, **settings)
                    elif method == 'exchange':
                        r = learn_exchange(name, X, Y, seed, a.seconds, **settings)
                    else:
                        r = learn_factored(name, X, Y, seed, a.seconds, method == 'layered', **settings)
                    if 'tables' in r:
                        Z = run_tables(r['tables'], r['B'], inputs(name), X2, 64)
                    else:
                        c = [np.array(w) for w in r['circuit']]
                        cells = np.zeros(64, int) if c[0].ndim == 1 else np.concatenate([np.arange(8), np.full(48, 8), np.arange(8, 16)])
                        c = [np.repeat(w[None], 64, 0) if w.ndim == 1 else w[cells] for w in c]
                        Z = rd.predict(c, *rd.wiring(name, 64, r['K'], 5), X2, 64) > 0
                    with open(log, 'a') as f:
                        f.write(json.dumps(dict(method=label, name=name, examples=e, steps=a.steps, noise=0., seed=seed, right=bool((Z == Y2).all()), wrong=float((Z != Y2).mean())) | r) + '\n')


def table_mdl(symbols, outputs, S, seed, seconds):
    """learn_machine('table-mdl') of state_machines.py for more states, until the time is up"""
    labels, end, best = outputs.size, time.perf_counter() + seconds, None
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64):
        if best and sm.machine_nats(k, S) >= best[0]:
            break
        for r in range(8):
            if time.perf_counter() > end:
                return best[1], 'time'
            e, nxt, count = sm.anneal(1000 * seed + 10 * k + r, symbols, outputs, k, S, 400 * k * int(S ** .5 + 1), 3 + .02 * labels, .5)
            c = sm.machine_nats(k, S) + sm.exceptions(e, labels)
            if best is None or c < best[0]:
                best = c, sm.complete(nxt, count)
            if e == 0:
                break
    return best[1], ''


def machine_job(job, pipe):
    method, name, e, seed, seconds, steps = job
    symbols, outputs = sm.traces(name, *data(name, e, seed, steps))
    S = 2 ** inputs(name)
    sm.learn_machine('merge', symbols[:2], outputs[:2], S)  # compile or load
    sm.learn_machine('table-mdl', symbols[:2], outputs[:2], S)
    pipe.send('start')
    began = time.perf_counter()
    if method == 'smallest':
        m, note = sm.smallest(symbols, outputs, S, 64, seconds)
    elif method == 'table-mdl':
        m, note = table_mdl(symbols, outputs, S, seed, seconds)
    else:
        found = [sm.merge(symbols, outputs, S, p, 300) for p in ((0.,) if method == 'merge' else (.5, .1, .02))]
        found = [sm.complete(*f) for f in found if len(f[0])]
        m, note = min(found, key=lambda m: sm.machine_nats(len(m[0]), S) + sm.exceptions(sm.errors_of(m, symbols, outputs), outputs.size)) if found else None, 'over 300 states'
    row = dict(seconds=time.perf_counter() - began, note=note)
    if m is not None:
        m = np.array(m[0]), np.array(m[1])
        row |= dict(note='', size=len(m[0]), nats=sm.machine_nats(len(m[0]), S), errors=sm.errors_of(m, symbols, outputs), right=sm.errors_of(m, *sm.traces(name, *testset(name))) == 0, next=m[0].tolist(), out=m[1].tolist())
    pipe.send(row)


def machines(log, a):
    """One process per run, stopped if it needs more than the limit"""
    jobs = [(m, name, e, s, a.seconds, a.steps) for name in a.tasks for e in a.examples for m in a.methods for s in range(a.first, a.first + a.seeds)]

    def watch(job):
        mine, other = mp.get_context('fork').Pipe()
        p = mp.get_context('fork').Process(target=machine_job, args=(job, other))
        p.start()
        assert mine.recv() == 'start'
        row = mine.recv() if mine.poll(a.seconds + 5) else dict(seconds=a.seconds, note='time')
        p.terminate()
        p.join()
        return dict(method=job[0], name=job[1], examples=job[2], steps=job[5], noise=0., seed=job[3], right=False) | row
    with ThreadPoolExecutor(a.workers) as pool, open(log, 'a') as f:
        for row in pool.map(watch, jobs):
            f.write(json.dumps(row) + '\n')
            f.flush()


def old(log, a):
    """repeat_exchange.run as it is, on the training sets of state_machines.py. a.cells: 'task:examples,examples'"""
    folder = os.path.splitext(log)[0] + '_circuits'
    os.makedirs(folder, exist_ok=True)
    for cell in a.cells:
        name, sizes = cell.split(':')
        for e in map(int, sizes.split(',')):
            for seed in range(a.first, a.first + a.seeds):
                pd.TUNED[name] = (e,) + pd.TUNED[name][1:]
                X, Y = sm.training(name, 12, e, seed)
                c, info = rx.run(name, rx.O | dict(seed=seed, seconds=a.seconds, say=0))
                M, U = 12 + rd.TASKS[name][2], rd.TASKS[name][0]
                A, B, T = [np.repeat(w[None], M, 0) for w in c]
                path = f'{folder}/{name.replace(" ", "").replace("*", "x").replace(">", "gt")}_{e}_0.0_{seed}.npz'
                np.savez(path, A=A, B=B, T=T)
                address, vote = rd.wiring(name, 12, 24, 5)
                live = np.zeros(1 + M * U + M * 24, bool)
                rd.mark(address, 1 + M * U, A, B, T, vote, live)
                X2, Y2 = sm.testset(name, 64)
                address2, vote2 = rd.wiring(name, 64, 24, 5)
                wide = [np.repeat(w[None], len(address2), 0) for w in c]
                row = dict(method=f'ours exchange {a.seconds:g} s', name=name, examples=e, noise=0., seed=seed, seconds=info['seconds'], note='', size=int(live[1 + M * U:].reshape(M, 24)[M // 2].sum()),
                           nats=float(rd.description(1 + M * U, A, B, T, live, np.log(address.shape[1]), np.log(16.))), total=float(info['total']),
                           errors=int(((rd.predict((A, B, T), address, vote, X, len(Y)) > 0) != Y).sum()), right=bool(rd.wrong_numbers(rd.predict(wide, address2, vote2, X2, len(Y2)), Y2) == 0))
                with open(log, 'a') as f:
                    f.write(json.dumps(row) + '\n')


def table(logs):
    rows = [json.loads(x) for log in logs for x in open(log)]
    order = lambda n: TASKS.index(n) if n in TASKS else -1
    sizes, methods = sorted({r['examples'] for r in rows}), list(dict.fromkeys(r['method'] for r in rows))
    print('| task | method | ' + ' | '.join(map(str, sizes)) + ' | seconds, middle (longest) | size, middle of the right ones |\n|' + '---|' * (len(sizes) + 4))
    for name in sorted({r['name'] for r in rows}, key=lambda n: (order(n), n)):
        for m in methods:
            mine = [r for r in rows if r['name'] == name and r['method'] == m]
            if not mine:
                continue
            cell = lambda h: f'{sum(r["right"] for r in h)}/{len(h)}' if h else '-'
            good, t = [r for r in mine if r['right']], [r['seconds'] for r in mine]
            print(f'| {name} | {m} | ' + ' | '.join(cell([r for r in mine if r['examples'] == e]) for e in sizes) + f' | {np.median(t):.2g} ({max(t):.2g}) | '
                  + (f'{np.median([r["size"] for r in good]):g} / {np.median([r["nats"] for r in good]):.0f}' if good else '-') + ' |')


def check():
    rng = np.random.default_rng(3)
    for name in TASKS:  # the machine by hand and the function of whole numbers are the same, also in the layout
        U = inputs(name)
        for X, Y in (data(name, 50, 7), testset(name, 40, 60)):
            for c in range(X.shape[1]):
                s = 0
                for i in range(len(Y)):
                    s, y = true_step(name, s, sum(int(X[1 + i * U + u, c]) << u for u in range(U)))
                    assert y == Y[i, c], name
    for own in (0, 1):  # the loss of the C code against plain evaluation, for what the search finds in a short time
        for name in ('adders 2', 'parities 4', 'delay 3'):
            X, Y = data(name, 100, 8)
            f, n = Factored(X, Y, inputs(name), own), 0
            for k in range(30):
                m, top = Machine(), Machine()
                f.anneal(k, 30., 30 * k, m, top, math.inf)
                e, fit, tab, errors, _ = f.value(m)
                tables = f.plain(m, tab)
                assert ((run_tables(tables, f.B, f.U, X, len(Y)) != Y).sum()) == errors
                cost = sum(f.cost[z][len(r)] if z < f.B else f.ocost[len(r)] for z, r, _ in tables)
                assert abs(e - fit - cost) < 1e-6
                n += len(tables)
            print(f'{"layered" if own else "factored"}, {name}: errors and nats of 30 machines with {n} tables agree with plain evaluation', flush=True)
    print('all right')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'states', 'learn', 'machines', 'old', 'table'])
    p.add_argument('logs', nargs='*')
    p.add_argument('--tasks', nargs='*', default=TASKS)
    p.add_argument('--methods', nargs='*', default=['factored', 'layered', 'exchange'])
    p.add_argument('--examples', type=int, nargs='*', default=[500])
    p.add_argument('--settings', nargs='*', default=[], help='name=value for the learner')
    p.add_argument('--cells', nargs='*')
    p.add_argument('--first', type=int, default=1300)
    p.add_argument('--seeds', type=int, default=8)
    p.add_argument('--seconds', type=float, default=30.)
    p.add_argument('--steps', type=int, default=BITS, help='steps of a training example')
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    if a.mode == 'table':
        table(a.logs)
    elif a.mode in ('check', 'states'):
        {'check': check, 'states': states}[a.mode]()
    else:
        {'learn': learn, 'machines': machines, 'old': old}[a.mode](a.logs[0], a)
