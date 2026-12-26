"""
rule_calls.py with one more proposer: ONE unknown block, repeated in one of four fixed ways, sought together with the names
of the symbols. Which way is not told: all are tried for the same time and compete, with everything else, at the ordinary
price of compose.

  up      the block reads bit i of both names and one output of the call for bit i - 1; the other output is bit i of the answer
  down    the same from the highest bit to the lowest
  side    bit i of both names and nothing else
  tree    pairs, then pairs of results: 4 calls on the bits of the names, 2 on their results, 1 on theirs; which outputs are
          the answers is sought too
In up, down and side the last call's second output is the highest bit of the answer.

The block is sought as a table of 8 rows and 2 outputs; gates are found for it afterwards.

  python rule_shapes.py check
  python rule_shapes.py perfect --data 7 --both --target sum
  python rule_shapes.py learn --data 50 --both --seed 1
"""
import argparse
import contextlib
import io
import math
import time

import numpy as np
from numba import njit

import adder_calls
import compose as C
import read_sums as rs
import rule_calls as rc

SUMS, BITS, ONE = rs.SUMS, rs.BITS, np.uint64(1)
SHAPES = 'up', 'down', 'side', 'tree'


def wiring(shape):
    """Where the 3 ports of every call come from and the answers: 0 nothing, 1-8 the bits of both names, 9 + 2 c + o output o of call c"""
    at, pairs = lambda c, o: 9 + 2 * c + o, [(1 + i, 5 + i) for i in range(4)]
    if shape == 'side':
        return np.array([(*p, 0) for p in pairs]), np.array([at(i, 0) for i in range(4)] + [at(3, 1)])
    if shape == 'tree':
        return np.array([(*p, 0) for p in pairs] + [(at(0, 0), at(1, 0), 0), (at(2, 0), at(3, 0), 0), (at(4, 0), at(5, 0), 0)]), np.array([at(6, 0), at(6, 1), 0, 0, 0])
    if shape == 'up':
        return np.array([(*p, at(i - 1, 1) if i else 0) for i, p in enumerate(pairs)]), np.array([at(i, 0) for i in range(4)] + [at(3, 1)])
    return np.array([(*p, at(i - 1, 1) if i else 0) for i, p in enumerate(pairs[::-1])]), np.array([at(3 - i, 0) for i in range(4)] + [at(3, 1)])


@njit(cache=True)
def run_block(V, wires, table):
    for c in range(len(wires)):
        a, b, z = wires[c]
        for w in range(V.shape[1]):
            x, y, s = V[a, w], V[b, w], V[z, w]
            p = (~x & ~y, x & ~y, ~x & y, x & y)
            for o in range(2):
                r = np.uint64(0)
                for q in range(4):
                    if table[o] >> q & 1:
                        r |= p[q] & ~s
                    if table[o] >> (q + 4) & 1:
                        r |= p[q] & s
                V[9 + 2 * c + o, w] = r


@njit(cache=True)
def wrong_bits(V, answers, Y, W):
    s = 0.
    for j in range(len(answers)):
        for w in range(V.shape[1]):
            x = V[answers[j], w] ^ Y[j, w]
            while x:
                s += W[j, 64 * w + rs.trailing_zeros(x)]
                x &= x - ONE
    return s


@njit(cache=True)
def anneal_block(seed, Y, W, row, col, wires, answers, free, name, table, steps, hot, cold):
    """Names, the block's table and, if free, the outputs that are the answers. row, col: the cells of a left, a right symbol. Leaves the best"""
    np.random.seed(seed)
    K, n = len(name), 9 + 2 * len(wires)
    V = np.zeros((n, Y.shape[1]), np.uint64)
    for u in range(K):
        for k in range(4):
            if name[u] >> k & 1:
                V[1 + k] ^= row[u]
                V[5 + k] ^= col[u]
    run_block(V, wires, table)
    now = wrong_bits(V, answers, Y, W)
    best, kept = now, (name.copy(), table.copy(), answers.copy())
    for step in range(steps):
        heat, what = hot * (cold / hot) ** (step / steps), np.random.random()
        i = j = d = 0
        if what < .6:
            i = j = np.random.randint(K)
            if what < .3:
                d = 1 << np.random.randint(4)
            else:
                j = np.random.randint(K)
                d = name[i] ^ name[j]
            for two in range(1 + (i != j)):
                u = j if two else i
                name[u] ^= d
                for k in range(4):
                    if d >> k & 1:
                        V[1 + k] ^= row[u]
                        V[5 + k] ^= col[u]
        elif what < .9 or not free:
            i, d = np.random.randint(2), 1 << np.random.randint(8)
            table[i] ^= d
        else:
            i = np.random.randint(len(answers))
            d, answers[i] = answers[i], 0 if np.random.random() < .2 else np.random.randint(9, n)
        run_block(V, wires, table)
        new = wrong_bits(V, answers, Y, W)
        if new <= now or np.random.random() < math.exp((now - new) / heat):
            now = new
            if now < best - 1e-9:
                best, kept = now, (name.copy(), table.copy(), answers.copy())
                if best == 0:
                    break
        elif what < .6:
            for two in range(1 + (i != j)):
                u = j if two else i
                name[u] ^= d
                for k in range(4):
                    if d >> k & 1:
                        V[1 + k] ^= row[u]
                        V[5 + k] ^= col[u]
        elif what < .9 or not free:
            table[i] ^= d
        else:
            answers[i] = d
    name[:], table[:], answers[:] = kept
    return best


@njit(cache=True)
def anneal_gates(seed, want, ports, A, B, T, out, steps):
    """The fewest gates found for a table of `ports` inputs and two outputs"""
    np.random.seed(seed)
    n, full = len(A), (1 << (1 << ports)) - 1
    V, live = np.zeros(4 + n, np.int64), np.zeros(4 + n, np.bool_)
    for k in range(ports):
        for r in range(1 << ports):
            V[1 + k] |= (r >> k & 1) << r
    d, now, best = 1 + ports, 1e9, 1e9
    kept = (A.copy(), B.copy(), T.copy(), out.copy())
    for step in range(steps + 1):
        heat, what, i = 6 * (.1 ** (step / steps)), np.random.random(), np.random.randint(n)
        j, old = np.random.randint(2), (A[i], B[i], T[i])
        was = out[j]
        if step:
            if what < .2:
                out[j] = np.random.randint(d + n)
            elif what < .5:
                A[i] = np.random.randint(1, d + i)
            elif what < .8:
                B[i] = np.random.randint(1, d + i)
            else:
                T[i] = np.random.randint(1, 15)
        for k in range(n):
            a, b, r = V[A[k]], V[B[k]], 0
            for q in range(4):
                if T[k] >> q & 1:
                    r |= (a if q & 1 else ~a) & (b if q & 2 else ~b)
            V[d + k] = r & full
        live[:], bad, m = False, 0, 0
        for o in range(2):
            live[out[o]] = True
            x = V[out[o]] ^ want[o]
            while x:
                bad, x = bad + 1, x & (x - 1)
        for k in range(n - 1, -1, -1):
            if live[d + k]:
                live[A[k]] = live[B[k]] = True
                m += 1
        new = 9. * bad + 2 * m
        if new <= now or np.random.random() < math.exp((now - new) / heat):
            now = new
            if now < best and bad == 0:
                best, kept = now, (A.copy(), B.copy(), T.copy(), out.copy())
        elif what < .2:
            out[j] = was
        else:
            A[i], B[i], T[i] = old
    A[:], B[:], T[:], out[:] = kept
    return best


def as_calls(table, wires, answers, rng):
    """The block with gates, and main made of its calls. Ports that always get 0 are left out; so are calls nobody needs"""
    ports = 3 if wires[:, 2].any() and (table >> 4 != (table & 15)).any() else 2
    best = None
    want = table & ((1 << (1 << ports)) - 1)
    for n in (10, 10, 10, 10, 16, 16, 16, 16):
        if n == 16 and best[0] < 1e8:
            break
        A, B = (rng.integers(1, 1 + ports + np.arange(n)) for _ in range(2))
        T, out = rng.integers(1, 15, n), rng.integers(0, 1 + ports + n, 2)
        size = anneal_gates(int(rng.integers(2 ** 31)), want, ports, A, B, T, out, 15_000 * n)
        if best is None or size < best[0]:
            best = size, A, B, T, out
    size, A, B, T, out = best
    n = len(A)
    if size > 1e8:
        return None
    live, d = np.zeros(1 + ports + n, bool), 1 + ports
    live[out] = True
    for k in range(n - 1, -1, -1):
        if live[d + k]:
            live[A[k]] = live[B[k]] = True
    at, items = {0: (0, 0, 0, 0), **{1 + k: (1, k, 0, 0) for k in range(ports)}}, []
    for k in np.flatnonzero(live[d:]):
        items.append([int(T[k]), [at[int(A[k])], at[int(B[k])]]])
        at[d + int(k)] = (2, len(items) - 1, 0, 0)
    block = [ports, items, [at[int(o)] for o in out]]
    need, c = set(int(a) for a in answers), len(wires) - 1
    while c >= 0:
        if {9 + 2 * c, 10 + 2 * c} & need:
            need |= {int(w) for w in wires[c, :ports]}
        c -= 1
    calls = [c for c in range(len(wires)) if {9 + 2 * c, 10 + 2 * c} & need]
    to = lambda s: (0, 0, 0, 0) if s == 0 else (1, int(s) - 1, 0, 0) if s < 9 else (2, calls.index((int(s) - 9) // 2), (int(s) - 9) % 2, 0)
    return [block, [8, [[16, [to(s) for s in wires[c, :ports]]] for c in calls], [to(a) for a in answers]]]


def wanted(N, wrong):
    """The bits the table asks for, and nats for each wrong one, as Program.fit makes them"""
    n, K = N.reshape(len(N), -1), N.shape[1]
    blocks = -(-K * K // 64)
    Y, W = np.zeros((BITS, blocks), np.uint64), np.zeros((BITS, 64 * blocks))
    pack = lambda b: np.packbits(np.pad(b, (0, 64 * blocks - K * K)), bitorder='little').view(np.uint64)
    for j in range(BITS):
        on = (np.arange(len(N)) >> j & 1).astype(bool)
        more = n[on].sum(0) - n[~on].sum(0)
        W[j, :K * K] = np.abs(more) * wrong
        Y[j] = pack(more > 0)
    u, v = np.divmod(np.arange(K * K), K)
    return Y, W, np.array([pack(u == k) for k in range(K)]), np.array([pack(v == k) for k in range(K)])


def seek(shape, N, rng, wrong, seconds, steps):
    """As many starts as fit in the time. [(cost, name, table, answers)], the best first, and how many starts"""
    Y, W, row, col = wanted(N, wrong)
    wires, answers = wiring(shape)
    end, K, hot, out = time.perf_counter() + seconds, N.shape[1], wrong * N.max(0).max() * 1.5, []
    while time.perf_counter() < end or not out:
        name, table, a = rng.permutation(16)[:K].astype(np.int64), rng.integers(0, 256, 2), answers.copy()
        if shape == 'tree':
            a = rng.integers(9, 9 + 2 * len(wires), BITS)
        cost = anneal_block(int(rng.integers(2 ** 31)), Y, W, row, col, wires, a, shape == 'tree', name, table, steps, hot, wrong)
        out.append((cost, name, table, a))
    return sorted(out, key=lambda t: t[0]), len(out)


def used_shape(bodies):
    """What main does with its calls: 'up', 'down', 'both ways', 'side' (no call reads another), 'tree', or '-' without calls"""
    n, items, outs = bodies[-1]
    calls = [k for k, (c, _) in enumerate(items) if c >= 16]
    if len(calls) < 2:
        return '-'
    reads = {k: [x[1] for x in items[k][1] if x[0] == 2] for k in range(len(items))}

    def back(k):  # calls whose outputs reach item k, through gates of main
        r = set()
        for i in reads[k]:
            r |= {i} if items[i][0] >= 16 else back(i)
        return r
    before = {k: back(k) for k in calls}
    if not any(before.values()):
        return 'side'
    if any(len(b) > 1 for b in before.values()):
        return 'tree'
    place = {o[1]: j for j, o in reversed(list(enumerate(outs))) if o[0] == 2}
    ways = {'up' if place.get(k, 9) > place.get(b, -1) else 'down' for k in calls for b in before[k]}
    return ways.pop() if len(ways) == 1 else 'both ways'


NOTES, STEPS = [], 100_000


def find_program(form, N, rng, starts, steps, before=None, sides=1, wrong=1., seconds=10., last=20.):
    """In the place of read_sums.find_program: every shape for `seconds`, one start of open gates, the last program; the best is shortened"""
    begin, K, R, tried, note = time.perf_counter(), N.shape[1], rc.prices(N, wrong), [], []

    def enter(bodies, name, source):
        cost, z = rc.fit_names(rc.table(bodies), R, np.asarray(name), rng)
        tried.append(rc.Called(bodies, z, cost, source))
        return tried[-1]
    for shape in SHAPES:
        got, count = seek(shape, N, rng, wrong, seconds, STEPS)
        near = list({(*g[2], *g[3]): g for g in got[::-1] if g[0] < got[0][0] + 10}.values())[::-1][:4]  # different blocks that fit as well
        made = [enter(b, g[1], shape) for g in near for b in [as_calls(g[2], wiring(shape)[0], g[3], rng)] if b and C.fits(b)]
        low = min(made, key=rc.Called.total) if made else None
        note.append(f'{shape} {sum(g[0] < got[0][0] + 10 for g in got)}/{count} ' + (f'{low.cost:.0f}+{low.length:.0f}' if low else '-'))
    g = rs.Program(K, rng)
    g.fit(N, rng, steps, wrong)
    g = enter(rc.rewrite(g), g.name, 'gates')
    note.append(f'gates {g.cost:.0f}+{g.length:.0f}')
    if before is not None:
        enter(before.bodies, before.name, before.source)
        note.append(f'before {tried[-1].cost:.0f}+{tried[-1].length:.0f}')
    first = min(tried, key=rc.Called.total)
    X, Y = rc.examples(N, first.name)
    got = adder_calls.learn(C.make_data(X, Y), X, Y, 8, BITS, last, int(rng.integers(2 ** 31)), True, first.bodies, heat=1.)
    g = enter(got[0], first.name, first.source)
    note.append(f'shortened {g.cost:.0f}+{g.length:.0f}')
    total = np.array([g.total() for g in tried])
    share = np.exp(total.min() - total)
    share /= share.sum()
    F = sum(s * rs.rule_table(g.answers()) for s, g in zip(share, tried) if s > 1e-6)
    best = tried[total.argmin()]
    cost, z = rc.fit_names(rc.table(rc.RIGHT), R, best.name, np.random.default_rng(0))
    known = rc.Called(rc.RIGHT, z, cost, 'right')
    NOTES.append(f'{best.source} cost {best.cost:.0f} length {best.length:.1f} {best.calls} calls, goes {used_shape(best.bodies)}{", adder defined" if best.adder else ""} of [{" ".join(note)}], '
                 f'right adder {known.cost:.0f}+{known.length:.1f} is {"shorter" if known.total() < best.total() - .05 else "not shorter"} {time.perf_counter() - begin:.0f} s')
    return best, (F / F.sum(0)).astype(np.float32), np.sort(total)


def targets(kind):
    """(10, 10) labels: the sum; or one where another way than up is right"""
    u, v = np.arange(10)[:, None], np.arange(10)
    x = u ^ v
    if kind == 'sum':
        return u + v
    if kind == 'xor':  # side
        return x
    if kind == 'down':  # a sum with its four bits in reverse order: the carry goes from the highest bit of the label to the lowest
        return sum(((u % 8 + v % 8) >> i & 1) << 3 - i for i in range(4))
    if kind == 'tree':  # not-and of the bits of both, of pairs of these, of pairs of those: four bits of state for a chain
        f = lambda a, b: 1 - (a & b)
        y = [f(u >> i & 1, v >> i & 1) for i in range(4)]
        return f(f(y[0], y[1]), f(y[2], y[3])) + 0
    if kind == 'mixed':  # the sums under other labels
        return np.random.default_rng(5).permutation(SUMS)[u + v]


def perfect(b):
    shown, truth = rs.shown_pairs(b.data, 25, b.both), targets(b.target)
    N = np.zeros((SUMS, 10, 10))
    for u, v in np.argwhere(shown):
        N[truth[u, v], u, v] = b.pairs / 75
    rng, g = np.random.default_rng([b.seed, b.data, 8]), None
    for r in range(b.rounds):
        g, F, total = find_program('gates', N, rng, 4, 10_000_000, g)
        bad = g.answers() != truth
        print(f'{b.target} data {b.data}{" both" if b.both else " free"} seed {b.seed} round {r + 1} | shown wrong {bad[shown].sum()} new wrong {bad[~shown].sum()} | {NOTES[-1]}', flush=True)


def learn(b):
    rs.find_program, rc.NOTES = find_program, NOTES
    a = argparse.Namespace(form='gates', readers=1, tie=False, price=.1, symbols=16, gates=1024, depth=4, sharp=1.4, batch=2048, tries=80000, first=.6, split=600,
                           rounds=4, wrong=1., starts=4, search=10_000_000, keep='', data=b.data, pairs=b.pairs, seed=b.seed, left_out=25, both=b.both, mirror=False, talk=False)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rs.main(a)
    print(out.getvalue().splitlines()[0].replace('gates, 1 reader', 'shapes, 1 reader', 1), '| rounds:', '; '.join(NOTES))


def check():
    rng = np.random.default_rng(0)
    adder = np.array([0b10010110, 0b11101000])
    u, v = np.arange(16)[:, None], np.arange(16)
    for shape in SHAPES:
        wires, answers = wiring(shape)
        for trial in range(5):
            table = adder if shape == 'up' and trial == 0 else rng.integers(0, 256, 2)
            a = rng.integers(9, 9 + 2 * len(wires), BITS) if shape == 'tree' else answers
            bodies = as_calls(table, wires, a, rng)
            says = rc.table(bodies)
            if shape == 'up' and trial == 0:
                assert (says == u + v).all() and used_shape(bodies) == 'up'
                print('full adder found with', len(bodies[0][1]), 'gates, length', round(rc.Called(bodies, np.arange(16), 0, '').length, 1))
            # the annealing's own evaluation, one cell at a time in plain numbers
            x, y = int(rng.integers(16)), int(rng.integers(16))
            V = [0] + [x >> k & 1 for k in range(4)] + [y >> k & 1 for k in range(4)]
            for p in wires:
                i = V[p[0]] + 2 * V[p[1]] + 4 * V[p[2]]
                V += [int(table[0]) >> i & 1, int(table[1]) >> i & 1]
            assert says[x, y] == sum(V[int(o)] << j for j, o in enumerate(a)), shape
            N = np.zeros((SUMS, 16, 16))
            N[rng.integers(0, SUMS, 256), np.repeat(np.arange(16), 16), np.tile(np.arange(16), 16)] = rng.random(256)
            Y, W, row, col = wanted(N, 1.)
            name = rng.permutation(16)
            z, t, o = name.copy(), table.copy(), a.copy()
            cost = anneal_block(1, Y, W, row, col, wires, o, False, z, t, 0, 1., 1.)
            assert np.isclose(cost, rc.prices(N, 1.)[u, v, says[np.ix_(name, name)]].sum())
            z, t = name.copy(), table.copy()
            cost = anneal_block(1, Y, W, row, col, wires, o, shape == 'tree', z, t, 3000, 1., .1)
            again = rc.table(as_calls(t, wires, o, rng))
            assert np.isclose(cost, rc.prices(N, 1.)[u, v, again[np.ix_(z, z)]].sum())
    x = [targets(k) for k in ('sum', 'xor', 'down', 'tree', 'mixed')]
    assert all(t.min() >= 0 and t.max() < SUMS for t in x)
    print('blocks as tables, as gates and in compose say the same in all shapes; costs are those of gates')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn', 'perfect'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--both', action='store_true')
    p.add_argument('--pairs', type=int, default=4000)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--target', choices=['sum', 'xor', 'down', 'tree', 'mixed'], default='sum')
    p.add_argument('--rounds', type=int, default=4)
    b = p.parse_args()
    C.warm()
    {'check': check, 'learn': lambda: learn(b), 'perfect': lambda: perfect(b)}[b.mode]()
