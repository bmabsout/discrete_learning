"""
Reading and calculating together, read_sums.py, with the calculation in the language of compose.py: definitions that main
calls. No block is told: adder_calls.py takes pieces of the learner's own circuit and proposes mains made of their calls.

The symbols of the reader have no names, and compose needs bits. So two searches take turns in every round:
  names     from annealing open gates (read_sums.py), and from the last round
  program   names fixed: adder_calls.learn with proposals, on the cells of the table that came often enough
  names     program fixed: every symbol in turn takes the name that fits best, from several starts; and the bits of all
            names in the order and with the inversions that make the same program shortest
Everything found, the open gates rewritten for compose too, competes with one number: nats of the wrong bits, counted as
for gates, plus the length that compose gives.

  python rule_calls.py check
  python rule_calls.py learn --data 50 --both --seed 1
  python rule_calls.py perfect --data 7 --both        the calculation alone, with a perfect reader
"""
import argparse
import contextlib
import io
import itertools
import time

import numpy as np

import adder_calls
import compose as C
import read_sums as rs

SUMS, BITS, NAMES = rs.SUMS, rs.BITS, 16
EVERY = np.array([(w >> k) & 1 for w in np.divmod(np.arange(256), 16) for k in range(4)])  # both names, bits of u first


def table(bodies):
    """(16, 16) what a program of compose says for two names"""
    out = C.run_plain(bodies, len(bodies) - 1, [x.astype(np.int64) for x in EVERY])
    return sum((np.asarray(y) * np.ones(256, int) & 1) << k for k, y in enumerate(out)).reshape(16, 16)


def prices(N, wrong):
    """[u, v, s]: nats for saying s in a cell, the sum over the wrong bits as Program.fit counts them"""
    n, R = N, np.zeros(N.shape[1:] + (32,))
    for j in range(BITS):
        on = (np.arange(SUMS) >> j & 1).astype(bool)
        more = n[on].sum(0) - n[~on].sum(0)
        says = np.arange(32) >> j & 1
        R += np.abs(more)[..., None] * ((more > 0)[..., None] != says) * wrong
    return R


def fit_names(G, R, name, rng, starts=100):
    """Every symbol in turn takes its best name for the program G, from the names given and from random ones"""
    K, best = len(name), None
    at = np.arange(K)
    for s in range(starts + 1):
        z = name.copy() if s == 0 else rng.integers(0, NAMES, K)
        change = True
        for _ in range(30):
            if not change:
                break
            change = False
            for u in rng.permutation(K):
                o = at != u
                cost = R[u, at[o]][np.arange(K - 1), G[:, z[o]]].sum(1) + R[at[o], u][np.arange(K - 1), G[z[o]].T].sum(1) + R[u, u, G.diagonal()]
                if cost.min() < cost[z[u]] - 1e-9:
                    z[u], change = cost.argmin(), True
        c = R[at[:, None], at, G[np.ix_(z, z)]].sum()
        if best is None or c < best[0] - 1e-9:
            best = c, z
    return best


def relabel(bodies, order, flip):
    """The same program for names whose bit k has gone to order[k] and is inverted where flip says so"""
    n, items, outs = bodies[-1]
    f = lambda x: (1, 4 * (x[1] // 4) + order[x[1] % 4], 0, x[3] ^ (flip >> x[1] % 4 & 1)) if x[0] == 1 else tuple(x)
    return bodies[:-1] + [[n, [C.tidy([k, [f(x) for x in args]]) for k, args in items], [f(x) for x in outs]]]


def best_labels(bodies, name, D):
    """The order and inversion of the bits of the names with which the program is shortest. It says the same as before"""
    out = [(C.score(bodies, D)[1], bodies, name)]
    for order in itertools.permutations(range(4)):
        for flip in range(16):
            new = relabel(bodies, order, flip)
            out.append((C.score(new, D)[1], new, sum(((name >> k & 1) ^ (flip >> k & 1)) << order[k] for k in range(4))))
    return min(out, key=lambda t: t[0])


def rewrite(g):
    """A program of open gates (read_sums.Program) as main of a compose program, without the gates that do nothing"""
    live, d = np.zeros(8 + len(g.A), bool), 8
    live[g.out] = True
    for k in range(len(g.A) - 1, -1, -1):
        if live[d + k]:
            live[g.A[k]] = live[g.B[k]] = True
    at = {i: (1, i, 0, 0) for i in range(d)}
    items = []
    for k in np.flatnonzero(live[d:]):
        items.append([int(g.T[k]), [at[int(g.A[k])], at[int(g.B[k])]]])
        at[d + int(k)] = (2, len(items) - 1, 0, 0)
    return [[d, items, [at[int(o)] for o in g.out]]]


def examples(N, name, total=1200):
    """
    Cells that came at least .7 times as often as they would if all pairs were shown, with one clear sum (a 9 read as a 4
    makes 9 + 4 look like 4 + 4 = 13: such cells came .54 times as often at most on data 7, true ones .88): inputs and outputs
    for compose, every cell as often as its count says. Two cells with the same names but other sums: the more frequent one
    """
    n = N.sum(0)
    left, right = n.sum(1), n.sum(0)
    good = (n > .7 * np.outer(left, right) / n.sum()) & (n >= 3) & (N.max(0) > .6 * n)
    votes = np.zeros((SUMS, 16, 16))
    for u, v in np.argwhere(good):
        votes[N[:, u, v].argmax(), name[u], name[v]] += n[u, v]
    cells = np.argwhere(votes.sum(0) > 0)
    says, often = votes.argmax(0), votes.max(0)
    each = np.maximum(1, np.round(total * often / often.sum())).astype(int)
    u, v = np.repeat(cells, [each[a, b] for a, b in cells], 0).T
    s = says[u, v]
    return np.array([w >> k & 1 for w in (u, v) for k in range(4)]), np.array([s >> k & 1 for k in range(BITS)])


class Called:
    """A calculation: names of the symbols and a program of compose. Looks like read_sums.Program to `learn`"""

    def __init__(self, bodies, name, cost, source):
        G = table(bodies)
        D = C.make_data(EVERY, np.array([G.ravel() >> k & 1 for k in range(BITS)]))
        self.length, self.bodies, self.name = best_labels(bodies, name, D)
        self.cost, self.source, self.G = cost, source, table(self.bodies)
        assert (self.answers() == G[np.ix_(name, name)]).all()
        self.gates = sum(k < 16 for b in bodies for k, _ in b[1])
        self.calls = sum(k >= 16 for k, _ in bodies[-1][1])
        self.adder = any(adder_calls.is_adder(bodies, b) for b in range(len(bodies) - 1))
        self.A = self.B = self.T = self.out = ()

    def total(self):
        return self.cost + self.length

    def answers(self):
        return self.G[np.ix_(self.name, self.name)]


# the shortest right adder known, 99.9 nats, from compose.learn on all 100 pairs. Only a yardstick: the learner never sees it
RIGHT = [[3, [[6, [(1, 0, 0, 0), (1, 1, 0, 0)]], [2, [(1, 1, 0, 0), (2, 0, 0, 0)]], [6, [(2, 0, 0, 0), (1, 2, 0, 0)]],
              [2, [(1, 2, 0, 0), (2, 2, 0, 0)]], [6, [(2, 1, 0, 0), (2, 3, 0, 0)]]], [(2, 2, 0, 0), (2, 4, 0, 0)]],
         [8, [[16, [(1, i, 0, 0), (1, 4 + i, 0, 0), (2, i - 1, 1, 0) if i else (0, 0, 0, 0)]] for i in range(4)],
          [(2, i, 0, 0) for i in range(4)] + [(2, 3, 1, 0)]]]
NOTES = []


def find_program(form, N, rng, starts, steps, before=None, sides=1, wrong=1., seconds=(30., 20.)):
    """In the place of read_sums.find_program: the same arguments and results"""
    begin, K, R, tried = time.perf_counter(), N.shape[1], prices(N, wrong), []

    def enter(bodies, name, source):
        cost, z = fit_names(table(bodies), R, np.asarray(name), rng)
        tried.append(Called(bodies, z, cost, source))
        return tried[-1]
    for _ in range(2):
        g = rs.Program(K, rng)
        g.fit(N, rng, steps, wrong)
        enter(rewrite(g), g.name, 'gates')
    first = min(tried, key=Called.total)  # new names in every round: names that lead nowhere would stay for ever
    if before is not None:
        enter(before.bodies, before.name, before.source)

    def call(first, seconds, start):
        X, Y = examples(N, first.name)
        got = adder_calls.learn(C.make_data(X, Y), X, Y, 8, BITS, seconds, int(rng.integers(2 ** 31)), True, start, **({'heat': 1.} if start else {}))
        return enter(got[0], first.name, 'calls')
    call(first, seconds[0], None)
    best = min(tried, key=Called.total)  # go on from the best so far: with its names, to make it shorter or better
    call(best, seconds[1], best.bodies)
    total = np.array([g.total() for g in tried])
    share = np.exp(total.min() - total)
    share /= share.sum()
    F = sum(s * rs.rule_table(g.answers()) for s, g in zip(share, tried) if s > 1e-6)
    best = tried[total.argmin()]
    cost, z = fit_names(table(RIGHT), R, best.name, np.random.default_rng(0))
    known = Called(RIGHT, z, cost, 'right')
    NOTES.append(f'{best.source} cost {best.cost:.0f} length {best.length:.1f} {best.calls} calls{" adder defined" if best.adder else ""} of [{" ".join(f"{g.source} {g.cost:.0f}+{g.length:.0f}" for g in tried)}], right adder {known.cost:.0f}+{known.length:.1f} is {"shorter" if known.total() < best.total() - .05 else "not shorter"} {time.perf_counter() - begin:.0f} s')
    return best, (F / F.sum(0)).astype(np.float32), np.sort(total)


def learn(b):
    a = argparse.Namespace(form='gates', readers=1, tie=False, price=.1, symbols=16, gates=1024, depth=4, sharp=1.4, batch=2048, tries=80000, first=.6, split=600,
                           rounds=4, wrong=1., starts=4, search=10_000_000, keep='', data=b.data, pairs=b.pairs, seed=b.seed, left_out=25, both=b.both, mirror=False, talk=False)
    rs.find_program = find_program
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rs.main(a)
    print(out.getvalue().splitlines()[0].replace('gates, 1 reader', 'calls, 1 reader', 1), '| rounds:', '; '.join(NOTES))


def perfect(b):
    shown = rs.shown_pairs(b.data, 25, b.both)
    N, truth = np.zeros((SUMS, 10, 10)), np.add.outer(np.arange(10), np.arange(10))
    for u, v in np.argwhere(shown):
        N[u + v, u, v] = b.pairs / 75
    rng, g = np.random.default_rng([b.seed, b.data, 6]), None
    for r in range(4):
        g, F, total = find_program('gates', N, rng, 4, 10_000_000, g)
        bad = g.answers() != truth
        print(f'data {b.data}{" both" if b.both else " free"} seed {b.seed} round {r + 1} | shown wrong {bad[shown].sum()} new wrong {bad[~shown].sum()} | names {" ".join(map(str, g.name))} | {NOTES[-1]}', flush=True)


def check():
    rng = np.random.default_rng(0)
    truth = np.add.outer(np.arange(10), np.arange(10))
    g = rs.Program(10, rng)
    G = table(rewrite(g))
    assert (G[np.ix_(g.name, g.name)] == g.answers()).all()
    N = rng.random((SUMS, 10, 10)) * 9
    R = prices(N, 1.)
    n = N.reshape(SUMS, -1)
    said, cost = g.answers().ravel(), 0.
    for j in range(BITS):
        on = (np.arange(SUMS) >> j & 1).astype(bool)
        more = n[on].sum(0) - n[~on].sum(0)
        cost += np.abs(more)[(more > 0) != (said >> j & 1)].sum()
    assert np.isclose(R[np.arange(10)[:, None], np.arange(10), g.answers()].sum(), cost)
    # the right adder finds the names of ten symbols in any order, from shown pairs alone; examples are what was shown
    right, order = [C.full_adder(), C.adder(4, 4)], rng.permutation(10)
    assert (table(right)[:10, :10] == truth).all()
    N, shown = np.zeros((SUMS, 10, 10)), rs.shown_pairs(7, 25, True)
    for u, v in np.argwhere(shown):
        N[u + v, order[u], order[v]] = 50
    cost, z = fit_names(table(right), prices(N, 1.), rng.integers(0, 16, 10), rng)
    assert cost == 0 and (z[order] == np.arange(10)).all(), (cost, z[order])
    X, Y = examples(N, z)
    u, v, s = (sum(w[k] << k for k in range(len(w))) for w in (X[:4], X[4:], Y))
    assert (u + v == s).all() and {(int(i), int(j)) for i, j in zip(u, v)} == {(int(i), int(j)) for i, j in np.argwhere(shown)}
    called = Called(right, z, cost, 'right')
    turned = relabel(right, (2, 0, 3, 1), 5)
    other = sum(((z >> k & 1) ^ (5 >> k & 1)) << (2, 0, 3, 1)[k] for k in range(4))
    assert (table(turned)[np.ix_(other, other)] == table(right)[np.ix_(z, z)]).all()
    assert C.score(turned, C.make_data(X, Y))[1] > called.length and abs(Called(turned, other, 0, '').length - called.length) < 1e-6
    assert called.calls == 4 and called.adder and abs(called.length - 107) < 1
    assert (table(RIGHT)[:10, :10] == truth).all() and abs(Called(RIGHT, z, 0, '').length - 99.884) < .01
    print(f'open gates rewritten say the same; costs are those of gates; the right adder finds the names from shown pairs; its length is {called.length:.1f} nats')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn', 'perfect'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--both', action='store_true')
    p.add_argument('--pairs', type=int, default=4000)
    p.add_argument('--seed', type=int, default=1)
    b = p.parse_args()
    C.warm()
    {'check': check, 'learn': lambda: learn(b), 'perfect': lambda: perfect(b)}[b.mode]()
