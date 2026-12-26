"""
Calls of ONE unknown block with no list of shapes: every port of every call reads 0, a bit of a name or an output of another
call, every answer bit reads an output or 0. The block is a table of 8 rows and 2 outputs. The symbols have no names; names of 4
bits are sought too.

  anneal    the main arm: wires, block and names changed together, one thing at a time, from many random beginnings
  grow      a small comparison: the wiring grows from the answers inwards, one open thing or one whole call after the other. What is
            open is a coin with a learned rate, summed out exactly, so a wiring half built has a likelihood. Names and block are
            annealed anew for every wiring that is looked at
  repeat    the same; may also copy the last call with everything moved on by one

  python free_wiring.py check
  python free_wiring.py find --target sum --data 7
  python free_wiring.py rate --target sum --data 7                      successes of starts, and seconds of work for one
  NAME_BITS=6 python free_wiring.py rate --target chain --cells 1024 --given         longer sums, names told; a numba cache of its own
"""
import argparse
import math
import os
import time

import numpy as np
from numba import njit

import adder_calls
import compose as C
import read_sums as rs
import rule_calls as rc
import rule_shapes as sh

B = int(os.environ.get('NAME_BITS', 4))  # bits of a name; other than 4 only for `rate`, with a cache of numba of its own
ONE, OPEN, CALLS, COINS = np.uint64(1), -1, max(8, B + 3), 6
OUT = 1 + 2 * B  # sources: 0 nothing, 1-4 bits of the left name, 5-8 of the right one, 9 + 2 c + o output o of call c


def threes():
    at = lambda c, o: OUT + 2 * c + o
    return np.array([(1, 5, 2), (6, 3, 7), (4, 8, 0), (at(0, 1), at(1, 1), at(2, 1))]), np.array([at(3, 0), at(3, 1), 0, 0, 0])


def task(target, data, both, seed):
    """Labels (K, K) and which pairs are shown"""
    if target != 'threes':
        return sh.targets(target), rs.shown_pairs(data, 25, both)
    block = sh.as_calls(np.array([0b10010110, 0b11101000]), *threes(), np.random.default_rng(0))
    rng = np.random.default_rng([data, 5])
    p, shown = rng.permutation(16), np.ones(256, bool)
    shown[rng.choice(256, 64, replace=False)] = False
    return rc.table(block)[np.ix_(p, p)], shown.reshape(16, 16)


# ---------------------------------------------------------------- the likelihood of a wiring that is not finished

@njit(cache=True)
def outputs(V, order, wires, table):
    for c in order:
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
                V[OUT + 2 * c + o, w] = r


@njit(cache=True)
def explain(V, order, wires, coins, answers, Y, table, rate, flip, S, back):
    """S[cell]: probability of the fixed answers, the coins summed out. back[coin, cell]: the part of it in which the coin is 1"""
    m, E, W = len(coins), len(S), V.shape[1]
    S[:] = 0
    back[:] = 0
    top = len(V) - COINS  # signals of the coins
    odds = flip / (1 - flip)
    for z in range(1 << m):
        p = 1.
        for i in range(m):
            on = z >> i & 1
            V[top + i, :] = ~np.uint64(0) if on else np.uint64(0)
            p *= rate[i] if on else 1 - rate[i]
        outputs(V, order, wires, table)
        for w in range(W):
            for e in range(64 * w, min(E, 64 * w + 64)):
                q = p
                for j in range(len(answers)):
                    if answers[j] >= 0:
                        q *= odds if (V[answers[j], w] ^ Y[j, w]) >> np.uint64(e & 63) & ONE else 1.
                S[e] += q
                for i in range(m):
                    if z >> i & 1:
                        back[i, e] += q
    for j in range(len(answers)):
        if answers[j] >= 0:
            S *= 1 - flip
            back *= 1 - flip


@njit(cache=True)
def wrong_share(V, order, wires, answers, Y, table, E):
    """Nothing open: wrong bits among the fixed answers, and how many bits these are"""
    outputs(V, order, wires, table)
    bad = n = 0
    for j in range(len(answers)):
        if answers[j] >= 0:
            n += E
            for w in range(V.shape[1]):
                x = V[answers[j], w] ^ Y[j, w]
                if 64 * w + 64 > E:
                    x &= (ONE << np.uint64(E - 64 * w)) - ONE
                while x:
                    bad += 1
                    x &= x - ONE
    return bad, n


@njit(cache=True)
def loss(S, weight):
    s = 0.
    for e in range(len(S)):
        s -= weight[e] * math.log(S[e])
    return s


@njit(cache=True)
def fit(seed, order, wires, coins, answers, Y, row, col, weight, name, table, bits, steps, hot, cold, settle):
    """
    Names and block for a wiring, one change at a time; one flip in ten while it goes, coins fair in half of the starts. bits: the name bits that are read.
    settle: rounds of em on the rates of the coins and of the flips at the end. Changes name and table. Returns nats of the fixed answers
    """
    np.random.seed(seed)
    K, E, m = len(name), len(weight), len(coins)
    V, S, back = np.zeros((OUT + 2 * CALLS + COINS, Y.shape[1]), np.uint64), np.zeros(E), np.zeros((m, E))
    rate, flip, none = np.full(m, .5), .1, np.zeros((0, E))
    for u in range(K):
        for k in range(B):
            if name[u] >> k & 1:
                V[1 + k] ^= row[u]
                V[1 + B + k] ^= col[u]
    closed = m == 0  # all cells weigh the same
    if seed & 1 and steps:  # every other start with coins that are not fair
        for i in range(m):
            rate[i] = .2 + .6 * np.random.random()
    if closed:
        bad, n = wrong_share(V, order, wires, answers, Y, table, E)
        now = weight[0] * bad * math.log(9.)
    else:
        explain(V, order, wires, coins, answers, Y, table, rate, flip, S, back)
        now = loss(S, weight)
    best, keep_name, keep_table = now, name.copy(), table.copy()
    for step in range(steps):
        heat, what = hot * (cold / hot) ** (step / steps), np.random.random()
        i = j = d = 0
        if what < .65 and len(bits):
            i = j = np.random.randint(K)
            if what < .4:
                d = 1 << bits[np.random.randint(len(bits))]
            else:
                j = np.random.randint(K)
                d = name[i] ^ name[j]
            for two in range(1 + (i != j)):
                u = j if two else i
                name[u] ^= d
                for k in range(B):
                    if d >> k & 1:
                        V[1 + k] ^= row[u]
                        V[1 + B + k] ^= col[u]
        else:
            what = 1.
            i, d = np.random.randint(2), 1 << np.random.randint(8)
            table[i] ^= d
        if closed:
            bad, n = wrong_share(V, order, wires, answers, Y, table, E)
            new = weight[0] * bad * math.log(9.)
        else:
            explain(V, order, wires, coins, answers, Y, table, rate, flip, S, back)
            new = loss(S, weight)
        if new <= now or np.random.random() < math.exp((now - new) / heat):
            now = new
            if now < best - 1e-9:
                best, keep_name, keep_table = now, name.copy(), table.copy()
        elif what < 1:
            for two in range(1 + (i != j)):
                u = j if two else i
                name[u] ^= d
                for k in range(B):
                    if d >> k & 1:
                        V[1 + k] ^= row[u]
                        V[1 + B + k] ^= col[u]
        else:
            table[i] ^= d
    name[:], table[:] = keep_name, keep_table
    if closed:  # the best rate of flips in closed form
        bad, all_ = best / (weight[0] * math.log(9.)), weight.sum() * n / E
        f = min(max(bad / n, 1e-3), .5)
        return -all_ * (bad / n * math.log(f) + (1 - bad / n) * math.log(1 - f))
    if not settle:
        return best
    V[:OUT] = 0
    for u in range(K):
        for k in range(B):
            if name[u] >> k & 1:
                V[1 + k] ^= row[u]
                V[1 + B + k] ^= col[u]
    all_, fixed = weight.sum(), 0
    for a in answers:
        fixed += a >= 0
    for it in range(settle):
        explain(V, order, wires, coins, answers, Y, table, rate, flip, S, back)
        best = min(best, loss(S, weight))
        for i in range(m):
            rate[i] = min(max((weight * back[i] / S).sum() / all_, .02), .98)
        # flips: the derivative of ln S in ln odds, by a small step
        h = 1e-3
        f2 = flip * (1 + h)
        T = np.zeros(E)
        explain(V, order, wires, coins, answers, Y, table, rate, flip, S, back)
        explain(V, order, wires, coins, answers, Y, table, rate, f2, T, back)
        slope = (weight * (np.log(T) - np.log(S))).sum() / (flip * h) / all_
        # d/df sum = wrong / f - right / (1 - f), wrong + right = fixed
        flip = min(max(flip * (1 - flip) * slope + flip * fixed, 1e-3 * fixed) / max(fixed, 1), .5)
    explain(V, order, wires, coins, answers, Y, table, rate, flip, S, back)
    return min(best, loss(S, weight))


class Task:
    """The shown cells, one label each"""

    def __init__(self, truth, shown, pairs=4000):
        u, v = np.nonzero(shown)
        y, self.K = truth[u, v], len(truth)
        pack = lambda b: np.packbits(np.pad(b, (0, -len(b) % 64)).astype(np.uint8), bitorder='little').view(np.uint64)
        self.Y = np.array([pack(y >> j & 1) for j in range(B + 1)])
        self.row, self.col = (np.array([pack(w == k) for k in range(self.K)]) for w in (u, v))
        self.weight = np.full(len(u), pairs / len(u))
        p = np.array([(y >> j & 1).mean() for j in range(B + 1)])
        self.coin = np.array([-pairs * (q * math.log(q) + (1 - q) * math.log(1 - q)) if 0 < q < 1 else 0. for q in p])  # nats of an answer not reached
        if y.max() < rs.SUMS:  # for prices and gates; the sums of `rate --target chain` go further
            self.N = np.zeros((rs.SUMS, self.K, self.K))
            self.N[y, u, v] = pairs / len(u)


class Wiring:
    """wires: 3 ports of every call; answers. OPEN: not decided. Calls are numbered as they were made; a call may be read by earlier ones"""

    given = None  # the names, when they are told

    def __init__(self, wires, answers, name=None, table=None, first=None):
        self.wires, self.answers, self.name, self.table, self.first = [list(w) for w in wires], list(answers), name, table, first
        self.gain = self.score = -1e9

    def order(self):
        done, todo = [], list(range(len(self.wires)))
        while todo:
            ready = [c for c in todo if all(s < OUT or (s - OUT) // 2 in done for s in self.wires[c])]
            if not ready:
                return None
            done, todo = done + ready, [c for c in todo if c not in ready]
        return done

    def open(self):
        return [(c, j) for c, w in enumerate(self.wires) for j, s in enumerate(w) if s == OPEN]

    def complete(self):
        return not self.open() and OPEN not in self.answers

    def price(self):
        """In the search only. A port that goes on as in some other call (the same source, or moved on by one) is cheap"""
        s = 0.
        for c, w in enumerate(self.wires):
            for j, x in enumerate(w):
                if x != OPEN:
                    s += min([.7 + math.log(OUT + 2 * c)] + [.3 for d in range(c) if self.wires[d][j] != OPEN and follows(self.wires[d][j], x, d, c)])
        known = [a for a in self.answers if a not in (OPEN, 0)]
        return s + sum(.3 if i and (a - known[i - 1]) in (2, -2) else .7 + math.log(1 + 2 * len(self.wires)) for i, a in enumerate(known))

    def arrays(self):
        coins = self.open()
        n = max(1, len(self.wires))
        W = np.zeros((n, 3), np.int64)
        for c, w in enumerate(self.wires):
            W[c] = w
        for i, (c, j) in enumerate(coins):
            W[c, j] = OUT + 2 * CALLS + i
        bits = sorted({(s - 1) % B for w in self.wires for s in w if 1 <= s < OUT})
        return np.array(self.order(), np.int64), W, np.zeros(len(coins), np.int64), np.array(self.answers, np.int64), np.array(bits, np.int64)

    def fit(self, t, rng, warm, fresh, steps, settle):
        """More starts, some from the names and the block it has. Keeps the best of all so far"""
        order, W, coins, answers, bits = self.arrays()
        top, own = sum(t.coin[j] for j, a in enumerate(self.answers) if a != OPEN), (self.name, self.table)
        for i in range(warm + fresh):
            if new := own[0] is None or i >= warm:
                name, table = rng.permutation(1 << B)[:t.K].astype(np.int64), rng.integers(0, 256, 2)
            else:
                name, table = own[0].copy(), own[1].copy()
            if self.given is not None:
                name, bits = self.given.copy(), bits[:0]
            g = top - fit(int(rng.integers(2 ** 31)), order, W, coins, answers, t.Y, t.row, t.col, t.weight, name, table, bits, steps, t.weight[0] * (4 if new else 2), t.weight[0] * .5, settle)
            if g > self.gain:
                self.gain, self.name, self.table = g, name, table
        self.score = self.gain - self.price()
        return self


def follows(x, y, c, d):
    """Does source y in call d go on as source x in call c did?"""
    if x < OUT or y < OUT:
        return x == y or (1 <= x < OUT and 1 <= y < OUT and (x - 1) // B == (y - 1) // B and y - x in (1, -1))
    return x == y or (x - OUT) % 2 == (y - OUT) % 2 and (x - OUT) // 2 - c == (y - OUT) // 2 - d


# ---------------------------------------------------------------- growing

def sources(w, c):
    """What a port of call c may read. Bits of names not read so far are all alike: only the next one is offered"""
    used = {(s - 1) % B for x in w.wires for s in x if 1 <= s < OUT}
    bits = sorted(used) + [k for k in range(B) if k not in used][:1 if w.given is None else B]
    r = [0] + [1 + k for k in bits] + [1 + B + k for k in bits]
    return r + [OUT + 2 * d + o for d in range(len(w.wires)) if d != c for o in range(2)]


def put(w, items):
    """A copy with ports fixed: [(call, port, source)]; source 'new0', 'new1': output 0 or 1 of a new call"""
    n = Wiring(w.wires, w.answers, w.name, w.table, w.first)
    for c, j, s in items:
        if isinstance(s, str):
            n.wires.append([OPEN] * 3)
            s = OUT + 2 * (len(n.wires) - 1) + int(s[-1])
        n.wires[c][j] = s
    return n if len(n.wires) <= CALLS and len(n.open()) <= COINS and n.order() is not None else None


def ports(w, c):
    """Fixes one open port of call c, or two at once"""
    j = [j for j in range(3) if w.wires[c][j] == OPEN]
    s = sources(w, c)
    out = [put(w, [(c, i, x)]) for i in j[:1] for x in s + ['new0', 'new1']]
    if len(j) > 1:
        out += [put(w, [(c, j[0], x), (c, j[1], y)]) for x in s for y in s if x != y]
    if len(j) > 2:  # a whole call at once; in the first call the order of the ports is free
        out += [put(w, [(c, 0, x), (c, 1, y), (c, 2, z)]) for x in s for y in s for z in s if x != y and z not in (x, y) and (len(w.wires) > 1 or x < y < z)]
    return out


def children(w, repeat):
    todo = w.open()
    if todo:
        return [n for n in ports(w, max(c for c, _ in todo)) if n]
    out, free = [], [j for j, a in enumerate(w.answers) if a == OPEN]
    if not w.wires:  # two answers from one call at once, all its ports open
        for j in free:
            for k in free:
                if j < k:
                    n = Wiring([[OPEN] * 3], w.answers, None, None, 'two')
                    n.answers[j], n.answers[k] = OUT, OUT + 1
                    out.append(n)
    for j in free:
        first = j if w.first is None else w.first
        for s in range(OUT, OUT + 2 * len(w.wires)):
            n = Wiring(w.wires, w.answers, w.name, w.table, first)
            n.answers[j] = s
            out.append(n)
        if len(w.wires) == CALLS:
            continue
        for o in range(2 if w.wires else 1):
            n = Wiring(w.wires + [[OPEN] * 3], w.answers, w.name, w.table, first)
            n.answers[j] = OUT + 2 * len(w.wires) + o
            out += [n] + [x for x in ports(n, len(w.wires)) if x]
        if repeat and w.wires:
            last = len(w.wires) - 1
            for o in range(2):
                for way in (1, -1):
                    for hand in range(4):  # port 2: moved on like the others, or one output of the last call, or 0
                        new = []
                        for i, s in enumerate(w.wires[last]):
                            s = (s - 1) // B * B + 1 + ((s - 1) % B + way) % B if 1 <= s < OUT else s + 2 if s >= OUT else 0
                            new.append(s if i < 2 or hand == 0 else (0, 0, OUT + 2 * last, OUT + 2 * last + 1)[hand])
                        n = Wiring(w.wires + [new], w.answers, w.name, w.table, first)
                        n.answers[j] = OUT + 2 * len(w.wires) + o
                        out.append(n)
    return [n for n in out if n.order() is not None]


def grow(t, rng, seconds, repeat, beam=6, talk=False):
    """The best finished wirings, the best first, and what happened. Starts are given out in turns: few to all, more to those that lead"""
    end, log = time.perf_counter() + seconds, []
    start = Wiring([], [OPEN if c > 0 else 0 for c in t.coin])
    now, done = [start], []
    while now and time.perf_counter() < end:
        new, level = [n for w in now for n in children(w, repeat)], time.perf_counter()
        tried = len(new)
        for keep, warm, fresh, steps in ((.25, 3, 0, 600), (.25, 4, 4, 1500), (.4, 8, 20, 1500), (1, 10, 40, 1500)):
            for n in new:
                n.fit(t, rng, warm, fresh, steps, 4)
                if time.perf_counter() > end:
                    break
            new = pick([n for n in new if n.name is not None and n.gain > -1e8], max(4 * beam, int(len(new) * keep)), 3)
        done = sorted(done + [n for n in new if n.complete()], key=lambda n: -n.score)[:20]
        now = pick([n for n in new if not n.complete()], beam, 1)
        log.append(f'{tried} tried in {time.perf_counter() - level:.0f} s, best {max(n.gain for n in new):.0f}')
        if talk:
            print(log[-1], f'{seconds - end + time.perf_counter():.0f} s |', '; '.join(f'{n.score:.0f} {n.wires} {n.answers}' for n in now[:6]), flush=True)
        if done and done[0].gain > t.coin.sum() - 60:  # every label explained
            break
    return done or sorted(now, key=lambda n: -n.score), log


def pick(new, count, alike):
    """The best, `alike` of those with the same value (mirror images), and room for every answer that was opened first"""
    out, seen, each = [], {}, {}
    groups = max(1, len({n.first for n in new}))
    for strict in (True, False):
        for n in sorted(new, key=lambda n: -n.score):
            key = n.first, round(n.gain, 1), len(n.open()), len(n.wires)
            if len(out) >= count or any(n is x for x in out) or seen.get(key, 0) >= alike or strict and each.get(n.first, 0) >= -(-count // (2 * groups)):
                continue
            out.append(n)
            seen[key], each[n.first] = seen.get(key, 0) + 1, each.get(n.first, 0) + 1
    return out


# ---------------------------------------------------------------- everything at once

@njit(cache=True)
def wire_price(wires, answers, live):
    """The same price as Wiring.price, for the calls that are used"""
    n, s = len(wires), 0.
    live[:] = False
    for a in answers:
        if a >= OUT:
            live[(a - OUT) // 2] = True
    for c in range(n - 1, -1, -1):
        if live[c]:
            for x in wires[c]:
                if x >= OUT:
                    live[(x - OUT) // 2] = True
    before = 0
    for c in range(n):
        if live[c]:
            for j in range(3):
                x, cheap = wires[c, j], False
                for d in range(c):
                    if live[d]:
                        y = wires[d, j]
                        if x < OUT or y < OUT:
                            cheap |= x == y or (x >= 1 and y >= 1 and x < OUT and y < OUT and (x - 1) // B == (y - 1) // B and abs(x - y) == 1)
                        else:
                            cheap |= x == y or (x - y) == 2 * (c - d)
                s += .3 if cheap else .7 + math.log(OUT + 2 * before)
            before += 1
    last = -9
    for a in answers:
        if a:
            s += .3 if abs(a - last) == 2 else .7 + math.log(1 + 2 * before)
            last = a
    return s


@njit(cache=True)
def energy(V, order, wires, answers, table, Y, live, E, nat):
    """nat for every wrong bit in the E cells, and the price of the wiring"""
    outputs(V, order, wires, table)
    bad, last = 0, ~np.uint64(0) if E % 64 == 0 else (ONE << np.uint64(E % 64)) - ONE  # beyond the last cell nothing counts
    for a in range(len(answers)):
        for w in range(Y.shape[1]):
            x = V[answers[a], w] ^ Y[a, w]
            if w == Y.shape[1] - 1:
                x &= last
            while x:
                bad += 1
                x &= x - ONE
    return nat * bad + wire_price(wires, answers, live)


@njit(cache=True)
def anneal_all(seed, Y, row, col, weight, free, name, table, wires, answers, steps, hot, cold, share, refit, last=False):
    """
    Wires, answers, block and names, one change at a time; share: of the changes that go to the names, 0 leaves them. All cells
    weigh the same, a nat for every pair with a wrong bit, as in rule_shapes. refit: at the end every symbol in turn takes its best name.
    last: leaves the last state and its running cost, not the best, for audit_wiring.py
    """
    np.random.seed(seed)
    K, n, E, nat = len(name), len(wires), len(weight), weight[0]
    V, live, order = np.zeros((OUT + 2 * CALLS + COINS, Y.shape[1]), np.uint64), np.zeros(n, np.bool_), np.arange(n)

    def turn(u, d):
        name[u] ^= d
        for k in range(B):
            if d >> k & 1:
                V[1 + k] ^= row[u]
                V[1 + B + k] ^= col[u]
    for u in range(K):
        name[u], d = 0, name[u]
        turn(u, d)
    now = best = energy(V, order, wires, answers, table, Y, live, E, nat)
    kept = (name.copy(), table.copy(), wires.copy(), answers.copy())
    for step in range(steps):
        heat, what = hot * (cold / hot) ** (step / steps), np.random.random()
        i = j = d = 0
        if what < share:
            i = j = np.random.randint(K)
            if what < share / 2:
                d = 1 << np.random.randint(B)
            else:
                j = np.random.randint(K)
                d = name[i] ^ name[j]
            turn(i, d)
            if j != i:
                turn(j, d)
        elif what < share + (1 - share) / 3:
            i, d = np.random.randint(2), 1 << np.random.randint(8)
            table[i] ^= d
        elif what < share + (1 - share) * .83:
            i, j = np.random.randint(n), np.random.randint(3)
            d, wires[i, j] = wires[i, j], np.random.randint(OUT + 2 * i)
        else:
            i = free[np.random.randint(len(free))]
            d, answers[i] = answers[i], OUT + np.random.randint(2 * n)
        new = energy(V, order, wires, answers, table, Y, live, E, nat)
        if new < 0:
            raise ValueError('a cost below zero')
        if new <= now or np.random.random() < math.exp((now - new) / heat):
            now = new
            if now < best - 1e-9:
                best, kept = now, (name.copy(), table.copy(), wires.copy(), answers.copy())
        elif what < share:
            turn(i, d)
            if j != i:
                turn(j, d)
        elif what < share + (1 - share) / 3:
            table[i] ^= d
        elif what < share + (1 - share) * .83:
            wires[i, j] = d
        else:
            answers[i] = d
    if last:
        return now, -1
    for u in range(K):
        turn(u, name[u] ^ kept[0][u])
    table[:], wires[:], answers[:] = kept[1], kept[2], kept[3]
    again = refit and share > 0
    while again and best - wire_price(wires, answers, live) > nat / 2:
        again = False
        for u in np.random.permutation(K):
            old = top = name[u]
            for z in range(1 << B):
                turn(u, name[u] ^ z)
                new = energy(V, order, wires, answers, table, Y, live, E, nat)
                if new < best - 1e-9:
                    best, top, again = new, z, True
            turn(u, name[u] ^ top)
    return best, int(round((best - wire_price(wires, answers, live)) / nat))


def one_start(t, rng, steps, hot, cold, share, name=None, calls=B + 2, refit=True):
    free = np.flatnonzero(t.coin > 0)
    name, table = rng.permutation(1 << B)[:t.K].astype(np.int64) if name is None else name.copy(), rng.integers(0, 256, 2)
    wires, answers = np.array([rng.integers(0, OUT + 2 * c, 3) for c in range(calls)]), np.zeros(B + 1, np.int64)
    answers[free] = OUT + rng.integers(0, 2 * calls, len(free))
    z, bad = anneal_all(int(rng.integers(2 ** 31)), t.Y, t.row, t.col, t.weight, free, name, table, wires, answers, steps, t.weight[0] * hot, t.weight[0] * cold, share, refit)
    w = Wiring(wires.tolist(), answers.tolist(), name, table)
    w.score, w.bad = -z, bad
    return w


def anneal(t, rng, seconds, steps, hot=3., cold=.2, share=.4, second=0.):
    begin, out, count = time.perf_counter(), [], 0
    end = begin + seconds
    while time.perf_counter() < end:
        out, count = sorted(out + [one_start(t, rng, steps, hot, cold, share)], key=lambda w: -w.score)[:20], count + 1
        if out[0].bad == 0:  # as growing, it stops when every label is explained
            break
    out[0].after = time.perf_counter() - begin
    log = f'{count} starts, wrong bits {out[0].bad}, cost {-out[0].score:.0f}'
    if out[0].bad or not second:
        return out, [log]
    # the learner's own sign that it may be wrong: a second wiring that explains every label too, and where the two differ. Only reported
    begin, one = time.perf_counter(), says(out[0], t.K)
    while time.perf_counter() - begin < second:
        w = one_start(t, rng, steps, hot, cold, share)
        if w.bad == 0:
            differ = np.argwhere(says(w, t.K) != one)
            return out, [log, f'second wiring after {time.perf_counter() - begin:.0f} s, cost {-w.score:.0f}, differs in {len(differ)} cells: {" ".join(f"{u}+{v}" for u, v in differ[:12]) or "-"}']
    return out, [log, f'no second wiring in {second:.0f} s']


def rate(b):
    """How often one start explains every shown label, and what that costs. --given: the names are told"""
    rng, seconds = np.random.default_rng([b.seed, b.data, 13]), b.seconds
    if b.target == 'chain':  # the sum of two numbers of B bits, b.cells cells shown at random
        K = 1 << B
        truth, shown = np.add.outer(np.arange(K), np.arange(K)), np.zeros(K * K, bool)
        shown[np.random.default_rng([b.data, 5]).choice(K * K, b.cells, replace=False)] = True
        shown, true = shown.reshape(K, K), np.arange(K)
    else:
        truth, shown = task(b.target, b.data, b.both, b.seed)
        true = np.random.default_rng([b.data, 5]).permutation(16) if b.target == 'threes' else np.arange(10)
    if b.way != 'anneal':  # growing: one run
        t = Task(truth, shown, 4000)
        Wiring.given = true.astype(np.int64) if b.given else None
        begin = time.perf_counter()
        got, log = grow(t, rng, seconds, b.way == 'repeat', talk=b.talk)
        w = got[0]
        ok = w.complete() and (says(w, len(truth)) == truth)[shown].all()
        print(f'rate {b.way} {b.target} {B} bits names {"given" if b.given else "sought"} | {len(shown[shown])} of {shown.size} cells | {"right" if ok else "not found"} in {time.perf_counter() - begin:.0f} s | {w.gain:.0f} of {t.coin.sum():.0f} nats, '
              f'{len(w.wires)} calls | {"; ".join(log)}', flush=True)
        return
    t, right, starts, new = Task(truth, shown, 4000), 0, 0, []
    one_start(t, rng, 2, b.hot, b.cold, b.share)
    begin = time.perf_counter()
    while time.perf_counter() - begin < seconds:
        w = one_start(t, rng, b.steps, b.hot, b.cold, 0. if b.given else b.share, true.astype(np.int64) if b.given else None)
        starts += 1
        if w.bad == 0:
            right += 1
            new.append((says(w, len(truth)) != truth)[~shown].mean())
        if right >= b.enough:
            break
    took = time.perf_counter() - begin
    print(f'rate {b.target} {B} bits names {"given" if b.given else "sought"} | {len(shown[shown])} of {shown.size} cells | {b.steps} steps heat {b.hot:g} to {b.cold:g} cells, names {b.share:g} | '
          f'{right} of {starts} starts, {1000 * took / starts:.0f} ms a start, {f"{took / right:.2f} s a success" if right else f"none in {took:.0f} s"} | wrong in the cells not shown {" ".join(f"{100 * x:.1f}%" for x in new[:12]) or "-"}', flush=True)


def says(w, K):
    """What a finished wiring says for all pairs of symbols"""
    n = np.asarray(w.name)
    u, v = np.repeat(n, K), np.tile(n, K)
    V = [0 * u] + [u >> k & 1 for k in range(B)] + [v >> k & 1 for k in range(B)] + [None] * (2 * len(w.wires))
    for c in w.order():
        i = sum(V[x] << q for q, x in enumerate(w.wires[c]))
        V[OUT + 2 * c], V[OUT + 2 * c + 1] = int(w.table[0]) >> i & 1, int(w.table[1]) >> i & 1
    return sum(V[a] << j for j, a in enumerate(w.answers)).reshape(K, K)


# ---------------------------------------------------------------- the end is the same for all: gates, compose's price, competition

def bodies_of(w, rng):
    """In compose's form, calls that nobody needs left out"""
    order = w.order()
    at = {c: i for i, c in enumerate(order)}
    move = lambda s: OUT + 2 * at[(s - OUT) // 2] + (s - OUT) % 2 if s >= OUT else s
    return sh.as_calls(w.table, np.array([[move(s) for s in w.wires[c]] for c in order]), np.array([move(a) for a in w.answers]), rng)


def find(b):
    begin = time.perf_counter()
    truth, shown = task(b.target, b.data, b.both, b.seed)
    t, rng = Task(truth, shown), np.random.default_rng([b.seed, b.data, 12])
    if b.way == 'anneal':
        got, log = anneal(t, rng, b.seconds, b.steps, b.hot, b.cold, b.share, b.second)
    else:
        got, log = grow(t, rng, b.seconds, b.way == 'repeat', talk=b.talk)
    took = getattr(got[0], 'after', time.perf_counter() - begin)  # without the time for the second wiring
    R, tried = rc.prices(t.N, 1.), []

    def enter(bodies, name, source):
        cost, z = rc.fit_names(rc.table(bodies), R, np.asarray(name), rng)
        tried.append(rc.Called(bodies, z, cost, source))
    for w in got[:5]:
        if w.complete():
            bodies = bodies_of(w, rng)
            if bodies and C.fits(bodies):
                enter(bodies, w.name, 'wiring')
    own = says(got[0], t.K) != truth if got[0].complete() else None
    alone = 'nothing finished' if own is None else f'shown wrong {own[shown].sum()} new wrong {own[~shown].sum()}'
    note = [f'wiring {min(tried, key=rc.Called.total).cost:.0f}+{min(tried, key=rc.Called.total).length:.0f}' if tried else 'no wiring finished']
    for _ in range(2):
        g = rs.Program(t.K, rng)
        g.fit(t.N, rng, 10_000_000, 1.)
        enter(rc.rewrite(g), g.name, 'gates')
        note.append(f'gates {tried[-1].cost:.0f}+{tried[-1].length:.0f}')
    first = min(tried, key=rc.Called.total)
    X, Y = rc.examples(t.N, first.name)
    enter(adder_calls.learn(C.make_data(X, Y), X, Y, 8, rs.BITS, 20., int(rng.integers(2 ** 31)), True, first.bodies, heat=1.)[0], first.name, first.source)
    best = min(tried, key=rc.Called.total)
    bad, w = best.answers() != truth, got[0]
    print(f'{b.way} {b.target} data {b.data}{" both" if b.both else ""} seed {b.seed} | the search alone: {alone} | in the end: shown wrong {bad[shown].sum()} of {shown.sum()} new wrong {bad[~shown].sum()} of {(~shown).sum()} | '
          f'{best.source} cost {best.cost:.0f} length {best.length:.1f} {best.calls} calls, goes {sh.used_shape(best.bodies)}{", adder defined" if best.adder else ""} of [{" ".join(note)}] | '
          f'found in {took:.0f} s | {w.wires if isinstance(w.wires, list) else w.wires.tolist()} {[int(a) for a in w.answers]} first answer {w.first} | {"; ".join(log)} | {time.perf_counter() - begin:.0f} s')


def check():
    rng = np.random.default_rng(0)
    adder, plain = np.array([0b10010110, 0b11101000]), lambda a: [[int(x) for x in w] for w in a]
    for target, (wires, answers) in (('sum', sh.wiring('up')), ('down', sh.wiring('down')), ('threes', threes())):
        truth, shown = task(target, 7, False, 1)
        t = Task(truth, shown)
        w = Wiring(plain(wires), [int(a) if c > 0 else 0 for a, c in zip(answers, t.coin)])
        w.fit(t, rng, 0, 600 if target != 'threes' else 3000, 5000, 20)
        assert w.gain > t.coin.sum() - 60, (target, w.gain, t.coin.sum())
        assert ((rc.table(bodies_of(w, rng))[np.ix_(w.name, w.name)] == truth)[shown]).all()
        print(f'{target}: right wiring explains {w.gain:.0f} of {t.coin.sum():.0f} nats, price of the wiring {w.price():.1f}')
        # the likelihood against a sum over all coins in plain numbers
        some = Wiring([[OPEN if rng.random() < .35 else s for s in x] for x in plain(wires)], w.answers, w.name, w.table)
        if not 0 < len(some.open()) <= COINS:
            some = Wiring(plain(wires)[:-1] + [[OPEN] * 3], w.answers, w.name, w.table)
        order, W, coins, ans, bits = some.arrays()
        z = fit(1, order, W, coins, ans, t.Y, t.row, t.col, t.weight, w.name.copy(), w.table.copy(), bits, 0, 1., 1., 0)
        u, v = np.nonzero(shown)
        s = 0.
        for a, b, y in zip(u, v, truth[shown]):
            p = 0.
            for c in range(1 << len(coins)):
                S = {0: 0, **{1 + k: int(w.name[a]) >> k & 1 for k in range(4)}, **{5 + k: int(w.name[b]) >> k & 1 for k in range(4)}, **{OUT + 2 * CALLS + i: c >> i & 1 for i in range(len(coins))}}
                for k in order:
                    i = sum(S[int(x)] << q for q, x in enumerate(W[k]))
                    S[OUT + 2 * int(k)], S[OUT + 2 * int(k) + 1] = int(w.table[0]) >> i & 1, int(w.table[1]) >> i & 1
                p += .5 ** len(coins) * np.prod([.9 if S[int(o)] == y >> j & 1 else .1 for j, o in enumerate(ans)])
            s -= t.weight[0] * np.log(p)
        assert np.isclose(s, z), (s, z)
        live = np.zeros(4, bool)
        assert np.isclose(wire_price(np.array(wires), np.array(w.answers), live), Wiring(plain(wires), w.answers).price())
        for cells in (75, 64, 50):  # the annealing's energy against its answers, one by one
            some = shown & (np.cumsum(shown).reshape(shown.shape) <= cells)
            t = Task(truth, some)
            for refit in (False, True):
                o = one_start(t, rng, 3000, 1.5, .3, .4, refit=refit)
                bad = sum(((says(o, len(truth)) ^ truth)[some] >> j & 1).sum() for j in range(5))
                assert bad == o.bad and np.isclose(-o.score, bad * t.weight[0] + wire_price(np.array(o.wires), np.array(o.answers), np.zeros(6, bool)))
    print('likelihood of unfinished wirings = the sum over all coins; both prices of a wiring agree')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'find', 'rate'])
    p.add_argument('--way', choices=['anneal', 'grow', 'repeat'], default='anneal')
    p.add_argument('--target', choices=['sum', 'down', 'threes', 'mixed', 'chain'], default='sum')
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--both', action='store_true')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--seconds', type=float, default=1500.)
    p.add_argument('--steps', type=int, default=300_000, help='changes in one start')
    p.add_argument('--hot', type=float, default=3., help='heat at the beginning of a start, in cells')
    p.add_argument('--cold', type=float, default=.2, help='heat at its end, in cells')
    p.add_argument('--share', type=float, default=.4, help='of its changes that go to the names')
    p.add_argument('--second', type=float, default=120., help='seconds for a second wiring')
    p.add_argument('--given', action='store_true', help='rate: the names are told')
    p.add_argument('--cells', type=int, default=192)
    p.add_argument('--enough', type=int, default=20)
    p.add_argument('--talk', action='store_true')
    b = p.parse_args()
    if B == 4:
        C.warm()
    {'check': check, 'find': lambda: find(b), 'rate': lambda: rate(b)}[b.mode]()
