"""
Can the descent find convolution? Nothing gives it windows or equal gates at all places.

Known problem: Neyshabur 2020, "Towards learning convolutions from scratch" (weights; also led by the description length).
Here a circuit of two-input gates on MNIST-1D: 40 places, `slots` gates at every place in each hidden layer, and `votes` gates
per class at every place, whose votes are added up. A gate may read any slot of an earlier layer at any place. A wire is
stored as (channel, distance), channels counted over the inputs and all slots; beyond the edge it reads 0.
Every input bit (a threshold) depends on its own place only. All votes start silent (table 0).

One criterion: loss in nats over all examples + length of the description in nats. The length (function `length`):
  a gate in full: ln 16 for its table, and for each wire that the table reads: layer, slot, distance (adaptive code)
  or as a copy: "the gate k places to the left in this slot, moved along", k in an adaptive code
  which of these it is, or silent: adaptive. Gates that no vote depends on are not described and are drawn anew all the time.
So sharing is nowhere stored or asked for: gates of a slot that are equal relative to their place just get short.

Moves; the exact criterion decides about each:
  one     a gate gets a new wire and table
  column  a wire and table for a slot, taken by all places where that pays (the present gate of a place is a candidate too)
  join    a place takes over the gate that another place has in this slot
--ways: given (distances up to --window, all places of a slot alike), window (distances only), free (nothing),
        copies (free, and copies are cheap: moves column and join)
--alone: move column only changes the places that have the present gate, so a new gate has to pay at one place first.
--flat: all distances cost the same. So locality and sharing can be had one by one:
             nothing                    locality             sharing                  both
  given      free --price 0             window --price 0     given --window 39        given --price 0
  to learn   free --price 1 --flat      free --price 1       copies --price 1 --flat  copies --price 1
--base: begins with one gate at all places in every slot, as given sharing does, and pays only for places that depart from it.
--whole: half of the moves column change the present gate at all its places together, even where a single place loses.
--heat 1: a rise of the total is accepted with probability exp(-rise). NOT exact sampling: moves propose the best of many wires, so
that the chain stays lower than one with even proposals would.
--price 0: only the loss counts. --price 1 with window or free: copies have no code, every gate is described in full.

--awake: the votes start as random gates instead of silent, --sharp 1: their sharpness is fixed at 1 / sqrt(votes per class) instead
of fitted. Both are better without a price (pilot), silent and fitted with one.
--start: go on from a saved circuit. If the free learner, started from a given-sharing circuit, ends with a lower total
than from nothing, then the search is at fault and not the criterion.

  python from_scratch.py check
  python from_scratch.py learn --way copies --price 1 --examples 4000 --seconds 600 [--shuffled] [--start FILE] [--save FILE]
"""
import argparse
import math
import time

import numpy as np
from numba import get_num_threads, njit, prange

from discover_sharing import TABLES, swap
from images_stacked import refresh
from scaling import forward, kind, liveness, readers
from shared_scaling import softmax
from stacked import changes, effects, joint, progress, shifted

P = 40
KIND = np.array([kind(t) for t in range(16)])
SCALES = .02 * 2 ** (np.arange(31) / 3)


@njit(cache=True)
def adaptive(n, total):
    """Nats to send symbols that occur n[i] times, each with probability (seen so far + 1/2) / (all so far + len(n) / 2)"""
    out = math.lgamma(total + len(n) / 2) - math.lgamma(len(n) / 2)
    for k in n:
        if k:
            out -= math.lgamma(k + .5) - math.lgamma(.5)
    return out


@njit(cache=True)
def same(c, o, c1, o1, q):
    """Whether two gates with one table, of kind q, read the same relative to their places"""
    return (not q & 1 or c[0] == c1[0] and o[0] == o1[0]) and (not q & 2 or c[1] == c1[1] and o[1] == o1[1])


@njit(cache=True)
def length(C, O, T, live, layer, size, start, votes_from, copies, flat, base, state, dist, back, flags):
    """
    C, O (slots, places, 2), T, live (slots, places). size, start: slots and first channel of layer 0 (inputs), 1, ...
    flat: every distance costs the same, ln(2 P - 1).
    base: the first gate of every slot costs nothing, only what departs from it.
    state: 0 not described or silent, 1 in full, 2 a copy. dist, back, flags: the counts of the adaptive codes
    """
    K, P = T.shape
    dist[:], back[:], flags[:] = 0, 0, 0
    out = 0.
    for k in range(K):
        l, first = layer[k], base
        for p in range(P):
            state[k, p] = 0
            if not live[k, p]:
                continue
            t, vote = T[k, p], int(k >= votes_from)
            if vote and t == 0:
                flags[1, 0] += 1
                continue
            q = kind(t)
            if copies:
                for r in range(p - 1, -1, -1):
                    if live[k, r] and T[k, r] == t and same(C[k, r], O[k, r], C[k, p], O[k, p], q):
                        state[k, p] = 2
                        back[p - r - 1] += 1
                        break
            if state[k, p] == 2:
                flags[vote, 2] += 1
                continue
            state[k, p] = 1
            if first:
                first = False
                continue
            flags[vote, 1] += 1
            out += math.log(16.)
            for i in range(2):
                if q >> i & 1:
                    s = 0
                    while s + 1 < l and C[k, p, i] >= start[s + 1]:
                        s += 1
                    out += math.log(l) + math.log(size[s])
                    dist[O[k, p, i] + P - 1] += 1
    out += dist.sum() * math.log(len(dist)) if flat else adaptive(dist, dist.sum())
    out += adaptive(back, back.sum())
    for vote in range(2):
        n = flags[vote]
        some = n[(1 - vote):] if copies else n[:2] if vote else n[1:2]  # the kinds that can occur
        out += adaptive(some, some.sum())
    return out


@njit(parallel=True, cache=True, fastmath=True)
def each_place(V, rows, other, q, out):
    """out[p, s, i + 2 j]: sum of q[p] over the examples where wire rows[s, p] is i and wire other[p] is j"""
    E = V.shape[1]
    for p in prange(rows.shape[1]):
        o, r, all0, all1 = V[other[p]], q[p], np.float32(0), np.float32(0)
        q1 = np.empty(E, np.float32)
        for e in range(E):
            q1[e] = r[e] * o[e]
            all0 += r[e]
            all1 += q1[e]
        for s in range(len(rows)):
            v, x, y = V[rows[s, p]], np.float32(0), np.float32(0)
            for e in range(E):
                m = np.float32(v[e])
                x += r[e] * m
                y += q1[e] * m
            out[p, s, 3], out[p, s, 1], out[p, s, 2], out[p, s, 0] = y, x - y, all1 - y, all0 - all1 - (x - y)


class Circuit:
    def __init__(self, bits, layers, votes, J, rng, way, price, window=7, flat=False, whole=False, base=False):
        self.bits, self.J, self.votes, self.rng, self.way, self.price, self.window, self.flat, self.whole, self.base = bits, J, votes, rng, way, price, window, flat, whole or base, base
        self.size = np.array([bits, *layers])  # of layers that can be read
        self.start = np.concatenate([[0], np.cumsum(self.size)])
        self.layer = np.repeat(np.arange(1, len(layers) + 2), [*layers, J * votes])
        self.K, self.L = len(self.layer), len(layers) + 1
        self.d, self.votes_from = 1 + bits * P, sum(layers)  # signal 0 is the constant 0
        self.at = np.concatenate([[0], self.d + P * np.concatenate([[0], np.cumsum([*layers, J * votes])])])
        self.C, self.O = np.zeros((self.K, P, 2), np.int64), np.zeros((self.K, P, 2), np.int64)
        self.T = np.zeros((self.K, P), np.int64)
        self.s, self.kept = 12, {}
        self.counts = np.zeros((self.K, P), np.int64), np.zeros(2 * P - 1, np.int64), np.zeros(P - 1, np.int64), np.zeros((2, 3), np.int64)
        for k in range(self.K):
            self.redraw(k, np.ones(P, bool))

    def rows(self, c, o, p):
        """The signal of channel c, o places from p"""
        q = np.asarray(p) + o
        return np.where((q >= 0) & (q < P), 1 + np.asarray(c) * P + q, 0)

    def unroll(self):
        a, b = (self.rows(self.C[:, :, i], self.O[:, :, i], np.arange(P)).ravel() for i in range(2))
        return a, b, self.T.ravel().copy()

    def draw(self, k, p, n):
        """n wires for slot k: channels and distances, seen from place p"""
        r, l = self.rng, self.layer[k]
        c = np.where(r.random(n) < .3, r.integers(0, self.bits, n), r.integers(0, self.start[l], n))
        if self.way == 'given':
            return c, r.integers(-self.window, self.window + 1, n)
        w = P if self.way != 'window' else self.window
        lo, hi = max(0, p - w), min(P - 1, p + w)
        o = r.integers(lo, hi + 1, n) - p
        if self.price and self.way != 'window' and not self.flat:  # half of them as the present code expects distances
            h = self.counts[1] if not self.base else np.bincount(self.O[self.counts[0] == 1].ravel() + P - 1, minlength=2 * P - 1)
            h = h[P - 1 - p:2 * P - 1 - p] + .5
            o = np.where(r.random(n) < .5, r.choice(P, n, p=h / h.sum()) - p, o)
        return c, o

    def redraw(self, k, dead, live=None):
        """New trial gates for the places of slot k where nothing depends on the gate"""
        r, ps = self.rng, np.flatnonzero(dead)
        vote = k >= self.votes_from
        if self.way == 'given':
            (c, o), t = self.draw(k, 0, 2), r.integers(1, 15)
            self.C[k], self.O[k], self.T[k] = c, o, 0 if vote else t
            return
        if self.way == 'mirror':  # place P - 1 - p has the gate of p, looking the other way
            for p in ps[ps < P // 2]:
                (c, o), t = self.draw(k, p, 2), 0 if vote else r.integers(1, 15)
                self.C[k, [p, P - 1 - p]], self.O[k, p], self.O[k, P - 1 - p], self.T[k, [p, P - 1 - p]] = c, o, -o, t
            return
        if self.way == 'copies' and not vote:  # what the nearest gate at work in this slot does, or one gate for all
            ls = np.flatnonzero(live) if live is not None else []
            if len(ls) == 0:
                p = r.integers(P)
                (c, o), t = self.draw(k, p, 2), r.integers(1, 15)
                self.C[k, ps], self.O[k, ps], self.T[k, ps] = c, o, t
            else:
                near = ls[np.abs(ls[None] - ps[:, None]).argmin(1)]
                self.C[k, ps], self.O[k, ps], self.T[k, ps] = self.C[k, near], self.O[k, near], self.T[k, near]
            return
        for p in ps:
            self.C[k, p], self.O[k, p] = self.draw(k, p, 2)
            self.T[k, p] = 0 if vote else r.integers(1, 15)

    def alive(self, a, b, t):
        live = np.zeros(self.at[-1], bool)
        liveness(self.d, self.at, a, b, t, live)
        return live

    def length(self, live, copies=None):
        """Nats of the description. copies: whether the code knows copies, None: as the learner has it"""
        copies = self.way in ('given', 'copies') if copies is None else copies
        return length(self.C, self.O, self.T, live[self.d:].reshape(self.K, P), self.layer, self.size, self.start, self.votes_from, copies, self.flat, self.base, *self.counts)

    def run(self, X):
        """Votes for the bits X (channels, examples, places)"""
        E, code = X.shape[1], self.unroll()
        V, S = np.zeros((self.at[-1], E), np.uint8), np.zeros((self.J, E), np.int16)
        V[1:self.d] = X.transpose(0, 2, 1).reshape(-1, E)
        forward(self.d, self.at, *code, V, self.votes * P, S)
        return V, S


def learn(m, X, y, steps=0, seconds=0, wires=128, tries=4, watch=None, sharp=0., awake=False, births=True, heat=0.):
    """births: see --alone. sharp: 0 fits the sharpness of the votes all the time, otherwise it is sharp / sqrt(all votes per class). awake: the votes start as random gates"""
    d, at, K, n, r, E, price, way = m.d, m.at, m.K, get_num_threads(), m.rng, X.shape[1], m.price, m.way
    votes, first_vote, LN16 = m.votes * P, m.votes_from, math.log(16)
    if awake:
        for k in range(first_vote, K):
            m.T[k] = r.integers(1, 15) if way == 'given' or m.base else r.integers(1, 15, P)
            if m.base:
                m.C[k], m.O[k] = m.draw(k, 0, 2)[0], r.integers(-m.window, m.window + 1, 2)
            if way == 'mirror':
                m.T[k, P // 2:] = m.T[k, :P // 2][::-1]
    if sharp:
        m.s = int(np.abs(np.log(SCALES / (sharp / votes ** .5))).argmin())
    V, S = m.run(X)
    A, B, T = m.unroll()
    D, moved, queue, shift = np.zeros((n, at[-1], E), np.uint8), np.zeros((n, at[-1]), np.uint8), np.zeros((n, at[-1]), np.int64), np.zeros((n, m.J, E), np.int16)
    prob, sh, fresh, q, C = np.zeros((m.J, E), np.float32), np.zeros((m.J, E), np.int16), np.zeros(at[-1], np.uint8), np.zeros((P, E), np.float32), np.zeros((P, E), np.uint8)
    m.trace = []
    live = m.alive(A, B, T)
    nats = m.length(live) * price
    loss = softmax(S.astype(np.int64), y, np.float32(SCALES[m.s]), prob)
    links = readers(d, A, B, T, live, len(V))

    def put(k, ps):
        g = k * P + ps
        A[g], B[g], T[g] = m.rows(m.C[k, ps, 0], m.O[k, ps, 0], ps), m.rows(m.C[k, ps, 1], m.O[k, ps, 1], ps), m.T[k, ps]

    def attempt(k, ps, gate, name):
        """Gives the places ps of slot k this gate (channels, distances, table) if loss + length falls"""
        nonlocal live, nats, loss, links
        c, o, t = gate
        g = d + k * P + ps
        old = m.C[k, ps].copy(), m.O[k, ps].copy(), m.T[k, ps].copy()
        a, b = m.rows(c[0], o[0], ps), m.rows(c[1], o[1], ps)
        changes(V, a, b, t, g, C)
        joint(d, at, A, B, T, V, live, *links, g, C, votes, D[0], moved[0], queue[0], sh)
        new = shifted(S, sh, y, np.float32(SCALES[m.s]))
        m.C[k, ps], m.O[k, ps], m.T[k, ps] = c, o.T if o.ndim > 1 else o, t
        put(k, ps)
        lives = m.alive(A, B, T)
        text = m.length(lives) * price if price else 0.
        if new + text <= loss + nats + (0 if price else 1e-3) + (heat * r.exponential() if heat else 0):
            fresh[g] = 1
            refresh(m.layer[k], d, at, A, B, T, V, fresh)
            S[:] += sh
            loss, nats, live = softmax(S.astype(np.int64), y, np.float32(SCALES[m.s]), prob), text, lives
            links = readers(d, A, B, T, live, len(V))
            m.kept[name] = m.kept.get(name, 0) + 1
            return True
        m.C[k, ps], m.O[k, ps], m.T[k, ps] = old
        put(k, ps)
        if price:
            m.length(live)  # the counts of the code again as they were
        return False

    def word(k, c):
        """What a wire costs in full, about: (candidates,)"""
        l = m.layer[k]
        s = np.searchsorted(m.start[1:], c[0], side='right')
        h = m.counts[1]
        if m.flat:
            return np.log(l) + np.log(m.size[s]) + np.log(len(h))
        return np.log(l) + np.log(m.size[s]) - np.log((h[c[1] + P - 1] + .5) / (h.sum() + len(h) / 2))

    for m.steps, _ in progress(steps, seconds):
        if m.steps % 64 == 0:
            m.trace.append((loss, nats))
        if m.steps % 8 == 0:
            for s in (m.s - 1, m.s + 1) if not sharp else ():  # the sharpness of the votes
                if 0 <= s < len(SCALES) and (new := shifted(S, np.zeros_like(sh), y, np.float32(SCALES[s]))) < loss:
                    m.s, loss = s, new
            loss = softmax(S.astype(np.int64), y, np.float32(SCALES[m.s]), prob)
            use = live[d:].reshape(K, P)
            for k in range(first_vote):
                dead = ~use[k]
                if dead.any() and r.random() < .25:
                    if way == 'given' and not dead.all():
                        continue
                    m.redraw(k, dead, use[k])
                    ps = np.flatnonzero(dead)
                    put(k, ps)
                    fresh[d + k * P + ps] = 1
            if fresh.any():
                refresh(1, d, at, A, B, T, V, fresh)
        if watch:
            watch(m, V, S, live, loss, nats)
        busy = np.flatnonzero(live[d:] & (KIND[T] > 0))
        g = r.choice(busy) if len(busy) and r.random() < .5 else r.integers(first_vote * P, K * P)
        k, p = divmod(int(g), P)
        side, vote = r.integers(2), k >= first_vote
        c, o, t = m.C[k, p].copy(), m.O[k, p].copy(), m.T[k, p]
        if vote and t == 0:  # silent: its wires mean nothing
            c[:], o[:] = m.draw(k, p, 2)
        flip = (lambda t: t) if side == 0 else swap
        whole = False
        move = {'given': 'column', 'window': 'one', 'free': 'one', 'mirror': 'one'}.get(way) or str(r.choice(['column', 'one', 'join'], p=[.8, .1, .1] if m.base else [.5, .25, .25]))
        use = live[d + k * P:d + (k + 1) * P]
        ps = np.array([p]) if move != 'column' else np.arange(P) if way == 'given' else np.flatnonzero(use)
        if move == 'column' and not births:  # only the places that have this gate now, or one place if it is silent
            ps = np.array([p]) if vote and t == 0 else ps[(m.T[k, ps] == t) & (m.C[k, ps] == m.C[k, p]).all(1) & (m.O[k, ps] == m.O[k, p]).all(1)]
        turn = np.ones(len(ps), int)
        if way == 'mirror':
            ps, turn = np.array([p, P - 1 - p]), np.array([1, -1])
        qs = q[:len(ps)]
        effects(d + k * P + ps, d, at, A, B, T, V, live, votes, prob, y, np.float32(SCALES[m.s]), D, moved, queue, shift, qs)
        np.nan_to_num(qs, copy=False, posinf=1e4, neginf=-1e4)  # with sharp votes a flip can cost more than a number holds

        if move == 'join':
            alike = (m.T[k] == t) & (m.C[k] == m.C[k, p]).all(1) & (m.O[k] == m.O[k, p]).all(1)
            of = np.flatnonzero(use & (m.T[k] != 0) & ~alike)
            _, i = np.unique(np.concatenate([m.C[k, of], m.O[k, of], m.T[k, of, None]], 1), axis=0, return_index=True)
            of, gains = of[i], np.empty((1, 1, 4), np.float32)
            est = np.empty(len(of))
            for i, x in enumerate(of):
                a, b = (m.rows(m.C[k, x, j], m.O[k, x, j], ps) for j in range(2))
                each_place(V, a[None], b, qs, gains)
                est[i] = gains[0, 0] @ TABLES[:, m.T[k, x]]
            est -= (qs[0] * V[d + g]).sum()
            for i in np.argsort(-est)[:tries]:
                if est[i] > -price * 2 * LN16 and attempt(k, ps, (m.C[k, of[i]].copy(), m.O[k, of[i]].copy(), m.T[k, of[i]]), move):
                    break
            continue

        cand = np.stack([np.concatenate([[x[side]], z]) for x, z in zip((c, o), m.draw(k, p, wires))])
        rows = m.rows(cand[0][:, None], cand[1][:, None] * turn, ps[None])
        F = np.empty((len(ps), wires + 1, 4), np.float32)
        each_place(V, rows, m.rows(c[1 - side], o[1 - side] * turn, ps), qs, F)
        gain = F @ TABLES - (qs * V[d + k * P + ps]).sum(1)[:, None, None]  # (places, wires, tables), against what is there
        cost = price * (LN16 + word(k, cand)[:, None] * (KIND & 1) + word(k, np.array([[c[1 - side]], [o[1 - side]]])) * (KIND >> 1))
        if vote:
            cost[:, 0] = 0
        if way == 'copies' and move == 'column':
            cost[0, flip(t)] *= t == 0  # it is there already
            state, _, back, flags = m.counts
            f = -np.log((flags[int(vote)] + .5) / (flags[int(vote)].sum() + 1.5))
            copy = price * max(0, f[2] - f[0] * vote - np.log((back.max() + .5) / (back.sum() + len(back) / 2)))
            alike = (m.T[k, ps] == t) & (m.C[k, ps] == m.C[k, p]).all(1) & (m.O[k, ps] == m.O[k, p]).all(1)
            more = np.where(state[k, ps] == 0, copy, 0)
            net = gain - more[:, None, None]
            net[alike, 0, flip(t)] = 0
            whole = m.whole and r.random() < (.8 if m.base else .5)  # all places of the present gate change together, also those where it does not pay
            if whole:
                ps, qs, net, gain = ps[alike], qs[alike], net[alike], gain[alike]
                cost[0, flip(t)] = 0
                if m.base:
                    cost = cost * (alike.sum() < use.sum())  # the gate of the whole slot costs nothing
                value = gain.sum(0) - cost
            else:
                value = np.maximum(net, 0).sum(0) - cost
        else:
            net, value = gain, gain.sum(0) - cost
        if vote and t == 0:
            value[:, 0] = -np.inf
        value[0, flip(t)] = -np.inf if way != 'copies' or move != 'column' or whole else value[0, flip(t)]
        best = value.argmax(1)
        order = np.argsort(-value[np.arange(len(best)), best])[:tries]
        slack = price * 2 * LN16  # the length of the present gate falls away, which `value` does not see
        for i in order:
            u = best[i]
            if value[i, u] < (1e-3 if not price else -slack if move == 'one' or way == 'given' or whole else 0):
                break
            some = ps
            if move == 'column' and way == 'copies' and not whole:
                some = ps[net[:, i, u] > 0]
            new_c, new_o = c.copy(), o.copy()
            new_c[side], new_o[side] = cand[0][i], cand[1][i]
            done = len(some) == 0
            while not done and len(some):
                done = attempt(k, some, (new_c, new_o[:, None] * turn if way == 'mirror' else new_o, flip(u)), move)
                if done or way != 'copies' or whole or len(some) == 1:
                    break
                margin = net[np.searchsorted(ps, some), i, u]
                some = np.sort(some[np.argsort(-margin)[:len(some) // 2]])
            if done and len(some):
                break
    m.live, m.loss, m.nats = live, loss, nats
    return m


def prepare(examples, data, bits, shuffled=False, pool=0, held=0):
    """Bits (channels, examples, places) and classes, to learn and to test. Shuffled: the 40 places in one fixed random order"""
    from input_bits import curves, encode
    x, y, xt, yt = curves(examples, data, pool)
    X, Xt = (z[0] for z in encode(f'levels:{bits}', x, (x, xt)))
    if shuffled:
        order = np.random.default_rng(0).permutation(P)
        X, Xt = X[:, :, order], Xt[:, :, order]
    return X, y, Xt, yt


def report(m, X, y, Xt, yt):
    use = m.live[m.d:].reshape(m.K, P)
    real = use & (KIND[m.T] > 0)
    full, short = m.length(m.live, False), m.length(m.live, True)
    dist = []
    for k, p in zip(*np.nonzero(real)):  # wires at all places, those that leave the curve not counted
        dist += [m.O[k, p, i] for i in range(2) if KIND[m.T[k, p]] >> i & 1 and 0 <= p + m.O[k, p, i] < P]
    places = []
    for k in range(m.K):  # distinct gates, and at how many places each is
        ps = np.flatnonzero(real[k])
        if len(ps):
            x = np.concatenate([m.C[k, ps] * (KIND[m.T[k, ps]][:, None] >> [0, 1] & 1), m.O[k, ps] * (KIND[m.T[k, ps]][:, None] >> [0, 1] & 1), m.T[k, ps, None]], 1)
            places += list(np.unique(x, axis=0, return_counts=True)[1])
    dist, places = np.abs(np.array(dist, int)), np.array(places, int)
    wrong = [100 * (m.run(x)[1].argmax(0) != z).mean() for x, z in ((X, y), (Xt, yt))]
    near = [100 * np.mean(dist <= w) if len(dist) else 0 for w in (0, 2, 5, 7, 10)]
    held = np.array([(places >= n).sum() for n in (1, 2, 5, 10, 20, 40)])
    print(f'test {wrong[1]:.2f}% train {wrong[0]:.2f}% | loss {m.loss:.0f} + length {short:.0f} (without copies {full:.0f}) = {m.loss + short:.0f}, by chance {len(y) * np.log(m.J):.0f} | '
          f'gates at work {real.sum()} per layer {[int(real[m.layer == l].sum()) for l in range(1, m.L + 1)]}, distinct {len(places)}, used at >= 1 2 5 10 20 40 places: {" ".join(map(str, held))} | '
          f'wires with distance <= 0 2 5 7 10: {" ".join(f"{x:.0f}" for x in near)}% | sharpness {SCALES[m.s]:.2f} | kept {m.kept} of {m.steps + 1} steps', flush=True)


def departures(m):
    use, out = m.live[m.d:].reshape(m.K, P), np.zeros(P, int)
    for k in np.flatnonzero(use.any(1)):
        ps = np.flatnonzero(use[k])
        q = KIND[m.T[k, ps]][:, None] >> [0, 1] & 1
        _, of, n = np.unique(np.concatenate([m.C[k, ps] * q, m.O[k, ps] * q, m.T[k, ps, None]], 1), axis=0, return_inverse=True, return_counts=True)
        out[ps] += of.ravel() != n.argmax()
    return out


def slow_votes(m, X):
    """The votes by the definition, one gate and example at a time"""
    out = np.zeros((m.J, X.shape[1]), int)
    for e in range(X.shape[1]):
        v = {(c, p): X[c, e, p] for c in range(m.bits) for p in range(P)}
        for k in range(m.K):
            for p in range(P):
                a, b = (v.get((m.C[k, p, i], p + m.O[k, p, i]), 0) for i in range(2))
                v[m.bits + k, p] = m.T[k, p] >> (a + 2 * b) & 1
                if k >= m.votes_from:
                    out[(k - m.votes_from) // m.votes, e] += 2 * int(v[m.bits + k, p]) - 1
    return out


def slow_length(m, live, copies):
    """The length, sending one symbol after the other"""
    seen = {}
    def send(code, symbol, n):
        h = seen.setdefault(code, {})
        prob = (h.get(symbol, 0) + .5) / (sum(h.values()) + n / 2)
        h[symbol] = h.get(symbol, 0) + 1
        return -math.log(prob)
    out, use = 0., live[m.d:].reshape(m.K, P)
    for k in range(m.K):
        vote, l, had, first = k >= m.votes_from, m.layer[k], [], m.base
        for p in range(P):
            if not use[k, p]:
                continue
            t, q = m.T[k, p], KIND[m.T[k, p]]
            kinds = 1 + vote + copies
            if vote and t == 0:
                out += send(('kind', vote), 'silent', kinds)
                continue
            me = (t, *((m.C[k, p, i], m.O[k, p, i]) for i in range(2) if q >> i & 1))
            r = [x for x, z in had if z == me]
            had.append((p, me))
            if copies and r:
                out += send(('kind', vote), 'copy', kinds) + send('back', p - r[-1], P - 1)
                continue
            if first:
                first = False
                continue
            out += (send(('kind', vote), 'full', kinds)) + math.log(16)
            for c, o in me[1:]:
                s = max(s for s in range(l) if c >= m.start[s])
                out += math.log(l * m.size[s]) + (math.log(2 * P - 1) if m.flat else send('distance', o, 2 * P - 1))
    return out


def check():
    rng = np.random.default_rng(0)
    X, y = rng.integers(0, 2, (3, 60, P)).astype(np.uint8), rng.integers(0, 4, 60)
    for way, price in (('given', 0), ('given', .05), ('window', 0), ('window', .05), ('free', 0), ('free', .05), ('mirror', 0), ('copies', .05), ('copies', 1), ('alone', .05), ('flat', .05), ('flat', 1), ('whole', .05), ('heat', .05), ('base', .05), ('base', 1)):
        births, flat, base, whole, heat, way = way != 'alone', way == 'flat', way == 'base', way in ('whole', 'heat'), float(way == 'heat'), 'copies' if way in ('alone', 'flat', 'whole', 'heat', 'base') else way
        m, last, seen = Circuit(3, [5, 4], 2, 4, np.random.default_rng(1), way, price, 3, flat, whole, base), [np.inf], []
        def watch(m, V, S, live, loss, nats):
            assert heat or loss + nats <= last[0] + (2e-3 if price else 1) * 1.01, (loss + nats, last)
            last[0] = loss + nats
            if m.steps % 40:
                return
            code = m.unroll()
            v, s = m.run(X)
            assert (v == V).all() and (s == S).all() and (live == m.alive(*code)).all()
            assert abs(softmax(s.astype(np.int64), y, np.float32(SCALES[m.s]), np.zeros((4, 60), np.float32)) - loss) < 1e-2
            for copies in (False, True):
                assert abs(m.length(live, copies) - slow_length(m, live, copies)) < 1e-6
            assert not price or abs(price * m.length(live) - nats) < 1e-6
            seen.append(live[m.d:].sum())
            use = live[m.d:].reshape(m.K, P)
            if way == 'given':
                assert (m.C == m.C[:, :1]).all() and (m.O == m.O[:, :1]).all() and (m.T == m.T[:, :1]).all()
            if way == 'mirror':
                assert (m.C == m.C[:, ::-1]).all() and (m.O == -m.O[:, ::-1]).all() and (m.T == m.T[:, ::-1]).all()
            if way in ('given', 'window'):
                assert (np.abs(m.O) <= 3).all()
            if way != 'given':
                read = use[:, :, None] & (KIND[m.T][:, :, None] >> [0, 1] & 1 > 0)
                assert way == 'copies' or ((np.arange(P)[:, None] + m.O >= 0) & (np.arange(P)[:, None] + m.O < P))[read].all()
        learn(m, X, y, 1200, wires=20, watch=watch, awake=base, births=births, heat=heat)
        assert (slow_votes(m, X) == m.run(X)[1]).all()
        print(f'{way}{"" if births else " alone"}{" flat" if flat else ""}{" whole" if whole else ""}{" heat" if heat else ""}{" base" if base else ""}, price {price}: signals, votes, loss and length are right on the way; loss {m.loss:.1f} of {60 * np.log(4):.1f}, kept {m.kept}')

    # a planted convolution: class 1 if somewhere bit 0 is on and bit 1 two places on, class 0 if not. Is it found as one gate?
    for shuffled in (False, True):
        X = (rng.random((2, 3000, P)) < .12).astype(np.uint8)
        y = (X[0, :, :-2] & X[1, :, 2:]).any(1).astype(np.int64)
        if shuffled:
            X = X[:, :, rng.permutation(P)]
        m = learn(Circuit(2, [4], 1, 2, np.random.default_rng(2), 'copies', 1.), X, y, 1500)
        print('planted' + (', shuffled:' if shuffled else ':'), end=' ')
        report(m, X, y, X, y)
        if not shuffled:
            k, n = max(((k, int(((m.T[k] != 0) & m.live[m.d:].reshape(m.K, P)[k]).sum())) for k in range(m.votes_from, m.K)), key=lambda z: z[1])
            assert n >= 30, 'the planted gate is used at most places'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--way', choices=['given', 'window', 'free', 'copies', 'mirror'], default='copies')
    p.add_argument('--price', type=float, default=1.)
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--bits', type=int, default=8, help='thresholds per place')
    p.add_argument('--layers', type=int, nargs='*', default=[128, 128], help='slots per place')
    p.add_argument('--votes', type=int, default=12, help='per class and place')
    p.add_argument('--window', type=int, default=7, help='largest distance, only for given and window')
    p.add_argument('--shuffled', action='store_true')
    p.add_argument('--wires', type=int, default=128)
    p.add_argument('--steps', type=int, default=0)
    p.add_argument('--seconds', type=float, default=600, help='processor time, if --steps is 0')
    p.add_argument('--sharp', type=float, default=0., help='0: fitted')
    p.add_argument('--awake', action='store_true', help='votes start as random gates, not silent')
    p.add_argument('--alone', action='store_true', help='control: a new gate is stated at one place, copies only come one by one (join)')
    p.add_argument('--flat', action='store_true', help='all distances cost the same: nothing favours near wires, only copies')
    p.add_argument('--whole', action='store_true', help='move column also changes a gate at all its places at once, as with given sharing')
    p.add_argument('--base', action='store_true', help='copies: begin with one gate at all places in every slot, which costs nothing; departures pay')
    p.add_argument('--heat', type=float, default=0., help='accept a rise of the total with probability exp(-rise / heat)')
    p.add_argument('--start', help='go on from the circuit in this file')
    p.add_argument('--save')
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    if a.mode == 'check':
        check()
        raise SystemExit
    X, y, Xt, yt = prepare(a.examples, a.data, a.bits, a.shuffled)
    m = Circuit(a.bits, a.layers, a.votes, 10, np.random.default_rng(a.seed), a.way, a.price, a.window, a.flat, a.whole, a.base)
    if a.start:
        with np.load(a.start) as f:
            m.C[:], m.O[:], m.T[:], m.s = f['C'], f['O'], f['T'], int(f['s'])
    learn(m, X, y, a.steps, a.seconds if not a.steps else 0, a.wires, sharp=a.sharp, awake=a.awake, births=not a.alone, heat=a.heat)
    if a.base:  # at which places gates depart from the one that most places of the slot have
        print('gates at work that depart, by place:', ' '.join(map(str, departures(m))))
    if a.save:
        np.savez(a.save, C=m.C, O=m.O, T=m.T, s=m.s, live=m.live, trace=np.array(m.trace))
    report(m, X, y, Xt, yt)
    tenths = [z.mean(0) for z in np.array_split(np.array(m.trace), 10) if len(z)]
    print('mean loss + length in each tenth of the steps:', ' '.join(f'{x:.0f}+{z:.0f}' for x, z in tenths))
