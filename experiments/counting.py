"""
Shared layers of counting gates: a gate is on if at least t of its k wires are on. Wires can be inverted, and a
wire that is used twice counts twice, so this is a neuron with small whole weights. All of it is Boolean.

The descent is that of stacked.py. The effect of flipping one copy of a gate is exact: the change of every count
above it is followed up to the votes. Replacing wire i by wire j changes the count by x_j - x_i, so the output
can only change where the count is next to the threshold. The score of every such swap, with the threshold moved by
-1, 0 or 1, is therefore a sum over those cases, again exact and for all pairs (i, j) at once.

One input channel is constant. Swapping it in drops a wire, or moves the threshold if inverted.

Free comparators (--round 6 --free 32:7): the numbers become whole numbers of 6 bits, and a gate that looks for a new
wire also draws 32 fresh comparisons, each of numbers at most 7 places apart. One histogram of the effects per
comparison, split by the values of the gate's own wires, has the exact gain of every threshold, for every wire it could
replace, plain or inverted, with the gate's threshold moved by -1, 0 or 1. 0 draws: try all comparisons that fit.
A comparator is an input channel like the prepared ones, so gates share it at any offset; equal ones are one channel.
All its numbers lie in the window of the gate, or with --beyond only the first one, as with the prepared encodings.
  one   x_i >= t          pair  x_j - x_i >= t (i < j)      bend  x_i + x_j - 2 x_k >= t
  sum   x_i + x_j + x_k >= t                                slope sum of 2 or 3 numbers minus that of the 2 or 3 before
  place the window begins at place t of the curve or later. All t are tried whenever a gate looks for a new wire, from
        the effects summed per position. A circuit that is shared everywhere can so differ between regions by its wiring.
        --place-price: each such wire costs this many nats of the loss of all examples. --place-test: a gate only gets
        one more if that also beats no change and the best other change on a second batch, not used for the choice.
        place20 (a yardstick): only thresholds that a bit "place >= 20" gives when it is read somewhere in the window

With --round 6 and a bank of whole and pairs (input_bits.py) everything is integer arithmetic, and the size is also
given in two-input gates for one position of the votes: every counting gate is built from the cheapest of a few
constructions (adders, or one wire after the other), inversions are free and equal parts are built once.

With the environment variable KEEP_STATE=FOLDER an unfinished run of `learn` is saved every few minutes, and the same
command continues it, with exactly the result of an uninterrupted run (see Kept).

  python counting.py check
  python counting.py learn --data 7 --single --wires 4 --layers 512:8:1 --votes 32 --round 6 --encoding none --free 32:7
  python counting.py learn --layers 128:8:1 128:5:2 128:5:2 --votes 16 --wires 16 --data 7
  python counting.py learn --single --wires 4 --layers 512:8:1 --votes 32 --round 6 --encoding whole:4+pairs:2:1,2,3,4 --held 2000
"""
import argparse
import contextlib
import hashlib
import io
import os
import pickle
import sys
import tempfile
import time

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

from input_bits import LENGTH, Net, State, bank_units, encode
from input_bits import load as load_curves
from shared_scaling import softmax
from stacked import Stack


@njit(parallel=True, cache=True)
def forward(d, at, W, N, t, V, U, votes, S, first=1):
    """W, N (gates, k): wires and whether they are inverted. Fills outputs V, counts U and class counts S from layer `first` on"""
    for l in range(first, len(at) - 1):
        for g in prange(at[l], at[l + 1]):
            u = U[g - d]
            u[:] = 0
            for i in range(W.shape[1]):
                x, n = V[W[g - d, i]], np.uint8(N[g - d, i])
                for e in range(len(u)):
                    u[e] = np.int8(u[e] + np.int8(x[e] ^ n))
            for e in range(len(u)):
                V[g, e] = u[e] >= t[g - d]
    for j in prange(len(S)):
        S[j] = 0
        for g in range(at[-2] + j * votes, at[-2] + (j + 1) * votes):
            for e in range(V.shape[1]):
                S[j, e] += 2 * np.int16(V[g, e]) - 1


@njit(cache=True)
def readers(d, W, N, n):
    """Who reads each signal, with +1 or -1 for an inverted wire"""
    start = np.zeros(n + 1, np.int64)
    for g in range(len(W)):
        for i in range(W.shape[1]):
            start[W[g, i] + 1] += 1
    start = np.cumsum(start)
    fill, who, sign = start.copy(), np.zeros(start[-1], np.int64), np.zeros(start[-1], np.int8)
    for g in range(len(W)):
        for i in range(W.shape[1]):
            s = W[g, i]
            who[fill[s]], sign[fill[s]] = d + g, 1 - 2 * N[g, i]
            fill[s] += 1
    return start, who, sign


@njit(cache=True)
def add(x, y, sign):
    if sign > 0:
        for e in range(len(x)):
            x[e] = np.int8(x[e] + y[e])
    else:
        for e in range(len(x)):
            x[e] = np.int8(x[e] - y[e])


@njit(parallel=True, cache=True, fastmath=True)
def effects(copies, d, at, t, V, U, start, who, sign, votes, prob, y, scale, H, M, seen, queue, shift, q):
    """q[i, e]: loss with output 0 minus loss with output 1, by flipping copies[i] in example e for real"""
    J, E, m, last = len(prob), V.shape[1], 2 * votes, at[-2]
    G = np.exp(np.arange(-m, m + 1).astype(np.float32) * scale) - 1
    for i in prange(len(copies)):
        n, g = get_thread_id(), copies[i]
        change, more, new, que, sh = H[n], M[n], seen[n], queue[n], shift[n]
        touched, fill = np.zeros(J, np.bool_), np.zeros(len(at), np.int64)
        sh[:] = 0
        layer = np.searchsorted(at, g, side='right') - 1
        que[at[layer]], fill[layer] = g, 1
        for l in range(layer, len(at) - 1):
            for a in range(fill[l]):
                k = que[at[l] + a]
                h, v, some = change[k], V[k], np.uint8(0)
                if k == g:
                    for e in range(E):
                        h[e] = 1 - 2 * np.int8(v[e])
                    some = np.uint8(1)
                else:
                    u, w, s = U[k - d], more[k], t[k - d]
                    for e in range(E):
                        h[e] = np.int8(np.int8(np.int8(u[e] + w[e]) >= s) - np.int8(v[e]))
                        some |= np.uint8(h[e])
                    new[k] = 0
                if some:
                    if k >= last:
                        j = (k - last) // votes
                        touched[j] = True
                        for e in range(E):
                            sh[j, e] += 2 * np.int16(h[e])
                    for b in range(start[k], start[k + 1]):
                        r = who[b]
                        if not new[r]:
                            new[r] = 1
                            more[r] = 0
                            f = np.searchsorted(at, r, side='right') - 1
                            que[at[f] + fill[f]] = r
                            fill[f] += 1
                        add(more[r], h, sign[b])
        r, gold = q[i], np.zeros(E, np.float32)
        r[:] = 0
        for j in range(J):
            if touched[j]:
                for e in range(E):
                    r[e] += prob[j, e] * G[sh[j, e] + m]
                    if y[e] == j:
                        gold[e] = scale * np.float32(sh[j, e])
        for e in range(E):
            r[e] = np.log1p(r[e]) - gold[e]
            if not V[g, e]:
                r[e] = -r[e]


def swaps(I, J, u, t, q):
    """
    Gain of replacing wire i by wire j (k, 2 candidates, 3 thresholds): the candidates first plain, then inverted,
    the threshold moved by -1, 0, 1. I, J: values of the wires (wires, cases), u: the counts.
    """
    out = np.zeros((len(I), 2 * len(J), 3), np.float32)
    for m in (-2, -1, 0, 1):
        c = np.flatnonzero(u == t + m)
        w = q[c]
        a, b = I[:, c].astype(np.float32), J[:, c].astype(np.float32)
        both, i1, j1, all_ = (a * w) @ b.T, (a @ w)[:, None], (b @ w)[None], w.sum()
        for part, up, down in ((slice(0, len(J)), j1 - both, i1 - both), (slice(len(J), None), all_ - i1 - j1 + both, both)):
            same = all_ - up - down  # up: the count rises by one, down: it falls by one
            for z, dt in enumerate((-1, 0, 1)):
                was = m >= 0
                for change, total in ((1, up), (0, same), (-1, down)):
                    now = m + change >= dt
                    if now != was:
                        out[:, part, z] += total if now else -total
    return out


FORMS = {'one': [1], 'pair': [-1, 1], 'bend': [1, 1, -2], 'sum': [1, 1, 1], 'slope': None}
MOST = 6  # numbers in a comparator


@njit(cache=True)
def comparator(x, places, w, n, shift, lim, v):
    """v = sum of w times the rows `places` + shift of x (places, examples). -lim, never reached, if it doesn't fit on the curve"""
    v[:] = 0
    for j in range(n):
        if places[j] + shift >= len(x):
            v[:] = -lim
            return
    for j in range(n):
        a, r = np.int16(w[j]), x[places[j] + shift]
        for e in range(len(v)):
            v[e] = np.int16(v[e] + a * r[e])


@njit(cache=True)
def fill(x, slots, first, places, w, n, lim, theta, V):
    """The bits of these comparators at all places of the curve"""
    v = np.zeros(x.shape[1], np.int16)
    for s in slots:
        for p in range(len(x)):
            if n[s] == 0:  # it only looks at the place
                V[(first + s) * len(x) + p] = p >= theta[s]
                continue
            comparator(x, places[s], w[s], n[s], p, lim[s], v)
            row, t = V[(first + s) * len(x) + p], np.int16(theta[s])
            for e in range(len(v)):
                row[e] = v[e] >= t


@njit(cache=True)
def threshold(h, size, ones, k, t, zero, grid, low=1, high=1 << 30):
    """h[m, b]: sum of the effects where the wires have the values m and the new bit is on if its threshold is b. The best: gain, b, wire, inverted?, move of t + 1"""
    top, now = (-np.inf, 0, 0, 0, 0), 0.
    for m in range(1 << k):
        if ones[m] >= t:
            now += h[m, 0]
    for i in range(k):
        for z in range(3):
            need = t + z - 1
            sure, edge, some = 0., 0., np.zeros(size)
            for m in range(1 << k):
                rest = ones[m] - (m >> i & 1)
                if rest >= need:
                    sure += h[m, 0]
                elif rest == need - 1:  # here the new wire decides
                    edge += h[m, 0]
                    for b in range(size):
                        some[b] += h[m, b]
            for b in range(low, min(size, high + 1)):
                if (b - zero) % grid == 0:
                    for turned, gain in ((0, sure + some[b] - now), (1, sure + edge - some[b] - now)):
                        if gain > top[0]:
                            top = (gain, b, i, turned, z)
    return top


@njit(cache=True)
def fresh(x, places, w, n, lim, R, pattern, k, t, q, grid):
    """
    The best comparator for a gate: gain, which of the draws, its threshold, the wire it replaces, inverted?, move of
    the gate's threshold - 1. pattern (copies, examples): the values of the gate's k wires as a number.
    """
    P, E = q.shape
    v, h = np.zeros(E, np.int16), np.zeros((1 << k, 2 * lim.max()))
    ones = np.array([sum([m >> i & 1 for i in range(k)]) for m in range(1 << k)])
    top = (-np.inf, 0, 0, 0, 0, 0)
    for u in range(len(places)):
        L = lim[u]
        h[:, :2 * L] = 0
        for p in range(P):
            comparator(x, places[u], w[u], n[u], R * p, L, v)
            for e in range(E):
                h[pattern[p, e], v[e] + L] += q[p, e]
        for m in range(1 << k):  # now the sum over all cases that reach the threshold
            for b in range(2 * L - 2, -1, -1):
                h[m, b] += h[m, b + 1]
        gain, b, i, turned, z = threshold(h, 2 * L, ones, k, t, L, grid)
        if gain > top[0]:
            top = (gain, u, b - L, i, turned, z)
    return top


@njit(cache=True)
def fresh_place(pattern, k, t, q, low, high):
    """As fresh, for the bits "position >= b" with low <= b <= high"""
    P, E = q.shape
    h = np.zeros((1 << k, P))
    ones = np.array([sum([m >> i & 1 for i in range(k)]) for m in range(1 << k)])
    for p in range(P):
        for e in range(E):
            h[pattern[p, e], p] += q[p, e]
    for m in range(1 << k):
        for b in range(P - 2, -1, -1):
            h[m, b] += h[m, b + 1]
    return threshold(h, P, ones, k, t, 0, 1, low, high)


class Comparators:
    """Input channels `first` and after: comparisons of whole numbers that the gates choose. x (examples, places)"""

    def __init__(self, x, first, slots, spec, forms, change, beyond, rng, start=256, grid=1, price=0., test=False):
        self.price, self.test, self.audit = price, test, None  # of wires that ask for the place
        self.x, self.top = np.ascontiguousarray(x.astype(np.int16).T), 1 << int(np.ceil(np.log2(x.max() + 1)))
        self.place = next((int(f[5:] or -1) for f in forms if f.startswith('place')), 0)  # -1: all thresholds, 0: none
        forms = [f for f in forms if not f.startswith('place')]
        self.first, self.slots, self.forms, self.change, self.beyond, self.rng, self.grid = first, slots, forms, change, beyond, rng, grid
        self.draws, self.width = (int(v) for v in spec.split(':'))
        self.places, self.w = np.zeros((slots, MOST), np.int64), np.zeros((slots, MOST), np.int64)
        self.n, self.lim, self.theta, self.span = (np.zeros(slots, np.int64) for _ in range(4))
        self.where, self.name, self.found = {}, [None] * slots, 0
        while len(self.where) < min(start, slots):  # thresholds at values of random curves
            at, w = self.shape()
            v = np.zeros(self.x.shape[1], np.int16)
            comparator(self.x, *self.pad(at, w)[:3], rng.integers(0, len(self.x) - at.max()), self.limit(w), v)
            theta = int(rng.choice(v)) // grid * grid
            if (tuple(at), tuple(w), theta) not in self.where:
                self.put(len(self.where), at, w, theta)

    def limit(self, w):
        return self.top * max(w[w > 0].sum(), -w[w < 0].sum())

    def pad(self, at, w):
        return np.pad(at, (0, MOST - len(at))), np.pad(w, (0, MOST - len(w))), len(at), self.limit(w)

    def shape(self, near=None):
        """Places of the numbers, the first is 0, and weights"""
        r = self.rng
        if near is not None:  # one number is moved a little
            n = self.n[near]
            at, w = self.places[near, :n].copy(), self.w[near, :n].copy()
            i = r.integers(n)
            at[i] += r.integers(-2, 3)
            if len(set(at)) == n and np.ptp(at) < self.width:
                return self.order(at, w)
        form = self.forms[r.integers(len(self.forms))]
        if form == 'slope':
            s = r.integers(2, 4)
            return np.arange(2 * s), np.repeat([-1, 1], s)
        w = np.array(FORMS[form])
        return self.order(r.choice(self.width, len(w), replace=False), w)

    def order(self, at, w):
        o = np.argsort(at)
        at, w = at[o] - at.min(), w[o]
        return at, -w if len(w) == 2 and w[0] > 0 else w  # x_i - x_j >= t is the inverse of x_j - x_i >= 1 - t

    def all(self):
        """Every one of the comparisons"""
        out = {}
        for form in self.forms:
            if form == 'slope':
                for n in (2, 3):
                    out[form, n] = np.arange(2 * n), np.repeat([-1, 1], n)
                continue
            for at in np.ndindex(*[self.width] * len(FORMS[form])):
                if len(set(at)) == len(at):
                    at, w = self.order(np.array(at), np.array(FORMS[form]))
                    out[tuple(at), tuple(w)] = at, w
        return list(out.values())

    def put(self, s, at, w, theta):
        self.where.pop(self.name[s], None)
        self.places[s], self.w[s], self.n[s], self.lim[s] = self.pad(at, w)
        self.theta[s], self.span[s], self.name[s] = theta, max(at, default=0), (tuple(at), tuple(w), theta)
        self.where[self.name[s]] = s

    def look(self, m):
        """The slots that the gates read, and those that are empty"""
        c = m.src[..., 1][(m.src[..., 0] == 0) & (m.src[..., 1] >= self.first)] - self.first
        read = np.zeros(self.slots, bool)
        read[c] = True
        self.used, self.empty = np.flatnonzero(read), list(np.flatnonzero(~read))

    def draw(self, m, l, n, inputs):
        """As Stack.draw, from the comparators in use only, where they fit into the window"""
        out = m.draw(l, n, inputs)
        i = np.flatnonzero(out[:, 0] == 0)
        c = self.rng.integers(0, self.first + len(self.used), len(i))
        own = c >= self.first
        c[own] = self.used[c[own] - self.first] + self.first
        room = np.full(len(i), m.W[l, 0])
        if not self.beyond:
            room[own] -= self.span[c[own] - self.first]
        out[i, 1], out[i, 2] = c, self.rng.integers(0, room)
        return out

    def best(self, m, l, pattern, t, q, x):
        """Gain and choice of the best fresh comparator for a gate of layer l"""
        W, r, some = m.W[l, 0], self.rng, []
        if self.draws:
            for _ in range(self.draws):
                near = self.used[r.integers(len(self.used))] if len(self.used) and r.random() < self.change else None
                near = None if near is not None and self.n[near] == 0 else near
                at, w = self.shape(near)
                room = W if self.beyond else W - at.max()
                if room > 0:
                    some.append((at, w, r.integers(room)))
        else:
            some = [(at, w, o) for at, w in self.all() for o in range(W if self.beyond else max(0, W - at.max()))]
        places, w, n, lim = zip(*[self.pad(at + o, w) for at, w, o in some])
        n, lim = np.array(n), np.array(lim)
        gain, u, theta, i, turned, z = fresh(x, np.array(places), np.array(w), n, lim, m.R[l, 0], pattern, m.k, t, q, self.grid)
        return gain, (*some[u][:2], theta), some[u][2], i, turned, z

    def best_place(self, m, l, pattern, t, q):
        """The same for the place of the window"""
        R = m.R[l, 0]
        low, high = (1, m.P[l]) if self.place < 0 else (max(1, -(-(self.place - m.W[l, 0] + 1) // R)), self.place // R)
        gain, b, i, turned, z = fresh_place(pattern, m.k, t, q, low, high)
        return gain, (np.zeros(0, int), np.zeros(0, int), b * R), 0, i, turned, z

    def slot(self, unit, V, x):
        """The channel of this comparator, a new one if there is none"""
        at, w, theta = unit
        s = self.where.get((tuple(at), tuple(w), theta))
        if s is None or s in self.empty:
            if s is None:
                if not self.empty:
                    return None
                s = self.empty[-1]
                self.put(s, at, w, theta)
                self.found += 1
            self.empty.remove(s)
            fill(x, np.array([s]), self.first, self.places, self.w, self.n, self.lim, self.theta, V)
        return self.first + s

    def votes(self, m, X, x, part=1000):
        """Class counts for the prepared bits X and the curves x (examples, places)"""
        self.look(m)
        return np.concatenate([m.run(np.concatenate([X[:, e:e + part], self.bits(x[e:e + part], self.used)])) for e in range(0, len(x), part)], 1)

    def bits(self, x, slots=None):
        """(slots, examples, places) for the curves x (examples, places)"""
        slots = np.arange(len(self.where)) if slots is None else slots
        V = np.zeros((self.slots * LENGTH, len(x)), np.uint8)
        fill(np.ascontiguousarray(x.astype(np.int16).T), slots, 0, self.places, self.w, self.n, self.lim, self.theta, V)
        return V.reshape(self.slots, LENGTH, len(x)).transpose(0, 2, 1)


def linear(net, places, w, t, bits):
    """sum of w times the numbers at these places >= t, from two-input gates (input_bits.Net)"""
    if len(places) == 1:
        return net.unit(places, None, t, bits)
    if len(places) == 2:
        return net.unit([places[int(np.argmax(w))], places[int(np.argmin(w))]], None, t, bits)
    sides = []
    for sign in (1, -1):
        numbers = []
        for p, a in zip(places, w):
            if a * sign > 0:  # weight 2 is a shift
                numbers.append([0] * (abs(a) - 1) + [net.wire(('x', int(p), b)) for b in range(bits)])
        total = numbers[0] if numbers else [0]
        for number in numbers[1:]:
            out, c = [], 0
            for b in range(max(len(total), len(number))):
                u, v = (z[b] if b < len(z) else 0 for z in (total, number))
                out.append(net.differ(net.differ(u, c), v))
                c = net.carry(u, c, v)
            total = out + [c]
        sides.append(total)
    n = max(max(len(z) for z in sides), int(abs(t)).bit_length()) + 1
    a, b = net.add(sides[0], max(0, -t), n), net.add(sides[1], max(0, t), n)
    c = 1
    for u, v in zip(a, b):
        c = net.carry(u, net.no(v), c)
    return c


class Counting(Stack):
    def __init__(self, channels, places, layers, votes, J, rng, k):
        super().__init__(channels, places, layers, votes, J, rng)
        n, self.k = len(self.layer), k
        self.src, self.N = np.zeros((n, k, 3), np.int64), rng.integers(0, 2, (n, k)).astype(np.int8)
        self.t = np.full(n, (k + 1) // 2, np.int8)

    def unroll(self):
        W = np.concatenate([np.stack([self.rows(self.layer[g], self.src[g])], 0)[0].T for g in range(len(self.layer))])
        copies = np.array(self.P)[self.layer]
        return W, np.repeat(self.N, copies, 0), np.repeat(self.t, copies)

    def run(self, X, part=1000):
        out = []
        W, N, t = self.unroll()
        for e in range(0, X.shape[1], part):
            x = X[:, e:e + part]
            V, U, S = np.zeros((self.at[-1], x.shape[1]), np.uint8), np.zeros((self.at[-1] - self.d, x.shape[1]), np.int8), np.zeros((self.J, x.shape[1]), np.int16)
            V[:self.d] = x.transpose(0, 2, 1).reshape(self.d, -1)
            forward(self.d, self.at, W, N, t, V, U, self.votes, S)
            out.append(S)
        return np.concatenate(out, 1).astype(np.int64)


@njit(parallel=True, cache=True)
def renew(d, at, W, N, t, V, U, votes, S, new):
    """After changes of the gates that are marked in `new`: only they and what depends on them is computed again"""
    for l in range(1, len(at) - 1):
        last = l == len(at) - 2
        size = votes if last else 64
        for part in prange((at[l + 1] - at[l] + size - 1) // size):
            for g in range(at[l] + part * size, min(at[l + 1], at[l] + (part + 1) * size)):
                some = new[g]
                for i in range(W.shape[1]):
                    some |= new[W[g - d, i]]
                if not some:
                    continue
                u, v, most, differ = U[g - d], V[g], t[g - d], np.uint8(0)
                u[:] = 0
                for i in range(W.shape[1]):
                    x, n = V[W[g - d, i]], np.uint8(N[g - d, i])
                    for e in range(len(u)):
                        u[e] = np.int8(u[e] + np.int8(x[e] ^ n))
                if last:
                    s = S[part]
                    for e in range(len(u)):
                        s[e] += 2 * (np.int16(u[e] >= most) - np.int16(v[e]))
                for e in range(len(u)):
                    o = np.uint8(u[e] >= most)
                    differ |= o ^ v[e]
                    v[e] = o
                new[g] = differ != 0


@njit(parallel=True, cache=True, fastmath=True)
def losses(S, y, scale, out):
    """The cross entropy of every example"""
    for part in prange((len(y) + 255) // 256):
        a, b = part * 256, min(len(y), (part + 1) * 256)
        top, total = np.zeros(b - a, np.float32), np.zeros(b - a, np.float32)
        for j in range(len(S)):
            for e in range(b - a):
                top[e] = max(top[e], S[j, a + e]) if j else S[j, a + e]
        for j in range(len(S)):
            for e in range(b - a):
                total[e] += np.exp((S[j, a + e] - top[e]) * scale)
        for e in range(b - a):
            out[a + e] = np.log(total[e]) - (S[y[a + e], a + e] - top[e]) * scale


class Judge:
    """The circuit on the examples that decide about changes. After a change only what depends on it is computed again"""
    def __init__(self, m, X, y, E, free):
        self.m, self.X, self.y, self.free, self.all = m, X, y, free, E >= X.shape[1]
        self.E = min(E, X.shape[1])
        self.V, self.U, self.S = np.zeros((m.at[-1], self.E), np.uint8), np.zeros((m.at[-1] - m.d, self.E), np.int8), np.zeros((m.J, self.E), np.int16)
        self.now, self.then = np.zeros(self.E, np.float32), np.zeros(self.E, np.float32)

    def load(self, part, W, N, t):
        given = len(self.X) * self.X.shape[2]
        self.V[:given], self.z = self.X[:, part].transpose(0, 2, 1).reshape(given, self.E), self.y[part]
        if self.free:
            self.x = np.ascontiguousarray(self.free.x[:, part])
            self.fill(self.free.used)
        forward(self.m.d, self.m.at, W, N, t, self.V, self.U, self.m.votes, self.S)

    def fill(self, slots):
        f = self.free
        fill(self.x, np.asarray(slots, np.int64), f.first, f.places, f.w, f.n, f.lim, f.theta, self.V)

    def measure(self, scale):
        """The loss as it is, with which `gain` compares"""
        losses(self.S, self.z, scale, self.now)

    def renew(self, gates, W, N, t):
        new = np.zeros(self.m.at[-1], np.bool_)
        for g in gates:
            new[self.m.copies(g)] = True
        renew(self.m.d, self.m.at, W, N, t, self.V, self.U, self.m.votes, self.S, new)

    def gain(self, scale):
        """How much the loss has fallen since `measure`, and the standard error of that sum"""
        losses(self.S, self.z, scale, self.then)
        fall = self.now.astype(np.float64) - self.then
        return fall.sum(), fall.std() * len(fall) ** .5


class Kept(State):
    """
    An unfinished run of `learn` in a file. What the judge knows is not in it: it follows from the circuit and the order of
    the examples. also: lists that `watch` fills
    """
    own = 'places', 'w', 'n', 'lim', 'theta', 'span', 'where', 'name', 'found'  # of the comparators

    def __init__(self, path, every=240., also=()):
        super().__init__(path, every)
        self.also = also

    def save(self, step, m, free, other, order, now):
        if time.perf_counter() - self.last < self.every:
            return
        with open(self.path + '.new', 'wb') as f:
            pickle.dump(((step, order, now), (m.src, m.N, m.t, m.tests), {k: getattr(free, k) for k in self.own} if free else None,
                         [r.bit_generator.state for r in (m.rng, other)], self.also, self.seconds()), f)
        os.replace(self.path + '.new', self.path)
        self.last = time.perf_counter()

    def load(self, m, free, other):
        """Steps done, order of the examples and place in it, or None if there is nothing to continue"""
        if not os.path.exists(self.path):
            return None
        with open(self.path, 'rb') as f:
            at, (m.src[:], m.N[:], m.t[:], m.tests), own, states, also, self.before = pickle.load(f)
        if free:
            assert free.rng is m.rng
            vars(free).update(own)
            free.look(m)
        m.rng.bit_generator.state, other.bit_generator.state = states
        for new, old in zip(self.also, also):
            new[:] = old
        print('continues at step', at[0], file=sys.stderr, flush=True)
        return at


def learn(m, X, y, steps, pick=8, wires=64, batch=1000, inputs=.1, sharp0=.03, sharp=1., single=False, watch=None, free=None, judge=0, margin=0., tries=1, alone=False, probe=None, state=None, ramp=0):
    """
    X (channels, examples, places), the last channel constant 0. free: Comparators, the channels after those of X.
    batch: examples per step, or stages [(examples per step, steps), ...]
    judge: 0: a change is accepted on the batch that proposed it. Else on so many other examples, or on all if there are not more:
    then the circuit is kept on all examples, and the batches are parts of them. margin: the gain has to exceed so many standard errors.
    tries: the best candidates of every gate are judged, not only the first. alone: changes are not tried all together before.
    probe: a list, gets (step, changes, gain on the batch, gain on `judge` examples, its standard error, accepted), while the batch decides
    state: keeps an unfinished run in a file, to continue after an interruption, see Kept
    ramp: the sharpness rises as in a run of so many steps, and stays after them. 0: of all steps
    """
    rng, d, at, n = m.rng, m.d, m.at, get_num_threads()
    stages = [(batch, steps)] if np.isscalar(batch) else batch
    sizes = np.repeat([min(e, X.shape[1]) for e, _ in stages], [k for _, k in stages])
    steps, total, K, places, E = len(sizes), at[-1], m.k, X.shape[2], 0
    seen, queue = np.zeros((n, total), np.uint8), np.zeros((n, total), np.int64)
    zero, given = len(X) - 1, len(X) * places
    other, m.tests = np.random.default_rng(steps + sizes[0]), []

    def asks(src):
        """Which of these wires ask for the place"""
        own = (src[..., 0] == 0) & (src[..., 1] > zero)
        return own & (free.n[np.where(own, src[..., 1] - free.first, 0)] == 0)
    draw = m.draw if free is None else lambda *a: free.draw(m, *a)
    if free:
        assert free.beyond or max(free.width, 6 * ('slope' in free.forms)) <= m.W[1, 0], 'the comparators do not fit into the window'
        free.used, x = np.arange(len(free.where)), None
    for g, l in enumerate(m.layer):
        m.src[g] = draw(l, K, inputs)
    saved = state.load(m, free, other) if state else None
    W, N, t = m.unroll()
    done, order, now = saved or (0, np.zeros(0, np.int64), 0)
    jury = None
    m.jury = None
    if judge:
        assert not (free and free.test), 'the second batch of --place-test and the examples of --judge do the same'
        assert probe is None or not (free and free.price), 'the gains of the probe are without prices'
        jury = m.jury = Judge(m, X, y, judge, free)
        if jury.all:
            order = order if saved else rng.permutation(X.shape[1])  # stays
            jury.load(order, W, N, t)
        else:
            assert max(sizes) + judge <= X.shape[1]
    for step in range(done, steps):
        f = step / (ramp or steps)
        scale = np.float32(sharp0 * (sharp / sharp0) ** min(1., f / .8) / m.votes ** .5)
        if E != sizes[step]:
            E = sizes[step]
            V, U, S = np.zeros((total, E), np.uint8), np.zeros((total - d, E), np.int8), np.zeros((m.J, E), np.int16)
            H, M, shift, prob = np.zeros((n, total, E), np.int8), np.zeros((n, total, E), np.int8), np.zeros((n, m.J, E), np.int16), np.zeros((m.J, E), np.float32)
            cost = free.price * E / X.shape[1] if free else 0.  # of one wire that asks for the place, on a batch
            E2 = min(E, X.shape[1] - E) if free and free.test else 0
            V2, U2, S2, prob2 = np.zeros((total, E2), np.uint8), np.zeros((total - d, E2), np.int8), np.zeros((m.J, E2), np.int16), np.zeros((m.J, E2), np.float32)
            if free:
                free.V = V
        if free:
            free.look(m)
        if jury and jury.all:
            if now + E > X.shape[1]:
                now = rng.integers(min(E, X.shape[1] - E + 1))
            part = slice(now, now + E)
            V, U, S, z = jury.V[:, part], jury.U[:, part], jury.S[:, part].copy(), jury.z[part]  # only read, so no copies
            if probe is not None:  # here the batch has a life of its own
                V, U = V.copy(), U.copy()
            if free:
                x, free.part, free.V = np.ascontiguousarray(jury.x[:, part]), order[part], V
        else:
            if now + E + (judge if jury else 0) > len(order):
                order, now = rng.permutation(X.shape[1]), 0
            part = np.sort(order[now:now + E])
            V[:given], z = X[:, part].transpose(0, 2, 1).reshape(given, E), y[part]
            if free:
                x, free.part = np.ascontiguousarray(free.x[:, part]), part
                fill(x, free.used, free.first, free.places, free.w, free.n, free.lim, free.theta, V)
            forward(d, at, W, N, t, V, U, m.votes, S)
            if jury:
                jury.load(np.sort(order[now + E:now + E + judge]), W, N, t)
                now += judge
        now += E
        before = softmax(S.astype(np.int64), z, scale, prob) + (cost * asks(m.src).sum() if cost else 0)
        start, who, sign = readers(d, W, N, total)
        plans, second = [], None

        def tested(plans):
            """Loss and price on the second batch: as it is, and after each of these changes of one gate"""
            nonlocal second
            if second is None:
                second = np.sort(other.choice(np.setdiff1d(np.arange(X.shape[1]), part, assume_unique=True), E2, replace=False))
                V2[:given] = X[:, second].transpose(0, 2, 1).reshape(given, E2)
            x2 = np.ascontiguousarray(free.x[:, second])
            now = np.unique([c - free.first for s, c, _ in np.concatenate([m.src.reshape(-1, 3), *[p[3][None] for p in plans]]) if s == 0 and c > zero])
            fill(x2, now, free.first, free.places, free.w, free.n, free.lim, free.theta, V2)
            out = []
            for plan in [None, *plans]:
                if plan:
                    _, g, i, wire, turned, a = plan
                    c = m.copies(g) - d
                    old, more = (W[c].copy(), N[c].copy(), t[c].copy()), int(asks(wire)) - int(asks(m.src[g, i]))
                    W[c, i], N[c, i], t[c] = m.rows(m.layer[g], wire[None])[0], turned, t[c] + np.int8(a)
                forward(d, at, W, N, t, V2, U2, m.votes, S2, m.layer[g] if plan else 1)
                out.append(softmax(S2.astype(np.int64), y[second], scale, prob2) + (cost * more if plan else 0))
                if plan:
                    W[c], N[c], t[c] = old
                    forward(d, at, W, N, t, V2, U2, m.votes, S2, m.layer[g])
            if free.audit:
                free.audit(second, scale, cost, plans, out)
            return out
        for g in rng.choice(len(m.t), pick, replace=False):
            l, copies = m.layer[g], m.copies(g)
            q = np.zeros((len(copies), E), np.float32)
            effects(copies, d, at, t, V, U, start, who, sign, m.votes, prob, z, scale, H, M, seen, queue, shift, q)
            cand = np.concatenate([[[0, zero, 0]], m.src[g], draw(l, wires, inputs)])  # constant, own wires, new ones
            I = V[m.rows(l, m.src[g])] ^ m.N[g].astype(np.uint8)[:, None, None]
            Q = swaps(I.reshape(K, -1), V[m.rows(l, cand)].reshape(len(cand), -1), U[copies - d].ravel(), int(m.t[g]), q.ravel())
            more = None
            if free and (cost or E2):  # how many wires that ask for the place each swap adds
                more = np.tile(asks(cand).astype(int), 2)[None] - asks(m.src[g])[:, None].astype(int)
                Q -= np.float32(cost) * more[:, :, None]

            def swap(Q):
                i, j, a = np.unravel_index(Q.argmax(), Q.shape)
                return Q[i, j, a], g, i, cand[j % len(cand)], j // len(cand), a - 1
            plan = swap(Q)
            several = [np.unravel_index(o, Q.shape) for o in np.argpartition(Q.ravel(), -tries)[-tries:] if Q.flat[o] > 0] if tries > 1 else []
            several = [(Q[i, j, a], g, i, cand[j % len(cand)], j // len(cand), a - 1) for i, j, a in several]
            rest = swap(np.where(more[:, :, None] > 0, -np.inf, Q)) if E2 else None  # the best without one more
            if free:
                pattern = (I.astype(np.int64) << np.arange(K)[:, None, None]).sum(0)

                def better(plan, way, price):
                    """The fresh comparator, if it gains more than this plan"""
                    gain, unit, o, i, turned, a = way
                    if gain - price > max(plan[0], 0):
                        s = free.slot(unit, V, x)
                        if s is not None:
                            return gain - price, g, i, np.array([0, s, o]), turned, a - 1
                    return plan
                first, best = plan, free.best(m, l, pattern, int(m.t[g]), q, x)
                place = free.best_place(m, l, pattern, int(m.t[g]), q) if free.place else None
                if place and place[0] - cost > best[0]:
                    plan = better(plan, place, cost)
                else:
                    plan = better(plan, best, 0)
                if plan is not first:
                    several.append(plan)
                if E2 and plan[0] > 0 and asks(plan[3]) and not asks(m.src[g, plan[2]]):
                    rest = better(rest, best, 0)
                    stay, new, *old = tested([plan, rest] if rest[0] > 0 else [plan])
                    m.tests.append(new < min(old + [stay]))
                    plan = plan if m.tests[-1] else rest
            if tries > 1:
                plans += sorted(several, key=lambda p: -p[0])[:tries]
            elif plan[0] > 0:
                plans.append(plan)
        plans.sort(key=lambda p: -p[0])

        def enter(some):
            """Makes these changes in m, returns what the gates were before"""
            old = [(g, m.src[g].copy(), m.N[g].copy(), m.t[g]) for _, g, *_ in some]
            for _, g, i, wire, turned, a in some:
                m.src[g, i], m.N[g, i] = wire, turned
                m.t[g] += a
            return old

        def change(some):
            """Loss with these changes made, and what the gates were before"""
            old = enter(some)
            return refresh([g for _, g, *_ in some]), old

        def back(old):
            for g, *o in old:
                m.src[g], m.N[g], m.t[g] = o
            return refresh([g for g, *_ in old])

        def unrolled(gates):
            for g in gates:
                c = m.copies(g) - d
                W[c], N[c], t[c] = m.rows(m.layer[g], m.src[g]).T, m.N[g], m.t[g]
            return gates

        def refresh(gates):
            unrolled(gates)
            forward(d, at, W, N, t, V, U, m.votes, S, min(m.layer[g] for g in gates))
            return softmax(S.astype(np.int64), z, scale, prob) + (cost * asks(m.src).sum() if cost else 0)

        def judged(some):
            """Makes these changes if the examples of the jury speak for them"""
            old = enter(some)
            gates = [g for g, *_ in old]
            jury.renew(unrolled(gates), W, N, t)
            gain, error = jury.gain(scale)
            if cost:  # as on the batch, but for the examples of the jury
                gain -= cost * jury.E / E * (int(asks(m.src[gates]).sum()) - int(asks(np.array([o[1] for o in old])).sum()))
            if gain + 1e-3 >= margin * error:
                jury.now, jury.then = jury.then, jury.now
                return True
            for g, *o in old:
                m.src[g], m.N[g], m.t[g] = o
            jury.renew(unrolled(gates), W, N, t)
            return False

        def probed(some, fall, good):
            """What a change that the batch has accepted or not is worth on the examples of the jury"""
            if probe is not None:
                jury.measure(scale)
                old = [] if good else enter(some)
                gates = [g for _, g, *_ in some]
                jury.renew(unrolled(gates), W, N, t)
                probe.append((step, len(some), fall, *jury.gain(scale), good))
                if not good:
                    for g, *o in old:
                        m.src[g], m.N[g], m.t[g] = o
                    jury.renew(unrolled(gates), W, N, t)
        kept, few = 0, plans
        if jury:
            fresh_ones = [w[1] - free.first for _, _, _, w, _, _ in plans if w[0] == 0 and w[1] >= free.first] if free else []
            if fresh_ones:
                jury.fill(fresh_ones)
        if jury and probe is None:
            jury.measure(scale)
            before, few, done = float(jury.now.sum()) * E / jury.E + (cost * asks(m.src).sum() if cost else 0), [], set()
            if tries == 1 and not alone and plans and judged(plans):
                kept = len(plans)
            else:
                for plan in plans:
                    if plan[1] not in done and judged([plan]):  # one change per gate, the others were meant for the old one
                        done.add(plan[1])
                        kept += 1
        while few:  # all together, then the better half, ...
            loss, old = change(few)
            if loss <= before + 1e-3:
                kept = len(few)
                probed(few, before - loss, True)
                break
            back(old)
            probed(few, before - loss, False)
            few = few[:len(few) // 2] if not single else []
        if single and not kept and (jury is None or probe is not None):  # together they overshoot: one after the other, each only if it helps
            for plan in plans:
                loss, old = change([plan])
                if loss <= before + 1e-3:
                    probed([plan], before - loss, True)
                    before, kept = loss, kept + 1
                else:
                    back(old)
                    probed([plan], before - loss, False)
        if watch:
            watch(step, before / E, kept)
        if state:
            state.save(step + 1, m, free, other, order, now)


def constant(X):
    return np.concatenate([X, np.zeros((1,) + X.shape[1:], X.dtype)])


def load(a, world=lambda z: z):
    """Bits (channels, examples, places) and classes as in stacked.py, but with --round, --held and --pool. Also the curves themselves. world: a change of all curves"""
    x, y, xt, yt = load_curves(a, world)
    if a.encoding == 'none':
        return np.zeros((0, *x.shape), np.uint8), y, np.zeros((0, *xt.shape), np.uint8), yt, x, xt
    X, Xt = (np.ascontiguousarray(np.concatenate([np.pad(g, ((0, 0), (0, 0), (0, LENGTH - g.shape[2]))) for g in gs])) for gs in encode(a.encoding, x, (x, xt)))
    return X, y, Xt, yt, x, xt


def one_by_one(n, wires, t):
    """At least t of the weighted wires, one wire after the other"""
    left = [sum(w for _, w in wires[i:]) for i in range(len(wires) + 1)]

    def rest(i, t):
        if t <= 0 or t > left[i]:
            return int(t <= 0)
        s, w = wires[i]
        return n.no(n.both(n.no(rest(i + 1, t)), n.no(n.both(s, rest(i + 1, t - w)))))
    return rest(0, t)


def with_adders(n, wires, t):
    """The weights of the wires that are on are added up as a binary number and compared with t"""
    columns, bits = [[] for _ in range(12)], []
    for s, w in wires:
        for k in range(8):
            if w >> k & 1:
                columns[k].append(s)
    for k in range(11):
        c = columns[k]
        while len(c) > 1:
            some = [c.pop(0) for _ in range(min(3, len(c)))] + [0]
            a, b, z = some[:3]
            c.append(n.differ(n.differ(a, b), z))
            columns[k + 1].append(n.carry(a, b, z))
        bits.append(c[0] if c else 0)
    if t <= 0 or t >= 2 ** 11:
        return int(t <= 0)
    c = 1
    for k, b in enumerate(bits):
        c = n.carry(b, n.no(t >> k & 1), c)
    return c


WAYS = {}  # the cheapest construction for weights and threshold


def at_least(n, signals, t):
    """A counting gate in the Net n: at least t of these signals are on. A signal that comes twice counts twice"""
    weight = {}
    for s in signals:
        if s == 1:
            t -= 1
        elif s != 0 and weight.get(-s, 0):  # one of a signal and its inverse is always on
            weight[-s] -= 1
            t -= 1
        elif s != 0:
            weight[s] = weight.get(s, 0) + 1
    wires = sorted(((s, w) for s, w in weight.items() if w), key=lambda v: -v[1])
    total, key = sum(w for _, w in wires), (tuple(w for _, w in wires), t)
    turned = [(n.no(s), w) for s, w in wires]  # not (at least total - t + 1 are off)
    ways = [lambda n, a, b: one_by_one(n, a, t), lambda n, a, b: with_adders(n, a, t),
            lambda n, a, b: n.no(one_by_one(n, b, total - t + 1)), lambda n, a, b: n.no(with_adders(n, b, total - t + 1))]
    if key not in WAYS:
        cost = []
        for way in ways:
            z = Net()
            own = [(z.wire(('x', i, 0)), w) for i, (_, w) in enumerate(wires)]
            cost.append(z.size([way(z, own, [(z.no(s), w) for s, w in own])]))
        WAYS[key] = int(np.argmin(cost))
    return ways[WAYS[key]](n, wires, turned)


def build(m, encoding, x, bits):
    """The Net for one position of the votes, its outputs (one per vote gate), and the comparisons that are used"""
    channels, n, made, used = [u for u in bank_units(encoding, x, 16) if u[0][-1] == 0], Net(), {}, {}
    assert len(channels) + 1 == m.width[0]

    def signal(l, c, p):
        if (l, c, p) not in made:
            if l == 0 and c == len(channels):
                return 0
            if l == 0:
                places, _, t = channels[c]
                made[l, c, p] = used[c, p] = n.unit([p + i for i in places], None, t, bits)
            else:
                g = m.first[l] + c
                made[l, c, p] = at_least(n, [n.no(v) if turned else v for v, turned in ((signal(s, k, p * m.R[l, s] + o), t) for (s, k, o), t in zip(m.src[g], m.N[g]))], int(m.t[g]))
        return made[l, c, p]
    return n, [signal(m.L, c, 0) for c in range(m.width[-1])], used


def size(m, encoding, x, bits):
    """Counting gates in use, two-input gates for them, comparisons in use, two-input gates for those"""
    n, out, used = build(m, encoding, x, bits)
    live, todo = set(), [(m.L, c, 0) for c in range(m.width[-1])]
    while todo:
        l, c, p = todo.pop()
        if l and (l, c) not in live:
            live.add((l, c))
            todo += [(int(s), int(k), 0) for s, k, _ in m.src[m.first[l] + c]]
    below = n.size(used.values())
    return len(live), n.size(out + list(used.values())) - below, len(used), below


def check():
    rng = np.random.default_rng(0)
    m = Counting(4, 11, [(6, 3, 2), (5, 1, 1), (6, 2, 1)], 2, 3, rng, 5)
    X, y = constant(rng.integers(0, 2, (3, 40, 11)).astype(np.uint8)), rng.integers(0, 3, 40)
    for g, l in enumerate(m.layer):
        m.src[g] = m.draw(l, 5, .3)
    m.t[:] = rng.integers(1, 5, len(m.t))

    def direct(e, forced=None):
        out = [X[:, e]]
        for l in range(1, m.L + 1):
            v = np.zeros((m.width[l], m.P[l]), int)
            for c in range(m.width[l]):
                g = m.first[l] + c
                for p in range(m.P[l]):
                    v[c, p] = sum(int(out[s][k, p * m.R[l, s] + o]) ^ int(m.N[g, i]) for i, (s, k, o) in enumerate(m.src[g])) >= m.t[g]
                    if forced and forced[:3] == (l, c, p):
                        v[c, p] = forced[3]
            out.append(v)
        return (2 * out[-1] - 1).reshape(3, -1).sum(1), out
    assert all((m.run(X)[:, e] == direct(e)[0]).all() for e in range(40))
    W, N, t = m.unroll()
    E, total, scale = 40, m.at[-1], np.float32(.4)
    V, U, S = np.zeros((total, E), np.uint8), np.zeros((total - m.d, E), np.int8), np.zeros((3, E), np.int16)
    V[:m.d] = X.transpose(0, 2, 1).reshape(m.d, E)
    forward(m.d, m.at, W, N, t, V, U, m.votes, S)
    prob, n = np.zeros((3, E), np.float32), get_num_threads()
    softmax(S.astype(np.int64), y, scale, prob)
    loss = lambda z, e: np.log(np.exp(scale * z).sum()) - scale * z[y[e]]
    space = np.zeros((n, total, E), np.int8), np.zeros((n, total, E), np.int8), np.zeros((n, total), np.uint8), np.zeros((n, total), np.int64), np.zeros((n, 3, E), np.int16)
    read, some, tried = readers(m.d, W, N, total), 0, 0
    for g in range(len(m.t)):
        l, copies = m.layer[g], m.copies(g)
        q = np.zeros((len(copies), E), np.float32)
        effects(copies, m.d, m.at, t, V, U, *read, m.votes, prob, y, scale, *space, q)
        for p in range(len(copies)):
            for e in range(0, E, 7):
                c = g - m.first[l]
                true = loss(direct(e, (l, c, p, 0))[0], e) - loss(direct(e, (l, c, p, 1))[0], e)
                assert abs(q[p, e] - true) < 1e-4, (g, p, e, q[p, e], true)
                some += abs(true) > 1e-6
        cand = np.concatenate([[[0, 3, 0]], m.draw(l, 4, .3)])
        I = V[m.rows(l, m.src[g])] ^ m.N[g].astype(np.uint8)[:, None, None]
        Q = swaps(I.reshape(5, -1), V[m.rows(l, cand)].reshape(5, -1), U[copies - m.d].ravel(), int(m.t[g]), q.ravel())
        J = V[m.rows(l, cand)]
        for i in range(5):
            for j in range(10):
                for a in range(3):
                    now = (I.sum(0, dtype=int) - I[i] + (J[j % 5] ^ (j // 5)) >= m.t[g] + a - 1).astype(int) - V[copies]
                    assert abs((now * q).sum() - Q[i, j, a]) < 1e-3, (g, i, j, a)
                    tried += 1
    print(f'circuit, effects of single copies ({some} that matter) and {tried} scores of swaps are right')
    m = Counting(4, 11, [(20, 3, 2), (20, 2, 1)], 8, 3, rng, 7)
    learn(m, X, y, 200, 3, 20)
    assert (m.run(X)[:, 7] == direct(7)[0]).all()
    print(f'learning: {100 * (m.run(X).argmax(0) != y).mean():.0f}% wrong on 40 random examples')
    # counting gates from two-input gates, for all values of 5 wires that may be equal, inverted or constant
    z, tried = np.stack([np.arange(32) >> i & 1 for i in range(5)], 1), 0
    for _ in range(3000):
        n, k = Net(), rng.integers(1, 9)
        s = [n.wire(('x', i, 0)) for i in range(5)] + [0, 1]
        pick, sign, t = rng.integers(0, 7, k), rng.integers(0, 2, k), int(rng.integers(-1, k + 2))
        o = at_least(n, [n.no(s[i]) if j else s[i] for i, j in zip(pick, sign)], t)
        v = np.full(32, o) if o in (0, 1) else n.values(z)[o] if o > 0 else 1 - n.values(z)[-o]
        assert (v == (sum(np.concatenate([z, z[:, :1] * 0, z[:, :1] * 0 + 1], 1)[:, i] ^ j for i, j in zip(pick, sign)) >= t)).all(), (pick, sign, t)
        tried += 1
    # a whole learned circuit from two-input gates that read the bits of the numbers
    a = argparse.Namespace(examples=300, pool=0, held=0, data=7, round=6, encoding='whole:8+pairs:8:1,3')
    X, y, _, _, x, _ = load(a)
    X = constant(X)
    m = Counting(len(X), LENGTH, [(40, 8, 1)], 4, 10, rng, 4)
    learn(m, X, y, None, 8, 20, [(80, 50), (300, 100)], single=True)
    W, N, t = m.unroll()
    V, U, S = np.zeros((m.at[-1], 300), np.uint8), np.zeros((m.at[-1] - m.d, 300), np.int8), np.zeros((10, 300), np.int16)
    V[:m.d] = X.transpose(0, 2, 1).reshape(m.d, -1)
    forward(m.d, m.at, W, N, t, V, U, m.votes, S)
    n, out, used = build(m, a.encoding, x, 6)
    for p in range(LENGTH - 10):  # all comparisons fit up to here
        v = n.values(x[:, p:p + 11].astype(int))
        for c, o in enumerate(out):
            assert (V[m.at[-2] + c * m.P[-1] + p] == (o if o in (0, 1) else v[o] if o > 0 else 1 - v[-o])).all()
    print(f'{tried} counting gates and a learned circuit are right when built from two-input gates; its size: %d counting gates = %d gates, %d comparisons = %d gates' % size(m, a.encoding, x, 6))
    check_free()
    check_judge()
    check_kept()


def check_free():
    rng = np.random.default_rng(1)
    E, curve = 60, rng.integers(0, 64, (60, LENGTH))
    y, tried = rng.integers(0, 3, E), 0
    X = constant(rng.integers(0, 2, (2, E, LENGTH)).astype(np.uint8))
    plain = lambda at, w, theta, o, c: all(o + p < LENGTH for p in at) and sum(int(v) * int(c[o + p]) for p, v in zip(at, w)) >= theta
    for beyond in (False, True):
        for forms, spec, k in ((['one', 'pair'], '6:7', 4), (['one', 'pair'], '0:5', 3), (list(FORMS), '6:7', 5)):
            free = Comparators(curve, len(X), 300, spec, forms, .5, beyond, rng, 40)
            m = Counting(len(X) + 300, LENGTH, [(12, 8, 1), (8, 3, 2)], 2, 3, rng, k)
            free.look(m)
            free.used = np.arange(40)
            B = free.bits(curve)
            for s in range(40):
                assert all(B[s, e, p] == plain(*free.name[s], p, curve[e]) for e in range(0, E, 9) for p in range(LENGTH))
            for g, l in enumerate(m.layer):
                m.src[g] = free.draw(m, l, k, .3)
                m.t[g] = rng.integers(1, k + 1)
                own = m.src[g][(m.src[g][:, 0] == 0) & (m.src[g][:, 1] >= len(X))]
                assert (own[:, 2] + (0 if beyond else free.span[own[:, 1] - len(X)]) < m.W[l, 0]).all()
            for g in range(0, len(m.t), 2):  # the gain of the best comparator: against the gate itself, and no other threshold is better
                l = m.layer[g]
                bit, P, q = rng.integers(0, 2, (k, m.P[l], E)), m.P[l], rng.normal(size=(m.P[l], E)).astype(np.float32)
                pattern, t = (bit << np.arange(k)[:, None, None]).sum(0), int(m.t[g])
                gain, (at, w, theta), o, i, turned, z = free.best(m, l, pattern, t, q, free.x)
                assert o + (0 if beyond else at.max()) < m.W[l, 0]

                def direct(theta, i, turned, z):
                    new = np.array([[plain(at, w, theta, o + p * m.R[l, 0], c) for c in curve] for p in range(P)]) ^ turned
                    return (((bit.sum(0) - bit[i] + new >= t + z - 1).astype(int) - (bit.sum(0) >= t)) * q).sum()
                assert abs(direct(theta, i, turned, z) - gain) < 1e-3, (gain, direct(theta, i, turned, z))
                for _ in range(20):
                    assert direct(theta + rng.integers(-9, 10), rng.integers(k), rng.integers(2), rng.integers(3)) < gain + 1e-3
                    tried += 1
    print(f'free comparators: bits, windows and gains are right, none of {tried} other choices is better')
    whole = rng.integers(0, 64, (500, 7))
    for _ in range(300):
        at, w = free.shape()
        t, n = int(rng.integers(-free.limit(w) + 1, free.limit(w))), Net()
        u = linear(n, at, w, t, 6)
        out = np.full(500, u) if u in (0, 1) else n.values(whole)[u] if u > 0 else 1 - n.values(whole)[-u]
        assert (out == (whole[:, at] @ w >= t)).all(), (at, w, t)
    print('comparators built from two-input gates are right')
    tried = 0
    for only in ('place', 'place20'):
        free = Comparators(curve, len(X), 300, '6:7', ['one', only], .5, True, rng, 40)
        m = Counting(len(X) + 300, LENGTH, [(12, 8, 1), (8, 3, 2)], 2, 3, rng, 4)
        for g in range(len(m.t)):
            l, V = m.layer[g], np.zeros((m.d, E), np.uint8)
            P, R, t = m.P[l], m.R[l, 0], int(rng.integers(1, 5))
            if P == 1:
                continue
            bit, q = rng.integers(0, 2, (4, P, E)), rng.normal(size=(P, E)).astype(np.float32)
            free.look(m)
            gain, unit, o, i, turned, z = free.best_place(m, l, (bit << np.arange(4)[:, None, None]).sum(0), t, q)
            wire = np.array([[0, free.slot(unit, V, free.x), o]])
            seen = V[m.rows(l, wire)[0]]  # as the gate will read it
            assert (seen == (np.arange(P) * R >= unit[2])[:, None]).all()

            def direct(new, i, turned, z):
                return (((bit.sum(0) - bit[i] + (new ^ turned) >= t + z - 1).astype(int) - (bit.sum(0) >= t)) * q).sum()
            assert abs(direct(seen, i, turned, z) - gain) < 1e-3
            every = range(1, P) if only == 'place' else sorted({-(-(20 - o) // R) for o in range(m.W[l, 0])} & set(range(1, P)))
            for b in every:
                new = (np.arange(P) >= b).astype(int)[:, None] + np.zeros((1, E), int)
                if only == 'place20':  # the same bit as "place >= 20" read at some offset of the window
                    assert any(((np.arange(P) * R + o >= 20) == new[:, 0]).all() for o in range(m.W[l, 0]))
                for j in np.ndindex(4, 2, 3):
                    assert direct(new, *j) < gain + 1e-3
                    tried += 1
    print(f'places: bits and gains are right, none of all {tried} choices is better')
    for beyond, forms, more in ((False, list(FORMS), {}), (True, list(FORMS), {}), (True, ['one', 'pair', 'place'], {}), (True, ['one', 'place'], {'price': 1.}), (True, ['one', 'place'], {'price': .02, 'test': True})):
        free = Comparators(curve, len(X), 30, '6:7', forms, .5, beyond, rng, 20, **more)  # few slots, so that they are used again
        m, seen = Counting(len(X) + 30, LENGTH, [(10, 8, 1)], 3, 3, rng, 4), []

        def watch(step, loss, kept):
            free.look(m)
            B = free.bits(free.x[:, free.part].T, free.used)
            seen.append(all((free.V[(len(X) + s) * LENGTH:][:LENGTH] == B[s].T).all() for s in free.used) and len(free.where) == sum(n is not None for n in free.name))
            own = m.src[(m.src[..., 0] == 0) & (m.src[..., 1] >= len(X))]
            seen[-1] &= bool((own[:, 2] + (0 if beyond else free.span[own[:, 1] - len(X)]) < 8).all())
        audits = []

        def audit(some, scale, cost, plans, out):
            """The losses on the second batch, once more from the wires alone"""
            assert not set(some) & set(free.part)
            B, old = np.concatenate([X[:, some], free.bits(curve[some])]), (m.src.copy(), m.N.copy(), m.t.copy())
            asking = lambda: sum(s == 0 and c >= len(X) and free.n[c - len(X)] == 0 for s, c, _ in m.src.reshape(-1, 3))
            was = asking()
            for plan, loss in zip([None, *plans], out):
                if plan:
                    _, g, i, wire, turned, a = plan
                    m.src[g, i], m.N[g, i], m.t[g] = wire, turned, m.t[g] + a
                true = softmax(m.run(B), y[some], scale, np.zeros((3, len(some)), np.float32)) + cost * (asking() - was)
                assert abs(true - loss) < 1e-3, (true, loss)
                m.src[:], m.N[:], m.t[:] = old
                audits.append(plan is not None)
        free.audit = audit
        learn(m, X, y, 300, 3, 20, 30 if more.get('test') else 1000, .5, single=True, watch=watch, free=free)
        assert all(seen) and free.found > (30 if not more else 0) and (sum(audits) > 10 or not more.get('test'))
        B = np.concatenate([X, free.bits(curve, free.used)])
        assert (m.run(B) == free.votes(m, X, curve)).all()
        print(f'learning with free comparators: the slots always hold the bits of their units, {free.found} found, {100 * (m.run(B).argmax(0) != y).mean():.0f}% wrong')


def check_judge():
    """The state that is kept, and the gains, against evaluation from nothing"""
    rng = np.random.default_rng(2)
    curve, y = rng.integers(0, 64, (400, LENGTH)), rng.integers(0, 3, 400)
    X, whole = constant(rng.integers(0, 2, (4, 400, LENGTH)).astype(np.uint8)), []
    for use_free, judge, tries, alone, margin, probe in ((False, 400, 1, False, 0., None), (False, 400, 5, True, 1., None), (False, 150, 1, False, 0., None), (True, 400, 3, False, 0., None), (True, 150, 1, True, 1., None), (False, 400, 1, False, 0., []), (True, 400, 1, False, 0., []),
                                                     ('place', 400, 3, False, 0., None), ('place', 150, 1, False, 0., None), ('place20', 400, 1, False, 0., None)):
        asking, price = isinstance(use_free, str), .5 if isinstance(use_free, str) else 0.
        free = Comparators(curve, len(X), 60, '6:7', ['one', use_free if asking else 'pair'], .5, asking, rng, 20, price=price) if use_free else None
        m, tested, course = Counting(len(X) + 60 * bool(use_free), LENGTH, [(12, 8, 1), (9, 3, 2)], 3, 3, rng, 4), [], []
        votes = lambda: free.votes(m, X, curve) if free else m.run(X)
        real = Judge.gain

        def gain(jury, scale):
            fall, error = real(jury, scale)
            z = votes()
            p = np.float64(scale) * (z - z.max(0))
            loss = np.log(np.exp(p).sum(0)) - np.take_along_axis(p, y[None], 0)[0]
            if jury.all:
                now = np.zeros(400)
                now[order(jury)] = jury.then
                assert abs(now - loss).max() < 1e-4
            d = jury.now.astype(float) - jury.then
            assert abs(fall - d.sum()) < 1e-6 and abs(error - np.sqrt(((d - d.mean()) ** 2).sum())) < 1e-4
            tested.append(fall)
            return fall, error

        def order(jury):  # which example is which: by their input bits
            key = {X[:, e].tobytes(): e for e in range(400)}
            return [key[jury.V[:len(X) * LENGTH, e].reshape(len(X), LENGTH).tobytes()] for e in range(jury.E)]

        def watch(step, loss, kept):
            jury = m.jury
            e = order(jury)
            assert (jury.S == votes()[:, e]).all() and (jury.z == y[e]).all()  # on all examples: also after changes that were taken back
            W, N, t = m.unroll()
            V, U, S = jury.V.copy(), np.zeros_like(jury.U), np.zeros_like(jury.S)
            forward(m.d, m.at, W, N, t, V, U, m.votes, S)
            assert (V == jury.V).all() and (U == jury.U).all() and (S == jury.S).all()
            if asking:  # with prices and an even sharpness: the loss of all with the prices never rises when all judge
                wires = sum(s == 0 and c >= len(X) and free.n[c - len(X)] == 0 for s, c, _ in m.src.reshape(-1, 3))
                p = np.float64(np.float32(1. / m.votes ** .5)) * votes()
                course.append((np.log(np.exp(p).sum(0)).sum() - p[y, np.arange(400)].sum() + price * wires, wires))
        Judge.gain = gain
        try:
            learn(m, X, y, 120, 4, 20, 100, .3, 1. if asking else .03, single=True, watch=watch, free=free, judge=judge, margin=margin, tries=tries, alone=alone, probe=probe)
        finally:
            Judge.gain = real
        whole.append(len(tested))
        if asking:
            assert any(w for _, w in course) and (judge < 400 or np.diff([o for o, _ in course]).max() < .01)
        if probe:
            some = [p for p in probe if p[-1]]
            assert all(p[2] >= -1e-2 for p in some) and len(some) > 30 and any(p[3] < 0 for p in some)
    print(f'judging on other examples: the state that is kept and {sum(whole)} gains are those of an evaluation from nothing, also with prices for the place')


def check_kept():
    """A run that is stopped and continued ends like one that is not"""
    data = np.random.default_rng(3)
    curve, y = data.integers(0, 64, (400, LENGTH)), data.integers(0, 3, 400)
    X, settings, tested = constant(data.integers(0, 2, (4, 400, LENGTH)).astype(np.uint8)), 0, 0

    class Stopped(Exception):
        pass

    class Often(Kept):  # every 7 steps, so that the steps after it are lost
        def save(self, step, *what):
            if step % 7 == 0:
                super().save(step, *what)

    with tempfile.TemporaryDirectory() as folder:
        for forms, how, more in ((None, {}, {}), (None, {'judge': 400}, {}), (['one', 'pair', 'place'], {}, {}), (['one', 'place'], {}, {'price': .02, 'test': True}), (['one', 'pair'], {'judge': 150, 'alone': True}, {}),
                                 (['one', 'pair', 'place'], {'judge': 400, 'tries': 4}, {}), (['one', 'place'], {'judge': 400, 'tries': 4, 'margin': 1.}, {'price': .5})):
            def run(cuts, path=None):
                """Stopped in these steps, and every time all begins again but for the file"""
                begun = []
                for cut in [*cuts, None]:
                    rng, seen = np.random.default_rng(4), []
                    free = Comparators(curve, len(X), 40, '6:7', forms, .5, True, rng, 20, **more) if forms else None
                    m = Counting(len(X) + 40 * bool(free), LENGTH, [(12, 8, 1), (9, 3, 2)], 3, 3, rng, 4)
                    first = []

                    def watch(step, loss, kept):
                        first.append(step)
                        seen.append((step, loss, kept))
                        if step == cut:
                            raise Stopped
                    state = Often(path, 0., [seen]) if path else None
                    try:
                        with contextlib.redirect_stderr(io.StringIO()):
                            learn(m, X, y, None, 4, 20, [(60, 40), (100, 50)], .3, .3, single=True, watch=watch, free=free, state=state, **how)
                    except Stopped:
                        assert cut is not None
                    begun.append(first[0])
                    if state and cut is None:
                        state.done()
                units = (free.name, free.found, free.where, *(getattr(free, k).tolist() for k in ('places', 'w', 'n', 'lim', 'theta', 'span'))) if free else ()
                votes = free.votes(m, X, curve) if free else m.run(X)
                jury = (m.jury.now.tobytes(), m.jury.U.tobytes(), m.jury.S.tobytes()) if m.jury else ()
                return begun, (m.src.tolist(), m.N.tolist(), m.t.tolist(), m.tests, votes.tolist(), units, jury, seen, rng.bit_generator.state)
            _, whole = run([])
            begun, parts = run([3, 24, 38, 60, 75], f'{folder}/state')  # before the first save, twice in the first stage, over its end at 40, in the second
            assert begun == [0, 0, 21, 35, 56, 70] and not os.listdir(folder), begun
            assert whole == parts, (forms, how, more)
            assert sum(k for _, _, k in whole[7][70:]) > 0  # there still was something to do
            settings, tested = settings + 1, tested + len(whole[3])
    assert tested
    print(f'runs that were stopped five times end bit for bit like uninterrupted ones, in {settings} settings')


def alive(m):
    """Gates that a vote depends on"""
    on = m.layer == m.L
    for l in range(m.L, 1, -1):
        for s, c, _ in m.src[(m.layer == l) & on].reshape(-1, 3):
            if s:
                on[m.first[s] + c] = True
    return on


def report(m, free, given):
    src = m.src[alive(m)].reshape(-1, 3)
    own = src[(src[:, 0] == 0) & (src[:, 1] >= given)]
    where = np.array([free.n[c - given] == 0 for c in own[:, 1]], bool)
    place, own = own[where], own[~where]
    slots, net = np.unique(own[:, 1]) - given, Net()
    cost = net.size([linear(net, *(np.array(v) for v in free.name[s][:2]), free.name[s][2], int(np.log2(free.top))) for s in slots])
    prepared = src[(src[:, 0] == 0) & (src[:, 1] < given - 1)]
    return f' | {len(slots)} comparators on {len(own)} wires, {cost} two-input gates per place | {len(np.unique(prepared[:, 1]))} prepared bits on {len(prepared)} wires{places(m, free, given) if free.place else ""}'


def places(m, free, given):
    """Who asks for the place, and with which thresholds (first window for which the bit is on)"""
    on, out = alive(m), []
    for l in range(1, m.L + 1):
        g = np.flatnonzero(on & (m.layer == l))
        src = m.src[g]
        ask = (src[..., 0] == 0) & (src[..., 1] >= given)
        ask[ask] = free.n[src[..., 1][ask] - given] == 0
        first = -(-(free.theta[src[..., 1][ask] - given] - src[..., 2][ask]) // m.R[l, 0])
        count = np.bincount(np.clip(first, 0, m.P[l]), minlength=m.P[l] + 1)
        out.append(f'layer {l}: {ask.any(1).sum()} of {len(g)} gates at work, {ask.sum()} wires, thresholds 0.. ' + ' '.join(str(c) for c in count))
    return ' | places: ' + '; '.join(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--encoding', default='levels:16+slope:16:1,2,3+compare:16:2,3,4')
    p.add_argument('--layers', nargs='*', default=['128:8:1', '128:5:2', '128:5:2'], help='width:window:stride')
    p.add_argument('--votes', type=int, default=16, help='per class and position')
    p.add_argument('--wires', type=int, default=16, help='per gate')
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--batch', type=int, default=1000)
    p.add_argument('--stages', nargs='+', help='examples per step and number of steps, one after the other, e.g. 1000:4000 4000:3000. Instead of --batch and --steps')
    p.add_argument('--candidates', type=int, default=64)
    p.add_argument('--inputs', type=float, default=.1, help='share of the candidate wires that come from the inputs')
    p.add_argument('--sharp0', type=float, default=.03, help='how sharply votes count at the start')
    p.add_argument('--sharp', type=float, default=1., help='and from 80%% of the steps on. Equal to --sharp0: no schedule')
    p.add_argument('--sharp-steps', type=int, default=0, help='the sharpness rises as in a run of so many steps, and stays after them. 0: of all steps')
    p.add_argument('--single', action='store_true', help='if the changes of a step fail together, try them one after the other')
    p.add_argument('--judge', type=int, default=0, help='accept changes on so many other examples, or on all if there are not more. 0: on the batch that proposed them')
    p.add_argument('--margin', type=float, default=0., help='with --judge: the gain has to exceed so many standard errors')
    p.add_argument('--tries', type=int, default=1, help='with --judge: candidates per gate that are judged')
    p.add_argument('--alone', action='store_true', help='with --judge: do not try all changes of a step together first')
    p.add_argument('--round', type=int, default=0, help='bits per number, 0: real numbers')
    p.add_argument('--free', default='', help='comparators that the gates choose: draws per gate (0: all) : width. Needs --round')
    p.add_argument('--forms', default='one,pair', help='kinds of them: ' + ', '.join(FORMS) + ', place (where the window is), place20 (only: before or after 20)')
    p.add_argument('--place-price', type=float, default=0., help='nats for each wire that asks for the place')
    p.add_argument('--place-test', action='store_true', help='a gate gets such a wire only if it also helps on a second batch')
    p.add_argument('--mirror', default='', help='places from:to of the curve that are turned upside down, 20:40 as --half-mirrored elsewhere')
    p.add_argument('--shuffled', action='store_true', help='the numbers of the curve in a random but fixed order')
    p.add_argument('--grid', type=int, default=1, help='their thresholds are multiples of this')
    p.add_argument('--change', type=float, default=0., help='share of the fresh ones that are small changes of others in use')
    p.add_argument('--beyond', action='store_true', help='only their first number has to be in the window of the gate')
    p.add_argument('--slots', type=int, default=4096, help='places for them')
    p.add_argument('--keep', default='', help='file for the circuit and its comparators')
    p.add_argument('--held', type=int, default=0, help='measure on so many examples kept out of the training part, not on the test curves')
    p.add_argument('--pool', type=int, default=0, help='draw so many training examples and use the first --examples: the same held ones for all sizes')
    p.add_argument('--save', default='', help='file for the counts on the measured curves, as --votes of input_bits.py')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        def world(z):  # as in discover_sharing.py
            z = z[:, np.random.default_rng(0).permutation(LENGTH)] if a.shuffled else z.copy()
            if a.mirror:
                z[:, slice(*(int(v) for v in a.mirror.split(':')))] *= -1
            return z
        stages = [tuple(int(v) for v in z.split(':')) for z in a.stages] if a.stages else [(a.batch, a.steps)]
        a.steps = sum(k for _, k in stages)
        X, y, Xt, yt, x, xt = load(a, world)
        X, Xt, states = constant(X), constant(Xt), []
        for seed in a.seeds:
            start = time.perf_counter()
            rng = np.random.default_rng(seed)
            free = Comparators(x, len(X), a.slots, a.free, a.forms.split(','), a.change, a.beyond, rng, grid=a.grid, price=a.place_price, test=a.place_test) if a.free else None
            m = Counting(len(X) + (a.slots if free else 0), LENGTH, [tuple(int(v) for v in l.split(':')) for l in a.layers], a.votes, 10, rng, a.wires)
            votes = (lambda z: free.votes(m, z, x if z is X else xt)) if free else m.run
            wrong = lambda x, z: 100 * float((votes(x).argmax(0) != z).mean())
            seen, track, state = [], [], None
            if os.environ.get('KEEP_STATE'):
                name = hashlib.sha256(repr((sorted((k, v) for k, v in vars(a).items() if k != 'seeds' and (k != 'sharp_steps' or v)), seed)).encode()).hexdigest()[:16]
                os.makedirs(os.environ['KEEP_STATE'], exist_ok=True)
                state = Kept(os.path.join(os.environ['KEEP_STATE'], name), also=(seen, track))
                states.append(state)
            clock = state.seconds if state else lambda: time.perf_counter() - start  # with the seconds before an interruption

            def follow(s, loss, kept):
                if free and free.place and s % max(1, a.steps // 20) == 0:
                    c = m.src[alive(m)].reshape(-1, 3)
                    c = c[(c[:, 0] == 0) & (c[:, 1] >= len(X)), 1] - len(X)
                    track.append(int((free.n[c] == 0).sum()))
                say(s, loss, kept)
            say = lambda s, loss, kept: seen.append(kept) or print(f'  step {s}: loss {loss:.3f}, kept {np.mean(seen[-a.steps // 10:]):.1f} per step, none in {100 * np.mean(np.array(seen[-a.steps // 10:]) == 0):.0f}%, test {wrong(Xt, yt):.1f}%, {clock():.0f} s', flush=True) if a.verbose and s % (a.steps // 10) == 0 else seen.append(kept)
            learn(m, X, y, a.steps, a.pick, a.candidates, stages, a.inputs, a.sharp0, a.sharp, a.single, follow, free, a.judge, a.margin, a.tries, a.alone, state=state, ramp=a.sharp_steps)
            seconds = clock()
            if a.save:
                np.save(f'{a.save}.{seed}', np.concatenate([votes(Xt), yt[None]]))
            discrete = a.round and not free and all(z.split(':')[0] in ('whole', 'pairs') for z in a.encoding.split('+'))
            gates = ' | %d in use = %d two-input gates, %d comparisons = %d gates' % size(m, a.encoding, x, a.round) if discrete else ''
            print(f'{"shuffled | " if a.shuffled else ""}{f"mirrored {a.mirror} | " if a.mirror else ""}positions {m.P[1:]} | seed {seed} | wrong: train {wrong(X, y):5.1f}% {"held" if a.held else "test"} {wrong(Xt, yt):5.1f}% | {len(m.t)} shared gates with {a.wires} wires{gates} | {seconds:.0f} s{report(m, free, len(X)) if free else ""}{" | place wires over time " + " ".join(str(c) for c in track) if track else ""}{f" | tested {len(m.tests)}, passed {sum(m.tests)}" if a.place_test else ""}', flush=True)
            if a.keep:
                with open(f'{a.keep}.{seed}', 'wb') as f:
                    pickle.dump({'arguments': vars(a), 'src': m.src, 'N': m.N, 't': m.t, 'layer': m.layer, 'first': m.first, 'units': free.name if free else None, 'prepared': len(X)}, f)
        for state in states:  # not before: a stop in a later seed would begin with the first one again
            state.done()
