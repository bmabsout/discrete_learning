"""
The descent of discover_sharing.py for one circuit that is shared by all positions and reads where it is, made fast.

This is `discover_sharing.py learn --together --place` when nothing splits off. There every step computes the
effects of a few gates on all examples. Here the values of all signals at work are kept, 64 cases in a word:
  propose  one gate, its exact effects on a random batch of examples taken from the kept values, 128 new wires
  decide   the change on ALL examples: only gates that really change are computed again, position by position,
           and then the counts of the examples they touch. The change is made only if the loss does not go up
A refused change writes nothing, so there is nothing to undo. No fastmath: a continued run must give the same bits.

--silence S: this share of the vote gates does not count, for all examples and positions at once, and every --hold tries
others are drawn. A change is made only if the loss goes up neither with the votes that count now nor with all votes:
without the second condition most changes harm the silent votes, and learning fails (15.8% -> 54% to 86% wrong after 60 s).
From the start it fails even so (64% or more): a gate votes at every position, so in a young circuit a silent one moves a whole class.
--silence-from TRIES: begin when the circuit has learned.
All votes count at the end and in every reported error. (Silencing single votes per example would only
add noise of a fixed size, because a vote is always +1 or -1: a softer loss, not a pressure on the circuit.)

A free gate (one that no vote depends on) is drawn anew each time it is a candidate. It reads inputs and gates at work.

Case order: word [p, b] of a signal has position p and the examples 64 b to 64 b + 63. A batch consists of random
groups of 512 examples (one cache line for each position); the examples are shuffled once at the start.

  python fast_place.py check
  NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 python fast_place.py learn --data 50 --examples 16000 --gates 4096 --batch 2048 --seconds 5400
With KEEP_STATE=FOLDER in the environment an unfinished run is saved every four minutes, and the same command continues it.
With KEEP_CIRCUIT=FOLDER the finished circuit is saved, with what it says about every test curve: to compare runs curve by curve.
"""
import argparse
import hashlib
import os
import pickle
import sys
import time

import numpy as np
from numba import njit
from numba.cpython.unsafe.numbers import trailing_zeros

import discover_sharing as ds
from scaling import Circuit, curves
from structure_descent import kind

GROUP = 8  # words of 64 examples that are drawn together
ONE = np.uint64(1)
BIT = np.array([1 << i for i in range(32)], np.uint32)


def pack(X, order=None):
    """X (signals, examples, positions) of 0 and 1 -> words (signals, positions, blocks of 64 examples), filled up with 0"""
    if order is not None:
        X = X[:, order]
    n, E, P = X.shape
    blocks = -(-E // (64 * GROUP)) * GROUP
    out = np.zeros((n, P, blocks), np.uint64)
    for s in range(n):
        bits = np.zeros((P, blocks * 64), np.uint8)
        bits[:, :E] = X[s].T
        out[s] = np.packbits(bits, 1, bitorder='little').view(np.uint64)
    return out


@njit(cache=True)
def table_masks(t):
    """A truth table as c0 ^ c1 a ^ c2 b ^ c3 a b, each c a whole word"""
    t0, t1, t2, t3 = t & 1, t >> 1 & 1, t >> 2 & 1, t >> 3 & 1
    full = ~np.uint64(0)
    zero = np.uint64(0)
    return (full if t0 else zero, full if t0 ^ t1 else zero, full if t0 ^ t2 else zero, full if t0 ^ t1 ^ t2 ^ t3 else zero)


@njit(cache=True)
def compute(t, a, b, out):
    c0, c1, c2, c3 = table_masks(t)
    for w in range(len(out)):
        out[w] = c0 ^ (c1 & a[w]) ^ (c2 & b[w]) ^ (c3 & a[w] & b[w])


@njit(cache=True)
def compute_whole(V, k, a, b, t):
    for p in range(V.shape[1]):
        compute(t, V[a, p], V[b, p], V[k, p])


@njit(cache=True)
def find_live(d, last, A, B, T, live):
    """Signals that the votes depend on; returns how many gates"""
    live[:] = False
    live[last:] = True
    n = 0
    for k in range(len(live) - 1, d - 1, -1):
        if live[k]:
            n += 1
            q = kind(T[k - d])
            if q & 1:
                live[A[k - d]] = True
            if q & 2:
                live[B[k - d]] = True
    return n


@njit(cache=True)
def find_cone(d, A, B, live, g, cone, within):
    """Gates at work that depend on signal g, in order. Leaves `within` empty"""
    n = 0
    within[g] = True
    for k in range(g + 1, len(live)):
        if live[k] and (within[A[k - d]] or within[B[k - d]]):
            within[k] = True
            cone[n] = k
            n += 1
    within[g] = False
    for i in range(n):
        within[cone[i]] = False
    return n


@njit(cache=True)
def count_votes(V, last, votes, Z, on):
    """Z[j, e] = votes for class j minus votes against it, over all positions"""
    Z[:] = 0
    P, blocks = V.shape[1], V.shape[2]
    for k in range(last, len(V)):
        if not on[k]:
            continue
        z = Z[(k - last) // votes]
        for p in range(P):
            v = V[k, p]
            for b in range(blocks):
                w = v[b]
                for i in range(64):
                    z[64 * b + i] += np.int32(2) * np.int32((w >> np.uint64(i)) & ONE) - np.int32(1)


@njit(cache=True)
def losses(Z, y, scale, power, total, each):
    """Loss of every example and in total. power[m + z] = exp(scale z), exact up to rounding for every count z"""
    E, mid = len(y), len(power) // 2
    for e in range(E):
        total[e] = 0.
    for j in range(len(Z)):
        z = Z[j]
        for e in range(E):
            total[e] += power[z[e] + mid]
    s = 0.
    for e in range(E):
        each[e] = np.log(total[e]) - scale * Z[y[e], e]
        s += each[e]
    return s


@njit(cache=True)
def decide(d, last, A, B, T, V, g, a, b, t, cone, n, votes, N, moved, delta, touched, write, on):
    """
    Gate g becomes (a, b, t). The change of the counts goes to delta. write: also bring V up to date.
    Works through one position after the other, so that the new values stay in the cache
    """
    P, work = V.shape[1], 0
    touched[:] = False
    for p in range(P):
        for i in range(-1, n):
            k = g if i < 0 else cone[i]
            if i < 0:
                ra, rb, table = V[a, p], V[b, p], t
            else:
                ka, kb, table = A[k - d], B[k - d], T[k - d]
                if not (moved[ka] or moved[kb]):
                    continue
                ra, rb = N[ka - d] if moved[ka] else V[ka, p], N[kb - d] if moved[kb] else V[kb, p]
            new, old, some = N[k - d], V[k, p], np.uint64(0)
            c0, c1, c2, c3 = table_masks(table)
            for w in range(len(old)):
                x = c0 ^ (c1 & ra[w]) ^ (c2 & rb[w]) ^ (c3 & ra[w] & rb[w])
                new[w] = x
                some |= x ^ old[w]
            work += 1
            if some == 0:
                if i < 0:
                    break
                continue
            moved[k] = True
            if k >= last and not write and on[k]:
                j = (k - last) // votes
                if not touched[j]:
                    touched[j] = True
                    delta[j] = 0
                s = delta[j]
                for w in range(len(old)):
                    x = new[w] ^ old[w]
                    while x:
                        i0 = trailing_zeros(x)
                        x &= x - ONE
                        s[64 * w + i0] += np.int32(4) * np.int32((new[w] >> np.uint64(i0)) & ONE) - np.int32(2)
        for i in range(-1, n):
            k = g if i < 0 else cone[i]
            if moved[k]:
                moved[k] = False
                if write:
                    V[k, p] = N[k - d]
    return work


@njit(cache=True)
def take(V, k, groups, U, have):
    """The values of signal k on the batch"""
    if have[k]:
        return
    have[k] = True
    P, n, u = V.shape[1], 0, U[k]
    for p in range(P):
        v = V[k, p]
        for s in groups:
            for w in range(GROUP * s, GROUP * s + GROUP):
                u[n] = v[w]
                n += 1


@njit(cache=True)
def batch_effects(d, last, A, B, T, V, g, cone, n, votes, groups, Z, total, y, weight, power, scale, U, have, D, moved, shift, sums, gold, G, r, on):
    """
    r[c]: loss with output 0 minus loss with output 1 of gate g in case c of the batch, by flipping it there for real.
    Case c = 64 w + i has word w of the batch. A flip acts on one position, so all cases are done at once
    """
    size, J, P = U.shape[1], len(Z), V.shape[1]
    row = size // P
    touched = np.zeros(J, np.bool_)
    take(V, g, groups, U, have)
    D[g - d] = ~np.uint64(0)
    moved[g] = True
    for i in range(-1, n):
        k = g if i < 0 else cone[i]
        if i >= 0:
            ka, kb = A[k - d], B[k - d]
            if not (moved[ka] or moved[kb]):
                continue
            take(V, k, groups, U, have)
            take(V, ka, groups, U, have)
            take(V, kb, groups, U, have)
            c0, c1, c2, c3 = table_masks(T[k - d])
            ma, mb = ~np.uint64(0) if moved[ka] else np.uint64(0), ~np.uint64(0) if moved[kb] else np.uint64(0)
            ua, ub, old, out, some = U[ka], U[kb], U[k], D[k - d], np.uint64(0)
            da, db = D[ka - d if ka >= d else 0], D[kb - d if kb >= d else 0]
            for w in range(size):
                p, q = ua[w] ^ (da[w] & ma), ub[w] ^ (db[w] & mb)
                x = c0 ^ (c1 & p) ^ (c2 & q) ^ (c3 & p & q) ^ old[w]
                out[w] = x
                some |= x
            if some == 0:
                continue
            moved[k] = True
        if k >= last and on[k]:
            j = (k - last) // votes
            touched[j] = True
            s, x_, v = shift[j], D[k - d], U[k]
            for w in range(size):
                x = x_[w]
                if x == ~np.uint64(0):
                    for i0 in range(64):
                        s[64 * w + i0] += np.int16(1) - np.int16(2) * np.int16((v[w] >> np.uint64(i0)) & ONE)
                else:
                    while x:
                        i0 = trailing_zeros(x)
                        x &= x - ONE
                        s[64 * w + i0] += np.int16(1) - np.int16(2) * np.int16((v[w] >> np.uint64(i0)) & ONE)
    moved[g] = False
    for i in range(n):
        moved[cone[i]] = False
    sums[:] = 0
    gold[:] = 0
    mid, zero = len(power) // 2, len(G) // 2
    prob, right = np.empty(64 * row, np.float32), np.empty(64 * row, np.float32)
    for j in range(J):
        if not touched[j]:
            continue
        m = 0
        for s in groups:
            for e in range(64 * GROUP * s, 64 * GROUP * (s + 1)):
                prob[m] = weight[e] * power[Z[j, e] + mid] / total[e]
                right[m] = weight[e] * scale * 2 * (y[e] == j)
                m += 1
        for p in range(P):
            o = p * 64 * row
            z, u, h = shift[j, o:o + 64 * row], sums[o:o + 64 * row], gold[o:o + 64 * row]
            for m in range(64 * row):
                u[m] += prob[m] * G[z[m] + zero]
                h[m] += right[m] * z[m]
        shift[j] = 0
    v = U[g]
    for w in range(size):
        for i in range(64 * w, 64 * w + 64):
            x = np.log1p(sums[i]) - gold[i]
            r[i] = x if (v[w] >> np.uint64(i & 63)) & ONE else -x


@njit(cache=True)
def best_change(U, cand, other, r, ro, value):
    """value[s, table] of reading candidate s and `other` with this table. As quadrants in discover_sharing.py"""
    size = U.shape[1]
    o = U[other]
    x, y = np.zeros(32, np.float32), np.zeros(32, np.float32)  # 32 sums side by side: fast, and always in the same order
    for w in range(size):
        for i in range(64):
            z = r[64 * w + i]
            ro[64 * w + i] = z if (o[w] >> np.uint64(i)) & ONE else np.float32(0)
        for half in range(2):
            for i in range(32):
                x[i] += r[64 * w + 32 * half + i]
                y[i] += ro[64 * w + 32 * half + i]
    all0, all1 = x.sum(), y.sum()
    top, at, table = np.float32(-1e30), 0, 0
    for s in range(len(cand)):
        u = U[cand[s]]
        x[:] = 0
        y[:] = 0
        for w in range(size):
            for half in range(2):
                bits, o0 = np.uint32((u[w] >> np.uint64(32 * half)) & np.uint64(0xffffffff)), 64 * w + 32 * half
                for i in range(32):
                    on = bits & BIT[i]
                    x[i] += r[o0 + i] if on else np.float32(0)
                    y[i] += ro[o0 + i] if on else np.float32(0)
        sx, sy = x.sum(), y.sum()
        q = (all0 - all1 - (sx - sy), sx - sy, all1 - sy, sy)  # quadrant wire + 2 other
        for t in range(16):
            z = np.float32(0)
            for i in range(4):
                if t >> i & 1:
                    z += q[i]
            value[s, t] = z
            if z > top:
                top, at, table = z, s, t
    return at, table


class Fast:
    """A circuit c with the kept values of its signals on the data W (words of `pack`) with classes y, -1 for filled-up cases"""

    def __init__(self, c, W, y, sharp, batch, inputs=.5, wires=128):
        d, S = c.d, c.at[-1]
        P, blocks = W.shape[1:]
        self.c, self.d, self.last, self.P, self.inputs, self.wires = c, d, c.at[-2], P, inputs, wires
        self.V = np.zeros((S, P, blocks), np.uint64)
        self.V[:d] = W
        E = 64 * blocks
        self.weight = np.zeros(E, np.float32)
        self.weight[:len(y)] = 1
        self.E, self.y = len(y), np.concatenate([y, np.zeros(E - len(y), int)]).astype(np.int64)
        m = c.votes * P
        self.scale = sharp / m ** .5
        self.power = np.exp(np.arange(-m, m + 1) * self.scale)
        self.G = (np.exp(2 * self.scale * np.arange(-c.votes, c.votes + 1)) - 1).astype(np.float32)
        self.Z, self.new, self.delta = (np.zeros((c.J, E), np.int32) for _ in range(3))
        self.total, self.each, self.total2, self.each2 = (np.zeros(E) for _ in range(4))
        self.live, self.moved, self.touched = np.zeros(S, bool), np.zeros(S, bool), np.zeros(c.J, bool)
        self.cone, self.N = np.zeros(S, np.int64), np.zeros((c.K, blocks), np.uint64)
        self.n_groups = blocks // GROUP
        self.take_groups = min(self.n_groups, max(1, round(batch / (64 * GROUP)))) if batch else self.n_groups
        size = P * GROUP * self.take_groups
        self.U, self.D = np.zeros((S, size), np.uint64), np.zeros((c.K, size), np.uint64)
        self.have, self.shift = np.zeros(S, bool), np.zeros((c.J, 64 * size), np.int16)
        self.sums, self.gold, self.r, self.ro = (np.zeros(64 * size, np.float32) for _ in range(4))
        self.value = np.zeros((wires + 1, 16), np.float32)
        self.tries = self.tested = self.accepted = 0
        self.on, self.all_on = np.ones(S, bool), np.ones(S, bool)  # votes that count
        self.Zall = None  # with silent votes: the counts of all votes
        self.start()

    def start(self):
        """All kept values from the circuit alone"""
        c = self.c
        for k in range(self.d, c.at[-1]):
            compute_whole(self.V, k, c.A[k - self.d], c.B[k - self.d], c.T[k - self.d])
        count_votes(self.V, self.last, c.votes, self.Z, self.on)
        self.loss = self.measure(self.Z, self.total, self.each)
        self.look()

    def silence(self, share, rng):
        """Other votes are silent: exactly this share of every class"""
        c = self.c
        self.on[:] = True
        for j in range(c.J):
            self.on[self.last + j * c.votes + rng.choice(c.votes, round(share * c.votes), replace=False)] = False
        self.Zall = np.zeros_like(self.Z)
        count_votes(self.V, self.last, c.votes, self.Zall, self.all_on)
        count_votes(self.V, self.last, c.votes, self.Z, self.on)
        self.loss = self.measure(self.Z, self.total, self.each)
        self.loss_all = self.measure(self.Zall, self.total2, self.each2)

    def unharmed(self, g, a, b, t):
        """After test: does the loss with all votes not go up? Then their counts are brought up to date. The state for accept is kept"""
        if self.Zall is None:
            return True
        c = self.c
        decide(self.d, self.last, c.A, c.B, c.T, self.V, g, a, b, t, self.cone, self.n, c.votes, self.N, self.moved, self.delta, self.touched, False, self.all_on)
        new = self.Zall.copy()
        for j in np.flatnonzero(self.touched):
            new[j] += self.delta[j]
        loss = self.measure(new, np.zeros_like(self.total), np.zeros_like(self.each))
        if loss > self.loss_all + 1e-3:
            return False
        self.Zall, self.loss_all = new, loss
        return True

    def measure(self, Z, total, each):
        losses(Z[:, :self.E], self.y[:self.E], self.scale, self.power, total[:self.E], each[:self.E])
        total[self.E:] = 1
        return float(each[:self.E].sum())

    def look(self):
        find_live(self.d, self.last, self.c.A, self.c.B, self.c.T, self.live)
        self.at_work = np.flatnonzero(self.live[self.d:]) + self.d

    def draw(self, rng, below, size):
        """Signals under `below`: this share from the inputs, the rest from all gates"""
        some = rng.integers(0, self.d, size)
        if below == self.d:
            return some
        return np.where(rng.random(size) < self.inputs, some, rng.integers(self.d, below, size))

    def renew(self, rng, free):
        """New random gates at the free places: they read inputs and gates at work"""
        c, g = self.c, free - self.d
        n = np.searchsorted(self.at_work, c.below[g])  # gates at work in earlier layers
        for w in (c.A, c.B):
            some, gates = rng.integers(0, self.d, len(g)), self.at_work[np.minimum((rng.random(len(g)) * n).astype(int), len(self.at_work) - 1)]
            w[g] = np.where((rng.random(len(g)) < self.inputs) | (n == 0), some, gates)
        c.T[g] = rng.integers(1, 15, len(g))

    def propose(self, rng, g):
        """The best change of one input and the table of gate g on a batch: (a, b, table)"""
        c, d = self.c, self.d
        i, side = g - d, rng.integers(2)
        now, other = (c.A[i], c.B[i]) if side == 0 else (c.B[i], c.A[i])
        cand = np.concatenate([[now], self.draw(rng, c.below[i], self.wires)])
        need = np.append(cand, other)
        free = np.unique(need[(need >= d) & ~self.live[need]])
        self.renew(rng, free)
        groups = np.sort(rng.choice(self.n_groups, self.take_groups, replace=False)) if self.take_groups < self.n_groups else np.arange(self.n_groups)
        n = find_cone(d, c.A, c.B, self.live, g, self.cone, self.moved)
        self.have[:] = False
        batch_effects(d, self.last, c.A, c.B, c.T, self.V, g, self.cone, n, c.votes, groups, self.Z, self.total, self.y, self.weight, self.power, self.scale, self.U, self.have, self.D, self.moved, self.shift, self.sums, self.gold, self.G, self.r, self.on)
        fetch(self.V, d, need, self.live, c.A, c.B, c.T, groups, self.U, self.have)
        s, t = best_change(self.U, cand, other, self.r, self.ro, self.value)
        self.n, wire = n, cand[s]
        return (wire, other, t) if side == 0 else (other, wire, ds.swap(t))

    def test(self, g, a, b, t):
        """The loss on all examples if gate g becomes (a, b, t). Nothing that is kept changes. Needs self.n, the size of the cone"""
        c, d = self.c, self.d
        for k in {a, b}:
            if k >= d and not self.live[k]:
                compute_whole(self.V, k, c.A[k - d], c.B[k - d], c.T[k - d])
        decide(d, self.last, c.A, c.B, c.T, self.V, g, a, b, t, self.cone, self.n, c.votes, self.N, self.moved, self.delta, self.touched, False, self.on)
        self.new[:] = self.Z
        for j in np.flatnonzero(self.touched):
            self.new[j] += self.delta[j]
        return self.measure(self.new, self.total2, self.each2)

    def accept(self, g, a, b, t, loss):
        c, i = self.c, g - self.d
        decide(self.d, self.last, c.A, c.B, c.T, self.V, g, a, b, t, self.cone, self.n, c.votes, self.N, self.moved, self.delta, self.touched, True, self.on)
        c.A[i], c.B[i], c.T[i] = a, b, t
        self.Z, self.new, self.total, self.total2, self.each, self.each2 = self.new, self.Z, self.total2, self.total, self.each2, self.each
        self.loss = loss
        self.look()

    def step(self, rng):
        c, g = self.c, self.at_work[rng.integers(len(self.at_work))]
        a, b, t = self.propose(rng, g)
        self.tries += 1
        i = g - self.d
        if not self.on.all() and not self.r.any():  # only silent votes depend on it: nothing to learn here now
            return
        if (a, b, t) == (c.A[i], c.B[i], c.T[i]):
            return
        self.tested += 1
        loss = self.test(g, a, b, t)
        if loss <= self.loss + 1e-3 and self.unharmed(g, a, b, t):
            self.accept(g, a, b, t, loss)
            self.accepted += 1


@njit(cache=True)
def fetch(V, d, need, live, A, B, T, groups, U, have):
    """Batch values of the candidates. A free gate is computed here, from its two inputs"""
    for k in need:
        if k < d or live[k]:
            take(V, k, groups, U, have)
        else:  # whatever `have` says: a gate at work can name a free one without using it
            have[k] = True
            take(V, A[k - d], groups, U, have)
            take(V, B[k - d], groups, U, have)
            compute(T[k - d], U[A[k - d]], U[B[k - d]], U[k])


def classes(c, W, n):
    """What the circuit says about the first n examples of packed data"""
    V = np.zeros((c.at[-1],) + W.shape[1:], np.uint64)
    V[:c.d] = W
    for k in range(c.d, len(V)):
        compute_whole(V, k, c.A[k - c.d], c.B[k - c.d], c.T[k - c.d])
    Z = np.zeros((c.J, 64 * W.shape[2]), np.int32)
    count_votes(V, c.at[-2], c.votes, Z, np.ones(len(V), bool))
    return Z[:, :n].argmax(0)


def wrong(c, W, y):
    """Errors in percent on packed data"""
    return 100 * float((classes(c, W, len(y)) != y).mean())


def wrong_there(c, X, y):
    """The same, as discover_sharing.py evaluates one circuit for all positions, in parts because it needs a byte per case"""
    m, bad = ds.Shared(c.d, c.J, 4 * c.J, 2, X.shape[2], np.random.default_rng(0)), 0
    m.c, P = c, X.shape[2]
    m.A, m.B, m.T = (np.tile(w, (P + 1, 1)) for w in (c.A, c.B, c.T))
    for lo in range(0, len(y), 500):
        bad += (m.run(np.ascontiguousarray(X[:, lo:lo + 500])).argmax(0) != y[lo:lo + 500]).sum()
    return 100 * float(bad / len(y))


def plain(c, X, y, scale, change=None, on=None):
    """Loss by a direct evaluation. change (gate, example, position, value): what one gate says in one case"""
    V = list(X.astype(int))
    for k in range(c.K):
        v = c.T[k] >> (V[c.A[k]] + 2 * V[c.B[k]]) & 1
        if change and change[0] == k:
            v = v.copy()
            v[change[1], change[2]] = change[3]
        V.append(v)
    Z = (2 * np.stack(V[-c.J * c.votes:]) - 1)
    if on is not None:
        Z = Z * on[-c.J * c.votes:, None, None]
    Z = Z.reshape(c.J, c.votes, *X.shape[1:]).sum((1, 3)) * scale
    return float((np.log(np.exp(Z).sum(0)) - Z[y, np.arange(len(y))]).sum()), np.stack(V)


def check():
    for seed, (E, batch, share) in enumerate(((700, 0, 0), (1100, 512, 0), (512, 0, 0), (700, 0, .5), (1100, 512, .25))):
        rng = np.random.default_rng(seed)
        X, P = rng.integers(0, 2, (12, E, 5)).astype(np.uint8), 5
        y = (X[:3].sum((0, 2)).astype(int) + rng.integers(0, 2, E)) % 4
        c = Circuit(12, 4, 28, 4, rng)
        f = Fast(c, pack(X), y, 1.4, batch, wires=30)
        first, flips, gains, main = f.loss, 0, 0, f
        for step in range(1500):
            if share and step % 200 == 0:
                f.silence(share, np.random.default_rng((seed, step)))
                first = max(first, f.loss)
                lowest = f.loss_all
                assert (~f.on).sum() == 4 * round(share * c.votes)
            f.step(rng)
            if step % 50:
                continue
            loss, V = plain(c, X, y, f.scale, on=f.on)
            assert abs(loss - f.loss) < 1e-6 * max(1, loss), (loss, f.loss)
            if share:
                whole = plain(c, X, y, f.scale)[0]
                assert abs(whole - f.loss_all) < 1e-6 * max(1, whole) and whole <= lowest + 1e-3 * step
            now = np.flatnonzero(f.live)
            kept = np.unpackbits(f.V[now].view(np.uint8), axis=2, bitorder='little')[:, :, :E]  # after E: filled up
            assert (kept == V[now].transpose(0, 2, 1)).all()
            g = f.at_work[rng.integers(len(f.at_work))]
            change = f.propose(rng, g)
            f.test(g, *change)  # computes free gates that would come to work, on all examples
            if not batch:  # case c of the batch is example c % (64 blocks) at position c // (64 blocks)
                assert all((f.U[k] == f.V[k].ravel()).all() for k in change[:2])
                for i in rng.integers(0, 64 * f.U.shape[1], 8):
                    p, e = divmod(i, 64 * f.V.shape[2])
                    if e >= E:
                        assert f.r[i] == 0
                        continue
                    real = plain(c, X, y, f.scale, (g - c.d, e, p, 0), f.on)[0] - plain(c, X, y, f.scale, (g - c.d, e, p, 1), f.on)[0]
                    assert abs(real - f.r[i]) < 1e-4, (real, f.r[i])
                    flips += 1
            # the gains of the candidates are those of discover_sharing.quadrants
            u = np.unpackbits(f.U.view(np.uint8), axis=1, bitorder='little')
            s, side = g - c.d, 0
            Q = ds.quadrants(u, np.array([c.A[s]]), u[c.B[s]], f.r) @ ds.TABLES
            if f.have[c.A[s]] and f.have[c.B[s]]:
                best_change(f.U, np.array([c.A[s]]), c.B[s], f.r, f.ro, f.value)
                assert np.abs(f.value[0] - Q[0]).max() < 1e-2
                gains += 1
        assert f.loss < first and f.accepted > (20 if share else 100) and f.tested - f.accepted > 100, (f.accepted, f.tested)
        assert abs(wrong(c, pack(X), y) - wrong_there(c, X, y)) < 1e-9
        # interrupted and continued: the same circuit
        one, two = [], []
        for out, stop in ((one, False), (two, True)):
            rng = np.random.default_rng(9)
            c = Circuit(12, 4, 28, 4, rng)
            f = Fast(c, pack(X), y, 1.4, batch, wires=30)
            for step in range(300):
                if stop and step == 150:
                    kept = pickle.dumps((c.A, c.B, c.T, rng.bit_generator.state))
                    rng, c = np.random.default_rng(), Circuit(12, 4, 28, 4, np.random.default_rng(77))
                    c.A[:], c.B[:], c.T[:], rng.bit_generator.state = pickle.loads(kept)
                    f = Fast(c, pack(X), y, 1.4, batch, wires=30)
                f.step(rng)
            out += [c.A, c.B, c.T]
        assert all((u == v).all() for u, v in zip(one, two))
        print(f'{E} examples, batch {batch or E}, {share:.0%} of the votes silent: {main.tries} tries, {main.tested} tested, {main.accepted} accepted; loss and kept values equal a plain evaluation, {flips} flips and {gains} sets of gains are right, continued run is the same')


def check_data():
    """Without a pool the data are bit for bit those from before there was one; with a pool the test curves stay the same"""
    def data(E, mirrored, **more):
        return ds.prepare(argparse.Namespace(data=7, examples=E, window=8, stride=1, encoding='levels:16+slope:16:1,2,3+compare:16:2,3,4', half_mirrored=mirrored,
                                             shuffled=False, half_shuffled=False, flip=0., place=True, **more))
    def same(u, v):
        return len(u) == len(v) and all(p.shape == q.shape and (p == q).all() for p, q in zip(u, v))
    for mirrored, known in ((False, 'c988fb25559f3daa'), (True, 'd9d541c846b0751f')):
        old = data(600, mirrored)
        h = hashlib.sha256()
        for w in old:
            h.update(repr(w.shape).encode() + np.ascontiguousarray(w).astype(np.uint8).tobytes())
        assert h.hexdigest()[:16] == known, h.hexdigest()[:16]
        assert same(old, data(600, mirrored, pool=0, tests=2000)) and same(old, data(600, mirrored, pool=600))
    x, y, xt, yt = curves(600, 7, 600)
    for E in (100, 350):
        u = curves(E, 7, 600)
        assert same(u, (x[:E], y[:E], xt, yt)) and same(u[1:2] + u[3:], data(E, True, pool=600)[1::2])
    assert len(curves(100, 7, 600, 5000)[2]) == 5000
    print('without a pool the data are the old ones; with a pool all sizes have the same test curves and the smaller sets are part of the larger ones')


def main(a):
    a.shuffled = a.half_shuffled = False
    a.flip = 0.
    a.place = True
    X, y, Xt, yt = ds.prepare(a)
    P = X.shape[2]
    order = np.random.default_rng(12345).permutation(len(y))
    W, Wt = pack(X, order), pack(Xt)
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        c = Circuit(len(X), 10, a.gates // a.depth, a.depth, rng)
        before, counts, track, path = 0., (0, 0, 0), [], None
        if os.environ.get('KEEP_STATE'):
            usual = dict(pool=0, tests=2000, silence=0., hold=1000, silence_from=0)  # left out, so that runs saved before these options are still found
            name = hashlib.sha256(repr((sorted((k, v) for k, v in vars(a).items() if k != 'seeds' and (k, v) not in usual.items()), seed)).encode()).hexdigest()[:16]
            path = os.path.join(os.environ['KEEP_STATE'], f'fast_place_{name}.pickle')
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    c.A[:], c.B[:], c.T[:], rng.bit_generator.state, before, counts, track = pickle.load(f)
                print('continues after', round(before), 's', file=sys.stderr, flush=True)
        begin = time.perf_counter()
        s = Fast(c, W, y[order], a.sharp, a.batch, a.inputs, a.wires)
        s.tries, s.tested, s.accepted = counts
        drawn = -1
        saved, away = begin, 0.  # away: time spent on measuring errors and saving, not on learning
        marks = [t for t in (30, 60, 120, 240, 480, 900, 1800, 3600, 5400) if t > (track[-1][0] if track else 0)]
        while True:
            now = before + time.perf_counter() - begin - away
            if s.accepted >= a.accepted > 0 or s.tries >= a.tries > 0 or now >= a.seconds > 0:
                break
            if marks and now >= marks[0]:
                pause = time.perf_counter()
                track.append((marks.pop(0), wrong(c, W, y[order]), wrong(c, Wt, yt), s.loss, s.accepted))
                away += time.perf_counter() - pause
            if path and time.perf_counter() - saved > 240:
                pause = saved = time.perf_counter()
                with open(path + '.new', 'wb') as f:
                    pickle.dump((c.A, c.B, c.T, rng.bit_generator.state, now, (s.tries, s.tested, s.accepted), track), f)
                os.replace(path + '.new', path)
                away += time.perf_counter() - pause
            if a.silence and s.tries >= a.silence_from and s.tries // a.hold != drawn:  # drawn from the number of tries: a continued run has the same silent votes
                drawn = s.tries // a.hold
                s.silence(a.silence, np.random.default_rng((seed, 77, drawn)))
            s.step(rng)
        train, test = wrong(c, W, y[order]), wrong(c, Wt, yt)
        there = wrong_there(c, X, y), wrong_there(c, Xt, yt)
        assert abs(train - there[0]) + abs(test - there[1]) < 1e-6, (train, test, there)
        if os.environ.get('KEEP_CIRCUIT'):
            name = f'{"half_mirrored" if a.half_mirrored else "ordinary"}_data{a.data}_pool{a.pool}_tests{a.tests}_examples{a.examples}_gates{a.gates}{f"_silence{a.silence:g}" if a.silence else ""}_seed{seed}.npz'
            np.savez_compressed(os.path.join(os.environ['KEEP_CIRCUIT'], name), A=c.A, B=c.B, T=c.T, said=classes(c, Wt, len(yt)).astype(np.uint8), test=yt.astype(np.uint8))
        if path and os.path.exists(path):
            os.remove(path)
        print(f'{"half mirrored" if a.half_mirrored else "in order"}, {len(y)} examples, {a.gates} gates, batch {s.take_groups * 64 * GROUP if a.batch else "all"}{f", {a.silence:.0%} of the votes silent from try {a.silence_from}" if a.silence else ""} | seed {seed} | wrong: train {train:5.2f}% test {test:5.2f}% | loss {s.loss:.0f} at sharpness {a.sharp:g} | {len(s.at_work)} gates at work | {s.tries} tries, {s.tested} tested, {s.accepted} accepted | after seconds: train/test (accepted): {", ".join(f"{t}: {u:.1f}/{v:.1f} ({n})" for t, u, v, _, n in track)} | {now:.0f} s', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--pool', type=int, default=0, help='take the examples from so many curves: then the test curves are the same for all --examples')
    p.add_argument('--tests', type=int, default=2000, help='test curves')
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--encoding', default='levels:16+slope:16:1,2,3+compare:16:2,3,4')
    p.add_argument('--half-mirrored', action='store_true')
    p.add_argument('--gates', type=int, default=2048)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--sharp', type=float, default=1.4)
    p.add_argument('--inputs', type=float, default=.5, help='share of the candidate wires that come from the inputs')
    p.add_argument('--wires', type=int, default=128)
    p.add_argument('--batch', type=int, default=2048, help='examples that propose a change, in groups of 512; 0: all')
    p.add_argument('--silence', type=float, default=0., help='share of the vote gates that do not count while learning, for all examples at once')
    p.add_argument('--hold', type=int, default=1000, help='with --silence: tries until other votes are silent')
    p.add_argument('--silence-from', type=int, default=0, help='with --silence: tries with all votes before that')
    p.add_argument('--seconds', type=float, default=0., help='stop after this time of learning')
    p.add_argument('--tries', type=int, default=0, help='or after so many proposals')
    p.add_argument('--accepted', type=int, default=0, help='or after so many changes')
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    a = p.parse_args()
    if a.mode == 'check':
        check()
        check_data()
    else:
        if not (a.seconds or a.tries or a.accepted):
            p.error('say when to stop: --seconds, --tries or --accepted')
        main(a)
