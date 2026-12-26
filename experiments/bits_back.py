"""
What does a circuit cost? The free energy of shared circuits, by annealing from the prior, against the two-part length.

Prior: every gate place draws two wires uniformly from the signals of earlier layers and one of 16 tables; the sharpness is
one of 20 values. Loss in nats over all training examples, softmax over the votes of all positions as in fast_place.py.
  F = -ln sum_c prior(c) exp(-loss(c)) = min over q of  E_q[loss] + KL(q || prior)      (bits back, Hinton and van Camp 1993)

  two-part     loss + ln 16 for a table + ln(wires it could have) for each wire that is read, gates at work only
  symmetries   minus ln(number of circuits that are this one with gates of a layer in other places, wires swapped, hidden
               gates negated). Both are exact upper bounds on F
  annealing    inverse temperature 0 -> 1, a path of circuits: the integral of the loss is an upper bound on F up to luck,
               P(ln weight > ln Z + t) < exp(-t). Back 1 -> 0 it is a lower bound if the start is a sample at temperature 1
A move draws a wire, a table or both of one gate from the prior (or a neighbouring wire). It is accepted by the exact change of
the loss on all examples. A gate that no vote depends on moves freely. With --groups G the positions are cut into G runs with a
circuit each (0: one for every position).

  python bits_back.py check
"""
import argparse
import math
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from numba import njit
from numba.cpython.unsafe.numbers import trailing_zeros

import discover_sharing as ds
from fast_place import compute, find_live, pack, table_masks
from scaling import Circuit
from structure_descent import kind

SHARP = .05 * 1.4 ** np.arange(20)  # up to 30
ONE = np.uint64(1)


@njit(cache=True)
def seed(s):
    np.random.seed(s)


@njit(cache=True)
def ensure(d, w, A, B, T, V, live, fresh, need, lo, hi):
    """Brings the values of an unused gate w up to date, with everything it reads"""
    if w < d or live[w] or fresh[w]:
        return
    need[w] = True
    for k in range(w, d - 1, -1):
        if need[k]:
            for q in (A[k - d], B[k - d]):
                if q >= d and not live[q] and not fresh[q]:
                    need[q] = True
    for k in range(d, w + 1):
        if need[k]:
            need[k] = False
            for p in range(lo, hi):
                compute(T[k - d], V[A[k - d], p], V[B[k - d], p], V[k, p])
            fresh[k] = True


@njit(cache=True)
def find_cone(d, A, B, live, g, cone, within):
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
def change(d, last, votes, A, B, T, V, g, a, b, t, cone, n, N, moved, delta, hit, lo, hi, write):
    """Gate g becomes (a, b, t). Change of the counts to delta, examples it concerns to hit; or, with write, the values to V"""
    for p in range(lo, hi):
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
            if some == 0:
                if i < 0:
                    break
                continue
            moved[k] = True
            if k >= last and not write:
                s = delta[(k - last) // votes]
                for w in range(len(old)):
                    x = new[w] ^ old[w]
                    hit[w] |= x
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


@njit(cache=True)
def full_loss(Z, y, scale, power, each):
    s = 0.
    for e in range(len(y)):
        total, top = 0., Z[0, e]
        for j in range(1, len(Z)):
            top = max(top, Z[j, e])
        for j in range(len(Z)):
            total += power[top - Z[j, e]]
        each[e] = np.log(total) + scale * (top - Z[y[e], e])
        s += each[e]
    return s


@njit(cache=True)
def count(V, last, votes, Z):
    Z[:] = 0
    for k in range(last, len(V)):
        z = Z[(k - last) // votes]
        for p in range(V.shape[1]):
            v = V[k, p]
            for b in range(V.shape[2]):
                w = v[b]
                for i in range(64):
                    if 64 * b + i < Z.shape[1]:
                        z[64 * b + i] += np.int32(2) * np.int32((w >> np.uint64(i)) & ONE) - np.int32(1)


@njit(cache=True)
def alike(a, b, t, a0, b0, t0):
    """The same gate, but for a wire that the table does not read"""
    if t != t0:
        return False
    q = kind(t)
    return (a == a0 or not q & 1) and (b == b0 or not q & 2)


@njit(cache=True)
def journey(steps, b0, b1, shape, l0, l1, own, A0, B0, T0, d, last, votes, below, start, A, B, T, V, live, fresh, Z, y, scales, powers, si, near, every, marks, trace, accepted):
    """
    `steps` proposals while the inverse temperature goes from b0 to b1: beta = b0 + (b1 - b0) share**shape on the way up,
    the same values in the other order on the way down. The probability also holds
    exp(lambda * number of gates that are as in A0, B0, T0, among those marked in own), with lambda from l0 to l1.
    Returns (sum of dbeta * loss - dlambda * number, sharpness index, loss)
    trace[i] = (beta, mean loss, mean loss * dbeta summed, gates at work, sharpness) for `marks` equal parts of the steps
    """
    S, K, G, E = V.shape[0], A.shape[1], len(A), len(y)
    cone, within, moved, need = np.zeros(S, np.int64), np.zeros(S, np.bool_), np.zeros(S, np.bool_), np.zeros(S, np.bool_)
    N, delta, hit = np.zeros((K, V.shape[2]), np.uint64), np.zeros((len(Z), 64 * V.shape[2]), np.int32), np.zeros(V.shape[2], np.uint64)
    each, other = np.zeros(E), np.zeros(E)
    fresh_each = np.zeros(64 * V.shape[2])
    loss, work, beta = full_loss(Z, y, scales[si], powers[si], each), 0., b0
    in_part, sum_part, work_part, part = 0, 0., 0., 0
    options = np.zeros(len(scales))
    tied, lam, same = l0 != 0 or l1 != 0, l0, 0
    if tied:
        for h in range(G):
            for i in range(K):
                same += own[h, i] and alike(A[h, i], B[h, i], T[h, i], A0[h, i], B0[h, i], T0[h, i])
    up = b1 >= b0
    for step in range(steps):
        share = (step + 1) / steps
        now = b0 + (b1 - b0) * share ** shape if up else b1 + (b0 - b1) * (1 - share) ** shape
        work += (now - beta) * loss
        work_part += (now - beta) * loss
        beta = now
        if tied:
            now = l0 + (l1 - l0) * share
            work -= (now - lam) * same
            work_part -= (now - lam) * same
            lam = now
        sum_part += loss
        in_part += 1
        if (step + 1) * marks // steps > part:
            loss = full_loss(Z, y, scales[si], powers[si], each)  # no drift
            n = 0
            for h in range(G):
                n += live[h, d:].sum()
            trace[part, 0], trace[part, 1], trace[part, 2], trace[part, 3], trace[part, 4] = beta, sum_part / in_part, work_part, n, si
            in_part, sum_part, work_part, part = 0, 0., 0., part + 1
        if len(scales) > 1 and step % every == 0:
            for i in range(len(scales)):
                options[i] = -beta * full_loss(Z, y, scales[i], powers[i], other)
            z = np.exp(options - options.max())
            u, i = np.random.random() * z.sum(), 0
            while u > z[i] and i < len(z) - 1:
                u -= z[i]
                i += 1
            si = i
            loss = full_loss(Z, y, scales[si], powers[si], each)
        h = np.random.randint(G)
        i = np.random.randint(K)
        g, u, side = i + d, np.random.random(), np.random.randint(2)
        a, b, t = A[h, i], B[h, i], T[h, i]
        w = a if side == 0 else b
        if u < near:
            w += np.random.randint(1, 4) * (1 if np.random.random() < .5 else -1)
            if w < 0 or w >= below[i]:
                continue
        elif u < near + (1 - near) * .75:
            w = np.random.randint(below[i])
        if u >= near + (1 - near) * .5:
            t = np.random.randint(16)
        if side == 0:
            a = w
        else:
            b = w
        if a == A[h, i] and b == B[h, i] and t == T[h, i]:
            continue
        lo, hi, closer = start[h], start[h + 1], 0
        if tied and own[h, i]:
            closer = int(alike(a, b, t, A0[h, i], B0[h, i], T0[h, i])) - int(alike(A[h, i], B[h, i], T[h, i], A0[h, i], B0[h, i], T0[h, i]))
        if not live[h, g]:
            if closer < 0 and np.random.random() >= np.exp(lam * closer):
                continue
            same += closer
            A[h, i], B[h, i], T[h, i] = a, b, t
            fresh[h, :] = False
            accepted[0] += 1
            continue
        ensure(d, a, A[h], B[h], T[h], V, live[h], fresh[h], need, lo, hi)
        ensure(d, b, A[h], B[h], T[h], V, live[h], fresh[h], need, lo, hi)
        n = find_cone(d, A[h], B[h], live[h], g, cone, within)
        change(d, last, votes, A[h], B[h], T[h], V, g, a, b, t, cone, n, N, moved, delta, hit, lo, hi, False)
        more, power, scale = 0., powers[si], scales[si]
        for q in range(len(hit)):
            x = hit[q]
            while x:
                e = 64 * q + trailing_zeros(x)
                x &= x - ONE
                if e < E:
                    total, top = 0., Z[0, e] + delta[0, e]
                    for j in range(1, len(Z)):
                        top = max(top, Z[j, e] + delta[j, e])
                    for j in range(len(Z)):
                        total += power[top - Z[j, e] - delta[j, e]]
                    fresh_each[e] = np.log(total) + scale * (top - Z[y[e], e] - delta[y[e], e])
                    more += fresh_each[e] - each[e]
        worse = beta * more - lam * closer
        take = worse <= 0 or np.random.random() < np.exp(-worse)
        for q in range(len(hit)):
            x = hit[q]
            hit[q] = 0
            while x:
                e = 64 * q + trailing_zeros(x)
                x &= x - ONE
                for j in range(len(Z)):
                    if take and e < E:
                        Z[j, e] += delta[j, e]
                    delta[j, e] = 0
                if take and e < E:
                    each[e] = fresh_each[e]
        if take:
            change(d, last, votes, A[h], B[h], T[h], V, g, a, b, t, cone, n, N, moved, delta, hit, lo, hi, True)
            A[h, i], B[h, i], T[h, i] = a, b, t
            loss += more
            same += closer
            accepted[1] += 1
            if more != 0:
                accepted[2] += 1
            find_live(d, last, A[h], B[h], T[h], live[h])
            fresh[h, :] = False
    loss = full_loss(Z, y, scales[si], powers[si], each)
    return work, si, loss


@njit(cache=True)
def run_all(d, start, A, B, T, V):
    for h in range(len(A)):
        for k in range(d, len(V)):
            for p in range(start[h], start[h + 1]):
                compute(T[h, k - d], V[A[h, k - d], p], V[B[h, k - d], p], V[k, p])


class Bayes:
    """Circuits, one for each group of positions, with their values on X (inputs, examples, positions) and classes y"""

    def __init__(self, X, y, J, gates, depth, rng, groups=1, sharp=SHARP):
        self.c = c = Circuit(len(X), J, gates // depth, depth, rng)
        P = X.shape[2]
        G = groups or P
        self.X, self.y, self.P, self.G, self.d, self.last, self.J = X, y.astype(np.int64), P, G, c.d, c.at[-2], J
        self.start = np.round(np.arange(G + 1) * P / G).astype(np.int64)
        self.below = c.below.astype(np.int64)
        self.A, self.B = (np.stack([rng.integers(0, self.below) for _ in range(G)]) for _ in range(2))
        self.T = rng.integers(0, 16, (G, c.K))
        self.sharp, m = np.atleast_1d(np.asarray(sharp, float)), c.votes * P
        self.scales = self.sharp / m ** .5
        self.powers = np.exp(-np.arange(2 * m + 1) * self.scales[:, None])  # exp(scale (z - largest z))
        self.si = int(rng.integers(len(self.scales)))
        self.W = pack(X)
        self.V = np.zeros((c.at[-1], P, self.W.shape[2]), np.uint64)
        self.V[:c.d] = self.W
        self.Z = np.zeros((J, len(y)), np.int32)
        self.live, self.fresh = np.zeros((G, c.at[-1]), bool), np.zeros((G, c.at[-1]), bool)
        self.accepted = np.zeros(3, np.int64)
        seed(int(rng.integers(2 ** 31)))
        self.refresh()

    def refresh(self):
        run_all(self.d, self.start, self.A, self.B, self.T, self.V)
        count(self.V, self.last, self.c.votes, self.Z)
        for h in range(self.G):
            find_live(self.d, self.last, self.A[h], self.B[h], self.T[h], self.live[h])
        self.fresh[:] = False
        self.loss = self.losses()[self.si]

    def losses(self):
        """For every sharpness"""
        return np.array([full_loss(self.Z, self.y, s, p, np.zeros(len(self.y))) for s, p in zip(self.scales, self.powers)])

    def go(self, steps, b0, b1, shape=4., near=.3, every=1000, marks=20, tie=(0., 0.), to=None):
        """Returns the integral of the loss over beta and the trace"""
        trace = np.zeros((marks, 5))
        A0, B0, T0, own = to or (self.A[:0], self.B[:0], self.T[:0], self.live[:0])
        work, self.si, self.loss = journey(int(steps), b0, b1, shape, float(tie[0]), float(tie[1]), own, A0, B0, T0, self.d, self.last, self.c.votes, self.below, self.start, self.A, self.B, self.T, self.V, self.live, self.fresh,
                                           self.Z, self.y, self.scales, self.powers, self.si, near, every, marks, trace, self.accepted)
        return (work if b1 >= b0 else -work), trace

    def melt(self, steps, rng, extra=10., **more):
        """
        Upper bound on the free energy from this circuit, however it was found (P as for annealing). The path starts where every
        gate at work is almost surely as it is now and all others are free: independent gates, so the evidence of that start is
        known. The loss is switched on (a tenth of the steps), then the tie is loosened to nothing. Ends at temperature 1
        """
        own = self.live[:, self.d:].copy()
        A0, B0, T0 = self.A.copy(), self.B.copy(), self.T.copy()
        reads = np.vectorize(lambda t: (kind(t) & 1) + (kind(t) >> 1))(T0)
        part = np.where(own, -math.log(16) - reads * np.log(self.below), 0.)  # ln prior probability of the gate as it is
        lam = float(-part.min() + extra)
        for h, i in np.ndindex(own.shape):  # an exact draw from the start
            r = self.below[i]
            p, q = math.exp(part[h, i]), kind(int(T0[h, i]))
            if own[h, i] and rng.random() * (p * math.exp(lam) + 1 - p) >= 1 - p:  # as it is; what is not read is free
                self.A[h, i] = self.A[h, i] if q & 1 else rng.integers(r)
                self.B[h, i] = self.B[h, i] if q & 2 else rng.integers(r)
                continue
            while True:
                a, b, t = int(rng.integers(r)), int(rng.integers(r)), int(rng.integers(16))
                if not own[h, i] or not alike(a, b, t, A0[h, i], B0[h, i], T0[h, i]):
                    break
            self.A[h, i], self.B[h, i], self.T[h, i] = a, b, t
        self.si = int(rng.integers(len(self.scales)))
        self.refresh()
        start = -float(np.logaddexp(part[own] + lam, np.log1p(-np.exp(part[own]))).sum())  # -ln evidence of the start
        to = A0, B0, T0, own
        one, _ = self.go(max(1, steps // 10), 0., 1., tie=(lam, lam), to=to, **more)
        two, trace = self.go(steps, 1., 1., tie=(lam, 0.), to=to, **more)
        return start + one + two, trace

    def keep(self):
        return self.A.copy(), self.B.copy(), self.T.copy(), self.si

    def put(self, kept):
        self.A[:], self.B[:], self.T[:], self.si = kept
        self.refresh()

    def counts(self, W, n):
        """Votes on other packed data"""
        V, Z = np.zeros((len(self.V),) + W.shape[1:], np.uint64), np.zeros((self.J, n), np.int32)
        V[:self.d] = W
        run_all(self.d, self.start, self.A, self.B, self.T, V)
        count(V, self.last, self.c.votes, Z)
        return Z

    def gates(self):
        return int(self.live[:, self.d:].sum())

    def code(self):
        """ln 16 for each table and ln(wires) for each wire that is read, gates at work, and the sharpness"""
        n = math.log(len(self.scales))
        for h in range(self.G):
            for i in np.flatnonzero(self.live[h, self.d:]):
                q = kind(self.T[h, i])
                n += math.log(16) + ((q & 1) + (q >> 1)) * math.log(self.below[i])
        return n

    def symmetries(self):
        """
        ln of a lower bound on how many classes of circuits (equal but for what is not read) are this one after moves that never change a vote
        count: a gate at work to any place of its layer, votes within their class, wires swapped, hidden gates negated.
        The group acts freely up to automorphisms, and these permute gates with the same expression
        """
        c, n = self.c, 0.
        for h in range(self.G):
            A, B, T, live = self.A[h], self.B[h], self.T[h], self.live[h]
            name, turned, known = list(range(self.d)), [0] * self.d, {}
            for l in range(1, len(c.at) - 1):
                blocks = [(c.at[l], c.at[l + 1])] if l < len(c.at) - 2 else [(s, s + c.votes) for s in range(c.at[l], c.at[l + 1], c.votes)]
                for lo, hi in blocks:
                    at_work = [k for k in range(lo, hi) if live[k]]
                    n += math.lgamma(hi - lo + 1) - math.lgamma(hi - lo - len(at_work) + 1)
                    seen = Counter()
                    for k in range(lo, hi):
                        if not live[k]:
                            name.append(None)
                            turned.append(0)
                            continue
                        a, b, t = int(A[k - self.d]), int(B[k - self.d]), int(T[k - self.d])
                        q = kind(t)
                        x, y = (name[a], turned[a]) if q & 1 else (-1, 0), (name[b], turned[b]) if q & 2 else (-1, 0)
                        if q == 3 and a != b:
                            n += math.log(2)  # wires swapped
                        elif q in (1, 2):
                            n += math.log(2)  # the only wire on the other side
                        t = sum((t >> (i ^ x[1] ^ 2 * y[1]) & 1) << i for i in range(4))  # reads the plain versions
                        flip = t & 1 if l < len(c.at) - 2 else 0
                        t = 15 - t if flip else t
                        if x[0] > y[0] or x[0] == y[0] and ds.swap(t) < t:
                            x, y, t = y, x, ds.swap(t)
                        if l < len(c.at) - 2:
                            n += math.log(2)  # negated
                        key = (l, x[0], y[0], t)
                        name.append(self.d + known.setdefault(key, len(known)))
                        turned.append(flip)
                        seen[key] += 1
                    n -= sum(math.lgamma(m + 1) for m in seen.values())
        return n


def plain(X, y, A, B, T, start, d, J, votes, scale):
    V = np.zeros((d + A.shape[1],) + X.shape[1:], int)
    V[:d] = X
    for h in range(len(A)):
        s = slice(start[h], start[h + 1])
        for k in range(A.shape[1]):
            V[d + k, :, s] = T[h, k] >> (V[A[h, k], :, s] + 2 * V[B[h, k], :, s]) & 1
    Z = (2 * V[-J * votes:] - 1).reshape(J, votes, *X.shape[1:]).sum((1, 3))
    return float((np.log(np.exp(scale * Z).sum(0)) - scale * Z[y, np.arange(len(y))]).sum()), Z, V


def enumerate_all(m):
    """Every circuit of a tiny Bayes m: all distinct tables of counts with their prior probability, then every quantity by summing"""
    d, c, K = m.d, m.c, m.c.K
    hidden = c.at[-2] - d
    total = {(0,) * (m.J * len(m.y)): 1.}
    for h in range(m.G):
        lo, hi = m.start[h], m.start[h + 1]
        X = m.X[:, :, lo:hi].reshape(d, -1).astype(int)
        states = {tuple(map(tuple, X)): 1.}
        for k in range(hidden):  # all gates, one place after the other; a layer reads only earlier layers
            new = defaultdict(float)
            b = m.below[k]
            for V, p in states.items():
                U = np.array(V)
                r = Counter(tuple(t >> (U[i] + 2 * U[j]) & 1) for i in range(b) for j in range(b) for t in range(16))
                for v, n in r.items():
                    new[V + (v,)] += p * n / (16 * b * b)
            states = new
        dist = defaultdict(float)
        for V, p in states.items():
            U, b = np.array(V), m.below[-1]
            r = Counter(tuple((2 * (t >> (U[i] + 2 * U[j]) & 1) - 1).reshape(len(m.y), -1).sum(1)) for i in range(b) for j in range(b) for t in range(16))
            parts = {(): 1.}
            assert c.votes == 1
            for j in range(m.J):
                parts = {u + v: q * n / (16 * b * b) for u, q in parts.items() for v, n in r.items()}
            for z, q in parts.items():
                dist[z] += p * q
        both = defaultdict(float)
        for u, p in total.items():
            for v, q in dist.items():
                both[tuple(map(sum, zip(u, v)))] += p * q
        total = both
    Z = np.array(list(total)).reshape(len(total), m.J, len(m.y))
    p = np.array(list(total.values()))
    assert abs(p.sum() - 1) < 1e-9
    e = np.arange(len(m.y))
    L = np.stack([(np.log(np.exp(s * Z).sum(1)) - s * Z[:, m.y, e]).sum(1) for s in m.scales])  # sharpness, tables of counts
    lp = np.log(p) - math.log(len(m.scales))

    def at(beta):
        w = lp - beta * L
        top = w.max()
        q = np.exp(w - top)
        return -(top + math.log(q.sum())), float((q * L).sum() / q.sum())  # free energy, mean loss
    return at


def orbit(m):
    """The set of circuits reached from m by the moves of `symmetries`, by doing them all. Only what is read counts"""
    d, at, K, votes = m.d, m.c.at, m.c.K, m.c.votes

    def free(s):  # what is not read, forgotten
        A, B, T = map(list, s)
        live = np.zeros(at[-1], bool)
        find_live(d, m.last, np.array(A), np.array(B), np.array(T), live)
        for i in range(K):
            q = kind(T[i]) if live[d + i] else 0
            if not live[d + i]:
                T[i] = -1
            A[i], B[i] = A[i] if q & 1 else -1, B[i] if q & 2 else -1
        return tuple(A), tuple(B), tuple(T)
    first = tuple(m.A[0].tolist()), tuple(m.B[0].tolist()), tuple(m.T[0].tolist())
    seen, todo = {free(first)}, [first]
    while todo:
        s = todo.pop()
        out = []
        for i in range(K):
            A, B, T = map(list, s)
            A[i], B[i], T[i] = B[i], A[i], ds.swap(T[i])
            out.append((A, B, T))
            if d + i < m.last:
                A, B, T = map(list, s)
                T[i] = 15 - T[i]
                for k in range(i + 1, K):
                    if A[k] == d + i:
                        T[k] = (T[k] & 5) << 1 | (T[k] & 10) >> 1
                    if B[k] == d + i:
                        T[k] = (T[k] & 3) << 2 | (T[k] & 12) >> 2
                out.append((A, B, T))
            for k in range(i + 1, K):
                l = np.searchsorted(at, d + i, 'right')
                if l != np.searchsorted(at, d + k, 'right') or d + i >= m.last and (d + i - m.last) // votes != (d + k - m.last) // votes:
                    continue
                A, B, T = map(list, s)
                for w in (A, B, T):
                    w[i], w[k] = w[k], w[i]
                r = {d + i: d + k, d + k: d + i}
                out.append(([r.get(x, x) for x in A], [r.get(x, x) for x in B], T))
        for A, B, T in out:
            f = free((A, B, T))
            if f not in seen:
                seen.add(f)
                todo.append((tuple(A), tuple(B), tuple(T)))
    return len(seen)


def check():
    # 1. kept values
    for groups in (1, 3, 0):
        rng = np.random.default_rng(groups)
        X, y = rng.integers(0, 2, (12, 150, 5)).astype(np.uint8), rng.integers(0, 4, 150)
        m = Bayes(X, y, 4, 48, 4, rng, groups)
        for turn in range(300):
            work, trace = m.go(40, 0., rng.random() * .3, every=7, marks=1)
            loss, Z, V = plain(X, y, m.A, m.B, m.T, m.start, m.d, 4, m.c.votes, m.scales[m.si])
            assert abs(loss - m.loss) < 1e-6 * loss and (Z == m.Z).all(), (loss, m.loss)
            for h in range(m.G):
                s = slice(m.start[h], m.start[h + 1])
                now = np.flatnonzero(m.live[h])
                kept = np.unpackbits(m.V[now][:, s].copy().view(np.uint8), axis=2, bitorder='little')[:, :, :150]
                assert (kept == V[now][:, :, s].transpose(0, 2, 1)).all()
        assert m.accepted[1] > 1000 and m.accepted[2] > 300, m.accepted
        assert (m.counts(pack(X), 150) == m.Z).all()
        print(f'{m.G} circuits: loss, counts and kept values equal a plain evaluation after 300 stretches, accepted {m.accepted.tolist()}')
    # 2. all circuits of a tiny kind
    for groups, gates, depth, sharp, E in ((1, 4, 2, SHARP, 9), (1, 3, 3, SHARP[[4, 12]], 9), (2, 2, 2, SHARP[[6, 15]], 5)):
        rng = np.random.default_rng(5)
        X = rng.integers(0, 2, (3, E, 2)).astype(np.uint8)
        y = X[0, :, 0] ^ X[1, :, 1] ^ (np.arange(E) == 4)
        m = Bayes(X, y.astype(int), 2, gates, depth, rng, groups, sharp)
        m.scales = m.scales * 3
        m.powers = np.exp(-np.arange(2 * m.P * m.c.votes + 1) * m.scales[:, None])
        exact = enumerate_all(m)
        F = exact(1.)[0]
        text = []
        for beta in (.3, 1., 3.):
            m.go(20000, beta, beta, every=5)
            _, trace = m.go(3000000, beta, beta, every=5)
            sd = trace[:, 1].std() / len(trace) ** .5
            assert abs(trace[:, 1].mean() - exact(beta)[1]) < 5 * sd + 1e-3, (beta, trace[:, 1].mean(), exact(beta)[1], sd)
            text.append(f'{beta}: {trace[:, 1].mean():.3f} / {exact(beta)[1]:.3f}')
        up, down = [], []
        for i in range(600):
            m.put((np.stack([rng.integers(0, m.below) for _ in range(m.G)]), np.stack([rng.integers(0, m.below) for _ in range(m.G)]), rng.integers(0, 16, m.T.shape), int(rng.integers(len(m.scales)))))
            up.append(m.go(300, 0., 1., 2., every=5, marks=1)[0])
            m.go(3000, 1., 1., every=5, marks=1)
            down.append(m.go(300, 1., 0., 2., every=5, marks=1)[0])
        up, down = np.array(up), np.array(down)
        w, v = np.exp(-(up - F)), np.exp(down - F)
        assert abs(w.mean() - 1) < 4 * w.std() / 600 ** .5 and abs(v.mean() - 1) < 4 * v.std() / 600 ** .5, (w.mean(), v.mean())
        assert down.mean() < F < up.mean()
        first, melted = m.keep(), []
        for i in range(600):
            m.put(first)
            melted.append(m.melt(20000, rng, 2., every=5, marks=1)[0])
        w = np.exp(-(np.array(melted) - F))
        assert abs(w.mean() - 1) < 4 * w.std() / 600 ** .5 and np.mean(melted) > F, (w.mean(), w.std())
        text.append(f'melting one circuit {F - math.log(w.mean()):.4f}, mean path {np.mean(melted):.3f}')
        print(f'{m.G} circuits of {m.c.K} gates, all enumerated: free energy {F:.4f}, annealing {-math.log(np.exp(-up).mean()):.4f}, back {math.log(np.exp(down).mean()):.4f}, '
              f'mean path up {up.mean():.3f}, down {down.mean():.3f}; mean loss sampled / exact at', ', '.join(text))
    # 3. symmetries
    ratios = []
    for s in range(60):
        rng = np.random.default_rng(s)
        m = Bayes(rng.integers(0, 2, (3, 8, 2)).astype(np.uint8), rng.integers(0, 2, 8), 2, 9 if s % 2 else 6, 3, rng)
        n, claimed = orbit(m), math.exp(m.symmetries())
        assert claimed <= n * (1 + 1e-9), (s, claimed, n)
        ratios.append(claimed / n)
    assert np.mean(np.array(ratios) > .999) > .5, ratios
    print(f'symmetries: never more than there are, exactly as many in {np.mean(np.array(ratios) > .999):.0%} of 60 circuits, at least {min(ratios):.2f} of them')


if __name__ == '__main__':
    if sys.argv[1:] == ['check']:
        check()
