"""
The version of counting.py whose gates may differ at some positions (--price, --release). Kept apart: counting.py has
since learned to choose comparisons (--free) instead, and the two were not merged. Report: batches/logs/counting_splits.md

Shared layers of counting gates: a gate is on if at least t of its k wires are on. Wires can be inverted, and a
wire that is used twice counts twice, so this is a neuron with small whole weights. All of it is Boolean.

The descent is that of stacked.py. The effect of flipping one copy of a gate is exact: the change of every count
above it is followed up to the votes. Replacing wire i by wire j changes the count by x_j - x_i, so the output
can only change where the count is next to the threshold. The score of every such swap, with the threshold moved by
-1, 0 or 1, is therefore a sum over those cases, again exact and for all pairs (i, j) at once.

One input channel is constant. Swapping it in drops a wire, or moves the threshold if inverted.

With --price a gate may differ at a subset of its positions (an exception: other wires, turns or threshold there),
if that lowers the loss by more than the price times the nats that describe it. The gain of every change at every
position is exact, so for each change the best subset of each size is known: the positions where it gains most.
Everything is learned on changing batches. The price is scaled by batch / examples, so that the objective is the loss
of all examples + price * description. A step that changes the description is chosen on the batch, and
only stays if it also beats both no change and the best plain change on a second batch it was not chosen on.

  python counting_splits.py check
  python counting_splits.py learn --layers 128:8:1 128:5:2 128:5:2 --votes 16 --wires 16 --data 7
  python counting_splits.py learn --single --wires 4 --layers 512:8:1 --votes 32 --steps 4000 --price .3 --half-mirrored
"""
import argparse
import time
from math import lgamma, log

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

from input_bits import LENGTH
from shared_scaling import softmax
from stacked import Stack, load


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
def update(d, at, W, N, t, V, U, votes, S, changed):
    """As forward, but computes only the copies in `changed` and those that read a signal that moved"""
    E, last = V.shape[1], at[-2]
    todo, moved, u = np.zeros(len(W), np.bool_), np.zeros(len(V), np.bool_), np.empty(E, np.int8)
    todo[changed] = True
    for g in range(len(W)):
        for i in range(W.shape[1]):
            todo[g] |= moved[W[g, i]]
        if not todo[g]:
            continue
        u[:] = 0
        for i in range(W.shape[1]):
            x, n = V[W[g, i]], np.uint8(N[g, i])
            for e in range(E):
                u[e] = np.int8(u[e] + np.int8(x[e] ^ n))
        v, some, b = V[d + g], np.uint8(0), t[g]
        for e in range(E):
            U[g, e] = u[e]
            some |= v[e] ^ np.uint8(u[e] >= b)
        if some:
            moved[d + g] = True
            if d + g >= last:
                s = S[(d + g - last) // votes]
                for e in range(E):
                    s[e] += 2 * (np.int16(u[e] >= b) - np.int16(v[e]))
            for e in range(E):
                v[e] = u[e] >= b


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


def swaps_each(I, J, u, t, q):
    """As swaps, for every position on its own: I (positions, wires, cases), J (positions, candidates, cases), u, q (positions, cases), t (positions)"""
    n = J.shape[1]
    out = np.zeros((len(I), I.shape[1], 2 * n, 3), np.float32)
    a, b, near = I.astype(np.float32), J.astype(np.float32).transpose(0, 2, 1), u - t[:, None]
    for m in (-2, -1, 0, 1):
        w = np.where(near == m, q, np.float32(0))
        both, i1, j1, all_ = (a * w[:, None]) @ b, a @ w[:, :, None], w[:, None] @ b, w.sum(1)[:, None, None]
        for part, up, down in ((slice(0, n), j1 - both, i1 - both), (slice(n, None), all_ - i1 - j1 + both, both)):
            same = all_ - up - down
            for z, dt in enumerate((-1, 0, 1)):
                was = m >= 0
                for change, total in ((1, up), (0, same), (-1, down)):
                    now = m + change >= dt
                    if now != was:
                        out[:, :, part, z] += total if now else -total
    return out


class Counting(Stack):
    def __init__(self, channels, places, layers, votes, J, rng, k):
        super().__init__(channels, places, layers, votes, J, rng)
        n, self.k = len(self.layer), k
        self.src, self.N = np.zeros((n, k, 3), np.int64), rng.integers(0, 2, (n, k)).astype(np.int8)
        self.t = np.full(n, (k + 1) // 2, np.int8)
        self.ex = {}  # exceptions of gate g: a list of (its positions, wires, inverted, threshold), whole gates
        self.own = None  # or every copy is a gate of its own: W, N, t of all copies
        self.word = [0.] + [log(2 * sum(self.width[s] * self.W[l, s] for s in range(l))) for l in range(1, self.L + 1)]

    def state(self, g):
        if self.own:
            return tuple(w[self.copies(g) - self.d].copy() for w in self.own)
        return self.src[g].copy(), self.N[g].copy(), self.t[g], self.ex.get(g, [])

    def put(self, g, state, W, N, t):
        """Makes gate g what `state` says, also in the unrolled circuit. Returns its copies"""
        c = self.copies(g) - self.d
        if self.own:
            W[c], N[c], t[c] = state
            return c
        self.src[g], self.N[g], self.t[g], ex = state
        self.ex.pop(g, None)
        if ex:
            self.ex[g] = ex
        W[c], N[c], t[c] = self.rows(self.layer[g], self.src[g]).T, self.N[g], self.t[g]
        for on, src, n, b in ex:
            W[c[on]], N[c[on]], t[c[on]] = self.rows(self.layer[g], src).T[on], n, b
        return c

    def edit(self, l, wire, turn, was, before):
        """Nats to say that a wire differs: go on, what differs, which wire, and (if it is not just turned) from where"""
        same = (wire == was).all(-1)
        return np.where(same & (turn == before), 0., log(2) + log(3) + log(self.k) + np.where(same, 0., self.word[l]))

    def subset(self, n):
        """Nats to say which n positions of a layer: how many, and which"""
        P = self.P[1:]
        return lambda l: log(P[l - 1]) + lgamma(P[l - 1] + 1) - lgamma(n + 1) - lgamma(P[l - 1] - n + 1)

    def nats(self, g, state):
        """
        Description of the exceptions of a gate. Each names its gate, its positions, and what differs from the
        common version: wires, turns, the threshold (one of k + 2), and a mark for the end of this list
        """
        l, total = self.layer[g], 0.
        src, N, t, ex = state
        for on, s, n, b in ex:
            total += log(len(self.layer)) + self.subset(int(on.sum()))(l) + log(2)
            total += self.edit(l, s, n, src, N).sum() + (b != t) * (log(2) + log(3) + log(self.k + 2))
        return float(total)

    def description(self):
        return sum(self.nats(g, self.state(g)) for g in sorted(self.ex)) if not self.own else 0.

    def version(self):
        """Which version every gate uses at every position (gates, positions): 0 the common one"""
        out = np.zeros((len(self.t), max(self.P[1:])), int)
        for g, ex in self.ex.items():
            for r, e in enumerate(ex, 1):
                out[g, :len(e[0])][e[0]] = r
        return out

    def let_go(self, W, N, t):
        """From now on every copy is a gate of its own"""
        self.own, self.ex = (W, N, t), {}

    def unroll(self):
        if self.own:
            return self.own
        W = np.concatenate([np.stack([self.rows(self.layer[g], self.src[g])], 0)[0].T for g in range(len(self.layer))])
        copies = np.array(self.P)[self.layer]
        W, N, t = W, np.repeat(self.N, copies, 0), np.repeat(self.t, copies)
        for g in list(self.ex):
            self.put(g, self.state(g), W, N, t)
        return W, N, t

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


def options(m, g, cand, Qp, joined, price, limit):
    """
    All ways to change gate g with exceptions: (gain - price * nats, new state) for the best change of each kind.
    Qp[p, i, j, a]: gain at position p if its wire i becomes candidate j, joined[r][p]: if it uses version r as it is.
    """
    l, P, C, thr = m.layer[g], len(Qp), len(cand), log(2) + log(3) + log(m.k + 2)
    src, N, t, ex = m.state(g)
    base = ~np.any([e[0] for e in ex], 0) if ex else np.ones(P, bool)
    all_, now, out = [(base, src, N, t), *ex], m.nats(g, (src, N, t, ex)), []
    turned, wires = np.repeat([0, 1], C), np.concatenate([cand, cand])
    new = m.edit(l, wires[None], turned[None], src[:, None], N[:, None])  # (wire, candidate): cost of having it in an exception
    member = np.array([0.] + [m.subset(n)(l) for n in range(1, P + 1)])

    def add(gain, state):
        out.append((gain - price * (m.nats(g, state) - now), state))

    def swapped(e, on, i, j, a):
        s, n = e[1].copy(), e[2].copy()
        s[i], n[i] = wires[j], turned[j]
        return on, s, n, e[3] + np.int8(a - 1)
    keep = [m.edit(l, e[1], e[2], src, N) for e in all_]
    if ex:  # a change of the common version. Exceptions with the same wire there go along
        follows = np.zeros((P, m.k), bool)
        for e, c in zip(all_, keep):
            follows[e[0]] = c == 0
        total = (Qp * follows[:, :, None, None]).sum(0)
        i, j, a = np.unravel_index(total.argmax(), total.shape)
        along = [swapped(e, e[0], i, j, a) if c[i] == 0 else e for e, c in zip(all_, keep)]
        add(total[i, j, a], (*along[0][1:], along[1:]))
    for r, (e, c) in enumerate(zip(all_, keep)):
        S = np.flatnonzero(e[0])
        cost = (c.sum() - c)[:, None, None] + new[:, :, None] + thr * (e[3] + np.arange(-1, 2) != t)
        if r:  # the exception changes at all its positions
            total = Qp[S].sum(0) - price * cost
            i, j, a = np.unravel_index(total.argmax(), total.shape)
            add(Qp[S, i, j, a].sum(), (src, N, t, [swapped(x, x[0], i, j, a) if x is e else x for x in ex]))
        if len(ex) < limit and len(S) > 1:  # some of its positions split off
            total = np.cumsum(-np.sort(-Qp[S], 0), 0)[:-1]
            n = np.arange(1, len(S))
            total -= (price * (member[n] + (member[len(S) - n] - member[len(S)] if r else 0)))[:, None, None, None] + price * cost
            n, i, j, a = np.unravel_index(total.argmax(), total.shape)
            some = S[np.argsort(-Qp[S, i, j, a], kind='stable')[:n + 1]]
            on = np.isin(np.arange(P), some)
            add(Qp[some, i, j, a].sum(), (src, N, t, [(x[0] & ~on, *x[1:]) for x in ex] + [swapped(e, on, i, j, a)]))
        for z in range(len(all_)):  # some move to a version that is there
            if z != r:
                gain = joined[z][S]
                order, best = np.argsort(-gain, kind='stable'), None
                for n in range(1, len(S) + (r > 0)):
                    some = np.isin(np.arange(P), S[order[:n]])
                    delta = (member[len(S) - n] - member[len(S)] if r else 0) + (member[all_[z][0].sum() + n] - member[all_[z][0].sum()] if z else 0)
                    delta -= log(len(m.layer)) + log(2) + c.sum() + thr * (e[3] != t) if n == len(S) else 0
                    value = gain[order[:n]].sum()
                    if best is None or value - price * delta > best[0]:
                        best = value - price * delta, value, some
                if best:
                    _, value, some = best
                    moved = [(x[0] | some if z == h else x[0] & ~some, *x[1:]) for h, x in enumerate(ex, 1)]
                    add(value, (src, N, t, [x for x in moved if x[0].any()]))
    return out


def learn(m, X, y, steps, pick=8, wires=64, batch=1000, inputs=.1, sharp0=.03, sharp=1., single=False, watch=None, price=None, limit=3, release=None, verify=True):
    """
    X (channels, examples, places), the last channel constant 0
    price: gates may split into up to 1 + limit versions, at this price per nat of description. None: they can't.
    release: after this share of the steps every copy is a gate of its own, at no price. 0: with its own random start.
    """
    rng, d, at, n = m.rng, m.d, m.at, get_num_threads()
    E = min(batch, X.shape[1])
    total, K = at[-1], m.k
    V, U, S = np.zeros((total, E), np.uint8), np.zeros((total - d, E), np.int8), np.zeros((m.J, E), np.int16)
    H, M, seen, queue, shift = np.zeros((n, total, E), np.int8), np.zeros((n, total, E), np.int8), np.zeros((n, total), np.uint8), np.zeros((n, total), np.int64), np.zeros((n, m.J, E), np.int16)
    prob, places = np.zeros((m.J, E), np.float32), X.shape[2]
    for g, l in enumerate(m.layer):
        m.src[g] = m.draw(l, K, inputs)
    W, N, t = m.unroll()
    if release == 0:
        for g, l in enumerate(m.layer):
            c = m.copies(g) - d
            W[c] = np.stack([m.rows(l, m.draw(l, K, inputs))[:, p] for p in range(m.P[l])])
            N[c] = rng.integers(0, 2, (len(c), K))
    order, now = np.zeros(0, np.int64), 0
    other, D, cost = np.random.default_rng(m.rng.bit_generator.seed_seq.spawn(1)[0]), {}, (price or 0) * E / X.shape[1]
    E2 = min(E, X.shape[1] - E) if verify and price is not None else 0  # a second batch to test exceptions on
    V2, U2, S2 = np.zeros((total, E2), np.uint8), np.zeros((total - d, E2), np.int8), np.zeros((m.J, E2), np.int16)
    prob2, m.tests = np.zeros((m.J, E2), np.float32), []
    for step in range(steps):
        f = step / steps
        if release is not None and f >= release and not m.own:
            m.let_go(W, N, t)
        scale = np.float32(sharp0 * (sharp / sharp0) ** min(1., f / .8) / m.votes ** .5)
        if now + E > len(order):
            order, now = rng.permutation(X.shape[1]), 0
        part = np.sort(order[now:now + E])
        now += E
        V[:d], z = X[:, part].transpose(0, 2, 1).reshape(d, E), y[part]
        forward(d, at, W, N, t, V, U, m.votes, S)
        before = softmax(S.astype(np.int64), z, scale, prob) + cost * sum(D.values())
        start, who, sign = readers(d, W, N, total)
        plans, ready = [], False

        def second(g, states):
            """Loss and price on the second batch, for gate g in each of these states"""
            nonlocal ready
            if not ready:
                left = np.setdiff1d(np.arange(X.shape[1]), part, assume_unique=True)
                m.part2 = np.sort(other.choice(left, E2, replace=False))
                V2[:d] = X[:, m.part2].transpose(0, 2, 1).reshape(d, E2)
                forward(d, at, W, N, t, V2, U2, m.votes, S2)
                ready = True
            old, out = m.state(g), []
            for state in (*states, old):
                update(d, at, W, N, t, V2, U2, m.votes, S2, m.put(g, state, W, N, t))
                out.append(softmax(S2.astype(np.int64), y[m.part2], scale, prob2) / E2 * E + cost * m.nats(g, state))
            return out
        for g in rng.choice(len(m.t), pick, replace=False):
            l, copies = m.layer[g], m.copies(g)
            q = np.zeros((len(copies), E), np.float32)
            effects(copies, d, at, t, V, U, start, who, sign, m.votes, prob, z, scale, H, M, seen, queue, shift, q)
            cand, c = np.concatenate([[[0, m.width[0] - 1, 0]], m.src[g], m.draw(l, wires, inputs)]), copies - d  # constant, own wires, new ones
            if m.own:
                rows = m.rows(l, cand)
                rows[1:K + 1] = W[c].T
                Q = swaps_each(V[W[c]] ^ N[c].astype(np.uint8)[:, :, None], V[rows.T], U[c], t[c], q)
                best = Q.reshape(len(c), -1).argmax(1)
                gain, (i, j, a) = Q.reshape(len(c), -1)[np.arange(len(c)), best], np.unravel_index(best, Q.shape[1:])
                w = np.flatnonzero(gain > 0)
                if len(w):
                    state = m.state(g)
                    state[0][w, i[w]], state[1][w, i[w]] = rows[j[w] % len(cand), w], j[w] // len(cand)
                    state[2][w] += (a[w] - 1).astype(np.int8)
                    plans.append((gain.sum(), g, state))
                continue
            if g in m.ex:
                cand = np.concatenate([cand, *[e[1] for e in m.ex[g]]])
            all_ways = []
            I = V[m.rows(l, m.src[g])] ^ m.N[g].astype(np.uint8)[:, None, None]
            if g not in m.ex:
                Q = swaps(I.reshape(K, -1), V[m.rows(l, cand)].reshape(len(cand), -1), U[copies - d].ravel(), int(m.t[g]), q.ravel())
                i, j, a = np.unravel_index(Q.argmax(), Q.shape)
                if Q[i, j, a] > 0:
                    src, turn, b, _ = m.state(g)
                    src[i], turn[i] = cand[j % len(cand)], j // len(cand)
                    all_ways.append((Q[i, j, a], (src, turn, b + np.int8(a - 1), [])))
            # no split can gain more than all of q, so most gates need no closer look at a high price
            if price is not None and m.P[l] > 1 and (g in m.ex or np.abs(q).sum() > cost * (log(len(m.layer)) + m.subset(1)(l))):
                Qp = swaps_each(V[W[c]] ^ N[c].astype(np.uint8)[:, :, None], V[m.rows(l, cand).T], U[c], t[c], q)
                joined = [(q * ((V[m.rows(l, s)] ^ n.astype(np.uint8)[:, None, None]).sum(0, dtype=np.int8) >= b).astype(np.int8) - q * V[copies]).sum(1) for s, n, b in [m.state(g)[:3], *[e[1:] for e in m.ex.get(g, [])]]]
                all_ways += [o for o in options(m, g, cand, Qp, joined, cost, limit) if o[0] > 0]
            all_ways.sort(key=lambda o: -o[0])
            if all_ways:
                was, plain = D.get(g, 0.), next((o for o in all_ways if m.nats(g, o[1]) <= D.get(g, 0.) + 1e-9 and same_places(o[1][3], m.ex.get(g, []))), None)
                best = all_ways[0]
                if best is not plain and E2:  # the description changes: it must pay on other examples too
                    *new, stay = second(g, [best[1]] + ([plain[1]] if plain else []))
                    m.tests.append((step, new[0] < min(new[1:] + [stay])))
                    best = best if m.tests[-1][1] else plain
                if best:
                    plans.append((best[0], g, best[1]))
        plans.sort(key=lambda p: -p[0])

        def change(some):
            """Loss with these changes made, and what the gates were before"""
            old = [(g, m.state(g)) for _, g, _ in some]
            return refresh([(g, state) for _, g, state in some]), old

        def back(old):
            return refresh(old)

        def refresh(states):
            c = np.concatenate([m.put(g, state, W, N, t) for g, state in states])
            for g, state in states:
                D.pop(g, None)
                if g in m.ex:
                    D[g] = m.nats(g, state)
            update(d, at, W, N, t, V, U, m.votes, S, c)
            return softmax(S.astype(np.int64), z, scale, prob) + cost * sum(D.values())
        kept, few = 0, plans
        while few:  # all together, then the better half, ...
            loss, old = change(few)
            if loss <= before + 1e-3:
                kept = len(few)
                break
            back(old)
            few = few[:len(few) // 2] if not single else []
        if single and not kept:  # together they overshoot: one after the other, each only if it helps
            for plan in plans:
                loss, old = change([plan])
                if loss <= before + 1e-3:
                    before, kept = loss, kept + 1
                else:
                    back(old)
        if watch:
            watch(step, before / E, kept)


def same_places(a, b):
    return len(a) == len(b) and all((x[0] == z[0]).all() for x, z in zip(a, b))


def constant(X):
    return np.concatenate([X, np.zeros((1,) + X.shape[1:], X.dtype)])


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


def check_exceptions():
    rng = np.random.default_rng(1)
    X, y = constant(rng.integers(0, 2, (3, 60, 11)).astype(np.uint8)), rng.integers(0, 3, 60)
    make = lambda seed=2: Counting(4, 11, [(6, 3, 2), (5, 1, 1), (6, 2, 1)], 2, 3, np.random.default_rng(seed), 5)
    loss = lambda m, scale: float(softmax(m.run(X), y, np.float32(scale), np.zeros((3, 60), np.float32)))

    def direct(m, e):
        """The counts from the definition: every gate at every position looks up its version"""
        out = [X[:, e]]
        for l in range(1, m.L + 1):
            v = np.zeros((m.width[l], m.P[l]), int)
            for c in range(m.width[l]):
                g = m.first[l] + c
                for p in range(m.P[l]):
                    src, N, t = next(((s, n, b) for on, s, n, b in m.ex.get(g, []) if on[p]), (m.src[g], m.N[g], m.t[g]))
                    v[c, p] = sum(int(out[s][k, p * m.R[l, s] + o]) ^ int(n) for (s, k, o), n in zip(src, N)) >= t
            out.append(v)
        return (2 * out[-1] - 1).reshape(3, -1).sum(1)

    # description by hand: 5 positions in the first layer, 17 + 3 gates, wires from 4 channels at 3 offsets, k = 5
    m = make()
    for g, l in enumerate(m.layer):
        m.src[g] = m.draw(l, 5, .3)
    assert m.P[1] == 5 and len(m.t) == 6 + 5 + 6 + 6 and m.description() == 0
    s, n = m.src[0].copy(), m.N[0].copy()
    s[2], n[4] = [0, (s[2, 1] + 1) % 4, s[2, 2]], 1 - n[4]
    m.ex[0] = [(np.arange(5) >= 3, s, n, m.t[0] + np.int8(1))]
    gate_, which = np.log(23), np.log(5) + np.log(10)  # 2 of 5 positions: ten ways
    hand = gate_ + which + (np.log(2 * 3 * 5 * 2 * 4 * 3)) + np.log(2 * 3 * 5) + np.log(2 * 3 * 7) + np.log(2)
    assert abs(m.description() - hand) < 1e-9
    assert all((m.run(X)[:, e] == direct(m, e)).all() for e in range(60))

    # with an impossible price everything is as without exceptions, bit for bit
    runs = []
    for price in (None, 1e9):
        for single in (False, True):
            m = make(5)
            learn(m, X, y, 150, 3, 20, 30, .1, single=single, price=price)
            runs.append((m.src, m.N, m.t))
            assert not m.ex
    assert all((a == b).all() for i in (0, 1) for a, b in zip(runs[i], runs[i + 2]))

    # the gain of every option, against real changes at one position at a time
    m, tried, scale, kinds = make(3), 0, .4, set()
    learn(m, X, y, 60, 3, 20, 30, .2, price=.02, verify=False)
    assert m.ex and all((m.run(X)[:, e] == direct(m, e)).all() for e in range(60))
    W, N, t = m.unroll()
    total = m.at[-1]
    V, U, S, prob = np.zeros((total, 60), np.uint8), np.zeros((total - m.d, 60), np.int8), np.zeros((3, 60), np.int16), np.zeros((3, 60), np.float32)
    V[:m.d] = X.transpose(0, 2, 1).reshape(m.d, 60)
    forward(m.d, m.at, W, N, t, V, U, m.votes, S)
    softmax(S.astype(np.int64), y, np.float32(scale), prob)
    k = get_num_threads()
    space = np.zeros((k, total, 60), np.int8), np.zeros((k, total, 60), np.int8), np.zeros((k, total), np.uint8), np.zeros((k, total), np.int64), np.zeros((k, 3, 60), np.int16)
    before, per = loss(m, scale), lambda st, p: next(((e[1], e[2], e[3]) for e in st[3] if e[0][p]), st[:3])
    for g in range(len(m.t)):
        l, copies, old = m.layer[g], m.copies(g), m.state(g)
        c, q = copies - m.d, np.zeros((len(copies), 60), np.float32)
        effects(copies, m.d, m.at, t, V, U, *readers(m.d, W, N, total), m.votes, prob, y, np.float32(scale), *space, q)
        cand = np.concatenate([[[0, 3, 0]], m.src[g], m.draw(l, 6, .3), *[e[1] for e in old[3]]])
        Qp = swaps_each(V[W[c]] ^ N[c].astype(np.uint8)[:, :, None], V[m.rows(l, cand).T], U[c], t[c], q)
        joined = [(q * (((V[m.rows(l, s)] ^ n.astype(np.uint8)[:, None, None]).sum(0) >= b).astype(int) - V[copies])).sum(1) for s, n, b in [old[:3], *[e[1:] for e in old[3]]]]
        for price in (0., .01, .1):
            for value, state in options(m, g, cand, Qp, joined, price, 3):
                gain = 0.
                for p in range(len(copies)):  # only position p changes, as a version of its own
                    on = np.arange(len(copies)) == p
                    m.ex[g] = [(e[0] & ~on, *e[1:]) for e in old[3]] + [(on, *per(state, p))]
                    gain += before - loss(m, scale)
                m.put(g, old, W, N, t)
                assert abs(value - (gain - price * (m.nats(g, state) - m.nats(g, old)))) < 2e-3, (g, price, value, gain)
                places = np.stack([e[0] for e in state[3]]) if state[3] else np.zeros((0, len(copies)), bool)
                assert places.sum(0).max(initial=0) <= 1 and all(places.any(1))
                tried += 1
                kinds.add(np.sign(len(state[3]) - len(old[3])))
        i, j, a = rng.integers(0, Qp.shape[1:])
        if Qp.shape[0] > 2:  # no subset of positions is better than the one chosen, tried for all of them
            top = max(v for v, st in options(m, g, cand, Qp, joined, .05, 9))
            for bits in range(1, 2 ** len(copies) - 1):
                on = np.array([bits >> p & 1 for p in range(len(copies))], bool)
                if not old[3]:
                    s2, n2 = old[0].copy(), old[1].copy()
                    s2[i], n2[i] = cand[j % len(cand)], j // len(cand)
                    st = (*old[:3], [(on, s2, n2, old[2] + np.int8(a - 1))])
                    assert Qp[on, i, j, a].sum() - .05 * m.nats(g, st) <= top + 1e-3
    print(f'exceptions: circuit, description, and {tried} gains (splits, changes, returns: {sorted(int(k) for k in kinds)}) are right; an impossible price changes nothing')
    for args in ({'price': .05}, {'release': 0}, {'release': .5}, {'price': .02, 'release': .7}):
        m = make(4)
        learn(m, X, y, 150, 3, 20, 25, .2, single=True, **args)
        W, N, t = m.unroll()
        S = m.run(X)
        for e in (3, 9):
            v = list(X[:, e].ravel())
            for w, n, b in zip(W, N, t):
                v.append(int(sum(int(v[i]) ^ int(k) for i, k in zip(w, n)) >= b))
            assert (S[:, e] == (2 * np.array(v[m.at[-2]:]) - 1).reshape(3, -1).sum(1)).all()


def facts(m):
    """Where the copies at work differ (of all gates with more than one position)"""
    W, N, t = m.unroll()
    live = np.zeros(m.at[-1], bool)
    live[m.at[-2]:] = True
    for g in range(len(W) - 1, -1, -1):
        if live[m.d + g]:
            live[W[g]] = True
    v, P = m.version(), max(m.P[1:])
    use = np.zeros(v.shape, bool)
    for g in range(len(v)):
        use[g, :m.P[m.layer[g]]] = live[m.copies(g)]
    both = use[:, 1:] & use[:, :-1]
    return use, v, ((v[:, 1:] != v[:, :-1]) & both).sum(0)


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
    p.add_argument('--candidates', type=int, default=64)
    p.add_argument('--inputs', type=float, default=.1, help='share of the candidate wires that come from the inputs')
    p.add_argument('--sharp0', type=float, default=.03, help='how sharply votes count at the start')
    p.add_argument('--sharp', type=float, default=1., help='and from 80%% of the steps on. Equal to --sharp0: no schedule')
    p.add_argument('--single', action='store_true', help='if the changes of a step fail together, try them one after the other')
    p.add_argument('--price', type=float, help='gates may differ at some positions, at this price per nat of description')
    p.add_argument('--versions', type=int, default=3, help='exceptions per gate at most')
    p.add_argument('--one-batch', action='store_true', help='do not test exceptions on a second batch')
    p.add_argument('--release', type=float, help='control: share of the steps after which every copy is a gate of its own, 0: from the start')
    p.add_argument('--half-mirrored', action='store_true', help='turn the second half of the curve upside down')
    p.add_argument('--shuffled', action='store_true', help='the numbers of the curve in a random but fixed order')
    p.add_argument('--save', help='file for the versions of all gates')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    a = p.parse_args()
    if a.mode == 'check':
        check()
        check_exceptions()
    else:
        def world(x):  # as in discover_sharing.py
            x = x[:, np.random.default_rng(0).permutation(LENGTH)] if a.shuffled else x.copy()
            if a.half_mirrored:
                x[:, 20:] *= -1
            return x
        X, y, Xt, yt = load(a.encoding, a.examples, a.data, world)
        X, Xt = constant(X), constant(Xt)
        for seed in a.seeds:
            start = time.perf_counter()
            m = Counting(len(X), LENGTH, [tuple(int(v) for v in l.split(':')) for l in a.layers], a.votes, 10, np.random.default_rng(seed), a.wires)
            wrong = lambda x, z: 100 * float((m.run(x).argmax(0) != z).mean())
            seen = []
            say = lambda s, loss, kept: seen.append(kept) or print(f'  step {s}: loss {loss:.3f}, kept {np.mean(seen[-a.steps // 10:]):.1f} per step, none in {100 * np.mean(np.array(seen[-a.steps // 10:]) == 0):.0f}%, test {wrong(Xt, yt):.1f}%, {time.perf_counter() - start:.0f} s', flush=True) if a.verbose and s % (a.steps // 10) == 0 else seen.append(kept)
            learn(m, X, y, a.steps, a.pick, a.candidates, a.batch, a.inputs, a.sharp0, a.sharp, a.single, watch=say, price=a.price, limit=a.versions, release=a.release, verify=not a.one_batch)
            more = 'shuffled | ' if a.shuffled else 'half mirrored | ' if a.half_mirrored else ''
            if a.price is not None and not m.own:
                use, v, ends = facts(m)
                loss = softmax(m.run(X), y, np.float32(a.sharp / m.votes ** .5), np.zeros((10, len(y)), np.float32))
                tests = np.array([ok for _, ok in m.tests] or [0])
                more += f'price {a.price:g} | {len(m.ex)} gates split, {100 * (v[use] == 0).mean():.1f}% of copies at work are common (per position {" ".join(f"{100 * (v[:, p] == 0)[use[:, p]].mean():.0f}" for p in range(v.shape[1]))}) | version changes between neighbours {" ".join(str(k) for k in ends)} | exceptions tested {len(m.tests)}, passed {tests.sum()} | description {m.description():.0f} nats, loss {loss:.0f} | '
                if a.save:
                    np.savez(f'{a.save}_{seed}.npz', use=use, version=v, layer=m.layer)
            elif m.own:
                more += f'every copy on its own from {a.release:g} | '
            print(f'{more}positions {m.P[1:]} | seed {seed} | wrong: train {wrong(X, y):5.1f}% test {wrong(Xt, yt):5.1f}% | {len(m.t)} shared gates with {a.wires} wires | {time.perf_counter() - start:.0f} s', flush=True)
