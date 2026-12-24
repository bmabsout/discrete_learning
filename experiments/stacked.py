"""
Circuits with several shared layers, like a convolutional network made of two-input gates.

Every layer is a list of shared gates (channels), each with one copy per position. A copy reads two bits
of earlier layers, at the same offsets from its own position everywhere. A layer is written
width:window:stride. window and stride refer to the layer before; a gate may also read earlier layers and the
inputs, as far as its copy could see them through the layers between. The last layer votes for
the classes, summed over its positions.

The descent works on the unrolled circuit, where every copy is a gate of its own: the effect of flipping a
copy is exact, through everything above it. A shared gate adds up the evidence of its copies, and the four
counts then score all 16 tables for every candidate wire at once. A step stays only if the loss goes down.

  python stacked.py check
  python stacked.py learn --layers 256:8:1 256:1:1 256:5:2 256:1:1 256:5:2 --votes 32 --data 7
"""
import argparse
import time

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

from discover_sharing import TABLES, swap
from input_bits import LENGTH, curves, encode
from scaling import follow, forward, gate, liveness, readers
from shared_scaling import softmax


@njit(parallel=True, cache=True, fastmath=True)
def effects(gates, d, at, A, B, T, V, live, votes, prob, y, scale, D, moved, queue, shift, q):
    """q[i, e]: loss with output 0 minus loss with output 1, by flipping signal gates[i] in example e for real"""
    start, who = readers(d, A, B, T, live, len(V))
    J, E, m = len(prob), V.shape[1], 2 * votes
    G = np.exp(np.arange(-m, m + 1).astype(np.float32) * scale) - 1
    for i in prange(len(gates)):
        r, v = q[i], V[gates[i]]
        r[:] = 0
        if not live[gates[i]]:
            continue
        n, touched = get_thread_id(), np.zeros(J, np.bool_)
        follow(d, at, A, B, T, V, start, who, gates[i], votes, D[n], moved[n], queue[n], shift[n], touched)
        gold = np.zeros(E, np.float32)
        for j in range(J):
            if touched[j]:
                for e in range(E):
                    z = shift[n, j, e]
                    r[e] += prob[j, e] * G[z + m]
                    if y[e] == j:
                        gold[e] = scale * np.float32(z)
        for e in range(E):
            r[e] = np.log1p(r[e]) - gold[e]
            if not v[e]:
                r[e] = -r[e]


@njit(parallel=True, cache=True, fastmath=True)
def quadrants(V, rows, other, q):
    """Sum of q over all copies and examples with wire = i and other = j, as columns i + 2 j. rows (candidates, copies)"""
    P, E, out = rows.shape[1], V.shape[1], np.zeros((len(rows), 4), np.float32)
    q1, all0, all1 = np.empty_like(q), np.float32(0), np.float32(0)
    for p in range(P):
        o = V[other[p]]
        for e in range(E):
            q1[p, e] = q[p, e] * o[e]
            all0 += q[p, e]
            all1 += q1[p, e]
    for s in prange(len(rows)):
        x, y = np.float32(0), np.float32(0)
        for p in range(P):
            v, a, b = V[rows[s, p]], q[p], q1[p]
            for e in range(E):
                m = np.float32(v[e])
                x += a[e] * m
                y += b[e] * m
        out[s, 3], out[s, 1], out[s, 2], out[s, 0] = y, x - y, all1 - y, all0 - all1 - (x - y)
    return out


@njit(parallel=True, cache=True, fastmath=True)
def effects_votes(copies, d, at, A, B, T, V, live, start, who, votes, prob, y, scale, D, moved, queue, shift, q, z):
    """effects, and z[i, j, e]: how the votes for class j change if copy i flips in example e"""
    J, E, m = len(prob), V.shape[1], 2 * votes
    G = np.exp(np.arange(-m, m + 1).astype(np.float32) * scale) - 1
    for i in prange(len(copies)):
        r, v = q[i], V[copies[i]]
        r[:] = 0
        z[i] = 0
        if not live[copies[i]]:
            continue
        n, touched = get_thread_id(), np.zeros(J, np.bool_)
        follow(d, at, A, B, T, V, start, who, copies[i], votes, D[n], moved[n], queue[n], shift[n], touched)
        gold = np.zeros(E, np.float32)
        for j in range(J):
            if touched[j]:
                for e in range(E):
                    c = shift[n, j, e]
                    z[i, j, e] = c
                    r[e] += prob[j, e] * G[c + m]
                    if y[e] == j:
                        gold[e] = scale * np.float32(c)
        for e in range(E):
            r[e] = np.log1p(r[e]) - gold[e]
            if not v[e]:
                r[e] = -r[e]


@njit(cache=True, fastmath=True)
def changes(V, a, b, table, copies, C):
    """C[p, e]: whether copy p changes in example e if the gate reads a and b with this table. Returns how many do"""
    n = 0
    for p in range(len(copies)):
        x, y, v, c = V[a[p]], V[b[p]], V[copies[p]], C[p]
        t0, t1, t2, t3 = np.uint8(table & 1), np.uint8(table >> 1 & 1), np.uint8(table >> 2 & 1), np.uint8(table >> 3 & 1)
        c1, c2, c3 = t0 ^ t1, t0 ^ t2, t0 ^ t1 ^ t2 ^ t3
        for e in range(len(v)):
            c[e] = t0 ^ (c1 & x[e]) ^ (c2 & y[e]) ^ (c3 & x[e] & y[e]) ^ v[e]
            n += c[e]
    return n


@njit(cache=True, fastmath=True)
def joint(d, at, A, B, T, V, live, start, who, copies, C, votes, D, moved, queue, shift):
    """Changes all copies of a gate at once, where C says so, and follows them: shift is the real change of the votes"""
    E, last, fill = V.shape[1], at[-2], np.zeros(len(at), np.int64)
    layer = np.searchsorted(at, copies[0], side='right') - 1
    shift[:] = 0
    for p in range(len(copies)):
        if live[copies[p]]:
            k, some = copies[p], np.uint8(0)
            for e in range(E):
                D[k, e] = C[p, e]
                some |= C[p, e]
            moved[k] = 1 if some else 2
            queue[at[layer] + fill[layer]] = k
            fill[layer] += 1
    for l in range(layer, len(at) - 1):
        for i in range(fill[l]):
            k = queue[at[l] + i]
            if l > layer:
                t = T[k - d]
                a, b, x, y, out = V[A[k - d]], V[B[k - d]], D[A[k - d]], D[B[k - d]], D[k]
                mx, my = np.uint8(moved[A[k - d]] == 1), np.uint8(moved[B[k - d]] == 1)
                c1, c2, c3 = np.uint8((t ^ (t >> 1)) & 1), np.uint8((t ^ (t >> 2)) & 1), np.uint8((t ^ (t >> 1) ^ (t >> 2) ^ (t >> 3)) & 1)
                some = np.uint8(0)
                for e in range(E):
                    u, w = x[e] & mx, y[e] & my
                    out[e] = (c1 & u) ^ (c2 & w) ^ (c3 & ((u & b[e]) ^ (a[e] & w) ^ (u & w)))
                    some |= out[e]
                moved[k] = 1 if some else 2
            if moved[k] == 1:
                for r in who[start[k]:start[k + 1]]:
                    if moved[r] == 0:
                        moved[r] = 3
                        m = np.searchsorted(at, r, side='right') - 1
                        queue[at[m] + fill[m]] = r
                        fill[m] += 1
                if k >= last:
                    j, v, x = (k - last) // votes, V[k], D[k]
                    for e in range(E):
                        shift[j, e] += np.int16(x[e]) * (2 - 4 * np.int16(v[e]))
    for l in range(layer, len(at) - 1):
        for i in range(fill[l]):
            moved[queue[at[l] + i]] = 0


@njit(cache=True, fastmath=True)
def add_votes(C, z, shift):
    """The change of the votes if the effects of the copies just add up. Costs no walk through the circuit"""
    shift[:] = 0
    for p in range(len(C)):
        for j in range(len(shift)):
            for e in range(C.shape[1]):
                shift[j, e] += z[p, j, e] * np.int16(C[p, e])


@njit(cache=True, fastmath=True)
def shifted(S, shift, y, scale):
    """Cross entropy for the votes S + shift"""
    J, E = S.shape
    top, total = np.empty(E, np.float32), np.zeros(E, np.float32)
    top[:] = -1e9
    for j in range(J):
        for e in range(E):
            top[e] = max(top[e], np.float32(S[j, e] + shift[j, e]))
    for j in range(J):
        for e in range(E):
            total[e] += np.exp((np.float32(S[j, e] + shift[j, e]) - top[e]) * scale)
    loss = 0.
    for e in range(E):
        loss += np.float64(np.log(total[e]) - (np.float32(S[y[e], e] + shift[y[e], e]) - top[e]) * scale)
    return loss


@njit(parallel=True, cache=True, fastmath=True)
def forward_from(first, d, at, A, B, T, V, votes, S):
    """forward for layer `first` and above, if only those changed"""
    for l in range(first, len(at) - 1):
        for k in prange(at[l], at[l + 1]):
            gate(T[k - d], V[A[k - d]], V[B[k - d]], V[k])
    for j in prange(len(S)):
        S[j] = 0
        for k in range(at[-2] + j * votes, at[-2] + (j + 1) * votes):
            for e in range(V.shape[1]):
                S[j, e] += 2 * np.int16(V[k, e]) - 1


class Stack:
    def __init__(self, channels, places, layers, votes, J, rng):
        layers = [*layers, (votes * J, 1, 1)]
        self.J, self.rng, self.L = J, rng, len(layers)
        self.width, self.P = [channels] + [w for w, _, _ in layers], [places]
        self.R, self.W = {}, {}  # copy p of layer l may read positions p * R to p * R + W - 1 of layer s
        for l, (_, k, stride) in enumerate(layers, 1):
            self.P.append((self.P[-1] - k) // stride + 1)
            assert self.P[-1] > 0, 'the windows leave no position'
            self.R[l, l - 1], self.W[l, l - 1] = stride, k
            for s in range(l - 2, -1, -1):
                r, w = self.R[l - 1, s], self.W[l - 1, s]
                self.R[l, s], self.W[l, s] = stride * r, w + (k - 1) * r
        self.at = np.concatenate([[0], np.cumsum(np.array(self.width) * self.P)])
        self.d, self.votes = int(self.at[1]), votes * self.P[-1]
        self.first = np.concatenate([[0, 0], np.cumsum(self.width[1:])])  # first shared gate of each layer
        self.layer = np.repeat(np.arange(1, self.L + 1), self.width[1:])
        n = len(self.layer)
        self.src, self.T = np.zeros((n, 2, 3), np.int64), rng.integers(1, 15, n)  # (layer, channel, offset) of both wires

    def draw(self, l, n, inputs):
        """n random wires for a gate of layer l: this share from the inputs, half of the rest from the layer before"""
        r = self.rng
        s = np.where(r.random(n) < .5, l - 1, r.integers(1, max(2, l), n)) if l > 1 else np.zeros(n, int)
        s[r.random(n) < inputs] = 0
        w, k = np.array(self.width)[s], np.array([self.W[l, x] for x in range(l)])[s]
        return np.stack([s, r.integers(0, w), r.integers(0, k)], 1)

    def rows(self, l, wires):
        """The signals that the copies of a gate in layer l read: (wires, copies)"""
        s, c, o = wires.T
        R = np.array([self.R[l, x] for x in range(l)])[s]
        return (self.at[s] + c * np.array(self.P)[s] + o)[:, None] + R[:, None] * np.arange(self.P[l])

    def copies(self, g):
        l = self.layer[g]
        return self.at[l] + (g - self.first[l]) * self.P[l] + np.arange(self.P[l])

    def unroll(self):
        A, B = (np.concatenate([self.rows(l, self.src[self.first[l]:self.first[l] + self.width[l], i]).ravel() for l in range(1, self.L + 1)]) for i in (0, 1))
        return A, B, np.repeat(self.T, np.array(self.P)[self.layer])

    def run(self, X):
        """Counts for the bits X (channels, examples, places)"""
        V, S = np.zeros((self.at[-1], X.shape[1]), np.uint8), np.zeros((self.J, X.shape[1]), np.int16)
        V[:self.d] = X.transpose(0, 2, 1).reshape(self.d, -1)
        forward(self.d, self.at, *self.unroll(), V, self.votes, S)
        return S.astype(np.int64)


def progress(steps, seconds=0):
    """Step numbers with the finished share of the run; with `seconds`, as many steps as fit in that processor time"""
    if not seconds:
        yield from ((step, step / steps) for step in range(steps))
        return
    start, step = time.process_time(), 0
    while (f := (time.process_time() - start) / seconds) < 1:
        yield step, f
        step += 1


def options(way, tries, est, num):
    """
    Changes (candidate wire, table) in the order in which they are tried. est (wires, 16): estimated gains,
    num(): how many cases change that matter, more than now. It costs as much as est, so it is only asked for if the first fails.
    first, best, votes: the best table of each of the `tries` best wires
    small: the best estimate, then the best with at most half as many changed cases, a quarter, ...
    """
    if way != 'small':
        t = est.argmax(1)
        order = np.argsort(-est[np.arange(len(est)), t])[:tries]
        yield from ((i, t[i]) for i in order if est[i, t[i]] > 1e-3)
        return
    e = est
    for k in range(tries):
        w = np.unravel_index(e.argmax(), e.shape)
        if e[w] <= 1e-3:
            return
        yield w
        many = num() if k == 0 else many
        e = np.where(many <= max(many[w], 1) / 2, est, 0)


def one_by_one(m, gates, way, tries, wires, inputs, state, y, scale, prob, loss, D, moved, queue, shift):
    """
    One gate after the other, each with a fresh estimate. A change is tested by following all copies at once.
    first, small: take the first option that helps. best: test all, take the best. votes: rank the options by adding
    up the votes that every copy changes (exact if copies never meet in a gate), then as `first` with the best 3.
    """
    A, B, T, V, S, live = state
    d, at, E, kept = m.d, m.at, V.shape[1], 0
    start, who = readers(d, A, B, T, live, len(V))
    sh, z = np.zeros((m.J, E), np.int16), None
    for g in gates:
        l, c = m.layer[g], m.copies(g)
        if not live[c].any():
            continue
        q, C = np.zeros((len(c), E), np.float32), np.zeros((len(c), E), np.uint8)
        if way == 'votes':
            z = np.zeros((len(c), m.J, E), np.int16)
            effects_votes(c, d, at, A, B, T, V, live, start, who, m.votes, prob, y, scale, D, moved, queue, shift, q, z)
        else:
            effects(c, d, at, A, B, T, V, live, m.votes, prob, y, scale, D, moved, queue, shift, q)
        side = m.rng.integers(2)
        cand = np.concatenate([m.src[g, side][None], m.draw(l, wires, inputs)])
        rows, other, told = m.rows(l, cand), m.rows(l, m.src[g, 1 - side][None])[0], m.T[g] if side == 0 else swap(m.T[g])
        est = quadrants(V, rows, other, q) @ TABLES
        est -= est[0, told]

        def num():
            n = quadrants(V, rows, other, (1 - 2 * V[c].astype(np.float32)) * (q != 0)) @ TABLES
            return n - n[0, told]
        some = options(way, tries, est, num)
        if way == 'votes':
            some, score = list(some), []
            for i, t in some:
                changes(V, rows[i], other, t, c, C)
                add_votes(C, z, sh)
                score.append(shifted(S, sh, y, scale))
            some = [some[i] for i in np.argsort(score)[:3] if score[i] <= loss + 1e-3]
        take, limit = None, loss + 1e-3
        for i, t in some:
            changes(V, rows[i], other, t, c, C)
            joint(d, at, A, B, T, V, live, start, who, c, C, m.votes, D[0], moved[0], queue[0], sh)
            now = shifted(S, sh, y, scale)
            if now <= limit:
                take, limit = (i, t), now
                if way != 'best':
                    break
        if take:
            m.src[g, side], m.T[g] = cand[take[0]], take[1] if side == 0 else swap(take[1])
            A, B, T = m.unroll()
            forward_from(l, d, at, A, B, T, V, m.votes, S)
            loss = softmax(S.astype(np.int64), y, scale, prob)
            assert abs(loss - limit) < 1e-4 * loss + .1, (loss, limit)
            liveness(d, at, A, B, T, live)
            start, who = readers(d, A, B, T, live, len(V))
            kept += 1
    return kept


def learn(m, X, y, steps, pick=8, wires=128, inputs=.3, sharp0=.03, sharp=1., heat=0., single=False, watch=None, way=None, tries=8, seconds=0):
    """way: how a change is chosen and tested, see `options` (None: the best estimate, tested together with those of other gates)"""
    rng, d, at, E, n = m.rng, m.d, m.at, X.shape[1], get_num_threads()
    V, S, live = np.zeros((at[-1], E), np.uint8), np.zeros((m.J, E), np.int16), np.zeros(at[-1], bool)
    V[:d] = X.transpose(0, 2, 1).reshape(d, E)
    D, moved, queue, shift = np.zeros((n, at[-1], E), np.uint8), np.zeros((n, at[-1]), np.uint8), np.zeros((n, at[-1]), np.int64), np.zeros((n, m.J, E), np.int16)
    prob = np.zeros((m.J, E), np.float32)
    for g, l in enumerate(m.layer):
        m.src[g] = m.draw(l, 2, inputs)
    owner, m.kept = np.repeat(np.arange(len(m.T)), np.array(m.P)[m.layer]), []
    for step, f in progress(steps, seconds):
        scale = np.float32(sharp0 * (sharp / sharp0) ** min(1., f / .8) / m.votes ** .5)
        h = heat * 2 * scale * max(0., 1 - f / .8)
        A, B, T = m.unroll()
        liveness(d, at, A, B, T, live)
        used = np.zeros(len(m.T), bool)
        used[owner[live[d:]]] = True
        for g in np.flatnonzero(~used):  # free trial structure
            m.src[g], m.T[g] = m.draw(m.layer[g], 2, inputs), rng.integers(1, 15)
        A, B, T = m.unroll()
        forward(d, at, A, B, T, V, m.votes, S)
        before = softmax(S.astype(np.int64), y, scale, prob)
        if way:
            m.kept.append(one_by_one(m, rng.choice(np.flatnonzero(used), min(pick, used.sum()), replace=False), way, tries, wires, inputs, (A, B, T, V, S, live), y, scale, prob, before, D, moved, queue, shift))
            if watch:
                watch(step, before)
            continue
        plans = []
        for g in rng.choice(np.flatnonzero(used), min(pick, used.sum()), replace=False):
            l, q = m.layer[g], np.zeros((m.P[m.layer[g]], E), np.float32)
            effects(m.copies(g), d, at, A, B, T, V, live, m.votes, prob, y, scale, D, moved, queue, shift, q)
            side = rng.integers(2)
            cand = np.concatenate([m.src[g, side][None], m.draw(l, wires, inputs)])
            Q = quadrants(V, m.rows(l, cand), m.rows(l, m.src[g, 1 - side][None])[0], q)
            now = (Q[0] @ TABLES)[m.T[g] if side == 0 else swap(m.T[g])]
            value = np.maximum(Q, 0).sum(1) + (h * rng.gumbel(size=len(cand)) if h else 0)
            w = value.argmax()
            table = int((Q[w] > 0) @ [1, 2, 4, 8])
            if value[w] > now:
                plans.append((value[w] - now, g, side, cand[w], table if side == 0 else swap(table)))
        plans.sort(key=lambda p: -p[0])
        def change(some):
            old = m.src.copy(), m.T.copy()
            for _, g, side, wire, table in some:
                m.src[g, side], m.T[g] = wire, table
            forward(d, at, *m.unroll(), V, m.votes, S)
            return softmax(S.astype(np.int64), y, scale, prob), old
        kept, few, limit = 0, plans, before + h + 1e-3
        while few:  # all together, then the better half, ...
            now, old = change(few)
            if now <= limit:
                kept = len(few)
                break
            m.src[:], m.T[:] = old
            few = few[:len(few) // 2] if not single else []
        if single and not kept:  # together they overshoot: one after the other, each only if it helps
            for plan in plans:
                now, old = change([plan])
                if now <= limit:
                    limit, kept = now + h + 1e-3, kept + 1
                else:
                    m.src[:], m.T[:] = old
        m.kept.append(kept)
        if watch:
            watch(step, before)
    liveness(d, at, *m.unroll(), live)
    used[:] = False
    used[owner[live[d:]]] = True
    return used


def load(encoding, examples, data, change=lambda x: x):
    """Bits (channels, examples, places), classes. Units that don't fit at the end of the curve are 0 there"""
    x, y, xt, yt = curves(examples, data)
    x, xt = change(x), change(xt)
    X, Xt = (np.ascontiguousarray(np.concatenate([np.pad(g, ((0, 0), (0, 0), (0, LENGTH - g.shape[2]))) for g in gs])) for gs in encode(encoding, x, (x, xt)))
    return X, y, Xt, yt


def check():
    rng = np.random.default_rng(0)
    m = Stack(3, 11, [(6, 3, 2), (5, 1, 1), (6, 2, 1), (4, 1, 1)], 2, 3, rng)
    X, y = rng.integers(0, 2, (3, 40, 11)).astype(np.uint8), rng.integers(0, 3, 40)
    for g, l in enumerate(m.layer):
        m.src[g] = m.draw(l, 2, .3)

    def direct(e, forced=None):
        """The counts of one example straight from the definition; one copy (layer, channel, position) can be forced"""
        out = [X[:, e]]
        for l in range(1, m.L + 1):
            v = np.zeros((m.width[l], m.P[l]), int)
            for c in range(m.width[l]):
                g = m.first[l] + c
                for p in range(m.P[l]):
                    a, b = (out[s][k, p * m.R[l, s] + o] for s, k, o in m.src[g])
                    v[c, p] = m.T[g] >> (a + 2 * b) & 1
                    if forced and forced[:3] == (l, c, p):
                        v[c, p] = forced[3]
            out.append(v)
        return (2 * out[-1] - 1).reshape(3, -1).sum(1)
    assert all((m.run(X)[:, e] == direct(e)).all() for e in range(40))
    # what a gate can see through the layers between is what it could see step by step
    for l in range(1, m.L + 1):
        seen = {(l, p): {(l, p)} for p in range(m.P[l])}
        for p in range(m.P[l]):
            reach = {p}
            for s in range(l - 1, -1, -1):
                reach = {q * m.R[s + 1, s] + o for q in reach for o in range(m.W[s + 1, s])}
                assert reach <= set(range(p * m.R[l, s], p * m.R[l, s] + m.W[l, s])) <= set(range(m.P[s]))
    print('the unrolled circuit equals the definition, and no copy reads beyond the edge')
    A, B, T = m.unroll()
    N, E, scale = m.at[-1], 40, np.float32(.4)
    V, S, live = np.zeros((N, E), np.uint8), np.zeros((3, E), np.int16), np.zeros(N, bool)
    V[:m.d] = X.transpose(0, 2, 1).reshape(m.d, E)
    forward(m.d, m.at, A, B, T, V, m.votes, S)
    liveness(m.d, m.at, A, B, T, live)
    prob, t = np.zeros((3, E), np.float32), get_num_threads()
    softmax(S.astype(np.int64), y, scale, prob)
    loss = lambda z, e: np.log(np.exp(scale * z).sum()) - scale * z[y[e]]
    tried = 0
    for g in range(len(m.T)):
        l, copies = m.layer[g], m.copies(g)
        q = np.zeros((m.P[l], E), np.float32)
        effects(copies, m.d, m.at, A, B, T, V, live, m.votes, prob, y, scale, np.zeros((t, N, E), np.uint8), np.zeros((t, N), np.uint8), np.zeros((t, N), np.int64), np.zeros((t, 3, E), np.int16), q)
        for p in range(m.P[l]):
            for e in range(0, E, 9):
                c = g - m.first[l]
                true = loss(direct(e, (l, c, p, 0)), e) - loss(direct(e, (l, c, p, 1)), e)
                assert abs(q[p, e] - true) < 1e-4, (g, p, e, q[p, e], true)
                tried += abs(true) > 1e-6
        cand = m.draw(l, 5, .3)
        Q = quadrants(V, m.rows(l, cand), m.rows(l, m.src[g, 1][None])[0], q)
        for i, (s, c, o) in enumerate(cand):
            for table in (1, 6, 11):
                total = 0.
                for p in range(m.P[l]):
                    a, (s2, c2, o2) = V[m.at[s] + c * m.P[s] + p * m.R[l, s] + o], m.src[g, 1]
                    b = V[m.at[s2] + c2 * m.P[s2] + p * m.R[l, s2] + o2]
                    total += q[p][(table >> (a + 2 * b.astype(int)) & 1) == 1].sum()
                assert abs((Q[i] @ TABLES)[table] - total) < 1e-3
    print(f'effects of single copies ({tried} that matter) and the scores of new wires are right')
    tried = 0
    for g in range(len(m.T)):  # all copies at once: the walk gives the votes of the changed circuit
        l, c = m.layer[g], m.copies(g)
        wire, table, C, sh = m.draw(l, 1, .3), int(rng.integers(16)), np.zeros((m.P[l], E), np.uint8), np.zeros((3, E), np.int16)
        changes(V, m.rows(l, wire)[0], m.rows(l, m.src[g, 1][None])[0], table, c, C)
        start, who = readers(m.d, A, B, T, live, N)
        joint(m.d, m.at, A, B, T, V, live, start, who, c, C, m.votes, np.zeros((N, E), np.uint8), np.zeros(N, np.uint8), np.zeros(N, np.int64), sh)
        old, m.src[g, 0], m.T[g] = (m.src[g].copy(), m.T[g]), wire[0], table
        assert (m.run(X) - S == sh).all()
        assert abs(shifted(S, sh, y, scale) - sum(loss(z, e) for e, z in enumerate((S + sh).T))) < 1e-2
        (m.src[g], m.T[g]), tried = old, tried + (sh != 0).any()
    print(f'changes of all copies at once ({tried} that matter) are right')
    seen = []
    for way in ('first', 'best', 'votes', 'small'):
        learn(m, X, y, 20, 3, 20, way=way)
    learn(m, X, y, 150, 3, 20, watch=lambda s, loss: seen.append(loss))
    print(f'learning: {100 * (m.run(X).argmax(0) != y).mean():.0f}% wrong on 40 random examples')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--encoding', default='levels:16+slope:16:1,2,3+compare:16:2,3,4')
    p.add_argument('--layers', nargs='*', default=['256:8:1', '256:1:1', '256:5:2', '256:1:1', '256:5:2'], help='width:window:stride')
    p.add_argument('--votes', type=int, default=32, help='per class and position')
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--wires', type=int, default=128)
    p.add_argument('--inputs', type=float, default=.3, help='share of the candidate wires that come from the inputs')
    p.add_argument('--sharp0', type=float, default=.03, help='how sharply votes count at the start')
    p.add_argument('--sharp', type=float, default=1., help='and from 80%% of the steps on. Equal to --sharp0: no schedule')
    p.add_argument('--single', action='store_true', help='if the changes of a step fail together, try them one after the other')
    p.add_argument('--way', choices=['first', 'best', 'votes', 'small'], help='choose and test changes gate by gate, see one_by_one. Default: as before')
    p.add_argument('--seconds', type=float, default=0, help='run for this much processor time instead of --steps')
    p.add_argument('--tries', type=int, default=8, help='options per gate with --way')
    p.add_argument('--heat', type=float, default=0.)
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        X, y, Xt, yt = load(a.encoding, a.examples, a.data)
        for seed in a.seeds:
            start = time.perf_counter()
            m = Stack(len(X), LENGTH, [tuple(int(v) for v in l.split(':')) for l in a.layers], a.votes, 10, np.random.default_rng(seed))
            used = learn(m, X, y, a.steps, a.pick, a.wires, a.inputs, a.sharp0, a.sharp, a.heat, a.single, None, a.way, a.tries, a.seconds)
            train, test = (100 * float((m.run(x).argmax(0) != z).mean()) for x, z in ((X, y), (Xt, yt)))
            each = [int(used[m.layer == l].sum()) for l in range(1, m.L + 1)]
            print(f'positions {m.P[1:]} | seed {seed} | wrong: train {train:5.1f}% test {test:5.1f}% | shared gates {sum(each)} of {len(used)}, per layer {each} | steps without a change {' '.join(f'{100 * np.mean(np.array(k) == 0):.0f}' for k in np.array_split(m.kept, 5))}%{f' | {len(m.kept)} steps' if a.seconds else ''} | {time.perf_counter() - start:.0f} s', flush=True)
