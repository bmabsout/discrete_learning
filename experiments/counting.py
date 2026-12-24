"""
Shared layers of counting gates: a gate is on if at least t of its k wires are on. Wires can be inverted, and a
wire that is used twice counts twice, so this is a neuron with small whole weights. All of it is Boolean.

The descent is that of stacked.py. The effect of flipping one copy of a gate is exact: the change of every count
above it is followed up to the votes. Replacing wire i by wire j changes the count by x_j - x_i, so the output
can only change where the count is next to the threshold. The score of every such swap, with the threshold moved by
-1, 0 or 1, is therefore a sum over those cases, again exact and for all pairs (i, j) at once.

One input channel is constant. Swapping it in drops a wire, or moves the threshold if inverted.

  python counting.py check
  python counting.py learn --layers 128:8:1 128:5:2 128:5:2 --votes 16 --wires 16 --data 7
"""
import argparse
import time

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

from input_bits import LENGTH
from shared_scaling import softmax
from stacked import Stack, load, progress, shifted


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


@njit(cache=True, fastmath=True)
def joint(copies, d, at, t, V, U, start, who, sign, votes, C, change, more, new, que, sh, first=0, count=-1):
    """
    Changes all copies of a gate (or `count` of them from `first` on) at once by C (-1, 0, 1) and follows them: sh is
    the real change of the votes
    """
    E, last, fill = V.shape[1], at[-2], np.zeros(len(at), np.int64)
    layer = np.searchsorted(at, copies[0], side='right') - 1
    sh[:] = 0
    for p in range(first, len(copies) if count < 0 else first + count):
        que[at[layer] + fill[layer]] = copies[p]
        fill[layer] += 1
        change[copies[p]] = C[p]
    for l in range(layer, len(at) - 1):
        for a in range(fill[l]):
            k = que[at[l] + a]
            h, v, some = change[k], V[k], np.uint8(0)
            if l > layer:
                u, w, s = U[k - d], more[k], t[k - d]
                for e in range(E):
                    h[e] = np.int8(np.int8(np.int8(u[e] + w[e]) >= s) - np.int8(v[e]))
                new[k] = 0
            for e in range(E):
                some |= np.uint8(h[e])
            if some:
                if k >= last:
                    j = (k - last) // votes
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


@njit(cache=True, fastmath=True)
def add_votes(C, z, sh):
    """The change of the votes if the effects of the copies just add up. z: what each copy does if it flips"""
    sh[:] = 0
    for p in range(len(C)):
        for j in range(len(sh)):
            for e in range(C.shape[1]):
                sh[j, e] += z[p, j, e] * np.int16(C[p, e] != 0)


@njit(cache=True, fastmath=True)
def effects_votes(copies, d, at, t, V, U, start, who, sign, votes, prob, y, scale, change, more, new, que, q, z):
    """effects, and z[i, j, e]: how the votes for class j change if copy i flips in example e"""
    J, E, m, flips = len(prob), V.shape[1], 2 * votes, 1 - 2 * V[copies].astype(np.int8)
    G = np.exp(np.arange(-m, m + 1).astype(np.float32) * scale) - 1
    for i in range(len(copies)):
        joint(copies, d, at, t, V, U, start, who, sign, votes, flips, change, more, new, que, z[i], i, 1)
        r, v = q[i], V[copies[i]]
        r[:] = 0
        for j in range(J):
            for e in range(E):
                r[e] += prob[j, e] * G[z[i, j, e] + m]
        for e in range(E):
            r[e] = np.log1p(r[e]) - scale * np.float32(z[i, y[e], e])
            if not v[e]:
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


def options(way, tries, Q, num):
    """Changes (own wire, candidate, threshold) in the order in which they are tried, as in stacked.py"""
    if way != 'small':
        best = Q.transpose(1, 0, 2).reshape(Q.shape[1], -1)  # one option per candidate
        k = best.argmax(1)
        order = np.argsort(-best[np.arange(len(best)), k])[:tries]
        return [(k[j] // 3, j, k[j] % 3) for j in order if best[j, k[j]] > 1e-3]
    out, cap = [], np.inf
    for _ in range(tries):
        e = np.where(num <= cap, Q, 0)
        w = np.unravel_index(e.argmax(), e.shape)
        if e[w] <= 1e-3:
            break
        out.append(w)
        cap = max(num[w], 1) / 2
    return out


def one_by_one(m, gates, way, tries, wires, inputs, state, y, scale, prob, loss, H, M, seen, queue, shift):
    """One gate after the other, each with a fresh estimate; the ways are those of stacked.one_by_one"""
    W, N, t, V, U, S, (start, who, sign) = state
    d, at, E, kept = m.d, m.at, V.shape[1], 0
    sh = np.zeros((m.J, E), np.int16)
    for g in gates:
        l, c = m.layer[g], m.copies(g)
        q = np.zeros((len(c), E), np.float32)
        if way == 'votes':
            z = np.zeros((len(c), m.J, E), np.int16)
            effects_votes(c, d, at, t, V, U, start, who, sign, m.votes, prob, y, scale, H[0], M[0], seen[0], queue[0], q, z)
        else:
            effects(c, d, at, t, V, U, start, who, sign, m.votes, prob, y, scale, H, M, seen, queue, shift, q)
        cand = np.concatenate([[[0, m.width[0] - 1, 0]], m.src[g], m.draw(l, wires, inputs)])
        I, J = V[m.rows(l, m.src[g])] ^ m.N[g].astype(np.uint8)[:, None, None], V[m.rows(l, cand)]
        data = I.reshape(m.k, -1), J.reshape(len(cand), -1), U[c - d].ravel(), int(m.t[g])
        Q, num = swaps(*data, q.ravel()), None
        if way == 'small':
            num = swaps(*data, ((1 - 2 * V[c].astype(np.float32)) * (q != 0)).ravel())

        def change(i, j, a):
            u = U[c - d] - I[i].view(np.int8) + (J[j % len(cand)] ^ np.uint8(j // len(cand))).view(np.int8)
            return (u >= m.t[g] + a - 1).view(np.int8) - V[c].view(np.int8)
        some = options(way, tries, Q, num)
        if way == 'votes':
            score = []
            for o in some:
                add_votes(change(*o), z, sh)
                score.append(shifted(S, sh, y, scale))
            some = [some[i] for i in np.argsort(score)[:3] if score[i] <= loss + 1e-3]
        take, limit = None, loss + 1e-3
        for o in some:
            joint(c, d, at, t, V, U, start, who, sign, m.votes, change(*o), H[0], M[0], seen[0], queue[0], sh)
            now = shifted(S, sh, y, scale)
            if now <= limit:
                take, limit = o, now
                if way != 'best':
                    break
        if take:
            i, j, a = take
            m.src[g, i], m.N[g, i] = cand[j % len(cand)], j // len(cand)
            m.t[g] += a - 1
            W[c - d], N[c - d], t[c - d] = m.rows(l, m.src[g]).T, m.N[g], m.t[g]
            forward(d, at, W, N, t, V, U, m.votes, S, l)
            loss = softmax(S.astype(np.int64), y, scale, prob)
            assert abs(loss - limit) < 1e-4 * loss + .1, (loss, limit)
            start, who, sign = readers(d, W, N, len(V))
            kept += 1
    return kept


def learn(m, X, y, steps, pick=8, wires=64, batch=1000, inputs=.1, sharp0=.03, sharp=1., single=False, watch=None, way=None, tries=8, seconds=0):
    """X (channels, examples, places), the last channel constant 0. way: see one_by_one"""
    rng, d, at, n = m.rng, m.d, m.at, get_num_threads()
    E = min(batch, X.shape[1])
    total, K = at[-1], m.k
    V, U, S = np.zeros((total, E), np.uint8), np.zeros((total - d, E), np.int8), np.zeros((m.J, E), np.int16)
    H, M, seen, queue, shift = np.zeros((n, total, E), np.int8), np.zeros((n, total, E), np.int8), np.zeros((n, total), np.uint8), np.zeros((n, total), np.int64), np.zeros((n, m.J, E), np.int16)
    prob, places = np.zeros((m.J, E), np.float32), X.shape[2]
    for g, l in enumerate(m.layer):
        m.src[g] = m.draw(l, K, inputs)
    W, N, t = m.unroll()
    order, now = np.zeros(0, np.int64), 0
    for step, f in progress(steps, seconds):
        scale = np.float32(sharp0 * (sharp / sharp0) ** min(1., f / .8) / m.votes ** .5)
        if now + E > len(order):
            order, now = rng.permutation(X.shape[1]), 0
        part = np.sort(order[now:now + E])
        now += E
        V[:d], z = X[:, part].transpose(0, 2, 1).reshape(d, E), y[part]
        forward(d, at, W, N, t, V, U, m.votes, S)
        before = softmax(S.astype(np.int64), z, scale, prob)
        start, who, sign = readers(d, W, N, total)
        if way:
            kept = one_by_one(m, rng.choice(len(m.t), pick, replace=False), way, tries, wires, inputs, (W, N, t, V, U, S, (start, who, sign)), z, scale, prob, before, H, M, seen, queue, shift)
            if watch:
                watch(step, before / E, kept)
            continue
        plans = []
        for g in rng.choice(len(m.t), pick, replace=False):
            l, copies = m.layer[g], m.copies(g)
            q = np.zeros((len(copies), E), np.float32)
            effects(copies, d, at, t, V, U, start, who, sign, m.votes, prob, z, scale, H, M, seen, queue, shift, q)
            cand = np.concatenate([[[0, m.width[0] - 1, 0]], m.src[g], m.draw(l, wires, inputs)])  # constant, own wires, new ones
            I = V[m.rows(l, m.src[g])] ^ m.N[g].astype(np.uint8)[:, None, None]
            Q = swaps(I.reshape(K, -1), V[m.rows(l, cand)].reshape(len(cand), -1), U[copies - d].ravel(), int(m.t[g]), q.ravel())
            i, j, a = np.unravel_index(Q.argmax(), Q.shape)
            if Q[i, j, a] > 0:
                plans.append((Q[i, j, a], g, i, cand[j % len(cand)], j // len(cand), a - 1))
        plans.sort(key=lambda p: -p[0])

        def change(some):
            """Loss with these changes made, and what the gates were before"""
            old = [(g, m.src[g].copy(), m.N[g].copy(), m.t[g]) for _, g, *_ in some]
            for _, g, i, wire, turned, a in some:
                m.src[g, i], m.N[g, i] = wire, turned
                m.t[g] += a
            return refresh([g for _, g, *_ in some]), old

        def back(old):
            for g, *o in old:
                m.src[g], m.N[g], m.t[g] = o
            return refresh([g for g, *_ in old])

        def refresh(gates):
            for g in gates:
                c = m.copies(g) - d
                W[c], N[c], t[c] = m.rows(m.layer[g], m.src[g]).T, m.N[g], m.t[g]
            forward(d, at, W, N, t, V, U, m.votes, S, min(m.layer[g] for g in gates))
            return softmax(S.astype(np.int64), z, scale, prob)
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
    for way in ('first', 'best', 'votes', 'small'):  # asserts inside that the walk gives the loss of the changed circuit
        learn(m, X, y, 30, 5, 20, way=way)
    assert (m.run(X)[:, 7] == direct(7)[0]).all()
    learn(m, X, y, 200, 3, 20)
    assert (m.run(X)[:, 7] == direct(7)[0]).all()
    print(f'learning: {100 * (m.run(X).argmax(0) != y).mean():.0f}% wrong on 40 random examples')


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
    p.add_argument('--way', choices=['first', 'best', 'votes', 'small'], help='choose and test changes gate by gate, see one_by_one. Default: as before')
    p.add_argument('--seconds', type=float, default=0, help='run for this much processor time instead of --steps')
    p.add_argument('--tries', type=int, default=8, help='options per gate with --way')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        X, y, Xt, yt = load(a.encoding, a.examples, a.data)
        X, Xt = constant(X), constant(Xt)
        for seed in a.seeds:
            start = time.perf_counter()
            m = Counting(len(X), LENGTH, [tuple(int(v) for v in l.split(':')) for l in a.layers], a.votes, 10, np.random.default_rng(seed), a.wires)
            wrong = lambda x, z: 100 * float((m.run(x).argmax(0) != z).mean())
            seen = []
            say = lambda s, loss, kept: seen.append(kept) or print(f'  step {s}: loss {loss:.3f}, kept {np.mean(seen[-a.steps // 10:]):.1f} per step, none in {100 * np.mean(np.array(seen[-a.steps // 10:]) == 0):.0f}%, test {wrong(Xt, yt):.1f}%, {time.perf_counter() - start:.0f} s', flush=True) if a.verbose and s % (a.steps // 10) == 0 else seen.append(kept)
            learn(m, X, y, a.steps, a.pick, a.candidates, a.batch, a.inputs, a.sharp0, a.sharp, a.single, say, a.way, a.tries, a.seconds)
            print(f'positions {m.P[1:]} | seed {seed} | wrong: train {wrong(X, y):5.1f}% test {wrong(Xt, yt):5.1f}% | {len(m.t)} shared gates with {a.wires} wires | steps without a change {' '.join(f'{100 * np.mean(np.array(k) == 0):.0f}' for k in np.array_split(seen, 5))}%{f' | {len(seen)} steps' if a.seconds else ''} | {time.perf_counter() - start:.0f} s', flush=True)
