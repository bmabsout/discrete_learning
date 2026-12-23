"""
What changes when circuits get large? The structure descent of structure_descent.py, made to scale.

A circuit has a fixed number of layers and a growing width, like the usual scaling of neural
networks. A gate reads any two signals of earlier layers. The last layer votes on the outputs.
Two changes keep a step affordable: every gate looks at `wires` random candidates per step instead
of all, and the exact flips follow only the gates that read what changed.

Signals of the derivative: 'exact' flips every gate for real, 'pass' is one backward pass with the
chain rule, which counts twice where paths meet again.

Tasks: 'teacher' is a random circuit of known size, so a perfect answer exists.

  python scaling.py check
  python scaling.py learn --gates 512 2048 --signals pass exact
"""
import argparse
import time

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

from structure_descent import choose, gate, kind


def layers_of(d, width, depth, last):
    """start of each layer among the signals, inputs first"""
    return np.concatenate([[0], d + width * np.arange(depth), [d + width * (depth - 1) + last]])


@njit(parallel=True, cache=True, fastmath=True)
def forward(d, at, A, B, T, V, votes, S):
    for l in range(1, len(at) - 1):
        for k in prange(at[l], at[l + 1]):
            gate(T[k - d], V[A[k - d]], V[B[k - d]], V[k])
    for j in prange(len(S)):
        S[j] = 0
        for k in range(at[-2] + j * votes, at[-2] + (j + 1) * votes):
            for c in range(V.shape[1]):
                S[j, c] += 2 * np.int16(V[k, c]) - 1


@njit(cache=True)
def liveness(d, at, A, B, T, live):
    live[:] = False
    live[at[-2]:] = True
    size = 0
    for k in range(at[-1] - 1, d - 1, -1):
        if live[k]:
            q = kind(T[k - d])
            size += q == 3
            if q & 1:
                live[A[k - d]] = True
            if q & 2:
                live[B[k - d]] = True
    return size


@njit(cache=True)
def readers(d, A, B, T, live, n):
    """Who reads each signal, as one list with offsets"""
    count = np.zeros(n + 1, np.int64)
    for turn in range(2):
        if turn:
            start = np.concatenate((np.zeros(1, np.int64), np.cumsum(count)[:-1]))
            fill, who = start.copy(), np.zeros(count.sum(), np.int64)
        for k in range(len(A)):
            if live[d + k]:
                q = kind(T[k])
                for bit, s in ((1, A[k]), (2, B[k])):
                    if q & bit and not (bit == 2 and q == 3 and A[k] == B[k]):
                        if turn:
                            who[fill[s]] = d + k
                            fill[s] += 1
                        else:
                            count[s] += 1
    return start, who


@njit(cache=True, fastmath=True)
def flip(d, at, A, B, T, V, start, who, g, votes, S, Y, L, D, moved, queue, shift, q):
    """q[c]: loss with output 0 minus loss with output 1 for signal g, by flipping it. Returns the work"""
    C, J, last = V.shape[1], len(Y), at[-2]
    touched = np.zeros(J, np.bool_)
    shift[:] = 0
    D[g] = 1
    moved[g] = 1
    fill = np.zeros(len(at), np.int64)  # changed signals waiting, per layer
    layer = np.searchsorted(at, g, side='right') - 1
    queue[at[layer]] = g
    fill[layer] = 1
    work = 0
    for l in range(layer, len(at) - 1):
        for i in range(fill[l]):
            k = queue[at[l] + i]
            if k != g:
                t = T[k - d]
                a, b, x, y, out = V[A[k - d]], V[B[k - d]], D[A[k - d]], D[B[k - d]], D[k]
                mx, my = np.uint8(moved[A[k - d]] == 1), np.uint8(moved[B[k - d]] == 1)
                c1, c2, c3 = np.uint8((t ^ (t >> 1)) & 1), np.uint8((t ^ (t >> 2)) & 1), np.uint8((t ^ (t >> 1) ^ (t >> 2) ^ (t >> 3)) & 1)
                some = np.uint8(0)
                for c in range(C):
                    u, w = x[c] & mx, y[c] & my
                    out[c] = (c1 & u) ^ (c2 & w) ^ (c3 & ((u & b[c]) ^ (a[c] & w) ^ (u & w)))
                    some |= out[c]
                moved[k] = 1 if some else 2
                work += 1
            if moved[k] == 1:
                for r in who[start[k]:start[k + 1]]:
                    if moved[r] == 0:
                        moved[r] = 3
                        m = np.searchsorted(at, r, side='right') - 1
                        queue[at[m] + fill[m]] = r
                        fill[m] += 1
                if k >= last:
                    j = (k - last) // votes
                    touched[j] = True
                    v, e = V[k], D[k]
                    for c in range(C):
                        shift[j, c] += np.int16(e[c]) * (2 - 4 * np.int16(v[c]))
    for l in range(layer, len(at) - 1):
        for i in range(fill[l]):
            moved[queue[at[l] + i]] = 0
    q[:] = 0
    for j in range(J):
        if touched[j]:
            for c in range(C):
                y = 2 * np.int16(Y[j, c]) - 1
                q[c] += L[y * S[j, c] + votes] - L[y * (S[j, c] + shift[j, c]) + votes]
    v = V[g]
    for c in range(C):
        if v[c]:
            q[c] = -q[c]
    return work


@njit(parallel=True, cache=True)
def exact(d, at, A, B, T, V, live, votes, S, Y, L, D, moved, queue, shift, q):
    start, who = readers(d, A, B, T, live, len(V))
    work = np.zeros(len(A), np.int64)
    for g in prange(d, len(V)):
        if live[g]:
            i = get_thread_id()
            work[g - d] = flip(d, at, A, B, T, V, start, who, g, votes, S, Y, L, D[i], moved[i], queue[i], shift[i], q[g - d])
    return work.sum()


@njit(parallel=True, cache=True, fastmath=True)
def one_pass(d, at, A, B, T, V, live, votes, S, Y, L, q):
    """The same by the chain rule: a signal collects from its readers. First as change if flipped"""
    start, who = readers(d, A, B, T, live, len(V))
    C, last = V.shape[1], at[-2]
    for l in range(len(at) - 2, 0, -1):
        for g in prange(at[l], at[l + 1]):
            e = q[g - d]
            e[:] = 0
            if g >= last:
                j = (g - last) // votes
                for c in range(C):
                    y = 2 * np.int16(Y[j, c]) - 1
                    e[c] = L[y * (S[j, c] + 2 - 4 * np.int16(V[g, c])) + votes] - L[y * S[j, c] + votes]
            for r in who[start[g]:start[g + 1]]:
                k = r - d
                t = T[k]
                c1, c2, c3 = np.uint8((t ^ (t >> 1)) & 1), np.uint8((t ^ (t >> 2)) & 1), np.uint8((t ^ (t >> 1) ^ (t >> 2) ^ (t >> 3)) & 1)
                f = q[k]
                if A[k] == B[k]:
                    for c in range(C):
                        e[c] += f[c] * np.float32(c1 ^ c2 ^ c3)
                else:
                    c0, o = (c1, V[B[k]]) if A[k] == g else (c2, V[A[k]])
                    for c in range(C):
                        e[c] += f[c] * np.float32(c0 ^ (c3 & o[c]))
    for g in prange(d, len(V)):  # now loss with output 0 minus loss with output 1
        e, v = q[g - d], V[g]
        for c in range(C):
            if not v[c]:
                e[c] = -e[c]


@njit(cache=True)
def seed_all(seed):
    np.random.seed(seed)


@njit(parallel=True, cache=True)
def seed_threads(seed):
    for i in prange(get_num_threads()):
        np.random.seed(seed + 7919 * get_thread_id())


@njit(parallel=True, cache=True, fastmath=True)
def propose(d, at, A, B, T, V, live, q, wires, cost, h, noise, gain, wire, table, side):
    """
    The structure gradient for `wires` candidates per gate, shared by blocks of gates so that it
    is a matrix product. Randomness comes in as arrays, so that threads do not matter.
    """
    C, block = V.shape[1], 64
    for l in range(1, len(at) - 1):
        for part in prange((at[l + 1] - at[l] + block - 1) // block):
            lo, hi = at[l] + part * block, min(at[l] + (part + 1) * block, at[l + 1])
            pick = np.empty(wires, np.int64)
            x = np.uint64(noise[lo - d])
            for i in range(wires):  # a small generator of random numbers
                x ^= x << np.uint64(13); x ^= x >> np.uint64(7); x ^= x << np.uint64(17)
                pick[i] = np.int64(x % np.uint64(at[l]))
            F = np.empty((C, wires), np.float32)
            for i in range(wires):
                for c in range(C):
                    F[c, i] = V[pick[i], c]
            q0, q1 = np.empty((hi - lo, C), np.float32), np.empty((hi - lo, C), np.float32)
            for g in range(lo, hi):
                o = V[B[g - d] if side[g - d] == 0 else A[g - d]]
                for c in range(C):
                    q0[g - lo, c] = q[g - d, c]
                    q1[g - lo, c] = q[g - d, c] * o[c]
            P, R = np.dot(q0, F), np.dot(q1, F)
            cand, r = np.empty(wires + 1, np.int64), np.empty((2, wires + 1), np.float32)
            for g in range(lo, hi):
                k = g - d
                gain[k] = 0
                if not live[g]:
                    continue
                now = A[k] if side[k] == 0 else B[k]
                cand[0], cand[1:] = now, pick
                v = V[now]
                r[0, 0] = r[1, 0] = 0
                for c in range(C):
                    r[0, 0] += q0[g - lo, c] * v[c]
                    r[1, 0] += q1[g - lo, c] * v[c]
                r[0, 1:], r[1, 1:] = P[g - lo], R[g - lo]
                all1 = q1[g - lo].sum()
                t = T[k] if side[k] == 0 else (T[k] & 9) | ((T[k] & 2) << 1) | ((T[k] & 4) >> 1)
                gain[k], i, table[k] = pick_best(r[0], r[1], all1, q0[g - lo].sum() - all1, t, cost, h, x ^ np.uint64(k * 2654435761 + 1))
                wire[k] = cand[i]


@njit(cache=True, fastmath=True)
def pick_best(x, y, all1, all0, now, cost, h, state):
    """Best candidate and table, and the gain over the present one (candidate 0)"""
    best, bs, bt, was = np.float32(-1e30), 0, 0, np.float32(0)
    for s in range(len(x)):
        q11, q10 = y[s], x[s] - y[s]
        q01, q00 = all1 - q11, all0 - q10
        gain, t = np.float32(0), 0
        for bit, z in ((1, q00), (2, q10), (4, q01), (8, q11)):
            if z > 0:
                gain += z
                t |= bit
        if cost > 0 and kind(t) == 3:
            gain -= cost
            for u, z in ((0, np.float32(0)), (15, q00 + q01 + q10 + q11), (10, q10 + q11), (5, q00 + q01), (12, q01 + q11), (3, q00 + q10)):
                if z > gain:
                    gain, t = z, u
        if s == 0:
            was = (q00 if now & 1 else 0) + (q10 if now & 2 else 0) + (q01 if now & 4 else 0) + (q11 if now & 8 else 0)
            if kind(now) == 3:
                was -= cost
        if h > 0:
            state ^= state << np.uint64(13); state ^= state >> np.uint64(7); state ^= state << np.uint64(17)
            gain += np.float32(-np.log(-np.log((np.float64(state >> np.uint64(12)) + .5) / 2. ** 52)) * h)
        if gain > best:
            best, bs, bt = gain, s, t
    return best - was, bs, bt


@njit(parallel=True, cache=True, fastmath=True)
def total_loss(S, Y, L, votes):
    e = 0.
    for j in prange(len(Y)):
        for c in range(Y.shape[1]):
            e += L[(2 * np.int16(Y[j, c]) - 1) * S[j, c] + votes]
    return e


class Circuit:
    def __init__(self, d, J, width, depth, rng):
        self.d, self.J, self.votes = d, J, max(1, width // J) | 1  # odd, so that a vote cannot tie
        self.at = layers_of(d, width, depth, J * self.votes)
        self.K = self.at[-1] - d
        self.below = np.repeat(self.at[1:-1], np.diff(self.at)[1:])  # a gate reads signals under this
        self.A, self.B, self.T = rng.integers(0, self.below), rng.integers(0, self.below), rng.integers(1, 15, self.K)

    def votes_for(self, X):
        out = []
        for part in np.array_split(np.arange(X.shape[1]), max(1, X.shape[1] // 512)):
            V, S = np.zeros((self.at[-1], len(part)), np.uint8), np.zeros((self.J, len(part)), np.int16)
            V[:self.d] = X[:, part]
            forward(self.d, self.at, self.A, self.B, self.T, V, self.votes, S)
            out.append(S)
        return np.concatenate(out, 1)

    def loss_table(self, sharp):
        m = np.arange(-self.votes, self.votes + 1)
        return np.log1p(np.exp(-m * sharp / self.votes ** .5)).astype(np.float32)


def learn(c, X, Y, rng, signal='pass', steps=300, seconds=None, batch=512, wires=128, price=0., heat=.3, sharp=1., ratio=.2, sharp0=None, watch=None):
    """Learns the circuit c in place. watch(step share) is called now and then. Returns facts about the run"""
    d, at, K, J, votes = c.d, c.at, c.K, c.J, c.votes
    C, N, threads = min(batch, X.shape[1]), X.shape[1], get_num_threads()
    V, S, live = np.zeros((at[-1], C), np.uint8), np.zeros((J, C), np.int16), np.zeros(at[-1], bool)
    q = np.zeros((K, C), np.float32)
    if signal == 'exact':
        D, moved, queue, shift = np.zeros((threads, at[-1], C), np.uint8), np.zeros((threads, at[-1]), np.uint8), np.zeros((threads, at[-1]), np.int64), np.zeros((threads, J, C), np.int16)
    gain, wire, table = np.zeros(K, np.float32), np.zeros(K, np.int64), np.zeros(K, np.int64)
    start, taken, step, f = time.perf_counter(), 0, 0, 0.
    while f < 1:
        now = sharp0 * (sharp / sharp0) ** min(1., f / .8) if sharp0 else sharp  # from a coarse to a sharp count
        L, unit = c.loss_table(now), 2 * now / votes ** .5  # unit: what one vote is worth in one case
        h, cost = heat * unit * max(0., 1 - f / .8), price * unit * min(1., max(0., (f - .4) / .4))
        pick = rng.integers(0, N, C) if C < N else np.arange(N)
        V[:d], y = X[:, pick], np.ascontiguousarray(Y[:, pick])
        liveness(d, at, c.A, c.B, c.T, live)
        dead = np.flatnonzero(~live[d:])  # unused gates are free trial structure
        c.A[dead], c.B[dead], c.T[dead] = rng.integers(0, c.below[dead]), rng.integers(0, c.below[dead]), rng.integers(1, 15, len(dead))
        forward(d, at, c.A, c.B, c.T, V, votes, S)
        if signal == 'exact':
            exact(d, at, c.A, c.B, c.T, V, live, votes, S, y, L, D, moved, queue, shift, q)
        else:
            one_pass(d, at, c.A, c.B, c.T, V, live, votes, S, y, L, q)
        side = rng.integers(0, 2, K)
        propose(d, at, c.A, c.B, c.T, V, live, q, wires, cost, h, rng.integers(1, 2 ** 62, K), gain, wire, table, side)
        n = int(live[d:].sum())
        order = np.argsort(-gain)
        order = order[:max(1, int(ratio * n * (1 - f) + .5))]
        order = order[gain[order] > 0]
        size = liveness(d, at, c.A, c.B, c.T, live)
        before, old = total_loss(S, y, L, votes) + cost * size, (c.A.copy(), c.B.copy(), c.T.copy())
        while len(order):  # half as many changes until the loss really goes down
            g, s = order, side[order]
            t = table[g]
            c.A[g], c.B[g] = np.where(s == 0, wire[g], c.A[g]), np.where(s == 1, wire[g], c.B[g])
            c.T[g] = np.where(s == 0, t, (t & 9) | ((t & 2) << 1) | ((t & 4) >> 1))
            size = liveness(d, at, c.A, c.B, c.T, live)
            forward(d, at, c.A, c.B, c.T, V, votes, S)
            if total_loss(S, y, L, votes) + cost * size <= before + h:
                break
            c.A[:], c.B[:], c.T[:] = old
            order = order[:len(order) // 2]
        taken += len(order)
        step += 1
        f = max(step / steps if steps else 0, (time.perf_counter() - start) / seconds if seconds else 0)
        if watch:
            watch(step, f)
    return {'steps': step, 'seconds': time.perf_counter() - start, 'taken': taken, 'size': liveness(d, at, c.A, c.B, c.T, live)}


def signal_quality(c, X, Y, rng, sharp=1., batch=512):
    """How good one pass is on this circuit, against real flips: (correlation, share of wrong signs, gates followed per flip)"""
    pick = rng.permutation(X.shape[1])[:batch]
    C, d, at, threads = len(pick), c.d, c.at, get_num_threads()
    V, S, live, L = np.zeros((at[-1], C), np.uint8), np.zeros((c.J, C), np.int16), np.zeros(at[-1], bool), c.loss_table(sharp)
    V[:d], y = X[:, pick], np.ascontiguousarray(Y[:, pick])
    forward(d, at, c.A, c.B, c.T, V, c.votes, S)
    liveness(d, at, c.A, c.B, c.T, live)
    e, p = np.zeros((c.K, C), np.float32), np.zeros((c.K, C), np.float32)
    work = exact(d, at, c.A, c.B, c.T, V, live, c.votes, S, y, L, np.zeros((threads, at[-1], C), np.uint8), np.zeros((threads, at[-1]), np.uint8), np.zeros((threads, at[-1]), np.int64), np.zeros((threads, c.J, C), np.int16), e)
    one_pass(d, at, c.A, c.B, c.T, V, live, c.votes, S, y, L, p)
    inner = np.flatnonzero(live[d:at[-2]])
    a, b = e[inner].ravel(), p[inner].ravel()
    on = (a != 0) | (b != 0)
    return float(np.corrcoef(a, b)[0, 1]), float((np.sign(a) != np.sign(b))[on].mean()), work / max(1, live[d:].sum())


def teacher(d, J, gates, count, seed, depth=5):
    """A random circuit with balanced outputs that are not close to a single input or to each other"""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (d, count)).astype(np.uint8)
    both = np.array([t for t in range(16) if kind(t) == 3])
    width = gates // depth
    V, lo = list(X.astype(bool)), 0
    for l in range(depth):
        hi, new = len(V), []
        for _ in range(width):  # at least one input from the layer before, so that depth counts
            while True:
                a, b, t = rng.integers(lo, hi), rng.integers(0, hi), int(rng.choice(both))
                v = (t >> (V[a] + 2 * V[b].astype(int)) & 1).astype(bool)
                if .25 < v.mean() < .75 and a != b:
                    break
            new.append(v)
        lo, V = hi, V + new
    signs, out = [2. * x - 1 for x in X], []
    for v in V[lo:]:
        z = 2. * v - 1
        if len(out) < J and max(abs((z * w).mean()) for w in signs) < .6:
            out.append(v)
            signs.append(z)
    assert len(out) == J, f'only {len(out)} useful outputs, use a wider teacher'
    return X, np.array(out, np.uint8)


def wrong(c, X, Y):
    return 100 * float(((c.votes_for(X) > 0) != Y).mean())


def check():
    rng = np.random.default_rng(0)
    X, Y = teacher(12, 4, 60, 300, 1)
    tried = 0
    for signal in ('exact', 'pass'):
        for _ in range(3):
            c = Circuit(12, 4, 20, 4, rng)
            c.T[:] = rng.integers(0, 16, c.K)
            L, V, S, live = c.loss_table(1.), np.zeros((c.at[-1], 300), np.uint8), np.zeros((4, 300), np.int16), np.zeros(c.at[-1], bool)
            V[:12] = X
            forward(12, c.at, c.A, c.B, c.T, V, c.votes, S)

            def plain(change=None):  # separate evaluation, returns the loss per case
                Z = list(X.astype(int))
                for k in range(c.K):
                    Z.append(c.T[k] >> (Z[c.A[k]] + 2 * Z[c.B[k]]) & 1 if change is None or k != change[0] else np.full(300, change[1]))
                M = 2 * np.stack(Z[c.at[-2]:]).reshape(4, c.votes, 300).sum(1) - c.votes
                return sum(L[(2 * Y[j].astype(int) - 1) * M[j] + c.votes] for j in range(4))
            liveness(12, c.at, c.A, c.B, c.T, live)
            q, n = np.zeros((c.K, 300), np.float32), get_num_threads()
            if signal == 'exact':
                exact(12, c.at, c.A, c.B, c.T, V, live, c.votes, S, Y, L, np.zeros((n, c.at[-1], 300), np.uint8), np.zeros((n, c.at[-1]), np.uint8), np.zeros((n, c.at[-1]), np.int64), np.zeros((n, 4, 300), np.int16), q)
            else:  # a tree has no paths that meet again, there one pass must be exact: give every signal one reader
                c.at = c.at
                used = set()
                for k in range(c.K - 1, -1, -1):
                    free = [s for s in range(12, c.below[k]) if s not in used]
                    a = free.pop(rng.integers(len(free))) if free else 0
                    b = free.pop(rng.integers(len(free))) if free else 1
                    c.A[k], c.B[k] = a, b
                    used |= {a, b}
                forward(12, c.at, c.A, c.B, c.T, V, c.votes, S)
                liveness(12, c.at, c.A, c.B, c.T, live)
                one_pass(12, c.at, c.A, c.B, c.T, V, live, c.votes, S, Y, L, q)
            for g in np.flatnonzero(live[12:]):
                assert np.abs(plain((g, 0)) - plain((g, 1)) - q[g]).max() < 1e-4, (signal, g)
                tried += 1
        print(f'{signal}: the effect of a flip is right for all gates and cases ({tried} gates so far)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--inputs', type=int, default=24)
    p.add_argument('--outputs', type=int, default=8)
    p.add_argument('--teacher', type=int, default=100, help='gates of the random circuit to learn')
    p.add_argument('--examples', type=int, default=8192)
    p.add_argument('--gates', type=int, nargs='*', default=[512])
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--signals', nargs='*', default=['pass'])
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--wires', type=int, default=128)
    p.add_argument('--price', type=float, default=0.)
    p.add_argument('--heat', type=float, default=.3)
    p.add_argument('--sharp', type=float, default=1.)
    p.add_argument('--ratio', type=float, default=.2)
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        for seed in a.seeds:
            X, Y = teacher(a.inputs, a.outputs, a.teacher, a.examples + 4096, seed)
            X, Y, Xt, Yt = X[:, :a.examples], Y[:, :a.examples], X[:, a.examples:], Y[:, a.examples:]
            for K in a.gates:
                for signal in a.signals:
                    rng = np.random.default_rng(seed)
                    c = Circuit(a.inputs, a.outputs, K // a.depth, a.depth, rng)
                    info = learn(c, X, Y, rng, signal, a.steps, None, a.batch, a.wires, a.price, a.heat, a.sharp, a.ratio)
                    corr, sign, cone = signal_quality(c, X, Y, rng, a.sharp)
                    print(f'teacher {a.teacher} seed {seed} | {K:6} gates {signal:5} | wrong bits: train {wrong(c, X, Y):5.2f}% test {wrong(c, Xt, Yt):5.2f}% | in use {info["size"]} | {info["seconds"]:.1f} s, {1000 * info["seconds"] / info["steps"]:.0f} ms a step | one pass against real flips: correlation {corr:.2f}, wrong sign {100 * sign:.0f}%, a flip reaches {cone:.0f} gates', flush=True)
