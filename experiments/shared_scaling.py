"""
Sharing gates across positions, on MNIST-1D: the circuit counterpart of a convolution.

One circuit looks at a window of the curve and votes for the ten classes. The same circuit is
applied at every position and all votes are added up. The descent needs no new idea: a pair of
(example, position) is simply a case. A flip of one gate at one position changes the counts of
that example, and the structure gradient sums over all cases as before. That sum treats the
positions as independent, so a step is still only kept if the real loss goes down.

The loss is the usual cross entropy of the counts, since only the comparison of classes matters
when most positions see nothing of interest. --window 40 has one position: no sharing.

  python shared_scaling.py check
  python shared_scaling.py learn --window 16 --gates 512
"""
import argparse
import time

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

from scaling import Circuit, follow, forward, liveness, mnist1d, propose, readers


@njit(parallel=True, cache=True, fastmath=True)
def pool(S, P, out):
    for j in prange(len(S)):
        for e in range(out.shape[1]):
            out[j, e] = S[j, e * P:(e + 1) * P].sum()


@njit(parallel=True, cache=True, fastmath=True)
def softmax(Z, y, scale, prob):
    """Class probabilities for the counts Z, returns the cross entropy"""
    loss = 0.
    for e in prange(Z.shape[1]):
        top, total = Z[:, e].max(), 0.
        for j in range(len(Z)):
            prob[j, e] = np.exp(np.float32(Z[j, e] - top) * scale)
            total += prob[j, e]
        for j in range(len(Z)):
            prob[j, e] /= total
        loss += np.log(total) - (Z[y[e], e] - top) * scale
    return loss


@njit(parallel=True, cache=True, fastmath=True)
def effects(d, at, A, B, T, V, live, todo, votes, P, prob, y, scale, D, moved, queue, shift, q, row=None):
    """
    q[g, c]: loss with output 0 minus loss with output 1, by flipping gate g in case c for real.
    row: q has rows only for the gates to do, gate g is in row[g]
    """
    start, who = readers(d, A, B, T, live, len(V))
    J, C, m = len(prob), V.shape[1], 2 * votes
    gold = np.zeros((len(D), C), np.float32)
    G = np.exp(np.arange(-m, m + 1).astype(np.float32) * scale) - 1
    for g in prange(d, len(V)):
        if not todo[g]:
            continue
        i, touched = get_thread_id(), np.zeros(J, np.bool_)
        follow(d, at, A, B, T, V, start, who, g, votes, D[i], moved[i], queue[i], shift[i], touched)
        r, v = q[g - d if row is None else row[g - d]], V[g]
        r[:] = 0
        some = np.zeros(C, np.uint8)
        for j in range(J):
            if touched[j]:
                for e in range(C // P):
                    pj, right = prob[j, e], scale * np.float32(y[e] == j)
                    for c in range(e * P, (e + 1) * P):
                        z = shift[i, j, c]
                        if z:
                            r[c] += pj * G[z + m]
                            some[c] = 1
                            gold[i, c] += right * z
        for c in range(C):
            if some[c]:
                r[c] = np.log1p(r[c]) - gold[i, c]
                gold[i, c] = 0
                if not v[c]:
                    r[c] = -r[c]


def windows(X, bits, window, stride=1):
    """(inputs of the window, examples x positions)"""
    X = X.reshape(bits, 40, -1)
    starts = range(0, 41 - window, stride)
    return np.stack([X[:, p:p + window] for p in starts], -1).reshape(bits * window, -1), len(starts)


def counts(c, X, P):
    out = []
    for part in np.array_split(np.arange(X.shape[1] // P), 16):
        Z = X[:, part[0] * P:(part[-1] + 1) * P]
        V, S = np.zeros((c.at[-1], Z.shape[1]), np.uint8), np.zeros((c.J, Z.shape[1]), np.int16)
        V[:c.d] = Z
        forward(c.d, c.at, c.A, c.B, c.T, V, c.votes, S)
        out.append(S.reshape(c.J, len(part), P).sum(2))
    return np.concatenate(out, 1)


def learn(c, X, y, P, rng, steps, wires=128, heat=.3, sharp0=.03, sharp=1., ratio=.5, pick=0, watch=None):
    """pick: score only so many random gates per step and let all of them move; 0: score all, move the share `ratio`"""
    d, at, K, J, votes, C = c.d, c.at, c.K, c.J, c.votes, X.shape[1]
    n = get_num_threads()
    V, S, live = np.zeros((at[-1], C), np.uint8), np.zeros((J, C), np.int16), np.zeros(at[-1], bool)
    V[:d] = X
    Z, prob, q = np.zeros((J, C // P), np.int64), np.zeros((J, C // P), np.float32), np.zeros((K, C), np.float32)
    D, moved, queue, shift = np.zeros((n, at[-1], C), np.uint8), np.zeros((n, at[-1]), np.uint8), np.zeros((n, at[-1]), np.int64), np.zeros((n, J, C), np.int16)
    gain, wire, table = np.zeros(K, np.float32), np.zeros(K, np.int64), np.zeros(K, np.int64)
    for step in range(steps):
        f = step / steps
        scale = np.float32(sharp0 * (sharp / sharp0) ** min(1., f / .8) / (votes * P) ** .5)
        h = heat * 2 * scale * max(0., 1 - f / .8)
        liveness(d, at, c.A, c.B, c.T, live)
        dead = np.flatnonzero(~live[d:])
        c.A[dead], c.B[dead], c.T[dead] = rng.integers(0, c.below[dead]), rng.integers(0, c.below[dead]), rng.integers(1, 15, len(dead))
        forward(d, at, c.A, c.B, c.T, V, votes, S)
        pool(S, P, Z)
        before, old = softmax(Z, y, scale, prob), (c.A.copy(), c.B.copy(), c.T.copy())
        todo = live
        if pick:
            todo = np.zeros_like(live)
            todo[rng.choice(d + np.flatnonzero(live[d:]), min(pick, int(live[d:].sum())), replace=False)] = True
        side = rng.integers(0, 2, K)
        effects(d, at, c.A, c.B, c.T, V, live, todo, votes, P, prob, y, scale, D, moved, queue, shift, q)
        propose(d, at, c.A, c.B, c.T, V, todo, q, wires, 0., h, rng.integers(1, 2 ** 62, K), gain, wire, table, side)
        order = np.argsort(-gain)[:pick or max(1, int(ratio * live[d:].sum() * (1 - f) + .5))]
        order = order[gain[order] > 0]
        while len(order):
            g, s, t = order, side[order], table[order]
            c.A[g], c.B[g] = np.where(s == 0, wire[g], c.A[g]), np.where(s == 1, wire[g], c.B[g])
            c.T[g] = np.where(s == 0, t, (t & 9) | ((t & 2) << 1) | ((t & 4) >> 1))
            forward(d, at, c.A, c.B, c.T, V, votes, S)
            pool(S, P, Z)
            if softmax(Z, y, scale, prob) <= before + h:
                break
            c.A[:], c.B[:], c.T[:] = old
            order = order[:len(order) // 2]
        if watch:
            watch(step, len(order))
    return liveness(d, at, c.A, c.B, c.T, live)


def check():
    """Every flip of one gate at one position against a separate evaluation"""
    rng = np.random.default_rng(0)
    E, P, J, d, scale = 12, 5, 4, 10, np.float32(.4)
    X, y = rng.integers(0, 2, (d, E * P)).astype(np.uint8), rng.integers(0, J, E)
    tried = 0
    for _ in range(3):
        c = Circuit(d, J, 20, 4, rng)

        def loss(change=None):
            V = list(X.astype(int))
            for k in range(c.K):
                v = c.T[k] >> (V[c.A[k]] + 2 * V[c.B[k]]) & 1
                if change and change[0] == k:
                    v = v.copy()
                    v[change[1]] = change[2]
                V.append(v)
            Z = (2 * np.stack(V[-J * c.votes:]) - 1).reshape(J, c.votes, E, P).sum((1, 3)) * float(scale)
            return float((np.log(np.exp(Z).sum(0)) - Z[y, np.arange(E)]).sum())
        n, C, top = get_num_threads(), E * P, c.at[-1]
        V, S, live = np.zeros((top, C), np.uint8), np.zeros((J, C), np.int16), np.zeros(top, bool)
        V[:d] = X
        forward(d, c.at, c.A, c.B, c.T, V, c.votes, S)
        liveness(d, c.at, c.A, c.B, c.T, live)
        Z, prob, q = np.zeros((J, E), np.int64), np.zeros((J, E), np.float32), np.zeros((c.K, C), np.float32)
        pool(S, P, Z)
        assert abs(softmax(Z, y, scale, prob) - loss()) < 1e-3
        effects(d, c.at, c.A, c.B, c.T, V, live, live, c.votes, P, prob, y, scale, np.zeros((n, top, C), np.uint8), np.zeros((n, top), np.uint8), np.zeros((n, top), np.int64), np.zeros((n, J, C), np.int16), q)
        for g in np.flatnonzero(live[d:]):
            for i in rng.integers(0, C, 6):
                assert abs(loss((g, i, 0)) - loss((g, i, 1)) - q[g, i]) < 1e-3, (g, i)
                tried += 1
    print(f'{tried} flips of one gate at one position: the effect on the loss is right')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--data', type=int, default=42, help='settings were chosen on 7')
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--bits', type=int, default=8)
    p.add_argument('--window', type=int, nargs='*', default=[16])
    p.add_argument('--stride', type=int, default=1, help='steps between positions')
    p.add_argument('--gates', type=int, nargs='*', default=[512])
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--steps', type=int, default=150)
    p.add_argument('--wires', type=int, default=128)
    p.add_argument('--heat', type=float, default=.3)
    p.add_argument('--sharp0', type=float, default=.03)
    p.add_argument('--sharp', type=float, default=1.)
    p.add_argument('--ratio', type=float, default=.5)
    p.add_argument('--pick', type=int, default=0, help='score and move only so many random gates per step')
    p.add_argument('--shuffled', action='store_true', help='control: the same random order of positions for all curves')
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        X, Y, Xt, Yt = mnist1d(a.examples, a.bits, a.data)
        y, yt = Y.argmax(0), Yt.argmax(0)
        if a.shuffled:
            order = np.random.default_rng(0).permutation(40)
            X, Xt = (x.reshape(a.bits, 40, -1)[:, order].reshape(a.bits * 40, -1) for x in (X, Xt))
        for window in a.window:
            (W, P), (Wt, _) = windows(X, a.bits, window, a.stride), windows(Xt, a.bits, window, a.stride)
            W, Wt = np.ascontiguousarray(W), np.ascontiguousarray(Wt)
            for K in a.gates:
                rows = []
                for seed in a.seeds:
                    rng, start = np.random.default_rng(seed), time.perf_counter()
                    c = Circuit(len(W), 10, K // a.depth, a.depth, rng)
                    size = learn(c, W, y, P, rng, a.steps, a.wires, a.heat, a.sharp0, a.sharp, a.ratio, a.pick)
                    rows.append([100 * float((counts(c, x, P).argmax(0) != z).mean()) for x, z in ((W, y), (Wt, yt))] + [size, time.perf_counter() - start])
                r = np.array(rows)
                print(f'{a.examples} examples{" shuffled" if a.shuffled else ""} | window {window:2} at {P:2} positions | {K:5} gates | wrong: train {r[:, 0].mean():5.1f}% test {r[:, 1].mean():5.1f}% (each {" ".join(f"{x:.1f}" for x in sorted(r[:, 1]))}) | in use {r[:, 2].mean():.0f} | {a.steps} steps{f' of {a.pick} gates' if a.pick else ''}, {r[:, 3].mean():.0f} s', flush=True)
