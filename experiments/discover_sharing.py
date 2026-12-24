"""
Can the descent discover that gates should be shared across positions?

As in shared_scaling.py a circuit looks at a window of the curve at every position and all votes
are added up. But here every position has its own gates and wires. Besides these there is one
common pattern, and at every position a gate either follows the pattern or deviates. Describing a
deviation costs ln(16 * wires^2) nats, what it takes to name a gate type and two wires, and the
objective is loss + description. Nothing else favours sharing, and at the start nothing is shared.

One move for a gate takes the exact effects of its flips at all positions. With F_p[w] the gain at
position p if the pattern becomes w, and O_p the best gain of a change of its own, it picks the w with
the largest  sum over p of max(F_p[w], O_p - price),  and every position takes the better side.

  python discover_sharing.py check
  python discover_sharing.py learn --price 1 [--shuffled]
"""
import argparse
import time

import numpy as np
from numba import get_num_threads, njit

from scaling import Circuit, forward, kind, liveness, mnist1d
from shared_scaling import effects, softmax, windows

TABLES = np.array([[t >> i & 1 for t in range(16)] for i in range(4)], np.float32)  # quadrant i + 2 j


@njit(cache=True, fastmath=True)
def quadrants(V, wires, o, q):
    """sum of q over the cases with wire = i and o = j, as columns i + 2 j"""
    C, out = len(q), np.empty((len(wires), 4), np.float32)
    q1, all0, all1 = np.empty(C, np.float32), np.float32(0), np.float32(0)
    for c in range(C):
        q1[c] = q[c] * o[c]
        all0 += q[c]
        all1 += q1[c]
    for s in range(len(wires)):
        v, x, y = V[wires[s]], np.float32(0), np.float32(0)
        for c in range(C):
            m = np.float32(v[c])
            x += q[c] * m
            y += q1[c] * m
        out[s, 3], out[s, 1], out[s, 2], out[s, 0] = y, x - y, all1 - y, all0 - all1 - (x - y)
    return out


def swap(t):
    """The table of a gate if its two inputs change places"""
    return (t & 9) | ((t & 2) << 1) | ((t & 4) >> 1)


class Shared:
    """Row P of A, B, T is the pattern, rows 0 to P - 1 are the positions; own: which gates deviate"""

    def __init__(self, d, J, width, depth, P, rng):
        self.c, self.P = Circuit(d, J, width, depth, rng), P
        K, below = self.c.K, self.c.below
        self.A, self.B, self.T = (rng.integers(0, below, (P + 1, K)), rng.integers(0, below, (P + 1, K)), rng.integers(1, 15, (P + 1, K)))
        self.own = np.ones((P, K), bool)
        self.word = np.log(16. * below ** 2)  # nats to describe one gate
        self.free = False  # True: only deviations cost, the gates of the pattern do not
        self.V, self.S = None, None

    def run(self, X):
        """X (inputs, examples, positions). Returns the counts"""
        c, E = self.c, X.shape[1]
        V, S = np.zeros((self.P, c.at[-1], E), np.uint8), np.zeros((self.P, c.J, E), np.int16)
        for p in range(self.P):
            V[p, :c.d] = X[:, :, p]
            forward(c.d, c.at, self.A[p], self.B[p], self.T[p], V[p], c.votes, S[p])
        self.V, self.S = V, S
        return S.sum(0, dtype=np.int64)

    def rerun(self, live):
        c = self.c
        for p in range(self.P):
            forward(c.d, c.at, self.A[p], self.B[p], self.T[p], self.V[p], c.votes, self.S[p])
            liveness(c.d, c.at, self.A[p], self.B[p], self.T[p], live[p])
        return self.S.sum(0, dtype=np.int64)

    def description(self, live):
        use = live[:, self.c.d:]
        return float((self.word * (use & self.own).sum(0)).sum() + (0 if self.free else self.word[(use & ~self.own).any(0)].sum()))


def learn(m, X, y, rng, steps, pick=4, wires=128, price=1., sharp0=.03, sharp=1., ramp=False, together=False, watch=None):
    """ramp: the price grows in step with how sharply votes count, so that loss and price keep the same unit"""
    full = price
    if together:  # start with one circuit for all positions instead of one for each, and let gates split off
        m.own[:] = False
        m.A[:], m.B[:], m.T[:] = m.A[m.P], m.B[m.P], m.T[m.P]
    c, P, E, n = m.c, m.P, X.shape[1], get_num_threads()
    d, at, K, J = c.d, c.at, c.K, c.J
    live, prob = np.zeros((P, at[-1]), bool), np.zeros((J, E), np.float32)
    D, moved, queue, shift = np.zeros((n, at[-1], E), np.uint8), np.zeros((n, at[-1]), np.uint8), np.zeros((n, at[-1]), np.int64), np.zeros((n, J, E), np.int16)
    q = np.zeros((P, K, E), np.float32)
    m.run(X)
    for step in range(steps):
        f = step / steps
        scale = np.float32(sharp0 * (sharp / sharp0) ** min(1., f / .8) / (c.votes * P) ** .5)
        if ramp:
            price = full * (sharp0 / sharp) ** (1 - min(1., f / .8))
        for p in range(P):
            liveness(d, at, m.A[p], m.B[p], m.T[p], live[p])
        dead = np.flatnonzero(~live[:, d:].any(0))  # free trial structure, half of it shared, half not
        size = (P + 1, len(dead))
        m.A[:, dead], m.B[:, dead], m.T[:, dead] = rng.integers(0, c.below[dead], size), rng.integers(0, c.below[dead], size), rng.integers(1, 15, size)
        same = rng.random(len(dead)) < (1 if together else .5)
        m.own[:, dead] = ~same
        for w in (m.A, m.B, m.T):
            w[:P, dead[same]] = w[P, dead[same]]
        Z = m.rerun(live)
        before = softmax(Z, y, scale, prob) + price * m.description(live)
        used = np.flatnonzero(live[:, d:].any(0))
        gates = rng.choice(used, min(pick, len(used)), replace=False)
        plans = []
        for p in range(P):
            todo = np.zeros(at[-1], bool)
            todo[d + gates] = live[p, d + gates]
            effects(d, at, m.A[p], m.B[p], m.T[p], m.V[p], live[p], todo, c.votes, 1, prob, y, scale, D, moved, queue, shift, q[p])
        for g in gates:
            side = rng.integers(2)
            W, O = (m.A, m.B) if side == 0 else (m.B, m.A)
            cand = np.concatenate([[W[P, g]], rng.integers(0, c.below[g], wires)])
            at_work = np.flatnonzero(live[:, d + g])
            F, own = np.zeros((len(at_work), len(cand), 16), np.float32), []
            for i, p in enumerate(at_work):
                V, r = m.V[p], q[p, g]
                F[i] = quadrants(V, cand, V[O[P, g]], r) @ TABLES
                cand_p = cand.copy()
                cand_p[0] = W[p, g]
                Q = quadrants(V, cand_p, V[O[p, g]], r) @ TABLES
                w = np.unravel_index(Q.argmax(), Q.shape)
                own.append((Q[w], cand_p[w[0]], w[1]))
            word = price * m.word[g]
            alone = np.array([o[0] for o in own]) - word
            value = np.maximum(F, alone[:, None, None]).sum(0) - (0 if m.free else word)  # the pattern itself has to be described too
            w = np.unravel_index(value.argmax(), value.shape)
            follow = F[:, w[0], w[1]] >= alone if value[w] > alone.sum() else np.zeros(len(at_work), bool)
            plans.append((g, side, cand[w[0]], w[1], at_work, follow, own))
        while plans:
            old = m.A.copy(), m.B.copy(), m.T.copy(), m.own.copy()
            for g, side, wire, table, at_work, follow, own in plans:
                W, O = (m.A, m.B) if side == 0 else (m.B, m.A)
                keep = np.flatnonzero(~m.own[:, g])  # unused there, follows the pattern as before
                W[P, g], m.T[P, g] = wire, table if side == 0 else swap(table)
                m.own[at_work, g] = ~follow
                for p in np.union1d(keep[~np.isin(keep, at_work)], at_work[follow]):
                    m.A[p, g], m.B[p, g], m.T[p, g] = m.A[P, g], m.B[P, g], m.T[P, g]
                for i in np.flatnonzero(~follow):
                    p = at_work[i]
                    W[p, g], m.T[p, g] = own[i][1], own[i][2] if side == 0 else swap(own[i][2])
            Z = m.rerun(live)
            if softmax(Z, y, scale, prob) + price * m.description(live) <= before + 1e-3:
                break
            m.A[:], m.B[:], m.T[:], m.own[:] = old
            plans = plans[:len(plans) // 2]
        if watch:
            watch(step, live)
    for p in range(P):
        liveness(d, at, m.A[p], m.B[p], m.T[p], live[p])
    return live


def shared_part(m, live):
    """Share of the gates at work that follow the pattern"""
    use = live[:, m.c.d:]
    return 100 * float((use & ~m.own).sum() / use.sum())


def check():
    rng = np.random.default_rng(0)
    X, y = rng.integers(0, 2, (10, 60, 5)).astype(np.uint8), rng.integers(0, 4, 60)
    m, bad = Shared(10, 4, 20, 4, 5, rng), []

    def watch(step, live):
        m.rerun(live)  # after a refused step the signals are only refreshed at the next one
        for p in range(5):  # followers equal the pattern, and the stored signals equal a separate evaluation
            f = ~m.own[p]
            assert (m.A[p, f] == m.A[5, f]).all() and (m.B[p, f] == m.B[5, f]).all() and (m.T[p, f] == m.T[5, f]).all()
            V = list(X[:, :, p].astype(int))
            for a, b, t in zip(m.A[p], m.B[p], m.T[p]):
                V.append(t >> (V[a] + 2 * V[b]) & 1)
            bad.append((np.array(V) != m.V[p]).sum())
    learn(m, X, y, rng, 200, 3, 30, watch=watch)
    assert sum(bad) == 0
    V, o, r = rng.integers(0, 2, (6, 50)).astype(np.uint8), rng.integers(0, 2, 50).astype(np.uint8), rng.normal(size=50).astype(np.float32)
    G = quadrants(V, np.arange(6), o, r) @ TABLES
    for s in range(6):
        for t in range(16):
            assert abs(G[s, t] - (r * (t >> (V[s] + 2 * o.astype(int)) & 1)).sum()) < 1e-4
            out, back = t >> (V[s] + 2 * o.astype(int)) & 1, swap(t) >> (o + 2 * V[s].astype(int)) & 1
            assert (out == back).all()
    print('200 steps: followers always equal the pattern, signals equal a separate evaluation, gains are right')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--data', type=int, default=42, help='settings were chosen on 7')
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--window', type=int, default=16)
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--gates', type=int, default=512, help='per position')
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--pick', type=int, default=4)
    p.add_argument('--price', type=float, default=1., help='1: the real length of the description')
    p.add_argument('--ramp', action='store_true', help='raise the price in step with the sharpness of the votes')
    p.add_argument('--flip', type=float, default=0., help='share of input bits flipped at random: harder, but alike at all positions')
    p.add_argument('--free-pattern', action='store_true', help='charge for deviations only')
    p.add_argument('--together', action='store_true', help='start fully shared and let gates split off')
    p.add_argument('--shuffled', action='store_true')
    p.add_argument('--half-shuffled', action='store_true', help='scramble only the second half of the curve')
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        X, Y, Xt, Yt = mnist1d(a.examples, 8, a.data)
        y, yt = Y.argmax(0), Yt.argmax(0)
        if a.shuffled or a.half_shuffled:
            r = np.random.default_rng(0)
            order = r.permutation(40) if a.shuffled else np.concatenate([np.arange(20), 20 + r.permutation(20)])
            X, Xt = (x.reshape(8, 40, -1)[:, order].reshape(320, -1) for x in (X, Xt))
        if a.flip:
            noise = np.random.default_rng(1)
            X, Xt = (x ^ (noise.random(x.shape) < a.flip).astype(np.uint8) for x in (X, Xt))
        (W, P), (Wt, _) = windows(X, 8, a.window, a.stride), windows(Xt, 8, a.window, a.stride)
        W, Wt = W.reshape(len(W), -1, P), Wt.reshape(len(Wt), -1, P)
        for seed in a.seeds:
            rng, start, track = np.random.default_rng(seed), time.perf_counter(), []
            m = Shared(len(W), 10, a.gates // a.depth, a.depth, P, rng)
            m.free = a.free_pattern
            live = learn(m, W, y, rng, a.steps, a.pick, price=a.price, ramp=a.ramp, together=a.together, watch=lambda s, live: track.append(shared_part(m, live)) if s % max(1, a.steps // 8) == 0 else None)
            train, test = (100 * float((m.run(x).argmax(0) != z).mean()) for x, z in ((W, y), (Wt, yt)))
            loss = softmax(m.run(W), y, np.float32(1 / (m.c.votes * P) ** .5), np.zeros((10, len(y)), np.float32))
            each = [100 * float((live[p, m.c.d:] & ~m.own[p]).sum() / live[p, m.c.d:].sum()) for p in range(P)]
            print(f'{"shuffled" if a.shuffled else "half shuffled" if a.half_shuffled else "in order"}{f", {100 * a.flip:g}% of bits flipped" if a.flip else ""} | price {a.price:g}{' ramp' if a.ramp else ''}{', pattern free' if a.free_pattern else ''}{', starts together' if a.together else ''} | seed {seed} | wrong: train {train:5.1f}% test {test:5.1f}% | shared {shared_part(m, live):.0f}% of gates (over time {" ".join(f"{t:.0f}" for t in track)}; per position {" ".join(f"{t:.0f}" for t in each)}) | description {m.description(live):.0f} nats + loss {loss:.0f}, by chance {len(y) * np.log(10):.0f}, objective {a.price * m.description(live) + loss:.0f} | {time.perf_counter() - start:.0f} s', flush=True)
