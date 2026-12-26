"""
Reading along a sequence of any length. A sequence of curves has one label; the classes of the curves are never told.

One reader, the circuit of fast_place.py, is called for every curve and gives P(symbol) for 16 nameless symbols. One
table is called after every curve: next state = table[state, symbol], with 16 nameless states, and the last state says
the label. Everything is judged by the loss -log P(label), summed exactly over all strings of symbols and states:
  gates    A gate gets its exact effect in each case, the rest of the sequence as it is: the likelihood is linear in
           P(symbol | this curve), with weights from a pass forwards and one backwards. A change is made only if the
           exact loss of all sequences does not go up, as in fast_place.py
  tables   first soft, by expectation and maximisation. Then every cell names one state for certain, but for a share eps;
           cells change, states and symbols merge while loss + length falls (length: ln 16 nats for a cell in use)
Short sequences come first. The state after one curve is named like its symbol, which is a free choice of names.

What counts is the distance to the ceiling: the errors that the true rule would make with the same reader. `exact` says
if the learned machine is the true one for sequences of any length, up to the names.

Rules: parity and sum10 (sum of the classes modulo 2 and 10), largest, hidden (a random machine with 6 states and 3
labels, drawn by the data seed), and alternate (add, then subtract, in turn, modulo 10: no loop with 16 states is right).

choose: is there one reader, two in turn or one for each step? And how many tables? In the worlds sum10, alternate and
--mirror (every second curve upside down) it is one and one, two tables in turn, two readers in turn. Each block of sequences is predicted by
a model learned from nothing on the earlier ones; the structure with the fewest nats is chosen.

  python read_loop.py check
  NUMBA_NUM_THREADS=1 python read_loop.py learn --rule sum10 --data 7 --curves 4000
  NUMBA_NUM_THREADS=1 python read_loop.py choose --rule sum10 --reader each --table one --data 7
"""
import argparse
import sys
import time

import numpy as np
from numba import njit
from numba.cpython.unsafe.numbers import trailing_zeros
import fast_place as fp
from fast_place import Fast, GROUP, ONE, pack, take, table_masks, find_cone, best_change, fetch, decide
from scaling import Circuit, curves
import discover_sharing as ds
from input_bits import encode, window_bits

ENCODING = 'levels:16+slope:16:1,2,3+compare:16:2,3,4'
U_, S_ = 16, 17  # symbols; states, the last one is the start and is never entered


def bits(x, parts):
    """Bits (signals, curves, positions) of windows of 8 for each part, thresholds from the curves x, and the place"""
    out = []
    for b in encode(ENCODING, x, parts):
        W, P = window_bits(b, 8, 1)
        W = W.reshape(len(W), -1, P)
        after = (np.arange(P) > np.arange(P - 1)[:, None]).astype(np.uint8)
        out.append(np.concatenate([W, np.broadcast_to(after[:, None], (P - 1, W.shape[1], P))]))
    return out


# ---------- the tasks ----------
def rule(name, data):
    """(next[state, class], label[state], start) of the true machine"""
    if name == 'parity':
        return (np.arange(2)[:, None] + np.arange(10)) % 2, np.arange(2), 0
    if name == 'sum10':
        return (np.arange(10)[:, None] + np.arange(10)) % 10, np.arange(10), 0
    if name == 'largest':
        return np.maximum(np.arange(10)[:, None], np.arange(10)), np.arange(10), 0
    if name == 'alternate':  # state 0-9 before an even step, 10-19 before an odd one
        s, c = np.arange(20)[:, None], np.arange(10)
        return np.where(s < 10, (s + c) % 10 + 10, (s - 10 - c) % 10), np.arange(20) % 10, 0
    assert name == 'hidden'
    rng = np.random.default_rng((data, 4711))
    while True:
        f, o = rng.integers(0, 6, (6, 10)), rng.permutation([0, 0, 1, 1, 2, 2])
        one = set(f[0])
        two = one | set(f[list(one)].ravel())
        same = o[:, None] == o
        for _ in range(2):
            same = same & np.array([[same[f[i], f[j]].all() for j in range(6)] for i in range(6)])
        if len(two) == 6 and same.sum() == 6 and len(np.unique(f, axis=1).T) == 10 and fixed(f, o):
            return f, o, 0


def fixed(f, o):
    """
    Do the labels of all strings of length 2 to 4 leave no other machine with as many states or fewer (state 0 starts)?
    Enough for that: strings of length 2 reach every state, and any two states differ in their label or in a label one
    class later. Then these strings need as many states as there are, and strings of length 3, continued by 0 or 1
    class, say where every class leads from every state. The states after one curve must differ in labels 1 or 2 classes later
    """
    n = len(f)
    if len(set(f[f[0]].ravel())) < n:
        return False
    one = o[f]  # label after one more class
    now = np.concatenate([o[:, None], one], 1)
    later = np.concatenate([one, o[f[f]].reshape(n, -1)], 1)
    return len(np.unique(now, axis=0)) == n and len(np.unique(later, axis=0)) == n


def label(r, classes):
    f, o, s = r
    s = np.full(len(classes), s)
    for c in classes.T:
        s = f[s, c]
    return o[s]


def sequences(y, lengths, rng):
    """All curves once, equally many sequences of each length: (curves (n, longest) with -1, lengths)"""
    n = len(y) // sum(lengths)
    order, out, at = rng.permutation(len(y)), [], 0
    for _ in range(n):
        for k in lengths:
            out.append(np.append(order[at:at + k], np.full(max(lengths) - k, -1)))
            at += k
    out = np.array(out)
    return out, (out >= 0).sum(1)


# ---------- likelihood of the labels ----------
@njit(cache=True)
def forward_losses(Q, T, step, O, seq, n, lab, dirty, old, out):
    """-log P(label) of every sequence. T[k, s, u, s'], step[t] = k. Without a dirty curve the old value stays"""
    S, total = T.shape[1], 0.
    a, b = np.zeros(S), np.zeros(S)
    for i in range(len(seq)):
        some = False
        for t in range(n[i]):
            some |= dirty[seq[i, t]]
        if some:
            a[:] = 0
            a[S - 1] = 1
            for t in range(n[i]):
                q, F = Q[seq[i, t]], T[step[t]]
                b[:] = 0
                for s in range(S):
                    if a[s] > 1e-9:
                        for u in range(len(q)):
                            w = a[s] * q[u]
                            if w > 1e-10:
                                row = F[s, u]
                                for z in range(S):
                                    b[z] += w * row[z]
                a[:] = b
            p = 0.
            for s in range(S):
                p += a[s] * O[s, lab[i]]
            out[i] = -np.log(p + 1e-30)
        else:
            out[i] = old[i]
        total += out[i]
    return total


@njit(cache=True)
def backward(Q, T, step, O, seq, n, lab, C, N, M):
    """C[curve, u] = P(label | this curve is u) / P(label). Expected counts: N[k, s, u, s'] of the steps, M[s, label] at the end"""
    S, U = T.shape[1], T.shape[2]
    N[:] = 0
    M[:] = 0
    a, b, c = np.zeros((seq.shape[1] + 1, S)), np.zeros(S), np.zeros(S)
    for i in range(len(seq)):
        a[:] = 0
        a[0, S - 1] = 1
        for t in range(n[i]):
            q, F = Q[seq[i, t]], T[step[t]]
            for s in range(S):
                if a[t, s] > 1e-9:
                    for u in range(U):
                        w = a[t, s] * q[u]
                        if w > 1e-10:
                            for z in range(S):
                                a[t + 1, z] += w * F[s, u, z]
        p = 1e-30
        for s in range(S):
            b[s] = O[s, lab[i]]
            p += a[n[i], s] * b[s]
        for s in range(S):
            M[s, lab[i]] += a[n[i], s] * b[s] / p
        for t in range(n[i] - 1, -1, -1):
            e = seq[i, t]
            q, F, G = Q[e], T[step[t]], N[step[t]]
            c[:] = 0
            C[e] = 0
            for s in range(S):
                for u in range(U):
                    x = 0.
                    for z in range(S):
                        x += F[s, u, z] * b[z]
                    c[s] += q[u] * x
                    if a[t, s] > 1e-9:
                        C[e, u] += a[t, s] * x / p
                        w = a[t, s] * q[u] / p
                        if w > 1e-10:
                            for z in range(S):
                                G[s, u, z] += w * F[s, u, z] * b[z]
            b[:] = c


@njit(cache=True)
def hard_losses(Q, F, eps, step, O, seq, n, lab, dirty, old, out):
    """forward_losses for tables that are certain but for eps: next state F[k, s, u], with probability eps any state"""
    S, U, total = F.shape[1], F.shape[2], 0.
    a, b = np.zeros(S), np.zeros(S)
    for i in range(len(seq)):
        some = False
        for t in range(n[i]):
            some |= dirty[seq[i, t]]
        if some:
            q, f = Q[seq[i, 0]], F[step[0]]
            a[:] = eps / (S - 1)
            a[S - 1] = 0
            for u in range(U):
                a[f[S - 1, u]] += (1 - eps) * q[u]
            for t in range(1, n[i]):
                q, f = Q[seq[i, t]], F[step[t]]
                b[:] = eps / (S - 1)
                b[S - 1] = 0
                for s in range(S - 1):
                    w = (1 - eps) * a[s]
                    if w > 1e-9:
                        for u in range(U):
                            b[f[s, u]] += w * q[u]
                a[:] = b
            p = 0.
            for s in range(S):
                p += a[s] * O[s, lab[i]]
            out[i] = -np.log(p + 1e-30)
        else:
            out[i] = old[i]
        total += out[i]
    return total


@njit(cache=True)
def hard_backward(Q, F, eps, step, O, seq, n, lab, C, N, M):
    """backward for such tables. N[k, s, u, s'] counts the certain part only"""
    S, U = F.shape[1], F.shape[2]
    N[:] = 0
    M[:] = 0
    a, b, c = np.zeros((seq.shape[1] + 1, S)), np.zeros(S), np.zeros(S)
    for i in range(len(seq)):
        a[:] = 0
        a[0, S - 1] = 1
        for t in range(n[i]):
            q, f = Q[seq[i, t]], F[step[t]]
            for s in range(S):
                w = (1 - eps) * a[t, s]
                if w > 1e-9:
                    for u in range(U):
                        a[t + 1, f[s, u]] += w * q[u]
            for s in range(S - 1):
                a[t + 1, s] += eps / (S - 1)
        p = 1e-30
        for s in range(S):
            b[s] = O[s, lab[i]]
            p += a[n[i], s] * b[s]
        for s in range(S):
            M[s, lab[i]] += a[n[i], s] * b[s] / p
        for t in range(n[i] - 1, -1, -1):
            e = seq[i, t]
            q, f = Q[e], F[step[t]]
            mean = 0.
            for z in range(S - 1):
                mean += b[z]
            mean *= eps / (S - 1)
            C[e] = mean / p
            for s in range(S):
                x = mean
                w = (1 - eps) * a[t, s] / p
                for u in range(U):
                    v = b[f[s, u]]
                    x += (1 - eps) * q[u] * v
                    if w > 1e-9:
                        C[e, u] += w * v
                        N[step[t], s, u, f[s, u]] += w * q[u] * v
                c[s] = x
            b[:] = c


# ---------- the reader ----------
@njit(cache=True)
def effects(d, last, A, B, T, V, g, cone, n, votes, groups, Q, C, weight, U, have, D, moved, shift, sums, gold, line, G, r, h):
    """
    h[u]: what one curve with symbol u costs in addition.
    r[c]: loss with output 0 minus loss with output 1 of gate g in case c of the batch, the rest of the sequence as it is.
    fast_place.batch_effects for the loss -log sum_u P(u | curve) C[curve, u]
    """
    size, J, P = U.shape[1], Q.shape[1], V.shape[1]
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
        if k >= last:
            j = (k - last) // votes
            touched[j] = True
            s, x_, v = shift[j], D[k - d], U[k]
            for w in range(size):
                x = x_[w]
                while x:
                    i0 = trailing_zeros(x)
                    x &= x - ONE
                    s[64 * w + i0] += np.int16(1) - np.int16(2) * np.int16((v[w] >> np.uint64(i0)) & ONE)
    moved[g] = False
    for i in range(n):
        moved[cone[i]] = False
    sums[:] = 0
    gold[:] = 0
    line[:] = 0
    zero = len(G) // 2
    prob, right = np.empty(64 * row, np.float32), np.empty(64 * row, np.float32)
    for j in range(J):
        if not touched[j]:
            continue
        m = 0
        for s in groups:
            for e in range(64 * GROUP * s, 64 * GROUP * (s + 1)):
                prob[m] = weight[e] * Q[e, j]
                right[m] = prob[m] * C[e, j]  # P(u | curve, label)
                m += 1
        for p in range(P):
            o = p * 64 * row
            z, u, v, k_ = shift[j, o:o + 64 * row], sums[o:o + 64 * row], gold[o:o + 64 * row], line[o:o + 64 * row]
            hj = h[j]
            for m in range(64 * row):
                x = G[z[m] + zero]
                u[m] += prob[m] * x
                v[m] += right[m] * x
                k_[m] += prob[m] * x * hj
        shift[j] = 0
    m = 0
    for s in groups:
        for e in range(64 * GROUP * s, 64 * GROUP * (s + 1)):
            prob[m] = 0
            for j in range(J):
                prob[m] += weight[e] * Q[e, j] * h[j]
            m += 1
    v = U[g]
    for w in range(size):
        for i in range(64 * w, 64 * w + 64):
            b = prob[i % (64 * row)]
            x = np.log1p(sums[i]) - np.log1p(gold[i]) + (b + line[i]) / (1 + sums[i]) - b
            r[i] = x if (v[w] >> np.uint64(i & 63)) & ONE else -x


@njit(cache=True)
def soften(Z, delta, touched, power, Q, out, dirty, E):
    """out[e] = P(symbol | curve e) after the change of the counts, and which curves changed"""
    J, mid = len(Z), len(power) // 2
    for e in range(E):
        some = False
        for j in range(J):
            some |= touched[j] and delta[j, e] != 0
        dirty[e] = some
        if some:
            s = 0.
            for j in range(J):
                x = power[Z[j, e] + (delta[j, e] if touched[j] else 0) + mid]
                out[e, j] = x
                s += x
            for j in range(J):
                out[e, j] /= s
        else:
            for j in range(J):
                out[e, j] = Q[e, j]


class Reader(Fast):
    """The circuit of fast_place on some of the curves (`mine`), judged through the model that calls it"""

    def __init__(self, c, W, E, sharp, batch):
        super().__init__(c, W, np.zeros(E, int), sharp, batch)
        self.line = np.zeros_like(self.sums)

    def measure(self, Z, total, each):
        return 0.

    def now(self):
        p = self.power[self.Z + len(self.power) // 2]
        return (p / p.sum(0)).T.copy()

    def propose(self, rng, g, Q, C, h):
        c, d = self.c, self.d
        i, side = g - d, rng.integers(2)
        now, other = (c.A[i], c.B[i]) if side == 0 else (c.B[i], c.A[i])
        cand = np.concatenate([[now], self.draw(rng, c.below[i], self.wires)])
        need = np.append(cand, other)
        self.renew(rng, np.unique(need[(need >= d) & ~self.live[need]]))
        groups = np.sort(rng.choice(self.n_groups, self.take_groups, replace=False)) if self.take_groups < self.n_groups else np.arange(self.n_groups)
        n = find_cone(d, c.A, c.B, self.live, g, self.cone, self.moved)
        self.have[:] = False
        effects(d, self.last, c.A, c.B, c.T, self.V, g, self.cone, n, c.votes, groups, Q, C, self.weight, self.U, self.have, self.D, self.moved, self.shift, self.sums, self.gold, self.line, self.G, self.r, h)
        fetch(self.V, d, need, self.live, c.A, c.B, c.T, groups, self.U, self.have)
        s, t = best_change(self.U, cand, other, self.r, self.ro, self.value)
        self.n, wire = n, cand[s]
        return (wire, other, t) if side == 0 else (other, wire, ds.swap(t))


class Loop:
    """Readers and tables for sequences. reader[t], step[t]: which reader and which table step t uses"""

    def __init__(self, W, seq, n, lab, L, rng, gates=2048, depth=4, sharp=1.4, batch=2048, reader=(0, 0, 0, 0), step=(0, 0, 0, 0), first=.9):
        self.seq, self.n, self.lab, self.L, self.step, self.of = seq, n, lab, L, np.array(step), np.array(reader)
        E = W.shape[1]
        self.Q, self.Q2 = np.full((E, U_), 1 / U_), np.empty((E, U_))
        self.C, self.dirty, self.loss_of, self.loss2 = np.ones((E, U_)), np.ones(E, bool), np.zeros(len(seq)), np.zeros(len(seq))
        K = self.step.max() + 1
        self.T = rng.gamma(1., size=(K, S_, U_, S_))
        self.T[..., -1] = 0
        self.T /= self.T.sum(-1, keepdims=True)
        self.T[self.step[0], -1] = .1 / (S_ - 1)  # after one curve the state is named like its symbol: a free choice of names
        self.T[self.step[0], -1, :, :-1] += .9 * np.eye(U_)
        self.T[..., -1] = 0
        self.T /= self.T.sum(-1, keepdims=True)
        self.O = np.full((S_, L), (1 - first) / (L - 1))
        self.O[np.arange(S_), np.arange(S_) % L] = first
        self.N, self.M = np.zeros_like(self.T), np.zeros_like(self.O)
        self.readers = []
        t_of = np.zeros(E, int)
        for t in range(seq.shape[1]):
            on = seq[:, t] >= 0
            t_of[seq[on, t]] = t
        for r in range(self.of.max() + 1):
            mine = np.flatnonzero(self.of[t_of] == r)
            c = Circuit(len(W), U_, gates // depth, depth, rng)
            R = Reader(c, pack(W[:, mine]), len(mine), sharp, batch)
            R.mine = mine
            R.Q2, R.d2 = np.zeros((64 * R.V.shape[2], U_)), np.zeros(64 * R.V.shape[2], bool)
            R.Cl = np.ones_like(R.Q2)
            R.Q = R.now()
            self.Q[mine] = R.Q[:len(mine)]
            self.readers.append(R)
        self.tries = self.accepted = 0
        self.hard = False
        self.even = 0.  # how much an even use of all symbols is worth, per curve
        self.use(np.arange(len(seq)))

    def use(self, rows):
        """Learn from these sequences only"""
        self.rows = rows
        self.s, self.k, self.l = self.seq[rows], self.n[rows], self.lab[rows]
        self.loss_of, self.loss2 = np.zeros(len(rows)), np.zeros(len(rows))
        self.used = np.zeros(len(self.Q))
        self.used[self.s[self.s >= 0]] = 1
        for R in self.readers:
            R.weight[:len(R.mine)] = self.used[R.mine]
        self.share = np.array([self.used[R.mine].sum() for R in self.readers]) / self.used.sum()
        self.refresh()

    def uneven(self, Q):
        use = self.used @ Q / self.used.sum()
        return self.even * self.used.sum() * float((use * np.log(use + 1e-12)).sum())

    def refresh(self):
        self.dirty[:] = True
        self.loss = self.losses(self.Q, self.F if self.hard else self.T, self.loss_of)
        self.back()

    def losses(self, Q, table, out):
        if self.hard:
            return hard_losses(Q, table, self.eps, self.step, self.O, self.s, self.k, self.l, self.dirty, self.loss_of, out)
        return forward_losses(Q, table, self.step, self.O, self.s, self.k, self.l, self.dirty, self.loss_of, out)

    def back(self):
        if self.hard:
            hard_backward(self.Q, self.F, self.eps, self.step, self.O, self.s, self.k, self.l, self.C, self.N, self.M)
        else:
            backward(self.Q, self.T, self.step, self.O, self.s, self.k, self.l, self.C, self.N, self.M)
        for R in self.readers:
            R.Cl[:len(R.mine)] = self.C[R.mine]

    def tables(self, prior=.02, prior_out=.02):
        """One step of expectation and maximisation"""
        T = self.N * 1.
        T[..., :-1] += prior
        T[..., -1] = 0
        self.T = T / T.sum(-1, keepdims=True)
        O = self.M + prior_out
        O[-1] = 1
        self.O = O / O.sum(-1, keepdims=True)
        self.refresh()

    def harden(self, eps=.02):
        """Tables and labels of states become certain, but for a share eps"""
        self.eps = eps
        self.F, self.o = self.N.argmax(-1), self.M.argmax(1)
        self.F[self.N.sum(-1) == 0] = 0
        for s in np.flatnonzero(self.M.sum(1) < .5):  # never the last state so far
            self.o[s] = 0
        self.set_hard()

    def set_hard(self):
        self.hard, self.O = True, as_labels(self.o, self.L, self.eps)
        self.refresh()

    def cost(self, F=None):
        """Nats for the hard tables: every state that is reached needs a cell for every different column, a cell names a state"""
        F, total = self.F if F is None else F, 0
        heavy = np.flatnonzero(self.used @ self.Q > .5)
        reach = self.reach(F, heavy)
        for k in range(len(F)):
            states = reach[k]
            total += len(states) * len(np.unique(F[k][np.ix_(states, heavy)], axis=1).T)
        return np.log(S_ - 1) * total

    def reach(self, F, heavy):
        """States from which each table is used"""
        out, here = [set() for _ in F], {S_ - 1}
        for t in range(self.k.max() if len(F) > 1 else 40):
            k = self.step[min(t, len(self.step) - 1)]
            if t and len(F) == 1 and here <= out[k]:
                break
            out[k] |= here
            here = set(F[k][np.ix_(sorted(here), heavy)].ravel().tolist())
        return [sorted(x) for x in out]

    def loss_with(self, F):
        self.dirty[:] = True
        return self.losses(self.Q, F, self.loss2)

    def improve(self, price=1., most=200):
        """Hard tables: cells and labels of states change while loss + price * cost falls, the most promising first. Returns how many changed"""
        G, done, banned = np.zeros(self.T.shape), 0, set()
        now = price * self.cost()
        while done < most:
            cell_gains(self.Q, self.F, self.eps, self.step, self.O, self.s, self.k, self.l, G)
            for i in np.argsort(-G.ravel())[:40]:
                if G.ravel()[i] < 1e-3 or i in banned:
                    continue
                F = self.F.copy()
                k, s, u, z = np.unravel_index(i, G.shape)
                F[k, s, u] = z
                new = price * self.cost(F)
                if self.loss_with(F) + new < self.loss + now - 1e-3:
                    self.F, now = F, new
                    self.set_hard()
                    done += 1
                    break
                banned.add(i)
            else:
                break
        for s in range(S_ - 1):
            old, loss, l = self.o[s], self.loss, self.M[s].argmax()
            if l != old and self.M[s].sum() > .5:
                self.o[s] = l
                self.set_hard()
                if self.loss >= loss:
                    self.o[s] = old
                    self.set_hard()
        return done

    def merge(self, price=1.):
        """Hard tables: a state gives way to another one with the same label, or a symbol takes the column of another one, while loss + price * cost falls"""
        out = []
        while True:
            now, best = self.loss + price * self.cost(), None
            seen = (self.N > .5).any(-1)
            states = sorted(set(sum(self.reach(self.F, np.flatnonzero(self.used @ self.Q > .5)), [])) - {S_ - 1})
            symbols = np.flatnonzero(seen.any((0, 1)))
            tries = [('state', a, b) for a in states for b in states if a != b and self.o[a] == self.o[b]] + [('symbol', a, b) for a in symbols for b in symbols if a != b]
            for what, a, b in tries:
                F = self.F.copy()
                if what == 'state':
                    lone = seen[:, a] & ~seen[:, b]  # cells that only a has seen
                    F[:, b][lone] = self.F[:, a][lone]
                    F[F == a] = b
                else:
                    lone = seen[:, :, a] & ~seen[:, :, b]
                    F[:, :, b][lone] = self.F[:, :, a][lone]
                    F[:, :, a] = F[:, :, b]
                new = price * self.cost(F)
                if new < now and (best is None or new < best[0]):  # the loss is at least 0
                    new += self.loss_with(F)
                    if new < now - 1e-3 and (best is None or new < best[0]):
                        best = new, F, (what, int(a), int(b))
            if best is None:
                return out
            self.F = best[1]
            self.set_hard()
            out.append(best[2])

    def step_reader(self, rng):
        r = 0 if len(self.readers) == 1 else int(rng.choice(len(self.readers), p=self.share))
        R = self.readers[r]
        c, g = R.c, R.at_work[rng.integers(len(R.at_work))]
        i = g - R.d
        h = np.float32(self.even * np.log(self.used @ self.Q / self.used.sum() + 1e-4))
        a, b, t = R.propose(rng, g, R.Q, R.Cl, h)
        self.tries += 1
        if (a, b, t) == (c.A[i], c.B[i], c.T[i]):
            return
        for k in {a, b}:
            if k >= R.d and not R.live[k]:
                fp.compute_whole(R.V, k, c.A[k - R.d], c.B[k - R.d], c.T[k - R.d])
        decide(R.d, R.last, c.A, c.B, c.T, R.V, g, a, b, t, R.cone, R.n, c.votes, R.N, R.moved, R.delta, R.touched, False, R.on)
        soften(R.Z, R.delta, R.touched, R.power, R.Q, R.Q2, R.d2, len(R.mine))
        self.dirty[:] = False
        self.dirty[R.mine] = R.d2[:len(R.mine)]
        self.Q2[:] = self.Q
        self.Q2[R.mine] = R.Q2[:len(R.mine)]
        loss = self.losses(self.Q2, self.F if self.hard else self.T, self.loss2)
        if loss + (self.uneven(self.Q2) - self.uneven(self.Q) if self.even else 0) <= self.loss + 1e-3:
            for j in np.flatnonzero(R.touched):
                R.Z[j] += R.delta[j]
            decide(R.d, R.last, c.A, c.B, c.T, R.V, g, a, b, t, R.cone, R.n, c.votes, R.N, R.moved, R.delta, R.touched, True, R.on)
            c.A[i], c.B[i], c.T[i] = a, b, t
            R.look()
            self.Q, self.Q2, R.Q, R.Q2, self.loss_of, self.loss2, self.loss = self.Q2, self.Q, R.Q2, R.Q, self.loss2, self.loss_of, loss
            self.back()
            self.accepted += 1


def says(R, W, n):
    """P(symbol) that a reader gives n new curves (packed)"""
    c = R.c
    V = np.zeros((c.at[-1],) + W.shape[1:], np.uint64)
    V[:c.d] = W
    for k in range(c.d, len(V)):
        fp.compute_whole(V, k, c.A[k - c.d], c.B[k - c.d], c.T[k - c.d])
    Z = np.zeros((c.J, 64 * W.shape[2]), np.int32)
    fp.count_votes(V, c.at[-2], c.votes, Z, np.ones(len(V), bool))
    p = R.power[Z[:, :n] + len(R.power) // 2]
    return (p / p.sum(0)).T.copy()


# ---------- hard tables ----------
@njit(cache=True)
def cell_gains(Q, F, eps, step, O, seq, n, lab, G):
    """
    G[k, s, u, z]: how much the loss falls if table k says z in cell (s, u) instead of F[k, s, u], where next = F with
    probability 1 - eps, else any state. Exact for sequences that use the cell in one step only
    """
    S, U = F.shape[1], F.shape[2]
    G[:] = 0
    a, b, c = np.zeros((seq.shape[1] + 1, S)), np.zeros((seq.shape[1] + 1, S)), np.zeros(S)
    for i in range(len(seq)):
        a[:] = 0
        a[0, S - 1] = 1
        for t in range(n[i]):
            q, f = Q[seq[i, t]], F[step[t]]
            for s in range(S):
                if a[t, s] > 1e-9:
                    for u in range(U):
                        a[t + 1, f[s, u]] += (1 - eps) * a[t, s] * q[u]
            for z in range(S - 1):
                a[t + 1, z] += eps / (S - 1)
        p = 1e-30
        for s in range(S):
            b[n[i], s] = O[s, lab[i]]
            p += a[n[i], s] * b[n[i], s]
        for t in range(n[i] - 1, -1, -1):
            q, f = Q[seq[i, t]], F[step[t]]
            mean = 0.
            for z in range(S - 1):
                mean += b[t + 1, z] / (S - 1)
            for s in range(S):
                x = 0.
                for u in range(U):
                    x += q[u] * b[t + 1, f[s, u]]
                b[t, s] = (1 - eps) * x + eps * mean
        for t in range(n[i]):
            q, f, g = Q[seq[i, t]], F[step[t]], G[step[t]]
            for s in range(S):
                for u in range(U):
                    w = a[t, s] * q[u] * (1 - eps) / p
                    if w > 1e-4:
                        for z in range(S - 1):
                            g[s, u, z] += np.log(max(1e-12, 1 + w * (b[t + 1, z] - b[t + 1, f[s, u]])))


def as_table(F, eps):
    T = np.full(F.shape + (S_,), eps / (S_ - 1))
    np.put_along_axis(T, F[..., None], 1 - eps + eps / (S_ - 1), -1)
    T[..., -1] = 0
    return T


def as_labels(o, L, eps):
    O = np.full((S_, L), eps / L)
    O[np.arange(S_), o] += 1 - eps
    return O


# ---------- what was learned ----------
def names(q, y):
    """The class that most curves of each symbol have, and the count table (symbol, class)"""
    C = np.zeros((U_, 10), int)
    np.add.at(C, (q, y), 1)
    return C.argmax(1), C


def exact(F, o, step, r, C):
    """
    Is the learned machine the true one for sequences of any length, when every symbol stands for the class that most of
    its curves have? Symbols with less than 1 in 200 curves don't count. Compares all pairs of states that can be reached
    together. Also: how many classes have no symbol that stands for them or for a class that the true machine treats alike
    """
    f, lab, s0 = r
    name = C.argmax(1)
    usual = np.flatnonzero(C.sum(1) >= C.sum() / 200)
    lost = 10 - sum(any((f[:, c] == f[:, name[u]]).all() for u in usual) for c in range(10))
    seen, todo = set(), [(0, s0, S_ - 1)]
    while todo:
        t, s, z = todo.pop()
        for u in usual:
            new = min(t + 1, len(step) - 1), int(f[s, name[u]]), int(F[step[t], z, u])
            if lab[new[1]] != o[new[2]]:
                return False, lost
            if new not in seen:
                seen.add(new)
                todo.append(new)
    return True, lost


def states(F, o, C):
    """How many states a learned loop needs: those reached by symbols in use (1 in 200 curves), states that no string of such symbols tells apart counted once"""
    usual = np.flatnonzero(C.sum(1) >= C.sum() / 200)
    here, todo = set(), [S_ - 1]
    while todo:
        for new in set(F[0, todo.pop(), usual].tolist()) - here:
            here.add(new)
            todo.append(new)
    here = np.array(sorted(here))
    at = np.full(S_, -1)
    at[here] = np.arange(len(here))
    to, group = at[F[0][np.ix_(here, usual)]], np.unique(o[here], return_inverse=True)[1]
    while True:
        new = np.unique(np.concatenate([group[:, None], group[to]], 1), axis=0, return_inverse=True)[1].ravel()
        if new.max() == group.max():
            return int(group.max()) + 1
        group = new


def direct(F, o, step, r, C, N, lengths=(4, 8, 16, 32, 256), many=4000):
    """
    The learned tables without a reader: every class is sent as the symbol that the reader gives it most often. Errors in
    percent at each length, or None if two classes share a symbol that the true machine treats differently; and the
    cells (state, class) that such sequences reach but that no training sequence did
    """
    send = C.argmax(0)
    f = r[0]
    if any(send[i] == send[j] and (f[:, i] != f[:, j]).any() for i in range(10) for j in range(i)):
        return None, None
    rng = np.random.default_rng(6)
    out = []
    for L in lengths:
        c = rng.integers(0, 10, (many, L))
        out.append(100 * float((run_hard(F, step, o, send[c]) != label(r, c)).mean()))
    here, todo = {S_ - 1}, [S_ - 1]
    while todo:
        z = todo.pop()
        for new in set(F[0, z, send].tolist()) - here:
            here.add(new)
            todo.append(new)
    return out, [(int(z), c) for z in sorted(here) for c in range(10) if N[0, z, send[c]].sum() < .5]


def ceiling(C, name, r, lengths):
    """Error at each length if the true machine gets the class name[u] of the symbol, for independent equally likely classes"""
    f, o, s0 = r
    n = len(f)
    K = np.zeros((10, 10))  # true class, said class
    for u in range(U_):
        K[:, name[u]] += C[u]
    K /= K.sum(1, keepdims=True)
    p, out = np.zeros((n, n)), []
    p[s0, s0] = 1
    for t in range(1, max(lengths) + 1):
        new = np.zeros((n, n))
        for c in range(10):
            for d in np.flatnonzero(K[c]):
                np.add.at(new, (f[:, c][:, None], f[:, d][None]), p * K[c, d] / 10)
        p = new
        if t in lengths:
            out.append(100 * p[o[:, None] != o].sum())
    return out


@njit(cache=True)
def run_soft(Q, T, step, O, seq):
    """P(label) of sequences of one length"""
    S, U = T.shape[1], T.shape[2]
    out = np.zeros((len(seq), O.shape[1]))
    a, b = np.zeros(S), np.zeros(S)
    for i in range(len(seq)):
        a[:] = 0
        a[S - 1] = 1
        for t in range(seq.shape[1]):
            q, F = Q[seq[i, t]], T[step[min(t, len(step) - 1)]]
            b[:] = 0
            for s in range(S):
                if a[s] > 1e-9:
                    for u in range(U):
                        w = a[s] * q[u]
                        if w > 1e-10:
                            for z in range(S):
                                b[z] += w * F[s, u, z]
            a[:] = b / b.sum()
        for s in range(S):
            for l in range(O.shape[1]):
                out[i, l] += a[s] * O[s, l]
    return out


def run_hard(F, step, o, u):
    """Labels for strings of symbols (sequences, steps)"""
    s = np.full(len(u), S_ - 1)
    for t in range(u.shape[1]):
        s = F[step[min(t, len(step) - 1)], s, u[:, t]]
    return o[s]


# ---------- learning ----------
def learn(W, seq, n, lab, L, rng, tries=40000, soft=.6, gates=2048, even=0., reader=(0, 0, 0, 0), step=(0, 0, 0, 0), price=1., watch=None):
    """Soft tables first, with longer and longer sequences, then certain ones. Tables change every 20 tries, certain ones every 1000"""
    m = Loop(W, seq, n, lab, L, rng, gates, reader=reader, step=step)
    lengths, stage, soft = sorted(set(n.tolist())), 0, int(soft * tries)
    m.even = even
    m.use(np.flatnonzero(n <= lengths[0]))
    for k in range(1, tries + 1):
        m.step_reader(rng)
        if not m.hard:
            if k % 20 == 0 and (stage or k > .06 * soft):
                m.tables()
            if stage + 1 < len(lengths) and k >= soft * .12 * (stage + 1):
                stage += 1
                m.use(np.flatnonzero(n <= lengths[stage]))
            if k == soft:
                m.even = 0.
                m.harden()
        if m.hard and (k % 1000 == 0 or k == soft or k == tries):
            m.improve(price)
            if m.merge(price):
                m.improve(price)
        if watch and k % (tries // 8) == 0:
            watch(m, k)
    return m


def usual(m):
    """The class of each symbol (reader, symbol) and the counts (reader, symbol, class), from the curves that were learned; needs m.y"""
    out = []
    for R in m.readers:
        out.append(names(m.Q[R.mine].argmax(1), m.y[R.mine]))
    return np.array([a for a, _ in out]), np.array([b for _, b in out])


def evaluate(m, Wt, yt, r, lengths=(4, 8, 16, 32), many=4000):
    """
    Errors in percent on new sequences, for a loop with one reader. At each length: reading for certain (hard) and with
    probabilities (soft); the true rule on the same symbols; the same as calculated from the confusions of the reader
    """
    name, C = (x[0] for x in usual(m))
    p, rng, out = says(m.readers[0], pack(Wt), len(yt)), np.random.default_rng(5), {}
    u, alike = p.argmax(1), np.array([[(r[0][:, i] == r[0][:, j]).all() for j in range(10)] for i in range(10)])
    chain = ceiling(names(u, yt)[1], name, r, lengths)
    T, O = as_table(m.F, .002), as_labels(m.o, m.L, .002)
    for L, c in zip(lengths, chain):
        q = rng.integers(0, len(yt), (many, L))
        true = label(r, yt[q])
        soft = run_soft(p, T, m.step, O, q).argmax(1)
        out[L] = [100 * float((a != true).mean()) for a in (run_hard(m.F, m.step, m.o, u[q]), soft, label(r, name[u[q]]))] + [c]
    return 100 * float((~alike[name[u], yt]).mean()), exact(m.F, m.o, m.step, r, C), out, direct(m.F, m.o, m.step, r, C, m.N)


# ---------- choosing a structure ----------
def nats(P, lab):
    """Nats for the labels one after the other: a Bayes mixture of the probabilities P made flatter or sharper and mixed with guessing"""
    L = P.shape[1]
    ways = []
    for b in (.25, .5, .75, 1., 1.5):
        q = np.maximum(P, 1e-9) ** b
        q /= q.sum(1, keepdims=True)
        ways += [(1 - g) * q + g / L for g in (.001, .02, .1, .3, 1.)]
    logs = np.log(np.array(ways)[:, np.arange(len(lab)), lab]).sum(1)
    return float(-(logs.max() + np.log(np.exp(logs - logs.max()).mean())))


def predict(m, W, seq, n):
    """Probabilities of the labels of new sequences, whatever reader and table each step uses. W: bits of the curves"""
    P = [says(R, pack(W), W.shape[1]) for R in m.readers]
    out = np.zeros((len(seq), m.L))
    T, O = as_table(m.F, m.eps), as_labels(m.o, m.L, m.eps)
    for k in np.unique(n):
        rows = np.flatnonzero(n == k)
        Q = np.concatenate([P[m.of[t]][seq[rows, t]] for t in range(k)])
        out[rows] = run_soft(Q, T, m.step, O, np.arange(len(rows) * k).reshape(k, -1).T)
    return out


STEPS = dict(one=(0, 0, 0, 0), turn=(0, 1, 0, 1), each=(0, 1, 2, 3))  # which of the readers or tables each step uses
STRUCTURES = {f'reader {a}, table {b}': (STEPS[a], STEPS[b]) for a in STEPS for b in STEPS}


# ---------- checks ----------
def plain_loss(m, change=None):
    """Loss by direct evaluation of circuits and all paths. change (reader, gate, curve of the reader, position, value): what a gate says in one case"""
    Q = np.zeros_like(m.Q)
    for i, R in enumerate(m.readers):
        c = R.c
        V = [np.unpackbits(R.V[k].view(np.uint8), axis=1, bitorder='little').T[:len(R.mine)].astype(int) for k in range(R.d)]
        for k in range(c.K):
            v = c.T[k] >> (V[c.A[k]] + 2 * V[c.B[k]]) & 1
            if change and change[:2] == (i, k):
                v = v.copy()
                v[change[2], change[3]] = change[4]
            V.append(v)
        z = (2 * np.stack(V[-c.J * c.votes:]) - 1).reshape(c.J, c.votes, len(R.mine), -1).sum((1, 3)).T * R.scale
        q = np.exp(z - z.max(1, keepdims=True))
        Q[R.mine] = q / q.sum(1, keepdims=True)
    T, total = as_table(m.F, m.eps) if m.hard else m.T, 0.
    for s, n, l in zip(m.s, m.k, m.l):
        a = np.eye(S_)[S_ - 1]
        for t in range(n):
            a = np.einsum('s,u,suz->z', a, Q[s[t]], T[m.step[t]])
        total -= np.log(a @ m.O[:, l])
    return total, Q


def check():
    data = np.random.default_rng(3)
    for case, (reader, step) in enumerate(STRUCTURES.values()):
        rng, y = np.random.default_rng(case), data.integers(0, 10, 600)
        W = data.integers(0, 2, (14, 600, 5)).astype(np.uint8)
        W[:4] ^= (y[:, None] >> np.arange(4) & 1).T[:, :, None].astype(np.uint8) & (data.random((4, 600, 5)) < .8)
        r = rule('sum10', 7)
        seq, n = sequences(y, [1, 2, 3, 4], rng)
        assert sorted(seq[seq >= 0].tolist()) == list(range(600)) and (np.bincount(n)[1:] == 60).all()
        lab = np.array([label(r, y[i[i >= 0]][None])[0] for i in seq])
        m = Loop(W, seq, n, lab, 10, rng, gates=256, batch=512 if case == 2 else 0, reader=reader, step=step)
        m.use(np.flatnonzero(n <= 3) if case == 1 else np.arange(len(seq)))
        flips, first = 0, m.loss
        for k in range(1, 901):
            m.step_reader(rng)
            if k == 500:
                m.harden()
            if k % 100 == 0:
                if m.hard:
                    before = m.loss + m.cost()
                    m.improve()
                    m.merge()
                    assert m.loss + m.cost() <= before + 1e-6
                else:
                    m.tables()
            if k % 100 in (0, 50):
                loss, Q = plain_loss(m)
                assert abs(loss - m.loss) < 1e-4 * loss and np.abs(Q - m.Q).max() < 1e-9, (loss, m.loss)
                i = int(rng.integers(len(m.readers)))
                R = m.readers[i]
                g, h = R.at_work[rng.integers(len(R.at_work))], np.zeros(U_, np.float32)
                R.propose(rng, g, R.Q, R.Cl, h)
                if not R.take_groups * 512 == 64 * R.V.shape[2]:
                    continue
                for c in rng.integers(0, 64 * R.U.shape[1], 12):  # the effect of one gate in one case
                    p, e = divmod(int(c), 64 * R.V.shape[2])
                    if e >= len(R.mine) or not m.used[R.mine[e]]:
                        assert R.r[c] == 0
                        continue
                    real = plain_loss(m, (i, g - R.d, e, p, 0))[0] - plain_loss(m, (i, g - R.d, e, p, 1))[0]
                    assert abs(real - R.r[c]) < 1e-4 + 1e-3 * abs(real), (real, R.r[c])
                    flips += 1
        assert m.loss < first and m.accepted > 50 and (flips > 20 or case == 2)
        # a cell that is changed: the gain is exact for sequences that use the table once
        if len(m.F) == 4:
            G = np.zeros((4, S_, U_, S_))
            cell_gains(m.Q, m.F, m.eps, m.step, m.O, m.s, m.k, m.l, G)
            for i in np.argsort(-np.abs(G).ravel())[:8]:
                k, s, u, z = np.unravel_index(i, G.shape)
                F = m.F.copy()
                F[k, s, u] = z
                assert abs(m.loss - m.loss_with(F) - G[k, s, u, z]) < 1e-3 + .02 * abs(G[k, s, u, z])
        P = predict(m, W, m.s, m.k)
        assert np.abs(P.sum(1) - 1).max() < 1e-6 and abs(-np.log(P[np.arange(len(P)), m.l]).sum() - m.loss) < 1e-3 * m.loss
        print(f'{list(STRUCTURES)[case]}: {m.accepted} changes; loss, symbols, {flips} effects of gates and predictions equal a direct evaluation')
    # the true tables are found exact, wrong ones not; the ceiling is what a simulation says
    for name in ('parity', 'sum10', 'largest', 'hidden'):
        r = rule(name, 7)
        f, o, s0 = r
        code, sym = data.permutation(16)[:len(f)], data.permutation(16)[:10]
        F, lab_of = data.integers(0, 16, (1, S_, U_)), np.zeros(S_, int)
        F[0][np.ix_(code, sym)], F[0, S_ - 1, sym], lab_of[code] = code[f], code[f[s0]], o
        C = np.zeros((U_, 10), int)
        C[sym] = 5 * np.eye(10, dtype=int) * 20 + data.integers(0, 4, (10, 10))
        assert exact(F, lab_of, np.zeros(4, int), r, C) == (True, 0)
        assert states(F, lab_of, C) == dict(parity=2, sum10=10, largest=10, hidden=6)[name]
        wrong = F.copy()
        wrong[0, code[f[s0, 3]], sym[2]] = next(z for z in code if lab_of[z] != lab_of[F[0, code[f[s0, 3]], sym[2]]])
        assert not exact(wrong, lab_of, np.zeros(4, int), r, C)[0]
        many = np.ones((1, S_, U_, S_))
        assert direct(F, lab_of, np.zeros(4, int), r, C, many) == ([0.] * 5, []) and max(direct(wrong, lab_of, np.zeros(4, int), r, C, many)[0]) > 0
        both = C.copy()
        both[:, 4] = both[:, 3]
        assert direct(F, lab_of, np.zeros(4, int), r, both, many)[0] is None
        c = data.integers(0, 10, (200000, 6))
        K = C[sym] / C[sym].sum(0)  # P(said symbol | class)
        said = (data.random(c.shape)[..., None] > np.cumsum(K, 0).T[c]).sum(-1).clip(0, 9)
        real = 100 * (run_hard(F, np.zeros(4, int), lab_of, sym[said]) != label(r, c)).mean()
        assert abs(real - ceiling(C, C.argmax(1), r, [6])[0]) < .6, (name, real)
    # `fixed` against search: small machines, all others with as many states or fewer that agree on lengths 2 to 4
    import itertools
    strings = [np.array(list(itertools.product(range(2), repeat=k))) for k in range(2, 8)]
    says_of = {}
    for f in itertools.product(range(3), repeat=6):
        for o in itertools.product(range(2), repeat=3):
            v = [label((np.array(f).reshape(3, 2), np.array(o), 0), c).tobytes() for c in strings]
            says_of.setdefault(b''.join(v[:3]), []).append((f, o, b''.join(v[3:])))
    yes = no = 0
    for group in says_of.values():
        for f, o, _ in group:
            if fixed(np.array(f).reshape(3, 2), np.array(o)):
                assert len({x for *_, x in group}) == 1
                yes += 1
            else:
                no += len({x for *_, x in group}) > 1
    assert yes > 100 and no > 100, (yes, no)
    f, o, s0 = rule('alternate', 7)
    assert (label((f, o, s0), np.array([[3, 5, 9, 1], [1, 9, 0, 0]])) == [6, 2]).all()  # 3 - 5 + 9 - 1, 1 - 9
    P = data.dirichlet(np.ones(2), 7)
    total = sum(np.exp(-nats(P, np.array([i >> k & 1 for k in range(7)]))) for i in range(128))
    assert abs(total - 1) < 1e-9
    twice = np.zeros((1, S_, U_), int)  # parity with every state kept twice
    twice[0] = (np.arange(S_)[:, None] + np.arange(U_)) % 2 + 2 * data.integers(0, 2, (S_, U_))
    assert states(twice, np.arange(S_) % 2, np.ones((U_, 10), int)) == 2
    print('true tables are found to be exact and wrong ones not, the ceiling equals a simulation, the code for a block adds up to 1')


# ---------- runs ----------
def load(a):
    x, y, xt, yt = curves(a.curves, a.data)
    x, xt = x.astype(np.float32), xt.astype(np.float32)
    rng, r = np.random.default_rng(a.seed), rule(a.rule, a.data if a.machine is None else a.machine)
    seq, n = sequences(y, [int(k) for k in a.lengths.split(',')], rng)
    if a.mirror:  # every second curve of a sequence is upside down
        x[seq[:, 1::2][seq[:, 1::2] >= 0]] *= -1
    lab = np.array([label(r, y[i[i >= 0]][None])[0] for i in seq])
    W, Wt = (np.ascontiguousarray(w) for w in bits(x, (x, xt)))
    return W, y, Wt, yt, seq, n, lab, r, rng


def main(a):
    W, y, Wt, yt, seq, n, lab, r, rng = load(a)
    L, start = int(r[1].max()) + 1, time.perf_counter()
    if a.mode == 'learn':
        def report(m, k):
            print(f'{k} tries {time.perf_counter() - start:.0f} s: loss {m.loss:.0f} of {len(m.rows)} sequences', file=sys.stderr, flush=True)
        m = learn(W, seq, n, lab, L, rng, a.tries, a.soft, a.gates, a.even, watch=report if a.verbose else None)
        m.y = y
        reader, (same, lost), out, (alone, unseen) = evaluate(m, Wt, yt, r)
        if a.save:
            c = m.readers[0].c
            np.savez_compressed(a.save, A=c.A, B=c.B, T=c.T, F=m.F, o=m.o, N=m.N, names=usual(m)[0][0], counts=usual(m)[1][0])
        print(f'{a.rule}{"" if a.machine is None else " machine " + str(a.machine)}, data {a.data}, {a.curves} curves, lengths {a.lengths}, even {a.even:g}, soft {a.soft:g}, tries {a.tries} | seed {a.seed} | the learned machine is {"EXACT" if same and not lost else "right for its symbols, but classes are mixed" if same else "not exact"}, classes without a symbol: {lost} '
              f'| reader wrong: {reader:.1f}% | wrong at length (certain, soft, true rule with this reader, calculated): ' + ', '.join(f'{k}: ' + ' '.join(f'{v:.1f}' for v in e) for k, e in out.items())
              + (' | tables alone, true classes: two classes share a symbol, FAILED' if alone is None else ' | tables alone, true classes, wrong at 4, 8, 16, 32, 256: ' + ' '.join(f'{v:.1f}' for v in alone) + f', cells never seen: {unseen or "none"}')
              + f' | states needed {states(m.F, m.o, usual(m)[1][0])}'
              + f' | loss {m.loss:.0f} of {len(m.s)} sequences, tables {m.cost():.0f} nats | {len(m.readers[0].at_work)} gates at work, {m.accepted} of {m.tries} tries accepted | {time.perf_counter() - start:.0f} s', flush=True)
        return
    # blocks of sequences, all lengths in each
    assert a.blocks[-1] <= a.curves, 'more curves in blocks than there are'
    ends = [e // sum(int(k) for k in a.lengths.split(',')) * len(a.lengths.split(',')) for e in a.blocks]
    reader, step = (STEPS[x] for x in (a.reader, a.table))
    out = [ends[0] * np.log(L)]
    for lo, hi in zip(ends, ends[1:]):
        used = np.sort(seq[:lo][seq[:lo] >= 0])
        place = np.full(len(y) + 1, -1)
        place[used] = np.arange(len(used))
        m = learn(np.ascontiguousarray(W[:, used]), place[seq[:lo]], n[:lo], lab[:lo], L, np.random.default_rng((a.seed, lo)), a.tries, a.soft, a.gates, a.even, reader, step)
        out.append(nats(predict(m, W, seq[lo:hi], n[lo:hi]), lab[lo:hi]))
    print(f'{a.rule}{", every second curve mirrored" if a.mirror else ""}, data {a.data}, seed {a.seed} | reader {a.reader}, table {a.table} | {sum(out):.0f} nats, guessing {ends[-1] * np.log(L):.0f} | blocks to {" ".join(map(str, a.blocks))} curves: {" ".join(f"{v:.0f}" for v in out)} | {time.perf_counter() - start:.0f} s', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn', 'choose'])
    p.add_argument('--rule', choices=['parity', 'sum10', 'largest', 'hidden', 'alternate'], default='sum10')
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--machine', type=int, help='hidden: draws the machine with this number instead of the data seed')
    p.add_argument('--curves', type=int, default=4000)
    p.add_argument('--lengths', default='1,2,3,4', help='equally many sequences of each')
    p.add_argument('--mirror', action='store_true', help='every second curve of a sequence is upside down')
    p.add_argument('--gates', type=int, default=2048)
    p.add_argument('--tries', type=int, default=80000)
    p.add_argument('--soft', type=float, default=.6, help='share of the tries with soft tables')
    p.add_argument('--even', type=float, default=.5, help='with soft tables: nats per curve for using all symbols equally')
    p.add_argument('--reader', choices=list(STEPS), default='one', help='choose: the same reader for all steps, two in turn, or one for each step')
    p.add_argument('--table', choices=list(STEPS), default='one', help='choose: likewise for the tables')
    p.add_argument('--blocks', type=int, nargs='+', default=[250, 500, 1000, 2000, 4000], help='choose: the blocks end at these numbers of curves')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--save', help='file for the reader and the tables')
    p.add_argument('--verbose', action='store_true')
    a = p.parse_args()
    check() if a.mode == 'check' else main(a)
