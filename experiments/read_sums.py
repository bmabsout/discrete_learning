"""
Reading and calculating together: two MNIST-1D curves, and only the SUM of their classes is told.

A reader, the circuit of fast_place.py (one circuit at all places, its last gates vote), says one of K nameless symbols
for a curve. A calculation f takes the symbols of both curves and says the sum. Neither is given:
  P(label | x1, x2) = sum over u, v of P(u | x1) P(v | x2) F[label, u, v],   P(u | x) = softmax of the votes
Some pairs of classes are never shown. They are right only if f is a rule and not a list.

f in one of these forms:
  table   F is free: learned by counting, with the reader. It says nothing about pairs of symbols that never came
  gates   every symbol has a name of 4 bits, a circuit of two-input gates turns 8 bits into the 5 bits of the sum.
          Names and gates are found together by annealing: nats of the wrong bits, as the statistics of reader and table
          weigh them, plus the length of the circuit in nats
  given   the sum of the classes 0..9 (upper reference)

  python read_sums.py check
  python read_sums.py learn --pairs 4000 --form gates --data 7 --seed 1
  python read_sums.py learn --pairs 4000 --form loop --readers 2 --tie
  python read_sums.py net --kind shared --pairs 4000
"""
import argparse
import math
import time

import numpy as np
from numba import njit
from numba.cpython.unsafe.numbers import trailing_zeros

import fast_place as fp
from input_bits import curves, encode, window_bits
from scaling import Circuit

ENCODING, WINDOW, P, SUMS, BITS = 'levels:16+slope:16:1,2,3+compare:16:2,3,4', 8, 33, 19, 5
ONE, GROUP = np.uint64(1), fp.GROUP  # words of 64 curves that are drawn together


# ---------------------------------------------------------------- data

def shown_pairs(data, left_out, both=False):
    """
    (10, 10) True: this ordered pair of classes is in the training data. Every class keeps at least 5 partners on each side.
    both: pairs are left out in both orders, so that no new pair has a mirror image that was shown
    """
    rng = np.random.default_rng([data, 31])
    while True:
        shown = np.ones((10, 10), bool)
        if both:
            for u, v in rng.permutation(np.argwhere(np.triu(shown))):
                if (~shown).sum() + 1 + (u != v) <= left_out:
                    shown[u, v] = shown[v, u] = False
        else:
            shown.ravel()[rng.choice(100, left_out, replace=False)] = False
        if min(shown.sum(0).min(), shown.sum(1).min()) >= 5:
            return shown


def draw_pairs(y, allowed, n, rng, again):
    """n pairs of curves whose classes are an allowed pair, all such pairs equally likely. again: a curve may be used more than once"""
    cells = np.argwhere(allowed)[rng.integers(0, allowed.sum(), n)]
    out = np.empty((n, 2), int)
    for c in range(10):
        mine, where = rng.permutation(np.flatnonzero(y == c)), np.argwhere(cells == c)
        assert again or len(where) <= len(mine), 'not enough curves'
        out[where[:, 0], where[:, 1]] = rng.choice(mine, len(where)) if again else mine[:len(where)]
    return out


def bits(x, others):
    """Bits (signals, curves, places) of each array in others, thresholds from the curves x, and the place in bits"""
    out = []
    after = (np.arange(P) > np.arange(P - 1)[:, None]).astype(np.uint8)
    for b in encode(ENCODING, x, others):
        w, n = window_bits(b, WINDOW, 1)
        w = w.reshape(len(w), -1, P)
        assert n == P
        out.append(np.concatenate([w, np.broadcast_to(after[:, None], (P - 1, w.shape[1], P))]))
    return out


def load_curves(pairs, data, left_out=25, both=False, tests=2000):
    """The curves of the pairs, first all left ones, then all right ones, and their classes, only to look at; test"""
    pool, shown = -(-pairs * 26 // 100) * 10, shown_pairs(data, left_out, both)
    need = np.bincount(np.argwhere(shown)[np.random.default_rng([data, pairs, 32]).integers(0, shown.sum(), pairs)].ravel(), minlength=10)
    while True:
        x, y, xt, yt = curves(pool, data, 0, tests)
        if (np.bincount(y, minlength=10) >= need).all():
            break
        pool += pairs // 100 * 10  # a class without left-out partners can need more curves than the pool has
    rng = np.random.default_rng([data, pairs, 32])
    i = draw_pairs(y, shown, pairs, rng, False).T.ravel()
    test = {name: draw_pairs(yt, allowed, 4000, rng, True) for name, allowed in (('shown', shown), ('new', ~shown))}
    return x[i], y[i], xt, yt, test, shown


def load(pairs, data, left_out=25, both=False):
    """The same with bits (signals, curves, places), thresholds from the curves of the pairs"""
    x, y, xt, yt, test, shown = load_curves(pairs, data, left_out, both)
    X, Xt = bits(x, (x, xt))
    return X, y, Xt, yt, test, shown


# ---------------------------------------------------------------- the reader, with the calculation behind it

@njit(cache=True, fastmath=True)
def softmax(Z, scale, out):
    J, E = Z.shape
    top = np.zeros(E, np.float32)
    for e in range(E):
        top[e] = Z[0, e]
    for j in range(1, J):
        for e in range(E):
            top[e] = max(top[e], np.float32(Z[j, e]))
    total = np.zeros(E, np.float32)
    for j in range(J):
        for e in range(E):
            out[j, e] = np.exp(np.float32(scale) * (np.float32(Z[j, e]) - top[e]))
            total[e] += out[j, e]
    for j in range(J):
        for e in range(E):
            out[j, e] /= total[e]


@njit(cache=True, fastmath=True)
def messages(p1, p2, F, y, M1, M2, m):
    """M1[u, e] = P(label | u on the left, the right curve), M2 the same for the right one; m = P(label). Returns the loss"""
    J, E = p1.shape
    a, b, s = np.empty(J, np.float32), np.empty(J, np.float32), 0.
    for e in range(E):
        f = F[y[e]]
        for u in range(J):
            a[u], b[u] = p1[u, e], np.float32(0)
        t = np.float32(0)
        q = p2[:, e].copy()
        for u in range(J):
            z = np.float32(0)
            for v in range(J):
                z += f[u, v] * q[v]
                b[v] += f[u, v] * a[u]
            M1[u, e] = z
            t += z * a[u]
        for v in range(J):
            M2[v, e] = b[v]
        m[e] = t
        s -= np.log(t)
    return s


@njit(cache=True, fastmath=True)
def pair_loss(p1, p2, F, y):
    J, E = p1.shape
    s = 0.
    q = np.empty(J, np.float32)
    for e in range(E):
        f, t = F[y[e]], np.float32(0)
        for v in range(J):
            q[v] = p2[v, e]
        for u in range(J):
            z = np.float32(0)
            for v in range(J):
                z += f[u, v] * q[v]
            t += z * p1[u, e]
        s -= np.log(t)
    return s


@njit(cache=True, fastmath=True)
def count_cells(p1, p2, F, y, m, S):
    """How often every pair of symbols comes with every label: expected counts N[label, u, v]"""
    J, E = p1.shape
    N = np.zeros((S, J, J), np.float64)
    for e in range(E):
        f, n = F[y[e]], N[y[e]]
        for u in range(J):
            z = p1[u, e] / m[e]
            for v in range(J):
                n[u, v] += z * p2[v, e] * f[u, v]
    return N


@njit(cache=True)
def flip_effects(d, last, A, B, T, V, g, cone, n, votes, groups, p, M, m, weight, U, have, D, moved, shift, sums, gold, G, r):
    """
    r[c]: loss with output 0 minus loss with output 1 of gate g in case c of the batch, by flipping it there for real.
    As batch_effects in fast_place.py, but the curve's part of the loss is -log sum_u P(u | curve) M[u], with M from its partner
    """
    size, J, places = U.shape[1], len(p), V.shape[1]
    row, full = size // places, ~np.uint64(0)
    touched = np.zeros(J, np.bool_)
    fp.take(V, g, groups, U, have)
    D[g - d] = full
    moved[g] = True
    for i in range(-1, n):
        k = g if i < 0 else cone[i]
        if i >= 0:
            ka, kb = A[k - d], B[k - d]
            if not (moved[ka] or moved[kb]):
                continue
            fp.take(V, k, groups, U, have)
            fp.take(V, ka, groups, U, have)
            fp.take(V, kb, groups, U, have)
            c0, c1, c2, c3 = fp.table_masks(T[k - d])
            ma, mb = full if moved[ka] else np.uint64(0), full if moved[kb] else np.uint64(0)
            ua, ub, old, out, some = U[ka], U[kb], U[k], D[k - d], np.uint64(0)
            da, db = D[ka - d if ka >= d else 0], D[kb - d if kb >= d else 0]
            for w in range(size):
                x, z = ua[w] ^ (da[w] & ma), ub[w] ^ (db[w] & mb)
                x = c0 ^ (c1 & x) ^ (c2 & z) ^ (c3 & x & z) ^ old[w]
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
    zero = len(G) // 2
    now, then = np.empty(64 * row, np.float32), np.empty(64 * row, np.float32)
    for j in range(J):
        if not touched[j]:
            continue
        i = 0
        for s in groups:
            for e in range(64 * GROUP * s, 64 * GROUP * (s + 1)):
                now[i] = weight[e] * p[j, e]
                then[i] = now[i] * M[j, e] / m[e]
                i += 1
        for q in range(places):
            o = q * 64 * row
            z, u, h = shift[j, o:o + 64 * row], sums[o:o + 64 * row], gold[o:o + 64 * row]
            for i in range(64 * row):
                x = G[z[i] + zero]
                u[i] += now[i] * x
                h[i] += then[i] * x
        shift[j] = 0
    v = U[g]
    for w in range(size):
        for i in range(64 * w, 64 * w + 64):
            x = np.log1p(sums[i]) - np.log1p(gold[i])
            r[i] = x if (v[w] >> np.uint64(i & 63)) & ONE else -x


class Reader(fp.Fast):
    """The kept values of one reader. What its votes are good for is said by `pair`, the Sums object it belongs to"""

    def __init__(self, c, W, n, pair, sides, sharp, batch, wires=128, inputs=.5):
        self.pair, self.sides = pair, sides
        super().__init__(c, W, np.zeros(n, int), sharp, batch, inputs, wires)

    def start(self):
        c = self.c
        for k in range(self.d, c.at[-1]):
            fp.compute_whole(self.V, k, c.A[k - self.d], c.B[k - self.d], c.T[k - self.d])
        fp.count_votes(self.V, self.last, c.votes, self.Z, self.on)
        self.look()

    def effects(self, g, n, groups):
        c, (p, M, m, weight) = self.c, self.pair.view(self.sides)
        flip_effects(self.d, self.last, c.A, c.B, c.T, self.V, g, self.cone, n, c.votes, groups, p, M, m, weight, self.U, self.have, self.D, self.moved, self.shift, self.sums, self.gold, self.G, self.r)

    def propose(self, rng, g):
        """As in fast_place.py"""
        c, d = self.c, self.d
        i, side = g - d, rng.integers(2)
        now, other = (c.A[i], c.B[i]) if side == 0 else (c.B[i], c.A[i])
        cand = np.concatenate([[now], self.draw(rng, c.below[i], self.wires)])
        need = np.append(cand, other)
        self.renew(rng, np.unique(need[(need >= d) & ~self.live[need]]))
        groups = np.sort(rng.choice(self.n_groups, self.take_groups, replace=False))
        self.n = fp.find_cone(d, c.A, c.B, self.live, g, self.cone, self.moved)
        self.have[:] = False
        self.effects(g, self.n, groups)
        fp.fetch(self.V, d, need, self.live, c.A, c.B, c.T, groups, self.U, self.have)
        s, t = fp.best_change(self.U, cand, other, self.r, self.ro, self.value)
        return (cand[s], other, t) if side == 0 else (other, cand[s], fp.ds.swap(t))

    def step(self, rng, slack=1e-3):
        c, g = self.c, self.at_work[rng.integers(len(self.at_work))]
        a, b, t = self.propose(rng, g)
        i = g - self.d
        self.tries += 1
        if (a, b, t) == (c.A[i], c.B[i], c.T[i]):
            return
        self.tested += 1
        for k in {a, b}:
            if k >= self.d and not self.live[k]:
                fp.compute_whole(self.V, k, c.A[k - self.d], c.B[k - self.d], c.T[k - self.d])
        args = self.d, self.last, c.A, c.B, c.T, self.V, g, a, b, t, self.cone, self.n, c.votes, self.N, self.moved, self.delta, self.touched
        fp.decide(*args, False, self.on)
        self.new[:] = self.Z
        for j in np.flatnonzero(self.touched):
            self.new[j] += self.delta[j]
        if self.pair.try_votes(self.sides, self.new, slack):
            fp.decide(*args, True, self.on)
            c.A[i], c.B[i], c.T[i] = a, b, t
            self.Z, self.new = self.new, self.Z
            self.look()
            self.accepted += 1


class Sums:
    """
    Pairs of curves with a sum each: one reader for both sides, or one for each side, and the calculation F[label, u, v].
    X (signals, 2 n, places), first the left curves, then the right ones. y: the n labels
    """

    def __init__(self, readers, X, y, F, sharp=1.4, batch=2048):
        n = len(y)
        self.n, self.y, self.F = n, y.astype(np.int64), F.astype(np.float32)
        self.X, self.sharp, self.batch = X, sharp, batch
        W = [fp.pack(X[:, :n]), fp.pack(X[:, n:])]
        self.H = H = 64 * W[0].shape[2]  # places of the left curves, filled up; the right ones follow
        J = readers[0].J
        self.p, self.q = (np.full((J, 2 * H), 1 / J, np.float32) for _ in range(2))
        self.M, self.m = np.ones((J, 2 * H), np.float32), np.ones(2 * H, np.float32)
        self.weight = np.zeros(2 * H, np.float32)
        self.weight[:n] = self.weight[H:H + n] = 1
        if len(readers) == 1:
            self.readers = [Reader(readers[0], np.concatenate(W, 2), 2 * H, self, (0, 1), sharp, batch)]
        else:
            self.readers = [Reader(c, w, H, self, (i,), sharp, batch) for i, (c, w) in enumerate(zip(readers, W))]
        for r in self.readers:
            softmax(r.Z, r.scale, self.p[:, self.part(r.sides)])
        self.renew()

    def part(self, sides):
        return slice(sides[0] * self.H, (sides[-1] + 1) * self.H)

    def view(self, sides):
        s = self.part(sides)
        return self.p[:, s], self.M[:, s], self.m[s], self.weight[s]

    def renew(self):
        """Everything that follows from the votes and F"""
        n, H, m = self.n, self.H, np.empty(self.n, np.float32)
        self.loss = messages(self.p[:, :n], self.p[:, H:H + n], self.F, self.y, self.M[:, :n], self.M[:, H:H + n], m)
        self.m[:n] = self.m[H:H + n] = m

    def try_votes(self, sides, Z, slack):
        """With these votes, does the loss not go up? Then they are kept"""
        n, H, s = self.n, self.H, self.part(sides)
        self.q[:] = self.p
        softmax(Z, self.readers[0].scale, self.q[:, s])
        if pair_loss(self.q[:, :n], self.q[:, H:H + n], self.F, self.y) > self.loss + slack:
            return False
        self.p, self.q = self.q, self.p
        self.renew()
        return True

    def cells(self):
        n, H = self.n, self.H
        return count_cells(self.p[:, :n], self.p[:, H:H + n], self.F, self.y, self.m[:n], len(self.F))

    def learn_table(self, prior=.05):
        N = self.cells() + prior
        self.F = (N / N.sum(0)).astype(np.float32)
        self.renew()

    def split(self, rng, rare=.005, tilt=2.):
        """
        A symbol nobody uses becomes a copy of the one whose sums are most uncertain: same votes, nearly the same table.
        Learning decides whether the two come to mean different things. Returns (from, to) or None
        """
        n, H = self.n, self.H
        N = self.cells()
        J, use = N.shape[1], [N.sum((0, 2)), N.sum((0, 1))]  # of every symbol on the left, on the right
        both = len(self.readers) == 1
        side = 0 if both else rng.integers(2)
        used = use[0] + use[1] if both else use[side]
        free = np.flatnonzero(used < rare * used.sum())
        if not len(free):
            return None
        logs = N * np.log((N.sum(0) + 1e-9) / (N + 1e-9))  # nats that the table leaves open
        open_ = (logs.sum((0, 2)) if side == 0 else 0) + (logs.sum((0, 1)) if both or side == 1 else 0)
        u, w = rng.choice(J, p=open_ / open_.sum()), rng.choice(free)
        r = self.readers[0 if both else side]
        c, k = r.c, r.last - r.d
        for z in (c.A, c.B, c.T):
            z[k + w * c.votes:k + (w + 1) * c.votes] = z[k + u * c.votes:k + (u + 1) * c.votes]
        r.start()
        softmax(r.Z, r.scale, self.p[:, self.part(r.sides)])
        F = self.F.copy()
        if both or side == 0:
            F[:, w] = F[:, u] * np.exp(tilt * rng.normal(size=F[:, u].shape))
        if both or side == 1:
            F[:, :, w] = F[:, :, u] * np.exp(tilt * rng.normal(size=F[:, :, u].shape))
        self.F = (F / F.sum(0)).astype(np.float32)
        self.renew()
        return u, w

    def step(self, rng):
        self.readers[rng.integers(len(self.readers))].step(rng)


def read(c, X, scale):
    """P(symbol | curve), (symbols, curves)"""
    W, n = fp.pack(X), X.shape[1]
    V = np.zeros((c.at[-1],) + W.shape[1:], np.uint64)
    V[:c.d] = W
    for k in range(c.d, len(V)):
        fp.compute_whole(V, k, c.A[k - c.d], c.B[k - c.d], c.T[k - c.d])
    Z, p = np.zeros((c.J, 64 * W.shape[2]), np.int32), np.zeros((c.J, 64 * W.shape[2]), np.float32)
    fp.count_votes(V, c.at[-2], c.votes, Z, np.ones(len(V), bool))
    softmax(Z, scale, p)
    return p[:, :n]


def sums(p1, p2, F):
    """P(sum | two curves), (sums, pairs)"""
    return np.einsum('ue,yuv,ve->ye', p1, F, p2, optimize=True)


def says(p1, p2, F):
    """The most likely sum"""
    return sums(p1, p2, F).argmax(0)


def nats(L, label):
    """
    Nats per label to predict a block of labels, L ln of the probabilities (sums, pairs): a mixture over 24 scales of L
    (0: guessing) that starts even, as in prequential.py, so no scale is chosen after looking
    """
    each = []
    for scale in np.concatenate([[0.], np.geomspace(.05, 4, 23)]):
        z = scale * np.maximum(L, -30)
        z = z - z.max(0)
        each.append((z[label, np.arange(len(label))] - np.log(np.exp(z).sum(0))).sum())
    each = np.array(each)
    return float(np.log(len(each)) - each.max() - np.log(np.exp(each - each.max()).sum())) / len(label)


def blocks(L, yt, test, shown):
    """nats for a block of shown pairs, and for one in which all pairs of classes are as frequent as in nature"""
    label = {k: yt[t].sum(1) for k, t in test.items()}
    n = len(label['shown'])
    m = round(n * (~shown).sum() / shown.sum())
    both = np.concatenate([L['shown'], L['new'][:, :m]], 1), np.concatenate([label['shown'], label['new'][:m]])
    return nats(L['shown'], label['shown']), nats(*both)


def read_right(p, y):
    """Share of curves whose symbol stands for their class, if every symbol stands for its most frequent class"""
    N = np.zeros((len(p), 10))
    np.add.at(N, (p.argmax(0), y), 1)
    return N.max(1).sum() / len(y)


# ---------------------------------------------------------------- the calculation: names of 4 bits and gates

@njit(cache=True)
def name_bits(name, K, Kb, X):
    """
    Input signals of all cells (u, v): the bits of the name of u, then those of v. name: K names, or 2 K if the symbols
    of the right reader have names of their own
    """
    right = len(name) - K
    X[:] = 0
    for u in range(K):
        for v in range(K):
            i = u * K + v
            w, b = i >> 6, np.uint64(i & 63)
            for k in range(Kb):
                X[k, w] |= np.uint64(name[u] >> k & 1) << b
                X[Kb + k, w] |= np.uint64(name[right + v] >> k & 1) << b


@njit(cache=True)
def program_length(gates, inputs):
    """Nats: every gate at work its table and its two wires, every output bit its wire, and how many gates"""
    s = inputs + gates
    return gates * math.log(16 * s * (s - 1) / 2) + BITS * math.log(s) + math.log((gates + 1) * (gates + 2))


@njit(cache=True)
def judge(V, out, Y, W, A, B, live, inputs):
    """(weight of the wrong bits, gates at work)"""
    s, n = 0., len(A)
    for j in range(BITS):
        for w in range(V.shape[1]):
            x = V[out[j], w] ^ Y[j, w]
            while x:
                s += W[j, 64 * w + trailing_zeros(x)]
                x &= x - ONE
    live[:] = False
    for j in range(BITS):
        live[out[j]] = True
    m = 0
    for k in range(n - 1, -1, -1):
        if live[inputs + k]:
            live[A[k]] = live[B[k]] = True
            m += 1
    return s, m


@njit(cache=True)
def anneal(seed, Y, W, K, Kb, name, A, B, T, out, steps, hot, cold):
    """
    One change at a time of a name (one bit of it, or two symbols swap names), a wire, a table or an output, kept with
    probability exp(-rise / heat). Y, W: the wanted output bits of every cell and what a wrong one costs, in nats.
    Changes the program in place to the best one that was met; returns its cost of wrong bits and its length
    """
    np.random.seed(seed)
    n, d = len(A), 2 * Kb
    V = np.zeros((d + n, Y.shape[1]), np.uint64)
    V2, live = V.copy(), np.zeros(d + n, np.bool_)
    name_bits(name, K, Kb, V[:d])
    for k in range(n):
        fp.compute(T[k], V[A[k]], V[B[k]], V[d + k])
    s, m = judge(V, out, Y, W, A, B, live, d)
    now = s + program_length(m, d)
    best, kept, facts = now, (name.copy(), A.copy(), B.copy(), T.copy(), out.copy()), (s, m)
    old = name.copy()
    for step in range(steps):
        heat = hot * (cold / hot) ** (step / steps)
        what, k0, j = np.random.random(), 0, 0
        V2[:] = V
        if what < .25:
            old[:] = name
            i = np.random.randint(len(name))
            if np.random.random() < .5:
                name[i] ^= 1 << np.random.randint(Kb)
            else:
                j = i // K * K + np.random.randint(K)
                name[i], name[j] = name[j], name[i]
            name_bits(name, K, Kb, V2[:d])
        elif what < .35:
            j = np.random.randint(BITS)
            was, k0 = out[j], n
            out[j] = np.random.randint(d + n)
        else:
            k0 = np.random.randint(n)
            a, b, t = A[k0], B[k0], T[k0]
            z = np.random.random()
            if z < .35 or .7 <= z < .8:
                A[k0] = np.random.randint(d + k0)
            if .35 <= z < .8:
                B[k0] = np.random.randint(d + k0)
            if z > .8 or np.random.random() < .5:
                T[k0] = np.random.randint(1, 15)
        for k in range(k0, n):
            fp.compute(T[k], V2[A[k]], V2[B[k]], V2[d + k])
        s, m = judge(V2, out, Y, W, A, B, live, d)
        new = s + program_length(m, d)
        if new <= now or np.random.random() < math.exp((now - new) / heat):
            now = new
            V, V2 = V2, V
            if now < best - 1e-9:
                best, facts = now, (s, m)
                kept = (name.copy(), A.copy(), B.copy(), T.copy(), out.copy())
        elif what < .25:
            name[:] = old
        elif what < .35:
            out[j] = was
        else:
            A[k0], B[k0], T[k0] = a, b, t
    name[:], A[:], B[:], T[:], out[:] = kept
    return facts[0], program_length(facts[1], d), facts[1]


class Program:
    """The calculation as names of the symbols and gates"""

    def __init__(self, K, rng, gates=30, Kb=4, sides=1):
        self.K, self.Kb, d = K, Kb, 2 * Kb
        self.name = np.concatenate([rng.permutation(2 ** Kb)[:K] for _ in range(sides)]).astype(np.int64)
        self.A, self.B = (rng.integers(0, d + np.arange(gates)) for _ in range(2))
        self.T, self.out = rng.integers(1, 15, gates), rng.integers(0, d + gates, BITS)

    search = staticmethod(anneal)

    def fit(self, N, rng, steps, wrong=1., hot=None, cold=1.):
        """
        N[label, u, v]: how often. wrong: nats of a wrong bit. The true price of a wrong label is higher, 5 to 7 nats, but
        with it gates are spent on curves that the reader misreads: most of what is in the cells of new pairs
        """
        n, K = N.reshape(len(N), -1), self.K
        hot = hot or wrong * N.max(0).max() * 1.5  # more than all that speaks for one cell
        blocks = -(-K * K // 64)
        Y, W = np.zeros((BITS, blocks), np.uint64), np.zeros((BITS, 64 * blocks))
        for j in range(BITS):
            on = (np.arange(len(N)) >> j & 1).astype(bool)
            more = n[on].sum(0) - n[~on].sum(0)
            W[j, :K * K] = np.abs(more) * wrong
            Y[j] = np.packbits(np.pad(more > 0, (0, 64 * blocks - K * K)), bitorder='little').view(np.uint64)
        self.cost, self.length, self.gates = self.search(int(rng.integers(2 ** 31)), Y, W, K, self.Kb, self.name, self.A, self.B, self.T, self.out, steps, hot, cold)
        return self.cost + self.length

    def answers(self, name=None):
        """(K, K) what the program says for two symbols, or for all names"""
        left, right = (self.name[:self.K], self.name[-self.K:]) if name is None else (name, name)
        u, v = (z.ravel() for z in np.meshgrid(left, right, indexing='ij'))
        V = [u >> k & 1 for k in range(self.Kb)] + [v >> k & 1 for k in range(self.Kb)]
        for a, b, t in zip(self.A, self.B, self.T):
            V.append(t >> (V[a] + 2 * V[b]) & 1)
        return sum(V[o] << j for j, o in enumerate(self.out)).reshape(len(left), -1)


def rule_table(answers, off=.01):
    """F[label, u, v] of a calculation that is right with probability 1 - off"""
    F = np.full((SUMS,) + answers.shape, off / (SUMS - 1))
    u, v = np.nonzero(answers < SUMS)
    F[answers[u, v], u, v] = 1 - off
    F[:, answers >= SUMS] = 1 / SUMS
    return F.astype(np.float32)


# ---------------------------------------------------------------- the calculation as a loop: one cell for every bit

@njit(cache=True)
def judge_loop(I, Y, W, A, B, T, out, live, V, places):
    """
    The cell reads bit i of both names and a state bit (0 at first), says bit i of the sum and the next state. The last
    state is the highest bit of the sum. I: input signals as name_bits makes them
    """
    n, C = len(A), I.shape[1]
    live[:] = False
    live[out[0]] = live[out[1]] = True
    m = 0
    for k in range(n - 1, -1, -1):
        if live[3 + k]:
            live[A[k]] = live[B[k]] = True
            m += 1
    state, s = np.zeros(C, np.uint64), 0.
    for i in range(places + 1):
        if i < places:
            V[0], V[1], V[2] = I[i], I[places + i], state
            for k in range(n):
                if live[3 + k]:
                    fp.compute(T[k], V[A[k]], V[B[k]], V[3 + k])
        for w in range(C):
            x = (V[out[0], w] if i < places else V[out[1], w]) ^ Y[i, w]
            while x:
                s += W[i, 64 * w + trailing_zeros(x)]
                x &= x - ONE
        state[:] = V[out[1]]
    return s, m


@njit(cache=True)
def loop_length(gates):
    s = 3 + gates
    return gates * math.log(16 * s * (s - 1) / 2) + 2 * math.log(s) + math.log((gates + 1) * (gates + 2))


@njit(cache=True)
def anneal_loop(seed, Y, W, K, Kb, name, A, B, T, out, steps, hot, cold):
    """As anneal, for the cell"""
    np.random.seed(seed)
    n = len(A)
    I, V, live = np.zeros((2 * Kb, Y.shape[1]), np.uint64), np.zeros((3 + n, Y.shape[1]), np.uint64), np.zeros(3 + n, np.bool_)
    name_bits(name, K, Kb, I)
    s, m = judge_loop(I, Y, W, A, B, T, out, live, V, Kb)
    now = s + loop_length(m)
    best, kept, facts = now, (name.copy(), A.copy(), B.copy(), T.copy(), out.copy()), (s, m)
    old = name.copy()
    for step in range(steps):
        heat = hot * (cold / hot) ** (step / steps)
        what, k0, j = np.random.random(), 0, 0
        if what < .4:
            old[:] = name
            i = np.random.randint(len(name))
            if np.random.random() < .5:
                name[i] ^= 1 << np.random.randint(Kb)
            else:
                j = i // K * K + np.random.randint(K)
                name[i], name[j] = name[j], name[i]
            name_bits(name, K, Kb, I)
        elif what < .5:
            j = np.random.randint(2)
            was = out[j]
            out[j] = np.random.randint(3 + n)
        else:
            k0 = np.random.randint(n)
            a, b, t = A[k0], B[k0], T[k0]
            z = np.random.random()
            if z < .35 or .7 <= z < .8:
                A[k0] = np.random.randint(3 + k0)
            if .35 <= z < .8:
                B[k0] = np.random.randint(3 + k0)
            if z > .8 or np.random.random() < .5:
                T[k0] = np.random.randint(1, 15)
        s, m = judge_loop(I, Y, W, A, B, T, out, live, V, Kb)
        new = s + loop_length(m)
        if new <= now or np.random.random() < math.exp((now - new) / heat):
            now = new
            if now < best - 1e-9:
                best, facts = now, (s, m)
                kept = (name.copy(), A.copy(), B.copy(), T.copy(), out.copy())
        elif what < .4:
            name[:] = old
            name_bits(name, K, Kb, I)
        elif what < .5:
            out[j] = was
        else:
            A[k0], B[k0], T[k0] = a, b, t
    name[:], A[:], B[:], T[:], out[:] = kept
    return facts[0], loop_length(facts[1]), facts[1]


class Loop(Program):
    def __init__(self, K, rng, gates=10, Kb=4, sides=1):
        self.K, self.Kb = K, Kb
        self.name = np.concatenate([rng.permutation(2 ** Kb)[:K] for _ in range(sides)]).astype(np.int64)
        self.A, self.B = (rng.integers(0, 3 + np.arange(gates)) for _ in range(2))
        self.T, self.out = rng.integers(1, 15, gates), rng.integers(0, 3 + gates, 2)

    search = staticmethod(anneal_loop)

    def answers(self, name=None):
        left, right = (self.name[:self.K], self.name[-self.K:]) if name is None else (name, name)
        u, v = (z.ravel() for z in np.meshgrid(left, right, indexing='ij'))
        state, total = np.zeros_like(u), 0
        for i in range(self.Kb):
            V = [u >> i & 1, v >> i & 1, state]
            for a, b, t in zip(self.A, self.B, self.T):
                V.append(t >> (V[a] + 2 * V[b]) & 1)
            total, state = total + (V[self.out[0]] << i), V[self.out[1]]
        return (total + (state << self.Kb)).reshape(len(left), -1)


def find_program(form, N, rng, starts, steps, before=None, sides=1, wrong=1.):
    """
    Programs for the counts N[label, u, v] from several random starts, or from an earlier one with little heat.
    Returns the one with the lowest total, and F as the mean over all of them, weighted with exp(-total)
    """
    tried = []
    for _ in range(starts):
        g = {'gates': Program, 'loop': Loop}[form](N.shape[1], rng, sides=sides)
        g.fit(N, rng, steps, wrong)
        tried.append(g)
    if before is not None:
        g = before
        g.fit(N, rng, steps, wrong, hot=10.)
        tried.append(g)
    total = np.array([g.cost + g.length for g in tried])
    share = np.exp(total.min() - total)
    share /= share.sum()
    F = sum(s * rule_table(g.answers()) for s, g in zip(share, tried) if s > 1e-6)
    return tried[total.argmin()], (F / F.sum(0)).astype(np.float32), np.sort(total)


# ---------------------------------------------------------------- everything together

def reader_length(readers):
    """Nats: every gate at work its table and two wires"""
    s = 0.
    for r in readers:
        n = len(r.at_work)
        s += n * math.log(16 * (r.d + n) * (r.d + n - 1) / 2)
    return s


def tie(S, rng, price, free):
    """
    Two readers become one, the left one or the right one, if loss + price x length does not go up. free: the table is not
    a rule yet and is counted anew, because the symbols of the two readers have different names. Returns the facts
    """
    n, H, before = S.n, S.H, (S.loss, reader_length(S.readers))
    out = []
    for keep in (0, 1):
        c = S.readers[keep].c
        T = Sums([c], S.X, S.y, S.F, S.sharp, S.batch)
        if free:
            for i in range(30):  # from the readings alone, then as always
                if i == 0:
                    N = np.stack([(T.p[:, :n] * (S.y == l)) @ T.p[:, H:H + n].T for l in range(SUMS)]) + .05
                    T.F = (N / N.sum(0)).astype(np.float32)
                    T.renew()
                else:
                    T.learn_table()
        out.append(T)
    T = min(out, key=lambda t: t.loss)
    after = T.loss, reader_length(T.readers)
    yes = after[0] + price * after[1] <= before[0] + price * before[1]
    return (T if yes else S), yes, before + after


def learn(a, X, y, rng, watch=lambda S, what: None):
    """
    Stage 1: readers with a free table; unused symbols are split off mixed ones. Stage 2, in rounds: programs for what the
    table has counted, then the readers go on with them in the place of the table. Returns the readers, F and facts
    """
    n, start, K = len(y), time.perf_counter(), 10 if a.form == 'given' else a.symbols
    readers = [Circuit(len(X), K, a.gates // a.depth, a.depth, rng) for _ in range(a.readers)]
    if a.form == 'given':
        F = rule_table(np.add.outer(np.arange(10), np.arange(10)))
    else:
        F = rng.dirichlet(np.full(SUMS, .1), (K, K)).transpose(2, 0, 1)
    S = Sums(readers, X, y, F, a.sharp, a.batch)
    table, facts, programs = a.form != 'given', [], []
    first = round(a.tries * (1 if a.form in ('table', 'given') else a.first))

    def go(steps, splits):
        for k in range(steps):
            S.step(rng)
            if table and k % 20 == 0:
                S.learn_table()
            if table and k % a.split == 0 and 0 < k < splits:
                S.split(rng)
    if a.readers == 2 and a.tie:
        go(first // 2, first // 2)
        S, yes, f = tie(S, rng, a.price, table)
        facts.append(f'tied {"yes" if yes else "no"}: loss {f[0]:.0f} -> {f[2]:.0f}, readers {f[1]:.0f} -> {f[3]:.0f} nats x {a.price:g}')
        watch(S, 'after the tie')
        go(first - first // 2, (first - first // 2) // 2)
    else:
        go(first, first * 3 // 4)
    watch(S, 'table' if table else 'given')
    g = None
    if a.form in ('gates', 'loop'):
        for r in range(a.rounds):
            N = S.cells()
            if a.keep:
                np.savez(f'{a.keep}_{a.data}_{a.pairs}_{a.seed}_{r}.npz', N=N)
            g, S.F, total = find_program(a.form, N, rng, a.starts, a.search, g, len(S.readers), min(5, a.wrong * 4000 / n))
            table = False
            S.renew()
            programs.append((g.cost, g.length, g.gates))
            facts.append(f'round {r + 1}: totals {" ".join(f"{t:.0f}" for t in total[:4])}, best {g.gates} gates, {g.length:.0f} nats')
            watch(S, f'program {r + 1}')
            go((a.tries - first) // a.rounds, 0)
            watch(S, f'reader after program {r + 1}')
    return S, g, facts, time.perf_counter() - start


def by_kind(bad, yt, test, shown):
    """Percent wrong. bad: name of the test set -> which of its pairs. Shown pairs | new pairs | those of them whose mirror image was shown | the others"""
    t = yt[test['new']]
    mirror = shown[t[:, 1], t[:, 0]]
    part = lambda z: 100 * float(z.mean()) if len(z) else np.nan
    return [part(bad['shown']), part(bad['new']), part(bad['new'][mirror]), part(bad['new'][~mirror])]


def errors(S, Xt, yt, test, shown):
    """by_kind for the sums, and for single curves by the best meaning of every symbol"""
    p = [read(r.c, Xt, r.scale) for r in S.readers]
    q = p[-1]
    p = p[0]
    P_ = {k: sums(p[:, t[:, 0]], q[:, t[:, 1]], S.F) for k, t in test.items()}
    out = by_kind({k: P_[k].argmax(0) != yt[t].sum(1) for k, t in test.items()}, yt, test, shown)
    S.nats = blocks({k: np.log(z + 1e-9) for k, z in P_.items()}, yt, test, shown)
    return out + [100 * (1 - (read_right(p, yt) + read_right(q, yt)) / 2)]


def wrong_cells(S, Xt, yt, shown):
    """Pairs of classes whose usual symbols get a wrong sum: how many of the shown ones, and which of the new ones"""
    p = [read(r.c, Xt, r.scale) for r in S.readers]
    usual = [np.array([z[:, yt == c].mean(1).argmax() for c in range(10)]) for z in (p[0], p[-1])]
    said = S.F.argmax(0)[np.ix_(*usual)]
    bad = said != np.add.outer(np.arange(10), np.arange(10))
    return int(bad[shown].sum()), [f'{u}+{v}={said[u, v]}' for u, v in np.argwhere(bad & ~shown)]


def main(a):
    X, y, Xt, yt, test, shown = load(a.pairs, a.data, a.left_out, a.both)
    n = a.pairs
    if a.mirror:  # control: the right curves are turned upside down after all bits are made, a reader for both sides is wrong
        X, Xr = X.copy(), 1 - X
        X[:-(P - 1), n:] = Xr[:-(P - 1), n:]
    label = y[:n] + y[n:]
    rng, track = np.random.default_rng([a.seed, a.data]), []

    def watch(S, what):
        if a.mirror:
            return
        e = errors(S, Xt, yt, test, shown)
        track.append(f'{what}: {e[0]:.1f}/{e[1]:.1f}/{e[4]:.1f}')
        if a.talk:
            print(track[-1], f'loss {S.loss:.0f}', flush=True)
    S, g, facts, seconds = learn(a, X, label, rng, watch)
    head = f'{a.form}, {a.readers} reader{"s" if a.readers > 1 else ""}{" tie" if a.tie else ""}{" mirrored" if a.mirror else ""} | {n} pairs{" both orders out" if a.both else ""} data {a.data} seed {a.seed}'
    if a.mirror:  # the test pairs are mirrored in the same way
        Xm = Xt.copy()
        Xm[:-(P - 1)] = 1 - Xm[:-(P - 1)]
        p, q = read(S.readers[0].c, Xt, S.readers[0].scale), read(S.readers[-1].c, Xm, S.readers[-1].scale)
        t = test['shown']
        z = sums(p[:, t[:, 0]], q[:, t[:, 1]], S.F)
        print(f'{head} | wrong: shown pairs {100 * (z.argmax(0) != yt[t].sum(1)).mean():.1f}% | nats per pair: shown {nats(np.log(z + 1e-9), yt[t].sum(1)):.3f} | loss {S.loss:.0f} | {"; ".join(facts)} | {seconds:.0f} s')
        return
    e, w = errors(S, Xt, yt, test, shown), wrong_cells(S, Xt, yt, shown)
    print(f'{head} | wrong: shown pairs {e[0]:.1f}% new pairs {e[1]:.1f}% (mirror shown {e[2]:.1f}% not shown {e[3]:.1f}%) curves {e[4]:.1f}% | cells wrong: shown {w[0]} of {shown.sum()}, new {len(w[1])} of {(~shown).sum()}{" (" + " ".join(w[1][:6]) + ")" if w[1] else ""} | nats per pair: shown {S.nats[0]:.3f} all {S.nats[1]:.3f} | loss {S.loss:.0f} | '
          f'{sum(len(r.at_work) for r in S.readers)} gates in readers | {"; ".join(facts)} | shown/new/curves: {", ".join(track)} | {seconds:.0f} s')
    if g is not None:
        print('program: names', *g.name, '| out', *g.out, '|', ' '.join(f'{x},{z}:{t}' for x, z, t in zip(g.A, g.B, g.T)))


def programs(a):
    """
    How far does length settle the calculation? A perfect reader (10 symbols, one for each class), --pairs shown pairs.
    Many starts; of the programs that are right on all shown pairs: their lengths, their answers for the new pairs, and
    the vote of all different answers, each weighted with exp(-length) of its shortest program
    """
    shown = shown_pairs(a.data, a.left_out, a.both)
    N, truth = np.zeros((SUMS, 10, 10)), np.add.outer(np.arange(10), np.arange(10))
    for u, v in np.argwhere(shown | a.all):
        N[u + v, u, v] = a.pairs / shown.sum()
    rng, start, found, lengths = np.random.default_rng([a.seed, a.data, 5]), time.perf_counter(), {}, []
    for _ in range(a.starts):
        g = {'gates': Program, 'loop': Loop}[a.form](10, rng)
        g.fit(N, rng, a.search)
        if g.cost == 0:
            says_ = g.answers()
            lengths.append((g.length, int((says_ != truth)[~shown].sum())))
            key = says_.tobytes()
            if key not in found or found[key][0] > g.length:
                found[key] = g.length, says_
    head = f'programs {a.form} | perfect reader, {a.pairs} pairs{" both orders out" if a.both else ""}{" all shown" if a.all else ""} data {a.data} seed {a.seed} | {len(lengths)} of {a.starts} starts right on all shown pairs'
    if not found:
        print(head)
        return
    L, says_ = np.array([l for l, _ in found.values()]), np.array([s for _, s in found.values()])
    w = np.exp(L.min() - L)
    vote = np.array([(w[:, None, None] * (says_ == s)).sum(0) for s in range(SUMS)])
    lead = vote.argmax(0)
    plain_ = np.array([(says_ == s).sum(0) for s in range(SUMS)]).argmax(0)
    miss = lambda z: ' '.join(f'{u}+{v}={z[u, v]}' for u, v in np.argwhere((z != truth) & ~shown)) or 'none'
    print(f'{head}, {len(found)} different answers | nats:new wrong {" ".join(f"{l:.0f}:{m}" for l, m in sorted(lengths))} | shortest wrong on {miss(says_[L.argmin()])} | '
          f'vote by length wrong on {miss(lead)} | even vote wrong on {miss(plain_)} | sums never shown {sorted(int(z) for z in set(truth.ravel()) - set(truth[shown]))} | {time.perf_counter() - start:.0f} s')


# ---------------------------------------------------------------- networks, the opponents

def network(a):
    """
    shared: the same convolutions read both curves into --features numbers, a hidden layer on top says the sum
    joined: --wide 0 convolutions that see both curves as two channels, else two hidden layers on the 80 numbers
    adder:  the shared reader says a class for each curve, and the sum is computed as in `given`
    """
    import jax
    import jax.numpy as jnp
    x, y, xt, yt, test, shown = load_curves(a.pairs, a.data, a.left_out, a.both)
    n, mean, std = a.pairs, x.mean(), x.std()
    x, xt = ((z - mean) / std for z in (x, xt))
    x, label = np.stack([x[:n], x[n:]], 1).astype(np.float32), y[:n] + y[n:]
    rng = np.random.default_rng([a.seed, a.data])

    def dense(i, o):
        return [(rng.normal(size=(i, o)) * (2 / i) ** .5).astype(np.float32), np.zeros(o, np.float32)]

    def conv(i, o, k):
        return [(rng.normal(size=(k, i, o)) * (2 / i / k) ** .5).astype(np.float32), np.zeros(o, np.float32)]
    c, joined = a.channels, a.kind == 'joined'
    flat = 5 * c
    out = 10 if a.kind == 'adder' else a.features
    if joined and a.wide:
        w = [dense(80, a.wide), dense(a.wide, a.wide), dense(a.wide, SUMS)]
    else:
        w = [conv(2 if joined else 1, c, 5), conv(c, c, 3), conv(c, c, 3), dense(flat, out)]
        w += [] if a.kind == 'adder' else [dense(out if joined else 2 * out, 128), dense(128, SUMS)]

    def reads(w, z, key):  # z (curves, channels, 40)
        z = z.transpose(0, 2, 1)
        for k, b in w[:3]:
            z = jax.nn.relu(jax.lax.conv_general_dilated(z, k, (2,), 'SAME', dimension_numbers=('NWC', 'WIO', 'NWC')) + b)
        z = drop(z.reshape(len(z), -1), key)
        return z @ w[3][0] + w[3][1]

    def drop(z, key):
        return z if key is None or not a.drop else z * jax.random.bernoulli(key, 1 - a.drop, z.shape) / (1 - a.drop)
    adds = jnp.array(np.add.outer(np.arange(10), np.arange(10))[None] == np.arange(SUMS)[:, None, None], jnp.float32)

    def scores(w, z, key=None):
        keys = [None] * 3 if key is None else jax.random.split(key, 3)
        if joined and a.wide:
            z = z.reshape(len(z), -1)
            for (k, b), key in zip(w[:2], keys):
                z = drop(jax.nn.relu(z @ k + b), key)
            return z @ w[2][0] + w[2][1]
        if joined:
            h = reads(w, z, keys[0])
        else:
            h = reads(w, z.reshape(-1, 1, 40), keys[0]).reshape(len(z), 2, -1)
        if a.kind == 'adder':
            p = jax.nn.softmax(h)
            return jnp.log(jnp.einsum('eu,yuv,ev->ey', p[:, 0], adds, p[:, 1]) + 1e-9)
        h = drop(jax.nn.relu(jax.nn.relu(h.reshape(len(z), -1)) @ w[4][0] + w[4][1]), keys[1])
        return h @ w[5][0] + w[5][1]

    def loss(w, z, l, key):
        return -jnp.take_along_axis(jax.nn.log_softmax(scores(w, z, key)), l[:, None], 1).mean()

    @jax.jit
    def step(w, m, v, t, z, l, key):
        g = jax.grad(loss)(w, z, l, key)
        lr = a.rate * jnp.minimum(1, t / 200) * (.5 + .5 * jnp.cos(jnp.pi * t / a.steps))
        m = jax.tree.map(lambda m, g: .9 * m + .1 * g, m, g)
        v = jax.tree.map(lambda v, g: .999 * v + .001 * g * g, v, g)
        w = jax.tree.map(lambda w, m, v: w - lr * (m / (1 - .9 ** t) / (jnp.sqrt(v / (1 - .999 ** t)) + 1e-8) + a.decay * w * (w.ndim > 1)), w, m, v)
        return w, m, v
    m = v = jax.tree.map(np.zeros_like, w)
    key, start = jax.random.key(a.seed), time.perf_counter()
    for t in range(1, a.steps + 1):
        i = rng.integers(0, n, 128)
        w, m, v = step(w, m, v, t, x[i], label[i], jax.random.fold_in(key, t))
    says_ = jax.jit(lambda w, z: scores(w, z).argmax(1))
    L = {k: np.asarray(jax.nn.log_softmax(scores(w, xt[t].astype(np.float32)))).T for k, t in test.items()}
    e = by_kind({k: L[k].argmax(0) != yt[t].sum(1) for k, t in test.items()}, yt, test, shown)
    paid = blocks(L, yt, test, shown)
    train = 100 * float((np.asarray(says_(w, x[:4000])) != label[:4000]).mean())
    print(f'network {a.kind}{f" wide {a.wide}" if joined and a.wide else ""} | {n} pairs{" both orders out" if a.both else ""} data {a.data} seed {a.seed} | wrong: shown pairs {e[0]:.1f}% new pairs {e[1]:.1f}% (mirror shown {e[2]:.1f}% not shown {e[3]:.1f}%) train {train:.1f}% | nats per pair: shown {paid[0]:.3f} all {paid[1]:.3f} | '
          f'{sum(z.size for q in w for z in q)} weights | features {a.features} channels {a.channels} decay {a.decay:g} drop {a.drop:g} rate {a.rate:g} | {time.perf_counter() - start:.0f} s')


# ---------------------------------------------------------------- check

def plain(S):
    """The loss by a direct evaluation of the circuits"""
    n, both = S.n, []
    for side in (0, 1):
        r = S.readers[side if len(S.readers) == 2 else 0]
        c, x = r.c, S.X[:, side * n:(side + 1) * n].astype(int)
        V = list(x)
        for k in range(c.K):
            V.append(c.T[k] >> (V[c.A[k]] + 2 * V[c.B[k]]) & 1)
        Z = (2 * np.stack(V[-c.J * c.votes:]) - 1).reshape(c.J, c.votes, n, -1).sum((1, 3)) * r.scale
        both.append(np.exp(Z - Z.max(0)) / np.exp(Z - Z.max(0)).sum(0))
    return -np.log(np.einsum('ue,ve,euv->e', both[0], both[1], S.F[S.y])).sum(), both


def check():
    rng = np.random.default_rng(0)
    for data in range(20):
        s = shown_pairs(data, 25)
        assert (~s).sum() == 25 and min(s.sum(0).min(), s.sum(1).min()) >= 5
        s = shown_pairs(data, 25, True)
        assert (~s).sum() == 25 and (s == s.T).all() and s.sum(0).min() >= 5
    y = np.repeat(np.arange(10), 60)
    s = shown_pairs(3, 25)
    i = draw_pairs(y, s, 200, rng, False)
    assert len(np.unique(i)) == 400 and s[y[i[:, 0]], y[i[:, 1]]].all()
    # the reader: kept loss, effects of a flip, and splitting
    flips = 0
    for two in (False, True):
        n, places, K = 600, 5, 4
        X = rng.integers(0, 2, (12, 2 * n, places)).astype(np.uint8)
        hidden = (X[:3].sum((0, 2)) > 7).astype(int) + (X[3, :, 0] & X[4, :, 0])
        F = rng.dirichlet(np.full(SUMS, .2), (K, K)).transpose(2, 0, 1)
        S = Sums([Circuit(12, K, 24, 3, rng) for _ in range(1 + two)], X, hidden[:n] + hidden[n:], F, batch=0)
        first = S.loss
        for step in range(600):
            S.step(rng)
            if step % 10 == 0:
                S.learn_table()
            if step % 100 == 50:
                S.split(rng, rare=.2)
            if step % 60:
                continue
            loss, both = plain(S)
            assert abs(loss - S.loss) < 1e-3 * n, (loss, S.loss)
            N = S.cells()
            assert abs(N.sum() - n) < .1 and np.allclose(N.sum((1, 2)), np.bincount(S.y, minlength=SUMS), atol=.05)
            r = S.readers[rng.integers(len(S.readers))]
            r.propose(rng, g := r.at_work[rng.integers(len(r.at_work))])
            for i in rng.integers(0, 64 * r.U.shape[1], 40):  # case i: place q, curve e of the curves of this reader
                q, e = divmod(i, 64 * r.V.shape[2])
                side, e = (e // S.H, e % S.H) if not two else (r.sides[0], e)
                if e >= n:
                    assert r.r[i] == 0
                    continue
                c, got = r.c, []
                for value in (0, 1):
                    V = list(X[:, side * n + e].astype(int))
                    for k in range(c.K):
                        v = c.T[k] >> (V[c.A[k]] + 2 * V[c.B[k]]) & 1
                        if k == g - c.d:
                            v = v.copy()
                            v[q] = value
                        V.append(v)
                    z = (2 * np.stack(V[-c.J * c.votes:]) - 1).reshape(c.J, -1).sum(1) * r.scale
                    p = [b[:, e] for b in both]
                    p[side] = np.exp(z) / np.exp(z).sum()
                    got.append(-np.log(p[0] @ S.F[S.y[e]] @ p[1]))
                assert abs(got[0] - got[1] - r.r[i]) < 1e-3, (got, r.r[i])
                flips += 1
        assert S.loss < .8 * first
        table, now = S.F.copy(), S.loss
        if S.split(rng, rare=.5, tilt=0.) is not None:
            assert abs(plain(S)[0] - S.loss) < 1e-3 * n
    # nats: guessing costs ln 19, a sure and right answer nothing, and no more than the best scale plus ln 24
    label = rng.integers(0, SUMS, 500)
    sure = np.where(np.arange(SUMS)[:, None] == label, 0., -20.)
    assert abs(nats(np.zeros((SUMS, 500)), label) - np.log(SUMS)) < .01 and nats(sure, label) < .01
    assert nats(sure, (label + 1) % SUMS) < np.log(SUMS) + .01
    # programs: what the annealing counts is what the program says, and the sum is found from shown cells alone
    for form, steps in (('gates', 400000), ('loop', 400000)):
        N = np.zeros((SUMS, 4, 4))
        perm = rng.permutation(4)
        for u in range(4):
            for v in range(4):
                if (u, v) != (1, 2):
                    N[u + v, perm[u], perm[v]] = 400
        right = 0
        for _ in range(4):
            g, F, total = find_program(form, N, rng, 2, steps)
            says_ = g.answers()
            bad = sum(bin(int(says_[perm[u], perm[v]]) ^ (u + v)).count('1') for u in range(4) for v in range(4) if (u, v) != (1, 2))
            assert abs(400 * bad - g.cost) < 1e-6, (bad, g.cost)
            assert np.allclose(F.sum(0), 1, atol=1e-4)
            right += bad == 0
        assert right >= 2, right
    # names of their own for the right side: found where the symbols of the two readers differ
    left, right_ = rng.permutation(4), rng.permutation(4)
    N = np.zeros((SUMS, 4, 4))
    for u in range(4):
        for v in range(4):
            N[u + v, left[u], right_[v]] = 400
    g, F, total = find_program('loop', N, rng, 6, 400000, sides=2)
    assert g.cost == 0 and all(g.answers()[left[u], right_[v]] == u + v for u in range(4) for v in range(4)), g.cost
    # the known adder as a loop, and its length
    g = Loop(10, rng, 5)
    g.name = np.arange(10)
    g.A, g.B, g.T, g.out = np.array([0, 2, 0, 2, 4]), np.array([1, 3, 1, 3, 5]), np.array([6, 6, 8, 8, 14]), np.array([4, 7])
    g.A[4], g.B[4] = 5, 6
    assert (g.answers() == np.add.outer(np.arange(10), np.arange(10))).all()
    N = np.zeros((SUMS, 10, 10))
    for u in range(10):
        for v in range(10):
            N[u + v, u, v] = 1
    g.fit(N, rng, 1)
    assert g.cost == 0 and g.gates == 5
    print(f'pairs are drawn as said; loss kept = direct evaluation with one and with two readers, {flips} flips right; annealing counts what the programs say and finds the sum; the full adder as a loop has {g.length:.0f} nats')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn', 'programs', 'net'], help='net needs jax')
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--pairs', type=int, default=4000)
    p.add_argument('--left-out', type=int, default=25, help='pairs of classes that are never shown')
    p.add_argument('--both', action='store_true', help='leave out both orders of a pair')
    p.add_argument('--form', choices=['given', 'table', 'gates', 'loop'], default='gates', help='the calculation')
    p.add_argument('--readers', type=int, default=1, help='2: one for each side')
    p.add_argument('--tie', action='store_true', help='with two readers: after half of stage 1 one may take over both sides')
    p.add_argument('--price', type=float, default=.1, help='of a nat of reader length, for the tie')
    p.add_argument('--mirror', action='store_true', help='control: the right curves have all bits inverted')
    p.add_argument('--symbols', type=int, default=16)
    p.add_argument('--gates', type=int, default=1024, help='of a reader')
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--sharp', type=float, default=1.4)
    p.add_argument('--batch', type=int, default=2048, help='curves that propose a change')
    p.add_argument('--tries', type=int, default=80000, help='changes of a reader looked at, in all')
    p.add_argument('--first', type=float, default=.6, help='share of them with a free table')
    p.add_argument('--split', type=int, default=600, help='every so many tries an unused symbol is split off')
    p.add_argument('--rounds', type=int, default=4, help='of programs')
    p.add_argument('--wrong', type=float, default=1., help='nats of a wrong bit of a program at 4000 pairs; it falls as 1 / pairs, since misread curves become no rarer')
    p.add_argument('--starts', type=int, default=4, help='random starts of the annealing, each round')
    p.add_argument('--search', type=int, default=10_000_000, help='steps of the annealing')
    p.add_argument('--all', action='store_true', help='programs: all pairs are shown')
    p.add_argument('--keep', default='', help='save the counts of the cells under this name')
    p.add_argument('--kind', choices=['shared', 'joined', 'adder'], default='shared', help='of network; the options from here on are for them')
    p.add_argument('--features', type=int, default=32)
    p.add_argument('--channels', type=int, default=32)
    p.add_argument('--wide', type=int, default=0)
    p.add_argument('--decay', type=float, default=.01)
    p.add_argument('--drop', type=float, default=0.)
    p.add_argument('--rate', type=float, default=2e-3)
    p.add_argument('--steps', type=int, default=8000)
    p.add_argument('--talk', action='store_true')
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    {'check': check, 'learn': lambda: main(a), 'programs': lambda: programs(a), 'net': lambda: network(a)}[a.mode]()
