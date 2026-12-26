"""Better joint estimates for the change of one shared gate; fast_place.py stays as it is. See check()"""
import argparse, os, pickle, sys, time
sys.path.insert(0, os.environ.get('REPO', '/home/user/discrete_learning/experiments'))
import numpy as np
from numba import njit
from numba.cpython.unsafe.numbers import trailing_zeros
import scaling, discover_sharing as ds, fast_place as fp
from fast_place import Fast, GROUP, ONE, BIT, take, table_masks, find_cone, fetch, best_change, decide, pack
from structure_descent import kind
NO_WIRE = np.array([not kind(t) & 1 for t in range(16)])  # tables that do not look at the candidate: the same change for every candidate
BINS = np.array([0, 1, 2, 3, 3] + [4] * 4 + [5] * 8 + [6] * 48)  # places that change -> class of numbers


@njit(cache=True)
def effects(d, last, A, B, T, V, g, cone, n, votes, groups, Z, total, y, weight, power, scale, U, have, D, moved, shift, touched, sums, gold, G, r, on, prob):
    """batch_effects of fast_place.py, bit for bit, but `shift` is kept (cleared here at the beginning) and prob[j, m] as well"""
    size, J, P = U.shape[1], len(Z), V.shape[1]
    row = size // P
    for j in range(J):
        if touched[j]:
            shift[j] = 0
            touched[j] = False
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
    right = np.empty(64 * row, np.float32)
    for j in range(J):
        m = 0
        for s in groups:
            for e in range(64 * GROUP * s, 64 * GROUP * (s + 1)):
                prob[j, m] = weight[e] * power[Z[j, e] + mid] / total[e]
                right[m] = weight[e] * scale * 2 * (y[e] == j)
                m += 1
        if not touched[j]:
            continue
        for p in range(P):
            o = p * 64 * row
            z, u, h = shift[j, o:o + 64 * row], sums[o:o + 64 * row], gold[o:o + 64 * row]
            for m in range(64 * row):
                u[m] += prob[j, m] * G[z[m] + zero]
                h[m] += right[m] * z[m]
    v = U[g]
    for w in range(size):
        for i in range(64 * w, 64 * w + 64):
            x = np.log1p(sums[i]) - gold[i]
            r[i] = x if (v[w] >> np.uint64(i & 63)) & ONE else -x


@njit(cache=True)
def flips(U, g, wire, other, t, x):
    """x: where gate g changes on the batch"""
    c0, c1, c2, c3 = table_masks(t)
    a, b, v = U[wire], U[other], U[g]
    for w in range(len(x)):
        x[w] = c0 ^ (c1 & a[w]) ^ (c2 & b[w]) ^ (c3 & a[w] & b[w]) ^ v[w]


@njit(cache=True)
def loss_of(S, touched, prob, gm, scale, power, m1, each):
    """Exact change of the loss of every curve if its votes for j change by 2 S[j]. m1: curves"""
    each[:] = 0
    mid = len(power) // 2
    for j in range(len(S)):  # the untouched classes too: a sum without cancelling, right for curves that turn over completely
        s, q = S[j], prob[j]
        if touched[j]:
            for m in range(m1):
                each[m] += q[m] * np.float32(power[2 * s[m] + mid])
        else:
            for m in range(m1):
                each[m] += q[m]
    total = 0.
    for m in range(m1):
        if gm[m] >= 0:
            each[m] = np.log(each[m]) - 2 * scale * S[gm[m], m] * touched[gm[m]]
            total += each[m]
        else:
            each[m] = 0
    return total


@njit(cache=True)
def sum_votes(x, shift, touched, P, S):
    """S[j, m]: sum of the vote shifts of single places over the places of curve m that change (B)"""
    row = len(x) // P
    for j in range(len(S)):
        if touched[j]:
            S[j] = 0
    mask = np.empty(64, np.int16)
    for w in range(len(x)):
        if x[w] == 0:
            continue
        for i in range(64):
            mask[i] = -np.int16((x[w] >> np.uint64(i)) & ONE)
        m = 64 * (w % row)
        for j in range(len(S)):
            if touched[j]:
                s, z = S[j, m:m + 64], shift[j, 64 * w:64 * w + 64]
                for i in range(64):
                    s[i] += z[i] & mask[i]


@njit(cache=True)
def joint_votes(d, last, A, B, T, V, g, x, cone, n, votes, groups, U, have, D, moved, P, on, S, hit):
    """S[j, m]: the true change of the votes if gate g changes at all places x at once (C). D is overwritten"""
    row = len(x) // P
    hit[:] = False
    D[g - d] = x
    moved[g] = True
    for i in range(-1, n):
        k = g if i < 0 else cone[i]
        if i >= 0:
            ka, kb = A[k - d], B[k - d]
            if not (moved[ka] or moved[kb]):
                continue
            c0, c1, c2, c3 = table_masks(T[k - d])
            ma, mb = ~np.uint64(0) if moved[ka] else np.uint64(0), ~np.uint64(0) if moved[kb] else np.uint64(0)
            take(V, k, groups, U, have)
            take(V, ka, groups, U, have)
            take(V, kb, groups, U, have)
            ua, ub, old, out, some = U[ka], U[kb], U[k], D[k - d], np.uint64(0)
            da, db = D[ka - d if ka >= d else 0], D[kb - d if kb >= d else 0]
            for w in range(len(x)):
                p, q = ua[w] ^ (da[w] & ma), ub[w] ^ (db[w] & mb)
                z = c0 ^ (c1 & p) ^ (c2 & q) ^ (c3 & p & q) ^ old[w]
                out[w] = z
                some |= z
            if some == 0:
                continue
            moved[k] = True
        if k >= last and on[k]:
            j = (k - last) // votes
            if not hit[j]:
                hit[j] = True
                S[j] = 0
            s, x_, v = S[j], D[k - d], U[k]
            for w in range(len(x)):
                z, o = x_[w], 64 * (w % row)
                while z:
                    i0 = trailing_zeros(z)
                    z &= z - ONE
                    s[o + i0] += np.int16(1) - np.int16(2) * np.int16((v[w] >> np.uint64(i0)) & ONE)
    moved[g] = False
    for i in range(n):
        moved[cone[i]] = False


@njit(cache=True)
def per_curve(x, v, r, P, count, est):
    """places that change and sum of their single effects (change of the loss) for every curve"""
    row = len(x) // P
    count[:] = 0
    est[:] = 0
    for w in range(len(x)):
        z, m = x[w], 64 * (w % row)
        if z == 0:
            continue
        for i in range(64):
            on = (z >> np.uint64(i)) & ONE
            count[m + i] += np.int64(on)
            if on:  # r: loss with 0 minus loss with 1
                est[m + i] += r[64 * w + i] if (v[w] >> np.uint64(i)) & ONE else -r[64 * w + i]


@njit(cache=True, fastmath=True)
def screen(U, g, cand, other, shift, touched, prob, gm, gain, scale, P, words, value):
    """value[s, t]: rule B for every candidate and table, on the first `words` words (64 curves each) of the batch.
    gain[m + 2 votes P..]: exp(2 scale m) as float32"""
    row, js = U.shape[1] // P, np.flatnonzero(touched)
    M, mid = 64 * words, len(gain) // 2
    # shift of the chosen curves: [class, place, curve]
    H, Q = np.empty((len(js), P, M), np.int16), np.empty((len(js), M), np.float32)
    rest, right = np.zeros(M, np.float32), np.zeros((len(js), M), np.float32)
    for m in range(M):
        rest[m] = np.float32(1.)
    for a in range(len(js)):
        j = js[a]
        for p in range(P):
            H[a, p] = shift[j, 64 * row * p:64 * row * p + M]
        for m in range(M):
            Q[a, m] = prob[j, m]
            rest[m] -= prob[j, m]
            right[a, m] = 2 * scale * (gm[m] == j)
    for m in range(M):
        rest[m] = max(rest[m], np.float32(0))
    ma, mb, mv = np.empty(M, np.int16), np.empty(M, np.int16), np.empty(M, np.int16)
    R = np.zeros((4, len(js), M), np.int16)  # sum of the shifts of the places in quadrant wire + 2 other, times the sign for output 1
    new, S = np.empty(M, np.float32), np.empty(M, np.int16)
    B4 = np.zeros((len(js), M), np.int16)
    for s in range(len(cand)):
        R[:] = 0
        for p in range(P):
            for w in range(words):
                a, b, v = U[cand[s], row * p + w], U[other, row * p + w], U[g, row * p + w]
                for i in range(64):
                    ma[64 * w + i] = -np.int16((a >> np.uint64(i)) & ONE)
                    mb[64 * w + i] = -np.int16((b >> np.uint64(i)) & ONE)
                    mv[64 * w + i] = -np.int16((v >> np.uint64(i)) & ONE)
            for a in range(len(js)):
                h, r0, r1, r2, r3, b4 = H[a, p], R[0, a], R[1, a], R[2, a], R[3, a], B4[a]
                for m in range(M):  # shift where the gate says 0: gain of saying 1. Where it says 1: minus that
                    z = h[m]
                    n = z & ~mv[m]   # flips to 1 if the table says 1
                    o = z & mv[m]    # flips to 0 if the table says 0
                    # table bit 1: n, table bit 0: o. Keep n - o, the o are added once below
                    d = n - o
                    r0[m] += d & ~ma[m] & ~mb[m]
                    r1[m] += d & ma[m] & ~mb[m]
                    r2[m] += d & ~ma[m] & mb[m]
                    r3[m] += d & ma[m] & mb[m]
                    if s == 0:
                        b4[m] += o
        for t in range(16):
            for m in range(M):
                new[m] = rest[m]
            total = np.float32(0)
            for a in range(len(js)):
                q, b4, rt = Q[a], B4[a], right[a]
                S[:] = b4
                for i in range(4):
                    if t >> i & 1:
                        r = R[i, a]
                        for m in range(M):
                            S[m] += r[m]
                for m in range(M):
                    new[m] += q[m] * gain[S[m] + mid]
                    total -= rt[m] * S[m]
            for m in range(M):
                if gm[m] >= 0:
                    total += np.log(new[m])
            value[s, t] = total


class Joint(Fast):
    """rule 'A', 'B', 'C' or 'D'; K best changes by the sum of single effects are judged again"""

    def __init__(self, *args, rule='A', K=16, **more):
        self.rule, self.K = rule, K
        super().__init__(*args, **more)
        J, P = self.c.J, self.P
        self.curves = 64 * self.U.shape[1] // P
        self.prob = np.zeros((J, self.curves), np.float32)
        self.S = np.zeros((J, self.curves), np.int16)
        self.hold, self.hit = np.zeros(J, bool), np.zeros(J, bool)
        self.x, self.one = np.zeros(self.U.shape[1], np.uint64), np.zeros(self.curves, np.float32)
        self.count, self.est = np.zeros(self.curves, np.int64), np.zeros(self.curves, np.float32)
        self.top, self.xy = np.zeros((2, 7)), np.zeros((2, 7))  # D: sums of est^2 and of est * true, by sign and number of places
        self.f = np.ones((2, 7))
        self.words, self.also = 0, 8
        m = self.c.votes * P
        self.gain = np.exp(np.minimum(2 * self.scale * np.arange(-m, m + 1), 60)).astype(np.float32)  # no inf: 0 * inf
        self.quick = np.zeros((self.wires + 1, 16), np.float32)

    def scores(self, rng, g):
        """Everything propose does before the choice: candidates, exact single effects, value of every (candidate, table)"""
        c, d = self.c, self.d
        i, side = g - d, rng.integers(2)
        now, other = (c.A[i], c.B[i]) if side == 0 else (c.B[i], c.A[i])
        cand = np.concatenate([[now], self.draw(rng, c.below[i], self.wires)])
        need = np.append(cand, other)
        self.renew(rng, np.unique(need[(need >= d) & ~self.live[need]]))
        self.groups = np.sort(rng.choice(self.n_groups, self.take_groups, replace=False)) if self.take_groups < self.n_groups else np.arange(self.n_groups)
        self.n = find_cone(d, c.A, c.B, self.live, g, self.cone, self.moved)
        self.have[:] = False
        effects(d, self.last, c.A, c.B, c.T, self.V, g, self.cone, self.n, c.votes, self.groups, self.Z, self.total, self.y, self.weight, self.power, self.scale,
                self.U, self.have, self.D, self.moved, self.shift, self.hold, self.sums, self.gold, self.G, self.r, self.on, self.prob)
        fetch(self.V, d, need, self.live, c.A, c.B, c.T, self.groups, self.U, self.have)
        s, t = best_change(self.U, cand, other, self.r, self.ro, self.value)
        cases = (64 * GROUP * self.groups[:, None] + np.arange(64 * GROUP)).ravel()
        self.cases, self.gm = cases, np.where(cases < self.E, self.y[cases], -1)
        self.g, self.side, self.cand, self.other = g, side, cand, other
        self.base = float(self.value[0, c.T[i] if side == 0 else ds.swap(c.T[i])])
        return s, t

    def best(self, K):
        """The K best different changes by the present sum; the ones that ignore the candidate only once; never the present gate"""
        v = self.value.copy()
        v[1:, NO_WIRE] = -np.inf
        i = self.g - self.d
        v[0, self.c.T[i] if self.side == 0 else ds.swap(self.c.T[i])] = -np.inf
        v = v.ravel()
        at = np.argpartition(-v, K)[:K]
        at = at[np.argsort(-v[at], kind='stable')]
        return [(int(k) // 16, int(k) % 16) for k in at if np.isfinite(v[k])]

    def screened(self, K):
        """The K best by rule B on few curves, and the `also` best by the present sum"""
        screen(self.U, self.g, self.cand, self.other, self.shift, self.hold, self.prob, self.gm, self.gain, self.scale, self.P, self.words, self.quick)
        v = self.quick.copy()
        v[1:, NO_WIRE] = np.inf
        i = self.g - self.d
        v[0, self.c.T[i] if self.side == 0 else ds.swap(self.c.T[i])] = np.inf
        v = v.ravel()
        out = [(int(k) // 16, int(k) % 16) for k in np.argpartition(v, K)[:K]]
        return out + [k for k in self.best(self.also) if k not in out] if self.also else out

    def flipped(self, s, t):
        flips(self.U, self.g, self.cand[s], self.other, t, self.x)
        return self.x

    def by_votes(self):  # B, for self.x
        sum_votes(self.x, self.shift, self.hold, self.P, self.S)
        return loss_of(self.S, self.hold, self.prob, self.gm, self.scale, self.power, self.curves, self.one)

    def exact(self):  # C
        c = self.c
        joint_votes(self.d, self.last, c.A, c.B, c.T, self.V, self.g, self.x, self.cone, self.n, c.votes, self.groups, self.U, self.have, self.D, self.moved, self.P, self.on, self.S, self.hit)
        return loss_of(self.S, self.hit, self.prob, self.gm, self.scale, self.power, self.curves, self.one)

    def spread(self):  # D
        per_curve(self.x, self.U[self.g], self.r, self.P, self.count, self.est)
        self.sign, self.bin = (self.est > 0).astype(int), BINS[self.count]
        return float((self.f[self.sign, self.bin] * self.est).sum())

    def learn_factors(self, true):
        """After a full test: how the real changes of the curves of the batch follow from the sums"""
        w = 2 * 0 + self.sign * 7 + self.bin
        self.top = .99 * self.top + np.bincount(w, self.est.astype(float) ** 2, 14).reshape(2, 7)
        self.xy = .99 * self.xy + np.bincount(w, self.est * true, 14).reshape(2, 7)
        self.f = (self.xy + 1.) / (self.top + 1.)

    def change(self, s, t):
        a = self.cand[s]
        return (a, self.other, t) if self.side == 0 else (self.other, a, ds.swap(t))

    def propose(self, rng, g):
        s, t = self.scores(rng, g)
        if self.rule != 'A':
            how, low, at = dict(B=self.by_votes, H=self.by_votes, C=self.exact, D=self.spread)[self.rule], 0., None
            for k in self.screened(self.K) if self.rule == 'H' else self.best(self.K):
                self.flipped(*k)
                z = how()
                if z < low - 1e-6:
                    low, at = z, k
            if at is None:  # nothing looks better than the present gate
                i = g - self.d
                return self.c.A[i], self.c.B[i], self.c.T[i]
            s, t = at
            if self.rule == 'D':
                self.flipped(s, t)
                self.spread()
        return self.change(s, t)

    def test(self, *change):
        loss = super().test(*change)
        if self.rule == 'D':
            self.learn_factors((self.each2 - self.each)[self.cases] * (self.gm >= 0))
        return loss


def data(E, mirrored, seed=7):
    """The first E of 16000 curves to learn from, and 2000 others of the training part, never the test curves. Thresholds from the E curves"""
    whole = scaling.curves
    def held(examples, seed, pool=0, tests=2000):
        x, y, _, _ = whole(18000, seed, 18000, 2000)
        return x[:examples], y[:examples], x[16000:], y[16000:]
    scaling.curves = held
    try:
        a = argparse.Namespace(data=seed, examples=E, window=8, stride=1, encoding='levels:16+slope:16:1,2,3+compare:16:2,3,4', half_mirrored=mirrored, shuffled=False, half_shuffled=False, flip=0., place=True)
        X, y, Xt, yt = ds.prepare(a)
    finally:
        scaling.curves = whole
    order = np.random.default_rng(12345).permutation(len(y))
    return pack(X, order), y[order], pack(Xt), yt


def check():
    count = dict(same=0, single=0, vote=0, c=0, apart=0)
    for seed, (E, batch) in enumerate(((700, 0), (1100, 512), (512, 0))):
        rng = np.random.default_rng(seed)
        X = rng.integers(0, 2, (12, E, 5)).astype(np.uint8)
        y = (X[:3].sum((0, 2)).astype(int) + rng.integers(0, 2, E)) % 4
        # rule A is fast_place.py, bit for bit
        ends = []
        for make in (Fast, Joint):
            r = np.random.default_rng(5)
            c = scaling.Circuit(12, 4, 28, 4, r)
            f = make(c, pack(X), y, 1.4, batch, wires=30)
            for _ in range(600):
                f.step(r)
            ends.append((c.A, c.B, c.T, f.loss, f.accepted))
        assert all(np.array_equal(u, v) for u, v in zip(*ends))
        count['same'] += 1
        for rule in 'BCDH':  # they learn, kept values stay right
            r = np.random.default_rng(6)
            c = scaling.Circuit(12, 4, 28, 4, r)
            f = Joint(c, pack(X), y, 1.4, batch, wires=30, rule=rule, K=8)
            f.words = 2
            first = f.loss
            for _ in range(500):
                f.step(r)
            assert abs(fp.plain(c, X, y, f.scale)[0] - f.loss) < 1e-6 * f.loss and f.loss < first
        f = Joint(c, pack(X), y, 1.4, batch, wires=30)
        f.words = f.curves // 64
        for _ in range(150):
            g = f.at_work[r.integers(len(f.at_work))]
            f.scores(r, g)
            f.screened(8)
            for s, t in f.best(12)[::3]:
                x = f.flipped(s, t).copy()
                bits = np.unpackbits(x.view(np.uint8), bitorder='little').reshape(5, -1)
                b = f.by_votes(); eb = f.one.copy(); Sb = np.where(f.hold[:, None], f.S, 0)
                ec = f.exact(), f.one.copy(); Sc = np.where(f.hit[:, None], f.S, 0)
                per_curve(x, f.U[g], f.r, f.P, f.count, f.est)
                assert (f.count == bits.sum(0)).all()
                f.test(g, *f.change(s, t))
                true = (f.each2 - f.each)[f.cases] * (f.gm >= 0)  # the change on the batch from the counts of all examples
                plain_new = None
                assert np.abs(ec[1] - true).max() < 1e-3, np.abs(ec[1] - true).max()  # C is the truth
                count['c'] += 1
                assert abs(f.quick[s, t] - ec[0]) < 2e-2, (f.quick[s, t], ec[0])  # the quick sum over all curves is the same number
                one = (f.count == 1) & (f.gm >= 0)  # a single place: B = A = truth
                assert np.abs(eb[one] - true[one]).max(initial=0) < 1e-3 and np.abs(f.est[one] - true[one]).max(initial=0) < 1e-3
                count['single'] += int(one.sum())
                if g >= f.last:  # a vote gate: places never meet
                    assert np.abs(eb - true).max() < 1e-3
                    count['vote'] += 1
                # every place on its own: votes add up exactly, since a flip acts on its own place
                assert (Sb == Sc).all()
                count['apart'] += 1
    print('rule A is fast_place.py bit for bit;', count)


if __name__ == '__main__':
    check()
